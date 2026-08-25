"""Graph-based fraud ring engine.

Generates fraud ring topologies using a configurable directed
Barabási–Albert variant, converts ring edges to :class:`Transaction`
objects (reusing ``tabular_engine`` amount/timing distributions), and
computes structural node features for downstream ML.

Design
------
Individual ring transactions are drawn from the **legit** rail
distribution — not the fraud-shifted one — so that each account's
activity looks normal in isolation.  The fraud signal lives *only* in
the network structure (fan-out pattern, account-age clustering,
temporal compression).  This is the core justification for needing
graph-level detection.
"""

from __future__ import annotations

import random
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any

import community.community_louvain as community_louvain
import networkx as nx
import numpy as np
import pandas as pd

from backend.config.loader import load_vector_configs
from backend.engines.tabular_engine import (
    _RAIL_AMOUNT_PARAMS,
    _infer_rail,
    _extract_amount_range,
    _extract_currency_from_params,
    _pick_channel_auth,
    _pick_currency,
    _pick_mcc_zipf,
    _random_biz,
    _random_fp,
    _random_geo,
    _random_ip,
    _random_name,
    _uid,
    _MCC_POOL,
)
from backend.schemas.models import (
    Modality,
    PaymentRail,
    Transaction,
    TransactionStatus,
    VectorConfig,
)

# ── Constants ────────────────────────────────────────────────────

_MAX_RING_SIZE = 200
_DEFAULT_RING_SIZE = 30
_DEFAULT_FAN_OUT = 3
_DEFAULT_HOP_DEPTH = 4
_DEFAULT_ACCOUNT_AGE = (7, 90)

TXNS_PER_MONTH_PER_ISSUER = 5  # Avg transactions per month per issuer for nurturing attacks

_PROFILE_SHIFTS = {
    "suppressed": -2.0,
    "normal": 0.0,
    "elevated": 1.0,
    "high_value": 2.5
}

_RAIL_CAPS = {
    PaymentRail.RTP: 10000,
    PaymentRail.P2P: 10000,
    PaymentRail.WIRE: 1000000,
    PaymentRail.CARD_CNP: 25000,
    PaymentRail.CARD_CP: 25000,
    PaymentRail.ACH: 250000,
    PaymentRail.CRYPTO: 5000000
}


# Maps from diverse YAML keys → canonical ring param
_SIZE_KEYS = [
    "accounts_per_network", "intermediate_wallets", "buyer_cluster_size",
    "num_identities", "ring_size",
]
_FAN_KEYS = ["fan_out_per_tx", "issuers_per_identity", "fan_out_ratio"]
_HOP_KEYS = [
    "chain_length", "hops", "consolidation_wallet_hops",
    "supply_chain_depth", "hop_depth",
]
_AGE_KEYS = [
    "mule_account_age_days", "shell_age_days", "account_lifespan_days",
    "account_age_distribution",
]

# ── Parameter extraction ─────────────────────────────────────────


def _first_match(params: dict[str, Any], keys: list[str]) -> Any | None:
    """Return the value of the first key found in *params*."""
    for k in keys:
        if k in params:
            return params[k]
    return None


def _as_int(val: Any, default: int) -> int:
    """Resolve a scalar or ``[lo, hi]`` list to a single int."""
    if val is None:
        return default
    if isinstance(val, list) and len(val) >= 2:
        return random.randint(int(val[0]), int(val[1]))
    return int(val)


def _as_range(val: Any, default: tuple[int, int]) -> tuple[int, int]:
    """Resolve to a ``(lo, hi)`` tuple."""
    if val is None:
        return default
    if isinstance(val, list) and len(val) >= 2:
        return (int(val[0]), int(val[1]))
    v = int(val)
    return (max(1, v // 2), v)


def extract_ring_params(params: dict[str, Any]) -> dict[str, Any]:
    """Derive canonical ring-topology params from any graph vector's YAML.

    Returns
    -------
    dict with keys ``ring_size``, ``fan_out``, ``hop_depth``,
    ``account_age_range`` — all resolved to concrete values.
    """
    ring_size = min(
        max(5, _as_int(_first_match(params, _SIZE_KEYS), _DEFAULT_RING_SIZE)),
        _MAX_RING_SIZE,
    )
    fan_out = max(1, min(
        _as_int(_first_match(params, _FAN_KEYS), _DEFAULT_FAN_OUT),
        10, ring_size - 1,
    ))
    hop_depth = max(2, min(
        _as_int(_first_match(params, _HOP_KEYS), _DEFAULT_HOP_DEPTH),
        ring_size - 1,
    ))
    account_age_range = _as_range(
        _first_match(params, _AGE_KEYS), _DEFAULT_ACCOUNT_AGE,
    )
    return dict(
        ring_size=ring_size, fan_out=fan_out,
        hop_depth=hop_depth, account_age_range=account_age_range,
    )


# ── Topology generation ─────────────────────────────────────────


def _directed_barabasi_albert(
    n: int, m: int, hop_depth: int,
) -> nx.DiGraph:
    """Build a directed Barabási–Albert graph with layered structure.

    Nodes are added in breadth-first layers so that the longest
    directed path from the root is at least *hop_depth*.  Each new
    node creates *m* edges to existing nodes selected via preferential
    attachment (probability ∝ in-degree + 1).

    Parameters
    ----------
    n : Total nodes.
    m : Edges per new node (controls fan-out).
    hop_depth : Target minimum longest-path length from root.
    """
    G = nx.DiGraph()
    if n < 1:
        return G

    # Layer 0: root node
    G.add_node(0)
    layers: list[list[int]] = [[0]]
    node_id = 1

    # Build layered backbone to guarantee hop_depth
    for _depth in range(1, hop_depth + 1):
        if node_id >= n:
            break
        prev_layer = layers[-1]
        new_layer: list[int] = []
        for parent in prev_layer:
            children = max(1, min(m, n - node_id))
            for _ in range(children):
                if node_id >= n:
                    break
                G.add_node(node_id)
                G.add_edge(parent, node_id)
                new_layer.append(node_id)
                node_id += 1
        if new_layer:
            layers.append(new_layer)

    # Fill remaining nodes with preferential attachment
    while node_id < n:
        G.add_node(node_id)
        existing = list(G.nodes())
        existing.remove(node_id)
        weights = np.array([G.in_degree(v) + 1 for v in existing], dtype=float)
        weights /= weights.sum()
        targets_count = min(m, len(existing))
        targets = np.random.choice(
            existing, size=targets_count, replace=False, p=weights,
        )
        for t in targets:
            G.add_edge(node_id, int(t))
        node_id += 1

    # Add cross-layer edges via preferential attachment for realism
    nodes = list(G.nodes())
    n_cross = max(1, len(nodes) // 8)
    for _ in range(n_cross):
        src = random.choice(nodes)
        candidates = [v for v in nodes if v != src and not G.has_edge(src, v)]
        if not candidates:
            continue
        w = np.array([G.in_degree(v) + 1 for v in candidates], dtype=float)
        w /= w.sum()
        tgt = int(np.random.choice(candidates, p=w))
        G.add_edge(src, tgt)

    return G


def generate_ring(config: VectorConfig) -> nx.DiGraph:
    """Build a fraud ring topology from *config.generation_params*.

    Returns a ``DiGraph`` whose nodes carry ``account_id``, ``name``,
    ``ip``, ``geo``, ``fingerprint``, and ``account_age_days``
    attributes.  Edge directions represent fund-flow.
    """
    rp = extract_ring_params(config.generation_params)
    G = _directed_barabasi_albert(
        n=rp["ring_size"], m=rp["fan_out"], hop_depth=rp["hop_depth"],
    )

    age_lo, age_hi = rp["account_age_range"]
    for node in G.nodes():
        G.nodes[node].update(
            account_id=f"ring-{_uid()}",
            name=_random_name(),
            ip=_random_ip(),
            geo=_random_geo(),
            fingerprint=_random_fp(),
            account_age_days=random.randint(age_lo, age_hi),
        )

    return G


# ── Edge → Transaction conversion ───────────────────────────────


def ring_to_transactions(
    ring: nx.DiGraph,
    config: VectorConfig,
    *,
    tabular_engine_module: Any | None = None,
) -> list[Transaction]:
    """Walk every edge and emit a :class:`Transaction`.

    Amounts are drawn from the **legit** rail distribution (not
    fraud-shifted) so that per-node activity is indistinguishable from
    legitimate traffic.  All transactions share one
    ``fraud_campaign_id``.

    Parameters
    ----------
    ring : The directed fraud-ring graph.
    config : Vector config driving rail / amount / currency selection.
    tabular_engine_module :
        Override for the ``tabular_engine`` module (for testing).
        If ``None``, the real module is used.
    """
    rail = _infer_rail(config)
    mu, sigma = _RAIL_AMOUNT_PARAMS[rail]

    # Use YAML amount range if present, otherwise legit log-normal
    amount_range = _extract_amount_range(config.generation_params)
    currency = _extract_currency_from_params(config.generation_params)
    campaign_id = f"camp-graph-{config.vector_id}-{_uid()}"

    # BFS order for coherent timestamps
    roots = [n for n in ring.nodes() if ring.in_degree(n) == 0]
    if not roots:
        roots = [min(ring.nodes())]

    visited_edges: set[tuple] = set()
    edge_order: list[tuple[int, int]] = []
    queue = deque(roots)
    visited_nodes = set(roots)
    while queue:
        node = queue.popleft()
        for succ in ring.successors(node):
            edge = (node, succ)
            if edge not in visited_edges:
                visited_edges.add(edge)
                edge_order.append(edge)
            if succ not in visited_nodes:
                visited_nodes.add(succ)
                queue.append(succ)

    # Pick up any remaining edges (cycles, cross-links)
    for u, v in ring.edges():
        if (u, v) not in visited_edges:
            visited_edges.add((u, v))
            edge_order.append((u, v))

    # Generate timestamps: burst within 1-6 hours, ordered
    n_edges = len(edge_order)
    if n_edges == 0:
        return []

    burst_hours = random.uniform(1, 6)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=random.randint(0, 29), hours=random.randint(6, 20),
    )
    offsets = sorted(np.random.uniform(0, burst_hours * 3600, size=n_edges))
    timestamps = [base + timedelta(seconds=float(o)) for o in offsets]

    mccs = _pick_mcc_zipf(n_edges)
    txns: list[Transaction] = []

    for idx, (u, v) in enumerate(edge_order):
        s = ring.nodes[u]
        r = ring.nodes[v]
        channel, auth = _pick_channel_auth(rail)

        if amount_range:
            amount = round(random.uniform(*amount_range), 2)
        else:
            profile = config.generation_params.get("amount_profile", "normal")
            fraud_shift = _PROFILE_SHIFTS.get(profile, 0.0)
            amount = round(float(np.random.lognormal(mu + fraud_shift * sigma, sigma)), 2)
            
        amount = min(amount, _RAIL_CAPS.get(rail, 50000))

        txns.append(Transaction(
            txn_id=f"txn-{_uid()}",
            timestamp=timestamps[idx],
            sender_id=s["account_id"],
            sender_name=s["name"],
            sender_account=f"ACC-{s['account_id']}",
            sender_device_fingerprint=s["fingerprint"],
            sender_ip=s["ip"],
            sender_geo=s["geo"],
            receiver_id=r["account_id"],
            receiver_name=r["name"],
            receiver_account=f"ACC-{r['account_id']}",
            receiver_mcc=mccs[idx],
            amount=amount,
            currency=currency if currency != "USD" else _pick_currency(),
            payment_rail=rail,
            channel=channel,
            auth_method=auth,
            status=TransactionStatus.APPROVED,
            is_fraud=True,
            fraud_type=config.name,
            fraud_family=config.category,
            fraud_stage="layering",
            fraud_campaign_id=campaign_id,
            metadata={"vector_id": config.vector_id, "ring_edge": f"{u}->{v}"},
        ))

    return txns


# ── Node features ────────────────────────────────────────────────


def compute_node_features(
    ring: nx.DiGraph,
    config: VectorConfig,
) -> dict[str, dict[str, Any]]:
    """Compute and cache structural features for every node.

    Features
    --------
    - ``degree``, ``in_degree``, ``out_degree``
    - ``in_out_ratio``  (in / (out + 1) to avoid div-by-zero)
    - ``louvain_community``  (via python-louvain on the undirected view)
    - ``account_age_days``  (from the ring's node attributes)
    - ``pagerank``

    Returns a dict keyed by ``account_id``.
    """
    # Louvain on undirected projection
    G_undirected = ring.to_undirected()
    partition = community_louvain.best_partition(G_undirected)

    # PageRank on the directed graph
    try:
        pr = nx.pagerank(ring, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        pr = {n: 1.0 / ring.number_of_nodes() for n in ring.nodes()}

    features: dict[str, dict[str, Any]] = {}
    for node in ring.nodes():
        attrs = ring.nodes[node]
        in_deg = ring.in_degree(node)
        out_deg = ring.out_degree(node)
        features[attrs["account_id"]] = {
            "node_id": node,
            "account_id": attrs["account_id"],
            "degree": in_deg + out_deg,
            "in_degree": in_deg,
            "out_degree": out_deg,
            "in_out_ratio": round(in_deg / (out_deg + 1), 4),
            "louvain_community": partition.get(node, -1),
            "account_age_days": attrs.get("account_age_days", 30),
            "pagerank": round(pr.get(node, 0.0), 6),
        }

    return features


# ── Scenario orchestrator ────────────────────────────────────────


def _graph_vectors() -> list[VectorConfig]:
    """Load all graph-modality vectors from vectors.yaml."""
    return [v for v in load_vector_configs() if v.modality == Modality.GRAPH]


def _generate_nurturing_vector(
    config: VectorConfig, budget: int
) -> tuple[list[Transaction], list[dict[str, Any]], dict[str, nx.DiGraph]]:
    """Generate a multi-issuer credit nurturing graph (e.g., IL-001 Synthetic Identity)."""
    gp = config.generation_params
    issuers_per_identity_range = _as_range(gp.get("issuers_per_identity", [3, 5]), (3, 5))
    horizon_months = _as_int(gp.get("bust_out_horizon_months", 12), 12)
    
    avg_issuers = (issuers_per_identity_range[0] + issuers_per_identity_range[1]) / 2.0
    avg_txns_per_id = max(1, int(avg_issuers * horizon_months * TXNS_PER_MONTH_PER_ISSUER))
    
    req_identities = _as_int(gp.get("num_identities", 200), 200)
    actual_num_identities = min(req_identities, max(1, budget // avg_txns_per_id))
    
    all_txns: list[Transaction] = []
    all_features: list[dict[str, Any]] = []
    graphs: dict[str, nx.DiGraph] = {}
    
    rail = _infer_rail(config)
    mu, sigma = _RAIL_AMOUNT_PARAMS.get(rail, (4.5, 1.0))
    currency = _extract_currency_from_params(gp)
    campaign_id = f"camp-graph-{config.vector_id}-{_uid()}"
    
    G = nx.DiGraph()
    issuers = [f"issuer-{_uid()}" for _ in range(10)]
    for iss in issuers:
        G.add_node(iss, account_id=iss, name=_random_name(), ip=_random_ip(), geo=_random_geo(), fingerprint=_random_fp(), account_age_days=365)
        
    for _ in range(actual_num_identities):
        identity_id = f"synth-{_uid()}"
        G.add_node(identity_id, account_id=identity_id, name=_random_name(), ip=_random_ip(), geo=_random_geo(), fingerprint=_random_fp(), account_age_days=horizon_months*30)
        
        n_issuers = random.randint(*issuers_per_identity_range)
        chosen_issuers = random.sample(issuers, min(n_issuers, len(issuers)))
        
        for issuer_id in chosen_issuers:
            G.add_edge(issuer_id, identity_id)  # Credit line flow
            
            n_txns = horizon_months * TXNS_PER_MONTH_PER_ISSUER
            base_time = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=random.randint(0, 100))
            
            for t_idx in range(n_txns):
                profile = gp.get("amount_profile", "normal")
                fraud_shift = _PROFILE_SHIFTS.get(profile, 0.0)
                amount = round(float(np.random.lognormal(mu + fraud_shift * sigma, sigma)), 2)
                amount = min(amount, _RAIL_CAPS.get(rail, 50000))
                
                channel, auth = _pick_channel_auth(rail)
                timestamp = base_time + timedelta(days=t_idx * (30 / TXNS_PER_MONTH_PER_ISSUER))
                
                s = G.nodes[issuer_id]
                r = G.nodes[identity_id]
                all_txns.append(Transaction(
                    txn_id=f"txn-{_uid()}",
                    timestamp=timestamp,
                    sender_id=s["account_id"],
                    sender_name=s["name"],
                    sender_account=f"ACC-{s['account_id']}",
                    sender_device_fingerprint=s["fingerprint"],
                    sender_ip=s["ip"],
                    sender_geo=s["geo"],
                    receiver_id=r["account_id"],
                    receiver_name=r["name"],
                    receiver_account=f"ACC-{r['account_id']}",
                    receiver_mcc="6012",
                    amount=amount,
                    currency=currency,
                    payment_rail=rail,
                    channel=channel,
                    auth_method=auth,
                    status=TransactionStatus.APPROVED,
                    is_fraud=True,
                    fraud_type=config.name,
                    fraud_family=config.category,
                    fraud_stage="nurturing",
                    fraud_campaign_id=campaign_id,
                    metadata={"vector_id": config.vector_id, "nurturing": True},
                ))
                
    if actual_num_identities > 0:
        graphs[campaign_id] = G
        feats = compute_node_features(G, config)
        for feat in feats.values():
            feat["campaign_id"] = campaign_id
            feat["vector_id"] = config.vector_id
        all_features.extend(feats.values())
        
    return all_txns, all_features, graphs


def generate_graph_scenario(
    vectors: list[VectorConfig] | None = None,
    budget_map: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, nx.DiGraph]]:
    """Generate a full graph-fraud scenario.

    Parameters
    ----------
    vectors :
        Graph-modality vector configs.  Defaults to all graph vectors
        from ``vectors.yaml``.
    budget_map :
        Optional dict mapping vector_id to allocated sample count.

    Returns
    -------
    txn_df : pd.DataFrame
        All transactions across all rings, sorted by timestamp.
    node_df : pd.DataFrame
        One row per node with cached structural features.
    graphs : dict[campaign_id, nx.DiGraph]
        Raw ring graphs keyed by campaign ID for visualisation.
    """
    if vectors is None:
        vectors = _graph_vectors()

    all_txns: list[Transaction] = []
    all_features: list[dict[str, Any]] = []
    graphs: dict[str, nx.DiGraph] = {}

    for vec in vectors:
        budget = budget_map.get(vec.vector_id, 30) if budget_map else 30
        if budget == 0:
            continue
            
        if "num_identities" in vec.generation_params and "bust_out_horizon_months" in vec.generation_params:
            # Nurturing mode
            txns, feats, g = _generate_nurturing_vector(vec, budget)
            all_txns.extend(txns)
            all_features.extend(feats)
            graphs.update(g)
        else:
            # Ring mode
            current_txns = 0
            while current_txns < budget:
                ring = generate_ring(vec)
                txns = ring_to_transactions(ring, vec)

                if not txns:
                    break

                campaign_id = txns[0].fraud_campaign_id
                assert campaign_id is not None

                all_txns.extend(txns)
                graphs[campaign_id] = ring

                feats = compute_node_features(ring, vec)
                for feat in feats.values():
                    feat["campaign_id"] = campaign_id
                    feat["vector_id"] = vec.vector_id
                all_features.extend(feats.values())
                
                current_txns += len(txns)

    # Build DataFrames
    txn_rows = [t.model_dump() for t in all_txns]
    txn_df = pd.DataFrame(txn_rows)
    if not txn_df.empty:
        txn_df.sort_values("timestamp", inplace=True)
        txn_df.reset_index(drop=True, inplace=True)

    node_df = pd.DataFrame(all_features)

    return txn_df, node_df, graphs
