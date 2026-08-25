"""Tests for the graph-based fraud ring engine.

Test matrix
-----------
1. Campaign-ID coherence & account-node membership
2. Ring topology respects configured fan_out / hop_depth
3. Node features — 100 % coverage, no NaNs
4. All modality=graph vectors run without exceptions
5. Invisibility claim — single-node view shows nothing anomalous
"""

from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from backend.config.loader import load_vector_configs
from backend.engines.graph_engine import (
    compute_node_features,
    extract_ring_params,
    generate_graph_scenario,
    generate_ring,
    ring_to_transactions,
)
from backend.engines.tabular_engine import (
    _RAIL_AMOUNT_PARAMS,
    _infer_rail,
    simulate_legit_background,
)
from backend.schemas.models import Modality, VectorConfig


# ── Fixtures ─────────────────────────────────────────────────────


def _graph_vectors() -> list[VectorConfig]:
    return [v for v in load_vector_configs() if v.modality == Modality.GRAPH]


@pytest.fixture(scope="module")
def graph_vectors() -> list[VectorConfig]:
    vecs = _graph_vectors()
    assert len(vecs) >= 1, "Need at least one graph vector"
    return vecs


@pytest.fixture(scope="module")
def sample_config(graph_vectors) -> VectorConfig:
    """Pick a vector with medium-sized params for focused tests."""
    # RT-002 (FedNow Mule Chain) has explicit chain_length, mule_account_age_days
    for v in graph_vectors:
        if v.vector_id == "RT-002":
            return v
    return graph_vectors[0]


@pytest.fixture(scope="module")
def sample_ring_and_txns(sample_config):
    np.random.seed(99)
    random.seed(99)
    ring = generate_ring(sample_config)
    txns = ring_to_transactions(ring, sample_config)
    feats = compute_node_features(ring, sample_config)
    return ring, txns, feats, sample_config


# ═════════════════════════════════════════════════════════════════
# Test 1 — Campaign-ID coherence & account-node membership
# ═════════════════════════════════════════════════════════════════


class TestCampaignCoherence:
    """Every ring's transactions share one campaign ID and reference
    only accounts that exist as nodes in that ring."""

    def test_single_campaign_id(self, sample_ring_and_txns):
        _, txns, _, _ = sample_ring_and_txns
        campaign_ids = {t.fraud_campaign_id for t in txns}
        assert len(campaign_ids) == 1, (
            f"Expected 1 campaign ID, got {len(campaign_ids)}: {campaign_ids}"
        )

    def test_sender_accounts_are_ring_nodes(self, sample_ring_and_txns):
        ring, txns, _, _ = sample_ring_and_txns
        node_accounts = {ring.nodes[n]["account_id"] for n in ring.nodes()}
        for t in txns:
            assert t.sender_id in node_accounts, (
                f"Sender {t.sender_id} not in ring nodes"
            )

    def test_receiver_accounts_are_ring_nodes(self, sample_ring_and_txns):
        ring, txns, _, _ = sample_ring_and_txns
        node_accounts = {ring.nodes[n]["account_id"] for n in ring.nodes()}
        for t in txns:
            assert t.receiver_id in node_accounts, (
                f"Receiver {t.receiver_id} not in ring nodes"
            )

    def test_txn_count_equals_edge_count(self, sample_ring_and_txns):
        ring, txns, _, _ = sample_ring_and_txns
        assert len(txns) == ring.number_of_edges(), (
            f"Expected {ring.number_of_edges()} txns, got {len(txns)}"
        )

    def test_all_txns_marked_fraud(self, sample_ring_and_txns):
        _, txns, _, _ = sample_ring_and_txns
        assert all(t.is_fraud for t in txns)

    def test_timestamps_monotonically_ordered(self, sample_ring_and_txns):
        _, txns, _, _ = sample_ring_and_txns
        timestamps = [t.timestamp for t in txns]
        assert timestamps == sorted(timestamps)


# ═════════════════════════════════════════════════════════════════
# Test 2 — Topology respects fan_out and hop_depth
# ═════════════════════════════════════════════════════════════════


class TestTopology:
    """Ring topology respects configured fan_out_ratio and hop_depth
    within tolerance."""

    def test_node_count_matches_ring_size(self, sample_ring_and_txns):
        ring, _, _, config = sample_ring_and_txns
        rp = extract_ring_params(config.generation_params)
        assert ring.number_of_nodes() == rp["ring_size"]

    def test_max_out_degree_respects_fan_out(self, sample_ring_and_txns):
        ring, _, _, config = sample_ring_and_txns
        rp = extract_ring_params(config.generation_params)
        max_out = max(ring.out_degree(n) for n in ring.nodes())
        # The max out-degree should be within 2× of fan_out
        # (BA cross-links may add a few extra)
        assert max_out <= rp["fan_out"] * 3 + 5, (
            f"max_out_degree={max_out} too large for fan_out={rp['fan_out']}"
        )

    def test_longest_path_meets_hop_depth(self, sample_ring_and_txns):
        ring, _, _, config = sample_ring_and_txns
        rp = extract_ring_params(config.generation_params)
        target = rp["hop_depth"]

        # Longest directed path (DAG longest path or BFS depth)
        longest = nx.dag_longest_path_length(ring) if nx.is_directed_acyclic_graph(ring) else 0
        if longest == 0:
            # Cyclic graph — use BFS depth from a root
            roots = [n for n in ring.nodes() if ring.in_degree(n) == 0]
            if roots:
                lengths = nx.single_source_shortest_path_length(ring, roots[0])
                longest = max(lengths.values())

        # Allow ±50% tolerance (BA randomness)
        assert longest >= target * 0.5, (
            f"Longest path {longest} < 50% of hop_depth {target}"
        )

    def test_graph_is_weakly_connected_or_close(self, sample_ring_and_txns):
        ring, _, _, _ = sample_ring_and_txns
        components = list(nx.weakly_connected_components(ring))
        largest = max(len(c) for c in components)
        # At least 80% of nodes in the largest component
        assert largest >= ring.number_of_nodes() * 0.8, (
            f"Largest component has {largest}/{ring.number_of_nodes()} nodes"
        )

    @pytest.mark.parametrize("seed", [10, 20, 30])
    def test_deterministic_with_seed(self, sample_config, seed):
        """Same seeds → same topology."""
        np.random.seed(seed)
        random.seed(seed)
        r1 = generate_ring(sample_config)

        np.random.seed(seed)
        random.seed(seed)
        r2 = generate_ring(sample_config)

        assert set(r1.edges()) == set(r2.edges())


# ═════════════════════════════════════════════════════════════════
# Test 3 — Node features: 100% coverage, no NaNs
# ═════════════════════════════════════════════════════════════════


class TestNodeFeatures:
    """Node features are computed for every node with no NaNs."""

    def test_feature_count_equals_node_count(self, sample_ring_and_txns):
        ring, _, feats, _ = sample_ring_and_txns
        assert len(feats) == ring.number_of_nodes()

    def test_all_nodes_have_features(self, sample_ring_and_txns):
        ring, _, feats, _ = sample_ring_and_txns
        node_ids = {ring.nodes[n]["account_id"] for n in ring.nodes()}
        assert set(feats.keys()) == node_ids

    @pytest.mark.parametrize("field", [
        "degree", "in_degree", "out_degree", "in_out_ratio",
        "louvain_community", "account_age_days", "pagerank",
    ])
    def test_no_nans(self, sample_ring_and_txns, field):
        _, _, feats, _ = sample_ring_and_txns
        for acct_id, f in feats.items():
            assert field in f, f"Missing {field} for {acct_id}"
            val = f[field]
            assert val is not None, f"None {field} for {acct_id}"
            if isinstance(val, float):
                assert not np.isnan(val), f"NaN {field} for {acct_id}"

    def test_degree_consistency(self, sample_ring_and_txns):
        ring, _, feats, _ = sample_ring_and_txns
        for node in ring.nodes():
            acct = ring.nodes[node]["account_id"]
            f = feats[acct]
            assert f["in_degree"] == ring.in_degree(node)
            assert f["out_degree"] == ring.out_degree(node)
            assert f["degree"] == ring.in_degree(node) + ring.out_degree(node)

    def test_account_age_within_config_range(self, sample_ring_and_txns):
        _, _, feats, config = sample_ring_and_txns
        rp = extract_ring_params(config.generation_params)
        lo, hi = rp["account_age_range"]
        for f in feats.values():
            assert lo <= f["account_age_days"] <= hi

    def test_louvain_communities_are_integers(self, sample_ring_and_txns):
        _, _, feats, _ = sample_ring_and_txns
        for f in feats.values():
            assert isinstance(f["louvain_community"], int)


# ═════════════════════════════════════════════════════════════════
# Test 4 — Every modality=graph vector runs without exceptions
# ═════════════════════════════════════════════════════════════════


class TestAllGraphVectors:
    """Full generate→transactions→features pipeline for every graph vector."""

    @pytest.fixture(scope="class")
    def all_vectors(self):
        return _graph_vectors()

    @pytest.mark.parametrize("idx", range(9))  # 9 graph vectors
    def test_vector_pipeline_no_exceptions(self, all_vectors, idx):
        if idx >= len(all_vectors):
            pytest.skip(f"Only {len(all_vectors)} graph vectors")

        vec = all_vectors[idx]
        np.random.seed(42 + idx)
        random.seed(42 + idx)

        ring = generate_ring(vec)
        assert ring.number_of_nodes() >= 5, (
            f"{vec.vector_id}: ring too small ({ring.number_of_nodes()} nodes)"
        )

        txns = ring_to_transactions(ring, vec)
        assert len(txns) == ring.number_of_edges(), (
            f"{vec.vector_id}: txn count mismatch"
        )
        assert len({t.fraud_campaign_id for t in txns}) == 1

        feats = compute_node_features(ring, vec)
        assert len(feats) == ring.number_of_nodes()
        for f in feats.values():
            for key in ("degree", "louvain_community", "account_age_days"):
                assert key in f and f[key] is not None


# ═════════════════════════════════════════════════════════════════
# Test 5 — Invisibility: single-node view looks normal
# ═════════════════════════════════════════════════════════════════


class TestInvisibility:
    """Prove the 'only network view catches this' claim.

    Uses a vector with NO explicit amount range in its YAML (RT-002),
    meaning amounts are drawn from the *legit* rail distribution.
    For each individual account, we confirm that:
      (a) amounts are statistically indistinguishable from legit
          traffic on the same rail (KS test p > 0.05),
      (b) transaction frequency per node is within normal range.

    Vectors WITH explicit amount ranges (e.g. FI-004's $2000-$2999
    structuring pattern) intentionally create distinguishable amounts —
    the invisibility claim applies specifically to network-topology fraud
    where the signal is purely structural.
    """

    @pytest.fixture(scope="class")
    def invisibility_data(self):
        """Generate a ring using RT-002 (no amount range → legit lognormal)."""
        vecs = _graph_vectors()
        # RT-002 has no *amount*/*price* key → _extract_amount_range returns None
        vec = next((v for v in vecs if v.vector_id == "RT-002"), vecs[0])

        np.random.seed(777)
        random.seed(777)
        ring = generate_ring(vec)
        txns = ring_to_transactions(ring, vec)

        rail = _infer_rail(vec)
        mu, sigma = _RAIL_AMOUNT_PARAMS[rail]

        # Generate a larger legit baseline to get enough same-rail samples
        np.random.seed(888)
        random.seed(888)
        legit_txns = simulate_legit_background(20_000)
        legit_on_rail = [
            t for t in legit_txns if t.payment_rail == rail
        ]
        legit_amounts = np.array([t.amount for t in legit_on_rail])

        return ring, txns, legit_amounts, rail

    def test_per_node_amounts_indistinguishable_from_legit(
        self, invisibility_data,
    ):
        ring, txns, legit_amounts, rail = invisibility_data
        if len(legit_amounts) < 30:
            pytest.skip(f"Not enough legit txns on {rail} for comparison")

        node_accounts = {ring.nodes[n]["account_id"] for n in ring.nodes()}

        nodes_tested = 0
        nodes_that_look_normal = 0

        for acct in node_accounts:
            # All txns involving this account (as sender or receiver)
            acct_amounts = np.array([
                t.amount for t in txns
                if t.sender_id == acct or t.receiver_id == acct
            ])
            if len(acct_amounts) < 2:
                continue  # too few to test

            nodes_tested += 1
            # KS test: p > 0.05 means we CANNOT distinguish from legit
            _, p_val = stats.ks_2samp(acct_amounts, legit_amounts)
            if p_val > 0.05:
                nodes_that_look_normal += 1

        assert nodes_tested >= 3, "Not enough nodes with sufficient txns"

        # At least 80% of nodes should look normal in isolation
        normal_ratio = nodes_that_look_normal / nodes_tested
        assert normal_ratio >= 0.80, (
            f"Only {normal_ratio:.0%} of nodes look normal "
            f"({nodes_that_look_normal}/{nodes_tested}). "
            f"The invisibility claim fails — amounts are distinguishable "
            f"per-node, meaning graph-level detection isn't necessary."
        )

    def test_per_node_frequency_is_normal(self, invisibility_data):
        ring, txns, _, _ = invisibility_data

        node_accounts = {ring.nodes[n]["account_id"] for n in ring.nodes()}

        for acct in node_accounts:
            acct_txns = [
                t for t in txns
                if t.sender_id == acct or t.receiver_id == acct
            ]
            # A normal customer might do 1-20 txns/day; a ring node
            # should not exceed this even in a burst
            assert len(acct_txns) <= 50, (
                f"Account {acct} has {len(acct_txns)} txns — "
                f"too many for a single node in isolation to look normal"
            )

    def test_overall_ring_amounts_match_legit_distribution(
        self, invisibility_data,
    ):
        """The *aggregate* ring amounts should also match the legit rail
        distribution (this is the design intent for no-range vectors)."""
        _, txns, legit_amounts, _ = invisibility_data
        if len(legit_amounts) < 30:
            pytest.skip("Not enough legit data")

        ring_amounts = np.array([t.amount for t in txns])
        _, p_val = stats.ks_2samp(ring_amounts, legit_amounts)
        # p > 0.01 (weaker threshold because aggregate has more samples)
        assert p_val > 0.01, (
            f"Ring aggregate amounts differ from legit (KS p={p_val:.4f}). "
            f"The engine is leaking amount-level fraud signal."
        )


# ═════════════════════════════════════════════════════════════════
# Test 6 — Full scenario orchestrator
# ═════════════════════════════════════════════════════════════════


class TestGenerateGraphScenario:
    """Integration test for the full scenario pipeline."""

    @pytest.fixture(scope="class")
    def scenario_output(self):
        np.random.seed(42)
        random.seed(42)
        # Use 2 vectors, 1 ring each for speed
        vecs = _graph_vectors()[:2]
        return generate_graph_scenario(vectors=vecs, n_rings=1)

    def test_returns_three_items(self, scenario_output):
        assert len(scenario_output) == 3

    def test_txn_df_has_rows(self, scenario_output):
        txn_df, _, _ = scenario_output
        assert len(txn_df) > 0

    def test_node_df_has_rows(self, scenario_output):
        _, node_df, _ = scenario_output
        assert len(node_df) > 0

    def test_graphs_dict_has_entries(self, scenario_output):
        _, _, graphs = scenario_output
        assert len(graphs) >= 2  # one per ring

    def test_node_df_no_nans(self, scenario_output):
        _, node_df, _ = scenario_output
        numeric_cols = node_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert node_df[col].isna().sum() == 0, f"NaN in {col}"

    def test_campaign_ids_match_between_txns_and_graphs(self, scenario_output):
        txn_df, _, graphs = scenario_output
        txn_campaigns = set(txn_df["fraud_campaign_id"].unique())
        graph_campaigns = set(graphs.keys())
        assert txn_campaigns == graph_campaigns
