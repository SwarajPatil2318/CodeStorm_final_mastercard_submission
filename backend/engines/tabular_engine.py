"""Tabular transaction generation engine.

Generates realistic legitimate and fraudulent transaction datasets
driven entirely by :class:`VectorConfig` generation parameters —
no per-vector-ID branching logic.
"""

from __future__ import annotations

import hashlib

import random
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from backend.config.loader import load_vector_configs
from backend.schemas.models import (
    AuthMethod,
    Channel,
    GeoLocation,
    Modality,
    PaymentRail,
    Transaction,
    TransactionStatus,
    VectorConfig,
)

# ── Constants ────────────────────────────────────────────

# Log-normal (mu, sigma) on log-USD by payment rail
_RAIL_AMOUNT_PARAMS: dict[PaymentRail, tuple[float, float]] = {
    PaymentRail.CARD_CP: (3.4, 0.9),
    PaymentRail.CARD_CNP: (3.6, 1.0),
    PaymentRail.ACH: (6.5, 1.2),
    PaymentRail.WIRE: (8.5, 1.5),
    PaymentRail.RTP: (5.5, 1.0),
    PaymentRail.CHECK: (7.0, 1.3),
    PaymentRail.P2P: (3.0, 1.2),
    PaymentRail.CRYPTO: (6.0, 2.0),
}

_RAIL_CAPS: dict[PaymentRail, int] = {
    PaymentRail.RTP: 10000,
    PaymentRail.P2P: 10000,
    PaymentRail.WIRE: 1000000,
    PaymentRail.CARD_CNP: 25000,
    PaymentRail.CARD_CP: 25000,
    PaymentRail.ACH: 250000,
    PaymentRail.CRYPTO: 5000000,
}

# Rail → typical (channel, auth) pairs
_RAIL_DEFAULTS: dict[PaymentRail, list[tuple[Channel, AuthMethod]]] = {
    PaymentRail.CARD_CP: [(Channel.BRANCH, AuthMethod.NONE), (Channel.ATM, AuthMethod.NONE)],
    PaymentRail.CARD_CNP: [(Channel.ONLINE, AuthMethod.PASSWORD), (Channel.MOBILE, AuthMethod.MFA)],
    PaymentRail.ACH: [(Channel.API, AuthMethod.MFA), (Channel.ONLINE, AuthMethod.PASSWORD)],
    PaymentRail.WIRE: [(Channel.BRANCH, AuthMethod.MFA), (Channel.API, AuthMethod.MFA)],
    PaymentRail.RTP: [(Channel.MOBILE, AuthMethod.MFA), (Channel.API, AuthMethod.MFA)],
    PaymentRail.CHECK: [(Channel.BRANCH, AuthMethod.NONE), (Channel.ATM, AuthMethod.NONE)],
    PaymentRail.P2P: [(Channel.MOBILE, AuthMethod.BIOMETRIC), (Channel.ONLINE, AuthMethod.PASSWORD)],
    PaymentRail.CRYPTO: [(Channel.ONLINE, AuthMethod.PASSWORD), (Channel.API, AuthMethod.MFA)],
}

# Category string → default PaymentRail for fraud campaigns
_CATEGORY_RAIL: dict[str, PaymentRail] = {
    "Identity Layer": PaymentRail.CARD_CNP,
    "Card-Present & Contactless": PaymentRail.CARD_CP,
    "Card-Not-Present & E-Commerce": PaymentRail.CARD_CNP,
    "Real-Time & Faster Payment Rails": PaymentRail.RTP,
    "Business Payments & B2B Rails": PaymentRail.ACH,
    "Crypto & Digital Asset Payments": PaymentRail.CRYPTO,
    "Document & Artifact Forgery": PaymentRail.CHECK,
    "Meta-Attacks on AI Defenses": PaymentRail.CARD_CNP,
    "Fraud Infrastructure as a Service": PaymentRail.CARD_CNP,
    "Cross-Cutting Vulnerabilities": PaymentRail.CARD_CNP,
    "Social Engineering & Human Channel": PaymentRail.RTP,
}

# Top MCCs by real-world transaction volume (used for Zipf)
_MCC_POOL = [
    "5411", "5812", "5541", "5311", "5912", "5999", "5814", "5651",
    "5732", "5944", "7011", "4121", "8011", "8021", "5947", "4511",
    "7512", "5722", "5942", "7832", "5462", "5691", "5661", "5621",
    "5331", "5200", "5941", "5655", "5300", "5921",
]

# Relative hourly transaction rate (diurnal curve, index = hour 0-23)
_DIURNAL = np.array([
    0.02, 0.01, 0.01, 0.01, 0.02, 0.03,   # 00-05
    0.05, 0.08, 0.10, 0.12, 0.13, 0.12,   # 06-11
    0.11, 0.10, 0.09, 0.09, 0.10, 0.11,   # 12-17
    0.12, 0.11, 0.09, 0.07, 0.05, 0.03,   # 18-23
], dtype=float)
_DIURNAL /= _DIURNAL.sum()

_LEGIT_RAIL_WEIGHTS = [0.25, 0.25, 0.15, 0.05, 0.10, 0.05, 0.10, 0.05]
_LEGIT_RAILS = list(PaymentRail)

_CURRENCY_WEIGHTS = {"USD": 0.70, "EUR": 0.12, "GBP": 0.08, "CAD": 0.04,
                     "AUD": 0.03, "JPY": 0.03}

_FIRST = ["James", "Mary", "John", "Patricia", "Robert", "Jennifer",
          "Michael", "Linda", "David", "Elizabeth", "William", "Barbara",
          "Carlos", "Aisha", "Wei", "Priya", "Olga", "Ahmed", "Yuki", "Anna"]
_LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
         "Miller", "Davis", "Rodriguez", "Martinez", "Lee", "Kim",
         "Patel", "Chen", "Okafor", "Müller", "Tanaka", "Singh", "Ali", "Wang"]
_BIZ = ["QuickMart", "FreshGrocers", "TechWorld", "CaféBlend", "AutoParts+",
        "HealthRx", "BookNook", "GasGo", "StyleHub", "PetCentral",
        "CloudServ", "AirTravel", "FoodDash", "HomeDepotX", "ElectroBuy"]

# ── Helpers ──────────────────────────────────────────────


def _uid() -> str:
    return hashlib.md5(random.randbytes(16)).hexdigest()[:12]


def _random_name() -> str:
    return f"{random.choice(_FIRST)} {random.choice(_LAST)}"


def _random_biz() -> str:
    return f"{random.choice(_BIZ)} #{random.randint(100, 999)}"


def _random_geo() -> GeoLocation:
    return GeoLocation(
        lat=round(np.random.uniform(-60, 70), 4),
        long=round(np.random.uniform(-130, 150), 4),
    )


def _random_ip() -> str:
    return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"


def _random_fp() -> str:
    return hashlib.md5(random.randbytes(8)).hexdigest()[:16]


def _pick_mcc_zipf(n: int) -> list[str]:
    """Draw *n* MCCs following a Zipf-like distribution."""
    ranks = np.arange(1, len(_MCC_POOL) + 1, dtype=float)
    weights = 1.0 / np.power(ranks, 1.2)
    weights /= weights.sum()
    indices = np.random.choice(len(_MCC_POOL), size=n, p=weights)
    return [_MCC_POOL[i] for i in indices]


def _diurnal_timestamps(n: int, base: datetime | None = None,
                        span_days: int = 7) -> list[datetime]:
    """Generate *n* timestamps with diurnal Poisson pattern."""
    base = base or datetime(2026, 1, 1, tzinfo=timezone.utc)
    hours = np.random.choice(24, size=n, p=_DIURNAL)
    days = np.random.randint(0, span_days, size=n)
    minutes = np.random.randint(0, 60, size=n)
    seconds = np.random.randint(0, 60, size=n)
    stamps = [
        base + timedelta(days=int(d), hours=int(h), minutes=int(m), seconds=int(s))
        for d, h, m, s in zip(days, hours, minutes, seconds)
    ]
    stamps.sort()
    return stamps


def _pick_currency() -> str:
    return random.choices(list(_CURRENCY_WEIGHTS.keys()),
                          weights=list(_CURRENCY_WEIGHTS.values()))[0]


# ── Amount / rail extraction from generation_params ──────


def _extract_amount_range(params: dict[str, Any]) -> tuple[float, float] | None:
    """Scan params for any amount-like key with a [min, max] list."""
    for key, val in params.items():
        if ("amount" in key or "price" in key) and isinstance(val, list) and len(val) == 2:
            return (float(val[0]), float(val[1]))
    return None


def _extract_currency_from_params(params: dict[str, Any]) -> str:
    """Infer currency from param-key suffixes."""
    for key in params:
        if "amount" in key or "price" in key:
            if "_eur" in key:
                return "EUR"
            if "_gbp" in key:
                return "GBP"
    return "USD"


def _infer_rail(config: VectorConfig) -> PaymentRail:
    """Derive payment rail from category (no per-vector branching)."""
    return _CATEGORY_RAIL.get(config.category, PaymentRail.CARD_CNP)


def _pick_channel_auth(rail: PaymentRail) -> tuple[Channel, AuthMethod]:
    """Pick a channel/auth pair typical for *rail*."""
    pairs = _RAIL_DEFAULTS.get(rail, [(Channel.ONLINE, AuthMethod.PASSWORD)])
    return random.choice(pairs)


# ═════════════════════════════════════════════════════════
# Core API
# ═════════════════════════════════════════════════════════


def simulate_legit_background(n: int) -> list[Transaction]:
    """Generate *n* legitimate transactions with realistic distributions.

    - **Amounts**: log-normal, parameters vary by payment rail.
    - **MCCs**: Zipf-distributed over a 30-MCC pool.
    - **Timestamps**: Poisson arrivals with a diurnal peak pattern.
    - **Currency / channel / auth**: weighted mixes.
    """
    rails = random.choices(_LEGIT_RAILS, weights=_LEGIT_RAIL_WEIGHTS, k=n)
    mccs = _pick_mcc_zipf(n)
    timestamps = _diurnal_timestamps(n)

    txns: list[Transaction] = []
    for i in range(n):
        rail = rails[i]
        mu, sigma = _RAIL_AMOUNT_PARAMS[rail]
        amount = round(float(np.random.lognormal(mu, sigma)), 2)
        amount = min(amount, _RAIL_CAPS.get(rail, 50000))
        channel, auth = _pick_channel_auth(rail)
        txns.append(Transaction(
            txn_id=f"txn-{_uid()}",
            timestamp=timestamps[i],
            sender_id=f"usr-{_uid()}",
            sender_name=_random_name(),
            sender_account=f"ACC-{_uid()}",
            sender_device_fingerprint=_random_fp(),
            sender_ip=_random_ip(),
            sender_geo=_random_geo(),
            receiver_id=f"merch-{_uid()}",
            receiver_name=_random_biz(),
            receiver_account=f"MACC-{_uid()}",
            receiver_mcc=mccs[i],
            amount=amount,
            currency=_pick_currency(),
            payment_rail=rail,
            channel=channel,
            auth_method=auth,
            status=TransactionStatus.APPROVED,
            is_fraud=False,
        ))
    return txns


def simulate_campaign(config: VectorConfig, n: int) -> list[Transaction]:
    """Generate *n* fraudulent transactions driven by *config.generation_params*.

    Behaviour varies across vectors **only** because their YAML params differ:
    - Amount range extracted from any ``*amount*`` / ``*price*`` param key.
    - Payment rail inferred from ``config.category`` via a lookup table.
    - Channel & auth method derived from the rail.
    - Currency inferred from param-key suffix (``_eur`` → EUR, etc.).

    When no explicit amount range is declared in the YAML params, amounts
    are drawn from a **fraud-shifted** log-normal: the rail's base μ is
    increased by 1.5 σ and σ is widened by 1.4×.  This prevents fraud
    transactions from being statistically indistinguishable from legit
    traffic on the same rail.
    """
    params = config.generation_params
    rail = _infer_rail(config)
    amount_range = _extract_amount_range(params)
    currency = _extract_currency_from_params(params)
    campaign_id = f"camp-{config.vector_id}-{_uid()}"

    # Fraud timestamps: compressed burst within 1-4 hours
    burst_hours = random.uniform(1, 4)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=random.randint(0, 6), hours=random.randint(6, 20)
    )
    offsets = sorted(np.random.uniform(0, burst_hours * 3600, size=n))
    timestamps = [base + timedelta(seconds=float(o)) for o in offsets]

    txns: list[Transaction] = []
    # Reuse a small pool of sender identities (fraud rings are few actors)
    ring_size = max(1, min(n, random.randint(2, 8)))
    senders = [
        {"id": f"fusr-{_uid()}", "name": _random_name(),
         "account": f"FACC-{_uid()}", "fp": _random_fp(),
         "ip": _random_ip(), "geo": _random_geo()}
        for _ in range(ring_size)
    ]

    for i in range(n):
        sender = senders[i % ring_size]
        channel, auth = _pick_channel_auth(rail)

        if amount_range:
            amount = round(random.uniform(*amount_range), 2)
        else:
            # Fraud-shifted log-normal based on profile
            _PROFILE_SHIFTS = {
                "suppressed": -2.0,
                "normal": 0.0,
                "elevated": 1.0,
                "high_value": 2.5
            }
            profile = params.get("amount_profile", "normal")
            fraud_shift = _PROFILE_SHIFTS.get(profile, 0.0)
            
            mu, sigma = _RAIL_AMOUNT_PARAMS[rail]
            fraud_mu = mu + fraud_shift * sigma
            fraud_sigma = sigma * 1.4 if profile != "normal" else sigma
            amount = round(float(np.random.lognormal(fraud_mu, fraud_sigma)), 2)

        amount = min(amount, _RAIL_CAPS.get(rail, 50000))

        txns.append(Transaction(
            txn_id=f"txn-{_uid()}",
            timestamp=timestamps[i],
            sender_id=sender["id"],
            sender_name=sender["name"],
            sender_account=sender["account"],
            sender_device_fingerprint=sender["fp"],
            sender_ip=sender["ip"],
            sender_geo=sender["geo"],
            receiver_id=f"drop-{_uid()}",
            receiver_name=_random_biz(),
            receiver_account=f"DROP-{_uid()}",
            receiver_mcc=random.choice(_MCC_POOL[:10]),
            amount=amount,
            currency=currency,
            payment_rail=rail,
            channel=channel,
            auth_method=auth,
            status=random.choice([TransactionStatus.APPROVED,
                                  TransactionStatus.FLAGGED]),
            is_fraud=True,
            fraud_type=config.name,
            fraud_family=config.category,
            fraud_stage="execution",
            fraud_campaign_id=campaign_id,
            metadata={"vector_id": config.vector_id},
        ))
    return txns


# Engine callable type (extension point for multi-engine blending)
CampaignEngine = Callable[[VectorConfig, int], list[Transaction]]


def generate_scenario(
    name: str,
    vectors: list[VectorConfig],
    total_n: int,
    fraud_rate: float = 0.02,
    *,
    campaign_engine: CampaignEngine | None = None,
) -> pd.DataFrame:
    """Blend legitimate background + weighted fraud campaigns.

    Parameters
    ----------
    name:
        Human-readable scenario label (stored in the ``scenario`` column).
    vectors:
        Attack vectors to draw fraud from.  Fraud volume is spread
        proportionally to each vector's ``expected_difficulty``.
    total_n:
        Total rows in the output DataFrame.
    fraud_rate:
        Target proportion of fraudulent transactions.
    campaign_engine:
        Optional override for :func:`simulate_campaign`.  Pass a
        multi-engine dispatcher here for cross-modality scenarios
        (e.g. ``genai_emergence``).
    """
    engine = campaign_engine or simulate_campaign

    n_fraud = max(1, int(total_n * fraud_rate))
    n_legit = total_n - n_fraud

    # Distribute fraud across vectors weighted by difficulty
    weights = np.array([v.expected_difficulty for v in vectors], dtype=float)
    if weights.sum() == 0:
        weights = np.ones(len(vectors))
    weights /= weights.sum()
    per_vector = np.round(weights * n_fraud).astype(int)
    # Fix rounding so total matches
    diff = n_fraud - per_vector.sum()
    if diff != 0:
        per_vector[np.argmax(per_vector)] += diff

    all_txns: list[Transaction] = simulate_legit_background(n_legit)
    for vec, count in zip(vectors, per_vector):
        if count > 0:
            all_txns.extend(engine(vec, int(count)))

    rows = [t.model_dump() for t in all_txns]
    df = pd.DataFrame(rows)
    df["scenario"] = name
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ═════════════════════════════════════════════════════════
# Preset Scenarios
# ═════════════════════════════════════════════════════════


def _tabular_vectors() -> list[VectorConfig]:
    """Load all tabular-modality vectors from vectors.yaml."""
    return [v for v in load_vector_configs() if v.modality == Modality.TABULAR]


def _vectors_by_category_prefix(*prefixes: str) -> list[VectorConfig]:
    """Load tabular vectors whose category starts with any of *prefixes*."""
    all_vecs = _tabular_vectors()
    return [v for v in all_vecs
            if any(v.category.startswith(p) for p in prefixes)]


def preset_real_world() -> pd.DataFrame:
    """100 k txns, ~2 % fraud across all payment rails."""
    return generate_scenario("real_world", _tabular_vectors(),
                             total_n=100_000, fraud_rate=0.02)


def preset_rtp_stress_test() -> pd.DataFrame:
    """50 k txns, concentrated RTP / faster-payment fraud."""
    vecs = _vectors_by_category_prefix("Real-Time")
    if not vecs:
        vecs = _tabular_vectors()
    return generate_scenario("rtp_stress_test", vecs,
                             total_n=50_000, fraud_rate=0.05)


def preset_genai_emergence(
    extra_engines: dict[Modality, CampaignEngine] | None = None,
) -> pd.DataFrame:
    """75 k txns, elevated deepfake / prompt-injection density.

    **Extension point**: pass *extra_engines* mapping non-tabular
    modalities to their campaign generators.  When set, vectors of
    those modalities are included and dispatched to the matching
    engine.  When ``None`` only tabular vectors are used.
    """
    all_configs = load_vector_configs()

    # Always include tabular + meta-attack vectors
    target_categories = {"Meta-Attacks on AI Defenses",
                         "Identity Layer", "Cross-Cutting Vulnerabilities"}
    vecs = [v for v in all_configs
            if v.modality == Modality.TABULAR
            or v.category in target_categories]

    # Multi-engine dispatcher when extra engines are provided
    def _dispatch(cfg: VectorConfig, n: int) -> list[Transaction]:
        if extra_engines and cfg.modality in extra_engines:
            return extra_engines[cfg.modality](cfg, n)
        return simulate_campaign(cfg, n)

    return generate_scenario("genai_emergence", vecs,
                             total_n=75_000, fraud_rate=0.04,
                             campaign_engine=_dispatch)
