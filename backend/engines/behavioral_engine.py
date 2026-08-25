"""Behavioral session-level fraud engine.

Generates per-account behavioral baselines (typing cadence, geo,
session length, login-hour distribution, etc.) and produces sessions
that sample from these baselines — with realistic noise for legit
activity, and *targeted* perturbation on specific dimensions for
fraud activity.

Key design principle: fraud sessions deviate **only** on the
dimensions named in ``config.generation_params.perturbed_dimensions``
by exactly ``deviation_magnitude`` standard deviations.  Unperturbed
dimensions remain at baseline + normal noise, proving the
perturbation is targeted, not global.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np
import pandas as pd

from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality, VectorConfig

# ── Feature dimensions ───────────────────────────────────────────

# All behavioral features with their baseline generation parameters
# (mean_range, std_range) — used by generate_baseline
_FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "typing_cadence": {
        "mean_range": (80, 200),     # ms between keystrokes
        "std_range": (10, 40),
    },
    "mouse_entropy": {
        "mean_range": (3.0, 7.0),    # bits of mouse-movement entropy
        "std_range": (0.3, 1.0),
    },
    "session_length": {
        "mean_range": (120, 1800),   # seconds
        "std_range": (30, 300),
    },
    "login_hour": {
        "mean_range": (8, 18),       # hour of day (24h)
        "std_range": (1.5, 3.0),
    },
    "geo_lat": {
        "mean_range": (-50, 60),
        "std_range": (0.01, 0.1),    # tight cluster
    },
    "geo_long": {
        "mean_range": (-120, 140),
        "std_range": (0.01, 0.1),
    },
    "geo_radius_km": {
        "mean_range": (1, 30),       # usual radius
        "std_range": (0.5, 5.0),
    },
    "device_fingerprint": {
        "mean_range": (0, 1),        # hash-space normalized
        "std_range": (0.01, 0.05),   # very stable
    },
    "session_velocity": {
        "mean_range": (3, 20),       # pages per minute
        "std_range": (1.0, 4.0),
    },
    "request_interval": {
        "mean_range": (2000, 15000), # ms between requests
        "std_range": (500, 3000),
    },
    "scroll_depth": {
        "mean_range": (30, 90),      # percentage
        "std_range": (5, 20),
    },
    "click_precision": {
        "mean_range": (0.5, 0.95),   # ratio of on-target clicks
        "std_range": (0.02, 0.1),
    },
}

ALL_DIMENSIONS = list(_FEATURE_SPECS.keys())

# Fallback perturbed_dimensions for vectors that don't declare them
_VECTOR_PERTURBATION_DEFAULTS: dict[str, tuple[list[str], float]] = {
    "IL-004": (["geo", "device_fingerprint", "login_hour"], 4.0),
    "SE-004": (["mouse_entropy", "session_length", "device_fingerprint"], 5.0),
    "CP-002": (["geo_lat", "geo_long", "device_fingerprint"], 6.0),
    "B2B-003": (["device_fingerprint", "session_length", "typing_cadence"], 3.5),
    "MA-002": (["session_velocity", "request_interval"], 5.0),
    "MA-003": (["typing_cadence", "session_length"], 2.0),
    "FI-001": (["geo_lat", "geo_long", "device_fingerprint"], 4.5),
    "CC-002": (["geo_lat", "geo_long", "device_fingerprint", "login_hour"], 5.0),
}

# Map shorthand dimension names to the actual feature keys
_DIM_EXPANSION: dict[str, list[str]] = {
    "geo": ["geo_lat", "geo_long", "geo_radius_km"],
}


def _expand_dimensions(dims: list[str]) -> list[str]:
    """Expand shorthand dimension names (e.g. 'geo' → geo_lat/long/radius)."""
    result: list[str] = []
    for d in dims:
        if d in _DIM_EXPANSION:
            result.extend(_DIM_EXPANSION[d])
        elif d in _FEATURE_SPECS:
            result.append(d)
        # Unknown dims silently ignored (YAML may have domain-specific keys)
    return list(dict.fromkeys(result))  # dedupe preserving order


def _get_perturbation_config(
    config: VectorConfig,
) -> tuple[list[str], float]:
    """Extract perturbed_dimensions and deviation_magnitude from config.

    Checks ``config.generation_params`` first, then falls back to the
    built-in defaults keyed by vector_id.
    """
    params = config.generation_params
    dims = params.get("perturbed_dimensions")
    mag = params.get("deviation_magnitude")

    if dims and mag is not None:
        return _expand_dimensions(dims), float(mag)

    # Fallback
    default = _VECTOR_PERTURBATION_DEFAULTS.get(config.vector_id)
    if default:
        return _expand_dimensions(default[0]), default[1]

    # Last resort: perturb everything mildly
    return ALL_DIMENSIONS[:4], 3.0


# ── Baseline generation ──────────────────────────────────────────


def generate_baseline(account_id: str) -> dict[str, Any]:
    """Create a per-account behavioral profile.

    Returns a dict with keys for each feature dimension, each
    containing ``mean`` and ``std`` values that define that
    account's normal behavior distribution.

    The baseline is deterministic for a given ``account_id`` (seeded
    from the account hash) so it's reproducible without storage.

    Parameters
    ----------
    account_id : Unique account identifier.

    Returns
    -------
    dict with structure::

        {
            "account_id": str,
            "typing_cadence_mean": float,
            "typing_cadence_std": float,
            "usual_geo_lat": float,
            "usual_geo_long": float,
            "usual_geo_radius_km": float,
            "usual_session_length_mean": float,
            "usual_session_length_std": float,
            "usual_login_hours": list[float],  # 24-element distribution
            ...
        }
    """
    # Seed from account_id for reproducibility
    seed = int(hashlib.md5(account_id.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    baseline: dict[str, Any] = {"account_id": account_id}

    for dim, spec in _FEATURE_SPECS.items():
        lo_m, hi_m = spec["mean_range"]
        lo_s, hi_s = spec["std_range"]
        mean = rng.uniform(lo_m, hi_m)
        std = rng.uniform(lo_s, hi_s)
        baseline[f"{dim}_mean"] = round(float(mean), 4)
        baseline[f"{dim}_std"] = round(float(std), 4)

    # Explicit convenience aliases for the required fields
    baseline["usual_geo"] = {
        "lat": baseline["geo_lat_mean"],
        "long": baseline["geo_long_mean"],
        "radius_km": baseline["geo_radius_km_mean"],
    }
    baseline["usual_session_length_mean"] = baseline["session_length_mean"]
    baseline["usual_session_length_std"] = baseline["session_length_std"]

    # Login-hour distribution: 24 bins, peaked around the baseline mean
    login_mean = baseline["login_hour_mean"]
    login_std = baseline["login_hour_std"]
    hours = np.arange(24)
    probs = np.exp(-0.5 * ((hours - login_mean) / login_std) ** 2)
    probs /= probs.sum()
    baseline["usual_login_hours"] = [round(float(p), 4) for p in probs]

    return baseline


# ── Session generation ───────────────────────────────────────────


def generate_session(
    account_id: str,
    baseline: dict[str, Any],
    is_fraud: bool,
    config: VectorConfig | None = None,
) -> dict[str, Any]:
    """Generate one session for an account.

    For **legit** sessions, each feature is sampled as::

        value = baseline_mean + N(0, baseline_std)

    with realistic noise — not zero deviation.

    For **fraud** sessions, *perturbed* dimensions are shifted by
    ``deviation_magnitude × std`` from the baseline mean, while
    *unperturbed* dimensions use the same legit sampling.

    Parameters
    ----------
    account_id : Account identifier.
    baseline : Output of :func:`generate_baseline`.
    is_fraud : Whether this session is fraudulent.
    config : VectorConfig driving which dimensions to perturb.
        Required when ``is_fraud=True``.

    Returns
    -------
    dict with one key per feature dimension plus metadata.
    """
    session: dict[str, Any] = {
        "account_id": account_id,
        "is_fraud": is_fraud,
        "session_id": hashlib.md5(random.randbytes(16)).hexdigest()[:12],
    }

    if is_fraud and config is not None:
        perturbed_dims, magnitude = _get_perturbation_config(config)
        session["fraud_type"] = config.name
        session["fraud_family"] = config.category
        session["vector_id"] = config.vector_id
    else:
        perturbed_dims = []
        magnitude = 0.0
        session["fraud_type"] = None
        session["fraud_family"] = None
        session["vector_id"] = None

    for dim in _FEATURE_SPECS:
        mean = baseline.get(f"{dim}_mean", 0.0)
        std = baseline.get(f"{dim}_std", 1.0)

        # Ensure std > 0 for realistic noise
        std = max(std, 1e-6)

        if is_fraud and dim in perturbed_dims:
            # Shift by magnitude × std in a random direction
            direction = random.choice([-1, 1])
            # Add some noise on top of the shift so it's not a
            # perfect spike (real attacks have variance too)
            noise = np.random.normal(0, std * 0.3)
            value = mean + direction * magnitude * std + noise
        else:
            # Legit sampling with realistic noise
            value = np.random.normal(mean, std)

        session[dim] = round(float(value), 4)

    # Derived features
    session["login_hour_bin"] = int(session["login_hour"]) % 24
    session["geo_distance_from_usual_km"] = round(float(np.sqrt(
        (session["geo_lat"] - baseline["geo_lat_mean"]) ** 2 +
        (session["geo_long"] - baseline["geo_long_mean"]) ** 2
    ) * 111.0), 2)  # rough deg→km

    return session


# ── Scenario orchestrator ────────────────────────────────────────


def _behavioral_vectors() -> list[VectorConfig]:
    """Load all behavioral-modality vectors from vectors.yaml."""
    return [v for v in load_vector_configs()
            if v.modality == Modality.BEHAVIORAL]


def generate_behavioral_scenario(
    vectors: list[VectorConfig] | None = None,
    n_accounts: int = 50,
    sessions_per_account: int = 20,
    fraud_rate: float = 0.1,
) -> pd.DataFrame:
    """Generate a full behavioral scenario.

    Parameters
    ----------
    vectors :
        Behavioral-modality vector configs.  Defaults to all
        behavioral vectors from ``vectors.yaml``.
    n_accounts :
        Number of distinct accounts to simulate.
    sessions_per_account :
        Total sessions per account (mix of legit + fraud).
    fraud_rate :
        Fraction of sessions that are fraudulent.

    Returns
    -------
    pd.DataFrame with one row per session, including all behavioral
    features, baseline references, and fraud metadata.
    """
    if vectors is None:
        vectors = _behavioral_vectors()

    n_fraud_sessions = max(1, int(sessions_per_account * fraud_rate))
    n_legit_sessions = sessions_per_account - n_fraud_sessions

    all_sessions: list[dict[str, Any]] = []

    for i in range(n_accounts):
        acct_id = f"acct-{i:04d}"
        baseline = generate_baseline(acct_id)

        # Legit sessions
        for _ in range(n_legit_sessions):
            sess = generate_session(acct_id, baseline, is_fraud=False)
            all_sessions.append(sess)

        # Fraud sessions — rotate across vectors
        for j in range(n_fraud_sessions):
            vec = vectors[j % len(vectors)]
            sess = generate_session(
                acct_id, baseline, is_fraud=True, config=vec,
            )
            all_sessions.append(sess)

    df = pd.DataFrame(all_sessions)
    return df
