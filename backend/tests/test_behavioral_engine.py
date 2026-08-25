"""Tests for the behavioral session-level fraud engine.

Test matrix
-----------
1. Legit sessions: features form a distribution around baseline
   with nonzero variance (not degenerate/constant).
2. Fraud sessions: measurably distant on perturbed dimensions,
   NOT distant on unperturbed dimensions — proves targeted perturbation.
3. All modality=behavioral vectors run without exceptions.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from backend.config.loader import load_vector_configs
from backend.engines.behavioral_engine import (
    ALL_DIMENSIONS,
    _expand_dimensions,
    _get_perturbation_config,
    generate_baseline,
    generate_behavioral_scenario,
    generate_session,
)
from backend.schemas.models import Modality, VectorConfig


# ── Fixtures ─────────────────────────────────────────────────────


def _behavioral_vectors() -> list[VectorConfig]:
    return [v for v in load_vector_configs()
            if v.modality == Modality.BEHAVIORAL]


@pytest.fixture(scope="module")
def behavioral_vectors() -> list[VectorConfig]:
    vecs = _behavioral_vectors()
    assert len(vecs) >= 1
    return vecs


@pytest.fixture(scope="module")
def sample_baseline():
    np.random.seed(42)
    random.seed(42)
    return generate_baseline("acct-test-001")


@pytest.fixture(scope="module")
def legit_sessions(sample_baseline):
    """Generate 200 legit sessions for one account."""
    np.random.seed(42)
    random.seed(42)
    return [
        generate_session("acct-test-001", sample_baseline, is_fraud=False)
        for _ in range(200)
    ]


# ═════════════════════════════════════════════════════════════════
# Test 1 — Legit sessions: nonzero variance around baseline
# ═════════════════════════════════════════════════════════════════


class TestLegitSessions:
    """Legit sessions must form a distribution around the baseline
    with nonzero variance — not degenerate or constant."""

    def test_baseline_has_all_required_fields(self, sample_baseline):
        assert "account_id" in sample_baseline
        assert "usual_geo" in sample_baseline
        assert "usual_session_length_mean" in sample_baseline
        assert "usual_session_length_std" in sample_baseline
        assert "usual_login_hours" in sample_baseline
        assert len(sample_baseline["usual_login_hours"]) == 24

        for dim in ALL_DIMENSIONS:
            assert f"{dim}_mean" in sample_baseline, f"Missing {dim}_mean"
            assert f"{dim}_std" in sample_baseline, f"Missing {dim}_std"

    def test_baseline_stds_are_positive(self, sample_baseline):
        for dim in ALL_DIMENSIONS:
            std = sample_baseline[f"{dim}_std"]
            assert std > 0, f"{dim}_std is not positive: {std}"

    @pytest.mark.parametrize("dim", ALL_DIMENSIONS)
    def test_legit_feature_has_nonzero_variance(self, legit_sessions, dim):
        """Each feature across 200 legit sessions must have variance > 0."""
        values = [s[dim] for s in legit_sessions]
        var = np.var(values)
        assert var > 0, (
            f"Feature '{dim}' has zero variance across 200 legit sessions "
            f"— this is degenerate, not realistic noise"
        )

    @pytest.mark.parametrize("dim", ALL_DIMENSIONS)
    def test_legit_mean_near_baseline(self, legit_sessions, sample_baseline, dim):
        """Mean of legit sessions should be within ~3σ of baseline mean."""
        values = np.array([s[dim] for s in legit_sessions])
        sample_mean = values.mean()
        baseline_mean = sample_baseline[f"{dim}_mean"]
        baseline_std = sample_baseline[f"{dim}_std"]

        # With 200 samples, the sampling error is std / sqrt(200) ≈ std/14
        # Allow 4× that margin
        margin = baseline_std * 4 / np.sqrt(len(values))
        if margin < 1e-6:
            margin = abs(baseline_mean) * 0.1 + 1e-6

        assert abs(sample_mean - baseline_mean) < baseline_std * 3 + margin, (
            f"'{dim}' legit mean ({sample_mean:.4f}) too far from "
            f"baseline ({baseline_mean:.4f} ± {baseline_std:.4f})"
        )

    def test_login_hour_distribution_sums_to_one(self, sample_baseline):
        dist = sample_baseline["usual_login_hours"]
        assert abs(sum(dist) - 1.0) < 1e-3

    def test_legit_sessions_not_all_identical(self, legit_sessions):
        """No two legit sessions should be identical."""
        first = legit_sessions[0]
        diffs = 0
        for s in legit_sessions[1:]:
            if any(s[d] != first[d] for d in ALL_DIMENSIONS):
                diffs += 1
        assert diffs == len(legit_sessions) - 1, "Some legit sessions are identical"

    def test_baseline_deterministic_for_same_account(self):
        """Same account_id → same baseline."""
        b1 = generate_baseline("acct-determinism-test")
        b2 = generate_baseline("acct-determinism-test")
        for dim in ALL_DIMENSIONS:
            assert b1[f"{dim}_mean"] == b2[f"{dim}_mean"]
            assert b1[f"{dim}_std"] == b2[f"{dim}_std"]


# ═════════════════════════════════════════════════════════════════
# Test 2 — Fraud sessions: targeted perturbation proof
# ═════════════════════════════════════════════════════════════════


class TestFraudPerturbation:
    """Fraud sessions must be measurably distant on perturbed
    dimensions and NOT distant on unperturbed dimensions."""

    @pytest.fixture(scope="class")
    def perturbation_data(self):
        """Generate legit + fraud sessions for every behavioral vector,
        all for the same account."""
        np.random.seed(123)
        random.seed(123)

        acct = "acct-perturbation-test"
        baseline = generate_baseline(acct)
        vecs = _behavioral_vectors()

        # 200 legit sessions for z-score calibration
        legit = [
            generate_session(acct, baseline, is_fraud=False)
            for _ in range(200)
        ]

        # 50 fraud sessions per vector
        fraud_by_vec: dict[str, list[dict]] = {}
        for vec in vecs:
            fraud_by_vec[vec.vector_id] = [
                generate_session(acct, baseline, is_fraud=True, config=vec)
                for _ in range(50)
            ]

        return baseline, legit, fraud_by_vec, vecs

    def _z_scores(self, legit_sessions, fraud_sessions, dim):
        """Compute average absolute z-score of fraud sessions relative to legit distribution."""
        legit_vals = np.array([s[dim] for s in legit_sessions])
        fraud_vals = np.array([s[dim] for s in fraud_sessions])
        legit_mean = legit_vals.mean()
        legit_std = legit_vals.std()
        if legit_std < 1e-10:
            return 0.0
        
        # Calculate z-score for each fraud session individually
        z_scores = np.abs(fraud_vals - legit_mean) / legit_std
        return z_scores.mean()

    @pytest.mark.parametrize("vec_idx", range(8))
    def test_perturbed_dims_have_high_z_score(
        self, perturbation_data, vec_idx,
    ):
        """Perturbed dimensions should have z-score > 1.5."""
        baseline, legit, fraud_by_vec, vecs = perturbation_data
        if vec_idx >= len(vecs):
            pytest.skip(f"Only {len(vecs)} behavioral vectors")

        vec = vecs[vec_idx]
        perturbed_dims, magnitude = _get_perturbation_config(vec)
        fraud_sessions = fraud_by_vec[vec.vector_id]

        for dim in perturbed_dims:
            z = self._z_scores(legit, fraud_sessions, dim)
            assert z > 1.5, (
                f"[{vec.vector_id}] Perturbed dim '{dim}' has z-score "
                f"{z:.2f} < 1.5 — perturbation too weak or not applied"
            )

    @pytest.mark.parametrize("vec_idx", range(8))
    def test_unperturbed_dims_have_low_z_score(
        self, perturbation_data, vec_idx,
    ):
        """Unperturbed dimensions should have z-score < 2.0
        (within normal noise)."""
        baseline, legit, fraud_by_vec, vecs = perturbation_data
        if vec_idx >= len(vecs):
            pytest.skip(f"Only {len(vecs)} behavioral vectors")

        vec = vecs[vec_idx]
        perturbed_dims, _ = _get_perturbation_config(vec)
        fraud_sessions = fraud_by_vec[vec.vector_id]

        unperturbed = [d for d in ALL_DIMENSIONS if d not in perturbed_dims]
        high_z_count = 0
        total = len(unperturbed)

        for dim in unperturbed:
            z = self._z_scores(legit, fraud_sessions, dim)
            if z > 2.0:
                high_z_count += 1

        # Allow at most 15% of unperturbed dims to look anomalous
        # (random noise can occasionally produce a high z-score)
        max_allowed = max(1, int(total * 0.15))
        assert high_z_count <= max_allowed, (
            f"[{vec.vector_id}] {high_z_count}/{total} unperturbed dims "
            f"have z > 2.0 — perturbation is leaking to non-target dims"
        )

    @pytest.mark.parametrize("vec_idx", range(8))
    def test_perturbation_is_targeted_not_global(
        self, perturbation_data, vec_idx,
    ):
        """The mean z-score on perturbed dims must be significantly
        higher than on unperturbed dims."""
        baseline, legit, fraud_by_vec, vecs = perturbation_data
        if vec_idx >= len(vecs):
            pytest.skip(f"Only {len(vecs)} behavioral vectors")

        vec = vecs[vec_idx]
        perturbed_dims, _ = _get_perturbation_config(vec)
        fraud_sessions = fraud_by_vec[vec.vector_id]

        perturbed_z = np.mean([
            self._z_scores(legit, fraud_sessions, d)
            for d in perturbed_dims
        ])
        unperturbed = [d for d in ALL_DIMENSIONS if d not in perturbed_dims]
        if not unperturbed:
            pytest.skip("No unperturbed dimensions")

        unperturbed_z = np.mean([
            self._z_scores(legit, fraud_sessions, d)
            for d in unperturbed
        ])

        assert perturbed_z > unperturbed_z * 2, (
            f"[{vec.vector_id}] Perturbed mean z ({perturbed_z:.2f}) "
            f"not > 2× unperturbed mean z ({unperturbed_z:.2f}) — "
            f"perturbation is not sufficiently targeted"
        )


# ═════════════════════════════════════════════════════════════════
# Test 3 — All behavioral vectors run without exceptions
# ═════════════════════════════════════════════════════════════════


class TestAllBehavioralVectors:
    """Full pipeline for every behavioral vector."""

    @pytest.mark.parametrize("idx", range(8))
    def test_vector_pipeline_no_exceptions(self, behavioral_vectors, idx):
        if idx >= len(behavioral_vectors):
            pytest.skip(f"Only {len(behavioral_vectors)} behavioral vectors")

        vec = behavioral_vectors[idx]
        np.random.seed(42 + idx)
        random.seed(42 + idx)

        acct = f"acct-vec-{idx}"
        baseline = generate_baseline(acct)
        assert baseline["account_id"] == acct

        # Legit session
        legit = generate_session(acct, baseline, is_fraud=False)
        assert legit["is_fraud"] is False
        assert all(dim in legit for dim in ALL_DIMENSIONS)

        # Fraud session
        fraud = generate_session(acct, baseline, is_fraud=True, config=vec)
        assert fraud["is_fraud"] is True
        assert fraud["vector_id"] == vec.vector_id

    def test_perturbation_config_exists_for_all(self, behavioral_vectors):
        """Every behavioral vector must have perturbation config
        (from YAML or defaults)."""
        for vec in behavioral_vectors:
            dims, mag = _get_perturbation_config(vec)
            assert len(dims) >= 1, (
                f"{vec.vector_id}: no perturbed dimensions"
            )
            assert mag > 0, f"{vec.vector_id}: deviation_magnitude <= 0"


# ═════════════════════════════════════════════════════════════════
# Test 4 — Scenario orchestrator
# ═════════════════════════════════════════════════════════════════


class TestBehavioralScenario:
    """Integration test for generate_behavioral_scenario."""

    @pytest.fixture(scope="class")
    def scenario_df(self):
        np.random.seed(42)
        random.seed(42)
        return generate_behavioral_scenario(
            n_accounts=10,
            sessions_per_account=20,
            fraud_rate=0.15,
        )

    def test_shape(self, scenario_df):
        # 10 accounts × 20 sessions = 200
        assert len(scenario_df) == 200

    def test_has_fraud_and_legit(self, scenario_df):
        fraud_count = scenario_df["is_fraud"].sum()
        legit_count = (~scenario_df["is_fraud"]).sum()
        assert fraud_count > 0
        assert legit_count > 0

    def test_all_feature_columns_present(self, scenario_df):
        for dim in ALL_DIMENSIONS:
            assert dim in scenario_df.columns, f"Missing column: {dim}"

    def test_no_nans_in_features(self, scenario_df):
        for dim in ALL_DIMENSIONS:
            assert scenario_df[dim].isna().sum() == 0, f"NaN in {dim}"

    def test_multiple_vectors_represented(self, scenario_df):
        fraud_vectors = scenario_df.loc[
            scenario_df["is_fraud"], "vector_id"
        ].nunique()
        assert fraud_vectors >= 2, "Expected multiple vectors in scenario"
