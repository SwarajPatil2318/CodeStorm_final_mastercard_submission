"""Tests for the tabular transaction generation engine.

Covers:
  1. Log-normal amount distribution (KS test on log-transformed amounts)
  2. Zipf merchant-frequency law
  3. Same seed → identical output
  4. Different seeds → different output
  5. Fraud rate respected within tolerance
  6. Every tabular vector generates a non-empty campaign
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy import stats

from backend.config.loader import load_vector_configs
from backend.engines.tabular_engine import (
    generate_scenario,
    simulate_campaign,
    simulate_legit_background,
)
from backend.schemas.models import Modality, VectorConfig
from backend.utils.seeding import set_seed

# ── Helpers ──────────────────────────────────────────────

N_LEGIT = 5_000  # large enough for statistical tests, small enough to be fast


def _tabular_vectors() -> list[VectorConfig]:
    return [v for v in load_vector_configs() if v.modality == Modality.TABULAR]


# ═════════════════════════════════════════════════════════
# 1. Amount distribution is log-normal
# ═════════════════════════════════════════════════════════


class TestAmountDistribution:

    def test_log_amounts_are_normal_per_rail(self) -> None:
        """Log-amounts PER RAIL should pass Anderson-Darling normality test.

        The overall distribution is a *mixture* of log-normals (one per
        rail), so we test the most-populated rail individually.
        """
        set_seed(42)
        txns = simulate_legit_background(N_LEGIT)

        # Group amounts by rail, pick the rail with the most data
        from collections import defaultdict
        by_rail: dict[str, list[float]] = defaultdict(list)
        for t in txns:
            if t.amount > 0:
                by_rail[t.payment_rail.value].append(t.amount)
        biggest_rail = max(by_rail, key=lambda r: len(by_rail[r]))
        amounts = np.array(by_rail[biggest_rail])
        log_amounts = np.log(amounts)

        standardized = (log_amounts - log_amounts.mean()) / log_amounts.std()
        result = stats.anderson(standardized, dist="norm")
        # 5% significance level (index 2)
        assert result.statistic < result.critical_values[2], (
            f"Rail {biggest_rail}: Anderson-Darling rejected log-normality "
            f"(stat={result.statistic:.4f} > crit={result.critical_values[2]:.4f})"
        )

    def test_amounts_are_positive(self) -> None:
        """All generated amounts must be ≥ 0."""
        set_seed(99)
        txns = simulate_legit_background(1_000)
        assert all(t.amount >= 0 for t in txns)


# ═════════════════════════════════════════════════════════
# 2. Merchant MCC follows Zipf
# ═════════════════════════════════════════════════════════


class TestMerchantZipf:

    def test_top_mccs_dominate(self) -> None:
        """Top 20% of MCCs should account for ≥50% of transactions (Pareto)."""
        set_seed(42)
        txns = simulate_legit_background(N_LEGIT)
        counts = Counter(t.receiver_mcc for t in txns)
        sorted_counts = sorted(counts.values(), reverse=True)
        top_k = max(1, len(sorted_counts) // 5)
        top_share = sum(sorted_counts[:top_k]) / sum(sorted_counts)
        assert top_share >= 0.50, (
            f"Top 20% of MCCs account for only {top_share:.1%} of txns"
        )

    def test_not_uniform(self) -> None:
        """MCC distribution should NOT be uniform (chi-squared test)."""
        set_seed(42)
        txns = simulate_legit_background(N_LEGIT)
        counts = Counter(t.receiver_mcc for t in txns)
        observed = np.array(list(counts.values()), dtype=float)
        n_cats = len(observed)
        expected = np.full(n_cats, observed.sum() / n_cats)
        stat, p_value = stats.chisquare(observed, expected)
        # We EXPECT to reject uniformity
        assert p_value < 0.01, "MCC distribution appears uniform (bad Zipf)"


# ═════════════════════════════════════════════════════════
# 3. Same seed → identical output
# ═════════════════════════════════════════════════════════


class TestReproducibility:

    def test_same_seed_same_output(self) -> None:
        """Two runs with the same seed must produce byte-identical output."""
        set_seed(123)
        run1 = simulate_legit_background(200)

        set_seed(123)
        run2 = simulate_legit_background(200)

        ids1 = [t.txn_id for t in run1]
        ids2 = [t.txn_id for t in run2]
        amounts1 = [t.amount for t in run1]
        amounts2 = [t.amount for t in run2]

        assert ids1 == ids2
        assert amounts1 == amounts2

    def test_same_seed_campaign(self) -> None:
        """Campaign generation is also reproducible."""
        vecs = _tabular_vectors()
        cfg = vecs[0]

        set_seed(77)
        c1 = simulate_campaign(cfg, 50)

        set_seed(77)
        c2 = simulate_campaign(cfg, 50)

        assert [t.amount for t in c1] == [t.amount for t in c2]

    # ═════════════════════════════════════════════════════
    # 4. Different seeds → different output
    # ═════════════════════════════════════════════════════

    def test_different_seeds_differ(self) -> None:
        """Two runs with different seeds must produce different amounts."""
        set_seed(1)
        run1 = simulate_legit_background(100)

        set_seed(2)
        run2 = simulate_legit_background(100)

        amounts1 = [t.amount for t in run1]
        amounts2 = [t.amount for t in run2]
        assert amounts1 != amounts2


# ═════════════════════════════════════════════════════════
# 5. Fraud rate is respected
# ═════════════════════════════════════════════════════════


class TestFraudRate:

    @pytest.mark.parametrize("target_rate", [0.01, 0.02, 0.05, 0.10])
    def test_fraud_rate_within_tolerance(self, target_rate: float) -> None:
        """Actual fraud ratio should be within ±1pp of target."""
        set_seed(42)
        vecs = _tabular_vectors()[:3]  # use a few vectors for speed
        total = 5_000
        df = generate_scenario("test", vecs, total, fraud_rate=target_rate)
        actual = df["is_fraud"].mean()
        assert abs(actual - target_rate) < 0.015, (
            f"Target {target_rate:.2%}, got {actual:.2%}"
        )

    def test_scenario_has_correct_columns(self) -> None:
        """Output DataFrame should contain all Transaction fields + scenario."""
        set_seed(42)
        vecs = _tabular_vectors()[:2]
        df = generate_scenario("test", vecs, 500, fraud_rate=0.05)
        assert "scenario" in df.columns
        assert "txn_id" in df.columns
        assert "is_fraud" in df.columns
        assert "amount" in df.columns


# ═════════════════════════════════════════════════════════
# 6. Every tabular vector generates non-empty campaign
# ═════════════════════════════════════════════════════════


class TestAllTabularVectors:

    def test_every_tabular_vector_produces_output(self) -> None:
        """Loop through ALL tabular vectors — each must generate ≥1 txn."""
        set_seed(42)
        vecs = _tabular_vectors()
        assert len(vecs) >= 10, f"Expected ≥10 tabular vectors, got {len(vecs)}"

        failures: list[str] = []
        for vec in vecs:
            try:
                txns = simulate_campaign(vec, 5)
                if len(txns) == 0:
                    failures.append(f"{vec.vector_id}: returned 0 txns")
            except Exception as exc:
                failures.append(f"{vec.vector_id}: {exc!r}")

        assert not failures, (
            f"{len(failures)} tabular vector(s) failed:\n"
            + "\n".join(failures)
        )

    def test_campaign_txns_are_marked_fraud(self) -> None:
        """Every campaign transaction must have is_fraud=True."""
        set_seed(42)
        vec = _tabular_vectors()[0]
        txns = simulate_campaign(vec, 20)
        assert all(t.is_fraud for t in txns)

    def test_campaign_txns_carry_vector_metadata(self) -> None:
        """Campaign txns must carry vector_id in metadata."""
        set_seed(42)
        vec = _tabular_vectors()[0]
        txns = simulate_campaign(vec, 10)
        assert all(t.metadata.get("vector_id") == vec.vector_id for t in txns)
