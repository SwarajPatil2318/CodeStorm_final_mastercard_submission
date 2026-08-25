"""Unit tests for backend.schemas.models.

Each model has at least three test cases:
  1. Valid input accepted
  2. Missing required field rejected
  3. Invalid enum value or out-of-range numeric rejected
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from backend.schemas import (
    FraudCase,
    ScoringResult,
    Transaction,
    VectorConfig,
)

# ── Fixtures / Helpers ───────────────────────────────────

VALID_TRANSACTION: dict = {
    "txn_id": "txn-001",
    "timestamp": datetime(2026, 8, 24, 12, 0, 0, tzinfo=timezone.utc).isoformat(),
    "sender_id": "user-abc",
    "sender_name": "Alice Smith",
    "sender_account": "ACC-1234",
    "sender_device_fingerprint": "fp-sha256-xyz",
    "sender_ip": "192.168.1.10",
    "sender_geo": {"lat": 37.7749, "long": -122.4194},
    "receiver_id": "merch-xyz",
    "receiver_name": "Bob's Coffee",
    "receiver_account": "ACC-5678",
    "receiver_mcc": "5812",
    "amount": 42.50,
    "currency": "USD",
    "payment_rail": "CARD_CNP",
    "channel": "ONLINE",
    "auth_method": "MFA",
    "status": "APPROVED",
    "is_fraud": False,
    "fraud_type": None,
    "fraud_family": None,
    "fraud_stage": None,
    "fraud_campaign_id": None,
    "metadata": {"source": "test"},
}

VALID_FRAUD_CASE: dict = {
    "case_id": "case-001",
    "vector_id": "vec-001",
    "modality": "tabular",
    "payload": {"amount": 10_000, "mcc": "5999"},
    "ground_truth_label": True,
    "fraud_type": "card_testing",
}

VALID_VECTOR_CONFIG: dict = {
    "vector_id": "vec-001",
    "name": "BIN Attack Burst",
    "category": "card_testing",
    "modality": "tabular",
    "network_level": "single_issuer",
    "real_world_grounding": "Mastercard Threat Intel Report 2025 §3.2",
    "generation_params": {"burst_size": 50, "interval_ms": 200},
    "expected_difficulty": 0.35,
}

VALID_SCORING_RESULT: dict = {
    "case_id": "case-001",
    "fused_score": 0.82,
    "tier": "BLOCK",
    "rationale": "High velocity + new device fingerprint",
    "per_lane_scores": {
        "velocity": 0.95,
        "behavioral": 0.70,
        "network": 0.60,
        "rule_based": 0.90,
        "ml_model": 0.85,
    },
    "top_features": ["txn_velocity_1h", "device_age_days", "mcc_risk_tier"],
}


# ═════════════════════════════════════════════════════════
# Transaction
# ═════════════════════════════════════════════════════════


class TestTransaction:
    """Tests for the Transaction model."""

    def test_valid_transaction(self) -> None:
        """All 24 fields present with correct types → succeeds."""
        txn = Transaction(**VALID_TRANSACTION)
        assert txn.txn_id == "txn-001"
        assert txn.amount == 42.50
        assert txn.is_fraud is False
        assert txn.sender_geo.lat == pytest.approx(37.7749)
        assert txn.sender_geo.long == pytest.approx(-122.4194)
        assert txn.metadata == {"source": "test"}

    def test_valid_transaction_minimal_optionals(self) -> None:
        """Optional fields default to None / empty dict when omitted."""
        data = copy.deepcopy(VALID_TRANSACTION)
        del data["fraud_type"]
        del data["fraud_family"]
        del data["fraud_stage"]
        del data["fraud_campaign_id"]
        del data["metadata"]
        txn = Transaction(**data)
        assert txn.fraud_type is None
        assert txn.metadata == {}

    def test_missing_required_field_txn_id(self) -> None:
        """Omitting `txn_id` must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        del data["txn_id"]
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("txn_id",) for e in errors)

    def test_missing_required_field_sender_geo(self) -> None:
        """Omitting `sender_geo` must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        del data["sender_geo"]
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("sender_geo",) for e in errors)

    def test_missing_required_field_amount(self) -> None:
        """Omitting `amount` must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        del data["amount"]
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("amount",) for e in errors)

    def test_invalid_payment_rail_enum(self) -> None:
        """An unrecognised payment rail must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["payment_rail"] = "CARRIER_PIGEON"
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("payment_rail" in str(e["loc"]) for e in errors)

    def test_invalid_channel_enum(self) -> None:
        """An unrecognised channel must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["channel"] = "TELEPATHY"
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("channel" in str(e["loc"]) for e in errors)

    def test_invalid_auth_method_enum(self) -> None:
        """An unrecognised auth method must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["auth_method"] = "RETINA_SCAN"
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("auth_method" in str(e["loc"]) for e in errors)

    def test_invalid_status_enum(self) -> None:
        """An unrecognised status must raise ValidationError."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["status"] = "YOLO"
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("status" in str(e["loc"]) for e in errors)

    def test_negative_amount_rejected(self) -> None:
        """amount < 0 must be rejected (ge=0 constraint)."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["amount"] = -100.0
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("amount" in str(e["loc"]) for e in errors)

    def test_currency_too_long(self) -> None:
        """Currency codes longer than 3 chars must be rejected."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["currency"] = "USDX"
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("currency" in str(e["loc"]) for e in errors)

    def test_currency_too_short(self) -> None:
        """Currency codes shorter than 3 chars must be rejected."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["currency"] = "US"
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("currency" in str(e["loc"]) for e in errors)

    def test_geo_latitude_out_of_range(self) -> None:
        """Latitude outside [-90, 90] must be rejected."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["sender_geo"] = {"lat": 91.0, "long": 0.0}
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("lat" in str(e["loc"]) for e in errors)

    def test_geo_longitude_out_of_range(self) -> None:
        """Longitude outside [-180, 180] must be rejected."""
        data = copy.deepcopy(VALID_TRANSACTION)
        data["sender_geo"] = {"lat": 0.0, "long": -181.0}
        with pytest.raises(ValidationError) as exc_info:
            Transaction(**data)
        errors = exc_info.value.errors()
        assert any("long" in str(e["loc"]) for e in errors)

    def test_all_payment_rails_accepted(self) -> None:
        """Every PaymentRail enum member must be accepted."""
        for rail in ("WIRE", "ACH", "RTP", "CARD_CNP", "CARD_CP", "CHECK", "P2P", "CRYPTO"):
            data = copy.deepcopy(VALID_TRANSACTION)
            data["payment_rail"] = rail
            txn = Transaction(**data)
            assert txn.payment_rail.value == rail

    def test_all_channels_accepted(self) -> None:
        """Every Channel enum member must be accepted."""
        for ch in ("ONLINE", "MOBILE", "BRANCH", "ATM", "API"):
            data = copy.deepcopy(VALID_TRANSACTION)
            data["channel"] = ch
            txn = Transaction(**data)
            assert txn.channel.value == ch


# ═════════════════════════════════════════════════════════
# FraudCase
# ═════════════════════════════════════════════════════════


class TestFraudCase:
    """Tests for the FraudCase model."""

    def test_valid_fraud_case(self) -> None:
        """All required fields present → succeeds."""
        case = FraudCase(**VALID_FRAUD_CASE)
        assert case.case_id == "case-001"
        assert case.modality.value == "tabular"
        assert case.ground_truth_label is True

    def test_valid_all_modalities(self) -> None:
        """Every Modality enum value should be accepted."""
        for mod in ("tabular", "graph", "text", "behavioral", "audio_visual"):
            data = copy.deepcopy(VALID_FRAUD_CASE)
            data["modality"] = mod
            case = FraudCase(**data)
            assert case.modality.value == mod

    def test_missing_required_field_case_id(self) -> None:
        """Omitting `case_id` must raise ValidationError."""
        data = copy.deepcopy(VALID_FRAUD_CASE)
        del data["case_id"]
        with pytest.raises(ValidationError) as exc_info:
            FraudCase(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("case_id",) for e in errors)

    def test_missing_required_field_ground_truth_label(self) -> None:
        """Omitting `ground_truth_label` must raise ValidationError."""
        data = copy.deepcopy(VALID_FRAUD_CASE)
        del data["ground_truth_label"]
        with pytest.raises(ValidationError) as exc_info:
            FraudCase(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("ground_truth_label",) for e in errors)

    def test_missing_required_field_payload(self) -> None:
        """Omitting `payload` must raise ValidationError."""
        data = copy.deepcopy(VALID_FRAUD_CASE)
        del data["payload"]
        with pytest.raises(ValidationError) as exc_info:
            FraudCase(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("payload",) for e in errors)

    def test_invalid_modality_enum(self) -> None:
        """An unrecognised modality must raise ValidationError."""
        data = copy.deepcopy(VALID_FRAUD_CASE)
        data["modality"] = "hologram"
        with pytest.raises(ValidationError) as exc_info:
            FraudCase(**data)
        errors = exc_info.value.errors()
        assert any("modality" in str(e["loc"]) for e in errors)


# ═════════════════════════════════════════════════════════
# VectorConfig
# ═════════════════════════════════════════════════════════


class TestVectorConfig:
    """Tests for the VectorConfig model."""

    def test_valid_vector_config(self) -> None:
        """All required fields present → succeeds."""
        cfg = VectorConfig(**VALID_VECTOR_CONFIG)
        assert cfg.vector_id == "vec-001"
        assert cfg.expected_difficulty == pytest.approx(0.35)
        assert cfg.network_level.value == "single_issuer"

    def test_valid_with_empty_generation_params(self) -> None:
        """generation_params should default to {} if omitted."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        del data["generation_params"]
        cfg = VectorConfig(**data)
        assert cfg.generation_params == {}

    def test_missing_required_field_vector_id(self) -> None:
        """Omitting `vector_id` must raise ValidationError."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        del data["vector_id"]
        with pytest.raises(ValidationError) as exc_info:
            VectorConfig(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("vector_id",) for e in errors)

    def test_missing_required_field_name(self) -> None:
        """Omitting `name` must raise ValidationError."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        del data["name"]
        with pytest.raises(ValidationError) as exc_info:
            VectorConfig(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("name",) for e in errors)

    def test_missing_required_field_expected_difficulty(self) -> None:
        """Omitting `expected_difficulty` must raise ValidationError."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        del data["expected_difficulty"]
        with pytest.raises(ValidationError) as exc_info:
            VectorConfig(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("expected_difficulty",) for e in errors)

    def test_invalid_network_level_enum(self) -> None:
        """An unrecognised network_level must raise ValidationError."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        data["network_level"] = "galactic"
        with pytest.raises(ValidationError) as exc_info:
            VectorConfig(**data)
        errors = exc_info.value.errors()
        assert any("network_level" in str(e["loc"]) for e in errors)

    def test_difficulty_below_zero_rejected(self) -> None:
        """expected_difficulty < 0 must be rejected."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        data["expected_difficulty"] = -0.1
        with pytest.raises(ValidationError) as exc_info:
            VectorConfig(**data)
        errors = exc_info.value.errors()
        assert any("expected_difficulty" in str(e["loc"]) for e in errors)

    def test_difficulty_above_one_rejected(self) -> None:
        """expected_difficulty > 1 must be rejected."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        data["expected_difficulty"] = 1.01
        with pytest.raises(ValidationError) as exc_info:
            VectorConfig(**data)
        errors = exc_info.value.errors()
        assert any("expected_difficulty" in str(e["loc"]) for e in errors)

    def test_difficulty_boundary_zero_accepted(self) -> None:
        """expected_difficulty == 0 (boundary) must be accepted."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        data["expected_difficulty"] = 0.0
        cfg = VectorConfig(**data)
        assert cfg.expected_difficulty == 0.0

    def test_difficulty_boundary_one_accepted(self) -> None:
        """expected_difficulty == 1 (boundary) must be accepted."""
        data = copy.deepcopy(VALID_VECTOR_CONFIG)
        data["expected_difficulty"] = 1.0
        cfg = VectorConfig(**data)
        assert cfg.expected_difficulty == 1.0


# ═════════════════════════════════════════════════════════
# ScoringResult
# ═════════════════════════════════════════════════════════


class TestScoringResult:
    """Tests for the ScoringResult model."""

    def test_valid_scoring_result(self) -> None:
        """All required fields present → succeeds."""
        res = ScoringResult(**VALID_SCORING_RESULT)
        assert res.case_id == "case-001"
        assert res.fused_score == pytest.approx(0.82)
        assert res.tier.value == "BLOCK"
        assert len(res.top_features) == 3

    def test_valid_all_tiers(self) -> None:
        """Every ScoringTier enum value should be accepted."""
        for tier in ("ALLOW", "REVIEW", "BLOCK"):
            data = copy.deepcopy(VALID_SCORING_RESULT)
            data["tier"] = tier
            res = ScoringResult(**data)
            assert res.tier.value == tier

    def test_missing_required_field_case_id(self) -> None:
        """Omitting `case_id` must raise ValidationError."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        del data["case_id"]
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("case_id",) for e in errors)

    def test_missing_required_field_rationale(self) -> None:
        """Omitting `rationale` must raise ValidationError."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        del data["rationale"]
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("rationale",) for e in errors)

    def test_missing_required_field_per_lane_scores(self) -> None:
        """Omitting `per_lane_scores` must raise ValidationError."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        del data["per_lane_scores"]
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("per_lane_scores",) for e in errors)

    def test_missing_required_field_top_features(self) -> None:
        """Omitting `top_features` must raise ValidationError."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        del data["top_features"]
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("top_features",) for e in errors)

    def test_invalid_tier_enum(self) -> None:
        """An unrecognised tier must raise ValidationError."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        data["tier"] = "NUKE"
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any("tier" in str(e["loc"]) for e in errors)

    def test_fused_score_below_zero_rejected(self) -> None:
        """fused_score < 0 must be rejected."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        data["fused_score"] = -0.01
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any("fused_score" in str(e["loc"]) for e in errors)

    def test_fused_score_above_one_rejected(self) -> None:
        """fused_score > 1 must be rejected."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        data["fused_score"] = 1.5
        with pytest.raises(ValidationError) as exc_info:
            ScoringResult(**data)
        errors = exc_info.value.errors()
        assert any("fused_score" in str(e["loc"]) for e in errors)

    def test_fused_score_boundary_zero_accepted(self) -> None:
        """fused_score == 0 (boundary) must be accepted."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        data["fused_score"] = 0.0
        data["tier"] = "ALLOW"
        res = ScoringResult(**data)
        assert res.fused_score == 0.0

    def test_fused_score_boundary_one_accepted(self) -> None:
        """fused_score == 1 (boundary) must be accepted."""
        data = copy.deepcopy(VALID_SCORING_RESULT)
        data["fused_score"] = 1.0
        res = ScoringResult(**data)
        assert res.fused_score == 1.0
