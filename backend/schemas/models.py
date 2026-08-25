"""Shared Pydantic models.

Defines the four core domain schemas used across engines, defense
lanes, the closed-loop, and the API surface.

Models
------
- Transaction      : 24-field canonical transaction envelope
- FraudCase        : modality-agnostic wrapper for any fraud input
- VectorConfig     : mirrors vectors.yaml entries
- ScoringResult    : fused output from the defense orchestrator
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────


class PaymentRail(str, Enum):
    """Supported payment rails."""

    WIRE = "WIRE"
    ACH = "ACH"
    RTP = "RTP"
    CARD_CNP = "CARD_CNP"
    CARD_CP = "CARD_CP"
    CHECK = "CHECK"
    P2P = "P2P"
    CRYPTO = "CRYPTO"


class Channel(str, Enum):
    """Transaction origination channel."""

    ONLINE = "ONLINE"
    MOBILE = "MOBILE"
    BRANCH = "BRANCH"
    ATM = "ATM"
    API = "API"


class AuthMethod(str, Enum):
    """Authentication method used for the transaction."""

    PASSWORD = "PASSWORD"
    BIOMETRIC = "BIOMETRIC"
    MFA = "MFA"
    VOICE = "VOICE"
    NONE = "NONE"


class TransactionStatus(str, Enum):
    """Lifecycle status of a transaction."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DECLINED = "DECLINED"
    FLAGGED = "FLAGGED"
    REVERSED = "REVERSED"


class Modality(str, Enum):
    """Fraud-case input modality."""

    TABULAR = "tabular"
    GRAPH = "graph"
    TEXT = "text"
    BEHAVIORAL = "behavioral"
    AUDIO_VISUAL = "audio_visual"


class NetworkLevel(str, Enum):
    """Attack network scope."""

    SINGLE_ISSUER = "single_issuer"
    MULTI_ISSUER = "multi_issuer"


class ScoringTier(str, Enum):
    """Orchestrator decision tier."""

    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


# ── Sub-models ───────────────────────────────────────────


class GeoLocation(BaseModel):
    """Latitude / longitude pair."""

    lat: float = Field(..., ge=-90, le=90, description="Latitude")
    long: float = Field(..., ge=-180, le=180, description="Longitude")


# ── Core Models ──────────────────────────────────────────


class Transaction(BaseModel):
    """24-field canonical transaction envelope.

    Every transaction flowing through the red-team / blue-team
    pipeline is normalised into this schema regardless of the
    originating payment rail.
    """

    txn_id: str = Field(..., description="Unique transaction identifier")
    timestamp: datetime = Field(..., description="ISO-8601 event time")
    sender_id: str = Field(..., description="Sender entity ID")
    sender_name: str = Field(..., description="Sender display name")
    sender_account: str = Field(..., description="Sender account reference")
    sender_device_fingerprint: str = Field(
        ..., description="Device fingerprint hash"
    )
    sender_ip: str = Field(..., description="Sender IP address")
    sender_geo: GeoLocation = Field(..., description="Sender geolocation")
    receiver_id: str = Field(..., description="Receiver entity ID")
    receiver_name: str = Field(..., description="Receiver display name")
    receiver_account: str = Field(..., description="Receiver account reference")
    receiver_mcc: str = Field(
        ..., description="Merchant Category Code (ISO 18245)"
    )
    amount: float = Field(..., ge=0, description="Transaction amount (≥ 0)")
    currency: str = Field(..., min_length=3, max_length=3, description="ISO 4217 currency code")
    payment_rail: PaymentRail
    channel: Channel
    auth_method: AuthMethod
    status: TransactionStatus
    is_fraud: bool = Field(..., description="Ground-truth fraud label")
    fraud_type: str | None = Field(
        default=None, description="E.g. 'card_testing', 'ato'"
    )
    fraud_family: str | None = Field(
        default=None, description="Higher-level fraud family grouping"
    )
    fraud_stage: str | None = Field(
        default=None, description="E.g. 'placement', 'layering'"
    )
    fraud_campaign_id: str | None = Field(
        default=None, description="Links related fraud events"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary key-value extensions"
    )


class FraudCase(BaseModel):
    """Modality-agnostic fraud case wrapper.

    Wraps any fraud input (tabular row, graph snapshot, NLP text,
    behavioural sequence, or A/V clip reference) so that engines
    and defense lanes can operate on a uniform envelope.
    """

    case_id: str = Field(..., description="Unique case identifier")
    vector_id: str = Field(..., description="Associated attack-vector ID")
    modality: Modality
    payload: dict[str, Any] = Field(
        ..., description="Modality-specific data blob"
    )
    ground_truth_label: bool = Field(
        ..., description="True if the case is fraudulent"
    )
    fraud_type: str = Field(..., description="Fraud taxonomy label")


class VectorConfig(BaseModel):
    """Attack-vector configuration entry (mirrors vectors.yaml rows).

    Each entry describes one attack vector's identity, modality,
    difficulty, and generation parameters so that engines can
    reproducibly synthesise fraud scenarios.
    """

    vector_id: str = Field(..., description="Unique vector identifier")
    name: str = Field(..., description="Human-readable vector name")
    category: str = Field(..., description="E.g. 'card_testing', 'ato'")
    modality: Modality
    network_level: NetworkLevel
    real_world_grounding: str = Field(
        ..., description="Reference to the real-world typology"
    )
    prevalence_weight: float = Field(default=2.0, ge=1.0, le=5.0, description="Relative real-world frequency weight (1.0-5.0)")
    generation_params: dict[str, Any] = Field(
        default_factory=dict, description="Engine-specific generation config"
    )
    expected_difficulty: float = Field(
        ...,
        ge=0,
        le=1,
        description="How hard this vector is to detect (0 = trivial, 1 = expert)",
    )


class ScoringResult(BaseModel):
    """Fused output from the defense orchestrator.

    Aggregates per-lane scores into a single verdict with
    explainability metadata (rationale + top features).
    """

    case_id: str = Field(..., description="Scored case identifier")
    fused_score: float = Field(
        ..., ge=0, le=1, description="Composite risk score"
    )
    tier: ScoringTier
    rationale: str = Field(
        ..., description="Human-readable explanation of the decision"
    )
    per_lane_scores: dict[str, float] = Field(
        ..., description="Individual lane contributions"
    )
    top_features: list[str] = Field(
        ..., description="Most influential features driving the score"
    )
