"""Audio/Visual/Document Proxy Fraud Engine.

DESIGN RATIONALE:
This engine generates the DISCRIMINATIVE FEATURE VECTORS that a real 
deepfake/liveness/document detector would output, rather than generating 
actual raw audio/video files. 
- Cost & Time: Rendering real deepfake videos or synthesizing realistic voice 
  clones at scale for simulation takes hours per scenario and massive GPU 
  resources.
- Ethics & Safety: We avoid generating actual synthetic media of real people 
  or synthesizing fake IDs that could be misused.
- Effectiveness: Downstream ML models train on the structured feature vectors 
  extracted from media anyway (e.g., spectral flatness, lip sync offsets, 
  metadata anomalies), so generating these signals directly is mathematically 
  equivalent for training the fusion engine.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd

from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality, VectorConfig

# Features extracted by our hypothetical deepfake/document detection systems
# Tuple represents: (legit_mean, legit_std, fraud_shift_direction, fraud_magnitude)
AV_FEATURE_SPECS = {
    # Video / Liveness
    "lip_sync_offset_ms": (5.0, 2.0, 1, 15.0),       # Deepfakes often lag
    "blink_rate_deviation": (0.0, 1.0, 1, 4.0),      # Unnatural blinking
    "pad_liveness_confidence": (0.95, 0.03, -1, 0.3),# Presentation Attack Defenses

    # Audio
    "spectral_flatness_residual": (0.02, 0.01, 1, 0.08),  # Vocoders leave artifacts
    "pitch_consistency_score": (0.85, 0.05, -1, 0.25),    # Robotic transitions

    # Documents
    "metadata_anomaly_score": (0.05, 0.02, 1, 0.6),       # Edited PDF metadata
    "font_compression_variance": (0.02, 0.01, 1, 0.15),   # Photoshop layer compression
    "mrz_checksum_validity": (1.0, 0.0, -1, 1.0),         # Discrete fail (0.0) on fakes
}

ALL_AV_DIMENSIONS = list(AV_FEATURE_SPECS.keys())

# Fallback spoofed artifacts for AV vectors if not in YAML
_VECTOR_ARTIFACT_DEFAULTS = {
    "IL-003": ["lip_sync_offset_ms", "blink_rate_deviation", "pad_liveness_confidence"],
    "CC-004": ["spectral_flatness_residual", "pitch_consistency_score"],
    "DF-001": ["metadata_anomaly_score", "font_compression_variance"],
    "DF-002": ["metadata_anomaly_score", "font_compression_variance"],
    "DF-004": ["metadata_anomaly_score", "mrz_checksum_validity"],
}

def _get_spoofed_artifacts(config: VectorConfig) -> list[str]:
    """Retrieve the specific artifact dimensions perturbed by this vector."""
    if config.generation_params:
        artifacts = config.generation_params.get("spoofed_artifact")
        if artifacts:
            return artifacts if isinstance(artifacts, list) else [artifacts]
    
    # Fallback to defaults
    return _VECTOR_ARTIFACT_DEFAULTS.get(config.vector_id, ["pad_liveness_confidence"])


def generate_legit_av_features(n: int) -> pd.DataFrame:
    """Generate genuine (legit) feature vectors for AV and document checks."""
    np.random.seed(random.randint(0, 10000))
    data: dict[str, list[float]] = {"is_fraud": [False] * n, "vector_id": [None] * n}
    
    for feature, (mean, std, _, _) in AV_FEATURE_SPECS.items():
        if feature == "mrz_checksum_validity":
            # Valid passports have valid MRZs 99.9% of the time
            vals = np.random.choice([1.0, 0.0], size=n, p=[0.999, 0.001])
        else:
            vals = np.random.normal(mean, std, size=n)
            
        data[feature] = np.clip(vals, 0.0, 1.0) if "score" in feature or "confidence" in feature or "validity" in feature else vals
        
    return pd.DataFrame(data)


def generate_fraud_av_features(config: VectorConfig, n: int) -> pd.DataFrame:
    """Generate fraudulent feature vectors.
    
    CRITICAL: Only shifts the SPECIFIC features named in the configuration
    `spoofed_artifact` mapping. All other features are drawn from the legit
    distribution. This prevents the classifier from finding lazy global correlations
    and ensures each vector represents a specifically targeted attack path.
    """
    np.random.seed(random.randint(0, 10000))
    data: dict[str, list[Any]] = {"is_fraud": [True] * n, "vector_id": [config.vector_id] * n}
    
    spoofed_artifacts = _get_spoofed_artifacts(config)
    
    for feature, (mean, std, direction, magnitude) in AV_FEATURE_SPECS.items():
        if feature in spoofed_artifacts:
            # Shift the targeted feature significantly
            if feature == "mrz_checksum_validity":
                # Forged IDs frequently mess up the MRZ checksum
                vals = np.random.choice([1.0, 0.0], size=n, p=[0.2, 0.8])
            else:
                shift = direction * magnitude
                # Add some variance to the fake artifact too
                vals = np.random.normal(mean + shift, std * 1.5, size=n)
        else:
            # Feature remains legit
            if feature == "mrz_checksum_validity":
                vals = np.random.choice([1.0, 0.0], size=n, p=[0.999, 0.001])
            else:
                vals = np.random.normal(mean, std, size=n)
                
        # Clip probabilities and scores
        if "score" in feature or "confidence" in feature or "validity" in feature:
            vals = np.clip(vals, 0.0, 1.0)
            
        data[feature] = vals
        
    return pd.DataFrame(data)
