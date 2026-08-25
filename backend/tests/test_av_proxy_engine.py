"""Tests for the Audio/Visual Proxy Engine."""

from __future__ import annotations

import numpy as np
import pytest

from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality, VectorConfig
from backend.engines.av_proxy_engine import (
    ALL_AV_DIMENSIONS,
    _get_spoofed_artifacts,
    generate_legit_av_features,
    generate_fraud_av_features,
)

@pytest.fixture(scope="module")
def av_vectors() -> list[VectorConfig]:
    return [v for v in load_vector_configs() if v.modality == Modality.AUDIO_VISUAL]

def test_av_vectors_run_no_exceptions(av_vectors):
    """(2) Run for every modality=audio_visual vector with no exceptions."""
    assert len(av_vectors) > 0, "No audio_visual vectors found."
    
    # Run legit
    legit_df = generate_legit_av_features(n=10)
    assert len(legit_df) == 10
    
    # Run fraud for each vector
    for vec in av_vectors:
        fraud_df = generate_fraud_av_features(vec, n=10)
        assert len(fraud_df) == 10
        assert all(fraud_df["is_fraud"] == True)
        assert all(fraud_df["vector_id"] == vec.vector_id)
        
        # Verify all columns exist
        for dim in ALL_AV_DIMENSIONS:
            assert dim in fraud_df.columns

def _compute_z_scores(legit_df, fraud_df, feature):
    """Helper to compute absolute z-score of a feature."""
    legit_vals = legit_df[feature].values
    fraud_vals = fraud_df[feature].values
    
    legit_mean = legit_vals.mean()
    legit_std = legit_vals.std()
    
    if legit_std < 1e-6:
        return 0.0
    
    z_scores = np.abs((fraud_vals - legit_mean) / legit_std)
    return z_scores.mean()

def test_targeted_perturbation(av_vectors):
    """(1) Each vector's fraud samples are significantly different from legit 
    ONLY on its configured artifact dimension(s)."""
    
    legit_df = generate_legit_av_features(n=500)
    
    for vec in av_vectors:
        fraud_df = generate_fraud_av_features(vec, n=500)
        
        spoofed_artifacts = _get_spoofed_artifacts(vec)
        
        for feature in ALL_AV_DIMENSIONS:
            if feature == "mrz_checksum_validity":
                # Special handling for discrete feature
                legit_fail_rate = (legit_df[feature] == 0.0).mean()
                fraud_fail_rate = (fraud_df[feature] == 0.0).mean()
                
                if feature in spoofed_artifacts:
                    assert fraud_fail_rate > legit_fail_rate + 0.5, f"[{vec.vector_id}] MRZ checksum should fail much more often."
                else:
                    assert abs(fraud_fail_rate - legit_fail_rate) < 0.1, f"[{vec.vector_id}] MRZ checksum should be unaffected."
                continue
            
            z_score = _compute_z_scores(legit_df, fraud_df, feature)
            
            if feature in spoofed_artifacts:
                assert z_score > 2.0, f"[{vec.vector_id}] Perturbed feature '{feature}' has low z-score {z_score:.2f} < 2.0"
            else:
                assert z_score < 1.0, f"[{vec.vector_id}] Unperturbed feature '{feature}' has high z-score {z_score:.2f} >= 1.0 (leakage!)"
