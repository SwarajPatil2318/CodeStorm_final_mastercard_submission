"""Tests for scenario allocation utilities."""

import pytest
from backend.schemas.models import VectorConfig
from backend.engines.scenario_utils import allocate_fraud_budget

def create_mock_vector(vid: str, weight: float) -> VectorConfig:
    return VectorConfig(
        vector_id=vid,
        name=vid,
        category="Test",
        modality="tabular",
        description="Test",
        real_world_grounding="Test",
        prevalence_weight=weight,
        network_level="single_issuer",
        expected_difficulty=0.5
    )

def test_allocation_sums_exactly():
    """(1) Allocated budget sums exactly to total_fraud_n for both modes."""
    vectors = [
        create_mock_vector("V1", 1.0),
        create_mock_vector("V2", 2.0),
        create_mock_vector("V3", 5.0),
    ]
    
    uniform = allocate_fraud_budget(vectors, 100, "uniform")
    assert sum(uniform.values()) == 100
    
    prevalence = allocate_fraud_budget(vectors, 100, "prevalence")
    assert sum(prevalence.values()) == 100

def test_allocation_proportionality():
    """(2) Under prevalence weighting, a vector with 2x weight gets ~2x allocation."""
    vectors = [
        create_mock_vector("V1", 2.0),
        create_mock_vector("V2", 4.0),
    ]
    
    alloc = allocate_fraud_budget(vectors, 300, "prevalence")
    # Exact math: V1 should get 100, V2 should get 200
    assert alloc["V1"] == 100
    assert alloc["V2"] == 200

def test_no_zero_allocation_due_to_rounding():
    """(3) Every vector gets at least 1 sample even at low weight."""
    vectors = [
        create_mock_vector("V1", 1.0),
        create_mock_vector("V2", 5.0),
    ]
    
    # 51 total samples, weights are 1 and 50. 
    # V1 math share: 1, V2 math share: 50
    alloc = allocate_fraud_budget(vectors, 51, "prevalence")
    assert alloc["V1"] >= 1
    
    # Even with fewer samples, it forces at least 1
    alloc2 = allocate_fraud_budget(vectors, 10, "prevalence")
    assert sum(alloc2.values()) == 10
    assert alloc2["V1"] >= 1
    assert alloc2["V2"] == 9
