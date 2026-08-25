"""Tests for vector prevalence weights."""

import pytest
from backend.config.loader import load_vector_configs

def test_vectors_have_prevalence_weights():
    """Verify that every vector has a prevalence_weight assigned and at least 3 distinct weights exist."""
    vectors = load_vector_configs()
    weights = set()
    
    for vec in vectors:
        assert hasattr(vec, "prevalence_weight"), f"Vector {vec.vector_id} missing prevalence_weight"
        assert 1.0 <= vec.prevalence_weight <= 5.0, f"Vector {vec.vector_id} weight out of bounds"
        weights.add(vec.prevalence_weight)
        
    assert len(weights) >= 3, f"Expected at least 3 distinct prevalence weights, but found {len(weights)}: {weights}"
