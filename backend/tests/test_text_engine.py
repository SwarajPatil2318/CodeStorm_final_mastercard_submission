"""Tests for the text engine."""

from __future__ import annotations

import pytest
from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality, VectorConfig
from backend.engines.text_engine import (
    generate_fraud_text,
    generate_legit_corpus,
    deduplicate_texts,
    _generate_from_prompt
)

@pytest.fixture(scope="module")
def text_vectors() -> list[VectorConfig]:
    return [v for v in load_vector_configs() if v.modality == Modality.TEXT]

def test_text_vectors_generate_non_empty_non_identical(text_vectors):
    """(1) Every modality=text vector generates non-empty, non-identical samples."""
    for vec in text_vectors:
        samples = generate_fraud_text(vec, n=5)
        
        # Check length
        assert len(samples) == 5
        
        # Check non-empty
        for sample in samples:
            assert len(sample["text"].strip()) > 0
            assert sample["vector_id"] == vec.vector_id
            assert sample["is_fraud"] is True
            
        # Check non-identical
        texts = [s["text"] for s in samples]
        unique_texts = set(texts)
        assert len(unique_texts) > 1, f"Vector {vec.vector_id} generated identical samples."


def test_urgency_heuristic_higher_for_fraud():
    """(2) Generated text for 'urgency' primitive scores higher on simple urgency heuristic."""
    # Find a vector that should map to urgency
    urgency_vec = next(v for v in load_vector_configs() if v.vector_id == "SE-001")
    
    fraud_samples = generate_fraud_text(urgency_vec, n=10)
    legit_samples = generate_legit_corpus(n=10)
    
    urgency_lexicon = ["urgent", "immediately", "now", "alert", "suspicious", "secure", "suspended", "today", "act", "pressing", "distress"]
    
    def urgency_score(text: str) -> int:
        return sum(1 for word in urgency_lexicon if word in text.lower())
    
    fraud_score = sum(urgency_score(s["text"]) for s in fraud_samples)
    legit_score = sum(urgency_score(s["text"]) for s in legit_samples)
    
    # We expect fraud (which is prompted to be urgent) to use more urgency words than legit (which is routine).
    # Even with a mock LLM, the prompt itself contains these words, which leaks into the mock output.
    assert fraud_score > legit_score, f"Fraud urgency score ({fraud_score}) not higher than legit ({legit_score})"


def test_deduplication_reduces_duplicates():
    """(3) Deduplication reduces near-duplicate count on a repetitive corpus."""
    # Generate a repetitive corpus (mock LLM low temperature will repeat exact strings, real LLM will repeat similar ones)
    repetitive_texts = _generate_from_prompt("Generate an urgent message.", n=10, temperature=0.0)
    
    # If the LLM generates 20 copies of the same thing (2*n attempts), deduplication should catch it.
    # We'll test the deduplicate_texts function directly with highly similar texts.
    
    manual_repetitive = [
        "This is an urgent message you must act now.",
        "This is an urgent message you must act now.",
        "This is an urgent message you must act now!", # 1 char diff
        "Please send the money to the new account.",
        "Please send the money to the new account.",
    ]
    
    deduped = deduplicate_texts(manual_repetitive, threshold=0.90)
    
    # Should reduce the 5 texts down to 2 distinct clusters
    assert len(deduped) < len(manual_repetitive)
    assert len(deduped) == 2, f"Expected 2 unique clusters, got {len(deduped)}"

