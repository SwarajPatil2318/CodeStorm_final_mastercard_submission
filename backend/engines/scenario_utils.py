"""Scenario utilities for budget allocation and filtering."""

from __future__ import annotations

import math
from backend.schemas.models import VectorConfig

def allocate_fraud_budget(vectors: list[VectorConfig], total_fraud_n: int, weighting: str = "prevalence") -> dict[str, int]:
    """Allocate total_fraud_n across vectors based on the specified weighting mode.
    
    Args:
        vectors: List of VectorConfig objects.
        total_fraud_n: Total number of fraud samples to allocate.
        weighting: "prevalence" (weighted by vector.prevalence_weight) or "uniform" (even split).
        
    Returns:
        Dictionary mapping vector_id to allocated sample count.
    """
    if not vectors:
        return {}
    if total_fraud_n <= 0:
        return {v.vector_id: 0 for v in vectors}
        
    allocation = {v.vector_id: 0 for v in vectors}
    
    if weighting == "uniform":
        base = total_fraud_n // len(vectors)
        remainder = total_fraud_n % len(vectors)
        for i, v in enumerate(vectors):
            allocation[v.vector_id] = base + (1 if i < remainder else 0)
        return allocation
        
    elif weighting == "prevalence":
        # Extract weights and ensure minimum allocation
        weights = {v.vector_id: v.prevalence_weight for v in vectors}
        total_weight = sum(weights.values())
        
        if total_weight == 0:
            return allocate_fraud_budget(vectors, total_fraud_n, "uniform")
            
        # First pass: Allocate proportional amounts, ensuring at least 1 sample per vector
        # if total_fraud_n >= len(vectors). If total_fraud_n < len(vectors), some will be 0.
        allocated_so_far = 0
        for v in vectors:
            # Calculate exact mathematical share
            share = (weights[v.vector_id] / total_weight) * total_fraud_n
            # Round down, but enforce a minimum of 1 if there's enough budget
            count = max(1, math.floor(share)) if total_fraud_n >= len(vectors) else math.floor(share)
            allocation[v.vector_id] = count
            allocated_so_far += count
            
        # If we over-allocated due to the `max(1, ...)` logic, we need to claw back from the highest weighted vectors
        while allocated_so_far > total_fraud_n:
            # Find the vector with the highest allocation that has > 1 sample
            eligible = [v for v in vectors if allocation[v.vector_id] > 1]
            if not eligible:
                # Fallback if we can't reduce any further without hitting 0 (should only happen if total_fraud_n < len(vectors))
                eligible = vectors
            
            # Sort by weight ascending (so we reduce from the least weighted among the eligible? No, 
            # actually if we over-allocated, we should reduce from the most over-represented. 
            # Simplest is just to take 1 from the highest allocated.)
            eligible.sort(key=lambda v: allocation[v.vector_id], reverse=True)
            allocation[eligible[0].vector_id] -= 1
            allocated_so_far -= 1
            
        # If we under-allocated (remainder), distribute it to the highest weighted vectors
        if allocated_so_far < total_fraud_n:
            remainder = total_fraud_n - allocated_so_far
            # Sort vectors by weight descending
            sorted_vecs = sorted(vectors, key=lambda v: weights[v.vector_id], reverse=True)
            for i in range(remainder):
                v = sorted_vecs[i % len(sorted_vecs)]
                allocation[v.vector_id] += 1
                
        return allocation
        
    else:
        raise ValueError(f"Unknown weighting mode: {weighting}")
