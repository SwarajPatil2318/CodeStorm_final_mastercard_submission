"""Smoke test – verifies the API health endpoint responds."""

from __future__ import annotations


def test_health_endpoint(client):
    """GET /health should return 200 with status ok."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
