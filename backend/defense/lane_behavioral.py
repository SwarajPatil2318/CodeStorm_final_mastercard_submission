"""Behavioral detection lane.

Profiles user behaviour over time and flags deviations from
established patterns (spending habits, geo, device, etc.).
"""

from __future__ import annotations

from typing import Any


class BehavioralLane:
    """Stub – no business logic yet."""

    def score(self, transaction: dict[str, Any]) -> float:
        """Return a risk score in [0, 1]."""
        raise NotImplementedError
