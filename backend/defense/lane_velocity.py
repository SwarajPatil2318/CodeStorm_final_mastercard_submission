"""Velocity detection lane.

Analyses transaction velocity, frequency windows, and burst
patterns to flag anomalous activity.
"""

from __future__ import annotations

from typing import Any


class VelocityLane:
    """Stub – no business logic yet."""

    def score(self, transaction: dict[str, Any]) -> float:
        """Return a risk score in [0, 1]."""
        raise NotImplementedError
