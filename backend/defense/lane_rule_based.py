"""Rule-based detection lane.

Applies deterministic rules, blacklists, and threshold checks
to flag known-bad patterns immediately.
"""

from __future__ import annotations

from typing import Any


class RuleBasedLane:
    """Stub – no business logic yet."""

    def score(self, transaction: dict[str, Any]) -> float:
        """Return a risk score in [0, 1]."""
        raise NotImplementedError
