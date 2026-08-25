"""Network / graph detection lane.

Uses graph-based analysis (e.g. community detection, centrality
measures) to identify fraud rings and collusion patterns.
"""

from __future__ import annotations

from typing import Any


class NetworkLane:
    """Stub – no business logic yet."""

    def score(self, transaction: dict[str, Any]) -> float:
        """Return a risk score in [0, 1]."""
        raise NotImplementedError
