"""ML-model scoring lane.

Runs the current champion model against incoming transactions
and returns a calibrated fraud probability.
"""

from __future__ import annotations

from typing import Any


class MLModelLane:
    """Stub – no business logic yet."""

    def score(self, transaction: dict[str, Any]) -> float:
        """Return a risk score in [0, 1]."""
        raise NotImplementedError
