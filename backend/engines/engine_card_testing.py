"""Card-testing / BIN-attack engine.

Generates synthetic card-testing fraud vectors: rapid low-value
authorisation attempts across a range of BINs to identify valid
card numbers.
"""

from __future__ import annotations

from typing import Any


class CardTestingEngine:
    """Stub – no business logic yet."""

    def generate(self, *, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return a batch of card-testing attack vectors."""
        raise NotImplementedError
