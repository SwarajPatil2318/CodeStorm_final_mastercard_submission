"""Global reproducibility seed management.

Call :func:`set_seed` once at program start.  Every engine that uses
``random`` or ``numpy.random`` will then produce deterministic output.

Usage::

    from backend.utils.seeding import set_seed
    set_seed(42)
"""

from __future__ import annotations

import random

import numpy as np

_GLOBAL_SEED: int | None = None


def set_seed(seed: int) -> None:
    """Seed all PRNGs used by the engines."""
    global _GLOBAL_SEED
    _GLOBAL_SEED = seed
    random.seed(seed)
    np.random.seed(seed)


def get_seed() -> int | None:
    """Return the current global seed, or ``None`` if unset."""
    return _GLOBAL_SEED
