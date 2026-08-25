"""YAML → VectorConfig loader with strict per-entry validation.

Usage::

    from backend.config.loader import load_vector_configs
    configs = load_vector_configs()            # uses default path
    configs = load_vector_configs("custom.yaml")  # or a custom path

Any malformed entry surfaces a clear error including the ``vector_id``
(or list index if vector_id itself is missing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from backend.schemas.models import VectorConfig

_DEFAULT_PATH = Path(__file__).parent / "vectors.yaml"


class VectorConfigLoadError(Exception):
    """Raised when one or more vector entries fail validation."""


def load_vector_configs(
    path: str | Path | None = None,
) -> list[VectorConfig]:
    """Parse *vectors.yaml* and return validated :class:`VectorConfig` objects.

    Parameters
    ----------
    path:
        Path to the YAML file.  Defaults to ``backend/config/vectors.yaml``.

    Returns
    -------
    list[VectorConfig]

    Raises
    ------
    VectorConfigLoadError
        If any entry fails Pydantic validation.  The message includes the
        ``vector_id`` (or positional index) and the full validation errors.
    FileNotFoundError
        If the YAML file does not exist.
    """
    filepath = Path(path) if path else _DEFAULT_PATH

    if not filepath.exists():
        raise FileNotFoundError(f"Vector config not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    entries: list[dict[str, Any]] = raw.get("vectors", [])
    if not entries:
        raise VectorConfigLoadError(
            f"No 'vectors' key or empty list in {filepath}"
        )

    configs: list[VectorConfig] = []
    errors: list[str] = []

    for idx, entry in enumerate(entries):
        vec_id = entry.get("vector_id", f"<index {idx}>")
        try:
            configs.append(VectorConfig(**entry))
        except ValidationError as exc:
            errors.append(f"[{vec_id}] {exc}")

    if errors:
        header = f"{len(errors)} vector(s) failed validation:\n"
        raise VectorConfigLoadError(header + "\n".join(errors))

    return configs
