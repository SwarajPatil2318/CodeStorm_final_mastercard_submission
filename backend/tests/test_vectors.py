"""Tests for the vector-config loader and the vectors.yaml registry.

Validates:
  - All 40+ entries load without error
  - Every modality has ≥ 3 vectors (taxonomy balance check)
  - vector_ids are unique
  - Loader rejects malformed YAML gracefully
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from textwrap import dedent

import pytest

from backend.config.loader import VectorConfigLoadError, load_vector_configs
from backend.schemas.models import Modality

MIN_VECTORS = 40
MIN_PER_MODALITY = 3


class TestVectorConfigLoading:
    """Tests that vectors.yaml loads and passes schema validation."""

    def test_all_vectors_load_without_error(self) -> None:
        """Every entry in vectors.yaml must parse into a valid VectorConfig."""
        configs = load_vector_configs()
        assert len(configs) >= MIN_VECTORS, (
            f"Expected ≥{MIN_VECTORS} vectors, got {len(configs)}"
        )

    def test_every_modality_has_minimum_coverage(self) -> None:
        """Each Modality enum value must have ≥ 3 vectors assigned."""
        configs = load_vector_configs()
        counts = Counter(cfg.modality for cfg in configs)

        for modality in Modality:
            actual = counts.get(modality, 0)
            assert actual >= MIN_PER_MODALITY, (
                f"Modality '{modality.value}' has only {actual} vectors, "
                f"need ≥{MIN_PER_MODALITY}. Rebalance vectors.yaml."
            )

    def test_vector_ids_are_unique(self) -> None:
        """No two entries may share the same vector_id."""
        configs = load_vector_configs()
        ids = [cfg.vector_id for cfg in configs]
        dupes = [vid for vid, n in Counter(ids).items() if n > 1]
        assert not dupes, f"Duplicate vector_ids: {dupes}"

    def test_all_entries_have_generation_params(self) -> None:
        """Every vector should have at least one generation param."""
        configs = load_vector_configs()
        empty = [c.vector_id for c in configs if not c.generation_params]
        assert not empty, f"Vectors with empty generation_params: {empty}"

    def test_all_entries_have_real_world_grounding(self) -> None:
        """Every vector's real_world_grounding should be substantive (>50 chars)."""
        configs = load_vector_configs()
        short = [
            c.vector_id
            for c in configs
            if len(c.real_world_grounding.strip()) < 50
        ]
        assert not short, f"Vectors with too-short grounding: {short}"

    def test_difficulty_distribution_is_reasonable(self) -> None:
        """Sanity: not all vectors should cluster at one difficulty level."""
        configs = load_vector_configs()
        difficulties = [c.expected_difficulty for c in configs]
        assert min(difficulties) < 0.5, "No easy vectors — check distribution"
        assert max(difficulties) > 0.7, "No hard vectors — check distribution"

    def test_categories_cover_all_eleven(self) -> None:
        """All 11 required categories must be represented."""
        configs = load_vector_configs()
        categories = {c.category for c in configs}
        expected = {
            "Identity Layer",
            "Social Engineering & Human Channel",
            "Document & Artifact Forgery",
            "Card-Present & Contactless",
            "Card-Not-Present & E-Commerce",
            "Real-Time & Faster Payment Rails",
            "Business Payments & B2B Rails",
            "Crypto & Digital Asset Payments",
            "Meta-Attacks on AI Defenses",
            "Fraud Infrastructure as a Service",
            "Cross-Cutting Vulnerabilities",
        }
        missing = expected - categories
        assert not missing, f"Missing categories: {missing}"


class TestLoaderErrorHandling:
    """Tests that the loader fails loudly on bad input."""

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        """Pointing at a nonexistent file must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_vector_configs(tmp_path / "nope.yaml")

    def test_malformed_entry_reports_vector_id(self, tmp_path: Path) -> None:
        """A bad entry must surface the vector_id in the error message."""
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(
            dedent("""\
                vectors:
                  - vector_id: BAD-001
                    name: Broken Vector
                    category: Test
                    modality: tabular
                    network_level: single_issuer
                    real_world_grounding: Some grounding text here
                    expected_difficulty: 1.5
            """)
        )
        with pytest.raises(VectorConfigLoadError, match="BAD-001"):
            load_vector_configs(bad_yaml)

    def test_invalid_modality_reports_vector_id(self, tmp_path: Path) -> None:
        """An invalid modality enum must surface the vector_id."""
        bad_yaml = tmp_path / "bad_mod.yaml"
        bad_yaml.write_text(
            dedent("""\
                vectors:
                  - vector_id: MOD-001
                    name: Bad Modality
                    category: Test
                    modality: hologram
                    network_level: single_issuer
                    real_world_grounding: Some grounding text here
                    expected_difficulty: 0.5
            """)
        )
        with pytest.raises(VectorConfigLoadError, match="MOD-001"):
            load_vector_configs(bad_yaml)

    def test_empty_vectors_list_raises(self, tmp_path: Path) -> None:
        """An empty vectors list must raise VectorConfigLoadError."""
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("vectors: []\n")
        with pytest.raises(VectorConfigLoadError, match="empty"):
            load_vector_configs(empty_yaml)
