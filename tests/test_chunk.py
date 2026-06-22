"""Tests for chunk.py — paragraph group chunking + embedding composition."""

from __future__ import annotations

import numpy as np

from lethe.chunk import chunk_page, compose_page_embedding


class TestChunkPage:
    def test_splits_on_headers_preserving_content(self) -> None:
        text = (
            "# Title\n\nIntro paragraph.\n\n## Section A\n\n"
            "Content A.\n\n## Section B\n\nContent B."
        )
        chunks = chunk_page(text, min_chars=10)
        assert len(chunks) >= 2
        assert any("Section A" in c for c in chunks)
        assert any("Section B" in c for c in chunks)
        joined = " ".join(chunks)
        assert "Content A" in joined and "Content B" in joined

    def test_merges_small_sections(self) -> None:
        text = "# A\n\nShort.\n\n# B\n\n" + "Long paragraph. " * 30
        chunks = chunk_page(text, min_chars=200)
        for c in chunks:
            assert len(c) >= 50 or len(chunks) == 1

    def test_caps_oversized_with_and_without_sentence_boundaries(self) -> None:
        with_sentences = "Sentence one. " * 200
        chunks = chunk_page(with_sentences, max_chars=500)
        for c in chunks:
            assert len(c) <= 600

        no_sentences = "x" * 5000
        chunks = chunk_page(no_sentences, max_chars=1000)
        for c in chunks:
            assert len(c) <= 1000


class TestComposePageEmbedding:
    def test_l2_normalized_position_weighted_with_edge_cases(self) -> None:
        rng = np.random.default_rng(42)
        embs = rng.standard_normal((5, 128)).astype(np.float32)
        result = compose_page_embedding(embs)
        assert abs(float(np.linalg.norm(result)) - 1.0) < 1e-5

        e1 = np.array([1.0, 0.0], dtype=np.float32)
        e2 = np.array([0.0, 1.0], dtype=np.float32)
        result2 = compose_page_embedding(np.stack([e1, e2]))
        assert result2[0] > result2[1], "First chunk (w=1.0) should dominate"

        np.testing.assert_array_almost_equal(
            compose_page_embedding(np.array([[1.0, 0.0, 0.0]], dtype=np.float32)),
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            compose_page_embedding(np.empty((0, 3), dtype=np.float32)),
            np.zeros(3, dtype=np.float32),
        )
