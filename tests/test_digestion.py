"""Tests for arbitrary-length digestion: gist, token estimation, chunk queries, similarity."""

from __future__ import annotations

import numpy as np
import pytest

from lethe.din.operations import SynthesizeOp
from lethe.graph.indexes import compute_similar_pairs
from lethe.graph.queries import extract_evidence_data
from lethe.graph.schema import (
    CandidateNode,
    EvidenceNode,
    NodeId,
    NodeType,
    ShortId,
    Verbosity,
    gist,
)


def _ev(nid: str, content: str = "test") -> EvidenceNode:
    rng = np.random.default_rng(hash(nid) % 2**32)
    emb = rng.standard_normal(8).astype(np.float32)
    emb /= max(float(np.linalg.norm(emb)), 1e-10)
    return EvidenceNode(
        id=NodeId(nid),
        short_id=ShortId(f"e-{nid[:4]}"),
        content=content,
        embed_text=content,
        strength=0.7,
        embedding=emb,
    )


class TestGist:
    def test_verbosity_levels(self) -> None:
        text = "First sentence here. Second sentence follows."
        assert gist(text, Verbosity.VERBATIM) == text
        g = gist(text, Verbosity.GIST)
        assert "First sentence" in g
        assert "Second" not in g
        assert len(gist("A" * 200, Verbosity.GIST)) <= 120


class TestEstimatedTokens:
    def test_verbosity_token_estimation_and_fallback(self) -> None:
        ev = _ev("a", content="x" * 300)
        c = CandidateNode(node=ev, pagerank_score=0.5)
        overhead_chars = c.serialization_overhead_chars()
        assert overhead_chars > 0, "serialization overhead must be positive"
        verbatim = c.estimated_tokens(Verbosity.VERBATIM)
        gist = c.estimated_tokens(Verbosity.GIST)
        assert verbatim >= gist, "VERBATIM should be >= GIST"

        zero_tok = _ev("b", content="x" * 400)
        c0 = CandidateNode(node=zero_tok, pagerank_score=0.5)
        assert c0.estimated_tokens() >= 100


class TestSerializeContext:
    def test_source_description_presence(self) -> None:
        with_src = EvidenceNode(
            id=NodeId("e1"),
            content="chunk",
            embed_text="chunk",
            source_description="React Hooks §3",
        )
        assert 'src="React Hooks §3"' in with_src.serialize_context(Verbosity.VERBATIM)
        assert "src=" not in EvidenceNode(
            id=NodeId("e2"), content="test", embed_text="test"
        ).serialize_context(Verbosity.VERBATIM)


class TestExtractEvidenceData:
    def test_all_evidence_extracted(self) -> None:
        nodes: dict[NodeId, NodeType] = {
            NodeId("p1"): _ev("p1"),
            NodeId("c1"): _ev("c1"),
            NodeId("c2"): _ev("c2"),
        }
        all_embs, _ = extract_evidence_data(nodes)
        assert all_embs.shape[0] == 3


class TestSimilarPairsBasic:
    def test_similar_pair_found(self) -> None:
        ev1 = _ev("a", content="identical content here")
        shared_emb = ev1.embedding.copy()
        ev2 = EvidenceNode(
            id=NodeId("b"),
            short_id=ShortId("e-b"),
            content="identical content here",
            embed_text="identical content here",
            strength=0.7,
            embedding=shared_emb,
        )
        nodes: dict[NodeId, NodeType] = {NodeId("a"): ev1, NodeId("b"): ev2}
        edges = compute_similar_pairs(nodes, threshold=0.0)
        assert len(edges) >= 1


class TestConstructionValidation:
    """Invariant enforcement at construction."""

    def test_synthesize_needs_two_ids(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            SynthesizeOp(evidence_short_ids=(ShortId("e-0001"),), summary="x")
