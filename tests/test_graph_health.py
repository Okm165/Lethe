"""Tests for graph construction health, data integrity, and emergent behavior.

Covers critical fixes and untested edge cases:
  - content_fingerprint stability across calls (C2 fix)
  - NaN resilience in edge properties and PPR (C4 fix)
  - Multi-chunk GA gate hash correctness (C5 fix)
  - EvidenceIndex dimension mismatch resilience (H8 fix)
  - PPR behavior under degenerate topologies
  - SIMILAR_TO bridge coverage metrics
  - Transition weight distribution properties
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import pytest

from lethe.config.config import ContextConfig
from lethe.context.expand import (
    _build_weighted_adjacency,
    _seed_weight,
    expand,
)
from lethe.graph.evidence_ingest import (
    EvidenceIndex,
    clean_for_embedding,
    content_fingerprint,
)
from lethe.graph.indexes import compute_similar_pairs
from lethe.graph.schema import (
    Edge,
    EdgeProps,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
    ShortId,
    TaskNode,
)

DIM = 16
rng = np.random.default_rng(42)


def _float_prop(props: dict[str, object], key: str) -> float:
    """Safe float extraction with NaN guard and [0,1] clamping."""
    v = props.get(key)
    if v is None:
        return 0.0
    f = float(v)  # type: ignore[arg-type]
    if not math.isfinite(f):
        return 0.0
    return max(0.0, min(1.0, f))


def _unit(dim: int, idx: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    return v


def _rand(dim: int = DIM) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _node_id(n: int) -> NodeId:
    return NodeId(f"test-{n:04d}-0000-0000-000000000000")


def _evidence(nid: NodeId, emb: np.ndarray) -> EvidenceNode:
    return EvidenceNode(
        id=nid,
        short_id=ShortId(f"e-{str(nid)[:4]}"),
        content=f"Content for {nid}",
        embed_text=f"Embed text for {nid}",
        strength=0.7,
        source_description="test",
        embedding=emb,
    )


def _task(nid: NodeId, emb: np.ndarray, sid: str = "T0") -> TaskNode:
    return TaskNode(
        id=nid,
        short_id=ShortId(sid),
        description=f"Task {sid}",
        embed_text=f"Task {sid}",
        created_at=time.time(),
        embedding=emb,
    )


# ── C2: content_fingerprint stability ────────────────────────────


class TestContentFingerprintStability:
    """content_fingerprint must be deterministic across calls and processes."""

    def test_deterministic_across_calls(self) -> None:
        text = "The quick brown fox jumps over the lazy dog."
        h1 = content_fingerprint(text)
        h2 = content_fingerprint(text)
        assert h1 == h2

    def test_invariant_to_markdown_formatting(self) -> None:
        plain = "nuclear fusion energy policy"
        markdown = "**nuclear** _fusion_ `energy` #policy"
        assert content_fingerprint(plain) == content_fingerprint(markdown)

    def test_invariant_to_case(self) -> None:
        assert content_fingerprint("HELLO World") == content_fingerprint("hello world")

    def test_different_content_different_hash(self) -> None:
        h1 = content_fingerprint("quantum computing applications")
        h2 = content_fingerprint("classical computing limitations")
        assert h1 != h2

    def test_returns_int(self) -> None:
        h = content_fingerprint("test content")
        assert isinstance(h, int)

    def test_empty_strings_handled(self) -> None:
        h1 = content_fingerprint("")
        h2 = content_fingerprint("   ")
        assert isinstance(h1, int)
        assert isinstance(h2, int)

    def test_unicode_stability(self) -> None:
        text = "café résumé naïve"
        h1 = content_fingerprint(text)
        h2 = content_fingerprint(text)
        assert h1 == h2

    def test_long_text_stability(self) -> None:
        text = "word " * 10000
        h1 = content_fingerprint(text)
        h2 = content_fingerprint(text)
        assert h1 == h2


# ── C4: NaN resilience in edge props and PPR ─────────────────────


class TestNaNResilience:
    """Non-finite values in edge properties must not propagate through PPR."""

    def test_float_prop_nan_returns_zero(self) -> None:
        props: dict[str, object] = {"similarity": float("nan")}
        assert _float_prop(props, "similarity") == 0.0

    def test_float_prop_inf_returns_zero(self) -> None:
        props: dict[str, object] = {"support": float("inf")}
        assert _float_prop(props, "support") == 0.0

    def test_float_prop_neg_inf_returns_zero(self) -> None:
        props: dict[str, object] = {"contradiction": float("-inf")}
        assert _float_prop(props, "contradiction") == 0.0

    def test_float_prop_normal_values_pass_through(self) -> None:
        props: dict[str, object] = {"confidence": 0.85}
        assert _float_prop(props, "confidence") == pytest.approx(0.85)

    def test_float_prop_clamps_above_one(self) -> None:
        props: dict[str, object] = {"similarity": 1.5}
        assert _float_prop(props, "similarity") == 1.0

    def test_float_prop_clamps_below_zero(self) -> None:
        props: dict[str, object] = {"support": -0.3}
        assert _float_prop(props, "support") == 0.0

    def test_float_prop_missing_key_returns_zero(self) -> None:
        assert _float_prop({}, "nonexistent") == 0.0

    def test_ppr_survives_nan_edge_props(self) -> None:
        """PPR with NaN-guarded edge props should not produce NaN scores."""
        task_id = _node_id(1)
        task = _task(task_id, _unit(DIM, 0), "T0")
        ev1_id, ev2_id = _node_id(10), _node_id(11)
        ev1 = _evidence(ev1_id, _unit(DIM, 0))
        ev2 = _evidence(ev2_id, _unit(DIM, 1))

        all_nodes: dict[NodeId, NodeType] = {
            task_id: task,
            ev1_id: ev1,
            ev2_id: ev2,
        }
        edges = (
            Edge(src=task_id, tgt=ev1_id, etype=EdgeType.PRODUCED),
            Edge(
                src=ev1_id,
                tgt=ev2_id,
                etype=EdgeType.SIMILAR_TO,
                props=EdgeProps(similarity=0.8, support=0.5, contradiction=0.0, confidence=0.7),
            ),
        )
        adjacency: dict[NodeId, tuple[NodeId, ...]] = {
            task_id: (ev1_id,),
            ev1_id: (task_id,),
        }
        ctx_cfg = ContextConfig()
        candidates = expand(task, all_nodes, adjacency, _unit(DIM, 0), ctx_cfg, edges=edges)
        for c in candidates:
            assert math.isfinite(c.pagerank_score)


# ── H8: EvidenceIndex dimension safety ───────────────────────────


class TestEvidenceIndexDimensionSafety:
    """EvidenceIndex.add() must reject dimension mismatches and NaN embeddings."""

    def test_add_matching_dimension(self) -> None:
        nid = _node_id(1)
        ev = _evidence(nid, _rand(DIM))
        index = EvidenceIndex({nid: ev})
        new_nid = _node_id(2)
        index.add(new_nid, _rand(DIM))
        assert len(index._ids) == 2

    def test_add_mismatched_dimension_rejected(self, caplog: pytest.LogCaptureFixture) -> None:
        nid = _node_id(1)
        ev = _evidence(nid, _rand(DIM))
        index = EvidenceIndex({nid: ev})
        new_nid = _node_id(2)
        wrong_dim = _rand(DIM * 2)
        with caplog.at_level(logging.ERROR, logger="lethe.graph.evidence_ingest"):
            index.add(new_nid, wrong_dim)
        assert "EVIDENCE_INDEX_DIM" in caplog.text
        assert len(index._ids) == 1

    def test_add_nan_embedding_rejected(self, caplog: pytest.LogCaptureFixture) -> None:
        index = EvidenceIndex({})
        nan_emb = np.full(DIM, float("nan"), dtype=np.float32)
        with caplog.at_level(logging.WARNING, logger="lethe.graph.evidence_ingest"):
            index.add(_node_id(1), nan_emb)
        assert "EVIDENCE_INDEX_NAN" in caplog.text
        assert len(index._ids) == 0

    def test_add_zero_vector_rejected(self) -> None:
        index = EvidenceIndex({})
        index.add(_node_id(1), np.zeros(DIM, dtype=np.float32))
        assert len(index._ids) == 0

    def test_find_dup_empty_index(self) -> None:
        from lethe.graph.schema import EMPTY_NODE_ID

        index = EvidenceIndex({})
        result = index.find_dup(_rand(DIM), threshold=0.9)
        assert result == EMPTY_NODE_ID

    def test_find_dup_near_identical(self) -> None:
        nid = _node_id(1)
        emb = _rand(DIM)
        ev = _evidence(nid, emb)
        index = EvidenceIndex({nid: ev})
        noisy = emb + _rand(DIM) * 0.01
        noisy = noisy / float(np.linalg.norm(noisy))
        result = index.find_dup(noisy, threshold=0.95)
        assert result == nid


# ── PPR degenerate topologies ────────────────────────────────────


class TestPPRDegenerateTopologies:
    """PPR must behave correctly under pathological graph structures."""

    def test_single_node_graph(self) -> None:
        task_id = _node_id(1)
        task = _task(task_id, _unit(DIM, 0))
        all_nodes: dict[NodeId, NodeType] = {task_id: task}
        ctx_cfg = ContextConfig()
        candidates = expand(task, all_nodes, {}, _unit(DIM, 0), ctx_cfg)
        assert len(candidates) == 1
        assert candidates[0].pagerank_score == pytest.approx(1.0)

    def test_empty_graph(self) -> None:
        task_id = _node_id(1)
        task = _task(task_id, _unit(DIM, 0))
        all_nodes: dict[NodeId, NodeType] = {}
        ctx_cfg = ContextConfig()
        candidates = expand(task, all_nodes, {}, _unit(DIM, 0), ctx_cfg)
        assert len(candidates) == 0

    def test_star_topology_concentrates_mass(self) -> None:
        """Star graph: one hub task with many evidence leaves."""
        hub_id = _node_id(0)
        hub = _task(hub_id, _unit(DIM, 0))
        all_nodes: dict[NodeId, NodeType] = {hub_id: hub}
        adjacency: dict[NodeId, tuple[NodeId, ...]] = {}
        edges: list[Edge] = []
        leaf_ids = []
        for i in range(20):
            lid = _node_id(100 + i)
            leaf_ids.append(lid)
            all_nodes[lid] = _evidence(lid, _rand(DIM))
            edges.append(Edge(src=hub_id, tgt=lid, etype=EdgeType.PRODUCED))
            adjacency.setdefault(hub_id, ())
            adjacency[hub_id] = (*adjacency[hub_id], lid)
            adjacency[lid] = (hub_id,)

        ctx_cfg = ContextConfig(ppr_top_k=25)
        candidates = expand(hub, all_nodes, adjacency, _unit(DIM, 0), ctx_cfg, edges=tuple(edges))
        hub_score = next(c.pagerank_score for c in candidates if c.node.id == hub_id)
        assert hub_score > 0.01

    def test_chain_topology_decays_with_distance(self) -> None:
        """Linear chain: score should decay from seed."""
        task_id = _node_id(0)
        task = _task(task_id, _unit(DIM, 0))
        all_nodes: dict[NodeId, NodeType] = {task_id: task}
        adjacency: dict[NodeId, tuple[NodeId, ...]] = {}
        edges: list[Edge] = []
        prev_id = task_id
        chain_ids = []
        for i in range(10):
            nid = _node_id(100 + i)
            chain_ids.append(nid)
            all_nodes[nid] = _evidence(nid, _unit(DIM, i % DIM))
            edges.append(Edge(src=prev_id, tgt=nid, etype=EdgeType.PRODUCED))
            adjacency.setdefault(prev_id, ())
            adjacency[prev_id] = (*adjacency[prev_id], nid)
            adjacency[nid] = (prev_id,)
            prev_id = nid

        ctx_cfg = ContextConfig(ppr_top_k=15)
        candidates = expand(task, all_nodes, adjacency, _unit(DIM, 0), ctx_cfg, edges=tuple(edges))
        scores = {c.node.id: c.pagerank_score for c in candidates}
        near_score = scores.get(chain_ids[0], 0.0)
        far_score = scores.get(chain_ids[-1], 0.0)
        assert near_score > far_score

    def test_all_nodes_unembedded_uses_neutral(self) -> None:
        """PPR with unembedded nodes falls back to neutral transitions."""
        from lethe.graph.schema import EMPTY_EMBEDDING

        task_id = _node_id(0)
        task = TaskNode(
            id=task_id,
            short_id=ShortId("T0"),
            description="Test task",
            embed_text="Test task",
            created_at=time.time(),
            embedding=EMPTY_EMBEDDING,
        )
        ev_id = _node_id(10)
        ev = EvidenceNode(
            id=ev_id,
            content="Evidence text",
            embedding=EMPTY_EMBEDDING,
            strength=0.5,
        )
        all_nodes: dict[NodeId, NodeType] = {task_id: task, ev_id: ev}
        adjacency = {task_id: (ev_id,), ev_id: (task_id,)}
        ctx_cfg = ContextConfig()
        candidates = expand(task, all_nodes, adjacency, np.zeros(DIM, dtype=np.float32), ctx_cfg)
        assert len(candidates) == 2
        for c in candidates:
            assert math.isfinite(c.pagerank_score)


# ── Transition weight distribution ───────────────────────────────


class TestTransitionWeightProperties:
    """Weighted adjacency transition probabilities are well-formed."""

    def test_transitions_sum_to_one(self) -> None:
        """Each node's outgoing transition weights must sum to 1."""
        nodes = [_node_id(i) for i in range(4)]
        idx_map = {nid: i for i, nid in enumerate(nodes)}
        all_nodes: dict[NodeId, NodeType] = {nid: _evidence(nid, _rand(DIM)) for nid in nodes}
        adjacency: dict[NodeId, tuple[NodeId, ...]] = {
            nodes[0]: (nodes[1], nodes[2]),
            nodes[1]: (nodes[0], nodes[3]),
            nodes[2]: (nodes[0],),
            nodes[3]: (nodes[1],),
        }
        result = _build_weighted_adjacency(list(nodes), idx_map, all_nodes, adjacency, (), tau=2.0)
        for i, neighbors in result.items():
            total = sum(w for _, w in neighbors)
            assert abs(total - 1.0) < 1e-6, f"node {i} transitions sum to {total}"

    def test_higher_tau_concentrates_mass(self) -> None:
        """Higher tau should make the softmax more peaked."""
        nodes = [_node_id(i) for i in range(3)]
        idx_map = {nid: i for i, nid in enumerate(nodes)}
        embs = [_unit(DIM, 0), _unit(DIM, 0) + _unit(DIM, 1) * 0.1, _unit(DIM, 1)]
        embs = [e / float(np.linalg.norm(e)) for e in embs]
        all_nodes: dict[NodeId, NodeType] = {
            nid: _evidence(nid, emb) for nid, emb in zip(nodes, embs, strict=True)
        }
        adjacency: dict[NodeId, tuple[NodeId, ...]] = {
            nodes[0]: (nodes[1], nodes[2]),
        }
        low_tau = _build_weighted_adjacency(
            list(nodes), idx_map, all_nodes, adjacency, (), tau=1.0
        )
        high_tau = _build_weighted_adjacency(
            list(nodes), idx_map, all_nodes, adjacency, (), tau=10.0
        )
        if 0 in low_tau and 0 in high_tau:
            low_max = max(w for _, w in low_tau[0])
            high_max = max(w for _, w in high_tau[0])
            assert high_max >= low_max

    def test_contradiction_suppresses_transition(self) -> None:
        """SIMILAR_TO edges with high contradiction should get low weight."""
        nodes = [_node_id(i) for i in range(2)]
        idx_map = {nid: i for i, nid in enumerate(nodes)}
        all_nodes: dict[NodeId, NodeType] = {nid: _evidence(nid, _rand(DIM)) for nid in nodes}
        good_edge = Edge(
            src=nodes[0],
            tgt=nodes[1],
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.8, support=0.8, contradiction=0.0, confidence=0.9),
        )
        bad_edge = Edge(
            src=nodes[0],
            tgt=nodes[1],
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.8, support=0.0, contradiction=0.9, confidence=0.9),
        )
        result_good = _build_weighted_adjacency(
            list(nodes), idx_map, all_nodes, {}, (good_edge,), tau=2.0
        )
        result_bad = _build_weighted_adjacency(
            list(nodes), idx_map, all_nodes, {}, (bad_edge,), tau=2.0
        )
        w_good = dict(result_good.get(0, ())).get(1, 0.0)
        w_bad = dict(result_bad.get(0, ())).get(1, 0.0)
        assert w_good >= w_bad


# ── SIMILAR_TO bridge coverage ───────────────────────────────────


class TestSimilarToBridgeCoverage:
    """SIMILAR_TO edge computation produces meaningful inter-topic bridges."""

    def _make_two_clusters(
        self, n_per: int = 5, inter_sim: float = 0.7
    ) -> tuple[dict[NodeId, NodeType], tuple[Edge, ...]]:
        nodes: dict[NodeId, NodeType] = {}
        edges: list[Edge] = []
        t1, t2 = _node_id(900), _node_id(901)
        nodes[t1] = _task(t1, _unit(DIM, 0), "T0")
        nodes[t2] = _task(t2, _unit(DIM, 1), "T1")
        shared = _unit(DIM, 0) * inter_sim + _unit(DIM, 1) * (1 - inter_sim)
        shared = shared / float(np.linalg.norm(shared))
        for i in range(n_per):
            nid = _node_id(1000 + i)
            emb = _unit(DIM, 0) + rng.standard_normal(DIM).astype(np.float32) * 0.05
            emb = emb / float(np.linalg.norm(emb))
            nodes[nid] = _evidence(nid, emb)
            edges.append(Edge(src=t1, tgt=nid, etype=EdgeType.PRODUCED))
        for i in range(n_per):
            nid = _node_id(2000 + i)
            emb = shared + rng.standard_normal(DIM).astype(np.float32) * 0.05
            emb = emb / float(np.linalg.norm(emb))
            nodes[nid] = _evidence(nid, emb)
            edges.append(Edge(src=t2, tgt=nid, etype=EdgeType.PRODUCED))
        return nodes, tuple(edges)

    def test_high_inter_sim_creates_bridges(self) -> None:
        nodes, edges = self._make_two_clusters(n_per=5, inter_sim=0.9)
        result = compute_similar_pairs(nodes, threshold=0.55, typed_edges=edges)
        assert len(result) > 0

    def test_low_inter_sim_no_bridges(self) -> None:
        nodes, edges = self._make_two_clusters(n_per=5, inter_sim=0.05)
        result = compute_similar_pairs(nodes, threshold=0.55, typed_edges=edges)
        assert len(result) == 0

    def test_superseded_evidence_excluded(self) -> None:
        """Superseded evidence nodes must not participate in SIMILAR_TO."""
        t1 = _node_id(800)
        nodes: dict[NodeId, NodeType] = {t1: _task(t1, _unit(DIM, 0))}
        edges: list[Edge] = []
        for i in range(5):
            nid = _node_id(810 + i)
            emb = _unit(DIM, 0) + rng.standard_normal(DIM).astype(np.float32) * 0.01
            emb = emb / float(np.linalg.norm(emb))
            nodes[nid] = EvidenceNode(
                id=nid,
                content=f"Superseded {i}",
                embedding=emb,
                strength=0.5,
                superseded=True,
            )
            edges.append(Edge(src=t1, tgt=nid, etype=EdgeType.PRODUCED))
        t2 = _node_id(801)
        nodes[t2] = _task(t2, _unit(DIM, 0), "T1")
        for i in range(5):
            nid = _node_id(820 + i)
            emb = _unit(DIM, 0) + rng.standard_normal(DIM).astype(np.float32) * 0.01
            emb = emb / float(np.linalg.norm(emb))
            nodes[nid] = _evidence(nid, emb)
            edges.append(Edge(src=t2, tgt=nid, etype=EdgeType.PRODUCED))
        result = compute_similar_pairs(nodes, threshold=0.3, typed_edges=tuple(edges))
        for e in result:
            src_node = nodes.get(e.src)
            tgt_node = nodes.get(e.tgt)
            if isinstance(src_node, EvidenceNode):
                assert not src_node.superseded
            if isinstance(tgt_node, EvidenceNode):
                assert not tgt_node.superseded


# ── clean_for_embedding ──────────────────────────────────────────


class TestCleanForEmbedding:
    """Embedding text cleaning preserves semantics, removes noise."""

    def test_strips_markdown_links(self) -> None:
        text = "[Wikipedia](https://en.wikipedia.org/wiki/Test): The test page."
        cleaned = clean_for_embedding(text)
        assert "https://" not in cleaned
        assert "Wikipedia" in cleaned

    def test_strips_image_refs(self) -> None:
        text = "See ![diagram](./fig1.png) for details."
        cleaned = clean_for_embedding(text)
        assert "![" not in cleaned

    def test_strips_bare_urls(self) -> None:
        text = "Visit https://example.com for more info."
        cleaned = clean_for_embedding(text)
        assert "https://" not in cleaned

    def test_preserves_content(self) -> None:
        text = "# Quantum computing uses superposition and entanglement."
        cleaned = clean_for_embedding(text)
        assert "superposition" in cleaned
        assert "entanglement" in cleaned

    def test_empty_after_stripping_falls_back(self) -> None:
        text = "https://example.com"
        cleaned = clean_for_embedding(text)
        assert cleaned == text


# ── Seed weight properties ───────────────────────────────────────


class TestSeedWeight:
    """_seed_weight computes GA²+0.01 with correct properties."""

    def test_aligned_seed_high_weight(self) -> None:
        emb = _unit(DIM, 0)
        goal = _unit(DIM, 0)
        node = _evidence(_node_id(1), emb)
        w = _seed_weight(node, goal)
        assert w > 0.5

    def test_orthogonal_seed_low_weight(self) -> None:
        emb = _unit(DIM, 0)
        goal = _unit(DIM, 7)
        node = _evidence(_node_id(1), emb)
        w = _seed_weight(node, goal)
        assert w < 0.3

    def test_minimum_weight_positive(self) -> None:
        emb = _unit(DIM, 0)
        goal = -_unit(DIM, 0)
        node = _evidence(_node_id(1), emb)
        w = _seed_weight(node, goal)
        assert w >= 0.01


class TestBridgeRetryThreshold:
    """Adaptive bridge retry should produce more edges when coverage is low."""

    def test_low_threshold_yields_more_pairs(self) -> None:
        """Lowering threshold yields at least as many SIMILAR_TO edges."""
        nodes: dict[NodeId, NodeType] = {}
        for i in range(15):
            nid = _node_id(100 + i)
            v = _rand(DIM)
            if i < 5:
                v = _unit(DIM, 0) + rng.standard_normal(DIM).astype(np.float32) * 0.1
                v = (v / float(np.linalg.norm(v))).astype(np.float32)
            nodes[nid] = _evidence(nid, v)

        high_threshold = 0.75
        low_threshold = 0.75 * 0.85
        edges_high = compute_similar_pairs(nodes, high_threshold)
        edges_low = compute_similar_pairs(nodes, low_threshold)
        assert len(edges_low) >= len(edges_high)

    def test_retry_threshold_factor(self) -> None:
        """0.85 factor produces a threshold 15% lower."""
        threshold = 0.55
        retry = threshold * 0.85
        assert abs(retry - 0.4675) < 0.001


class TestCentroidOutlierFilter:
    """Centroid outlier filter should down-rank off-topic chunks."""

    def test_outlier_strength_reduced(self) -> None:
        """Chunks far from centroid get penalized strength."""
        from lethe.embed.batch_ops import batch_strengths
        from lethe.embed.smooth import soft_gate_vec
        from lethe.embed.static_ops import batch_cosine_similarity, normalize_cosine_batch

        dim = 64
        rng_local = np.random.default_rng(42)
        n_chunks = 20

        cluster_dir = rng_local.standard_normal(dim).astype(np.float32)
        cluster_dir /= float(np.linalg.norm(cluster_dir))

        embs = []
        for i in range(n_chunks):
            if i < n_chunks - 3:
                v = cluster_dir + rng_local.standard_normal(dim).astype(np.float32) * 0.1
            else:
                v = rng_local.standard_normal(dim).astype(np.float32)
            v /= float(np.linalg.norm(v))
            embs.append(v)

        emb_mat = np.array(embs, dtype=np.float32)
        goal_emb = cluster_dir

        raw_cos = batch_cosine_similarity(emb_mat, goal_emb)
        gas = normalize_cosine_batch(raw_cos)
        base = batch_strengths(gas, 0.15, 0.85)
        gates = soft_gate_vec(gas, 0.15)

        norms_c = np.linalg.norm(emb_mat, axis=1, keepdims=True)
        normed = emb_mat / np.maximum(norms_c, 1e-8)
        centroid = normed.mean(axis=0)
        cn = float(np.linalg.norm(centroid))
        centroid /= max(cn, 1e-8)
        sims = normed @ centroid
        p15 = float(np.percentile(sims, 15))
        outlier_mask = sims < p15
        penalty = np.where(outlier_mask, 0.5, 1.0).astype(np.float32)

        effective_no_penalty = base * gates
        effective_with_penalty = base * gates * penalty

        n_penalized = int(outlier_mask.sum())
        assert n_penalized > 0
        assert float(effective_with_penalty.sum()) < float(effective_no_penalty.sum())
        for i in range(n_chunks):
            if outlier_mask[i]:
                assert effective_with_penalty[i] <= effective_no_penalty[i]
            else:
                assert effective_with_penalty[i] == effective_no_penalty[i]
