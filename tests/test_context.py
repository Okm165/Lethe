"""Tests for context composition — knapsack packing, layout, PPR expansion."""

from __future__ import annotations

import numpy as np

from lethe.config.config import ContextConfig
from lethe.context.knapsack import assign_positions, pack
from lethe.graph.schema import (
    CandidateNode,
    NodeId,
    NodeType,
    ShortId,
    Subgraph,
    TaskNode,
    Verbosity,
)


def _candidate(name: str, emb_dim: int = 4) -> CandidateNode:
    emb = np.random.default_rng(hash(name) % 2**31).standard_normal(emb_dim).astype(np.float32)
    node = TaskNode(
        id=NodeId(f"id-{name}"),
        short_id=ShortId(name),
        description=f"desc-{name}",
        embed_text=f"desc-{name}",
        embedding=emb,
    )
    return CandidateNode(node=node, pagerank_score=0.5)


class TestKnapsackPacking:
    def test_budget_respected(self) -> None:
        """Total estimated tokens of selected nodes must not exceed budget."""
        candidates = tuple((_candidate(f"T{i}"), 0.5) for i in range(50))
        result = pack(candidates, budget_tokens=200, ctx_cfg=ContextConfig())
        total_tokens = sum(c.estimated_tokens(v) for c, v in result.nodes)
        assert total_tokens <= 200

    def test_high_relevance_selected_and_verbatim(self) -> None:
        c_high = _candidate("BEST")
        c_low = _candidate("LOW")
        result = pack(((c_high, 0.99), (c_low, 0.01)), budget_tokens=1000, ctx_cfg=ContextConfig())
        selected_ids = {c.node.id for c, _ in result.nodes}
        assert c_high.node.id in selected_ids
        _, verb = result.nodes[0]
        assert verb == Verbosity.VERBATIM


class TestLayout:
    def test_positioning_invariants(self) -> None:
        """Goal+dependencies in head, current task in tail. Verbosity preserved from pack."""
        current_id = NodeId("current")
        goal_id = NodeId("goal")

        def _cn(nid: NodeId, sid: str, desc: str) -> CandidateNode:
            return CandidateNode(
                node=TaskNode(id=nid, short_id=ShortId(sid), description=desc, embed_text=desc),
                pagerank_score=0.5,
            )

        dep_id = NodeId("dep")

        sg = Subgraph(
            nodes=(
                (_cn(current_id, "T0", "current"), Verbosity.VERBATIM),
                (_cn(goal_id, "T1", "goal"), Verbosity.VERBATIM),
                (_cn(dep_id, "T2", "dependency"), Verbosity.VERBATIM),
                (_cn(NodeId("other"), "T3", "other"), Verbosity.GIST),
            )
        )
        pos = assign_positions(sg, current_id, goal_id, dependency_ids=frozenset({dep_id}))

        assert goal_id in {c.node.id for c, _ in pos.head}
        assert dep_id in {c.node.id for c, _ in pos.head}
        assert current_id in {c.node.id for c, _ in pos.tail}
        for c, v in pos.tail:
            if c.node.id == current_id:
                assert v == Verbosity.VERBATIM


class TestPPRExpand:
    def _task(self, name: str) -> TaskNode:
        emb = np.random.default_rng(hash(name) % 2**31).standard_normal(4).astype(np.float32)
        return TaskNode(
            id=NodeId(f"id-{name}"),
            short_id=ShortId(name),
            description=f"desc-{name}",
            embed_text=f"desc-{name}",
            embedding=emb,
        )

    def test_small_graph_returns_all(self) -> None:
        from lethe.config.config import ContextConfig
        from lethe.context.expand import expand

        t0 = self._task("T0")
        t1 = self._task("T1")
        t2 = self._task("T2")
        nodes: dict[NodeId, NodeType] = {t0.id: t0, t1.id: t1, t2.id: t2}
        adj = {t0.id: (t1.id,), t1.id: (t2.id,), t2.id: ()}
        result = expand(t0, nodes, adj, np.ones(4, dtype=np.float32), ContextConfig())
        assert len(result) == 3

    def test_ppr_scores_sum_near_one(self) -> None:
        from lethe.config.config import ContextConfig
        from lethe.context.expand import expand

        tasks = [self._task(f"T{i}") for i in range(25)]
        nodes: dict[NodeId, NodeType] = {t.id: t for t in tasks}
        adj: dict[NodeId, tuple[NodeId, ...]] = {}
        for i in range(len(tasks) - 1):
            adj[tasks[i].id] = (tasks[i + 1].id,)
        adj[tasks[-1].id] = ()
        result = expand(tasks[0], nodes, adj, np.ones(4, dtype=np.float32), ContextConfig())
        total_score = sum(c.pagerank_score for c in result)
        assert 0.5 < total_score < 1.5
