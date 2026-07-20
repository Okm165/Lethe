"""Tests for loop modules -- budget, termination, credit, embed_text, assembly."""

from __future__ import annotations

import pytest

from lethe.config.config import ThinkingBudgetConfig
from lethe.embed.signals import IterationSignals
from lethe.graph.schema import (
    Edge,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
    ShortId,
    TaskNode,
    TaskStatus,
)
from lethe.loop.budget_mgr import BudgetManager, TerminationReason


def _make_task(
    short_id: str,
    status: TaskStatus = TaskStatus.ACTIVE,
    result_summary: str = "",
) -> TaskNode:
    return TaskNode(
        id=NodeId(f"id-{short_id}"),
        short_id=ShortId(short_id),
        description=f"Task {short_id}",
        embed_text=f"Task {short_id}",
        status=status,
        result_summary=result_summary,
    )


class TestBudgetManager:
    def test_wall_clock_oom_cap_triggers(self) -> None:
        bm = BudgetManager(budget_iterations=10, wall_clock_s=100)
        result = bm.should_terminate(201.0, TaskStatus.PENDING)
        assert result is not None
        assert result.reason == TerminationReason.WALL_CLOCK_TIMEOUT

    def test_continuous_pressure(self) -> None:
        bm = BudgetManager(budget_iterations=10, wall_clock_s=3600)
        assert bm.pressure == pytest.approx(0.0, abs=0.01)
        bm.iterations_completed = 9
        assert bm.pressure > 0.5

    def test_blended_progress(self) -> None:
        bm = BudgetManager(budget_iterations=10, wall_clock_s=3600)
        bm.iterations_completed = 5
        assert bm.progress == pytest.approx(0.5, abs=0.01)

    def test_record_tokens_vs_complete_iteration(self) -> None:
        bm = BudgetManager(budget_iterations=10, wall_clock_s=3600)
        bm.record_tokens(100, 200)
        bm.record_tokens(50, 50)
        assert bm.iterations_completed == 0
        assert bm.tokens_spent == 400

        bm.complete_iteration()
        assert bm.iterations_completed == 1

    def test_pressure_adjusts_thinking_budget_near_min(self) -> None:
        bm = BudgetManager(budget_iterations=10, wall_clock_s=3600, tokens_spent=1000)
        bm.iterations_completed = 10
        cfg = ThinkingBudgetConfig()
        assert bm.adjust_thinking_budget(4096, cfg) == cfg.min_tokens

    def test_invalid_construction(self) -> None:
        with pytest.raises(ValueError, match="budget_iterations"):
            BudgetManager(budget_iterations=0, wall_clock_s=3600)


class TestTermination:
    def test_wall_clock_hard_limit(self) -> None:
        bm = BudgetManager(budget_iterations=10, wall_clock_s=1.0)
        result = bm.should_terminate(elapsed_s=5.0, root_status=TaskStatus.ACTIVE)
        assert result is not None
        assert result.reason == TerminationReason.WALL_CLOCK_TIMEOUT


class TestConvergence:
    """Convergence score drives ψ-field termination via BudgetManager."""

    def test_convergence_updates_internally(self) -> None:
        import numpy as np

        signals = IterationSignals(
            goal_alignment=0.8,
            stability_ema=0.95,
            state_emb=np.ones(8, dtype=np.float32),
        )
        bm = BudgetManager(budget_iterations=50, wall_clock_s=3600)
        bm.should_terminate(elapsed_s=1.0, root_status=TaskStatus.ACTIVE, signals=signals)
        assert bm.convergence > 0.0

    def test_budget_pressure_from_iterations_only(self) -> None:
        budget = BudgetManager(budget_iterations=10, wall_clock_s=3600)
        assert budget.pressure < 0.01
        for _ in range(9):
            budget.complete_iteration()
        assert budget.progress > 0.85
        assert budget.pressure > 0.5


class TestDetectCycles:
    def test_acyclic_vs_cyclic(self) -> None:
        from lethe.graph.queries import detect_cycles

        acyclic = (
            Edge(src=NodeId("a"), tgt=NodeId("b"), etype=EdgeType.SUBTASK_OF),
            Edge(src=NodeId("b"), tgt=NodeId("c"), etype=EdgeType.SUBTASK_OF),
        )
        assert not detect_cycles(acyclic)
        assert not detect_cycles(())

        cyclic = acyclic + (Edge(src=NodeId("c"), tgt=NodeId("a"), etype=EdgeType.DEPENDS_ON),)
        cycle = detect_cycles(cyclic)
        assert cycle
        assert len(cycle) >= 2


class TestTaskDepthWeights:
    def test_depth_decreases_with_distance(self) -> None:
        from lethe.graph.queries import task_depth_weights

        root = _make_task("ROOT")
        a = _make_task("A")
        b = _make_task("B")
        c = _make_task("C")
        nodes: dict[NodeId, NodeType] = {root.id: root, a.id: a, b.id: b, c.id: c}
        edges = (
            Edge(src=a.id, tgt=root.id, etype=EdgeType.SUBTASK_OF),
            Edge(src=b.id, tgt=root.id, etype=EdgeType.SUBTASK_OF),
            Edge(src=c.id, tgt=a.id, etype=EdgeType.SUBTASK_OF),
        )
        weights = task_depth_weights(nodes, root.id, edges)
        assert weights[root.id] == 1.0
        assert weights[a.id] == pytest.approx(0.5)
        assert weights[b.id] == pytest.approx(0.5)
        assert weights[c.id] == pytest.approx(1.0 / 3.0)


class TestEmbedTextResolution:
    """Three-tier embed_text resolution: stored → LLM → mechanical fallback."""

    @pytest.mark.asyncio
    async def test_generate_embed_text_with_llm_and_fallback(self) -> None:
        from lethe.llm.client import FixtureLLMClient
        from lethe.llm.embed_text import generate_embed_text

        llm = FixtureLLMClient(responses=("Memory allocation bottleneck in inner loop",))
        result = await generate_embed_text(
            llm, "After investigating the code I found memory issues"
        )
        assert result == "Memory allocation bottleneck in inner loop"

        empty_llm = FixtureLLMClient(responses=("",))
        result = await generate_embed_text(empty_llm, "original text")
        assert result == "original text"

    @pytest.mark.asyncio
    async def test_resolve_two_tiers(self) -> None:
        """resolve_embed_text: stored wins, then LLM generation."""
        from lethe.llm.client import FixtureLLMClient
        from lethe.llm.embed_text import resolve_embed_text

        llm = FixtureLLMClient(responses=("LLM distilled",))
        assert await resolve_embed_text("raw", llm, stored="already set") == "already set"
        assert await resolve_embed_text("raw", llm) == "LLM distilled"


class TestCollectSections:
    """Assembly collect_sections: evidence appendix enriches DONE tasks."""

    def test_done_task_includes_evidence_appendix(self) -> None:
        """DONE tasks with result_summary get evidence appended for data fidelity."""
        from lethe.compose.assembly import collect_sections

        root = TaskNode(id=NodeId("root"), short_id=ShortId("t-0001"), description="Goal")
        child = TaskNode(
            id=NodeId("child"),
            short_id=ShortId("t-0002"),
            description="Sub",
            status=TaskStatus.DONE,
            result_summary="The protocol uses a governance module.",
        )
        ev = EvidenceNode(
            id=NodeId("ev1"),
            content="Contract deployed at 0xABCD1234 with 5 signers threshold",
            strength=0.9,
            short_id=ShortId("e-0001"),
        )
        nodes: dict[NodeId, NodeType] = {
            NodeId("root"): root,
            NodeId("child"): child,
            NodeId("ev1"): ev,
        }
        edges = (
            Edge(src=NodeId("child"), tgt=NodeId("root"), etype=EdgeType.SUBTASK_OF),
            Edge(src=NodeId("child"), tgt=NodeId("ev1"), etype=EdgeType.PRODUCED),
        )
        sections = collect_sections(nodes, NodeId("root"), edges)
        assert len(sections) == 1
        _, content = sections[0]
        assert "governance module" in content
        assert "[Source data]" in content
        assert "0xABCD1234" in content

    def test_leaf_without_result_uses_evidence_only(self) -> None:
        """Leaf task without result_summary falls back to evidence listing."""
        from lethe.compose.assembly import collect_sections

        root = TaskNode(id=NodeId("root"), short_id=ShortId("t-0001"), description="Goal")
        leaf = TaskNode(
            id=NodeId("leaf"),
            short_id=ShortId("t-0002"),
            description="Research",
            status=TaskStatus.ACTIVE,
        )
        ev = EvidenceNode(
            id=NodeId("ev1"),
            content="Important finding",
            strength=0.8,
            short_id=ShortId("e-0001"),
        )
        nodes: dict[NodeId, NodeType] = {
            NodeId("root"): root,
            NodeId("leaf"): leaf,
            NodeId("ev1"): ev,
        }
        edges = (
            Edge(src=NodeId("leaf"), tgt=NodeId("root"), etype=EdgeType.SUBTASK_OF),
            Edge(src=NodeId("leaf"), tgt=NodeId("ev1"), etype=EdgeType.PRODUCED),
        )
        sections = collect_sections(nodes, NodeId("root"), edges)
        assert len(sections) == 1
        _, content = sections[0]
        assert "Important finding" in content
        assert "[Source data]" not in content

    def test_done_task_without_evidence_no_appendix(self) -> None:
        """DONE task without evidence just uses result_summary."""
        from lethe.compose.assembly import collect_sections

        root = TaskNode(id=NodeId("root"), short_id=ShortId("t-0001"), description="Goal")
        child = TaskNode(
            id=NodeId("child"),
            short_id=ShortId("t-0002"),
            description="Sub",
            status=TaskStatus.DONE,
            result_summary="Pure synthesis result.",
        )
        nodes: dict[NodeId, NodeType] = {
            NodeId("root"): root,
            NodeId("child"): child,
        }
        edges = (Edge(src=NodeId("child"), tgt=NodeId("root"), etype=EdgeType.SUBTASK_OF),)
        sections = collect_sections(nodes, NodeId("root"), edges)
        assert len(sections) == 1
        _, content = sections[0]
        assert content == "Pure synthesis result."
        assert "[Source data]" not in content

    def test_root_without_subtasks_collects_own_evidence(self) -> None:
        """Root task without subtasks collects its own evidence (single-task agent)."""
        from lethe.compose.assembly import collect_sections

        root = TaskNode(
            id=NodeId("root"),
            short_id=ShortId("t-0001"),
            description="Goal",
            status=TaskStatus.DONE,
        )
        ev = EvidenceNode(
            id=NodeId("ev1"),
            content="Pool address is 0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2",
            strength=0.9,
            short_id=ShortId("e-0001"),
        )
        nodes: dict[NodeId, NodeType] = {
            NodeId("root"): root,
            NodeId("ev1"): ev,
        }
        edges = (Edge(src=NodeId("root"), tgt=NodeId("ev1"), etype=EdgeType.PRODUCED),)
        sections = collect_sections(nodes, NodeId("root"), edges)
        assert len(sections) == 1
        _, content = sections[0]
        assert "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2" in content

    def test_root_evidence_supplements_children(self) -> None:
        """Root's direct evidence is appended to first child's section."""
        from lethe.compose.assembly import collect_sections

        root = TaskNode(
            id=NodeId("root"),
            short_id=ShortId("t-0001"),
            description="Goal",
            status=TaskStatus.ACTIVE,
        )
        child = TaskNode(
            id=NodeId("child"),
            short_id=ShortId("t-0002"),
            description="Sub",
            status=TaskStatus.DONE,
            result_summary="Child composed text.",
        )
        root_ev = EvidenceNode(
            id=NodeId("rev1"),
            content="Root evidence: Pool=0xABCD1234",
            strength=0.95,
            short_id=ShortId("e-0001"),
        )
        nodes: dict[NodeId, NodeType] = {
            NodeId("root"): root,
            NodeId("child"): child,
            NodeId("rev1"): root_ev,
        }
        edges = (
            Edge(src=NodeId("child"), tgt=NodeId("root"), etype=EdgeType.SUBTASK_OF),
            Edge(src=NodeId("root"), tgt=NodeId("rev1"), etype=EdgeType.PRODUCED),
        )
        sections = collect_sections(nodes, NodeId("root"), edges)
        assert len(sections) == 2
        all_content = " ".join(content for _, content in sections)
        assert "Child composed text." in all_content
        assert "0xABCD1234" in all_content
