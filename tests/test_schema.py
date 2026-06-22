"""Tests for graph/schema.py — invariant validation at construction."""

from __future__ import annotations

import pytest

from lethe.graph.schema import (
    EvidenceNode,
    NodeId,
    ShortId,
    TaskNode,
    TaskPatch,
    TaskStatus,
)


class TestNodeInvariants:
    """Construction-time invariant enforcement on frozen dataclasses."""

    def test_task_empty_description_rejected(self) -> None:
        with pytest.raises(ValueError, match="description"):
            TaskNode(id=NodeId("t1"), short_id=ShortId("t-a3f1"), description="")

    def test_task_patch_sparse_props(self) -> None:
        patch = TaskPatch(status=TaskStatus.DONE, result_summary="done")
        props = patch.to_props()
        assert props["status"] == TaskStatus.DONE
        assert props["result_summary"] == "done"

    def test_evidence_invariants(self) -> None:
        with pytest.raises(ValueError, match="content"):
            EvidenceNode(id=NodeId("e1"), content="")
        with pytest.raises(ValueError, match="strength"):
            EvidenceNode(id=NodeId("e1"), content="x", strength=2.0)
