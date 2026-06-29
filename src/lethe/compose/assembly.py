"""Graph-ordered final assembly: DFS sections → MMR order → group → compose.

Single pipeline for any answer size — 1 page or 100 pages. The DFS walk
collects the best available content per task node: ``result_summary`` for
composed tasks, top evidence for researched-but-uncomposed leaves.
Downstream (MMR → group → LLM) is source-agnostic.

References:
  - MMR ordering: Carbonell & Goldstein, SIGIR 1998
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Final

from lethe.graph.queries import get_all_edges, get_all_nodes_map
from lethe.graph.schema import (
    Edge,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeLabel,
    NodeType,
    TaskNode,
    estimate_tokens,
)

if TYPE_CHECKING:
    import numpy as np

    from lethe.config.config import Config
    from lethe.graph.store import GraphStore
    from lethe.llm.client import LLMClient

log = logging.getLogger(__name__)

_COMPOSE_BASE: Final[str] = (
    "You are assembling independently researched sections into a unified document. "
    "Each section was composed from focused evidence gathered through live web research — "
    "together they form a comprehensive, source-grounded answer.\n\n"
    "Your role is coherence and completeness. The sections contain depth; you provide "
    "structure and flow. Weave them into a single document with smooth transitions and "
    "logical progression. When sources disagree on a value, include both with their "
    "respective attributions.\n\n"
    "Every concrete value in the section prose — numbers, addresses, dates, percentages, "
    "identifiers — is a verified finding. Preserve all of them. The [Source data] blocks "
    "contain raw evidence excerpts that may hold additional details the section prose "
    "did not fully capture. Integrate any concrete values from source data that enrich "
    "the answer, but never let source data contradict values already established in "
    "section prose without noting the discrepancy.\n\n"
    "Source data excerpts carry [source: ...] attributions with title and URL. When you "
    "state a specific fact drawn from an excerpt, attribute it inline with a markdown "
    "link so every claim is traceable. Commit exact values rather than hedging.\n\n"
    "COVERAGE RULE: Every section below represents a distinct research dimension. "
    "You MUST address every section, even briefly. If a section seems off-topic, "
    "state so explicitly rather than omitting it — silent omission produces "
    "incomplete answers.\n\n"
    "Use markdown headers for structure. Never fabricate data that isn't in the sources."
)

_PART_FIRST: Final[str] = (
    "\n\nThis is the opening segment of a multi-part document. Write the document title "
    "(single H1) and cover ONLY the sections provided. Do NOT write a conclusion or "
    "summary — more sections follow in subsequent parts."
)

_PART_MIDDLE: Final[str] = (
    "\n\nThis is a continuation of an already-started document. Do NOT write any title, "
    "introduction, or preamble. Start directly with H2 section headers for the provided "
    "sections. Do NOT write a conclusion — more sections follow."
)

_PART_LAST: Final[str] = (
    "\n\nThis is the final segment of a multi-part document. Do NOT write any title or "
    "introduction — earlier parts already covered that. Start directly with H2 section "
    "headers. End with a brief conclusion integrating all topics."
)

_MAX_EVIDENCE_PER_TASK: Final[int] = 40
_EVIDENCE_APPENDIX_COUNT: Final[int] = 25
_EVIDENCE_APPENDIX_CHARS: Final[int] = 1000


def _evidence_appendix(evs: list[EvidenceNode]) -> str:
    """Compact appendix of top evidence excerpts for data preservation.

    Appended to result_summary sections so the assembly LLM sees raw
    data even when the per-iteration composition paraphrased it away.
    Ranked by strength — soft_gate already ensures low-GA evidence has
    near-zero strength, so the top-N naturally excludes noise.
    """
    top = sorted(evs, key=lambda e: e.strength, reverse=True)[:_EVIDENCE_APPENDIX_COUNT]
    lines = [_evidence_line(ev, _EVIDENCE_APPENDIX_CHARS) for ev in top]
    return "\n[Source data]\n" + "\n".join(lines)


def _evidence_line(ev: EvidenceNode, max_chars: int) -> str:
    """One evidence excerpt with its source attribution.

    Source_description holds the originating ``[title](url)`` for web evidence.
    Carrying it into the [Source data] block lets the assembly LLM cite the
    source for each fact — without it, URLs never reach the final answer.
    """
    excerpt = ev.content[:max_chars]
    if ev.source_description:
        return f"- {excerpt}\n  [source: {ev.source_description}]"
    return f"- {excerpt}"


def collect_sections(
    all_nodes: dict[NodeId, NodeType],
    root_id: NodeId,
    edges: tuple[Edge, ...],
) -> tuple[tuple[TaskNode, str], ...]:
    """DFS from root collecting the best available content per task.

    At each task node:
    - DONE with result_summary → use it + evidence appendix for data fidelity
    - Has subtask children → recurse into children
    - Leaf (including root without subtasks) → format top evidence

    The root-as-leaf case handles agents that work on a single task
    without creating subtasks — their evidence is still composed.

    Returns (task, content) pairs. The content source is invisible to
    the downstream pipeline — MMR ordering and LLM composition are
    source-agnostic.
    """
    children_of: dict[NodeId, list[NodeId]] = {}
    produced_by: dict[NodeId, list[EvidenceNode]] = {}
    for e in edges:
        if e.etype == EdgeType.SUBTASK_OF:
            children_of.setdefault(e.tgt, []).append(e.src)
        elif e.etype == EdgeType.PRODUCED:
            ev = all_nodes.get(e.tgt)
            if isinstance(ev, EvidenceNode) and ev.is_active:
                produced_by.setdefault(e.src, []).append(ev)

    sections: list[tuple[TaskNode, str]] = []
    visited: set[NodeId] = set()

    def _walk(node_id: NodeId) -> None:
        if node_id in visited:
            return
        visited.add(node_id)
        node = all_nodes.get(node_id)
        if not isinstance(node, TaskNode):
            return

        kids = children_of.get(node_id, [])
        if kids:
            for child_id in sorted(kids, key=str):
                _walk(child_id)
            evs = produced_by.get(node_id, [])
            if node.is_done and node.result_summary:
                content = node.result_summary
                if evs:
                    content += _evidence_appendix(evs)
                sections.append((node, content))
            elif evs:
                top = sorted(evs, key=lambda e: e.strength, reverse=True)[:_MAX_EVIDENCE_PER_TASK]
                content = "\n".join(_evidence_line(ev, _EVIDENCE_APPENDIX_CHARS) for ev in top)
                sections.append((node, content))
            return

        if node.is_done and node.result_summary:
            content = node.result_summary
            evs = produced_by.get(node_id, [])
            if evs:
                content += _evidence_appendix(evs)
            sections.append((node, content))
            return

        evs = produced_by.get(node_id, [])
        if evs:
            top = sorted(evs, key=lambda e: e.strength, reverse=True)[:_MAX_EVIDENCE_PER_TASK]
            if top:
                content = "\n".join(_evidence_line(ev, _EVIDENCE_APPENDIX_CHARS) for ev in top)
                sections.append((node, content))

    _walk(root_id)
    return tuple(sections)


def _best_emb(task: TaskNode) -> np.ndarray:
    """Prefer result_embedding (synthesized content) over description embedding."""
    if task.has_result_embedding:
        return task.result_embedding
    return task.embedding


def _mmr_order(
    tasks: tuple[TaskNode, ...],
    goal_emb: np.ndarray,
    lambda_: float = 0.7,
) -> tuple[TaskNode, ...]:
    """MMR greedy ordering — relevance x diversity via cosine similarity.

    Standard IR algorithm (Carbonell & Goldstein 1998). Each step picks
    the task maximizing λ·relevance - (1-λ)·max_sim_to_selected.
    Uses result_embedding when available — better represents synthesized content.
    Relevance clamped to [0,1]: anti-aligned sections are zero-relevance.

    goal_emb is same-prefix (doc×doc) with task embeddings for semantic
    similarity ordering. Cross-prefix (doc×query) would optimize for
    retrieval relevance, not composition coherence.
    """
    from lethe.embed.static_ops import cosine_similarity, goal_alignment

    remaining = list(tasks)
    ordered: list[TaskNode] = []

    while remaining:
        best_score = -float("inf")
        best_idx = 0
        for i, t in enumerate(remaining):
            emb = _best_emb(t)
            relevance = goal_alignment(emb, goal_emb)
            if ordered:
                raw_sim = max(cosine_similarity(emb, _best_emb(sel)) for sel in ordered)
                max_sim = max(0.0, min(1.0, raw_sim))
            else:
                max_sim = 0.0
            score = lambda_ * relevance - (1.0 - lambda_) * max_sim
            if score > best_score:
                best_score = score
                best_idx = i
        ordered.append(remaining.pop(best_idx))

    return tuple(ordered)


async def assemble_answer(
    store: GraphStore,
    llm: LLMClient,
    config: Config,
    root_task_id: NodeId,
    goal_doc_emb: np.ndarray,
    *,
    system_instructions: str = "",
) -> str:
    """Graph-ordered final assembly: DFS sections → MMR order → group → compose.

    Single pipeline regardless of content source — composed results and
    raw evidence flow through the same MMR → group → LLM path.
    """
    from lethe.context.knapsack import group_by_budget

    async with store.transaction() as tx:
        root_node = await store.get_node(tx, root_task_id, NodeLabel.TASK)
        all_nodes = await get_all_nodes_map(tx)
        all_edges = await get_all_edges(tx)
    if not isinstance(root_node, TaskNode):
        raise ValueError(f"Root node {root_task_id} is not a TaskNode")

    sections = collect_sections(all_nodes, root_task_id, all_edges)
    if not sections:
        if root_node.is_done and root_node.result_summary:
            return root_node.result_summary
        return root_node.display_result

    tasks_only = tuple(t for t, _ in sections)
    content_by_id: dict[NodeId, str] = {t.id: content for t, content in sections}
    ordered_tasks = _mmr_order(tasks_only, goal_doc_emb, lambda_=0.7)
    ordered_sections = tuple((t, content_by_id[t.id]) for t in ordered_tasks)

    context_budget = int(config.llm_server.n_ctx * config.context.context_ratio)
    max_chars = context_budget * 3
    capped_sections = tuple(
        (t, content[:max_chars]) if len(content) > max_chars else (t, content)
        for t, content in ordered_sections
    )
    groups = group_by_budget(
        capped_sections,
        context_budget,
        token_fn=lambda s: estimate_tokens(s[1]),
    )

    log.info(
        "ASSEMBLE: sections=%d groups=%d budget=%d topics=[%s]",
        len(sections),
        len(groups),
        context_budget,
        ", ".join(t.description[:40] for t, _ in capped_sections),
    )

    composed_parts: list[str] = []
    n_groups = len(groups)
    for group_idx, group in enumerate(groups):
        sections_text = "\n\n".join(f"## {t.description}\n{content}" for t, content in group)
        if n_groups > 1:
            if group_idx == 0:
                system = _COMPOSE_BASE + _PART_FIRST
            elif group_idx == n_groups - 1:
                system = _COMPOSE_BASE + _PART_LAST
            else:
                system = _COMPOSE_BASE + _PART_MIDDLE
        else:
            system = _COMPOSE_BASE
        if system_instructions:
            system += f"\n\nOUTPUT FORMAT:\n{system_instructions}"
        resp = await llm.complete_no_think(system, sections_text)
        composed_parts.append(resp.response_text)

    final = "\n\n".join(composed_parts)
    log.info(
        "ASSEMBLE_DONE: sections=%d groups=%d answer_len=%d",
        len(sections),
        len(groups),
        len(final),
    )
    return final
