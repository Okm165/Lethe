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
    CHARS_PER_TOKEN,
    Edge,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeLabel,
    NodeType,
    TaskNode,
    deberta_contra_baseline,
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
"""Hard cap on evidence nodes appended per task in the assembly section.
Prevents any single subtask from dominating the LLM prompt."""

_EVIDENCE_APPENDIX_COUNT: Final[int] = 25
"""Max number of evidence snippets in the [Source data] appendix per section.
Selected by MMR to balance relevance and diversity."""

_EVIDENCE_APPENDIX_CHARS: Final[int] = 1000
"""Truncation limit per evidence snippet in the appendix (characters).
Keeps appendix concise while preserving key data points."""

_MMR_LAMBDA: Final[float] = 0.7
"""MMR relevance-diversity tradeoff (Carbonell & Goldstein 1998).
Higher values favor relevance; lower values favor diversity."""

_ASSEMBLY_NLI_CONTRA_FN = deberta_contra_baseline
"""DeBERTa contradiction baseline for assembly-time NLI quality scoring.
Delegates to the confidence-adaptive function in graph.schema."""

_ASSEMBLY_NLI_WEIGHT: Final[float] = 0.3
"""Blend weight for NLI quality in assembly evidence ranking.
final_score = (1 - w) * strength + w * nli_quality."""


def _compute_nli_quality(
    ev_id: NodeId,
    nli_neighbors: dict[NodeId, list[tuple[float, float, float, float, float]]],
) -> float:
    """NLI-based evidence quality for assembly ranking.

    Computes a [0, 1] quality score from the node's NLI neighborhood:
    - High support from many neighbors → high quality (corroborated)
    - High contradiction excess → low quality (contested or noise)
    - High independence → attenuates signal (novel but unverified)
    - Few/no NLI neighbors → neutral (0.5)

    All signals are scaled by engagement (1 - independence) so that
    cross-topic edges contribute minimally, matching the refinement
    and coherence pipelines.
    """
    neighbors = nli_neighbors.get(ev_id)
    if not neighbors or len(neighbors) < 2:
        return 0.5

    total_sup = 0.0
    total_con_excess = 0.0
    total_equiv = 0.0
    total_conf = 0.0
    for sup, con, conf, equiv, indep in neighbors:
        engagement = 1.0 - indep
        total_sup += sup * conf * engagement
        total_con_excess += max(0.0, con - _ASSEMBLY_NLI_CONTRA_FN(conf)) * conf * engagement
        total_equiv += equiv * conf * engagement
        total_conf += conf * engagement

    if total_conf < 0.1:
        return 0.5

    inv = 1.0 / total_conf
    mean_sup = total_sup * inv
    mean_con_excess = total_con_excess * inv
    mean_equiv = total_equiv * inv

    quality = 0.5 + 0.5 * (mean_sup + 0.5 * mean_equiv - mean_con_excess)
    return max(0.0, min(1.0, quality))


def _build_assembly_nli_index(
    edges: tuple[Edge, ...],
    evidence_ids: frozenset[NodeId],
) -> dict[NodeId, list[tuple[float, float, float, float, float]]]:
    """Index NLI neighborhood data for assembly evidence ranking."""
    result: dict[NodeId, list[tuple[float, float, float, float, float]]] = {}
    for e in edges:
        if e.etype != EdgeType.SIMILAR_TO or e.props.confidence < 0.3:
            continue
        for nid in (e.src, e.tgt):
            if nid in evidence_ids:
                result.setdefault(nid, []).append(
                    (
                        e.props.support,
                        e.props.contradiction,
                        e.props.confidence,
                        e.props.equivalence,
                        e.props.independence,
                    )
                )
    return result


def _evidence_appendix(
    evs: list[EvidenceNode],
    nli_neighbors: dict[NodeId, list[tuple[float, float, float, float, float]]] | None = None,
) -> str:
    """Compact appendix of top evidence excerpts for data preservation.

    Appended to result_summary sections so the assembly LLM sees raw
    data even when the per-iteration composition paraphrased it away.
    Ranked by NLI-modulated strength when NLI data is available,
    otherwise by raw strength. This prevents vocabulary-collision
    noise from dominating the appendix.
    """
    if nli_neighbors:
        scored = []
        for ev in evs:
            nli_q = _compute_nli_quality(ev.id, nli_neighbors)
            blended = (1.0 - _ASSEMBLY_NLI_WEIGHT) * ev.strength + _ASSEMBLY_NLI_WEIGHT * nli_q
            scored.append((blended, ev))
        scored.sort(key=lambda x: x[0], reverse=True)  # pyright: ignore[reportUnknownLambdaType]
        top = [ev for _, ev in scored[:_EVIDENCE_APPENDIX_COUNT]]
    else:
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
    - Has result_summary (DONE or partial compose) → use it + evidence appendix
    - Has subtask children → recurse into children
    - Leaf (including root without subtasks) → format top evidence

    The root-as-leaf case handles agents that work on a single task
    without creating subtasks — their evidence is still composed.

    Evidence appendices use NLI-modulated ranking when NLI edges are
    available — prevents vocabulary-collision noise from dominating
    the source data the assembly LLM sees.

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

    all_ev_ids = frozenset(ev.id for evs in produced_by.values() for ev in evs)
    nli_index = _build_assembly_nli_index(edges, all_ev_ids) if all_ev_ids else {}

    def _nli_ranked_evidence(evs: list[EvidenceNode]) -> list[EvidenceNode]:
        """Rank evidence by NLI-modulated strength for leaf evidence sections."""
        if nli_index:
            scored = []
            for ev in evs:
                nli_q = _compute_nli_quality(ev.id, nli_index)
                blended = (1.0 - _ASSEMBLY_NLI_WEIGHT) * ev.strength + _ASSEMBLY_NLI_WEIGHT * nli_q
                scored.append((blended, ev))
            scored.sort(key=lambda x: x[0], reverse=True)  # pyright: ignore[reportUnknownLambdaType]
            return [ev for _, ev in scored[:_MAX_EVIDENCE_PER_TASK]]
        return sorted(evs, key=lambda e: e.strength, reverse=True)[:_MAX_EVIDENCE_PER_TASK]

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
            for child_id in sorted(
                kids,
                key=lambda cid: (
                    n.description if isinstance(n := all_nodes.get(cid), TaskNode) else str(cid)
                ),
            ):
                _walk(child_id)
            evs = produced_by.get(node_id, [])
            if node.result_summary:
                content = node.result_summary
                if evs:
                    content += _evidence_appendix(evs, nli_index or None)
                sections.append((node, content))
            elif evs:
                top = _nli_ranked_evidence(evs)
                content = "\n".join(_evidence_line(ev, _EVIDENCE_APPENDIX_CHARS) for ev in top)
                sections.append((node, content))
            return

        if node.result_summary:
            content = node.result_summary
            evs = produced_by.get(node_id, [])
            if evs:
                content += _evidence_appendix(evs, nli_index or None)
            sections.append((node, content))
            return

        evs = produced_by.get(node_id, [])
        if evs:
            top = _nli_ranked_evidence(evs)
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
    lambda_: float = _MMR_LAMBDA,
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
    session_id: str = "",
) -> str:
    """Graph-ordered final assembly: DFS sections → MMR order → group → compose.

    Single pipeline regardless of content source — composed results and
    raw evidence flow through the same MMR → group → LLM path.
    """
    from lethe.context.knapsack import group_by_budget

    async with store.transaction() as tx:
        root_node = await store.get_node(tx, root_task_id, NodeLabel.TASK)
        all_nodes = await get_all_nodes_map(tx, session_id=session_id)
        all_edges = await get_all_edges(tx, session_id=session_id)
    if not isinstance(root_node, TaskNode):
        raise ValueError(f"Root node {root_task_id} is not a TaskNode")

    sections = collect_sections(all_nodes, root_task_id, all_edges)
    if not sections:
        if root_node.is_done and root_node.result_summary:
            return root_node.result_summary
        return root_node.display_result

    tasks_only = tuple(t for t, _ in sections)
    content_by_id: dict[NodeId, str] = {t.id: content for t, content in sections}
    ordered_tasks = _mmr_order(tasks_only, goal_doc_emb)
    ordered_sections = tuple((t, content_by_id[t.id]) for t in ordered_tasks)

    raw_budget = int(config.llm_server.n_ctx * config.context.context_ratio)
    sys_overhead = estimate_tokens(
        _COMPOSE_BASE
        + _PART_FIRST
        + (f"\n\nOUTPUT FORMAT:\n{system_instructions}" if system_instructions else "")
    )
    completion_reserve = min(4096, raw_budget // 3)
    context_budget = max(raw_budget - sys_overhead - completion_reserve, raw_budget // 4)
    max_chars = context_budget * CHARS_PER_TOKEN
    n_truncated = 0
    capped_list: list[tuple[TaskNode, str]] = []
    for t, content in ordered_sections:
        if len(content) > max_chars:
            capped_list.append((t, content[:max_chars] + "\n\n[…truncated]"))
            n_truncated += 1
        else:
            capped_list.append((t, content))
    capped_sections = tuple(capped_list)
    if n_truncated:
        log.warning(
            "ASSEMBLE_TRUNCATE: %d/%d sections exceeded %d chars and were truncated",
            n_truncated,
            len(ordered_sections),
            max_chars,
        )
    groups = group_by_budget(
        capped_sections,
        context_budget,
        token_fn=lambda s: estimate_tokens(f"## {s[0].description}\n{s[1]}"),
    )

    from lethe.progress import emit as _emit_asm

    _emit_asm(f"Writing from {len(sections)} perspectives")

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
        if n_groups > 1:
            _emit_asm(f"Writing section {group_idx + 1} of {n_groups}")
        try:
            resp = await llm.complete_no_think(system, sections_text, timeout_s=600.0)
            composed_parts.append(resp.response_text)
        except Exception:
            log.warning(
                "ASSEMBLE_GROUP_FAIL: group %d/%d failed — using raw sections as fallback",
                group_idx + 1,
                n_groups,
            )
            composed_parts.append(sections_text)

    final = "\n\n".join(composed_parts)
    log.info(
        "ASSEMBLE_DONE: sections=%d groups=%d answer_len=%d",
        len(sections),
        len(groups),
        len(final),
    )
    return final
