"""DIN-Read serializer: incident-format graph projection for LLM context.

Converts a PositionedSubgraph into compact DIN-Read text.
3-zone layout: head (primacy) + bulk (dead zone) + tail (recency anchor).
PageRank-ordered nodes with inline relationships.

No numeric values are serialized — budget, scores, and strengths stay
in the embedding algebra world. The LLM sees only task descriptions,
evidence text, relationships, and terminal status tags.

SIMILAR_TO edge emission follows a tiered confidence model:
  High confidence (>0.5): CONTRADICTS / SUPPORTS / RELATED
  Low confidence + similarity >=0.65 or confidence >0.01: RELATED
  Otherwise: omitted.
"""

from __future__ import annotations

import logging
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

from lethe.graph.schema import (
    Edge,
    EdgeProps,
    EdgeType,
    NodeId,
    PositionedSubgraph,
    ShortId,
    din_escape,
)


class EdgeRelation(Enum):
    """NLI-derived classification for SIMILAR_TO edges in DIN output."""

    CONTRADICTS = "CONTRADICTS"
    SUPPORTS = "SUPPORTS"
    EQUIVALENT = "EQUIVALENT"
    RELATED = "RELATED"


log = logging.getLogger(__name__)

_EMPTY_ID_MAP: Final[MappingProxyType[NodeId, ShortId]] = MappingProxyType({})
_UNKNOWN_SID: Final[ShortId] = ShortId("?")

_NLI_CONF_THRESHOLD: Final[float] = 0.5
"""Confidence above which full NLI classification tags are emitted."""

_RELATED_SIM_THRESHOLD: Final[float] = 0.65
"""Similarity above which low-confidence edges get a RELATED tag."""

MAX_RELS_PER_NODE: Final[int] = 5
"""Maximum SIMILAR_TO relationship lines emitted per node in DIN output.

Structural edges (SUB, DEP) are uncapped. SIMILAR_TO lines are sorted by
quality (SUPPORTS/CONTRADICTS first, then by confidence×similarity) and
truncated to top-k to prevent hub nodes from consuming excessive tokens."""


def serialize(
    subgraph: PositionedSubgraph,
    warnings: tuple[str, ...] = (),
    goal_description: str = "",
    edges: tuple[Edge, ...] = (),
    id_to_short: Mapping[NodeId, ShortId] = _EMPTY_ID_MAP,
    tool_hints: tuple[tuple[str, str, str], ...] = (),
    continuation_note: str = "",
) -> str:
    """Serialize a positioned subgraph into DIN-Read text.

    No budget/pressure information is serialized — budget works through
    algebraic weight shifts in context scoring, not through prompting.
    """
    rel_index = _build_relationship_index(edges, id_to_short)
    parts: list[str] = []

    if goal_description:
        parts.append(f'=GOAL "{din_escape(goal_description)}"')
    if continuation_note:
        parts.append(f"=NOTE {din_escape(continuation_note)}")
    for warn in warnings:
        parts.append(f"=WARN {din_escape(warn)}")

    for candidate, verbosity in (*subgraph.head, *subgraph.bulk, *subgraph.tail):
        parts.append(candidate.node.serialize_context(verbosity, rel_index))

    if tool_hints:
        tool_lines = [
            f"  {name} — {desc}\n    params: {schema}" for name, desc, schema in tool_hints
        ]
        parts.append("=TOOLS\n" + "\n".join(tool_lines))

    return "\n".join(parts)


def _build_relationship_index(
    edges: tuple[Edge, ...],
    id_to_short: Mapping[NodeId, ShortId],
) -> Mapping[NodeId, list[str]]:
    """Build per-node relationship lines from edges.

    Structural edges (SUBTASK_OF, DEPENDS_ON) are always emitted.
    SIMILAR_TO edges follow a tiered confidence model:
      High confidence (>0.5): CONTRADICTS / SUPPORTS / RELATED
      Low confidence + high similarity (>=0.65) or conf>0.01: RELATED
      Otherwise: omitted.
    """
    structural: dict[NodeId, list[str]] = {}
    pending: dict[NodeId, list[tuple[float, str]]] = {}
    n_nli_full = 0
    n_nli_related = 0
    n_nli_omitted = 0

    for e in edges:
        if e.etype == EdgeType.SUBTASK_OF:
            child_sid = id_to_short.get(e.src, _UNKNOWN_SID)
            structural.setdefault(e.tgt, []).append(f"  >SUB {child_sid}")
        elif e.etype == EdgeType.DEPENDS_ON:
            dep_sid = id_to_short.get(e.tgt, _UNKNOWN_SID)
            structural.setdefault(e.src, []).append(f"  >DEP {dep_sid}")
        elif e.etype == EdgeType.SIMILAR_TO:
            if e.props.confidence > _NLI_CONF_THRESHOLD:
                tag = _classify_edge(e.props).value
                n_nli_full += 1
                quality = e.props.confidence + 1.0
            elif e.props.similarity >= _RELATED_SIM_THRESHOLD or e.props.confidence > 0.01:
                tag = "RELATED"
                n_nli_related += 1
                quality = e.props.confidence * e.props.similarity
            else:
                n_nli_omitted += 1
                continue
            src_sid = id_to_short.get(e.src, _UNKNOWN_SID)
            tgt_sid = id_to_short.get(e.tgt, _UNKNOWN_SID)
            if tgt_sid != _UNKNOWN_SID:
                pending.setdefault(e.src, []).append((quality, f"  >{tag} {tgt_sid}"))
            if src_sid != _UNKNOWN_SID:
                pending.setdefault(e.tgt, []).append((quality, f"  >{tag} {src_sid}"))

    rels: dict[NodeId, list[str]] = {}
    n_capped = 0
    for nid, lines in structural.items():
        rels.setdefault(nid, []).extend(lines)
    for nid, scored_lines in pending.items():
        scored_lines.sort(key=lambda x: x[0], reverse=True)
        kept = scored_lines[:MAX_RELS_PER_NODE]
        if len(scored_lines) > MAX_RELS_PER_NODE:
            n_capped += 1
        rels.setdefault(nid, []).extend(line for _, line in kept)

    n_similar = sum(1 for e in edges if e.etype == EdgeType.SIMILAR_TO)
    if n_similar > 0:
        n_emitted = n_nli_full + n_nli_related
        omit_ratio = n_nli_omitted / n_similar
        level = (
            logging.WARNING
            if omit_ratio > 0.8 and n_similar >= 5
            else logging.INFO
            if n_similar >= 3
            else logging.DEBUG
        )
        log.log(
            level,
            "DIN_NLI_TAGS: similar=%d emitted=%d(full=%d related=%d) "
            "omitted=%d(%.0f%%) capped_nodes=%d",
            n_similar,
            n_emitted,
            n_nli_full,
            n_nli_related,
            n_nli_omitted,
            omit_ratio * 100,
            n_capped,
        )
    return rels


def _classify_edge(p: EdgeProps) -> EdgeRelation:
    """Deterministic edge classification from NLI scores.

    Four-way: CONTRADICTS / EQUIVALENT / SUPPORTS / RELATED.
    Ordered by specificity — first match wins.

    Thresholds calibrated to DeBERTa's output distribution where
    avg(con)≈0.35, avg(sup)≈0.14. The model's contradiction signal
    is strong at >0.5 (not 0.85 which is nearly unreachable).
    """
    if p.contradiction > 0.5 and p.contradiction > p.support * 2.0:
        return EdgeRelation.CONTRADICTS
    if p.equivalence > 0.5 and p.support > 0.35 and p.contradiction < 0.2:
        return EdgeRelation.EQUIVALENT
    if p.support > 0.3 and p.contradiction < 0.35:
        return EdgeRelation.SUPPORTS
    if p.support > 0.2 and p.support > p.contradiction and p.independence < 0.5:
        return EdgeRelation.SUPPORTS
    if p.contradiction > 0.4 and p.contradiction > p.support * 1.5:
        return EdgeRelation.CONTRADICTS
    return EdgeRelation.RELATED
