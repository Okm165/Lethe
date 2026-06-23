"""DIN-Read serializer: incident-format graph projection for LLM context.

Converts a PositionedSubgraph into compact DIN-Read text.
3-zone layout: head (primacy) + bulk (dead zone) + tail (recency anchor).
PageRank-ordered nodes with inline relationships.

No numeric values are serialized — budget, scores, and strengths stay
in the embedding algebra world. The LLM sees only task descriptions,
evidence text, relationships, and terminal status tags.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

from lethe.graph.schema import (
    Edge,
    EdgeType,
    NodeId,
    PositionedSubgraph,
    ShortId,
)

_EMPTY_ID_MAP: Final[MappingProxyType[NodeId, ShortId]] = MappingProxyType({})


def serialize(
    subgraph: PositionedSubgraph,
    warnings: tuple[str, ...] = (),
    goal_description: str = "",
    edges: tuple[Edge, ...] = (),
    id_to_short: Mapping[NodeId, ShortId] = _EMPTY_ID_MAP,
    tool_hints: tuple[tuple[str, str], ...] = (),
    continuation_note: str = "",
) -> str:
    """Serialize a positioned subgraph into DIN-Read text.

    No budget/pressure information is serialized — budget works through
    algebraic weight shifts in context scoring, not through prompting.
    """
    rel_index = _build_relationship_index(edges, id_to_short)
    parts: list[str] = []

    if goal_description:
        parts.append(f'=GOAL "{goal_description}"')
    if continuation_note:
        parts.append(f"=NOTE {continuation_note}")
    for warn in warnings:
        parts.append(f"=WARN {warn}")

    for candidate, verbosity in (*subgraph.head, *subgraph.bulk, *subgraph.tail):
        parts.append(candidate.node.serialize_context(verbosity, rel_index))

    if tool_hints:
        tool_lines = [f"  {name} — {desc}" for name, desc in tool_hints]
        parts.append("=TOOLS\n" + "\n".join(tool_lines))

    return "\n".join(parts)


def _build_relationship_index(
    edges: tuple[Edge, ...],
    id_to_short: Mapping[NodeId, ShortId],
) -> Mapping[NodeId, list[str]]:
    """Build per-node relationship lines from edges.

    Structural edges (SUBTASK_OF, DEPENDS_ON) are always emitted.
    SIMILAR_TO edges with strong NLI signal (confidence > 0.5) emit
    >SUPPORTS or >CONTRADICTS annotations between evidence nodes.
    Edges in the ambiguous zone (contradiction 0.3–0.5) are intentionally
    silent — the signal is too weak to commit to either tag.
    """
    rels: dict[NodeId, list[str]] = {}
    for e in edges:
        if e.etype == EdgeType.SUBTASK_OF:
            child_sid = id_to_short.get(e.src, ShortId("?"))
            rels.setdefault(e.tgt, []).append(f"  >SUB {child_sid}")
        elif e.etype == EdgeType.DEPENDS_ON:
            dep_sid = id_to_short.get(e.tgt, ShortId("?"))
            rels.setdefault(e.src, []).append(f"  >DEP {dep_sid}")
        elif e.etype == EdgeType.SIMILAR_TO and e.props.confidence > 0.5:
            src_sid = id_to_short.get(e.src, ShortId("?"))
            tgt_sid = id_to_short.get(e.tgt, ShortId("?"))
            if e.props.support > 0.5 and e.props.contradiction < 0.3:
                tag = "SUPPORTS"
            elif e.props.contradiction > 0.5:
                tag = "CONTRADICTS"
            else:
                continue
            if tgt_sid != ShortId("?"):
                rels.setdefault(e.src, []).append(f"  >{tag} {tgt_sid}")
            if src_sid != ShortId("?"):
                rels.setdefault(e.tgt, []).append(f"  >{tag} {src_sid}")
    return rels
