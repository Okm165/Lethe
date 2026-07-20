"""DIN-Read serializer: incident-format graph projection for LLM context.

Converts a PositionedSubgraph into compact DIN-Read text.
3-zone layout: head (primacy) + bulk (dead zone) + tail (recency anchor).
PageRank-ordered nodes with inline relationships.

No numeric values are serialized — budget, scores, and strengths stay
in the embedding algebra world. The LLM sees only task descriptions,
evidence text, relationships, and terminal status tags.

SIMILAR_TO edge emission follows a tiered confidence model:
  High confidence (>0.5): margin-based NLI → CONTRADICTS/SUPPORTS/EQUIVALENT/RELATED
  Low confidence + similarity >=0.65 or confidence > NLI_CONFIDENCE_FLOOR: RELATED
  Otherwise: omitted.
"""

from __future__ import annotations

import logging
import math
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

from lethe.graph.schema import (
    NLI_CONFIDENCE_FLOOR,
    Edge,
    EdgeProps,
    EdgeType,
    NodeId,
    PositionedSubgraph,
    ShortId,
    deberta_contra_baseline,
    din_escape,
)


class EdgeRelation(Enum):
    """NLI-derived classification for SIMILAR_TO edges in DIN output.

    TANGENTIAL is emitted when the NLI classifier identifies high
    independence (>0.55) with low support and contradiction — the
    evidence is cosine-similar by surface vocabulary but semantically
    from a different topic. Making this distinction visible to the LLM
    prevents it from treating vocabulary overlap as topical relevance.

    CONTESTED is emitted when both support and (baseline-corrected)
    contradiction are above thresholds and engaged (low independence).
    These edges represent genuine dialectic tension — the evidence
    simultaneously supports and contradicts aspects of its neighbor,
    indicating nuanced or multi-faceted relationships.
    """

    CONTRADICTS = "CONTRADICTS"
    SUPPORTS = "SUPPORTS"
    EQUIVALENT = "EQUIVALENT"
    CONTESTED = "CONTESTED"
    TANGENTIAL = "TANGENTIAL"
    RELATED = "RELATED"


log = logging.getLogger(__name__)

_EMPTY_ID_MAP: Final[MappingProxyType[NodeId, ShortId]] = MappingProxyType({})
"""Immutable empty mapping used as default for id_to_short when no short-IDs
are assigned (avoids mutable default argument)."""

_UNKNOWN_SID: Final[ShortId] = ShortId("?")
"""Sentinel short-ID for nodes not found in the id_to_short mapping.
Rendered as '?' in DIN output so the LLM can see the reference exists
even when the node was pruned from the packed set."""

_NLI_CONF_THRESHOLD: Final[float] = 0.5
"""Confidence above which full NLI classification tags are emitted."""

_RELATED_SIM_THRESHOLD: Final[float] = 0.65
"""Similarity above which low-confidence edges get a RELATED tag."""

MAX_RELS_PER_NODE: Final[int] = 8
"""Maximum SIMILAR_TO relationship lines emitted per node in DIN output.

Structural edges (SUB, DEP) are uncapped. SIMILAR_TO lines are sorted by
quality (SUPPORTS/CONTRADICTS first, then by confidence×similarity) and
truncated to top-k to prevent hub nodes from consuming excessive tokens.
Raised from 5 to 8: with avg degree 14 and ~300 nodes in context, the
per-node NLI summary carries ~15 tokens × 8 = 120 tokens, well within
budget. More relationship context helps the LLM understand evidence
structure and cross-corroboration patterns."""


_LANDSCAPE_MIN_EDGES: Final[int] = 20
"""Minimum enriched SIMILAR_TO edges to emit a landscape summary.
Below this the NLI distribution is too noisy for a reliable overview."""


def build_nli_landscape(
    edges: tuple[Edge, ...],
    packed_nids: frozenset[NodeId],
) -> str | None:
    """Compute a compact global NLI landscape summary for packed evidence.

    Returns a WARN-formatted string like:
      Evidence NLI landscape: 142 supporting, 23 disputing (8 strong), 45 tangential |
      engagement: high | thesis confidence: strong (+0.41)

    Returns None when there aren't enough enriched edges to produce a
    reliable overview. Only considers edges where at least one endpoint
    is in the packed set — the landscape should reflect what the LLM
    will actually reason over, not the entire graph.
    """
    counts: dict[str, int] = {}
    strong_counts: dict[str, int] = {}
    engagement_sum = 0.0
    polarity_num = 0.0
    polarity_den = 0.0
    n_counted = 0

    for e in edges:
        if e.etype != EdgeType.SIMILAR_TO or e.props.confidence < _NLI_CONF_THRESHOLD:
            continue
        if e.src not in packed_nids and e.tgt not in packed_nids:
            continue
        n_counted += 1
        engagement = 1.0 - e.props.independence
        engagement_sum += engagement
        contra_excess = max(
            0.0, e.props.contradiction - deberta_contra_baseline(e.props.confidence)
        )
        active = e.props.support + contra_excess
        direction = (e.props.support - contra_excess) / active if active > 1e-8 else 0.0
        polarity_num += direction * engagement * e.props.confidence
        polarity_den += e.props.confidence

        cat, is_strong = _bucket_nli(
            e.props.support,
            e.props.contradiction,
            e.props.confidence,
            e.props.equivalence,
            e.props.independence,
        )
        counts[cat] = counts.get(cat, 0) + 1
        if is_strong:
            strong_counts[cat] = strong_counts.get(cat, 0) + 1

    if n_counted < _LANDSCAPE_MIN_EDGES:
        return None

    parts: list[str] = []
    for cat, label in (
        ("supporting", "supporting"),
        ("equivalent", "equivalent"),
        ("contested", "contested"),
        ("disputing", "disputing"),
        ("tangential", "tangential"),
        ("neutral", "neutral"),
    ):
        n = counts.get(cat, 0)
        if n > 0:
            ns = strong_counts.get(cat, 0)
            qual = f" ({ns} strong)" if ns > 0 else ""
            parts.append(f"{n} {label}{qual}")

    mean_eng = engagement_sum / n_counted
    if mean_eng >= 0.65:
        eng_tag = "high"
    elif mean_eng >= 0.45:
        eng_tag = "moderate"
    else:
        eng_tag = "low"

    polarity = polarity_num / max(polarity_den, 1e-8)
    polarity_clamped = max(-1.0, min(1.0, polarity))
    if abs(polarity_clamped) >= 0.25:
        direction = "+" if polarity_clamped > 0 else ""
        pol_tag = f"strong ({direction}{polarity_clamped:.2f})"
    elif abs(polarity_clamped) >= 0.10:
        pol_tag = "moderate" if polarity_clamped > 0 else "contested"
    else:
        pol_tag = "mixed"

    return (
        f"Evidence NLI landscape: {', '.join(parts)} | "
        f"engagement: {eng_tag} | thesis confidence: {pol_tag}"
    )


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

    NLI neighborhood summaries are injected per evidence node when the
    node has high-confidence NLI neighbors with clear support/contradiction
    signals. This gives the LLM quantitative awareness of evidence quality.
    """
    packed_sids: frozenset[ShortId] = frozenset(
        id_to_short[c.node.id]
        for c, _ in (*subgraph.head, *subgraph.bulk, *subgraph.tail)
        if c.node.id in id_to_short
    )
    rel_index = _build_relationship_index(edges, id_to_short, packed_sids=packed_sids)
    nli_summaries = _build_nli_summaries(edges, id_to_short, packed_sids)
    merged_rels: dict[NodeId, list[str]] = {}
    for nid in set(rel_index) | set(nli_summaries):
        lines = list(rel_index.get(nid, []))
        summary = nli_summaries.get(nid)
        if summary:
            lines.append(summary)
        merged_rels[nid] = lines

    parts: list[str] = []

    if goal_description:
        parts.append(f'=GOAL "{din_escape(goal_description)}"')
    if continuation_note:
        parts.append(f"=NOTE {din_escape(continuation_note)}")
    for warn in warnings:
        parts.append(f"=WARN {din_escape(warn)}")

    for candidate, verbosity in (*subgraph.head, *subgraph.bulk, *subgraph.tail):
        parts.append(candidate.node.serialize_context(verbosity, merged_rels))

    if tool_hints:
        tool_lines = [
            f"  {name} — {desc}\n    params: {schema}" for name, desc, schema in tool_hints
        ]
        parts.append("=TOOLS\n" + "\n".join(tool_lines))

    return "\n".join(parts)


_NLI_SUMMARY_MIN_NEIGHBORS: Final[int] = 2
"""Minimum high-confidence NLI neighbors for a summary to be emitted."""

_NLI_SUMMARY_SUPPORT_THRESHOLD: Final[float] = 0.20
"""Support score above which a neighbor counts as supporting."""

_NLI_SUMMARY_CONTRA_THRESHOLD: Final[float] = 0.35
"""Contradiction score above which a neighbor counts as contradicting.
Lowered from 0.50 after baseline recalibration (0.28→0.15). At 0.35,
the excess above baseline is 0.20, indicating genuine semantic conflict.
The prior threshold (0.50, excess 0.22 with old baseline) was equivalent
to excess 0.35 with the new baseline — far too high, catching only
extreme outliers and hiding real disputes from the LLM."""

_NLI_POLARITY_STRONG: Final[float] = 0.25
"""Polarity magnitude above which thesis alignment is deemed strong."""


def _bucket_nli(
    sup: float,
    con: float,
    conf: float,
    equiv: float,
    indep: float,
) -> tuple[str, bool]:
    """Classify one NLI neighbor into a summary category.

    Returns (category, is_strong) where category is one of:
    'tangential', 'contested', 'supporting', 'disputing', 'equivalent', 'neutral'.
    """
    contra_excess = max(0.0, con - deberta_contra_baseline(conf))
    contest_signal = min(sup, contra_excess)
    if (
        indep >= _TANGENTIAL_INDEP_THRESHOLD
        and sup < _TANGENTIAL_SIGNAL_CAP
        and contra_excess < _TANGENTIAL_SIGNAL_CAP
    ):
        return "tangential", False
    if contest_signal >= _CONTESTED_MIN_SIGNAL and indep <= _CONTESTED_MAX_INDEP:
        return "contested", False
    if sup >= _NLI_SUMMARY_SUPPORT_THRESHOLD:
        return "supporting", sup * conf >= 0.35
    if con >= _NLI_SUMMARY_CONTRA_THRESHOLD:
        return "disputing", contra_excess * conf >= 0.25
    if equiv >= 0.3 and sup >= 0.15:
        return "equivalent", False
    return "neutral", False


def _build_nli_summaries(
    edges: tuple[Edge, ...],
    id_to_short: Mapping[NodeId, ShortId],
    packed_sids: frozenset[ShortId],
) -> dict[NodeId, str]:
    """Build per-node NLI neighborhood quality summaries with thesis polarity.

    For evidence nodes with enough high-confidence NLI neighbors,
    emits a summary that conveys the node's thesis polarity, consensus
    strength, and NLI topology:

        >NLI: 3 corroborating (2 strong), 1 disputing [high confidence, thesis-supporting +0.31]

    The **thesis polarity** is a scalar in [-1, +1] computed from
    log-ratio polarity on the NLI simplex:
        pair_polarity = tanh(0.5 · log(sup / contra_excess)) · engagement
    Positive polarity means the node's neighborhood confirms the thesis;
    negative means it challenges it. The magnitude indicates conviction.

    The **consensus strength** measures how much the neighborhood agrees
    with itself (vs containing mixed signals). High consensus + positive
    polarity = strongly corroborated evidence. High consensus + negative
    polarity = strongly disputed evidence. Low consensus = contested.
    """
    _filter = bool(packed_sids)

    neighbor_data: dict[NodeId, list[tuple[float, float, float, float, float]]] = {}

    for e in edges:
        if e.etype != EdgeType.SIMILAR_TO or e.props.confidence < _NLI_CONF_THRESHOLD:
            continue
        src_sid = id_to_short.get(e.src, _UNKNOWN_SID)
        tgt_sid = id_to_short.get(e.tgt, _UNKNOWN_SID)

        for nid, other_sid in ((e.src, tgt_sid), (e.tgt, src_sid)):
            if _filter and other_sid not in packed_sids:
                continue
            neighbor_data.setdefault(nid, []).append(
                (
                    e.props.support,
                    e.props.contradiction,
                    e.props.confidence,
                    e.props.equivalence,
                    e.props.independence,
                )
            )

    summaries: dict[NodeId, str] = {}
    for nid, entries in neighbor_data.items():
        if len(entries) < _NLI_SUMMARY_MIN_NEIGHBORS:
            continue

        cts: dict[str, int] = {}
        strongs: dict[str, int] = {}
        conf_sum = 0.0
        polarity_num = 0.0
        polarity_den = 0.0
        engagement_sum = 0.0
        for sup, con, conf, equiv, indep in entries:
            conf_sum += conf
            engagement = 1.0 - indep
            engagement_sum += engagement
            contra_excess = max(0.0, con - deberta_contra_baseline(conf))
            _EPS = 1e-6
            lr = math.log((sup + _EPS) / (contra_excess + _EPS))
            pair_polarity = math.tanh(0.5 * lr) * engagement
            polarity_num += pair_polarity * conf
            polarity_den += conf

            cat, is_strong = _bucket_nli(sup, con, conf, equiv, indep)
            cts[cat] = cts.get(cat, 0) + 1
            if is_strong:
                strongs[cat] = strongs.get(cat, 0) + 1

        parts: list[str] = []
        for cat, label in (
            ("supporting", "corroborating"),
            ("equivalent", "equivalent"),
            ("contested", "contested"),
            ("disputing", "disputing"),
            ("neutral", "related"),
            ("tangential", "tangential"),
        ):
            n = cts.get(cat, 0)
            if n > 0:
                ns = strongs.get(cat, 0)
                qual = f" ({ns} strong)" if ns > 0 else ""
                parts.append(f"{n} {label}{qual}")
        if parts:
            mean_conf = conf_sum / len(entries)
            conf_tag = "high confidence" if mean_conf >= 0.6 else "moderate confidence"

            mean_engagement = engagement_sum / len(entries)
            if mean_engagement >= 0.65:
                engage_tag = ", high engagement"
            elif mean_engagement <= 0.35:
                engage_tag = ", low engagement"
            else:
                engage_tag = ""

            polarity = polarity_num / max(polarity_den, 1e-8)
            polarity_clamped = max(-1.0, min(1.0, polarity))

            n_sup = cts.get("supporting", 0)
            n_equiv = cts.get("equivalent", 0)
            n_con = cts.get("disputing", 0)
            n_contested = cts.get("contested", 0)
            n_tangential = cts.get("tangential", 0)
            n_rel = cts.get("neutral", 0)
            n_sup_strong = strongs.get("supporting", 0)
            total_neighbors = sum(cts.values())
            thesis_ratio = (n_sup + n_equiv) / max(1, total_neighbors)

            if abs(polarity_clamped) >= _NLI_POLARITY_STRONG:
                if polarity_clamped > 0:
                    polarity_tag = f", thesis-supporting +{polarity_clamped:.2f}"
                else:
                    polarity_tag = f", thesis-challenging {polarity_clamped:.2f}"
            elif thesis_ratio >= 0.7 and n_sup_strong >= 2:
                polarity_tag = ", strongly corroborated"
            elif thesis_ratio >= 0.5:
                polarity_tag = ", thesis-aligned"
            elif (n_con + n_contested) >= n_sup and (n_con + n_contested) >= 2:
                polarity_tag = ", disputed"
            else:
                polarity_tag = ""

            consensus_tag = ""
            if total_neighbors >= 3:
                dominant = max(n_sup, n_con + n_contested, n_tangential, n_rel)
                consensus = dominant / total_neighbors
                if consensus >= 0.8:
                    consensus_tag = ", unanimous"
                elif consensus <= 0.4 and n_contested > 0:
                    consensus_tag = ", mixed signals"

            summaries[nid] = (
                f"  >NLI: {', '.join(parts)} [{conf_tag}{engage_tag}{polarity_tag}{consensus_tag}]"
            )
    return summaries


def _build_relationship_index(
    edges: tuple[Edge, ...],
    id_to_short: Mapping[NodeId, ShortId],
    *,
    packed_sids: frozenset[ShortId] = frozenset(),
) -> Mapping[NodeId, list[str]]:
    """Build per-node relationship lines from edges.

    Structural edges (SUBTASK_OF, DEPENDS_ON) are always emitted.
    SIMILAR_TO edges follow a tiered confidence model:
      High confidence (>0.5): CONTRADICTS / SUPPORTS / EQUIVALENT / RELATED
      Low confidence + high similarity (>=0.65) or conf > NLI_CONFIDENCE_FLOOR: RELATED
      Otherwise: omitted.
    """
    structural: dict[NodeId, list[str]] = {}
    pending: dict[NodeId, list[tuple[float, str]]] = {}
    n_nli_full = 0
    n_nli_related = 0
    n_nli_omitted = 0

    _filter = bool(packed_sids)
    for e in edges:
        if e.etype == EdgeType.SUBTASK_OF:
            child_sid = id_to_short.get(e.src, _UNKNOWN_SID)
            if _filter and child_sid not in packed_sids:
                continue
            structural.setdefault(e.tgt, []).append(f"  >SUB {child_sid}")
        elif e.etype == EdgeType.DEPENDS_ON:
            dep_sid = id_to_short.get(e.tgt, _UNKNOWN_SID)
            if _filter and dep_sid not in packed_sids:
                continue
            structural.setdefault(e.src, []).append(f"  >DEP {dep_sid}")
        elif e.etype == EdgeType.SIMILAR_TO:
            if e.props.confidence > _NLI_CONF_THRESHOLD:
                relation = _classify_edge(e.props)
                tag = relation.value
                strength_tag = _edge_strength_tag(e.props, relation)
                n_nli_full += 1
                quality = e.props.confidence + 1.0
            elif (
                e.props.similarity >= _RELATED_SIM_THRESHOLD
                or e.props.confidence > NLI_CONFIDENCE_FLOOR
            ):
                tag = "RELATED"
                strength_tag = ""
                n_nli_related += 1
                quality = e.props.confidence * e.props.similarity
            else:
                n_nli_omitted += 1
                continue
            src_sid = id_to_short.get(e.src, _UNKNOWN_SID)
            tgt_sid = id_to_short.get(e.tgt, _UNKNOWN_SID)
            if tgt_sid != _UNKNOWN_SID and (not _filter or tgt_sid in packed_sids):
                pending.setdefault(e.src, []).append(
                    (quality, f"  >{tag} {tgt_sid}{strength_tag}")
                )
            if src_sid != _UNKNOWN_SID and (not _filter or src_sid in packed_sids):
                pending.setdefault(e.tgt, []).append(
                    (quality, f"  >{tag} {src_sid}{strength_tag}")
                )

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


_CLASSIFY_MARGIN: Final[float] = 0.10
"""Minimum winning affinity for a specific label; below this → RELATED.
Lowered from 0.12 because baseline correction already raises the bar
for contradiction affinity — the margin can be tighter."""

_DIN_CONTRA_BASELINE_OFFSET: Final[float] = 0.05
"""Additional offset above the scoring baseline for DIN display tags.
Display classification tolerates a higher threshold to prioritize tag
precision — false CONTRADICTS tags confuse the LLM more than a missed
contradiction. The effective DIN baseline per edge is:
  deberta_contra_baseline(confidence) + 0.05"""

_CONTRA_SUPPORT_PENALTY: Final[float] = 0.5
"""Support presence reduces contradiction affinity — genuine support
makes contradiction less likely even when DeBERTa outputs both.
Raised from 0.4 to give support more weight in suppressing false
contradiction tags (DeBERTa commonly outputs both sup>0 and con>0)."""

_SUPPORT_CONTRA_PENALTY: Final[float] = 0.25
"""Contradiction presence reduces support affinity. Lowered from 0.35
because with baseline correction, typical contradiction no longer
inflates this penalty. Only excess contradiction should discount support."""

_SUPPORT_INDEP_PENALTY: Final[float] = 0.15
"""Independence reduces support affinity — NLI-independent pairs
shouldn't be tagged as SUPPORTS regardless of entailment scores.
Slightly lowered from 0.2 because independence is partially redundant
with confidence (low-confidence edges already get RELATED)."""

_EQUIV_CONTRA_PENALTY: Final[float] = 0.5
"""Contradiction inhibits equivalence — strongly contradicting pairs
cannot be semantically equivalent."""

_LABELS: tuple[EdgeRelation, ...] = (
    EdgeRelation.CONTRADICTS,
    EdgeRelation.SUPPORTS,
    EdgeRelation.EQUIVALENT,
)
"""Argmax label order (ties resolve to earlier entry)."""

_TANGENTIAL_INDEP_THRESHOLD: Final[float] = 0.55
"""Independence above which an edge may be classified as TANGENTIAL.
Same threshold as _ISOLATION_INDEP_THRESHOLD in context scoring — both
detect the vocabulary-collision signature (high independence = different topic)."""

_TANGENTIAL_SIGNAL_CAP: Final[float] = 0.15
"""Maximum support or contra_excess for TANGENTIAL — both must be low."""

_CONTESTED_MIN_SIGNAL: Final[float] = 0.12
"""Minimum for both support and contra_excess to classify as CONTESTED.
The contest zone sits at the intersection of the support and contradiction
faces of the NLI simplex — min(s, ce) must exceed this to indicate
genuine dialectic tension rather than classifier noise."""

_CONTESTED_MAX_INDEP: Final[float] = 0.45
"""Maximum independence for CONTESTED. High independence means the
signals are due to vocabulary overlap, not genuine engagement."""

_STRENGTH_HIGH: Final[float] = 0.45
"""NLI affinity above which the relationship gets a [strong] qualifier.
Lowered from 0.65 after DIN baseline recalibration (0.32→0.22). With the
lower baseline, signal = contra_excess * confidence has higher range,
so the [strong] threshold should track that change."""

_STRENGTH_LOW: Final[float] = 0.15
"""NLI affinity below which the relationship gets a [weak] qualifier.
Lowered from 0.25 to match the recalibrated DIN baseline. At 0.15,
borderline classifications near the margin threshold get [weak] while
clear signals get [moderate] or [strong]."""


def _classify_edge(p: EdgeProps) -> EdgeRelation:
    """Margin-based edge classification from baseline-corrected NLI scores.

    Uses confidence-adaptive baseline + display offset, so typical
    same-topic pairs that DeBERTa marks as contradictory (due to inherent
    model bias correlated with confidence) map to RELATED. The display
    offset adds precision for tags shown to the LLM.

    Classification order (first match wins):
    1. TANGENTIAL — high independence, low support/contradiction
    2. CONTESTED — both support and contradiction active, low independence
    3. Argmax of {CONTRADICTS, SUPPORTS, EQUIVALENT} margin
    4. RELATED fallback for ambiguous edges
    """
    din_baseline = deberta_contra_baseline(p.confidence) + _DIN_CONTRA_BASELINE_OFFSET
    contra_excess = max(0.0, p.contradiction - din_baseline)

    if (
        p.independence >= _TANGENTIAL_INDEP_THRESHOLD
        and p.support < _TANGENTIAL_SIGNAL_CAP
        and contra_excess < _TANGENTIAL_SIGNAL_CAP
    ):
        return EdgeRelation.TANGENTIAL

    contest_signal = min(p.support, contra_excess)
    if contest_signal >= _CONTESTED_MIN_SIGNAL and p.independence <= _CONTESTED_MAX_INDEP:
        return EdgeRelation.CONTESTED

    affinities = (
        contra_excess - _CONTRA_SUPPORT_PENALTY * p.support,
        p.support
        - _SUPPORT_CONTRA_PENALTY * contra_excess
        - _SUPPORT_INDEP_PENALTY * p.independence,
        min(p.equivalence, p.support) - _EQUIV_CONTRA_PENALTY * contra_excess,
    )
    best_idx = max(range(len(affinities)), key=lambda i: affinities[i])
    if affinities[best_idx] < _CLASSIFY_MARGIN:
        return EdgeRelation.RELATED
    return _LABELS[best_idx]


def _edge_strength_tag(p: EdgeProps, relation: EdgeRelation) -> str:
    """Compute a human-readable strength qualifier for DIN output.

    Gives the LLM graded quantitative insight into relationship quality:
    [strong] — high-confidence, clear signal (signal >= 0.45)
    [moderate] — reliable classification (signal >= 0.15)
    [weak] — borderline classification, low signal (signal < 0.15)
    (no tag) — RELATED edges only
    """
    if relation == EdgeRelation.RELATED:
        return ""
    din_baseline = deberta_contra_baseline(p.confidence) + _DIN_CONTRA_BASELINE_OFFSET
    contra_excess = max(0.0, p.contradiction - din_baseline)
    if relation == EdgeRelation.CONTRADICTS:
        signal = contra_excess * p.confidence
    elif relation == EdgeRelation.SUPPORTS:
        signal = p.support * p.confidence
    elif relation == EdgeRelation.EQUIVALENT:
        signal = p.equivalence * p.confidence
    elif relation == EdgeRelation.CONTESTED:
        signal = min(p.support, contra_excess) * p.confidence
    elif relation == EdgeRelation.TANGENTIAL:
        signal = p.independence * p.confidence
    else:
        signal = 0.0
    if signal >= _STRENGTH_HIGH:
        return " [strong]"
    if signal >= _STRENGTH_LOW:
        return " [moderate]"
    return " [weak]"
