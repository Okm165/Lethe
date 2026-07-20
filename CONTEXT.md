# Lethe

Autonomous research agent that builds a knowledge graph from web sources to answer complex questions. Embedding algebra and graph topology drive all numeric decisions; the LLM sees only text.

## Language

**Evidence**:
A finding extracted from a web source, with content and a strength score in [0, 1].
_Avoid_: chunk (too low-level), result, finding

**Task**:
A decomposed research sub-goal in the knowledge graph, with status (ACTIVE/DONE/FAILED).
_Avoid_: subtask (implies hierarchy only — tasks also carry embeddings and selection scores)

**Goal Alignment (GA)**:
Cosine similarity between a node's embedding and the root goal embedding, mapped to [0, 1].
_Avoid_: relevance (overloaded), similarity (too generic)

**Strength**:
Evidence quality signal derived from GA via monotone affine map: `floor + clamp01(GA) × (ceil - floor)`.
_Avoid_: weight, score (ambiguous with PageRank score)

**NLI Kernel**:
Transition weight for SIMILAR_TO edges in PPR: `κ = c·h + (1-c)·sim·(1-contra)` where `h = support·(1-contra)`. Contradiction penalizes both the NLI term and the cosine fallback. Always active — DeBERTa NLI runs as a mandatory sidecar on GPU with int8 quantization (~0.4 GiB VRAM).
_Avoid_: NLI score (too vague — the kernel is the specific formula applied at PPR transitions)

**Budget Pressure**:
Signal in [0, 1] from the exponential budget horizon curve applied to convergence-accelerated progress. Monotone in resource progress; can temporarily decrease when convergence drops (exploration shock). Drives algebraic weight shifts in context scoring — never surfaced to the LLM.
_Avoid_: cost, urgency

**Convergence Score**:
Weighted combination of goal alignment and temporal stability (EMA): `score = 0.30·GA + 0.70·stability`. Input signal to the termination potential.
_Avoid_: ψ (that is the termination potential, not this score)

**Termination Potential (ψ)**:
Complement-product of convergence readiness and pressure urgency: `ψ = 1 - (1-conv·plateau·R)(1-P·R)` where R is iteration readiness. Termination triggers when ψ exceeds threshold (default 0.82). Not a simple weighted sum — it is an OR-gate between "converged enough" and "resources exhausted."
_Avoid_: convergence (ambiguous — use convergence score for the input signal)

**DIN-Read**:
Serialization protocol for graph context → LLM prompt. Text-only markers: `=GOAL`, `=NOTE`, `=WARN`, `=TOOLS`, `=TASK`, `>EVI`, `>SUB`, `>DEP`, `>PROMPT`, `>ANTI`, `>RESULT`, `>SUPPORTS`, `>CONTRADICTS`. No numeric values cross this seam.
_Avoid_: prompt format, context format

**MIG (Marginal Information Gain)**:
Greedy submodular knapsack criterion for context packing. Selects evidence that maximizes diversity under token budget.
_Avoid_: knapsack score, packing score

**PPR (Personalized PageRank)**:
Graph expansion algorithm. Seeds = current task + parent + terminal children. Transition weights use softmax over NLI kernel or cosine similarity.
_Avoid_: PageRank (the personalization is load-bearing)

## Relationships

- A **Task** produces zero or more **Evidence** nodes (via PRODUCED edges)
- A **Task** has zero or more child **Tasks** (via SUBTASK_OF edges)
- **Evidence** nodes connect via SIMILAR_TO edges carrying **NLI Kernel** scores
- **PPR** expands from seed **Tasks**, weighted by **Goal Alignment**
- **MIG** packs **Evidence** into token budget using **Strength** and embedding diversity
- **DIN-Read** serializes the packed context for the LLM — **Budget Pressure** stays in the algebra

## Example dialogue

> **Dev:** "When budget pressure rises, do we tell the LLM to hurry up?"
> **Domain expert:** "No — pressure shifts the GA/PR scoring blend algebraically. The LLM never sees pressure. DIN-Read carries only text."

> **Dev:** "Can NLI be disabled?"
> **Domain expert:** "No — it's a mandatory sidecar. On a 24 GB GPU shared with LLM + embedding, DeBERTa runs on CPU in FP16 (~20ms/pair). With dedicated VRAM it can use GPU (~0.8 GB)."

## Flagged ambiguities

- "score" was used for both PageRank centrality and context relevance — resolved: `pagerank_score` on CandidateNode, `selection_score` formula inlined in iterate (no longer a method).
- "similarity" was used for both raw cosine and the NLI kernel — resolved: `similarity` is the stored cosine on EdgeProps, `NLI kernel` is the composite formula.
