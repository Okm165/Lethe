"""Frozen configuration hierarchy -- single source of truth for all tunable parameters.

Every module reads this config; no module defines its own thresholds or
magic numbers. Validated at construction via ``__post_init__``.

Environment variable overrides follow the ``LETHE_*`` naming convention.
Config.from_env() builds the full hierarchy from env vars, falling back
to defaults when unset. See ``.env.example`` for the complete list.

Architecture:
    Config (root)
    ├── Neo4jConfig           -- graph database connection
    ├── EmbedServerConfig     -- llama.cpp embedding server (GPU)
    ├── LLMServerConfig       -- LLM reasoning server (GPU)
    ├── SearXNGConfig         -- metasearch engine (URL discovery)
    ├── TerminationConfig     -- budget pressure curve & convergence
    ├── EmbedConfig           -- embedding algebra thresholds
    ├── ContextConfig         -- evidence selection & knapsack packing
    ├── ThinkingBudgetConfig  -- adaptive LLM reasoning depth
    ├── SearchConfig          -- zero-LLM web research loop
    ├── MediaConfig           -- CloakBrowser CDP
    └── NliConfig             -- DeBERTa NLI server (logical relationships)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum

from pydantic import SecretStr

log = logging.getLogger(__name__)


class LLMBackend(Enum):
    """Backend type for the reasoning LLM server."""

    LLAMACPP = "llamacpp"
    VLLM = "vllm"


CONVERGENCE_WEIGHTS: tuple[float, ...] = (0.30, 0.70, 0.00)
"""Agent loop weights: (goal_alignment, stability_ema, recon_inv).

stability_ema (0.70) is the primary convergence indicator.
recon_inv is 0 — asymmetric embeddings make SVD coverage structurally ≈0.
"""

SEARCH_CONVERGENCE_WEIGHTS: tuple[float, ...] = (0.20, 0.40, 0.40)
"""Research-specific weights: (GA, temporal_quality, recon_inv).

Three independent signals — each measures a distinct quantity:

  GA (0.20): softmax-weighted best-evidence quality (≈ max GA via τ=10).
  IG saturation (0.40): 1 − ig_ema — leading indicator for diminishing returns.
  Recon (0.40): 1 − mean(GA) — average evidence quality (breadth).

Weight rationale: 60% on stable signals (GA + recon) damps the inherent
oscillation in ig_ema from stochastic page ordering. 40% on IG saturation
keeps the score sensitive to diminishing returns while maintaining σ < 0.03
for the plateau detector.

recon uses mean(GA) instead of max(GA) to stay independent from ga_weighted.
max(GA) and ga_weighted are nearly identical (softmax with τ=10 concentrates
on the maximum), making them redundant if both are weighted.
"""


@dataclass(frozen=True, slots=True)
class Neo4jConfig:
    """Neo4j connection parameters."""

    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: SecretStr = field(default_factory=lambda: SecretStr("lethe-dev"))
    database: str = "neo4j"

    def __post_init__(self) -> None:
        if not self.uri:
            raise ValueError("Neo4j uri must not be empty")
        if not self.user:
            raise ValueError("Neo4j user must not be empty")


@dataclass(frozen=True, slots=True)
class EmbedServerConfig:
    """Embedding server connection (GPU, port 8090).

    base_url: HTTP endpoint(s) of the embedding service. Accepts
        comma-separated URLs for client-side round-robin load balancing
        (e.g. ``http://node-0:8090,http://node-1:8090``).
    model_dimensions: Output vector size of the embedding model
        (Qwen3-Embedding-0.6B = 1024).
    batch_size: Maximum texts per embedding API call. Bounded by
        server --parallel and --ctx-size. Too large → 500 errors
        from KV cache exhaustion; too small → wasted round trips.
    timeout_s: HTTP timeout for a single embedding batch POST.
    max_concurrent: Semaphore slots for concurrent embedding requests.
        K8s: 2 GPU replicas × --parallel 8 = 16 effective slots.
    """

    base_url: str = "http://127.0.0.1:8090"
    model_dimensions: int = 1024
    batch_size: int = 16
    timeout_s: float = 300.0
    max_concurrent: int = 16

    def __post_init__(self) -> None:
        if self.model_dimensions < 1:
            raise ValueError("model_dimensions must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")


@dataclass(frozen=True, slots=True)
class LLMServerConfig:
    """Reasoning LLM server (GPU, port 8080).

    Supports two backends: llama.cpp (default) and vLLM. The backend
    determines payload construction — vLLM omits llama.cpp-specific
    fields (cache_prompt, chat_template_kwargs, max_tokens=-1) and
    adds the model name. Reasoning is server-side via --reasoning-parser.

    n_ctx: Context window size in tokens — determines maximum prompt +
        generation length. Must match the server's --ctx-size/--max-model-len.
        The context builder fills up to context_ratio * n_ctx tokens.
    backend: LLMBackend controls payload construction.
    llm_model: Served model name for vLLM (--served-model-name). Unused
        by llama.cpp.
    temperature: Sampling temperature. 0.6 gives focused but diverse
        reasoning. Higher → more creative, lower → more deterministic.
    top_k: Only sample from top-k most likely tokens.
    top_p: Nucleus sampling — cumulative probability cutoff.
    presence_penalty: Penalizes token repetition across the response.
        1.5 strongly discourages looping and redundant reasoning.
    timeout_s: Wall-clock timeout for a single LLM completion call.
    max_http_retries: Retries on HTTP errors (5xx, connection refused).
    http_retry_base_s: Base delay between retries (exponential backoff).
    max_concurrent: Semaphore slots. llama.cpp processes one prompt at
        a time (1); vLLM supports continuous batching (2+).
    """

    base_url: str = "http://127.0.0.1:8080"
    n_ctx: int = 49152
    backend: LLMBackend = LLMBackend.LLAMACPP
    llm_model: str = ""
    temperature: float = 0.6
    top_k: int = 20
    top_p: float = 0.95
    presence_penalty: float = 1.5
    timeout_s: float = 1200.0
    max_http_retries: int = 2
    http_retry_base_s: float = 1.0
    max_concurrent: int = 1

    def __post_init__(self) -> None:
        if self.n_ctx < 1:
            raise ValueError("n_ctx must be >= 1")
        if self.backend is LLMBackend.VLLM and not self.llm_model:
            raise ValueError("llm_model required when backend is VLLM")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.max_http_retries < 0:
            raise ValueError("max_http_retries must be >= 0")
        if self.http_retry_base_s < 0:
            raise ValueError("http_retry_base_s must be >= 0")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")


@dataclass(frozen=True, slots=True)
class SearXNGConfig:
    """SearXNG metasearch engine providing initial search hits.

    base_url: HTTP endpoint of the SearXNG Docker service.
    timeout_s: HTTP timeout for search API calls.
    max_results: Safety cap per search call (server-side).
    max_pages: Number of SearXNG result pages to fetch per query.
    categories: Comma-separated category filter (general, news, etc.).
    time_range: Temporal filter (day, week, month, year, empty=all).
    language: Language filter for results (default 'en').
    max_concurrent: Semaphore slots for concurrent SearXNG requests.
        Controls parallel query fan-out. Combined with the provider's
        circuit-breaker backoff, 3 concurrent slots drain discovery
        queues fast enough to prevent research sessions blocking for
        minutes while still avoiding rate-limit cascades.
    """

    base_url: str = "http://127.0.0.1:8888"
    timeout_s: float = 45.0
    max_results: int = 200
    max_pages: int = 3
    max_concurrent: int = 3
    language: str = "en"
    categories: str = ""
    time_range: str = ""

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.max_results < 1:
            raise ValueError("max_results must be >= 1")
        if self.max_pages < 1:
            raise ValueError("max_pages must be >= 1")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")


@dataclass(frozen=True, slots=True)
class TerminationConfig:
    """Soft termination via budget horizon curve and convergence score.

    budget_alpha shapes an exponential cost curve (exp(alpha*t)-1)/(exp(alpha)-1)
    that influences task ranking and context weighting algebraically. Higher
    alpha makes the ramp steeper near the end. c(0)=0, c(1)=1. Termination uses a unified
    convergence score that smoothly incorporates budget pressure — no hard
    threshold cutoff. Tokens and wall-clock feed soft pressure via
    budget_horizon; the 2× OOM cap is a last-resort safety net only.
    convergence_weight: Blending weight (0-1) for convergence in combined
        termination score. 0.3 means convergence can contribute up to 30%
        toward the termination threshold.
    max_repair_attempts: Number of JSON parse repair re-prompts before
        abandoning a malformed LLM response. Each retry sends parse errors
        back to the LLM with a reduced thinking budget.
    """

    budget_iterations: int = 200
    wall_clock_timeout_s: float = 7200.0
    budget_alpha: float = 4.0
    min_iterations_before_convergence: int = 5
    convergence_weight: float = 0.3
    convergence_term_threshold: float = 0.82
    """ψ above which the main loop terminates.

    Set high enough that the agent sees qualitative phase cues
    ('evidence is consolidating' at conv>=0.6, 'composition appropriate'
    at conv>=0.8) for 2-3 turns before termination fires.
    """
    plateau_window: int = 3
    """Iterations of convergence history for plateau detection."""
    plateau_std_threshold: float = 0.03
    """Std dev threshold for stability detection."""
    plateau_min_level: float = 0.60
    """Minimum score for plateau level gate."""
    max_repair_attempts: int = 2

    def __post_init__(self) -> None:
        if self.budget_iterations < 1:
            raise ValueError("budget_iterations must be >= 1")
        if self.wall_clock_timeout_s <= 0.0:
            raise ValueError("wall_clock_timeout_s must be > 0")
        if self.budget_alpha <= 0.0:
            raise ValueError("budget_alpha must be > 0")
        if not 0.0 <= self.convergence_weight <= 1.0:
            raise ValueError("convergence_weight must be in [0, 1]")
        if not 0.0 <= self.convergence_term_threshold <= 1.0:
            raise ValueError("convergence_term_threshold must be in [0, 1]")
        if self.plateau_window < 1:
            raise ValueError("plateau_window must be >= 1")
        if self.plateau_std_threshold <= 0.0:
            raise ValueError("plateau_std_threshold must be > 0")
        if not 0.0 <= self.plateau_min_level <= 1.0:
            raise ValueError("plateau_min_level must be in [0, 1]")
        if self.max_repair_attempts < 0:
            raise ValueError("max_repair_attempts must be >= 0")
        if self.min_iterations_before_convergence < 0:
            raise ValueError("min_iterations_before_convergence must be >= 0")
        if self.budget_alpha > 100.0:
            raise ValueError("budget_alpha must be <= 100 (avoids overflow)")


@dataclass(frozen=True, slots=True)
class EmbedConfig:
    """Embedding algebra thresholds — the quantitative control plane.

    These thresholds drive all numeric decisions in the system: which
    evidence is similar, which is redundant, when to declare a dead end,
    how to weight exploration direction. The LLM never sees or acts on
    these values; they operate purely in vector space.

    similar_to_creation_threshold: Raw cosine similarity above which
        cross-parent evidence pairs get a SIMILAR_TO edge. 0.55 is
        calibrated from live data: cross-group max similarities cluster
        at 0.46-0.61 with asymmetric embeddings (Qwen3-Embedding
        search_document prefix). At 0.75, zero edges formed between
        78 evidence nodes — PPR couldn't bridge topics at all. At 0.55,
        the top ~20% of cross-group pairs form bridges while most
        dissimilar pairs are excluded. Too low (<0.40) floods the
        graph with near-uniform edges.
    evidence_ga_floor: Midpoint for the soft_gate curve applied to
        chunk goal alignment during evidence ingest. Chunks with GA
        well below this value receive near-zero weight (algebraic
        suppression, not hard rejection). Raised from 0.55 to 0.62
        to combat polysemy noise from small embedding models where
        unrelated domains sharing keywords (e.g. "surface codes" vs
        "Microsoft Surface") produce raw cosine ~0.30 (GA ~0.65).
    semantic_dedup_threshold: Cosine similarity at which incoming
        evidence is considered a semantic duplicate of existing
        evidence and linked rather than re-created.
    query_dedup_threshold: Cosine similarity at which a new web_search
        query is considered equivalent to a prior query and returns
        the cached result (lower than evidence dedup — query rephrasing
        should still hit cache).
    strength_floor: Lower bound of GA→strength linear map.
    strength_ceil: Upper bound of GA→strength linear map.
    """

    similar_to_creation_threshold: float = 0.55
    evidence_ga_floor: float = 0.62
    semantic_dedup_threshold: float = 0.95
    query_dedup_threshold: float = 0.92
    strength_floor: float = 0.30
    strength_ceil: float = 0.95

    def __post_init__(self) -> None:
        if not 0.0 < self.similar_to_creation_threshold <= 1.0:
            raise ValueError("similar_to_creation_threshold must be in (0, 1]")
        if not 0.0 <= self.evidence_ga_floor <= 1.0:
            raise ValueError("evidence_ga_floor must be in [0, 1]")
        if not 0.0 < self.semantic_dedup_threshold <= 1.0:
            raise ValueError("semantic_dedup_threshold must be in (0, 1]")
        if self.strength_floor >= self.strength_ceil:
            raise ValueError("strength_floor must be < strength_ceil")
        if not 0.0 < self.query_dedup_threshold <= 1.0:
            raise ValueError("query_dedup_threshold must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class ContextConfig:
    """Context composition — packing evidence into the LLM prompt.

    The context builder selects, scores, and packs evidence nodes into
    the token budget (context_ratio * n_ctx). Scoring blends goal
    alignment (GA) with personalized PageRank (PPR) graph centrality.
    The knapsack packer uses marginal information gain (MIG) to avoid
    redundant context.

    scoring_ga_weight: Blend weight for GA in the entropy-adaptive
        GA/PPR score. 0.5 = equal weight to relevance and centrality.
    ppr_damping: PageRank damping factor (probability of following
        an edge vs teleporting to seed). 0.85 is standard.
    ppr_max_iter: Maximum power iterations for PPR convergence.
    ppr_tolerance: Convergence threshold for PPR L1 residual.
    ppr_top_k: Maximum nodes retained from PPR ranking.
    adagres_beta_min: Minimum redundancy penalty factor in AdaGReS
        incremental MIG (low distance ratio between candidates).
    adagres_beta_max: Maximum redundancy penalty factor in AdaGReS
        (high distance ratio between candidates).
    context_ratio: Fraction of n_ctx allocated to evidence context.
        The thinking budget adapts dynamically — more context means
        the server allocates less thinking.
    din_framing_tokens: Token budget for unmeasured DIN protocol overhead
        (=TASK/=EVIDENCE markers, relationship lines, structural formatting).
        Dynamic framing (system prefix, WARN content, goal, tools) is
        measured separately — this covers only the fixed DIN scaffolding.
    """

    scoring_ga_weight: float = 0.5
    ppr_damping: float = 0.85
    ppr_max_iter: int = 100
    ppr_tolerance: float = 1e-6
    ppr_top_k: int = 500
    ppr_softmax_tau: float = 3.0
    adagres_beta_min: float = 0.3
    adagres_beta_max: float = 0.7
    context_ratio: float = 0.55
    din_framing_tokens: int = 200

    def __post_init__(self) -> None:
        if not 0.0 <= self.scoring_ga_weight <= 1.0:
            raise ValueError("scoring_ga_weight must be in [0, 1]")
        if not 0.0 < self.adagres_beta_min <= self.adagres_beta_max:
            raise ValueError("adagres_beta_min must be > 0 and <= adagres_beta_max")
        if not 0.0 < self.ppr_damping < 1.0:
            raise ValueError("ppr_damping must be in (0, 1)")
        if not 0.0 < self.context_ratio <= 1.0:
            raise ValueError("context_ratio must be in (0, 1]")
        if self.ppr_softmax_tau <= 0.0:
            raise ValueError("ppr_softmax_tau must be > 0")
        if self.ppr_max_iter < 1:
            raise ValueError("ppr_max_iter must be >= 1")
        if self.ppr_tolerance <= 0.0:
            raise ValueError("ppr_tolerance must be > 0")
        if self.ppr_top_k < 1:
            raise ValueError("ppr_top_k must be >= 1")
        if self.din_framing_tokens < 0:
            raise ValueError("din_framing_tokens must be >= 0")


@dataclass(frozen=True, slots=True)
class ThinkingBudgetConfig:
    """Adaptive thinking budget for LLM reasoning depth.

    Controls how many tokens the LLM can use for internal reasoning
    (chain-of-thought) within a single iteration. Scales dynamically
    based on task complexity and budget pressure — early iterations
    get more thinking room, late iterations are compressed.

    min_tokens: Floor for thinking budget even under high cost pressure.
    max_tokens: Ceiling for thinking budget at zero cost pressure.
    """

    min_tokens: int = 6144
    max_tokens: int = 12288

    def __post_init__(self) -> None:
        if self.min_tokens >= self.max_tokens:
            raise ValueError("min_tokens must be < max_tokens")


@dataclass(frozen=True, slots=True)
class MediaConfig:
    """Content extraction: CloakBrowser CDP + whisper.cpp speech-to-text.

    proxy_url: SOCKS5 proxy for outbound HTTP fetches (PDF, direct page
        downloads). Empty string = no proxy. Use socks5h:// to resolve
        DNS on the proxy side. Proxies supporting auth-based isolation
        assign a separate upstream path per unique user:pass pair.
    cdp_endpoint: Chrome DevTools Protocol endpoint of CloakBrowser sidecar.
    page_timeout_ms: Maximum wait for page navigation. Tor circuit
        build takes up to 45s (CircuitBuildTimeout) + stream timeout
        20s (CircuitStreamTimeout), so 90s accommodates first-visit
        cold circuits with headroom for SPA rendering.
    max_concurrent: Maximum concurrent browser tabs. IsolateSOCKSAuth
        gives each domain its own circuit; 8 balances throughput with
        memory (~30MB/tab) and avoids Tor circuit build storms.
    stt_url: whisper.cpp server endpoint for speech-to-text transcription.
    stt_timeout_s: Maximum wait for a single transcription request.
    stt_language: ISO 639-1 language code. Empty = auto-detect.
    stt_max_duration_s: Skip videos longer than this (seconds).
    """

    proxy_url: str = ""
    proxy_pool: str = ""
    """Comma-separated list of SOCKS5 proxy URLs for horizontal proxy scaling.
    When set, each CloakBrowser instance gets its own proxy for PDF
    direct downloads, and HTTP fallback traffic round-robins across
    all proxies. Falls back to ``proxy_url`` (single proxy) when unset.
    Example: ``socks5h://tor-1:9050,socks5h://tor-2:9050,socks5h://tor-3:9050``"""
    cdp_endpoint: str = "ws://cloak-1:9222"
    cdp_pool: str = ""
    """Comma-separated list of CDP endpoints for horizontal browser scaling.
    When set, overrides ``cdp_endpoint`` with a multi-instance pool.
    Each endpoint should point to a separate CloakBrowser container
    with its own Tor proxy for full circuit isolation.
    Example: ``ws://cloak-1:9222,ws://cloak-2:9222,ws://cloak-3:9222``"""
    page_timeout_ms: int = 90_000
    max_concurrent: int = 8
    fallback_concurrency: int = 12
    """Maximum concurrent HTTP fallback fetches. Separate from browser
    concurrency — fallback uses httpx + Trafilatura, not CDP."""
    stt_url: str = "http://whisper:9095"
    stt_timeout_s: float = 120.0
    stt_language: str = ""
    stt_max_duration_s: int = 600

    @property
    def cdp_endpoints(self) -> list[str]:
        """Resolved list of CDP endpoints (pool or single)."""
        if self.cdp_pool:
            return [e.strip() for e in self.cdp_pool.split(",") if e.strip()]
        return [self.cdp_endpoint]

    @property
    def proxy_urls(self) -> list[str]:
        """Resolved list of proxy URLs (pool or single).

        Returns an empty list when no proxy is configured.
        """
        if self.proxy_pool:
            return [p.strip() for p in self.proxy_pool.split(",") if p.strip()]
        if self.proxy_url:
            return [self.proxy_url]
        return []

    def __post_init__(self) -> None:
        if not self.cdp_endpoints:
            raise ValueError("At least one CDP endpoint required (cdp_endpoint or cdp_pool)")
        if self.page_timeout_ms <= 0:
            raise ValueError("page_timeout_ms must be > 0")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if self.fallback_concurrency < 1:
            raise ValueError("fallback_concurrency must be >= 1")
        if self.stt_timeout_s <= 0:
            raise ValueError("stt_timeout_s must be > 0")
        if self.stt_max_duration_s <= 0:
            raise ValueError("stt_max_duration_s must be > 0")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Zero-LLM web research engine controlling the continuous crawl pipeline.

    max_inflight: Maximum concurrent fetch+embed coroutines in the
        sliding window (limits wasted computation on early termination).
    budget_alpha: Exponential steepness for the time-pressure budget
        curve. Higher = sharper cutoff near the session time limit.
    convergence_window: Pages of recent score history used for plateau
        detection (stability + data confidence). Larger = more evidence
        of a genuine plateau required before converging.
    convergence_min_level: Score floor for the plateau level gate. Set
        well below the natural cross-prefix plateau (~0.5-0.7) so that a
        stable moderate plateau triggers convergence rather than being
        strangled by the gate — otherwise abundant-URL sessions never
        converge and always exhaust the pool. At 0.35 a genuine plateau
        around 0.5 converges while a poor-coverage plateau (~0.4) still
        exhausts (keeps looking).
    termination_psi_threshold: Unified termination potential ψ threshold.
        Research terminates via convergence and time/session pressure
        only — no hard page count budget.
    """

    max_inflight: int = 8
    discovery_max_pages: int = 2
    """SearXNG result pages per discovery expansion query. Primary
    query uses SearXNGConfig.max_pages (3); expansion queries use
    fewer pages since they're breadth-oriented (diverse queries matter
    more than deep pagination). 2 pages per query yields 20-40 URLs
    per expansion while keeping upstream engine load sustainable."""
    max_discovery_queries: int = 8
    """Maximum follow-up SearXNG queries from suggestion expansion.
    Each query hits SearXNG with ``discovery_max_pages`` pages. Total
    SearXNG volume per research call ≈ 3 + (8 × 2) = 19 page requests.
    Reduced from 20: with 4 general web engines (bing, duckduckgo, brave,
    mojeek), 8 diverse queries already produce 160-320 unique URLs —
    more than enough for the max_discovery_urls cap."""
    max_discovery_urls: int = 300
    """Maximum URLs entering the fetch pipeline per research session.
    With HTTP fallback unblocking browser-hostile domains, effective
    yield is much higher — ceiling raised to match."""
    research_ga_relative: float = 0.55
    """Relative GA cutoff (fraction of batch max) for both suggestions
    and URL discovery. At 0.55, borderline-relevant URLs survive
    filtering and get a chance to prove value during fetch+embed."""
    budget_alpha: float = 5.0
    convergence_window: int = 12
    convergence_min_level: float = 0.35
    termination_psi_threshold: float = 0.7
    """Unified termination potential ψ threshold. Single exit gate
    combining budget exhaustion, convergence plateau, and waste pressure
    into one field: ψ = 1 − (1 − budget_term)(1 − plateau)(1 − waste)."""
    domain_fail_threshold: int = 2
    """Skip a domain after this many consecutive fetch failures within
    a research session. Prevents wasting browser slots on Tor-hostile
    domains. Lowered from 4: with Tor proxy properly routed, genuine
    blocks are persistent not transient. Override via LETHE_DOMAIN_FAIL_THRESHOLD."""

    def __post_init__(self) -> None:
        if self.max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        if self.max_discovery_queries < 1:
            raise ValueError("max_discovery_queries must be >= 1")
        if self.max_discovery_urls < 1:
            raise ValueError("max_discovery_urls must be >= 1")
        if self.budget_alpha <= 0.0:
            raise ValueError("budget_alpha must be > 0")
        if self.convergence_window < 1:
            raise ValueError("convergence_window must be >= 1")
        if not 0.0 <= self.convergence_min_level <= 1.0:
            raise ValueError("convergence_min_level must be in [0, 1]")
        if not 0.0 <= self.termination_psi_threshold <= 1.0:
            raise ValueError("termination_psi_threshold must be in [0, 1]")
        if not 0.0 <= self.research_ga_relative <= 1.0:
            raise ValueError("research_ga_relative must be in [0, 1]")
        if self.discovery_max_pages < 1:
            raise ValueError("discovery_max_pages must be >= 1")
        if self.domain_fail_threshold < 1:
            raise ValueError("domain_fail_threshold must be >= 1")


@dataclass(frozen=True, slots=True)
class NliConfig:
    """DeBERTa NLI inference server for logical relationship scoring.

    Classifies (premise, hypothesis) pairs into entailment/neutral/contradiction.
    Bidirectional classification produces 6 raw probabilities from which
    support, contradiction, and confidence scores are derived.

    Supports round-robin load balancing: base_url accepts comma-separated
    URLs (e.g. ``http://node-0:8070,http://node-1:8070``). Chunks are
    dispatched in parallel (bounded by max_concurrent) across backends.

    Always active — PPR transitions use the NLI kernel for logical
    relationship scoring. All GPU services run as mandatory sidecars.
    """

    base_url: str = "http://127.0.0.1:8070"
    batch_size: int = 16
    timeout_s: float = 60.0
    max_concurrent: int = 4

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError("base_url must be non-empty")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")


def _parse_llm_backend(raw: str) -> LLMBackend:
    """Parse LLMBackend from string with actionable error on invalid value."""
    try:
        return LLMBackend(raw)
    except ValueError:
        valid = ", ".join(b.value for b in LLMBackend)
        raise ValueError(
            f"LETHE_LLM_BACKEND={raw!r} is invalid. Must be one of: {valid}"
        ) from None


@dataclass(frozen=True, slots=True)
class Config:
    """Root configuration. All thresholds in one place."""

    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    embed_server: EmbedServerConfig = field(default_factory=EmbedServerConfig)
    llm_server: LLMServerConfig = field(default_factory=LLMServerConfig)
    searxng: SearXNGConfig = field(default_factory=SearXNGConfig)
    termination: TerminationConfig = field(default_factory=TerminationConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    thinking_budget: ThinkingBudgetConfig = field(default_factory=ThinkingBudgetConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    media: MediaConfig = field(default_factory=MediaConfig)
    nli: NliConfig = field(default_factory=NliConfig)

    @classmethod
    def from_env(cls) -> Config:
        """Build Config with overrides from LETHE_* environment variables."""

        def _s(key: str, default: str) -> str:
            return os.environ.get(key, default)

        def _i(key: str, default: int) -> int:
            return int(os.environ.get(key, default))

        def _f(key: str, default: float) -> float:
            return float(os.environ.get(key, default))

        _t = TerminationConfig()
        _n = Neo4jConfig()
        _l = LLMServerConfig()
        _es = EmbedServerConfig()
        _sx = SearXNGConfig()
        _m = MediaConfig()
        _sr = SearchConfig()
        _e = EmbedConfig()
        _c = ContextConfig()
        _th = ThinkingBudgetConfig()
        _nl = NliConfig()
        return cls(
            termination=TerminationConfig(
                budget_iterations=_i("LETHE_BUDGET_ITERATIONS", _t.budget_iterations),
                wall_clock_timeout_s=_f("LETHE_WALL_CLOCK_TIMEOUT_S", _t.wall_clock_timeout_s),
                budget_alpha=_f("LETHE_BUDGET_ALPHA", _t.budget_alpha),
                min_iterations_before_convergence=_i(
                    "LETHE_MIN_ITERS_CONVERGENCE",
                    _t.min_iterations_before_convergence,
                ),
                convergence_weight=_f("LETHE_CONVERGENCE_WEIGHT", _t.convergence_weight),
                convergence_term_threshold=_f(
                    "LETHE_CONVERGENCE_TERM_THRESHOLD",
                    _t.convergence_term_threshold,
                ),
                plateau_window=_i("LETHE_PLATEAU_WINDOW", _t.plateau_window),
                plateau_std_threshold=_f("LETHE_PLATEAU_STD_THRESHOLD", _t.plateau_std_threshold),
                plateau_min_level=_f("LETHE_PLATEAU_MIN_LEVEL", _t.plateau_min_level),
                max_repair_attempts=_i("LETHE_MAX_REPAIR_ATTEMPTS", _t.max_repair_attempts),
            ),
            neo4j=Neo4jConfig(
                uri=_s("LETHE_NEO4J_URI", _n.uri),
                user=_s("LETHE_NEO4J_USER", _n.user),
                password=SecretStr(_s("LETHE_NEO4J_PASSWORD", _n.password.get_secret_value())),
            ),
            llm_server=LLMServerConfig(
                base_url=_s("LETHE_LLM_URL", _l.base_url),
                n_ctx=_i("LETHE_LLM_N_CTX", _l.n_ctx),
                backend=_parse_llm_backend(_s("LETHE_LLM_BACKEND", _l.backend.value)),
                llm_model=_s("LETHE_LLM_MODEL", _l.llm_model),
                temperature=_f("LETHE_LLM_TEMPERATURE", _l.temperature),
                top_k=_i("LETHE_LLM_TOP_K", _l.top_k),
                top_p=_f("LETHE_LLM_TOP_P", _l.top_p),
                presence_penalty=_f("LETHE_LLM_PRESENCE_PENALTY", _l.presence_penalty),
                timeout_s=_f("LETHE_LLM_TIMEOUT_S", _l.timeout_s),
                max_http_retries=_i("LETHE_LLM_MAX_HTTP_RETRIES", _l.max_http_retries),
                http_retry_base_s=_f("LETHE_LLM_HTTP_RETRY_BASE_S", _l.http_retry_base_s),
                max_concurrent=_i("LETHE_LLM_MAX_CONCURRENT", _l.max_concurrent),
            ),
            embed_server=EmbedServerConfig(
                base_url=_s("LETHE_EMBED_URL", _es.base_url),
                batch_size=_i("LETHE_EMBED_BATCH_SIZE", _es.batch_size),
                timeout_s=_f("LETHE_EMBED_TIMEOUT_S", _es.timeout_s),
                max_concurrent=_i("LETHE_EMBED_MAX_CONCURRENT", _es.max_concurrent),
                model_dimensions=_i("LETHE_EMBED_MODEL_DIMENSIONS", _es.model_dimensions),
            ),
            searxng=SearXNGConfig(
                base_url=_s("LETHE_SEARXNG_URL", _sx.base_url),
                timeout_s=_f("LETHE_SEARXNG_TIMEOUT_S", _sx.timeout_s),
                max_results=_i("LETHE_SEARXNG_MAX_RESULTS", _sx.max_results),
                max_pages=_i("LETHE_SEARXNG_MAX_PAGES", _sx.max_pages),
                max_concurrent=_i("LETHE_SEARXNG_MAX_CONCURRENT", _sx.max_concurrent),
                language=_s("LETHE_SEARXNG_LANGUAGE", _sx.language),
                categories=_s("LETHE_SEARXNG_CATEGORIES", _sx.categories),
                time_range=_s("LETHE_SEARXNG_TIME_RANGE", _sx.time_range),
            ),
            media=MediaConfig(
                proxy_url=_s("LETHE_PROXY_URL", _m.proxy_url),
                proxy_pool=_s("LETHE_PROXY_POOL", _m.proxy_pool),
                cdp_endpoint=_s("LETHE_CLOAKBROWSER_CDP", _m.cdp_endpoint),
                cdp_pool=_s("LETHE_CDP_POOL", _m.cdp_pool),
                page_timeout_ms=_i("LETHE_PAGE_TIMEOUT_MS", _m.page_timeout_ms),
                max_concurrent=_i("LETHE_BROWSER_MAX_CONCURRENT", _m.max_concurrent),
                fallback_concurrency=_i("LETHE_FALLBACK_CONCURRENCY", _m.fallback_concurrency),
                stt_url=_s("LETHE_STT_URL", _m.stt_url),
                stt_timeout_s=_f("LETHE_STT_TIMEOUT_S", _m.stt_timeout_s),
                stt_language=_s("LETHE_STT_LANGUAGE", _m.stt_language),
                stt_max_duration_s=_i("LETHE_STT_MAX_DURATION_S", _m.stt_max_duration_s),
            ),
            search=SearchConfig(
                max_inflight=_i("LETHE_SEARCH_MAX_INFLIGHT", _sr.max_inflight),
                discovery_max_pages=_i(
                    "LETHE_SEARCH_DISCOVERY_MAX_PAGES",
                    _sr.discovery_max_pages,
                ),
                max_discovery_queries=_i(
                    "LETHE_SEARCH_DISCOVERY_QUERIES",
                    _sr.max_discovery_queries,
                ),
                max_discovery_urls=_i("LETHE_SEARCH_DISCOVERY_URLS", _sr.max_discovery_urls),
                research_ga_relative=_f("LETHE_SEARCH_GA_RELATIVE", _sr.research_ga_relative),
                budget_alpha=_f("LETHE_SEARCH_BUDGET_ALPHA", _sr.budget_alpha),
                convergence_window=_i("LETHE_SEARCH_CONVERGENCE_WINDOW", _sr.convergence_window),
                convergence_min_level=_f(
                    "LETHE_SEARCH_CONVERGENCE_MIN_LEVEL",
                    _sr.convergence_min_level,
                ),
                termination_psi_threshold=_f(
                    "LETHE_SEARCH_TERMINATION_PSI",
                    _sr.termination_psi_threshold,
                ),
                domain_fail_threshold=_i(
                    "LETHE_DOMAIN_FAIL_THRESHOLD",
                    _sr.domain_fail_threshold,
                ),
            ),
            context=ContextConfig(
                context_ratio=_f("LETHE_CONTEXT_RATIO", _c.context_ratio),
                scoring_ga_weight=_f("LETHE_SCORING_GA_WEIGHT", _c.scoring_ga_weight),
                ppr_softmax_tau=_f("LETHE_PPR_SOFTMAX_TAU", _c.ppr_softmax_tau),
                ppr_top_k=_i("LETHE_PPR_TOP_K", _c.ppr_top_k),
            ),
            thinking_budget=ThinkingBudgetConfig(
                min_tokens=_i("LETHE_THINKING_MIN_TOKENS", _th.min_tokens),
                max_tokens=_i("LETHE_THINKING_MAX_TOKENS", _th.max_tokens),
            ),
            embed=EmbedConfig(
                evidence_ga_floor=_f("LETHE_EVIDENCE_GA_FLOOR", _e.evidence_ga_floor),
                semantic_dedup_threshold=_f(
                    "LETHE_SEMANTIC_DEDUP_THRESHOLD",
                    _e.semantic_dedup_threshold,
                ),
                strength_floor=_f("LETHE_STRENGTH_FLOOR", _e.strength_floor),
                strength_ceil=_f("LETHE_STRENGTH_CEIL", _e.strength_ceil),
                similar_to_creation_threshold=_f(
                    "LETHE_SIMILAR_TO_THRESHOLD",
                    _e.similar_to_creation_threshold,
                ),
                query_dedup_threshold=_f("LETHE_QUERY_DEDUP_THRESHOLD", _e.query_dedup_threshold),
            ),
            nli=NliConfig(
                base_url=_s("LETHE_NLI_URL", _nl.base_url),
                batch_size=_i("LETHE_NLI_BATCH_SIZE", _nl.batch_size),
                timeout_s=_f("LETHE_NLI_TIMEOUT_S", _nl.timeout_s),
                max_concurrent=_i("LETHE_NLI_MAX_CONCURRENT", _nl.max_concurrent),
            ),
        )

    def validate(self) -> None:
        """Log derived configuration summary. Call after construction."""
        ctx_tokens = int(self.llm_server.n_ctx * self.context.context_ratio)
        log.info(
            "CONFIG: backend=%s n_ctx=%d ctx_ratio=%.2f ctx_budget=%d "
            "think=[%d,%d] embed_concurrent=%d llm_concurrent=%d",
            self.llm_server.backend.value,
            self.llm_server.n_ctx,
            self.context.context_ratio,
            ctx_tokens,
            self.thinking_budget.min_tokens,
            self.thinking_budget.max_tokens,
            self.embed_server.max_concurrent,
            self.llm_server.max_concurrent,
        )
