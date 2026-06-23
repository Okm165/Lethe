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
    ├── LLMServerConfig       -- llama.cpp reasoning server (GPU)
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

import os
from dataclasses import dataclass, field

from pydantic import SecretStr

CONVERGENCE_WEIGHTS: tuple[float, ...] = (0.30, 0.70, 0.00)
"""Agent loop weights: (goal_alignment, temporal_quality, recon_inv).

temporal_quality = centroid stability EMA — the primary convergence
indicator. High stability means evidence centroids have settled,
indicating the information space is thoroughly explored.

recon_inv weight is 0: with asymmetric embedding models (search_document
vs search_query prefix), SVD of evidence embeddings captures document
variance, not query variance. SVD coverage of the goal query embedding
is structurally near zero (recon_error ≈ 0.975), making the signal a
constant offset. Its weight stays on stability (0.70) and GA (0.30).

The former residual-trend signal was removed (structurally ≈0 after the
cold-start transient, which iteration-readiness already guards). Its
0.15 weight was folded into GA (0.25→0.30) and stability (0.60→0.70),
preserving near-convergence score levels within ≈0.015.

Research loop uses SEARCH_CONVERGENCE_WEIGHTS with different signals.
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
    """llama.cpp embedding server connection (GPU, port 8090).

    base_url: HTTP endpoint of the llama-cpp-embed Docker service.
    model_dimensions: Output vector size of the embedding model
        (Qwen3-Embedding-4B = 2560).
    batch_size: Maximum texts per embedding API call. Bounded by
        server --parallel and --ctx-size. Too large → 500 errors
        from KV cache exhaustion; too small → wasted round trips.
    timeout_s: HTTP timeout for a single embedding batch POST.
    max_concurrent: Semaphore slots for concurrent embedding requests.
    """

    base_url: str = "http://127.0.0.1:8090"
    model_dimensions: int = 2560
    batch_size: int = 16
    timeout_s: float = 300.0
    max_concurrent: int = 4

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
    """llama.cpp reasoning LLM server (GPU, port 8080).

    n_ctx: Context window size in tokens — determines maximum prompt +
        generation length. Must match the llama-cpp server --ctx-size.
        The context builder fills up to context_ratio * n_ctx tokens.
    temperature: Sampling temperature. 0.6 gives focused but diverse
        reasoning. Higher → more creative, lower → more deterministic.
    top_k: Only sample from top-k most likely tokens.
    top_p: Nucleus sampling — cumulative probability cutoff.
    presence_penalty: Penalizes token repetition across the response.
        1.5 strongly discourages looping and redundant reasoning.
    timeout_s: Wall-clock timeout for a single LLM completion call.
    max_http_retries: Retries on HTTP errors (5xx, connection refused).
    http_retry_base_s: Base delay between retries (exponential backoff).
    max_concurrent: Semaphore slots — llama-cpp processes one prompt at
        a time, so 1 prevents queuing-induced timeouts.
    """

    base_url: str = "http://127.0.0.1:8080"
    n_ctx: int = 32768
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
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.max_http_retries < 0:
            raise ValueError("max_http_retries must be >= 0")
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
    max_pages: int = 8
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


@dataclass(frozen=True, slots=True)
class EmbedConfig:
    """Embedding algebra thresholds — the quantitative control plane.

    These thresholds drive all numeric decisions in the system: which
    evidence is similar, which is redundant, when to declare a dead end,
    how to weight exploration direction. The LLM never sees or acts on
    these values; they operate purely in vector space.

    similar_to_creation_threshold: Cosine similarity above which two
        evidence nodes get a SIMILAR_TO edge. 0.92 produces sparse,
        high-confidence links that give PPR informative topology.
        Lower values flood the graph with near-uniform edges.
    evidence_ga_floor: Midpoint for the soft_gate curve applied to
        chunk goal alignment during evidence ingest. Chunks with GA
        well below this value receive near-zero weight (algebraic
        suppression, not hard rejection).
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

    similar_to_creation_threshold: float = 0.92
    evidence_ga_floor: float = 0.55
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
        0.55 of 32768 = ~18022 tokens for context. The thinking budget
        adapts dynamically — more context means the server allocates
        less thinking, which is acceptable because richer context
        reduces reasoning load.
    din_framing_tokens: Token budget for DIN protocol overhead
        (=WARN block, =GOAL, =NOTE, =TOOLS, relationship lines).
        800 accounts for a typical 7-task tree with coverage tags.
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
    din_framing_tokens: int = 800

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

    min_tokens: int = 8192
    max_tokens: int = 28672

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
    cdp_endpoint: str = "http://cloakbrowser:9222"
    page_timeout_ms: int = 90_000
    max_concurrent: int = 8
    stt_url: str = "http://whisper:9095"
    stt_timeout_s: float = 120.0
    stt_language: str = ""
    stt_max_duration_s: int = 600

    def __post_init__(self) -> None:
        if self.page_timeout_ms <= 0:
            raise ValueError("page_timeout_ms must be > 0")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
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

    max_inflight: int = 12
    discovery_max_pages: int = 6
    """SearXNG result pages per discovery expansion query. Primary
    query uses SearXNGConfig.max_pages (8); expansion queries use
    this value — higher pages yield more diverse URLs."""
    max_discovery_queries: int = 10
    """Maximum follow-up SearXNG queries from suggestion expansion.
    Each query hits SearXNG with discovery_max_pages pages. More queries
    cast a wider net across sub-topics and phrasing variants."""
    max_discovery_urls: int = 300
    """Maximum URLs entering the fetch pipeline per research session.
    With clearnet fallback unblocking Tor-hostile domains, effective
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
    combining budget exhaustion and convergence plateau into one
    continuous field: ψ = 1 − (1 − budget_term)(1 − plateau)."""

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


@dataclass(frozen=True, slots=True)
class NliConfig:
    """DeBERTa NLI inference server for logical relationship scoring.

    Classifies (premise, hypothesis) pairs into entailment/neutral/contradiction.
    Bidirectional classification produces 6 raw probabilities from which
    support, contradiction, and confidence scores are derived.

    Always active — PPR transitions use the NLI kernel for logical
    relationship scoring. All GPU services run as mandatory sidecars.
    """

    base_url: str = "http://127.0.0.1:8070"
    batch_size: int = 32
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError("base_url must be non-empty")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")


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
        """Build Config with overrides from LETHE_* environment variables.

        Frozen slotted dataclasses expose member descriptors, not values,
        via class attribute access. Use instance defaults explicitly.
        """
        _neo4j = Neo4jConfig()
        _llm = LLMServerConfig()
        _embed = EmbedServerConfig()
        _sxng = SearXNGConfig()
        _media = MediaConfig()
        _search = SearchConfig()
        _term = TerminationConfig()
        _emb = EmbedConfig()
        _context = ContextConfig()
        _thinking = ThinkingBudgetConfig()
        _nli = NliConfig()
        return cls(
            termination=TerminationConfig(
                budget_iterations=int(
                    os.environ.get("LETHE_BUDGET_ITERATIONS", _term.budget_iterations)
                ),
                wall_clock_timeout_s=float(
                    os.environ.get("LETHE_WALL_CLOCK_TIMEOUT_S", _term.wall_clock_timeout_s)
                ),
                budget_alpha=float(os.environ.get("LETHE_BUDGET_ALPHA", _term.budget_alpha)),
                min_iterations_before_convergence=int(
                    os.environ.get(
                        "LETHE_MIN_ITERS_CONVERGENCE",
                        _term.min_iterations_before_convergence,
                    )
                ),
                convergence_weight=float(
                    os.environ.get("LETHE_CONVERGENCE_WEIGHT", _term.convergence_weight)
                ),
                convergence_term_threshold=float(
                    os.environ.get(
                        "LETHE_CONVERGENCE_TERM_THRESHOLD",
                        _term.convergence_term_threshold,
                    )
                ),
                plateau_window=int(os.environ.get("LETHE_PLATEAU_WINDOW", _term.plateau_window)),
                plateau_std_threshold=float(
                    os.environ.get(
                        "LETHE_PLATEAU_STD_THRESHOLD",
                        _term.plateau_std_threshold,
                    )
                ),
                plateau_min_level=float(
                    os.environ.get("LETHE_PLATEAU_MIN_LEVEL", _term.plateau_min_level)
                ),
                max_repair_attempts=int(
                    os.environ.get("LETHE_MAX_REPAIR_ATTEMPTS", _term.max_repair_attempts)
                ),
            ),
            neo4j=Neo4jConfig(
                uri=os.environ.get("LETHE_NEO4J_URI", _neo4j.uri),
                user=os.environ.get("LETHE_NEO4J_USER", _neo4j.user),
                password=SecretStr(
                    os.environ.get("LETHE_NEO4J_PASSWORD", _neo4j.password.get_secret_value())
                ),
            ),
            llm_server=LLMServerConfig(
                base_url=os.environ.get("LETHE_LLM_URL", _llm.base_url),
                n_ctx=int(os.environ.get("LETHE_LLM_N_CTX", _llm.n_ctx)),
                temperature=float(os.environ.get("LETHE_LLM_TEMPERATURE", _llm.temperature)),
                top_k=int(os.environ.get("LETHE_LLM_TOP_K", _llm.top_k)),
                top_p=float(os.environ.get("LETHE_LLM_TOP_P", _llm.top_p)),
                presence_penalty=float(
                    os.environ.get("LETHE_LLM_PRESENCE_PENALTY", _llm.presence_penalty)
                ),
                timeout_s=float(os.environ.get("LETHE_LLM_TIMEOUT_S", _llm.timeout_s)),
                max_concurrent=int(
                    os.environ.get("LETHE_LLM_MAX_CONCURRENT", _llm.max_concurrent)
                ),
            ),
            embed_server=EmbedServerConfig(
                base_url=os.environ.get("LETHE_EMBED_URL", _embed.base_url),
                batch_size=int(os.environ.get("LETHE_EMBED_BATCH_SIZE", _embed.batch_size)),
                timeout_s=float(os.environ.get("LETHE_EMBED_TIMEOUT_S", _embed.timeout_s)),
                max_concurrent=int(
                    os.environ.get("LETHE_EMBED_MAX_CONCURRENT", _embed.max_concurrent)
                ),
                model_dimensions=int(
                    os.environ.get("LETHE_EMBED_MODEL_DIMENSIONS", _embed.model_dimensions)
                ),
            ),
            searxng=SearXNGConfig(
                base_url=os.environ.get("LETHE_SEARXNG_URL", _sxng.base_url),
                timeout_s=float(os.environ.get("LETHE_SEARXNG_TIMEOUT_S", _sxng.timeout_s)),
                max_results=int(os.environ.get("LETHE_SEARXNG_MAX_RESULTS", _sxng.max_results)),
                max_pages=int(os.environ.get("LETHE_SEARXNG_MAX_PAGES", _sxng.max_pages)),
                max_concurrent=int(
                    os.environ.get("LETHE_SEARXNG_MAX_CONCURRENT", _sxng.max_concurrent)
                ),
                language=os.environ.get("LETHE_SEARXNG_LANGUAGE", _sxng.language),
                categories=os.environ.get("LETHE_SEARXNG_CATEGORIES", _sxng.categories),
                time_range=os.environ.get("LETHE_SEARXNG_TIME_RANGE", _sxng.time_range),
            ),
            media=MediaConfig(
                proxy_url=os.environ.get("LETHE_PROXY_URL", _media.proxy_url),
                cdp_endpoint=os.environ.get("LETHE_CLOAKBROWSER_CDP", _media.cdp_endpoint),
                page_timeout_ms=int(
                    os.environ.get("LETHE_PAGE_TIMEOUT_MS", _media.page_timeout_ms)
                ),
                max_concurrent=int(
                    os.environ.get("LETHE_BROWSER_MAX_CONCURRENT", _media.max_concurrent)
                ),
                stt_url=os.environ.get("LETHE_STT_URL", _media.stt_url),
                stt_timeout_s=float(os.environ.get("LETHE_STT_TIMEOUT_S", _media.stt_timeout_s)),
                stt_language=os.environ.get("LETHE_STT_LANGUAGE", _media.stt_language),
                stt_max_duration_s=int(
                    os.environ.get("LETHE_STT_MAX_DURATION_S", _media.stt_max_duration_s)
                ),
            ),
            search=SearchConfig(
                max_inflight=int(
                    os.environ.get("LETHE_SEARCH_MAX_INFLIGHT", _search.max_inflight)
                ),
                discovery_max_pages=int(
                    os.environ.get(
                        "LETHE_SEARCH_DISCOVERY_MAX_PAGES",
                        _search.discovery_max_pages,
                    )
                ),
                max_discovery_queries=int(
                    os.environ.get(
                        "LETHE_SEARCH_DISCOVERY_QUERIES",
                        _search.max_discovery_queries,
                    )
                ),
                max_discovery_urls=int(
                    os.environ.get(
                        "LETHE_SEARCH_DISCOVERY_URLS",
                        _search.max_discovery_urls,
                    )
                ),
                research_ga_relative=float(
                    os.environ.get(
                        "LETHE_SEARCH_GA_RELATIVE",
                        _search.research_ga_relative,
                    )
                ),
                budget_alpha=float(
                    os.environ.get("LETHE_SEARCH_BUDGET_ALPHA", _search.budget_alpha)
                ),
                convergence_window=int(
                    os.environ.get(
                        "LETHE_SEARCH_CONVERGENCE_WINDOW",
                        _search.convergence_window,
                    )
                ),
                convergence_min_level=float(
                    os.environ.get(
                        "LETHE_SEARCH_CONVERGENCE_MIN_LEVEL",
                        _search.convergence_min_level,
                    )
                ),
                termination_psi_threshold=float(
                    os.environ.get(
                        "LETHE_SEARCH_TERMINATION_PSI",
                        _search.termination_psi_threshold,
                    )
                ),
            ),
            context=ContextConfig(
                context_ratio=float(os.environ.get("LETHE_CONTEXT_RATIO", _context.context_ratio)),
                scoring_ga_weight=float(
                    os.environ.get("LETHE_SCORING_GA_WEIGHT", _context.scoring_ga_weight)
                ),
                ppr_softmax_tau=float(
                    os.environ.get("LETHE_PPR_SOFTMAX_TAU", _context.ppr_softmax_tau)
                ),
            ),
            thinking_budget=ThinkingBudgetConfig(
                min_tokens=int(os.environ.get("LETHE_THINKING_MIN_TOKENS", _thinking.min_tokens)),
                max_tokens=int(os.environ.get("LETHE_THINKING_MAX_TOKENS", _thinking.max_tokens)),
            ),
            embed=EmbedConfig(
                evidence_ga_floor=float(
                    os.environ.get("LETHE_EVIDENCE_GA_FLOOR", _emb.evidence_ga_floor)
                ),
                semantic_dedup_threshold=float(
                    os.environ.get(
                        "LETHE_SEMANTIC_DEDUP_THRESHOLD",
                        _emb.semantic_dedup_threshold,
                    )
                ),
                strength_floor=float(os.environ.get("LETHE_STRENGTH_FLOOR", _emb.strength_floor)),
                strength_ceil=float(os.environ.get("LETHE_STRENGTH_CEIL", _emb.strength_ceil)),
                similar_to_creation_threshold=float(
                    os.environ.get(
                        "LETHE_SIMILAR_TO_THRESHOLD",
                        _emb.similar_to_creation_threshold,
                    )
                ),
                query_dedup_threshold=float(
                    os.environ.get(
                        "LETHE_QUERY_DEDUP_THRESHOLD",
                        _emb.query_dedup_threshold,
                    )
                ),
            ),
            nli=NliConfig(
                base_url=os.environ.get("LETHE_NLI_URL", _nli.base_url),
                batch_size=int(os.environ.get("LETHE_NLI_BATCH_SIZE", _nli.batch_size)),
                timeout_s=float(os.environ.get("LETHE_NLI_TIMEOUT_S", _nli.timeout_s)),
            ),
        )
