---
description: >-
  Docker Compose stack of 9 services for self-hosted deployment, requiring
  approximately 24 GB GPU VRAM (shared LLM + embedding + NLI) plus CPU for
  whisper. Covers service topology, model setup, environment configuration,
  API usage, and troubleshooting.
---

# Deployment

Lethe runs as a self-hosted Docker Compose stack of nine services. This page covers the service topology, model requirements, configuration, and development workflow. For the software [architecture](architecture.md) and [iteration cycle](agent-loop.md), see their respective pages.

**Operational characteristics:**

- **Single session** --- one research session runs at a time; concurrent requests receive HTTP 429. This is a design constraint, not a limitation: the reasoning model, graph database, and embedding model are all fully utilized during a session.
- **GPU sharing** --- the reasoning model (~17 GiB), embedding model (~2.4 GiB), and DeBERTa NLI (~0.4 GiB int8) share one GPU via ROCm. Peak VRAM: ~23.7 GiB of 24 GiB, with ~300 MiB margin managed by sub-batching and KV cache quantization.
- **CPU services** --- Whisper runs CPU-only (no VRAM).
- **Session graph** --- each session creates a fresh Neo4j graph that persists after completion. The graph is the audit trail of the agent's reasoning process.
- **Streaming** --- responses stream via Server-Sent Events. The client receives real-time iteration progress, but the full answer only arrives after the assembly stage completes.

---

## Service Topology

```mermaid
flowchart TB
    subgraph client ["Client"]
        App["OpenAI Client<br/><small>any compatible library</small>"]
    end

    subgraph stack ["Docker Compose Stack"]
        Lethe["lethe<br/><small>:8000</small><br/>Python app server"]
        LLM["llama-cpp<br/><small>:8080</small><br/>Reasoning LLM (GPU)"]
        Embed["llama-cpp-embed<br/><small>:8090</small><br/>Embedding model (GPU)"]
        Neo["neo4j<br/><small>:7474 :7687</small><br/>Graph database"]
        SearX["searxng<br/><small>:8888</small><br/>Metasearch engine"]
        Cloak1["cloak-1<br/><small>:9222</small><br/>Stealth Chromium"]
        Cloak2["cloak-2<br/><small>:9223</small><br/>Stealth Chromium"]
        Cloak3["cloak-3<br/><small>:9224</small><br/>Stealth Chromium"]
        Whisper["whisper<br/><small>:9095</small><br/>Speech-to-text (CPU)"]
        NLI["nli<br/><small>:8070</small><br/>DeBERTa NLI (GPU int8)"]
        Tor1["tor-1<br/><small>:9050</small><br/>Tor SOCKS5"]
        Tor2["tor-2<br/><small>:9050</small><br/>Tor SOCKS5"]
        Tor3["tor-3<br/><small>:9050</small><br/>Tor SOCKS5"]
    end

    App -->|"HTTP"| Lethe
    Lethe -->|"HTTP"| LLM
    Lethe -->|"HTTP"| Embed
    Lethe -->|"Bolt"| Neo
    Lethe -->|"HTTP"| SearX
    Lethe -->|"CDP"| Cloak1
    Lethe -->|"CDP"| Cloak2
    Lethe -->|"CDP"| Cloak3
    Lethe -->|"HTTP"| Whisper
    Lethe -->|"HTTP"| NLI
    Cloak1 -->|"SOCKS5"| Tor1
    Cloak2 -->|"SOCKS5"| Tor2
    Cloak3 -->|"SOCKS5"| Tor3
```

All services share a Docker network. The Lethe app service depends on Neo4j,
both llama.cpp instances, SearXNG, and CloakBrowser — it waits for their
health checks before starting.

---

## Services

### lethe (Application Server)

| Property | Value |
|----------|-------|
| Port | 8000 |
| Image | Built from root `Dockerfile` |
| Base | `python:3.12-slim` |
| Entry | `uv run lethe` |
| Dependencies | ffmpeg (video pipeline) |

Exposes three endpoints:

- `POST /v1/chat/completions` — Main API (OpenAI-compatible)
- `GET /v1/models` — Lists available models
- `GET /health` — Health check

Single-agent lock: only one session runs at a time. Concurrent requests
receive HTTP 429 (Too Many Requests).

### llama-cpp (Reasoning LLM)

| Property | Value |
|----------|-------|
| Port | 8080 |
| Image | `ghcr.io/ggml-org/llama.cpp` (ROCm build) |
| GPU | AMD ROCm (configurable via `HSA_OVERRIDE_GFX_VERSION`) |
| Context | 32,768 tokens |
| KV cache | Q8_0 quantization (both K and V) |
| Format | Qwen3 hybrid reasoning (thinking mode) |

The reasoning model runs in thinking mode — it produces extended reasoning
traces before the final structured JSON response. The thinking budget is
dynamically adjusted by the budget manager based on task complexity.

### llama-cpp-embed (Embedding Model)

| Property | Value |
|----------|-------|
| Port | 8090 |
| Image | Same llama.cpp ROCm image |
| GPU | Shared with reasoning model (same device) |
| Dimensions | 2560 |
| Context | 1,024 tokens |
| Pooling | Last token |

Embedding requests use instruct prefixes (document or query) following the
Qwen3 embedding convention. The `CoalescingEmbedClient` driver batches
concurrent single-embedding requests with a 50ms debounce window.

### neo4j (Graph Database)

| Property | Value |
|----------|-------|
| Ports | 7474 (HTTP), 7687 (Bolt) |
| Image | `neo4j:5.26-community` |
| Auth | `neo4j/lethe-dev` (password) |
| Database | `neo4j` (default) |

Neo4j stores the task graph, evidence nodes, and edge relationships. At session start, only task nodes are cleared (`reset_tasks`) — evidence nodes and `SIMILAR_TO` edges persist across sessions, building cumulative knowledge. All graph algorithms (PPR, cycle detection, similarity sync) are implemented in application code using NumPy rather than via Neo4j's GDS plugin. This avoids a plugin dependency and keeps the deployment to the Community edition, at the cost of transferring node embeddings to the application for computation.

### searxng (Metasearch)

| Property | Value |
|----------|-------|
| Port | 8888 → 8080 |
| Image | `searxng/searxng` |
| Config | `config/searxng/settings.yml` |

Custom configuration enables curated search engines across general, academic,
discussion, video, and news categories. Rate limiting is disabled for
development use.

### CloakBrowser Pool (Stealth Browser × 3)

| Property | Value |
|----------|-------|
| Services | `cloak-1` (:9222), `cloak-2` (:9223), `cloak-3` (:9224) |
| Image | `cloakhq/cloakbrowser` |
| Protocol | Chrome DevTools Protocol (CDP) |
| Tor | Each instance routes through its own Tor daemon (`tor-1/2/3`) |

Three stealth Chromium instances with independent Tor circuits provide
24 concurrent rendering slots (8 tabs × 3 instances). Playwright
connects via CDP through the `BrowserPool` round-robin distributor.

### whisper (Speech-to-Text)

| Property | Value |
|----------|-------|
| Port | 9095 (localhost only) |
| Image | Built from `config/whisper/Dockerfile` |
| Binary | whisper.cpp server |

Multi-stage build compiles whisper.cpp from source with ffmpeg and OpenMP support. Transcribes audio extracted from video content during research. The whisper service is not in Lethe's `depends_on` chain --- if it starts slowly or is unavailable, video transcription silently degrades while text-based research continues unaffected.

### nli (DeBERTa NLI)

| Property | Value |
|----------|-------|
| Port | 8070 (localhost only) |
| Image | Built from `config/nli/Dockerfile` (ROCm PyTorch base) |
| Model | DeBERTa-v3-large-mnli-fever-anli-ling-wanli (435M params) |
| Device | GPU (int8 via bitsandbytes, ~0.4 GiB VRAM) |

Bidirectional entailment classification for SIMILAR\_TO edge enrichment. Each evidence pair is classified in both directions; the 6 raw probabilities reduce to 3 scores (support, contradiction, confidence) that feed the NLI kernel in PPR transitions. Runs on GPU with int8 quantization (bitsandbytes) and adaptive sub-batching that halves batch size on OOM. Highest-similarity edges are enriched first when the NLI cap per iteration is reached.

### proxy-pool (Tor)

| Property | Value |
|----------|-------|
| Port | 9050 (SOCKS5, internal only) |
| Image | Built from `config/proxy-pool/Dockerfile` |
| Circuit isolation | Per-domain SOCKS auth |

Tor SOCKS5 proxy used by CloakBrowser and the fallback HTTP crawler for anonymized web fetching. SearXNG does **not** route through Tor --- it queries search engines directly. Circuit isolation prevents cross-domain tracking.

---

## Models

Lethe requires two GGUF model files, placed in the `.models/` directory
(gitignored):

| Model | File | Purpose | Recommended Quantization |
|-------|------|---------|------------------------|
| Reasoning | Qwen 3.6 27B | Task decomposition, synthesis | Q4_K_XL or Q4_K_M |
| Embedding | Qwen3 Embedding 4B | All vector operations | Q4_K_M |

Model paths are configured via environment variables `LLM_MODEL` and
`EMBEDDING_MODEL`, which Docker Compose maps to volume mounts.

---

## Configuration

All configuration is managed through environment variables with the `LETHE_`
prefix. The `.env.example` file documents every setting with defaults.

The most commonly adjusted deployment variables are:

| Variable | Default | Description |
|----------|---------|-------------|
| `LETHE_NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt endpoint |
| `LETHE_LLM_URL` | `http://localhost:8080` | Reasoning model endpoint |
| `LETHE_EMBED_URL` | `http://localhost:8090` | Embedding model endpoint |
| `LETHE_SEARXNG_URL` | `http://localhost:8888` | SearXNG endpoint |
| `LETHE_BUDGET_ITERATIONS` | 50 | Soft iteration target |
| `LETHE_WALL_CLOCK_TIMEOUT_S` | 7200 | Wall-clock soft pressure input (seconds) |

For the complete parameter reference --- budget tuning, embedding algebra
thresholds, research engine settings, and validation rules --- see
[Configuration](configuration.md). All settings are validated and frozen
at startup via `Config.from_env()`. Before each session, the server probes
`/health` on both model endpoints; if either is unreachable, the session
fails immediately with a clear error.

---

## Development

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker and Docker Compose (for the full stack)
- ROCm-compatible AMD GPU (for reasoning model) or adapted llama.cpp build

### Setup

```bash
# Install Python dependencies
uv sync --all-extras

# Copy and configure environment
cp .env.example .env
# Edit .env with your Neo4j credentials and model paths

# Download GGUF models to .models/
# (see model table above for recommended files)

# Start infrastructure services
docker compose up -d

# Install Playwright browser (for local development outside Docker)
uv run playwright install chromium
```

### Quality Gates

```bash
make check    # Run all gates: lock + format + lint + typecheck + boundary-check + test
make fix      # Auto-format and auto-fix lint issues
make test     # Run unit tests only (excludes integration and LLM markers)
```

| Gate | Tool | What It Checks |
|------|------|---------------|
| Lock | `uv lock --check` | Dependency lock file is current |
| Format | `ruff format --check` | Code formatting |
| Lint | `ruff check` | Style, imports, type annotations |
| Typecheck | `pyright --strict` | Static type analysis |
| Boundary | `make boundary-check` | Architectural import rules (P1-P11) |
| Test | `pytest -x --tb=short` | Unit tests (non-integration, non-LLM) |

### Project Layout

```
reasoning/
├── src/lethe/          # Main package (11 subpackages, 56 modules)
├── tests/              # 11 test modules (124 test cases)
├── config/             # Service configurations (SearXNG, whisper)
├── docs/               # This documentation (Zensical)
├── .env.example        # Environment variable template
├── docker-compose.yaml # Full 9-service stack
├── Dockerfile          # Lethe app container
├── Makefile            # Quality gate automation
├── pyproject.toml      # Package metadata and tool config
└── zensical.toml       # Documentation site config
```

---

## API Usage

Lethe exposes an OpenAI-compatible chat completions endpoint. Any client
library that supports the OpenAI API can connect:

=== "Python (openai)"

    ```python
    from openai import OpenAI

    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="not-needed",
    )

    response = client.chat.completions.create(
        model="lethe",
        messages=[
            {"role": "user", "content": "Analyze the security model of Aave V3"}
        ],
    )

    print(response.choices[0].message.content)
    ```

=== "curl"

    ```bash
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "lethe",
        "messages": [
          {"role": "user", "content": "Analyze the security model of Aave V3"}
        ]
      }'
    ```

### Message Role Semantics

The system processes the **last user message** as the research goal --- the content that drives task decomposition, embedding algebra, and convergence. **System messages** are separated and preserved as output formatting instructions for the final composition LLM call only; they never enter the embedding algebra or influence research navigation.

### Streaming

Set `"stream": true` in the request for SSE-based streaming. The response follows the OpenAI SSE format: a role chunk, then a content chunk containing the full assembled answer, a stop chunk, and a `[DONE]` sentinel. The research session runs to completion before any content is emitted --- the client receives the role marker immediately, then waits while the agent iterates, and finally receives the full answer in a single content chunk.

If an upstream service fails during a streaming session, the error is delivered as an SSE `data:` payload with an `error` object (type `dependency_error` or `internal_error`) rather than an HTTP status code --- the SSE connection is already open at that point. Clients should check for `error` fields in the streamed JSON.

### Concurrency

The server enforces a single-agent lock via `asyncio.Lock`. If a session is already running, subsequent requests receive HTTP 429 (`Agent is busy --- retry later`) for non-streaming requests, or an SSE error payload for streaming requests. This prevents resource contention on the LLM, embedding model, and Neo4j database. The lock is in-process and resets on container restart.

The `GET /v1/models` and `GET /health` endpoints are always available regardless of lock state.

---

## Troubleshooting

| Symptom | Cause | Resolution |
|---------|-------|------------|
| HTTP 429 on every request | A previous session is still running or crashed without releasing the lock | Restart the `lethe` container; the lock is in-process and resets on restart |
| `ConnectionRefusedError` to Neo4j | Neo4j not ready or wrong URI | Check `docker compose logs neo4j` for startup; verify `LETHE_NEO4J_URI` matches the Bolt port (7687) |
| `CUDA out of memory` / ROCm allocation failure | Total VRAM exceeds GPU capacity (~22.7 GB for LLM+embed+NLI) | Reduce context size in llama-cpp flags, or use a smaller quantization |
| Embedding requests timeout (300s) | Large batch with slow GPU, or llama-cpp-embed not responding | Check `docker compose logs llama-cpp-embed`; increase `embed.timeout_s` in config; verify GPU is assigned |
| Research returns no evidence | SearXNG or CloakBrowser not reachable | `curl http://localhost:8888/search?q=test&format=json` to test SearXNG; check CloakBrowser logs for CDP errors |
| PDF content missing from evidence | CloakBrowser attempting to render PDFs in Chrome viewer | Verify `BrowserClient` direct-HTTP PDF path is working; check the page URL is a valid PDF |
| Video transcription absent | whisper service not running or unreachable | Expected if whisper is slow to start; text-based research continues. Check `docker compose logs whisper` |
| Session terminates after 1--2 iterations | Convergence threshold too low or minimum iterations too low | Raise `convergence_term_threshold` (default 0.82) via `LETHE_CONVERGENCE_TERM_THRESHOLD` or raise `LETHE_MIN_ITERS_CONVERGENCE` (default 5); check if the question is too narrow |

For GPU compatibility beyond AMD ROCm, rebuild the llama.cpp images with
the appropriate backend (`CUDA`, `Vulkan`, `Metal`). The `HSA_OVERRIDE_GFX_VERSION`
environment variable in `docker-compose.yaml` is AMD-specific and should
be removed or replaced for other GPU vendors.
