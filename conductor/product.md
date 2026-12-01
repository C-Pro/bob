# Product Guide: Self-Improving General Use AI Agent (Phase 1: Request/Response Bot)

## Vision & Overview
The goal of this project is to build an autonomous, continuous-learning general-use AI agent integrated with the Besedka self-hosted chat system. The long-term architecture spans 13 phases ranging from hybrid context retrieval, tool execution, and Docker sandboxes to offline PESO LoRA training, automated validation, and curiosity-driven dreaming.

Phase 1 establishes the bedrock: a simple, robust request/response agent daemon written in Go. The agent connects to Besedka, listens for direct mentions or messages, queries Gemini via an OpenAI-compatible REST API, and responds in chat.

## Initial Concept
Self-improving general use AI agent for Besedka chat. Phase 1 delivers a request/response bot responding to direct mentions via Google Gemini API (OpenAI compatible endpoint), fully tested locally and integrated into a CI/CD pipeline mirroring Besedka's deployment strategy.

## Key Features & Capabilities (Phase 1)
- **Besedka Ingress Gateway (Go):** Listens to Besedka API / WebSocket events for incoming chat messages.
- **Configurable Mention Filter:** Detects direct mentions based on a configurable handle (e.g., `@bot`, defaulting via `BOT_HANDLE` env var) in Townhall and direct messages.
- **OpenAI-Compatible LLM Client (Go):** Modernized client based on `github.com/sashabaranov/go-openai` with built-in support for tool definitions. Configurable via standard `OPENAI_API_KEY`, `OPENAI_MODEL`, and `OPENAI_BASE_URL` with backward compatibility for legacy `GEMINI_*` env vars.
- **Besedka Egress Response:** Posts generated text back to the originating Besedka chat via REST/WebSocket API.
- **Multi-Turn Context Management & Chunked Eviction:** Per-chat in-memory ring buffers maintaining up to $N$ recent message turns (default 100, configurable via `MSG_RING_BUFFER_SIZE`) with chunked/stepped batch eviction ($1/3$ capacity pruned on overflow) to keep the conversation prefix static and maximize LLM prompt caching.
- **Multimodal & Attachment Ingestion:** Ingests image thumbnails (`GET /api/images/{id}?thumb=1`) converted to base64 data URLs in OpenAI multimodal payloads (`MultiContent`), and text-based code/config files (`GET /api/files/{id}`) embedded directly into context as markdown code blocks with 16KB stream limits.
- **Local-First Testing & Harness:** Complete local test setup allowing manual browser testing against a local Besedka instance before any cloud deployment.
- **Live Web Search Tool:** Multi-turn tool execution loop (`internal/tools`, `internal/tools/websearch`) enabling resilient web search across a configurable ordered fallback chain (`tavily -> searxng -> wikipedia`) with Tavily quota/rate-limit cooldowns, optional self-hosted SearXNG JSON support, and Wikipedia Action API fallback.
- **Web Page Fetch & Extraction Tool:** Direct URL retrieval and content extraction tool (`web_fetch`) with HTML readability parsing (`go-readability`), 16KB output limit, heuristic fallback detection, and Tavily Extract dynamic rendering support across `auto`, `raw`, and `extract` modes.
- **Encrypted Database Snapshots & S3 Backup:** Scheduled sequential snapshotting (hourly ticker) using SQLite `VACUUM INTO`, streaming gzip compression, AES-256-GCM encryption with Argon2id-derived keys from `SECRET` / `AUTH_SECRET`, atomic upload to S3-compatible object storage under `bob_agent/`, centralized JSON manifest tracking, automated retention pruning, `--backup` on-demand CLI flag, and final snapshot on graceful shutdown.
- **Automated Startup Recovery:** Seamless recovery on startup from S3 manifest when local databases are missing in `DATA_DIR`, with `--init-db` flag to bypass recovery and initialize fresh empty databases.
- **Isolated Sandbox Execution Subsystem:** Secure, disposable sandbox execution via unprivileged Bubblewrap (`bwrap`) or pure-Go Docker Engine API (`docker`), strictly scoped to 1-on-1 Direct Messages with interactive user authorization cards (`/sandbox approve` / `/sandbox deny`), kernel-enforced network namespace airgapping, domain-filtering proxy with DNS rebinding / TOCTOU protection and hop-by-hop header sanitization, and dynamically resolved per-user workspace isolation.

## Deployment & CI/CD Strategy
- **Co-located Spot VM Deployment:** Bot containers/processes deploy on the **same GCP Spot VMs** as the Besedka instances (test bot co-located with test Besedka, prod bot co-located with prod Besedka).
- **Main Branch Deployment (Test):** Pushes/merges to `main` trigger automated linting, security scans, unit tests, and build/deploy to the test Spot VM.
- **SemVer Tag Deployment (Prod):** Tagging a main commit with `v*` triggers release build, container registry push, and rolling update deployment to the production Spot VM.
- **Automated Quality Checks:** Pipeline includes `golangci-lint`, OSV Scanner, Semgrep, unit/integration tests, and local integration verification.

## Architectural Principles
- **Pragmatic Code Structure:** Keep code simple and direct. Do NOT create premature abstractions or interfaces. Introduce interfaces only when their design is proven or when strictly required for clean unit testing.
- **Robust Integration Testing:** Emphasize thorough local integration tests and end-to-end testing alongside unit tests.
- **Modular Go Base:** Organize cleanly into package boundaries (`internal/ingress`, `internal/llm`, `internal/config`) without unnecessary interface indirections.
- **Zero Third-Party Vendor Lock:** Self-hosted Go binary/container running directly alongside Besedka.
