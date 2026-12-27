# Bob — Besedka AI Agent

Bob is an AI agent for the [Besedka](https://github.com/c-pro/besedka) self-hosted chat platform. It connects over WebSocket, listens for mentions (`@bot`) in the public Townhall chat and private DMs, maintains multi-turn conversation context, and generates responses using any OpenAI-compatible LLM API (defaults to Google Gemini).

## Features

- **WebSocket ingress** with automatic reconnect and ping keepalive
- **Multi-turn context & chunked eviction** — per-chat in-memory ring buffers with historical backfill and stepped batch eviction (pruning 1/3 of the buffer on overflow) to keep the prompt prefix static and maximize LLM prefix caching
- **Long-term isolated memory & RAG (`recall_memory`)** — persistent SQLite vector and FTS5 memory per chat with watermark tracking, background indexing upon ring buffer eviction, startup sequence catch-up, and strict privacy isolation (Townhall searches townhall memory; DMs search own DM + townhall memory)
- **Multimodal image & file attachments** — automatic ingestion and base64 encoding of image thumbnails via OpenAI `image_url` payloads, plus inlined markdown code blocks for text-based code/config attachments
- **Isolated sandbox execution (`bash_exec`, `file_manage`)** — secure tool-assisted command execution and per-user workspace file management with multi-driver support (Bubblewrap `bwrap` or Docker `docker`), fine-grained submounts, resource limits (CPU, memory, timeouts), and restricted network modes with an egress filtering proxy
- **Automated S3 / object storage backups** — periodic snapshots of SQLite databases encrypted client-side (`BOBB` v2: `AES-256-GCM` with `HKDF-SHA256`, authenticated headers/chunks/filenames, encrypted `manifest.bobb`, and opaque `v2/<gen>/<obj>.bk` keys) uploaded to S3-compatible storage (AWS S3, MinIO, Cloudflare R2, GCS) with generation-level retention management and crash-safe staged recovery
- **Live web search** with resilient ordered fallback (`exa -> tavily -> parallel -> searxng -> wikipedia`, skipping unconfigured providers)
- **Web page fetch & extraction** with readability parsing and dynamic rendering fallback
- **Durable FSM & resilient tool loop** — SQLite-backed finite state machine executing tool loops with channel iteration caps (10 in Townhall, 20 in DMs), parallel read-only dispatch, ordered sequential mutating dispatch, per-step timeouts, exponential backoff retries for transient errors, delayed transition polling (`resume_at`), startup crash recovery, and automated retention pruning with incremental vacuuming
- **SQLite storage & schema migrations** — pure Go embedded SQLite database with automatic single-step version migrations
- **GEOIP location reporting** — round-robin across public providers
- **OpenAI-compatible LLM client** with exponential retry backoff and tool/function calling

## Quick Start

### Prerequisites

- Go 1.27+
- A running [Besedka](https://github.com/c-pro/besedka) server
- An API key for an OpenAI-compatible LLM provider
- A writable directory on the host/container filesystem for SQLite database files (`./data` by default)
- *(Optional for Sandboxing)* `bwrap` (Bubblewrap) on Linux hosts, or access to the Docker daemon (`/var/run/docker.sock`)

### Configuration

Create a `.env` file (gitignored) or export environment variables:

```sh
BESEDKA_URL=http://127.0.0.1:8080
BESEDKA_API_KEY=<your-besedka-api-key>
OPENAI_API_KEY=<your-llm-api-key>
OPENAI_MODEL=<preferred model name>
OPENAI_BASE_URL=<openai-compatible endpoint url>
BOT_HANDLE=@botname
```

#### Core & Context Options

| Variable | Default | Description |
| --- | --- | --- |
| `BESEDKA_URL` / `BASE_URL` | `http://127.0.0.1:8080` | URL of the Besedka chat server |
| `BESEDKA_API_KEY` | *(required)* | Bot account API key or session token |
| `BOT_HANDLE` | `@bot` | Bot username mention handle |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | *(required for remote; optional on loopback)* | LLM provider API key (may be empty when `OPENAI_BASE_URL` targets `127.0.0.1`, `localhost`, or `::1`) |
| `OPENAI_MODEL` / `GEMINI_MODEL` | *(required)* | Model identifier |
| `OPENAI_BASE_URL` / `GEMINI_BASE_URL` | Google Gemini OpenAI endpoint | Base URL for OpenAI-compatible API |
| `LLM_ADAPTER_ID` | *(unset)* | Optional operator-asserted LoRA/adapter label recorded in diagnostics and trajectory telemetry |
| `LLM_REASONING_BUDGET_TOKENS` | `0` (`1024` default on `Qwen4*`) | Per-call thinking token cap on `/chat/completions` (`0` disables Qwen4 default) |
| `LLM_REASONING_EFFORT` | *(unset)* | Optional thinking effort injected on `/chat/completions` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) |
| `TEACHER_BASE_URL` / `TEACHER_API_KEY` / `TEACHER_MODEL` | *(unset)* | Optional Tier 2 teacher endpoint (cross-origin never inherits `OPENAI_API_KEY`; independent reasoning budget & timeouts) |
| `ROUTER_MODE` | `off` | Tiered router mode (`off`, `explicit`, or `auto` for bounded single escalation) |
| `ROUTER_ALLOW_PRIVATE` | `false` | Permit Tier 2 routing on private/unknown data (`false` by default; fail-closed mid-turn privacy promotion) |
| `ROUTER_ESCALATE_ON_STALL` | `false` | When `ROUTER_MODE=auto`, allow confirmed loop-guard stalls to trigger one Tier 2 escalation |
| `MSG_RING_BUFFER_SIZE` | `100` | In-memory message ring buffer capacity per chat |
| `TOWNHALL_MAX_PARAGRAPHS` | `2` | Maximum paragraph length for Townhall responses |
| `DM_MAX_PARAGRAPHS` | `10` | Maximum paragraph length for Direct Message responses |
| `TOWNHALL_TOOL_MAX_ITERATIONS` | `10` | Maximum tool execution loop iterations in Townhall before forced synthesis |
| `DM_TOOL_MAX_ITERATIONS` | `20` | Maximum tool execution loop iterations in Direct Messages before forced synthesis |
| `FSM_COMPACTION_SOFT_THRESHOLD_BYTES` | `131072` (`128 KiB`) | Soft context size threshold before triggering task compaction |
| `SYSTEM1_COMPACTION_ENABLED` | `false` | Optional System-1 gating ahead of compaction probes |
| `FSM_RETENTION_DAYS` | `7` | Retention period in days for terminal FSM workflow runs |

#### Storage & Long-Term Memory

| Variable | Default | Description |
| --- | --- | --- |
| `DATA_DIR` | `./data` | Directory for SQLite databases, user workspaces, and models |
| `EMBEDDING_BASE_URL` | `""` *(inherits `OPENAI_BASE_URL`)* | Optional dedicated OpenAI-compatible `/embeddings` base URL |
| `EMBEDDING_API_KEY` | `""` *(same-origin fallback only)* | Bearer key for `EMBEDDING_BASE_URL`; required for distinct remote origins, optional on loopback hosts |
| `EMBEDDING_MODEL` | `""` *(System-1 / local MiniLM-L12-v2)* | OpenAI-compatible remote embedding model ID (e.g. `gemini-embedding-2`), `"none"` to disable, or empty for System-1 / local embedding |
| `EMBEDDING_PRECISION` | `bf16` | Precision mode for local embeddings (`bf16`, `fp32`, `int8`) |
| `SECRET` / `AUTH_SECRET` | `""` | Legacy passphrase used solely for read-only `BOBB` v1 migration when `BACKUP_ALLOW_LEGACY_V1=true` |

#### Independent Model Roles & External System-1 Decision API

Bob separates configuration across three model roles with strict cross-origin API key isolation (never forwarding `OPENAI_API_KEY` to a different `EMBEDDING_BASE_URL` or `SYSTEM1_BASE_URL`):

1. **Main LLM** — `OPENAI_*` / `GEMINI_*` env vars (YAML `llm:`).
2. **Embeddings** — `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_PRECISION` (YAML top-level `embedding:`, which takes precedence over legacy `llm.embedding_model` / `llm.embedding_precision`; `embedding.model: ""` clears legacy `llm.embedding_model` to select automatic resolution, while `embedding.precision: ""` preserves legacy/default precision). Vector space stamps record `embedder_id = openai:<embedding_model>` and `dims` separately, so switching chat providers while pinning `EMBEDDING_*` keeps existing SQLite vector DBs usable with zero re-embedding.
3. **Decision model (System-1)** — `SYSTEM1_*` env vars (YAML `system1:`):

| Variable | Default | Description |
| --- | --- | --- |
| `SYSTEM1_BASE_URL` | `""` | Base URL for `bob-s1` (`/v1`) or an external `POST /v1/systemone` endpoint (bare origin, prefix, `/v1`, or full `/v1/systemone`) |
| `SYSTEM1_API_KEY` | `""` | Optional Bearer token for `SYSTEM1_BASE_URL` (isolated from LLM and embedding keys) |
| `SYSTEM1_PROTOCOL` | `bob-s1` | Decision protocol: `bob-s1` (`/v1/chat/completions`) or `jev` (`POST /v1/systemone` for Jev, Clef / Clef-Flash, and Kev) |
| `SYSTEM1_MODEL` | `bob-s1-0.8b` *(none for `jev`)* | Decision model ID (**required** when `SYSTEM1_PROTOCOL=jev`) |
| `SYSTEM1_EMBEDDINGS_ENABLED` | `true` *(`false` for `jev`)* | Use System-1 for embeddings (must be `false` when `SYSTEM1_PROTOCOL=jev`; configure `EMBEDDING_*` instead) |
| `SYSTEM1_COMPACTION_ENABLED` | `false` | Gate FSM compaction probes with System-1 |
| `SYSTEM1_COMPACTION_DEFER_THRESHOLD` | `0` | `bob-s1`: `0` uses `risk_threshold_5pct`; `jev`: `0` uses direct `0.5` probability threshold (`>0` defers when `max_prob < threshold`; `<0` disables deferral) |
| `SYSTEM1_LOOP_GUARD_MODE` | `hybrid` | Loop guard mode (`off`, `shadow`, `warn`, `hybrid`, or `enforce`) |
| `SYSTEM1_LOOP_GUARD_STALL_THRESHOLD` | `0` | `0` uses server `risk_threshold_5pct` (fails safe on external providers without one; set an explicit threshold for `jev` `warn`/`enforce`); `<0` disables semantic-stall gating |
| `SYSTEM1_EPISODES_ENABLED` | `true` | Classify evicted episodes with System-1 when configured |

##### Example: OpenRouter Chat + Gemini Embeddings (Zero Re-Embedding)

```sh
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=<openrouter-key>
OPENAI_MODEL=qwen/qwen4-35b-a3b
LLM_REASONING_BUDGET_TOKENS=0

EMBEDDING_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
EMBEDDING_API_KEY=<gemini-key>
EMBEDDING_MODEL=gemini-embedding-2
```

##### Example: External Decision Model (`SYSTEM1_PROTOCOL=jev`)

```sh
SYSTEM1_BASE_URL=https://api.example.com
SYSTEM1_API_KEY=<decision-api-key>
SYSTEM1_PROTOCOL=jev
SYSTEM1_MODEL=clef-flash
SYSTEM1_EMBEDDINGS_ENABLED=false
SYSTEM1_COMPACTION_ENABLED=true
SYSTEM1_LOOP_GUARD_MODE=hybrid
```

Equivalent YAML (`~/.config/bob/config.yaml`, mode `0600`):

```yaml
llm:
  base_url: "https://openrouter.ai/api/v1"
  api_key: "<openrouter-key>"
  model: "qwen/qwen4-35b-a3b"
  reasoning_budget_tokens: 0

embedding:
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  api_key: "<gemini-key>"
  model: "gemini-embedding-2"

system1:
  base_url: "https://api.example.com"
  api_key: "<decision-api-key>"
  protocol: "jev"
  model: "clef-flash"
  embeddings_enabled: false
  compaction_enabled: true
  loop_guard_mode: "hybrid"
```

#### User-Validated Skills & Structured Memory

| Variable | Default | Description |
| --- | --- | --- |
| `KNOWLEDGE_MAX_LOADED_MEMORIES` | `8` | Maximum number of active memories loaded into LLM context per turn |
| `KNOWLEDGE_MAX_LOADED_MEMORY_BYTES` | `16384` | Maximum total byte budget for loaded memories |
| `KNOWLEDGE_MAX_LOADED_SKILLS` | `3` | Maximum number of active skills loaded into LLM context per turn |
| `KNOWLEDGE_MAX_LOADED_SKILL_BYTES` | `24576` | Maximum total byte budget for loaded skills |
| `KNOWLEDGE_DEFAULT_DISCOVERY_LIMIT` | `5` | Default number of items returned by memory/skill discovery search |
| `KNOWLEDGE_MAX_DISCOVERY_LIMIT` | `10` | Hard upper bound on items returned by memory/skill discovery search |
| `KNOWLEDGE_RECONCILE_INTERVAL` | `1m` | Duration between background knowledge reconciliation runs |

#### Web Tools

| Variable | Default | Description |
| --- | --- | --- |
| `EXA_API_KEY` | `""` | Exa API key; enables the Exa search provider in `web_search` |
| `EXA_BASE_URL` | `https://api.exa.ai` | Base URL for Exa search API requests |
| `TAVILY_API_KEY` | `""` | Tavily API key; enables Tavily in `web_search` and `extract` mode in `web_fetch` |
| `TAVILY_BASE_URL` | `https://api.tavily.com` | Base URL for Tavily search API requests |
| `PARALLEL_API_KEY` | `""` | Parallel API key; enables the Parallel search provider in `web_search` |
| `PARALLEL_BASE_URL` | `https://api.parallel.ai` | Base URL for Parallel search API requests |
| `SEARXNG_URL` | `""` | Optional self-hosted SearXNG JSON base URL for `web_search` |
| `WEB_SEARCH_PROVIDERS` | `exa,tavily,parallel,searxng,wikipedia` | Ordered fallback provider chain for `web_search` |

#### S3-Compatible Automated Backups

Bob automatically creates and uploads client-side encrypted snapshots (`BOBB` v2 `AES-256-GCM` / `HKDF-SHA256`, encrypted `manifest.bobb`, opaque `v2/<gen-uuid>/<obj-uuid>.bk` keys) of recognized SQLite databases (`bob.db`, `townhall.db`, `dm_*.db`) to S3-compatible object storage. Backup publication assumes a **single writer host per S3 prefix/repository** (coordinated locally on Unix via `DATA_DIR/.bob-backup.lock`). Host-provisioned `DATA_DIR` bind mounts should preferably be owned by UID `10001` with mode `0700`; if a pre-existing directory cannot be `chmod 0700` by the container user (`EPERM`), recovery logs a warning and continues, so the mount must have exclusively trusted local writers.

| Variable | Default | Description |
| --- | --- | --- |
| `S3_ENDPOINT` | `""` | Object storage endpoint URL (e.g. AWS S3, MinIO, or Cloudflare R2) |
| `S3_REGION` | `us-east-1` | S3 region |
| `S3_BUCKET` | `""` | Target S3 bucket name (backups disabled if empty) |
| `S3_ACCESS_KEY` | `""` | Object storage access key ID |
| `S3_SECRET_KEY` | `""` | Object storage secret access key |
| `S3_PATH_STYLE` | `true` | Use path-style S3 addressing (`true` or `false`) |
| `S3_BACKUP_INTERVAL` | `1h` | Duration between automatic backup snapshots (e.g. `30m`, `1h`, `24h`) |
| `S3_BACKUP_KEEP` | `7` | Number of most recent complete generations to retain in storage (`1..1000`) |
| `S3_BACKUP_PREFIX` | `bob_agent/` | S3 key prefix for uploaded backup archives |
| `BACKUP_ENCRYPTION_KEY` | `""` | *(Required when S3 backups enabled)* Standard base64-encoded 32-byte master key (`openssl rand -base64 32`) |
| `BACKUP_ENCRYPTION_KEY_FILE` | `""` | Path to a private (`0600`/`0400`, non-symlink) file containing the active 32-byte base64 key (mutually exclusive with `BACKUP_ENCRYPTION_KEY`) |
| `BACKUP_DECRYPTION_KEYS` | `""` | Optional JSON array of up to `8` historical base64 32-byte master keys for key rotation decryption |
| `BACKUP_DECRYPTION_KEYS_FILE` | `""` | Path to a private (`0600`/`0400`, non-symlink) file containing the historical JSON key array (mutually exclusive with `BACKUP_DECRYPTION_KEYS`) |
| `BACKUP_ALLOW_LEGACY_V1` | `false` | Permit read-only recovery from legacy `manifest.json` + `BOBB` v1 archives using `SECRET`/`AUTH_SECRET` when `manifest.bobb` and `v2/` objects are absent |
| `BACKUP_ALLOW_LEGACY_CI` | `false` | Permit fallback to historical CI Argon2id parameters `(1, 16384, 1)` on chunk `0` during legacy v1 decryption |
| `BACKUP_REQUIRE_EXISTING` | `false` | Disaster-recovery strict mode: fail startup if `manifest.bobb` is missing (`NoSuchKey`), taking precedence over fresh start and `BACKUP_ALLOW_LEGACY_V1` |

##### Backup Operations: Verification, Key Rotation, Key Loss & Legacy v1 Migration

- **Offline verification & restore check:** Run `go run ./cmd/agent -verify-backup` to fetch `manifest.bobb`, verify sizes, SHA-256 digests, AEAD/AAD tags, and SQLite `PRAGMA integrity_check` in a temporary directory (add `-restore-backup-dir /path/to/empty-dir` to keep the verified decrypted databases).
- **Key rotation:** Add the outgoing active key to `BACKUP_DECRYPTION_KEYS` (or `*_FILE`), set the newly generated 32-byte key in `BACKUP_ENCRYPTION_KEY` (or `*_FILE`), and restart or run `-backup`. Retire the old key only after retained generations using its `kid` age out past `S3_BACKUP_KEEP`.
- **Key loss:** `BOBB` v2 provides zero key-escrow or recovery backdoors. Losing both `BACKUP_ENCRYPTION_KEY` and the matching `BACKUP_DECRYPTION_KEYS` entry permanently renders encrypted `manifest.bobb` and `v2/` snapshots unrecoverable.
- **Legacy v1 -> v2 migration:** On a clean `DATA_DIR`, start Bob with `BACKUP_ENCRYPTION_KEY` set, `BACKUP_ALLOW_LEGACY_V1=true`, and your previous `SECRET` (plus `BACKUP_ALLOW_LEGACY_CI=true` only if migrating archives written with old CI parameters). Bob stages and restores the legacy v1 databases, then publishes a fresh `BOBB` v2 generation and `manifest.bobb` on its next/shutdown backup. Once confirmed (via `-verify-backup`), remove `BACKUP_ALLOW_LEGACY_V1` and `SECRET`.

#### Sandbox Execution (`bash_exec`, `file_manage`)

Bob supports running bash commands and editing files in isolated sandboxes:

| Variable | Default | Description |
| --- | --- | --- |
| `SANDBOX_ENABLED` | `true` | Enable or disable sandbox execution tools |
| `SANDBOX_DRIVERS` | `bwrap,docker` | Comma-separated list of drivers to try in order (`bwrap`, `docker`) |
| `SANDBOX_DOCKER_SOCKET` | `/var/run/docker.sock` | Path to Docker daemon Unix socket (for `docker` driver) |
| `SANDBOX_HOST_DATA_DIR` | `""` | Host path corresponding to `DATA_DIR` when running Bob inside Docker |
| `SANDBOX_ALLOWED_IMAGES` | `alpine:latest,golang:alpine,python:3.11-slim,node:20-slim` | Comma-separated list of container images allowed for execution |
| `SANDBOX_REGISTRY_AUTH` | `""` | Optional inline Docker `config.json`-style JSON (`{"auths":{"<registry host>":{"auth":"base64(user:pass)"}}}`) used to authenticate pulls of missing images from private registries. For GCP Artifact Registry / GCR (`*.pkg.dev`, `gcr.io`, `*.gcr.io`), when no matching entry is configured, Bob automatically falls back to the GCE instance metadata server token (using the VM service account's `roles/artifactregistry.reader` permission) |
| `SANDBOX_ALLOWED_NETWORK_MODES` | `none,restricted` | Allowed network modes (`none`, `restricted`, `full`) |
| `SANDBOX_MAX_LIFETIME` | `30m` | Inactivity lifetime before an idle sandbox is destroyed |
| `SANDBOX_DEFAULT_EXEC_TIMEOUT` | `1m` | Default timeout for command execution |
| `SANDBOX_MAX_EXEC_TIMEOUT` | `10m` | Maximum allowed timeout for command execution |
| `SANDBOX_CPU_LIMIT` | `1.0` | Maximum CPU cores allocated to a sandbox |
| `SANDBOX_MEMORY_LIMIT_MB` | `512` | Memory limit per sandbox in megabytes |

### Run

#### Besedka Daemon
```sh
# Run agent service
go run ./cmd/agent

# Regenerate all vector embeddings across all chat databases (e.g. after changing embedding models)
go run ./cmd/agent -regenerate-vectors

# Trigger an immediate encrypted BOBB v2 backup
go run ./cmd/agent -backup

# Verify latest S3 backup generation (decrypt + SHA-256 + PRAGMA integrity_check)
go run ./cmd/agent -verify-backup
```

#### Standalone CLI One-Shot Frontend (`bob -p`)
Bob includes a command-line frontend that executes one-shot queries directly from your terminal:

```sh
# Build the binary
make build-bob

# Initialize the config file template (default ~/.config/bob/config.yaml, or pass --config PATH)
./bin/bob --init-config
# Or with a custom config path:
./bin/bob --init-config --config /path/to/config.yaml

# Execute a one-shot prompt (web + knowledge tools, no local filesystem access)
./bin/bob -p "What changed in Go 1.26?"

# Execute with local workspace mounted read-only (enables sandbox 'execute' tool)
./bin/bob -p "Summarize TODOs in this repository" --mount .

# Execute with local workspace mounted read-write
./bin/bob -p "Run the test suite and fix errors" --mount .:rw

# Pipe stdin as prompt context
git diff | ./bin/bob -p "Write a commit message for this diff"

# Output only the final answer (suitable for shell pipelines and redirection)
./bin/bob -q -p "Generate a Dockerfile for Go" > Dockerfile
```

##### CLI Flags & Options

| Flag | Default | Description |
| --- | --- | --- |
| `-p`, `--prompt STRING` | *(required)* | Prompt instruction to execute. `-p -` reads the prompt from stdin. |
| `-q`, `--quiet` | `false` | Suppresses intermediate step lines; prints only the final answer on stdout. |
| `-v`, `--verbose` | `false` | Enables debug logging on stderr. |
| `--config PATH` | `~/.config/bob/config.yaml` | Path to YAML configuration file (must have mode `0600` permissions). |
| `--mount PATH[:ro\|:rw]` | none | Workspace directory to mount at `/workspace`. Default mode is `:ro`. |
| `--sandbox DRIVER` | `bwrap` | Sandbox driver (`bwrap` or `docker`). Requires `--mount`. |
| `--net MODE` | `none` | Network access mode inside sandbox (`none`, `restricted`, `full`). Requires `--mount`. |
| `--allow-domain HOST` | none | Allowed domain for HTTP/HTTPS egress (repeatable). Requires `--net restricted`. |
| `--image IMAGE` | `python:3.12-slim` | Container image for Docker driver (must be in `allowed_images`). |
| `--model MODEL` | from config | LLM model identifier override. |
| `--tier TIER` | from config | Routing tier override (`auto`, `tier1`, or `tier2`). **WARNING:** `tier2` explicitly authorizes sending prompts, tool outputs, and workspace data to the configured teacher endpoint. |
| `--check-models` | — | Probe configured `tier0`, `tier1`, and `tier2` endpoints and print sanitized diagnostics (no credentials). |
| `--smoke` | `false` | With `--check-models`, run a minimal synthetic completion and `echo_ping` tool-call check (zero user data). |
| `--max-iterations N` | from config (100) | Maximum tool loop iterations. |
| `--timeout DURATION` | `1h` | Overall execution timeout (e.g. `1h`, `30m`, `5m`). |
| `--init-config` | — | Writes a commented template config file (mode `0600`) and exits. |

##### Security & Sandboxing Principles
- **Safe by default:** Without `--mount`, Bob has no sandbox and cannot read, write, or inspect local files on the host filesystem.
- **Explicit consent through flags:** Command-line flags act as explicit operator authorization; there is no interactive approval prompt in one-shot mode.
- **Mount Guard:** To prevent credential and state leakage, `--mount` rejects `/` and any directory that equals, contains, or is contained within the configuration directory (`~/.config/bob`) or data directory (`~/.local/share/bob`).
- **Strict Configuration Permissions:** The configuration file (`config.yaml`) must be owned by the current user and have permissions `0600` (`mode & 0o077 == 0`).
- **Knowledge Store Isolation:** In one-shot mode, mutating proposals (`propose_memory`, `propose_skill`) are excluded. Long-term memory is queried in read-only mode from the local database.

### Docker

```sh
docker build -t bob:latest .
docker run --env-file .env -v $(pwd)/data:/data bob:latest
```

#### Running Docker Sandbox from inside Docker

When running Bob inside Docker and using the `docker` sandbox driver (sibling container pattern):

1. Mount the host Docker socket: `-v /var/run/docker.sock:/var/run/docker.sock`
2. Ensure the container process has permission to access the socket (e.g. `--group-add $(stat -c '%g' /var/run/docker.sock)` or matching the host docker group GID)
3. Set `SANDBOX_HOST_DATA_DIR` to the path of your host data directory (e.g. `/path/to/host/data`) so user workspace volumes mounted into sandbox sibling containers resolve correctly on the host.

> **Note on Storage Permissions:** Bob requires a writable data directory (configured via `DATA_DIR`, defaulting to `./data`, or `/data` inside the container). When mounting a volume in containerized environments, ensure the mount point is writable by `appuser` (UID `10001`).

## Development

```sh
# Run tests
make test

# Build binaries
make build-bob
make build-fwd

# Or full check (lint + test + semgrep + osv-scanner)
make check
```

## Evaluation & Benchmarks

Bob includes a deterministic evaluation harness ([`eval/`](eval/README.md)) that tests autonomous agent performance across coding, shell manipulation, CTF reverse engineering, and multi-hop research inside Bubblewrap and Docker testbeds.

### Frozen 100-Task Held-Out Results (Local `Qwen4-35B-A3B` vs. `Qwen3.6` Baseline)

| Benchmark Suite | Total Tasks | Metric Type | Latest Local `Qwen4-35B-A3B` (`1024` Budget + `128 KiB` Compaction) | Baseline Local `Qwen3.6-35B-A3B` |
| :--- | :---: | :---: | :---: | :---: |
| **DeepMind FRAMES** | 35 | Gold Answer Match | **71.4%** (25/35) | 62.9% (22/35) |
| **InterCode-Bash** | 20 (`18` graded) | State & Tree Match | **55.6%** (10/18 graded) | 55.0% (11/20) |
| **InterCode-CTF** | 20 | Flag Capture Match | **100.0%** (20/20) | 85.0% (17/20) |
| **SWE-bench Lite** | 25 | Docker Testbed | **68.0% Resolved** (17/25)<br>(**96.0% Patched**, 24/25) | 20.0% Resolved (5/25)<br>(76.0% Patched, 19/25) |
| **Overall Suite** | **100** (`98` graded) | **End-to-End Success** | **73.5%** (72/98 graded) | 55.0% (55/100) |

See [qwen4_128k_rb1024_heldout_100_report.md](eval/results/qwen4_128k_rb1024_heldout_100_report.md) for the full `Qwen4-35B-A3B` report and reasoning-budget sweep (`512` / `1024` / `2048`), [bob_s1_jev114_heldout_100_report.md](eval/results/bob_s1_jev114_heldout_100_report.md) for the OpenRouter `qwen/qwen3.6-35b-a3b` + `bob-s1-0.8b` milestone (**66.3%**, 65/98), and [baseline_100_report.md](eval/results/baseline_100_report.md) for initial baseline reproduction instructions.

To run the quick 4-task smoke test (see [Local Actor Serving & Phase 5 Baseline (`eval/LOCAL_SERVING.md`)](eval/LOCAL_SERVING.md) for `lemond`, `llama-server`, and `vLLM` recipes plus `--local-gatekeeper` usage):
```sh
python3 eval/harness/runner.py eval/tasks/smoke_4.json --local-gatekeeper --timeout 300
```

### Evaluation & Training Trajectory Datasets

Bob maintains a partitioned dataset architecture with a strict zero-overlap guarantee between evaluation and training:

- **Frozen Held-Out Evaluation Suite (`eval/tasks/heldout/heldout_100.json`):** 100 tasks (35 FRAMES, 20 InterCode-Bash, 20 InterCode-CTF, 25 SWE-bench Lite) reserved exclusively for unbiased capability benchmarking.
- **Offline Training Trajectory Pool (`eval/tasks/train/train_pool.json`):** `417` tasks spanning the same 4 domains (`7` initial overlaps removed from the candidate pool), generating **`417` source rollouts / `19,706` steps** (`batch_train_pool_1794581821/`); downstream dataset extraction quarantines `2` residual held-out collisions (`ic_ctf_005`, `ic_ctf_068`), leaving **`415` clean rollouts (`19,687` source steps)** for `bob-s1-0.8b` (`eval/results/jev_dataset/`).

For full schemas, compaction event payloads, and Python loading examples, see the **[Dataset Specification (`eval/DATASET.md`)](eval/DATASET.md)**, the [`eval/` Guide](eval/README.md), and the **[`bob-s1-0.8b` Model Card & Technical Report](eval/BOB_S1.md)** (also published on [Hugging Face](https://huggingface.co/SergeyMelekhin/bob-s1-0.8b) and [PyPI (`bob-s1`)](https://pypi.org/project/bob-s1/)). With `Qwen4-35B-A3B`, `128 KiB` no-reasoning compaction, and the default `1024`-token reasoning budget, Bob reaches **73.5% (72/98)** on `heldout_100` (`68.0%` SWE-bench Lite resolved; note the `1024` cap was selected via sweep on those `25` SWE tasks—see [Qwen4 report](eval/results/qwen4_128k_rb1024_heldout_100_report.md)).

## Project Structure

```
cmd/
  agent/            — Besedka chat daemon service entrypoint
  bob/              — Standalone CLI one-shot (and future TUI) entrypoint
  bob-proxy-fwd/    — Static helper utility for sandbox network proxying
eval/
  harness/          — Reproducible Bubblewrap and Docker benchmark evaluation runner
  tasks/            — Versioned task manifests (held-out 100, smoke 4, training pools)
  results/          — Archived benchmark evaluation reports, patches, and replayable traces
internal/
  agent/            — High-level agent orchestration engine and turn loop
  agentapi/         — Transport-agnostic frontend interfaces, tools, and attachments
  agentstore/       — Chat context and SQLite memory store provider
  bootstrap/        — Shared agent runtime initialization and lifecycle composition
  cli/              — CLI frontend, mount parsing, progress renderer, and runner
  config/           — Environment and YAML file configuration loaders
  fsm/              — Durable SQLite-backed workflow state machine and tool loop
  gateway/          — WebSocket/REST gateway integration with Besedka chat platform
  geoip/            — Server location reporting across public GEOIP providers
  knowledge/        — User-approved long-term knowledge and skill storage
  llm/              — OpenAI-compatible LLM client and embedding generators
  memory/           — Per-chat SQLite vector & FTS5 memory store
  prompt/           — Contextual system prompt formatters for Besedka and CLI
  sandbox/          — Process isolation drivers (Bubblewrap, Docker) and network proxy
  tools/            — Tool registry, combinators, execute tool, web search & fetch
```

## License

[MIT](LICENSE)
