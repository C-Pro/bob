# Implementation Plan: Resilient `web_search` Fallback Chain

## Phase 1: Provider Abstraction, Tavily Cooldowns & Config (`internal/tools/websearch`, `internal/tools/tavily`, `internal/config`, `internal/bootstrap`)
- [x] Task: Create `internal/tools/websearch` with `SearchProvider`, `SearchRequest`, `SearchResponse`, `SearchResult`, normalized metadata (`provider`, `coverage`, `fallback_reason`), overall/per-provider deadline budgeting, and aggregate error classification.
- [x] Task: Update `internal/tools/tavily/client.go` so `432`/`433` fail immediately without retry and `429` preserves `Retry-After`; add mutex-protected cooldown & single recovery probe state in `websearch` (using `errors.As` on `*tavily.APIError`).
- [x] Task: Add `searxng_url` / `SEARXNG_URL`, `web_search_providers` (ordered chain), and Tavily cooldown configuration to `internal/config` and wire the `websearch` service in `internal/bootstrap/runtime.go` and `internal/tools/registry.go` (validating arguments before provider selection while keeping `tavilyClient` for `web_fetch`).

## Phase 2: Wikipedia Action API Adapter (`internal/tools/websearch`)
- [x] Task: Implement the Wikipedia Action API provider (`action=query&list=search`, informative `User-Agent`, serialized/rate-limited requests, snippet markup stripping, `curid` URLs, `coverage: "wikipedia_only"`).
- [x] Task: ~~Implement the DuckDuckGo HTML provider~~ *(Removed after live train-only FRAMES qualification showed 0/91 successes: 56 HTTP 202 challenges, 34 timeouts, 1 transport error; default chain simplified to `tavily -> searxng -> wikipedia`.)*

## Phase 3: Configurable SearXNG JSON Adapter & Observability (`internal/tools/websearch`)
- [x] Task: Implement the optional SearXNG JSON adapter (`GET {base}/search?q=...&format=json&categories=general&language=en`, handling `403`/disabled JSON and malformed payloads cleanly).
- [x] Task: Add structured logging for attempted providers, status classes, elapsed latency, result counts, and cooldown transitions (excluding secrets and raw upstream error bodies).

## Phase 4: Verification & Train-Only FRAMES Qualification (`eval/harness`)
- [x] Task: Add comprehensive unit and `httptest` integration tests (nil Tavily, `432`/`433`/`429` + `Retry-After` + stalled error bodies, concurrent cooldown recovery & intervening extensions, Wikipedia snippet cleanup, SearXNG JSON/encoded prefixes/`403`/`unresponsive_engines`, cancellation, oversized responses, bootstrap wiring) and pass `make check`.
- [x] Task: Qualify the fallback chain on FRAMES tasks from `eval/tasks/train/train_pool.json` and document provider mix, retrieval failures, latency, and accuracy. (10-task train-only run on `Qwen3.6-35B-A3B-MTP-GGUF`, `eval/results/train/batch_frames_train_10_1796088443`, measured prior to `ddg_html` removal and without SearXNG configured: **7/10 (70.0%)** accuracy; **91/91** `web_search` calls succeeded with **0 hard errors** and 7 empty results; provider mix **100% Wikipedia** (`coverage: "wikipedia_only"`) with Tavily hitting 432 `quota_exceeded` on initial per-process calls (20 activations, 71 instant 0ms cooldown skips) and `ddg_html` hitting 56 `challenge_detected` (HTTP 202), 34 `timeout`, and 1 `transport_error`; pre-removal wall-clock latency median 1s, mean 4.01s, p90 9s, max 11s driven by `ddg_html` timeouts. SearXNG JSON was separately verified live against `searxng/searxng:latest` via `./bin/bob -p`, returning `provider: "searxng"`, `coverage: "web"`, 5 results in ~1s.)
