# Specification: Resilient `web_search` Fallback Chain (Tavily -> SearXNG -> Wikipedia)

## 1. Objective

Prevent `web_search` from hard-failing when Tavily is out of credits (`HTTP 432` plan usage limit / `HTTP 433` pay-as-you-go limit), rate-limited (`HTTP 429`), temporarily unavailable, or unconfigured (`tavily_api_key` empty), by introducing a configurable, ordered anonymous fallback chain in `internal/tools/websearch` wired into `internal/tools/registry.go`.

## 2. Provider Fallback Chain & Candidate Contracts

Execute providers in a configurable ordered chain (default: `tavily -> searxng -> wikipedia`), skipping unconfigured providers:

1. **Tavily (Primary, when API key configured):**
   - Preserve `internal/tools/tavily` for both primary `web_search` and `web_fetch` extract mode.
   - Use typed error inspection (`errors.As` on `*tavily.APIError`) rather than substring matching:
     - **`HTTP 432` / `433` (quota/credit exhaustion):** Fall back immediately without retrying, and suspend Tavily for a configurable long cooldown followed by a single recovery probe.
     - **`HTTP 429` (rate limit):** Preserve `Retry-After` in typed errors, apply a configurable short jittered cooldown, and fall back immediately when downstream alternatives exist (using single-attempt execution in `websearch` rather than internal 4-attempt burst retries).
2. **SearXNG (Optional Configured Instance, `searxng_url` / `SEARXNG_URL`):**
   - Query `GET {base}/search?q=...&format=json&categories=general&language=en` (requires `search.formats` JSON enabled on the target instance).
   - Best general-search fallback for unattended benchmarks and self-hosted deployments. Never hardcode a rotating pool of public SearXNG instances; only use an explicitly configured URL.
3. **Wikipedia Action API (Final Encyclopedia/Entity Fallback):**
   - Query `GET https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=...&srnamespace=0&srlimit=5&format=json&formatversion=2`, strip snippet highlight markup, and resolve canonical URLs (`https://en.wikipedia.org/?curid={pageid}`).
   - Send an informative `User-Agent`, serialize/rate-limit anonymous requests across concurrent chats, and label responses with `coverage: "wikipedia_only"`.

*(Note: DuckDuckGo HTML was tested during live train-only FRAMES qualification and removed after returning 0/91 successes—56 HTTP 202 anti-bot challenges, 34 timeouts, and 1 transport error. DuckDuckGo Instant Answer is also excluded because it is undocumented for general web search and returns entity disambiguation only.)*

## 3. Orchestration, Normalization & Observability

- **Service Boundary (`internal/tools/websearch`):**
  - Define `SearchProvider` (`Search(context.Context, SearchRequest) (*SearchResponse, error)`), `SearchRequest`, and `SearchResponse`.
  - Keep provider adapters, fallback orchestration, per-provider deadlines, response-body byte caps, and mutex-protected cooldown state inside `internal/tools/websearch`.
  - Keep `internal/tools/registry.go` responsible for argument validation (validate/trim `query`, validate `search_depth`, and normalize `max_results` with non-positive values defaulting to `5` and values `> 20` clamped to `20` before selecting providers) and JSON formatting.
- **Fallback Trigger Semantics:**
  - Advance on unconfigured provider, quota/rate error, backend timeout, `5xx`, malformed upstream response, or detected challenge.
  - Return immediately on caller context cancellation or invalid arguments.
  - Distinguish "no matches" from "search unavailable"; if every provider fails, return an explicitly classified aggregate error without letting `errors.As` pick an arbitrary nested error for retryability.
- **Normalized Output:**
  - Preserve existing fields (`query`, `answer`, `results`, `instruction`) and add `provider`, `coverage` (`"web"` or `"wikipedia_only"`), and `fallback_reason` (when a fallback occurred). Leave `answer` empty when unavailable; never fabricate answers or confidence scores.
- **Telemetry & Safety:**
  - Record attempted providers, status class, elapsed time, result count, and cooldown decisions in logs without exposing API keys or raw upstream error bodies in model-facing metadata.

## 4. Verification & Benchmark Qualification

- Unit and `httptest` integration tests covering: nil/unconfigured Tavily, wrapped `432`/`433`/`429` (`Retry-After`, stalled error body), concurrent cooldown recovery and intervening extensions, Wikipedia HTML-snippet stripping and `curid` URLs, SearXNG JSON parsing/encoded path prefixes/`403`/`unresponsive_engines` handling, oversized/malformed responses, and context cancellation.
- Repository gate: `make check` (`golangci-lint`, `go test -race ./...`, `semgrep`, `osv-scanner`) passes with 0 issues.
- **Train-Only FRAMES Qualification:** Qualify the fallback chain on FRAMES tasks from `eval/tasks/train/train_pool.json` first (recording provider mix, retrieval failures, latency, and accuracy), and note any retrieval condition differences vs. the Tavily baseline before running held-out evaluations.
