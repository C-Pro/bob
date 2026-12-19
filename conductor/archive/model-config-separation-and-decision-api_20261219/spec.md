# Specification: Model Config Separation & External Decision Model API

## Overview & Motivation

Bob uses three distinct model roles at runtime:

1. **Main LLM (chat, tool loop, synthesis):** Configured via `OPENAI_*` / `GEMINI_*` env vars and YAML `llm:`.
2. **Embedding model (memory/knowledge vector indexing & search):** Currently exposes `EMBEDDING_MODEL` / `EMBEDDING_PRECISION`, but reuses the main LLM's `OpenAIBaseURL` and `OpenAIAPIKey` in `bootstrap.ResolveEmbedder`, `bootstrap.ResolveManagementEmbedder`, and `cmd/agent` `resolveRegenerateEmbedder`.
3. **Decision model (System-1 gating for compaction, loop guard, and episode classification):** Already uses dedicated `SYSTEM1_BASE_URL`, `SYSTEM1_API_KEY`, and `SYSTEM1_MODEL` (YAML `system1:`), but only speaks the self-hosted `bob-s1.decision.v1` protocol wrapped inside `POST /v1/chat/completions`.

Because embeddings share the main LLM endpoint/key, switching chat to another OpenAI-compatible gateway (for example, OpenRouter with `qwen/qwen4-35b-a3b`) breaks `/embeddings` calls for existing Gemini-stamped SQLite databases (`openai:gemini-embedding-2:3072`). Similarly, operators cannot plug external System-1 decision models such as **Jev**, **Clef / Clef-Flash**, or **Kev** into Bob's existing `compaction`, `loop_guard`, and episode-classification hooks without translating protocols.

This track cleanly separates configuration across all three roles and adds a **Jev / System-One HTTP protocol adapter (`POST /v1/systemone`)**, while remaining **100% backwards-compatible** with existing local YAML (`~/.config/bob/config.yaml`), `.env`, and GCP Secret Manager test/prod configurations.

---

## Section 1 — Role 1: Main LLM (`OPENAI_*` / `GEMINI_*`, YAML `llm:`)

No breaking changes:

- Preserve `OPENAI_API_KEY` > `GEMINI_API_KEY`, `OPENAI_MODEL` > `GEMINI_MODEL`, and `OPENAI_BASE_URL` > `GEMINI_BASE_URL` precedence in `internal/config/config.go` (`LoadFromEnv`) and YAML `llm:` mapping in `internal/config/file.go`.
- Preserve `LLM_REASONING_EFFORT` (added in PR #35) and `LLM_REASONING_BUDGET_TOKENS` (`0` explicitly disables Qwen4 `reasoning_budget_tokens: 1024` auto-injection for gateways such as OpenRouter where unknown top-level fields may return HTTP 400).
- Continue passing `cfg.OpenAIAPIKey`, `cfg.OpenAIBaseURL`, and `cfg.OpenAIModel` into the main `*llm.Client`.

---

## Section 2 — Role 2: Independent Embedding Configuration (`EMBEDDING_*`, YAML `embedding:`)

### 2.1 Configuration Surface

- **Environment variables:**
  - `EMBEDDING_BASE_URL` *(new, optional)*: Base URL for the OpenAI-compatible `/embeddings` endpoint (e.g., `https://generativelanguage.googleapis.com/v1beta/openai/`).
  - `EMBEDDING_API_KEY` *(new, optional, redacted via `json:"-"`)*: Bearer API key for `EMBEDDING_BASE_URL`.
  - `EMBEDDING_MODEL` *(existing)*: Embedding model identifier (e.g., `gemini-embedding-2`, `none` to disable, empty to fall back to System-1 embeddings or local `go-embed`).
  - `EMBEDDING_PRECISION` *(existing)*: Local embedding precision setting.
- **YAML config (`internal/config/file.go`):**
  - Add top-level `embedding:` section:
    ```yaml
    embedding:
      base_url: ""
      api_key: ""
      model: ""
      precision: ""
    ```
  - Retain `llm.embedding_model` and `llm.embedding_precision` as backwards-compatible fallbacks whenever the corresponding `embedding.*` field is unset.
  - Precedence rule: `embedding.*` takes precedence over `llm.embedding_*`; document this precedence explicitly in the YAML template and `README.md`.

### 2.2 Backwards-Compatible Resolution & Cross-Origin Secret Isolation

Resolve effective embedding credentials through a single helper on `*config.Config` (e.g., `EffectiveEmbeddingConfig() (baseURL, apiKey string, err error)`):

1. **Neither `EMBEDDING_BASE_URL` nor `EMBEDDING_API_KEY` is set:**
   - Inherit `OpenAIBaseURL` and `OpenAIAPIKey` verbatim (100% backwards-compatible with every existing local, test, and prod config).
2. **`EMBEDDING_BASE_URL` is unset, `EMBEDDING_API_KEY` is set:**
   - Use `OpenAIBaseURL` with `EMBEDDING_API_KEY`.
3. **`EMBEDDING_BASE_URL` is set to the same origin (`scheme://host[:port]`) as `OpenAIBaseURL`:**
   - Use `EMBEDDING_BASE_URL`, inheriting `OpenAIAPIKey` only when `EMBEDDING_API_KEY` is empty.
4. **`EMBEDDING_BASE_URL` is set to a different origin from `OpenAIBaseURL`:**
   - **Never forward `OpenAIAPIKey` across origins** (prevents leaking e.g. an OpenRouter key to another host).
   - If `EMBEDDING_API_KEY` is set, use it.
   - If `EMBEDDING_API_KEY` is empty:
     - For loopback / local hosts (`localhost`, `127.0.0.1`, `::1`), allow unauthenticated requests with an empty bearer key.
     - For non-loopback remote origins, fail validation with a clear error requiring `EMBEDDING_API_KEY` (matching `SleepProposer`'s cross-origin secret isolation design).

### 2.3 Validation

- Validate `EMBEDDING_BASE_URL` (when non-empty) with `validateURL` (`http` or `https` only) in both `Config.Validate` and `Config.ValidateCLI`.
- Validate cross-origin key requirement in both `Config.Validate` and `Config.ValidateCLI` when `EMBEDDING_MODEL` is active (non-empty and not `none`/`disabled`/`off`).
- Never emit `EmbeddingAPIKey` in JSON serialization, logs, or error strings.

### 2.4 Client Construction & Runtime Wiring

- Add `llm.NewEmbeddingClient(cfg *config.Config, httpClient *http.Client, mainClient *llm.Client) (*llm.Client, error)`:
  - When effective embedding base URL and API key match the main LLM client and `mainClient != nil`, reuse `mainClient` directly.
  - Otherwise build a dedicated `*llm.Client` initialized with the effective embedding base URL and API key (leaving `LLMReasoningEffort` and `LLMReasoningBudgetTokens` unset, since `/embeddings` never uses chat reasoning options).
- Wire `llm.NewEmbeddingClient` into all three embedder resolution sites:
  - `bootstrap.ResolveEmbedder` ([`internal/bootstrap/runtime.go`](../../../internal/bootstrap/runtime.go))
  - `bootstrap.ResolveManagementEmbedder` ([`internal/bootstrap/runtime.go`](../../../internal/bootstrap/runtime.go)) — update the missing-credential error message to reference `EMBEDDING_API_KEY` or OpenAI/Gemini credentials.
  - `resolveRegenerateEmbedder` ([`cmd/agent/main.go`](../../../cmd/agent/main.go))
- Downstream packages (`internal/memory`, `internal/knowledge`, `internal/gateway`, `internal/fsm`) only depend on `cortexdb.Embedder` and require no changes.
- **Zero migration impact:** Vector space stamps continue using `openai:<embedding_model>:<dim>` (independent of base URL). Switching chat from Gemini to OpenRouter while pinning `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` to Gemini keeps existing vector databases usable with zero re-embedding.

---

## Section 3 — Role 3: External Decision Model API Support (`SYSTEM1_PROTOCOL=bob-s1|jev`)

### 3.1 Configuration Surface

Preserve all existing `SYSTEM1_*` fields (`SYSTEM1_BASE_URL`, `SYSTEM1_API_KEY`, `SYSTEM1_MODEL`, `SYSTEM1_TIMEOUT`, `SYSTEM1_MAX_SEQ_LEN`, `SYSTEM1_EMBEDDING_DIMS`, `SYSTEM1_EMBEDDINGS_ENABLED`, `SYSTEM1_COMPACTION_*`, `SYSTEM1_LOOP_GUARD_*`, `SYSTEM1_EPISODES_ENABLED`, `SYSTEM1_FALLBACK_ON_ERROR`).

Add one optional field:

- **Env var:** `SYSTEM1_PROTOCOL` (default: `"bob-s1"`; allowed values: `"bob-s1"`, `"jev"`, case-insensitive trimmed).
- **YAML:** `system1.protocol` (same allowed values and default).
- **Secret isolation:** Never fall back from `SYSTEM1_API_KEY` to `OpenAIAPIKey` or `EmbeddingAPIKey`.
- **Capability boundary:** Fail validation when `SYSTEM1_PROTOCOL=jev` and `SYSTEM1_EMBEDDINGS_ENABLED=true`, directing operators to configure `EMBEDDING_*` instead.

### 3.2 URL Normalization

Add `NormalizeSystemOneURLsForProtocol(rawURL, protocol string)`:

- **`bob-s1` (unchanged):** Normalizes to `<origin>[/prefix]/v1` and `<origin>[/prefix]/healthz`.
- **`jev`:** Accepts:
  - Origin or prefix (`https://api.example.com`, `https://openrouter.ai/api`) -> `https://api.example.com/v1/systemone` or `https://openrouter.ai/api/v1/systemone` (preserving explicit `/api/v1` without producing `/v1/v1`).
  - Explicit `/v1` base (`https://api.example.com/v1`) -> `https://api.example.com/v1/systemone`.
  - Full endpoint (`https://api.example.com/v1/systemone`) -> kept verbatim (stripping only trailing slash).
  - Never calls `GET /healthz` for `jev`; `Health()` returns a clear unsupported error when protocol is `jev`.

### 3.3 `POST /v1/systemone` Request Mapping

Compatible with **Jev**, **Clef / Clef-Flash**, **Kev**, and routing gateways implementing the standardized `POST /v1/systemone` decision API:

```json
{
  "model": "<SYSTEM1_MODEL>",
  "state": "<rendered state text or multimodal object/array>",
  "questions": {
    "<decision.ID>": {
      "type": "choice",
      "instructions": "<question text>",
      "criteria": {
        "<option.ID>": "<option description>"
      }
    }
  }
}
```

- Set `Content-Type: application/json`, and `Authorization: Bearer <SYSTEM1_API_KEY>` when `SYSTEM1_API_KEY` is non-empty.
- When `SYSTEM1_PROTOCOL=jev` and `SYSTEM1_MODEL` is empty, fail validation rather than silently defaulting to `"bob-s1-0.8b"`.

#### Built-In Canonical Rubrics (Matching `services/bob_s1/bob_s1/calibration.py` `BUILTIN_QUESTIONS`)

Because `DecideCompaction`, `DecideLoopGuard`, and `DecideOutcomePrefix` only pass `Task` for `bob-s1` (which injects rubrics server-side), the `jev` adapter supplies these exact canonical instructions and option criteria client-side:

| Task | `instructions` | `criteria` |
| --- | --- | --- |
| `compaction` | `"Should the observed task state be compacted now?"` | `skip`: `"Keep raw context; no coherent verified checkpoint yet."`<br>`compact`: `"Summarize a coherent verified checkpoint into task state."` |
| `loop_guard` | `"Is this proposed tool execution stuck in a repeating loop?"` | `none`: `"Allow productive progress or a constructive error."`<br>`intercept`: `"Block repeated calls with unchanged observations."`<br>`force_synthesis`: `"A blocked call is repeated; stop the tool loop."` |
| `outcome_prefix` | `"Does the observed progress suggest eventual task success?"` | `failed`: `"The task will fail its clean terminal evaluation."`<br>`passed`: `"The task will pass its clean terminal evaluation."` |

- `DecideCustom` (used by episode classification in `internal/memory/episode.go`) already supplies `question` and `options`, mapping 1-to-1 to `type: "choice"` (`instructions` + `criteria`).
- **Multimodal images:** If `len(req.Images) > 0`, validate inline data URIs using `IsValidSystemOneImageDataURI` and either encode multimodal `state` cleanly or fail explicitly with a clear error if an image format is unsupported by the target call path. Keep text-only `state` as a plain string (matching `DecideCompaction`, `DecideLoopGuard`, and text episode calls).

### 3.4 Response Parsing, Validation & Mapping

Expected response shape:

```json
{
  "model": "<model>",
  "answers": {
    "<decision.ID>": {
      "type": "choice",
      "choice": "<option_id>",
      "confidence": 0.94,
      "probabilities": {
        "<option_id>": 0.972
      }
    }
  },
  "usage": {
    "input_tokens": 312,
    "output_tokens": 0
  }
}
```

Validation and normalization rules:

- Enforce bounded error body reads (`maxSystemOneErrorBodyBytes = 64 KiB`) and transient retry/backoff parity on HTTP `429` / `5xx` / connection resets.
- Verify `answers` contains an entry for every requested decision ID with `type == "choice"` (or empty if omitted by a compatible gateway — reject mismatched explicit types such as `"noul"` or `"score"`).
- Verify `choice` is non-empty and exists in the requested option set.
- Verify `probabilities` contains every requested option ID, with finite values in `[0, 1]` (reject `NaN`, `Inf`, negative values, or values `> 1.001`).
- Map into existing `DecisionResultEntry` and `DecisionResponse`:
  - `Choice`: `ans.Choice`
  - `Scores`: ordered slice matching request option order with `ID` and `Probability` (`Logit: 0`)
  - `ProbabilityKind`: `"provider_calibrated"`
  - `Calibration.Applied`: `true`
  - `Calibration.Profile`: pointer to `"external:" + model` (or `"jev:" + model`)
  - `PromptTokens`: `resp.Usage.InputTokens`
  - `Latency`: measured round-trip duration

### 3.5 Calibration & FSM Gating Semantics

- **`SYSTEM1_PROTOCOL=bob-s1`:** **Zero behavioral change.** `validateCompactionCalibration` continues enforcing `Calibration.Applied == true`, `ProbabilityKind == "calibrated_affine"`, and `RiskThreshold5Pct != nil` when `configuredThreshold == 0`.
- **`SYSTEM1_PROTOCOL=jev`:**
  - In `internal/fsm/compaction.go` (`validateCompactionCalibration` & `resolveEffectiveDeferThreshold`):
    - Accept `ProbabilityKind == "provider_calibrated"` when `Calibration.Applied == true` (without requiring `bob-s1`'s `RiskThreshold5Pct`).
    - When `SYSTEM1_COMPACTION_DEFER_THRESHOLD == 0` (unset) on `provider_calibrated`, treat compaction as direct thresholded decision (`balancedThreshold = 0.5`, no forced defer band when `compact` is chosen), or use the operator's explicit `SYSTEM1_COMPACTION_DEFER_THRESHOLD` when `> 0` (and disable deferral when `< 0`).
  - In `internal/fsm/loop_guard.go`:
    - `StallProbability()` (`1 - P(none)`) already works directly on mapped `Scores` with no structural changes.
    - When `SYSTEM1_LOOP_GUARD_STALL_THRESHOLD` is unset (`0`), preserve existing fallback/default behavior (`resolveEffectiveLoopStallThreshold`) so `hybrid` / `warn` / `enforce` modes remain predictable for external providers without `bob-s1`'s `Calibration.BalancedThreshold`.
  - In `internal/memory/episode.go`:
    - Works unchanged via `EpisodeClassifier.DecideCustom`.

---

## Section 4 — Non-Goals, Security Invariants & Acceptance Criteria

### Non-Goals

- Adding a separate `COMPACTION_*` LLM endpoint for Stage-2 compaction summarization (can be a small follow-up if needed).
- Supporting non-`choice` (`noul` / `score`) question types in Bob's FSM control plane beyond what `DecideCustom` / built-in tasks need.
- Changing SQLite vector storage format or forcing vector regeneration when switching chat providers.
- Changing `bob-s1` Python sidecar wire protocol or calibration artifacts.

### Security Invariants

- All API keys (`OpenAIAPIKey`, `EmbeddingAPIKey`, `SystemOneAPIKey`) carry `json:"-"` and never appear in logs, error messages, or telemetry payloads.
- Cross-origin requests never leak `OpenAIAPIKey` to a different `EMBEDDING_BASE_URL` or `SYSTEM1_BASE_URL`.
- HTTP error reads remain bounded at `64 KiB` (`maxSystemOneErrorBodyBytes`).
- Invalid `SYSTEM1_PROTOCOL`, malformed `EMBEDDING_BASE_URL`, or cross-origin missing keys fail closed during config validation.

### Acceptance Criteria

1. Existing local YAML, `.env`, test, and prod configs behave identically with zero edits required.
2. OpenRouter chat (`OPENAI_BASE_URL=https://openrouter.ai/api/v1`, `OPENAI_MODEL=qwen/qwen4-35b-a3b`, `LLM_REASONING_BUDGET_TOKENS=0`) runs concurrently with Gemini embeddings (`EMBEDDING_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `EMBEDDING_API_KEY=...`, `EMBEDDING_MODEL=gemini-embedding-2`) against existing Gemini-stamped SQLite DBs without vector regeneration.
3. Setting `EMBEDDING_BASE_URL` to a different remote origin without `EMBEDDING_API_KEY` fails validation rather than forwarding `OPENAI_API_KEY`.
4. Setting `SYSTEM1_PROTOCOL=jev` with a mock `POST /v1/systemone` server drives `compaction`, `loop_guard` (`hybrid`/`warn`/`enforce`), and episode classification end-to-end with telemetry intact.
5. `SYSTEM1_PROTOCOL=bob-s1` preserves all strict `calibrated_affine` calibration checks and `/healthz` behavior.
6. `make check` passes cleanly (`build-fwd`, `lint-go` 0 issues, `test-go` `-race`, `semgrep` 0 findings, `osv-scanner` no issues).
