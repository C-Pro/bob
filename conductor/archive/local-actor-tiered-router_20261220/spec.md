# Specification: Local Open-Weights Actor Backend & Tiered Model Router

## Overview & Motivation

This track implements **Roadmap Phase 5 (Local Open-Weights Actor Backend & Tiered Model Router)** as outlined in [`ROADMAP.md`](../../../ROADMAP.md#L322-L370), building directly on the completed decoupled model-role configuration in [`model-config-separation-and-decision-api_20261219`](../../archive/model-config-separation-and-decision-api_20261219/spec.md).

Bob already supports:
- **Tier 0 (System-1 Control-Plane / Decision Model):** Dedicated `SYSTEM1_*` / YAML `system1:` supporting both `bob-s1` and external `POST /v1/systemone` (`jev`) protocols.
- **Primary LLM (Actor):** `OPENAI_*` / `GEMINI_*` / YAML `llm:` pointing at any OpenAI-compatible server (cloud or local).
- **Embeddings:** Independent `EMBEDDING_*` / YAML `embedding:` configuration with cross-origin secret isolation.
- **Sleep Proposer:** Independent `sleep.proposer_*` reflection model configuration with cross-origin privacy enforcement.

To operate a local open-weights actor (`Qwen4-35B-A3B` sparse MoE or compact dense `<=9B–12B`) safely alongside an optional cloud teacher/fallback, Bob needs:
1. Keyless loopback primary actor support, operator-asserted LoRA adapter provenance, clean OpenAI-compatible transport hygiene, and on-demand serving diagnostics.
2. A privacy-aware three-tier model router (`Tier 0` / `Tier 1` / `Tier 2`) with explicit override precedence, strict mid-turn privacy monotonicity, durable FSM route persistence, and full trajectory telemetry.
3. Contamination-checked local gatekeeper execution in [`eval/harness/runner.py`](../../../eval/harness/runner.py) and recorded serving baseline evidence.

### Scope Boundary (Phase 5 vs. Phase 7)

- **In scope for Phase 5 (Local Open-Weights Actor Backend & Tiered Model Router):**
  - Consuming an operator-managed OpenAI-compatible local server (`lemond`, `llama-server`, `vLLM`).
  - Keyless loopback primary actor configuration and static operator-asserted `llm.adapter_id` provenance.
  - On-demand serving diagnostics (`bob --check-models` and optional `--smoke`).
  - `internal/llm.Router` three-tier dispatch with explicit override precedence and strict privacy gating.
  - Durable FSM route state and monotonic mid-turn privacy sensitivity (FSM Schema v5).
  - Immutable `model_route` trajectory telemetry, materialization across all generations, and export compatibility.
  - CLI `--tier auto|tier1|tier2`, role-aware credential resolution in `eval/harness/runner.py`, and local gatekeeper contamination checks.
  - Operator serving recipes and recorded baseline evidence.
- **Explicitly deferred / out of scope:**
  - Dynamic LoRA hot-reload/unload APIs (`/v1/load_lora_adapter`), PEFT-to-GGUF conversion, checkpoint storage, atomic promotion/rollback, and `SafeMERGE` — reserved for **Roadmap Phase 7 (SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle)** ([`ROADMAP.md`](../../../ROADMAP.md#L449-L487)).
  - Server process management, daemon supervision, or automatic model downloads.
  - A new System-1 complexity classifier (deferred until its contract and offline evaluation exist).
  - Runtime health-probe TTL caching and cooldown state (deferred until health-based dispatch is actually needed).
  - Implicit `sleep.proposer_*` to `teacher.*` inheritance (keep `sleep.proposer_*` independent by default; an explicit `sleep.use_teacher: true` convenience option may be added later as a separate follow-up).
  - Unauthenticated LAN primary actor access (loopback-only keyless support in Phase 5).

---

## Section 1 — Configuration & Backwards Compatibility (`internal/config`)

### 1.1 Model Role & Policy Configuration Surface

Preserve `llm.*` as **Tier 1 (primary actor)** regardless of whether it points to a local or cloud server. Never infer local vs. cloud deployment from URL or model name. Existing single-LLM cloud configurations remain 100% backwards-compatible and unchanged.

| Role | YAML | Environment | Notes |
| --- | --- | --- | --- |
| **Tier 0 (Decision / Control)** | Existing `system1.*` | Existing `SYSTEM1_*` | Unchanged; stays on System-1 protocol |
| **Tier 1 (Primary Actor)** | Existing `llm.*`, new `llm.adapter_id` | Existing `OPENAI_*` / `GEMINI_*`, new `LLM_ADAPTER_ID` | Optional operator-asserted LoRA identifier/version |
| **Tier 2 (Teacher / Fallback)** | New `teacher.base_url`, `teacher.api_key`, `teacher.model`, `teacher.reasoning_effort`, `teacher.reasoning_budget_tokens`, `teacher.request_timeout`, `teacher.first_byte_timeout` | `TEACHER_BASE_URL`, `TEACHER_API_KEY`, `TEACHER_MODEL`, `TEACHER_REASONING_EFFORT`, `TEACHER_REASONING_BUDGET_TOKENS`, `TEACHER_REQUEST_TIMEOUT`, `TEACHER_FIRST_BYTE_TIMEOUT` | `api_key` tagged `json:"-"`; independent timeouts and reasoning settings |
| **Routing Policy** | New `router.mode`, `router.allow_private`, `router.escalate_on_stall` | `ROUTER_MODE`, `ROUTER_ALLOW_PRIVATE`, `ROUTER_ESCALATE_ON_STALL` | Defaults: `mode: off`, `allow_private: false`, `escalate_on_stall: false` |

Valid `router.mode` values (case-insensitive, trimmed): `off` (default), `explicit`, `auto`. A configured `teacher.*` endpoint alone must **never** activate escalation while `router.mode` is `off`.

### 1.2 Keyless Loopback Primary Actor (`Config.PrimaryLLMConfigured()`)

Add `Config.PrimaryLLMConfigured() bool` reusing [`IsLoopbackURL`](../../../internal/config/config.go#L1293-L1318) on `c.primaryLLMBaseURL()`:

- Return `true` when either a primary API key (`OPENAI_API_KEY` / `GEMINI_API_KEY`) is present, **or** `IsLoopbackURL(c.primaryLLMBaseURL())` is true.
- Wire `PrimaryLLMConfigured()` into `Config.Validate(true)`, `Config.ValidateCLI()`, and client construction in [`internal/bootstrap/runtime.go`](../../../internal/bootstrap/runtime.go#L82-L85) (and `ResolveEmbedder` at line 362) while keeping model validation independent so existing missing-model error precedence and `Validate(false)` management-only bootstrap remain unchanged.
- Preserve missing-key errors for the default Google endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`), empty URLs, and all non-loopback remote origins.
- Keep `sleep.proposer_allow_unauthenticated` completely independent: `sleep.NewLLMProposer` continues to reject keyless same-origin clients unless explicitly opted in, and documentation must note both rules side by side.

### 1.3 Teacher Resolution & Secret Isolation (`EffectiveTeacherConfig()`)

Add a shared resolver `(*config.Config).EffectiveTeacherConfig()` validated by both `Config.Validate` and `Config.ValidateCLI`:

- Validate `teacher.base_url` (when non-empty) with `validateURL` (`http`/`https` only, no fragments/userinfo/query leakage).
- Enforce [`SameOrigin`](../../../internal/config/config.go#L1614-L1627) cross-origin credential isolation:
  - Same origin as primary LLM: inherit primary API key only when `teacher.api_key` is empty.
  - Distinct origin from primary LLM: **never** inherit `OPENAI_API_KEY` / `GEMINI_API_KEY`. Require `teacher.api_key`, except when `IsLoopbackURL(teacher.base_url)` allows keyless local requests.
- Construct the teacher `*llm.Client` from an isolated cloned `Config`, clearing inherited `Gemini*` aliases and primary actor reasoning defaults (`LLMReasoningEffort`, `LLMReasoningBudgetTokens`, `LLMReasoningBudgetExplicit`) while honoring explicit `teacher.reasoning_effort` and `teacher.reasoning_budget_tokens` (preserving explicit-`0` semantics to suppress auto-injected Qwen4 budgets on gateways that reject unknown fields).
- Never emit `OpenAIAPIKey`, `EmbeddingAPIKey`, `SystemOneAPIKey`, or `TeacherAPIKey` in JSON serialization, logs, or error strings.

### 1.4 `sleep.proposer_*` Independence

Keep `sleep.proposer_*` completely separate from `teacher.*` and `router.*`. Router privacy authorization (`router.allow_private` or CLI `--tier tier2`) grants **zero** sleep proposer permissions.

---

## Section 2 — Transport Hygiene & Serving Diagnostics (`internal/llm`, `cmd/bob`)

### 2.1 `geminiTransport` Isolation (`internal/llm/client.go`)

Harden [`geminiTransport`](../../../internal/llm/client.go#L107-L382):

- **Remove cross-conversation function-name fallback caching:** Scope observed `thought_signature` cache strictly to tool-call ID (`tcID`) — never fall back to `fnName` (which can leak signatures across concurrent conversations). Never share signature caches across primary and teacher `*llm.Client` instances.
- **Guard synthetic signature injection:** Only inject `"skip_thought_signature_validator"` when Gemini compatibility is active (auto-detected for `generativelanguage.googleapis.com` endpoints or `gemini` model names, or via explicit per-client override). Always replay *observed* signatures captured from that client's responses (preserving existing Gemini proxy tests).
- **Preserve generic behavior independently:** Keep reasoning-content normalization (`thought`/`reasoning` -> `reasoning_content`), `reasoning_effort` injection, Qwen4 `reasoning_budget_tokens` injection, and compaction `WithSkipReasoningBudget` bypass unchanged.
- **Cross-origin redirect protection:** Retain/enforce `SameOrigin` redirect refusal on all authenticated and prompt-bearing requests (including `HTTP 307`/`308` redirects) across both primary and teacher clients and backend probes.

### 2.2 Backend Diagnostics (`internal/llm/probe.go`)

Implement `llm.ProbeBackend` for on-demand diagnostics (never run automatically on the normal daemon/CLI startup path):

- Append `/models` to the normalized configured API base (do **not** hardcode `/v1/models`, which breaks versioned/gateway-specific base paths like `/api/v1` or `/v1beta/openai/`).
- Enforce bounded request timeouts, bounded error body reads, and `SameOrigin` redirect refusal.
- Report distinct, non-conflated status fields:
  - `reachable` (HTTP reachability of the endpoint)
  - `model_listed` (`true` / `false` / `unknown`; treat HTTP `404`/`405`/`501` discovery responses as `unknown`)
  - `tool_call_verified` (only populated when `--smoke` runs)
  - `adapter_verified` (`operator_asserted` for configured `llm.adapter_id` unless independently reported by the server)
- Optional synthetic smoke probe (`--smoke`): executes a minimal non-sensitive completion and a synthetic structured tool-call schema check using zero conversation or workspace data.

### 2.3 CLI Diagnostic Flags (`cmd/bob/main.go`)

Follow `cmd/bob`'s existing standalone flag style (`--sleep`, `--skill`, `--memory`, `--init-config`, `--purge-caches`):

- Add `--check-models` (mutually exclusive with `-p`/`--prompt`, `--sleep`, `--skill`, `--memory`, `--init-config`, `--purge-caches`).
- Add `--smoke` (requires `--check-models`).
- Print sanitized diagnostics per configured role (`tier0`, `tier1`, `tier2` when configured): normalized origin (no userinfo/query/path secrets), configured model, configured `adapter_id`, and probe results. Never print API keys or real prompt/chat data.

---

## Section 3 — `llm.Router`, Override Precedence & Privacy Policy (`internal/llm`, `internal/bootstrap`)

### 3.1 Override Precedence Matrix

| `router.mode` | No override / `--tier auto` | `--tier tier1` | `--tier tier2` |
| --- | --- | --- | --- |
| `off` *(default)* | Primary (`tier1`) | Primary (`tier1`) | Reject (`ErrRouteDenied`) |
| `explicit` | Primary (`tier1`) | Primary (`tier1`) | Teacher (`tier2`) |
| `auto` | Primary + eligible escalation | Primary (pin, no escalation) | Teacher (`tier2`) |

Rules:
- `--tier auto` honors configured `router.mode` and **never** enables escalation when `router.mode != auto`.
- Explicit `--tier tier2` fails visibly (`ErrTeacherUnavailable` or `ErrRouteDenied`) when teacher configuration is missing or disallowed.
- Never infer provider or tier identity from `--model`.

### 3.2 `RoutedClient` Interface & `llm.Router`

Define an explicit, optional routing interface in `internal/llm/router.go`:

```go
type RoutedClient interface {
    CreateRoutedChatCompletion(
        ctx context.Context,
        req openai.ChatCompletionRequest,
        route RouteRequest,
    ) (*openai.ChatCompletionResponse, RouteDecision, error)
}
```

Typed sentinel/structured errors (avoid matching formatted error strings):
- `ErrRouteDenied` (policy mode or privacy gate rejected target tier)
- `ErrTeacherUnavailable` (teacher endpoint/model not configured for target tier)
- `ErrExhaustedRetryableProvider` (transport/provider retries exhausted for eligible retryable failure)

Implementation invariants:
- `llm.Router` holds `primary *llm.Client`, optional `teacher *llm.Client`, primary/teacher metadata (model, `adapter_id`, normalized teacher origin), and policy/privacy evaluator. Do **not** embed `*llm.Client` (promoted methods can silently bypass routing).
- Execute **one logical provider dispatch per invocation** so callers (FSM / agent) persist escalation state before issuing the next dispatch; transport retries remain inside `*llm.Client`.
- Rewrite `req.Model` explicitly to the target tier's model before dispatch (because [`internal/fsm/tool_loop.go`](../../../internal/fsm/tool_loop.go#L340-L344) populates `req.Model`, and `Client.CreateChatCompletion` only defaults when empty).
- Return a populated `RouteDecision` on **every** outcome — success, provider failure, or policy/privacy denial.
- Implement `fsm.LLMClient` and `agent.LLMClient` compatibility methods on `Router`, defaulting legacy unrouted calls strictly to primary-only.
- Provide a routed volatile tool-loop helper (`GenerateRoutedChatResponseWithToolLoop`) so `agent.Engine`'s volatile path routes every iteration explicitly rather than calling `Client.GenerateChatResponseWithToolLoop`'s internal receiver.

### 3.3 Bootstrap Wiring (`internal/bootstrap/runtime.go`)

- Retain `Runtime.LLMClient *llm.Client` for embeddings and existing consumers.
- Add `Runtime.LLMRouter *llm.Router` constructed in `bootstrap.New`.
- Inject `LLMRouter` into `fsm.NewEngine` and `agent.NewEngine`, leaving embedding clients and `sleep.NewLLMProposer` completely isolated.

---

## Section 4 — Durable FSM State, Privacy Monotonicity & Bounded Escalation (`internal/fsm`, `internal/agent`, `internal/agentapi`)

### 4.1 Typed Routing Intent (`internal/agentapi`)

Add typed routing intent fields on `agentapi.RunDescriptor` (in [`internal/agentapi/session.go`](../../../internal/agentapi/session.go) / [`internal/agentapi/turn.go`](../../../internal/agentapi/turn.go)):
- `RequestedTier` (`""` | `"auto"` | `"tier1"` | `"tier2"`)
- `CLIExplicitTier2` (`bool`, set **only** by trusted CLI flag parsing — never read from chat text, tool arguments, model-generated metadata, or untrusted frontend metadata)

### 4.2 FSM Schema v5 Persistence (`internal/fsm`)

Bump `SchemaVersion` to `5` in [`internal/fsm/schema.go`](../../../internal/fsm/schema.go) with additive, idempotent column migrations on `fsm_runs` (updating fresh DDL, column detection, all `CreateRun`/`UpdateRun`/`scanRun` paths in [`internal/fsm/store.go`](../../../internal/fsm/store.go), and migration fixtures including partially upgraded DBs):

- `requested_tier TEXT NOT NULL DEFAULT ''`
- `active_tier TEXT NOT NULL DEFAULT ''`
- `escalation_count INTEGER NOT NULL DEFAULT 0`
- `escalation_reason TEXT NOT NULL DEFAULT ''`
- `privacy_sensitivity TEXT NOT NULL DEFAULT 'unknown'`
- `authorized_teacher_origin TEXT NOT NULL DEFAULT ''`

Recovery invariants:
- Legacy or missing `privacy_sensitivity` **must** deserialize as `'unknown'`, never `'public'`.
- Recovered legacy runs lacking routing metadata remain strictly primary-only even if current config enables `router.mode=auto`.
- Explicit CLI private-data authorization is bound to `authorized_teacher_origin`; on crash recovery, if the configured teacher origin differs (or is empty), fail closed and refuse teacher dispatch until freshly authorized.

### 4.3 Privacy Policy & Mid-Turn Monotonicity

[`internal/cli/runner.go`](../../../internal/cli/runner.go#L231-L248) keeps `FrontendID: "cli"` and `IsDM: true`. Preserve both; distinguish trusted CLI invocation from Besedka DMs strictly via `FrontendID`, never by weakening `IsDM`.

| Scenario | Tier 2 Eligibility |
| --- | --- |
| Public Townhall, verified public context | Eligible under configured `router.mode` |
| Besedka DM or `private` / `internal` / `unknown` context | Denied unless `router.allow_private: true` |
| CLI / eval automatic escalation | Private by default (`IsDM: true`); requires `router.allow_private: true` |
| CLI `--tier tier2` | Explicit per-run trusted local operator authorization (bound to `authorized_teacher_origin`), including subsequent workspace/tool results |
| Unknown frontend or missing provenance | Deny automatic escalation |
| CLI `--tier tier1` | Pin primary; prohibit escalation |

Monotonic sensitivity rules:
- Sensitivity only moves upward (`public` → `private`; `unknown` fails closed like `private` for automatic escalation).
- Promote to `private` **atomically** with tool-result/context persistence whenever private memory, DM skills, attachments, workspace/sandbox tool outputs, or unclassified tool results enter the run.
- Preserve sensitivity across compaction and crash recovery.
- Recheck privacy before **every** Tier 2 dispatch, including repair retries and synthesis. If permission becomes insufficient mid-turn, block cloud transmission and resume locally on primary when feasible.
- `ExportApproved` remains strictly independent and never authorizes teacher transmission.
- `ErrRouteDenied` in [`internal/agent/engine.go`](../../../internal/agent/engine.go#L365-L429) must **never** fall through to generic volatile replay; preserve `escalation_count` and authorization boundaries across any allowed FSM-to-volatile fallback.

### 4.4 Bounded Automatic Escalation

When `router.mode=auto` and the run is not pinned to `tier1`:
- Allow **at most 1 escalation per run** (`escalation_count <= 1`).
- Persist the escalated `active_tier`, `escalation_count`, and `escalation_reason` **before** issuing the teacher dispatch.
- Keep escalation sticky for remaining eligible actor and synthesis calls (subject to mid-turn privacy revalidation).
- Keep compaction pinned to primary by default. *(Note: when a legacy primary `llm.*` is itself a cloud provider, compaction continues to run on that configured primary provider; tier labels do not promise universal local-only execution unless primary itself is local.)*

**Eligible triggers:**
1. Exhausted retryable Tier 1 provider failures: HTTP `429`, HTTP `5xx`, transport/network errors, and per-request timeout while overall run context still has remaining deadline budget.
2. Repeated empty, zero-choice, or malformed tool-call assistant outputs after the existing single repair attempt in [`internal/fsm/tool_loop.go`](../../../internal/fsm/tool_loop.go#L438-L473). Explicitly distinguish zero-choice errors returned by `Client.CreateChatCompletion` (which currently errors directly on `len(resp.Choices) == 0`), empty assistant messages, malformed tool calls, and explicit refusals.
3. Optional confirmed loop-guard stall before terminal failure when `router.escalate_on_stall: true` (changes the next actor model without unblocking prohibited tool invocations or resetting iteration limits).

**Non-eligible (never escalate):**
- Caller cancellation (`context.Canceled`) or overall run deadline expiration (`ctx.Err() != nil`).
- Non-`429` HTTP `4xx` errors (auth, permission, malformed request).
- Explicit model safety refusals.
- Exhausted iteration budget.

---

## Section 5 — Trajectory Routing Telemetry & Materialization (`internal/trajectory`)

Land routing telemetry **before** enabling FSM automatic escalation so automatic routing can never run without auditability.

### 5.1 Immutable `model_route` Event & `LLMResponsePayload`

Add `model_route` event type and `ModelRoutePayload`:

```go
type ModelRoutePayload struct {
    DispatchSeq  int    `json:"dispatch_seq"`
    Phase        string `json:"phase"`
    Attempt      int    `json:"attempt"`
    FromTier     string `json:"from_tier,omitempty"`
    TargetTier   string `json:"target_tier"`
    SelectedTier string `json:"selected_tier,omitempty"`
    Model        string `json:"model,omitempty"`
    AdapterID    string `json:"adapter_id,omitempty"`
    Reason       string `json:"reason"`
    Outcome      string `json:"outcome"`
    ErrorClass   string `json:"error_class,omitempty"`
    LatencyMS    int64  `json:"latency_ms,omitempty"`
}
```

- Populate `Event.Attempt` accurately and include phase, attempt, and monotonic per-run `dispatch_seq` in deterministic `step_id` so retries and phase transitions never collide with `uq_trajectory_events`.
- Order `routing_history` by `dispatch_seq` (not timestamp or per-phase attempt alone, which can restart across phases).
- Distinguish **attempted teacher transmission** (including failed requests, which may already have transmitted prompt data) from **blocked escalation** (never sent).
- Extend `LLMResponsePayload` with `tier`, `model`, and `adapter_id` (`omitempty`).
- Never store API keys, URLs, raw provider error bodies, or extra prompt content in routing telemetry.

### 5.2 Materialized `Trajectory` Fields & Export

Extend `Trajectory` in [`internal/trajectory/models.go`](../../../internal/trajectory/models.go) with (`omitempty`):
- `initial_tier`
- `final_tier`
- `final_model`
- `final_adapter_id`
- `escalation_count`
- `escalation_reason`
- `escalation_blocked`
- `routing_history` (`[]ModelRoutePayload`)

Materialization rules:
- Preserve existing `Trajectory.Model` as the originally requested model.
- Derive `final_tier`, `final_model`, and `final_adapter_id` strictly from successful actor responses in the terminal generation (never from blocked attempts).
- Retain `routing_history` across **all** generations for contamination auditing (e.g., an earlier failed Tier 2 attempt still appears even if a volatile fallback completes on Tier 1).
- Absent fields on historical trajectories mean `unknown`.
- Update `ReconcileTerminalRuns`, `BuildTrajectoryProjection`, `trajectoriesSubstantivelyEqual`, feedback/revision preservation, and verify [`internal/trajectory/exporter.go`](../../../internal/trajectory/exporter.go) round-trips the new fields cleanly.

---

## Section 6 — CLI `--tier`, Eval Harness Hardening & Baseline Evidence

### 6.1 CLI `--tier` (`cmd/bob`, `internal/cli`)

- Add `--tier auto|tier1|tier2` to `cmd/bob` (default empty / `"auto"` honoring config `router.mode`).
- Document prominently in `--tier` help text that `--tier tier2` explicitly authorizes sending CLI prompt contents and subsequent tool/workspace outputs to the configured Tier 2 teacher endpoint.
- `--tier tier1` pins primary and prohibits escalation.

### 6.2 Eval Harness Hardening (`eval/harness/runner.py`)

- Replace role-unaware YAML scanning (first `api_key:` line) and `"dummy-key"` fallback in [`resolve_llm_config`](../../../eval/harness/runner.py#L1055-L1100) with role-aware credential resolution:
  - Allow genuinely keyless loopback primary actors without injecting `"dummy-key"`.
  - Never reuse an arbitrary YAML `api_key:` (e.g. `teacher.api_key` or `embedding.api_key`) for a different origin.
- Update temporary YAML generation ([`eval/harness/runner.py`](../../../eval/harness/runner.py#L1239-L1292), [`line 1570`](../../../eval/harness/runner.py#L1570)) to propagate `teacher.*` and `router.*` explicitly when requested.
- Add `--tier tier1|tier2|auto` forwarding to `bob`, defaulting/pinning `tier1` for local actor gatekeeper runs.
- Record requested tier, effective tier(s), model, and `adapter_id` in rollout metadata.
- For local gatekeeper runs: require a pinned primary serving profile and verified route telemetry; treat missing telemetry as unverifiable; fail/flag **any** Tier 2 dispatch (including unsuccessful requests) across **any** generation.

### 6.3 Serving Documentation & Baseline Evidence

Document reproducible operator serving profiles (`lemond`, `llama-server`, `vLLM`) including preloaded LoRA startup (`--lora` + `llm.adapter_id`) and capture concrete baseline evidence without inventing numerical targets ahead of measurement:
- Pinned model identifier, quantization, and `adapter_id` (or `base`)
- Serving runtime version and command flags
- Hardware (CPU/GPU/RAM/VRAM)
- Representative context size, prompt/decode latency, and peak memory
- Phase 3 deterministic CLI gatekeeper result (e.g., `eval/tasks/smoke_4.json` pinned to `tier1` with route telemetry verified)

Refresh the stale `Immediate Next Steps` section in [`ROADMAP.md`](../../../ROADMAP.md#L564-L574) and update [`README.md`](../../../README.md).

---

## Security Invariants

1. Cross-origin requests never inherit `OPENAI_API_KEY` / `GEMINI_API_KEY` for `teacher.*` or follow cross-origin HTTP redirects (`307`/`308`).
2. `geminiTransport` never leaks observed `thought_signature` values across tool calls, conversations, or providers.
3. Missing/legacy privacy metadata deserializes as `'unknown'` and fails closed against automatic Tier 2 escalation.
4. Untrusted chat text, tool arguments, model output, `ExportApproved`, and `sleep.proposer_allow_cross_origin_private` never grant Tier 2 private-data authorization.
5. Explicit CLI private authorization is bound to `authorized_teacher_origin` and fails closed on recovery if the teacher origin changes.
6. Routing telemetry never records API keys, full URLs, raw provider error bodies, or prompt text.

---

## Acceptance Criteria

1. Keyless loopback primary actor (`http://127.0.0.1:<port>/v1`, `localhost`, `[::1]`) passes validation and executes completions with no unintended `Authorization` header, while default Google and remote origins still require keys and `sleep.proposer_allow_unauthenticated` remains independent.
2. `bob --check-models` and `--check-models --smoke` work cleanly against versioned/non-`/v1` endpoints, treat `404`/`405`/`501` discovery as `unknown`, distinguish `operator_asserted` adapters, and emit zero secrets.
3. `llm.Router` enforces the full override precedence matrix, rewrites `req.Model` on teacher dispatch, isolates teacher client settings (including explicit-`0` reasoning budgets), and prevents `ErrRouteDenied` from replaying through volatile fallback.
4. Trajectory telemetry records ordered `model_route` events across all generations, preserves `Trajectory.Model` and feedback revisions, distinguishes attempted vs. blocked teacher dispatches, and exports cleanly via `.jsonl.zst`.
5. FSM Schema v5 migrates cleanly from v4 and partial schemas, keeps legacy runs primary-only with `unknown` privacy, promotes sensitivity atomically with tool results, blocks mid-turn private teacher calls, and escalates at most once per run without duplicate tool execution.
6. `eval/harness/runner.py` resolves credentials role-aware, pins local gatekeeper runs to `tier1`, rejects unexpected Tier 2 dispatches or missing telemetry, and records baseline serving metadata.
7. `make check` passes cleanly (`build-fwd`, `lint-go` 0 issues, `test-go -race`, `semgrep` 0 findings, `osv-scanner` no issues) at each completed implementation step.
