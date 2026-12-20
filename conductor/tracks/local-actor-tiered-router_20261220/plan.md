# Implementation Plan: Local Open-Weights Actor Backend & Tiered Model Router

Tracks **Roadmap Phase 5 (Local Open-Weights Actor Backend & Tiered Model Router)** per [spec.md](./spec.md) and [`ROADMAP.md`](../../../ROADMAP.md#L322-L370).

> **Sequencing note:** Step 4 (`trajectory-routing-telemetry`) intentionally lands **before** Step 5 (`fsm-durable-routing-and-escalation`) so automatic routing can never be enabled without immutable `model_route` auditability and materialization.

---

## Step 1 (`config-and-transport-hygiene`): Keyless Loopback Primary, Teacher/Router Config & Transport Hygiene
- [x] Add `Config.PrimaryLLMConfigured()` reusing `IsLoopbackURL(c.primaryLLMBaseURL())` without changing existing missing-model precedence or `Validate(false)` management-only bootstrap
  - [x] Wire into `Config.Validate(true)`, `Config.ValidateCLI()`, and `bootstrap.New` / `ResolveEmbedder` (`internal/config/config.go`, `internal/bootstrap/runtime.go`)
  - [x] Keep `sleep.proposer_allow_unauthenticated` independent and document both rules
- [x] Add `llm.adapter_id` (`LLM_ADAPTER_ID`), `teacher.*` (`TEACHER_*`, `api_key` with `json:"-"`), and `router.*` (`ROUTER_MODE=off|explicit|auto` default `off`, `ROUTER_ALLOW_PRIVATE` default `false`, `ROUTER_ESCALATE_ON_STALL` default `false`) in `internal/config/config.go` and `internal/config/file.go`
  - [x] Implement `EffectiveTeacherConfig()` with `SameOrigin` cross-origin secret isolation and loopback unauthenticated allowance; validate in both `Validate` and `ValidateCLI`
  - [x] Build isolated teacher client config clearing inherited `Gemini*` aliases and actor reasoning defaults while preserving explicit-`0` `teacher.reasoning_budget_tokens` and independent timeouts
- [x] Harden `geminiTransport` in `internal/llm/client.go`
  - [x] Scope observed `thought_signature` cache strictly by tool-call ID (remove function-name fallback) and isolate caches per client instance
  - [x] Guard synthetic `"skip_thought_signature_validator"` injection behind Gemini compatibility detection/override while preserving generic reasoning normalization, reasoning effort, Qwen4 budget injection, and compaction bypass
  - [x] Confirm `SameOrigin` redirect refusal applies to authenticated and prompt-bearing requests (`HTTP 307`/`308`)
- [x] Write unit tests (`internal/config/config_test.go`, `internal/config/file_test.go`, `internal/llm/client_test.go`, `internal/bootstrap/runtime_test.go`) covering IPv4/IPv6/`localhost` loopback, remote rejection, cross-origin teacher secret isolation, explicit-`0` teacher budget, keyless `bootstrap.New`, and `geminiTransport` isolation
- [x] Run `make check`

## Step 2 (`serving-diagnostics`): Backend Probing & CLI Model Diagnostics
- [x] Implement `internal/llm/probe.go` (`ProbeBackend`)
  - [x] Append `/models` to the normalized configured API base (no hardcoded `/v1/models`), with bounded timeouts, bounded error reads, and `SameOrigin` redirect refusal
  - [x] Report distinct `reachable`, `model_listed` (`404`/`405`/`501` -> `unknown`), `tool_call_verified`, and `adapter_verified` (`operator_asserted` unless server-reported)
  - [x] Add optional synthetic `--smoke` check (minimal completion + structured tool-call schema check, zero user data)
- [x] Add `--check-models` and `--smoke` flags to `cmd/bob/main.go`
  - [x] Enforce mutual exclusion with `-p`/`--prompt`, `--sleep`, `--skill`, `--memory`, `--init-config`, `--purge-caches`; require `--check-models` for `--smoke`
  - [x] Print sanitized role, normalized origin, model, `adapter_id`, and probe results with zero credentials
- [x] Write unit tests (`internal/llm/probe_test.go`, `cmd/bob/` tests) covering versioned base URLs, `404`/`501` discovery, cross-origin redirect refusal, synthetic smoke pass/fail, and flag mutual exclusion
- [x] Run `make check`

## Step 3 (`llm-router-and-privacy-gate`): `llm.Router`, Override Precedence & Privacy Evaluator
- [x] Implement `internal/llm/router.go`
  - [x] Define `RoutedClient` (`CreateRoutedChatCompletion(ctx, req, RouteRequest) (*openai.ChatCompletionResponse, RouteDecision, error)`) and typed errors (`ErrRouteDenied`, `ErrTeacherUnavailable`, `ErrExhaustedRetryableProvider`)
  - [x] Wrap `primary *llm.Client` and optional `teacher *llm.Client` without embedding `*llm.Client`; perform one logical dispatch per call, rewrite `req.Model` on teacher dispatch, and always return populated `RouteDecision`
  - [x] Implement the exact override precedence matrix (`off` / `explicit` / `auto` × no override/`auto` / `tier1` / `tier2`) and privacy evaluator
  - [x] Implement `fsm.LLMClient` and `agent.LLMClient` compatibility methods (defaulting legacy unrouted calls to primary-only) plus `GenerateRoutedChatResponseWithToolLoop` for `agent.Engine` volatile loops
- [x] Wire `Runtime.LLMRouter *llm.Router` alongside `Runtime.LLMClient *llm.Client` in `internal/bootstrap/runtime.go`, injecting the router into `fsm.NewEngine` and `agent.NewEngine` while leaving embeddings and `sleep.NewLLMProposer` isolated
- [x] Write unit tests (`internal/llm/router_test.go`, `internal/bootstrap/runtime_test.go`) covering the full precedence matrix, privacy allow/deny cases, `req.Model` rewriting, typed errors, unrouted primary-only fallback, and routed volatile tool loops
- [x] Run `make check`

## Step 4 (`trajectory-routing-telemetry`): Immutable `model_route` Events & Materialization
- [x] Extend `internal/trajectory/models.go` and `internal/trajectory/recorder.go`
  - [x] Add `ModelRoutePayload` (`dispatch_seq`, `phase`, `attempt`, `from_tier`, `target_tier`, `selected_tier`, `model`, `adapter_id`, `reason`, `outcome`, `error_class`, `latency_ms`) and `MakeModelRouteEvent` with collision-free deterministic `step_id`
  - [x] Extend `LLMResponsePayload` with `tier`, `model`, `adapter_id` (`omitempty`)
  - [x] Extend `Trajectory` with `initial_tier`, `final_tier`, `final_model`, `final_adapter_id`, `escalation_count`, `escalation_reason`, `escalation_blocked`, `routing_history` (`omitempty`)
- [x] Update `internal/trajectory/store.go` (and `exporter.go` verification)
  - [x] Update `ReconcileTerminalRuns` and `BuildTrajectoryProjection` to order `routing_history` by `dispatch_seq` across **all** generations, keep `Trajectory.Model` as originally requested model, and derive `final_*` strictly from successful terminal-generation actor responses
  - [x] Update `trajectoriesSubstantivelyEqual` and verify feedback/revision updates preserve routing fields
  - [x] Confirm `.jsonl.zst` export preserves new fields without leaking secrets, URLs, raw errors, or prompt text
- [x] Write unit tests (`internal/trajectory/`) covering multi-generation escalation + blocked attempts, `dispatch_seq` ordering across phases, feedback revision preservation, and export round-trip
- [x] Run `make check`

## Step 5 (`fsm-durable-routing-and-escalation`): FSM Schema v5, Privacy Monotonicity & Bounded Escalation
- [ ] Add typed routing intent fields (`RequestedTier`, `CLIExplicitTier2`) on `agentapi.RunDescriptor` (`internal/agentapi/session.go`, `internal/agentapi/turn.go`) — never read from untrusted chat/tool/model metadata
- [ ] Bump FSM `SchemaVersion` to `5` in `internal/fsm/schema.go` with idempotent migrations on `fsm_runs`: `requested_tier`, `active_tier`, `escalation_count`, `escalation_reason`, `privacy_sensitivity` (default `'unknown'`), `authorized_teacher_origin`
  - [ ] Update fresh DDL, column detection, all `CreateRun`/`UpdateRun`/`scanRun` paths in `internal/fsm/store.go`, and migration fixtures (including partially upgraded DBs)
- [ ] Implement monotonic mid-turn privacy sensitivity & fail-closed recovery in `internal/fsm` and `internal/agent`
  - [ ] Promote to `private` atomically with tool-result/context persistence for private memories, DM skills, attachments, workspace/sandbox outputs, or unclassified tool outputs
  - [ ] Preserve sensitivity across compaction & recovery; deserialize legacy missing metadata as `'unknown'`; keep legacy recovered runs primary-only; fail closed on recovery if `authorized_teacher_origin` changed
  - [ ] Recheck privacy before every Tier 2 dispatch (including repair retries and synthesis), blocking cloud transmission and resuming locally when feasible
  - [ ] Block `ErrRouteDenied` from falling back into generic volatile replay in `internal/agent/engine.go`, preserving `escalation_count` and authorization boundaries
- [ ] Implement bounded single automatic escalation (`router.mode=auto`, max `1` per run, sticky across eligible actor/synthesis calls, compaction pinned to primary)
  - [ ] Persist escalated state before dispatch
  - [ ] Trigger on: (1) exhausted retryable Tier 1 failures (HTTP `429`, `5xx`, transport errors, per-request timeout with remaining deadline), (2) repeated empty/zero-choice/malformed tool-call output after repair attempt (`internal/fsm/tool_loop.go:438-473`, handling `Client.CreateChatCompletion`'s zero-choice error), (3) optional confirmed loop-guard stall when `router.escalate_on_stall=true` (without unblocking prohibited calls or resetting iteration limits)
  - [ ] Never escalate `context.Canceled`/overall deadline, non-`429` `4xx`, explicit refusals, or exhausted iteration limits
  - [ ] Emit immutable `model_route` events and tier-annotated `llm_response` events on every actor, synthesis, and volatile dispatch
- [ ] Write integration tests (`internal/fsm/`, `internal/agent/`) covering Schema v4→v5 + partial migration, legacy `'unknown'` recovery, changed-origin fail-closed recovery, atomic mid-turn private tool promotion, single-escalation stickiness without duplicate tool execution, and `429` vs `401` vs refusal classification
- [ ] Run `make check`

## Step 6 (`cli-eval-harness-and-docs`): CLI `--tier`, Eval Harness Hardening, Baseline Evidence & Docs
- [ ] Add `--tier auto|tier1|tier2` to `cmd/bob/main.go` and thread into `internal/cli/runner.go` with prominent privacy warning in `--tier` help text for `tier2`
- [ ] Harden `eval/harness/runner.py`
  - [ ] Replace role-unaware `api_key:` YAML scanning / `"dummy-key"` fallback (`resolve_llm_config`, lines `1055-1100`) with role-aware credential resolution allowing genuinely keyless loopback primary actors and preventing cross-origin secret reuse
  - [ ] Propagate `teacher.*` / `router.*` into temporary YAML generation when requested
  - [ ] Add `--tier tier1|tier2|auto`, pin `tier1` by default for local gatekeeper runs, record requested/effective tier, model, and `adapter_id`, and fail/flag any Tier 2 dispatch (including failed attempts across any generation) or missing route telemetry
- [ ] Document operator serving recipes (`lemond`, `llama-server`, `vLLM` with preloaded `--lora` + `llm.adapter_id`) and capture Phase 5 baseline evidence (pinned model/quant/adapter, runtime version, hardware, context size, latency, memory, and `eval/tasks/smoke_4.json` pinned to `tier1` with route telemetry verified)
- [ ] Update `README.md`, `ConfigTemplateContent` (`internal/config/file.go`), and `ROADMAP.md` (including refreshing the stale `Immediate Next Steps` section)
- [ ] Run final `make check`, review diff with `gpt-6.3-astra` via `agent-pair` (read-only), and resolve any findings
- [ ] Mark track completed in `conductor/index.md` and `metadata.json`
