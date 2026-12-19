# Implementation Plan: Model Config Separation & External Decision Model API

## Phase 1 (`embedding-config-and-client`): Independent Embedding Endpoint & API Key
- [x] Task: Extend config & YAML parsing for `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY`
  - [x] Add `EmbeddingBaseURL` and `EmbeddingAPIKey` (`json:"-"`) to `Config` in `internal/config/config.go` and load `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` in `LoadFromEnv()`
  - [x] Add top-level `embedding: { base_url, api_key, model, precision }` in `internal/config/file.go`, preserving `llm.embedding_model` and `llm.embedding_precision` as backwards-compatible fallbacks (`embedding.*` > `llm.embedding_*`)
  - [x] Implement `EffectiveEmbeddingConfig()` with same-origin key inheritance, loopback unauthenticated allowance, and cross-origin secret-leak rejection (remote different origin requires `EMBEDDING_API_KEY`)
  - [x] Validate `EMBEDDING_BASE_URL` and cross-origin key rules in both `Config.Validate` and `Config.ValidateCLI`
  - [x] Write unit tests in `internal/config/config_test.go` and `internal/config/file_test.go` covering fallback inheritance, same-origin reuse, loopback unauthenticated mode, cross-origin rejection, invalid URLs, and YAML precedence
- [x] Task: Wire dedicated embedding client into runtime & CLI
  - [x] Add `llm.NewEmbeddingClient(cfg, httpClient, mainClient)` in `internal/llm/embedding.go` (reusing `mainClient` when URL/key match; creating a reasoning-free client otherwise)
  - [x] Update `bootstrap.ResolveEmbedder`, `bootstrap.ResolveManagementEmbedder`, and `cmd/agent/main.go` `resolveRegenerateEmbedder` to use `llm.NewEmbeddingClient`
  - [x] Add unit tests in `internal/llm/embedding_test.go` and `cmd/agent/regenerate_embedder_test.go` verifying OpenRouter chat + separate Gemini embedding routing with zero cross-origin key leakage

## Phase 2 (`system1-protocol-and-jev-adapter`): `SYSTEM1_PROTOCOL` & Jev/Clef/Kev Wire Adapter
- [ ] Task: Add `SYSTEM1_PROTOCOL` config & URL normalization
  - [ ] Add `SystemOneProtocol` (`SYSTEM1_PROTOCOL`, YAML `system1.protocol`, default `"bob-s1"`, allowed `"bob-s1"` | `"jev"`) and `ValidateSystemOneProtocol` in `internal/config/config.go` / `internal/config/file.go`
  - [ ] Enforce fail-closed validation: require non-empty `SYSTEM1_MODEL` when `SYSTEM1_PROTOCOL=jev`, and reject `SYSTEM1_PROTOCOL=jev` paired with `SYSTEM1_EMBEDDINGS_ENABLED=true`
  - [ ] Add `NormalizeSystemOneURLsForProtocol(rawURL, protocol)` handling bare origins, `/api/v1` / `/v1`, and full `/v1/systemone` URLs without double `/v1/v1`
  - [ ] Write unit tests for protocol validation, defaults, capability conflict rejection, and URL normalization
- [ ] Task: Implement `POST /v1/systemone` adapter in `internal/llm/systemone.go`
  - [ ] Define canonical Go built-in rubrics for `compaction`, `loop_guard`, and `outcome_prefix` matching `services/bob_s1/bob_s1/calibration.py` `BUILTIN_QUESTIONS`
  - [ ] Implement Jev/Clef/Kev request serialization (`model`, `state`, `questions` with `type: "choice"`, `instructions`, `criteria`), bearer auth header when `apiKey != ""`, and bounded retry/backoff handling
  - [ ] Implement strict response parsing and validation (`answers` completeness, type match, allowed `choice`, finite `[0, 1]` probabilities), mapping to `DecisionResultEntry` (`ProbabilityKind: "provider_calibrated"`, `Calibration.Applied: true`) and `DecisionResponse` (`PromptTokens`, `Latency`)
  - [ ] Make `Health()` return a clear unsupported error for `SYSTEM1_PROTOCOL=jev` while preserving `bob-s1` `GET /healthz` behavior
  - [ ] Write unit tests in `internal/llm/systemone_test.go` covering `DecideCompaction`, `DecideLoopGuard`, `DecideOutcomePrefix`, `DecideCustom`, multimodal image validation, malformed/missing probability rejection, HTTP 429/5xx retry, and protocol isolation

## Phase 3 (`fsm-calibration-and-runtime-wiring`): FSM Calibration Compatibility & Integration Tests
- [ ] Task: Accept `provider_calibrated` responses safely in FSM gating
  - [ ] Update `validateCompactionCalibration` and `resolveEffectiveDeferThreshold` in `internal/fsm/compaction.go` to accept `ProbabilityKind == "provider_calibrated"` when `Calibration.Applied == true` without requiring `bob-s1`'s `RiskThreshold5Pct`, while preserving strict `calibrated_affine` enforcement for `bob-s1`
  - [ ] Verify `internal/fsm/loop_guard.go` (`StallProbability()` and default threshold resolution) handles `provider_calibrated` entries cleanly across `shadow`, `hybrid`, `warn`, and `enforce` modes
  - [ ] Log `system1Protocol` and whether a dedicated embedding endpoint is active during startup in `cmd/agent/main.go` (without logging API keys)
- [ ] Task: Add end-to-end mock-server integration tests
  - [ ] Test compaction gate, loop guard, and episode classification against a mock `POST /v1/systemone` server in `internal/fsm/` and `internal/memory/`
  - [ ] Verify telemetry payloads (`SystemOneDecisionPayload`) record provider-calibrated probabilities, choice, tokens, and latency cleanly

## Phase 4 (`docs-and-verification`): Documentation & Full Verification
- [ ] Task: Update docs and templates
  - [ ] Document `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, YAML `embedding:`, and `SYSTEM1_PROTOCOL=jev` (with OpenRouter + Gemini and Jev/Clef/Kev examples) in `README.md` and `ConfigTemplateContent` (`internal/config/file.go`)
  - [ ] Note external decision API compatibility in `ROADMAP.md`
- [ ] Task: Run verification & finalize track
  - [ ] Run `make check` (`build-fwd`, `lint-go`, `test-go` `-race`, `semgrep`, `osv-scanner`) and confirm 0 errors/findings
  - [ ] Review diff with `gpt-6.3-astra` via `agent-pair` (read-only) and resolve any findings
  - [ ] Mark track `[x]` in `conductor/index.md` and `"status": "completed"` in `metadata.json`
