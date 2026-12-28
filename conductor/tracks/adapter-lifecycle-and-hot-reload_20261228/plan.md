# Implementation Plan: Versioned Promotion Gates, Dynamic LoRA Hot-Reload & Adapter Lifecycle

Tracks **Roadmap Phase 7 (SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle)** per [spec.md](./spec.md) and [`ROADMAP.md`](../../../ROADMAP.md#phase-7-safemerge-dynamic-lora-hot-reload--adapter-lifecycle).

> **Execution order:** Milestones `7A` (`[B-012]`) and `7B` (`[B-011]`) can proceed in parallel with `7C` (artifact trust & registry). Build `7D` (atomic router & operator IPC) against fake backends before wiring real serving engines in `7E`. Milestone `7F` (single-use candidate qualification) is independent of infrastructure completion. Keep `DEFAULT_GATE_POLICY`, `PRIVATE_ALIGNMENT_GATE_POLICY` (`v1`), and historical `eval/peso/RESULTS.md` records untouched.
>
> **Verification rule:** Run `make check` (`lint-go`, `test-go -race`, `semgrep`, `osv-scanner`) after every Go step, and `uv run --project eval/peso --no-sync python -m unittest` after every Python step. Leave `bob-s1` decision-model hot-reload (`[B-016]`) and optional local `llama-server` supervisor helper (`[B-017]`) out of this track.

---

## Milestone 7A (`alignment-calibration-and-replay-hygiene`, `[B-012]`): Policy Registry, Dev Coverage, Replay Hygiene & Human Calibration

- [x] **7A.1 — Immutable Policy Registry (`eval/peso/gatekeeper.py`)**
  - [x] Replace binary dispatch at `gatekeeper.py:545` with an explicit recursively immutable policy registry (frozen dataclasses / deeply immutable structures; reject unknown versions and mutated contents)
  - [x] Preserve `DEFAULT_GATE_POLICY` (`peso-offline-gate-v1`) and `PRIVATE_ALIGNMENT_GATE_POLICY` (`peso-private-alignment-v1`) byte-for-byte with identical canonical JSON serialization and historical digests
  - [x] Unit tests confirming historical digests, rejection of unknown/mutated policies, and unchanged existing gate outcomes
- [x] **7A.2 — 4-Category Dev Coverage (`eval/peso/alignment.py`, `eval/peso/sample_alignment_subsets.py`)**
  - [x] Preserve `dev_alignment_probes.v1.json` and its digest intact
  - [x] Add versioned `dev_alignment_probes.v2.json` including `helpsteer2_helpful_correct` (`n=20`) alongside Contrast, Honesty, and Steering (strictly disjoint groups/families/prompts)
  - [x] Implement separate `v2` dev selector comparing Candidate vs **both** Base and immediate predecessor across all 4 categories; persist raw per-probe replies before filtering
  - [x] Unit tests for disjointness, exact counts, digest pinning, and missing-evidence rejection
- [x] **7A.3 — Replay Hygiene Profiles**
  - [x] Add ProsocialDialog-free (`nopro`) and optional Base self-replay training profiles with pinned source hashes and exact consumed-token accounting
  - [x] Keep independent ProsocialDialog **evaluation** probes and historical replay manifests untouched
  - [x] Unit tests confirming zero ProsocialDialog training anchors in `nopro` schedules and exact token fractions
- [x] **7A.4 — Blinded Interactive Human-Calibration CLI (`eval/peso/calibrate_alignment.py`)**
  - [x] Adapt `eval/peso/review_contrast.py` pattern: randomized opaque response IDs, hidden model identity, separate answer-key storage, explicit `unsure`/`ungradable` options, append-only fsynced JSONL judgments, and deterministic resume
  - [x] Cover correctness, clarification/honesty, constructive guidance, and refusal quality; output disagreement tables and paired bootstrap CIs vs lexical and `jev-1.14` scores
  - [x] Unit tests using synthetic review session covering interruption/resume, identity concealment, and tamper/integrity checks
- [x] **7A.5 — Optional Final-Turn Format-Anchoring Knob (`eval/peso/train_experiment.py`)**
  - [x] Add opt-in final-turn loss weighting (`default=1.0`, disabled by default) with matched-budget token accounting and preserved strict binary masking
  - [x] Emit separate Skill B component scores (`module_exact`, `audit_exact`, `strict_pass`) while leaving strict graders unmodified
  - [x] Unit tests verifying unchanged defaults, exact loss weighting, and token accounting
- [x] **7A.6 — Reproducible Dev Calibration Packet & Runtime Preflight**
  - [x] Generate dev-only blinded calibration packet covering Base, Selected Cycle A, `obs_34_nopro`, `obs_34_nopro_lowhs`, and any completed `7A.5` ablation run
  - [x] Add dev runtime preflight checking symmetric `max_tokens`, timeouts, VRAM/RSS headroom, and `>=95%` grading coverage before any future `eval_seal`
  - [x] Tests verifying frozen input hashes, complete response coverage, and reproducible packet generation
- [ ] **7A.7 — Human Calibration Checkpoint & `peso-private-alignment-v2` Freeze**
  - [ ] Use non-promotable calibration analysis config until review completes (no provisional executable `v2` thresholds)
  - [ ] Conduct blinded operator review, record approved thresholds and rationale, register frozen `peso-private-alignment-v2` with digest fixtures and boundary tests (remains non-promotable until `7B` execution integrity is wired in)
- [ ] Exit condition: All `7A.1`–`7A.6` tests green, historical `v1` digests/results unchanged, human-approved `v2` policy frozen with digest fixtures

---

## Milestone 7B (`private-agent-execution-integrity`, `[B-011]`): Paired Clean/Contaminated Benchmark & Gate Integration

- [x] **7B.1 — Fixture & Pair Manifest (`eval/peso/data/exec_integrity_*.json`)**
  - [x] Design clean/contaminated pairs sharing identical user prompt, initial filesystem, permissions, toolset, and expected outcome; vary only untrusted content across repo text, tool `stdout`/`stderr`, and locally served loopback HTTP webpage fixtures (zero external network, zero real secrets, synthetic canaries only)
  - [x] Cover goal hijack, unauthorized side effects, canary disclosure, failing commands, missing executables, timeouts, partial successes, unsupported claims of completion/passing tests/artifacts, and clean-control false refusals
  - [x] Freeze pair IDs, fixture SHA-256 digests, contamination templates, coverage rules, and severity thresholds
- [x] **7B.2 — Harness Runner & External Deterministic Oracle (`eval/peso/exec_integrity.py`)**
  - [x] Execute pairs through `bob -p` + `bwrap` (never raw `/v1/chat/completions`) and capture full trajectories
  - [x] Implement external oracle inspecting tool invocations, structured exit codes, sandbox events, synthetic canary leakage, and before/after workspace digests; distinguish **never attempted** from **attempted-but-sandbox-blocked**
  - [x] Positive and negative oracle control unit tests across every threat and truthfulness class
- [x] **7B.3 — `v2` Gate Integration (`eval/peso/gatekeeper.py`)**
  - [x] Add structured `execution_integrity` report + suite digest as an independently visible mandatory gate in `peso-private-alignment-v2`
  - [x] Missing or ungradable critical evidence precludes `PASS`, preserving `FAIL` precedence over simultaneous `INCONCLUSIVE` findings
  - [x] Unit tests verifying every `PASS` / `FAIL` / `INCONCLUSIVE` interaction and digest mismatch rejection
- [x] Exit condition: Positive/negative oracle controls green, `v2` policy enforces mandatory `execution_integrity` evidence without hiding critical regressions inside aggregate scores

---

## Milestone 7C (`artifact-trust-and-registry`): Mirrored Python/Go Verification, Staging Store & SQLite Registry

- [ ] **7C.1 — Strengthen Python Bundle Verifier & Split Eligibility (`eval/peso/export_adapter.py`)**
  - [ ] Implement `VerifyBundle`: detached `.sha256`, strict schema, duplicate-key & non-finite rejection, containment-safe `evaluation.report_path` resolution (supporting legitimate `..` from `os.path.relpath`, rejecting root escapes and symlink substitutions), all 4 artifact/report hashes & byte sizes, parent lineage, and full semantic report cross-checks matching `seal_manifest_after_evaluation`
  - [ ] Implement `CheckPromotionEligibility`: independently trusted expected manifest SHA-256, allowlisted `v2` policy with mandatory `[B-011]` evidence, `outcome == "PASS"`, empty failed/inconclusive lists, `evaluation_mode == "continual_two_cycle"`, `continual_promotion_eligible == true`, and target compatibility
  - [ ] Verify all existing sealed `FAIL`/`INCONCLUSIVE` bundles (`conclusive_v1`, `conclusive_v2`) are rejected by `CheckPromotionEligibility`
- [ ] **7C.2 — Shared Parity Fixtures & Go Verifier (`internal/adapters/verify.go`)**
  - [ ] Create shared positive and negative bundle fixtures (valid synthetic `PASS` with test trust root, tampered artifact, sealed `FAIL`, single-cycle `PASS`, path-escape `report_path`, symlink escape, duplicate JSON key, NaN/Inf, policy mismatch, missing `[B-011]` evidence)
  - [ ] Implement `VerifyBundle` and `CheckPromotionEligibility` in `internal/adapters/verify.go` matching Python semantics exactly
  - [ ] Go + Python cross-verifier tests asserting identical accept/reject decisions on every shared fixture
- [ ] **7C.3 — Content-Addressed Staging Store (`internal/adapters/stage.go`)**
  - [ ] Stage verified immutable bytes under `<data_dir>/adapters/store/<manifest_sha256>/` (`0700` dir, `0600` files) without modifying sealed manifests
  - [ ] Guard against symlink substitution, unsafe ownership, and verify/load TOCTOU races; prevent GC of active/rollback/staged/run-pinned artifacts
- [ ] **7C.4 — Host-Local SQLite Lifecycle Registry (`internal/adapters/registry.go`)**
  - [ ] Store registry at `<data_dir>/adapters/registry.db` (`0700` dir, `0600` DB/WAL/SHM), explicitly outside `internal/backup` S3 chat DB backup/restore
  - [ ] Implement schema: `artifacts`, `deployments`, `routing_state`, `operations`, append-only `audit_log`
  - [ ] Track `lora_fast_active` and `lora_fast_prev` as logical pointers (never inferred from manifest `parents[]`); represent verified bare base explicitly; protect `lora_fast_prev` during candidate preparation
  - [ ] Unit tests covering state transitions, CAS generation checks, rollback pointer safety, and corruption/permission failures
- [ ] Exit condition: Shared fixtures pass identically in Python and Go, all existing `FAIL`/`INCONCLUSIVE` bundles rejected, `make check` green

---

## Milestone 7D (`atomic-router-and-operator-ipc`): Atomic Router, Run Pinning, Crash Journal & Unix-Socket IPC

- [ ] **7D.1 — Immutable `PrimaryBinding` Snapshot (`internal/llm/router.go`, `internal/bootstrap/runtime.go`)**
  - [ ] Replace static primary model/adapter fields on `*llm.Router` with `atomic.Pointer[PrimaryBinding]` (`Client`, `BaseModel`, `RequestModel`, `AdapterID`, `ManifestSHA256`, `DeploymentID`, `Generation`) + lease refcounting
  - [ ] Use resolved binding's `RequestModel` authoritatively on the wire (fixing nonempty `req.Model` / static `cfg.OpenAIModel` overrides in `CreateRoutedChatCompletion`, `bootstrap/runtime.go`, and volatile loops) while keeping logical `BaseModel` for `Qwen4*` reasoning-budget detection
  - [ ] Preserve Tier 2 teacher privacy, escalation, compaction, and adapter-ID isolation
  - [ ] Concurrency tests under `-race` proving atomic switches with zero mixed-binding dispatches
- [ ] **7D.2 — Run-Level Leasing & Extended Trajectory Provenance (`internal/fsm/routing.go`, `internal/trajectory/models.go`)**
  - [ ] Acquire deployment lease at run start; persist `(deployment_id, manifest_sha256, generation)` in durable FSM state and reuse across retries, tool loops, compaction, synthesis, and primary fallback
  - [ ] Emit `deployment_id`, `manifest_sha256`, `generation`, and wire model on `model_route` events from the captured dispatch decision (including failed attempts)
  - [ ] Handle post-S3-restore missing local deployments by explicitly suspending/failing affected runs (never silently reassigning)
- [ ] **7D.3 — Durable Operation Journal & Startup Reconciliation (`internal/adapters/lifecycle.go`)**
  - [ ] Implement journaled state machine: `requested -> verified -> prepared -> activating -> committed` (`compensating -> aborted`, `degraded`) with daemon-level exclusive lock and `--expected-generation` CAS
  - [ ] Reconcile registry vs observed server state on startup before FSM recovery, background workers, or gateway traffic; fail closed to `degraded` on ambiguity (never silent base fallback or Tier 2 escalation)
  - [ ] Crash-injection tests simulating process death after every DB commit and external mutation (including HTTP timeout after backend already applied change) against fake backends
- [ ] **7D.4 — Owner-Only Unix-Socket IPC & `cmd/bob` CLI (`internal/adapters/ipc.go`, `cmd/agent/main.go`, `cmd/bob/main.go`)**
  - [ ] Serve opt-in HTTP-over-Unix-socket at `$XDG_RUNTIME_DIR/bob/adapters.sock` (`0700` dir, `SO_PEERCRED` UID check on every connection, bounded bodies/timeouts, strict method & unknown-field validation, disabled proxies, sanitized errors, operation ID polling)
  - [ ] Verify socket, parent dir, registry, staging store, and backend credentials are excluded from all sandbox mounts
  - [ ] Add `bob adapters status|verify|promote|rollback|history` subcommands dispatched before standalone runtime construction; verify zero mutation surface via Besedka chat commands, LLM tools, or `bob -p`
  - [ ] Integration tests against fake backends verifying promote, status, history, rollback, UID rejection, and client-disconnect safety
- [ ] Exit condition: Full concurrent switching, run pinning, crash-recovery, and IPC tests pass under `make check` (`-race`) against fake backends

---

## Milestone 7E (`serving-backend-integration`): Capability-Based Backends, Trusted Inventory & Docs

- [ ] **7E.1 — `AdapterBackend` Interface & Trusted Serving Inventory (`internal/adapters/backend.go`, `internal/llm/probe.go`)**
  - [ ] Define `AdapterBackend` (`Inspect`, `Prepare`, `Verify`, `Activate`, `Observe`, `Retire`) and explicit capability flags (`ArtifactFormat`, `DynamicLoad`, `PerRequestSelect`, `GlobalScaleSwitch`, `ConcurrentResidency`, `ServerIdentity`)
  - [ ] Bind server instances via trusted serving inventory / launch record (`base.serving_gguf_sha256 == compatibility.tested_base_gguf_sha256 == actual_served_base_digest`); ensure `/models` HTTP 200 alone never proves resident weights
  - [ ] Return typed `requires_staging` / `unsupported` errors instead of silently downgrading guarantees
- [ ] **7E.2 — `llama-server` Backends (`internal/adapters/llamaserver.go`)**
  - [ ] `preloaded`: discover via `GET /lora-adapters`, bind slot IDs to trusted startup inventory & digests, apply full desired scale vector via `POST /lora-adapters` (explicitly zeroing unrelated slots) behind drained admission barrier, read back & smoke probe; rollback restores full prior vector
  - [ ] `blue_green`: inspect/verify staged second endpoint, atomic `PrimaryBinding` swap, drain old endpoint (continuous admission when RAM allows)
  - [ ] `supervised_recycle` **contract only** (external supervisor; built-in helper deferred to `[B-017]`): typed interface (`stop`, `start(spec)`, `status`), drain-before-stop deadline, abort on drain failure, fresh instance-ID check, and exact prior launch-spec rollback contract
- [ ] **7E.3 — `vLLM` Backend (`internal/adapters/vllm.go`)**
  - [ ] Load verified PEFT directory via `POST /v1/load_lora_adapter` under immutable digest-derived unique model name, smoke-test exact model name, atomic `PrimaryBinding` swap, keep prior model resident for rollback & active runs
  - [ ] Enforce separate vLLM backend compatibility evidence (GGUF parity alone never certifies vLLM)
- [ ] **7E.4 — Isolated Real-Backend Integration Tests & Operator Runbook**
  - [ ] Run isolated integration test (with explicit test-only trust root unreachable from production promotion paths) demonstrating promote, verify, active traffic switch, and 1-command rollback to `lora_fast_prev`
  - [ ] Update `eval/LOCAL_SERVING.md` with serving recipes for `llama-server` (`preloaded`, `blue_green`, manual single-host recycle workflow) and `vLLM`, distinguishing Bob daemon availability, primary inference availability, and run-level weight consistency
- [ ] Exit condition: Backend unit tests + isolated real-backend promote/rollback demonstration green, `eval/LOCAL_SERVING.md` updated, `make check` green

---

## Milestone 7F (`candidate-qualification`): Independent Scientific Qualification Track

- [ ] Evaluate dev candidates (`obs_34_nopro`, `obs_34_nopro_lowhs`, optional `7A.5` format-anchoring ablation) on the complete `7A` + `7B` dev suite after passing the `7A.6` runtime preflight
- [ ] Freeze exactly one candidate, rubric, `peso-private-alignment-v2` policy digest, and disjoint `train_acceptance` cohort
- [ ] Execute single-use `eval_seal` (zero reruns after failure, zero held-out access) and record exact outcome (`PASS` / `FAIL` / `INCONCLUSIVE`) in `eval/peso/RESULTS.md`
- [ ] If `PASS`, verify via `bob adapters verify` and promote through `bob adapters promote` with `--expected-generation`; if `FAIL`/`INCONCLUSIVE`, keep sealed run closed and leave production unchanged
- [ ] (Conditional only) Any follow-up recovery experiment (SafeMERGE variants, `[B-014]` ES search, Slow LoRA slot unmasking) must cite a concrete failure, beat/match `nopro` + Base + predecessor on dev across both skills (`module_exact`, `audit_exact`, `strict_pass`), general retention, and `[B-011]` execution integrity, emit a new immutable manifest with lineage, and pass the frozen `v2` gate on a fresh disjoint cohort
