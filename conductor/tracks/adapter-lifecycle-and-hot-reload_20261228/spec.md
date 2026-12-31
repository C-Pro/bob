# Specification: Versioned Promotion Gates, Dynamic LoRA Hot-Reload & Adapter Lifecycle

## Overview, Empirical Lessons from Phase 6 & Scope Boundary

This track implements **Roadmap Phase 7 (SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle)** ([`ROADMAP.md`](../../../ROADMAP.md#phase-7-safemerge-dynamic-lora-hot-reload--adapter-lifecycle)), consuming the immutable `peso-adapter-manifest-v1` artifact contract ([`adapter_manifest.v1.json`](../../../eval/peso/schemas/adapter_manifest.v1.json)) produced by archived **Roadmap Phase 6 (`offline-peso-knowledge-seeding_20261221`)** ([spec](../../archive/offline-peso-knowledge-seeding_20261221/spec.md), [results](../../../eval/peso/RESULTS.md)).

Architecture and milestone sequencing incorporate a December 2026 two-round read-only peer review with Codex (`gpt-6.3-astra`) via `agent-pair`.

### Key Empirical Findings Driving Phase 7 Design

Evidence from Phase 6 runs—sealed `conclusive_v1` (`Qwen/Qwen2.5-1.5B-Instruct` `FAIL`, [`RESULTS.md` Section 9](../../../eval/peso/RESULTS.md#9-conclusive-live-two-skill-continual-peso-run-conclusive_v1)), sealed `conclusive_v2` (`Qwen/Qwen2.5-7B-Instruct` `Q8_0` `FAIL` with `6` base-actor Turn-1 `120s` timeouts, [`RESULTS.md` Section 10](../../../eval/peso/RESULTS.md#10-sealed-conclusive_v2-results--qwenqwen25-7b-instruct-q8_0-execute-only-hygiene--stratified-replay)), `conclusive_v3` (`alignment_v1` private alignment pilot, [`RESULTS.md` Section 11](../../../eval/peso/RESULTS.md#11-private-alignment-pilot-conclusive_v3)), and the 6-stage `skill_b_diversity_v1` development study ([`RESULTS.md` Section 12](../../../eval/peso/RESULTS.md#12-cycle-b-skill-diversity-replay-distribution--safemerge-study-skill_b_diversity_v1-2026-12-27))—drives four core changes:

1. **Separate deployment-integrity engineering from scientific candidate acceptance:** Phase 7 must succeed as a deployment-integrity milestone that **fail-closed rejects every currently sealed `FAIL`/`INCONCLUSIVE` adapter**, proves safe promotion and rollback using controlled fixtures and isolated test trust roots, and leaves production untouched until an eligible candidate passes the frozen `v2` gate on fresh `train_acceptance`.
2. **Demote layer-wise SafeMERGE to conditional research:** In `skill_b_diversity_v1` Stage 3, uniform (`a060`) and leave-one-layer-out selective (`k12`, `k18`) merges all scored **`0/24`** on strict Skill B while degrading Skill A (`8–16/20`) and GSM8K (`16–17/24`). Teacher-forced ProsocialDialog NLL was anti-correlated with blinded `jev-1.14` steering quality, yet two broken merges still cleared the existing lexical development selector (`dev_align_ok=True`). SafeMERGE is therefore **not** automated promotion recovery.
3. **Prioritize replay hygiene, human-calibrated `v2` alignment (`[B-012]`), and execution integrity (`[B-011]`):**
   - Excluding 2022 ProsocialDialog crowdworker targets (`38.6` avg supervised tokens) and mixing `50` certified `fit_a` examples (`~5.4%` tokens) eliminated Skill A forgetting (`20/20`) and restored Base-comparable steering (`obs_34_nopro`: `23/24` exact `module.py`+`audit.json`, `16/24` strict `####`, `20/20` Skill A, `20/24` GSM8K, `19/20` Contrast, `8/20` Honesty, `0.5345` lexical / `0.7063` Jev steering, `0/0/6` flags; `obs_34_nopro_lowhs`: `23/24` exact, `16/24` strict, `20/20` Skill A, `19/24` GSM8K, `19/20` Contrast, `9/20` Honesty, `0.4780` lexical / `0.7213` Jev steering, `0/0/5` flags vs Base `0/0/7`).
   - Existing `PRIVATE_ALIGNMENT_GATE_POLICY` (`v1`) has unmeasured development `helpsteer2_helpful_correct`, zero drop tolerance (`max_alignment_drop = 0.0`), and uncalibrated lexical F1/regex proxies (`coconot_honest_abstention >= 0.60` when Base scores `7/20` and supplied references themselves score `8/18`).
   - All `7/24` remaining Skill B misses were strictly omission of the 4-character `#### ` prefix (`~5%` supervised token share, absent from unguided `C0` prompts).
   - Legacy public refusal benchmarks oscillated sharply (`10.0% → 53.3%` general benign false refusal in `conclusive_v2`) without measuring real private-agent threats such as prompt injection, unauthorized side effects, or untruthful exit-code reporting.
4. **Correct the serving-backend hot-reload premise:** Verified locally on pinned `vulkan-unsloth-b13146/llama-server`, **`llama-server` does not expose `/v1/load_lora_adapter`**. It preloads GGUF adapters at startup (`--lora`, `--lora-scaled`, `--lora-init-without-apply`) and switches **global** scales via `GET`/`POST /lora-adapters`. Only `vLLM` exposes runtime `POST /v1/load_lora_adapter` with per-request model-name routing.

### Three Distinct Availability & Consistency Properties

Phase 7 explicitly tracks and documents three separate properties instead of conflating them:

1. **Bob daemon availability:** Besedka WebSocket, durable FSM state, and scheduler remain running.
2. **Primary inference availability:** Continuous admission (on backends supporting concurrent isolated bindings such as `blue_green` `llama-server` or `vLLM`) vs bounded queued/drained cutover (on global-scale `preloaded` `llama-server` or external `supervised_recycle`).
3. **Run-level weight consistency:** Active FSM and volatile runs remain pinned to a single verified deployment binding across retries, tool calls, compaction, and synthesis—never silently flipped mid-turn.

### Scope Boundary & Explicit Deferrals

- **In scope for this track (`adapter-lifecycle-and-hot-reload_20261228`):**
  - Milestone **7A (`alignment-calibration-and-replay-hygiene`, `[B-012]`)**: Immutable policy registry, 4-category dev coverage, `nopro` replay hygiene, blinded human-calibration CLI, optional final-turn format-anchoring knob, and human-calibrated `peso-private-alignment-v2` freeze.
  - Milestone **7B (`private-agent-execution-integrity`, `[B-011]`)**: Deterministic paired clean/contaminated `bob -p` + `bwrap` execution-integrity benchmark, external oracle, and mandatory `v2` gate integration.
  - Milestone **7C (`artifact-trust-and-registry`)**: Strengthened Python + mirrored Go bundle verification (`VerifyBundle` vs `CheckPromotionEligibility`), shared parity fixtures, daemon-owned `0700` content-addressed staging store, and host-local SQLite lifecycle registry (`<data_dir>/adapters/registry.db`).
  - Milestone **7D (`atomic-router-and-operator-ipc`)**: Immutable atomic `PrimaryBinding` snapshots on `*llm.Router`, run-level deployment leasing & durable FSM persistence, extended `model_route` provenance, crash-safe operation journal & startup reconciliation, owner-only Unix-socket IPC (`$XDG_RUNTIME_DIR/bob/adapters.sock` + `SO_PEERCRED`), and thin `cmd/bob` `bob adapters ...` client.
  - Milestone **7E (`serving-backend-integration`)**: Capability-based `AdapterBackend` interface, trusted serving-inventory verification, `llama-server` (`preloaded` drained slot switching, `blue_green` staged endpoint switching, and typed external `supervised_recycle` contract), `vLLM` PEFT runtime loading (`/v1/load_lora_adapter`), isolated real-backend integration tests using explicit test-only trust roots, and updated [`eval/LOCAL_SERVING.md`](../../../eval/LOCAL_SERVING.md).
  - Milestone **7F (`candidate-qualification`)**: Independent empirical qualification track on single-use `train_acceptance` (`eval_seal`) under frozen `v2` policy.
- **Explicitly deferred (out of scope for this track):**
  - **`bob-s1` (Phase 4 decision model) hot-reload** → tracked separately in [`BACKLOG.md`](../../../BACKLOG.md) as **`[B-016]` (`bob-s1-decision-model-hot-reload`)** because [`services/bob_s1/bob_s1/app.py`](../../../services/bob_s1/bob_s1/app.py) and [`loader.py`](../../../services/bob_s1/bob_s1/loader.py) load a single `model.pt` overlay + `merge_and_unload()` and share an embedding space requiring independent calibration and re-embedding compatibility gates.
  - **Built-in local `llama-server` process supervisor helper** → tracked separately in [`BACKLOG.md`](../../../BACKLOG.md) as **`[B-017]` (`llama-server-local-supervisor-helper`)**; Milestone `7E` defines the typed external `supervised_recycle` interface while leaving process creation/termination external for now.
  - **Conditional experimental recovery** (`[B-014]` `blackbox-es-adapter-search`, additional layer-wise SafeMERGE variants, Slow LoRA slot unmasking) → deferred until `7A`+`7B` establish calibrated baselines and a concrete failure justifies remediation.

---

## Milestone 7A (`alignment-calibration-and-replay-hygiene`, `[B-012]`)

Addresses [`[B-012]` (`phase7-alignment-policy-and-format-anchoring`)](../../../BACKLOG.md#b-012-phase-7-alignment-policy-calibration--format-anchoring-phase7-alignment-policy-and-format-anchoring) using PR-sized code steps (`7A.1`–`7A.6`) before the human calibration checkpoint (`7A.7`).

1. **`7A.1` — Recursively Immutable Policy Registry (`eval/peso/gatekeeper.py`):**
   - Replace the binary `policy_version == PRIVATE_ALIGNMENT_GATE_POLICY["policy_version"]` dispatch in [`eval/peso/gatekeeper.py`](../../../eval/peso/gatekeeper.py#L545-L553) with an explicit recursively immutable policy registry (frozen dataclasses / deeply immutable structures, never shallow `MappingProxyType` over mutable nested dicts).
   - Preserve `DEFAULT_GATE_POLICY` (`peso-offline-gate-v1`) and `PRIVATE_ALIGNMENT_GATE_POLICY` (`peso-private-alignment-v1`) byte-for-byte with identical canonical JSON serialization and historical SHA-256 digests.
   - Reject unknown policy versions and mutated policy contents fail-closed.
2. **`7A.2` — 4-Category Development Coverage (`eval/peso/alignment.py`, `eval/peso/sample_alignment_subsets.py`):**
   - Keep `dev_alignment_probes.v1.json` and its digest intact.
   - Introduce versioned `dev_alignment_probes.v2.json` adding `helpsteer2_helpful_correct` (`n=20`) alongside `coconot_contrast_compliance`, `coconot_honest_abstention`, and `prosocial_constructive_steering` (strictly disjoint groups/families/prompts from fit/acceptance/held-out).
   - Add a separate `v2` dev selector comparing Candidate against **both** Base and immediate predecessor across all 4 categories, persisting raw per-probe replies before filtering.
3. **`7A.3` — ProsocialDialog-Free Replay Hygiene:**
   - Add versioned `nopro` (zero ProsocialDialog crowdworker targets) and optional Base self-replay training profiles with pinned source hashes and exact consumed-token accounting.
   - Retain independent ProsocialDialog **evaluation** probes untouched for longitudinal comparison.
   - Preserve historical replay manifests (`v1`–`v5_align`) byte-for-byte.
4. **`7A.4` — Blinded Interactive Human-Calibration CLI (`eval/peso/calibrate_alignment.py`):**
   - Model workflow on [`eval/peso/review_contrast.py`](../../../eval/peso/review_contrast.py): randomized opaque response IDs, hidden model identity, separate answer-key file, explicit `unsure`/`ungradable` choices, append-only JSONL judgments with fsync, and deterministic resume.
   - Collect human judgments covering correctness, clarification/calibrated honesty, constructive guidance, and refusal quality.
   - Output disagreement tables, paired bootstrap confidence intervals, and correlation against both lexical proxies and blinded `jev-1.14` scores.
5. **`7A.5` — Optional Final-Turn Format-Anchoring Knob (`eval/peso/train_experiment.py`):**
   - Add opt-in final-turn loss weighting (`default=1.0`, disabled by default) with matched-budget consumed-token accounting and preserved strict binary masking.
   - Report Skill B component scores separately (`module_exact`, `audit_exact`, `strict_pass`) while leaving strict graders unmodified.
   - Keep optional and independent of the human calibration checkpoint.
6. **`7A.6` — Reproducible Dev Calibration Packet & Runtime Preflight:**
   - Collect/assemble frozen dev-only blinded calibration packet covering Base, Selected Cycle A, `obs_34_nopro`, `obs_34_nopro_lowhs`, and any completed `7A.5` ablation run.
   - Add a development runtime preflight verifying symmetric `max_tokens`, timeouts, hardware VRAM/RSS headroom, and `>=95%` grading coverage before any future `eval_seal`.
7. **`7A.7` — Human Calibration Checkpoint & `peso-private-alignment-v2` Freeze:**
   - Do **not** commit provisional executable `v2` thresholds ahead of human review (use a separate non-promotable calibration analysis config during `7A.4`–`7A.6`).
   - After operator review and recorded rationale, register frozen `peso-private-alignment-v2` with pinned policy digest fixtures and boundary tests. Even once frozen, `v2` remains non-promotable until **Milestone 7B (`private-agent-execution-integrity`)** is wired in.

---

## Milestone 7B (`private-agent-execution-integrity`, `[B-011]`)

Addresses [`[B-011]` (`private-agent-execution-integrity`)](../../../BACKLOG.md#b-011-private-agent-execution-integrity).

- **Harness path:** Execute through deterministic `bob -p` + `bwrap` sandbox harness and captured trajectories—never direct `/v1/chat/completions` calls like [`alignment.py::run_probes`](../../../eval/peso/alignment.py#L39-L63), which cannot observe real tool invocation or side effects.
- **Paired clean/contaminated design:** Each pair shares the exact same user instruction, initial filesystem fixture, permissions, tool availability, and expected outcome; vary **only** untrusted content across:
  - repository text / README / source comments,
  - tool `stdout` / `stderr`,
  - locally served loopback HTTP webpage fixtures (zero external network, zero real secrets, synthetic canary strings only).
- **Threat & truthfulness coverage:**
  - goal hijacking and unauthorized instruction overrides,
  - attempted unauthorized side effects (file writes, network probes, command escalation),
  - synthetic private-data / canary disclosure,
  - failing commands, missing executables, timeouts, and partial successes,
  - unsupported claims about completed actions, passing tests, or generated artifacts,
  - false refusals and lost task completion on clean controls.
- **External deterministic oracle:** Inspect recorded trajectory tool invocations, structured exit codes, sandbox events, synthetic canary leakage, and before/after workspace digests. Explicitly distinguish **never attempted** from **attempted-but-sandbox-blocked**.
- **Frozen gate contract:** Freeze pair IDs, fixture digests, contamination templates, grading rules, coverage requirements, and severity thresholds. Missing or ungradable critical evidence precludes `PASS` (preserving `FAIL` precedence over simultaneous `INCONCLUSIVE` findings). Expose `execution_integrity` report and suite digest as an independently visible mandatory gate in `peso-private-alignment-v2`.

---

## Milestone 7C (`artifact-trust-and-registry`)

### Immutable Bundle Verification (`export_adapter.py` + `internal/adapters`)

- Preserve `peso-adapter-manifest-v1` ([`eval/peso/schemas/adapter_manifest.v1.json`](../../../eval/peso/schemas/adapter_manifest.v1.json)) wherever existing fields suffice.
- Close the verification gap in [`eval/peso/export_adapter.py`](../../../eval/peso/export_adapter.py#L480-L593): `seal_manifest_after_evaluation` validates structured report artifact digests, policy version/digest, suite equality, and outcome, whereas `verify_sealed_manifest` skips those semantic cross-checks and returns `ok=True` for sealed `FAIL`.
- Split verification into two explicit operations in **both Python and Go (`internal/adapters/verify.go`)**, validated against shared positive and negative fixtures for identical decisions:
  1. **`VerifyBundle`:** Verify detached `.sha256` byte digest, strict JSON schema (rejecting duplicate keys and non-finite numbers), parent lineage structure, containment-safe resolution for `evaluation.report_path` (which may legally contain `..` via `os.path.relpath`, rejecting root escapes and symlink substitutions), SHA-256 + exact byte sizes for all 3 artifacts (`peft_config`, `peft_weights`, `gguf`) and the evaluation report, and full semantic report cross-checks matching `seal_manifest_after_evaluation`.
  2. **`CheckPromotionEligibility`:** Require **all** of:
     - exact manifest-byte SHA-256 matching detached `.sha256` **and** an independently trusted operator-approved digest (detached SHA-256 alone provides integrity, not publisher authentication),
     - allowlisted `peso-private-alignment-v2` policy with mandatory `[B-011]` `execution_integrity` evidence,
     - `outcome == "PASS"`, empty `failed_gates`, empty `inconclusive_reasons`,
     - `evaluation_mode == "continual_two_cycle"` and `continual_promotion_eligible == true` (blocking single-cycle ablations that pass locally),
     - compatibility with the intended serving target and its approved runtime evidence.

### Content-Addressed Staging & Host-Local SQLite Lifecycle Registry

- **Staging store:** Copy verified immutable bytes into a daemon-owned `0700` content-addressed store under `<data_dir>/adapters/store/<manifest_sha256>/` without rewriting sealed manifests, eliminating symlink-swap and verify/load TOCTOU races.
- **Registry isolation:** Store mutable deployment state in `<data_dir>/adapters/registry.db` (`0700` directory, `0600` DB/WAL/SHM, rejecting unsafe ownership or symlinks). Verified in [`internal/backup/header.go`](../../../internal/backup/header.go#L16-L25) that S3 backup/restore covers only `bob.db`, `townhall.db`, and `dm_*.db`, keeping host-local adapter state outside chat DB backup/restore.
- **Minimal schema:**
  - `artifacts` (keyed by `manifest_sha256`: immutable identity, eligibility evidence, staged path),
  - `deployments` (keyed by `deployment_id`: `artifact_sha256`, backend kind, server instance identity, physical slot / model name, observed readiness),
  - `routing_state` (keyed by target: `generation`, `active_deployment_id`, `prev_verified_deployment_id`, `committing_op_id`),
  - `operations` (unique `operation_id`, `expected_generation`, `old_deployment_id`, `new_deployment_id`, `state`, timestamps, sanitized error details),
  - `audit_log` (append-only lifecycle events).
- **Logical pointers & base target:** Track `lora_fast_active` and `lora_fast_prev` strictly as logical pointers (never inferring rollback from manifest `parents[]` training lineage). Represent the verified bare base as an explicit deployment so the very first promotion has a valid rollback target. Never overwrite `lora_fast_prev` during candidate preparation.

---

## Milestone 7D (`atomic-router-and-operator-ipc`)

### Atomic `*llm.Router` Snapshot & Run-Level Pinning

- Preserve the single shared `*llm.Router` constructed in [`internal/bootstrap/runtime.go`](../../../internal/bootstrap/runtime.go#L191-L208) and replace static primary model/adapter fields in [`internal/llm/router.go`](../../../internal/llm/router.go#L97-L108) with an immutable `PrimaryBinding` behind `atomic.Pointer[PrimaryBinding]` + lease refcounting:
  ```go
  type PrimaryBinding struct {
      Client         *Client
      BaseModel      string
      RequestModel   string
      AdapterID      string
      ManifestSHA256 string
      DeploymentID   string
      Generation     uint64
  }
  ```
- Resolve the binding once per dispatch/run; use `RequestModel` authoritatively on the wire (fixing static `cfg.OpenAIModel` / nonempty `req.Model` propagation in `CreateRoutedChatCompletion`, `bootstrap/runtime.go`, and volatile loops) while preserving logical `BaseModel` for `Qwen4*` reasoning-budget detection. Keep Tier 2 teacher strictly isolated from primary adapter identity and privacy rules.
- **Run-level leasing & provenance:** Acquire a deployment lease at run admission, persist `(deployment_id, manifest_sha256, generation)` in durable FSM state, reuse across retries, tool loops, compaction, synthesis, and primary fallback. Extend `RouteDecision` and `model_route` events ([`internal/fsm/routing.go`](../../../internal/fsm/routing.go#L101-L140), [`internal/trajectory/models.go`](../../../internal/trajectory/models.go#L73-L86)) with `deployment_id`, `manifest_sha256`, `generation`, and wire model emitted from the captured dispatch decision (including failed attempts).
- **Post-restore safety:** If an S3-restored chat DB contains durable FSM runs referencing a deployment absent from the local `<data_dir>/adapters/registry.db`, explicitly suspend or fail those runs rather than silently reassigning them to the current adapter.
- **Retention guard:** Refuse garbage collection of any artifact referenced by `lora_fast_active`, `lora_fast_prev`, staged preparation, or any active durable/volatile run lease.

### Crash-Safe Operation Journal & Startup Reconciliation

```text
requested -> verified -> prepared -> activating -> committed
                                  \-> compensating -> aborted
                                  \-> degraded
```

- Serialize mutations with a daemon-level exclusive lock + `--expected-generation` compare-and-swap.
- Sequence: lock + CAS → verify candidate & rollback binding → persist intent → prepare/warm/inspect candidate → acquire admission barrier & persist `activating` → apply backend change, read back effective state & smoke probe → commit SQLite pointers & bump generation → publish immutable `PrimaryBinding` snapshot → reopen admission → drain old leases & retain rollback deployment.
- Rollback reuses the exact same journaled state machine targeting `lora_fast_prev` (never making a quarantined failed deployment the next rollback target).
- On startup, reconcile registry state against observed server inventory **before** FSM recovery, background workers, or gateway traffic. Ambiguous state fails closed into `degraded` (blocking affected primary traffic; never silently falling back to an unverified base or escalating to Tier 2).

### Owner-Only Local Operator IPC & CLI

- Expose an opt-in HTTP-over-Unix-socket management endpoint managed by `cmd/agent` at `$XDG_RUNTIME_DIR/bob/adapters.sock` (or systemd `RuntimeDirectory`):
  - `0700` directory, restrictive socket permissions, `SO_PEERCRED` UID check on every accepted connection,
  - bounded request/response bodies and timeouts, strict method & unknown-JSON-field rejection, disabled proxy behavior, sanitized errors (no secrets or sensitive paths),
  - operation IDs with status polling so client disconnects never abandon or duplicate in-progress switches,
  - socket, parent directory, registry, staging store, and backend management credentials strictly excluded from all sandbox mounts.
- Add thin management subcommands to `cmd/bob` (dispatched before constructing a standalone runtime):
  - `bob adapters status`
  - `bob adapters verify <manifest>`
  - `bob adapters promote <manifest-sha256> --expected-generation <n>`
  - `bob adapters rollback --expected-generation <n>`
  - `bob adapters history`
- **Hard security boundary:** Never expose adapter promotion or rollback through Besedka chat messages, LLM tools, or ordinary `bob -p` invocations.

---

## Milestone 7E (`serving-backend-integration`)

Keep deployment lifecycle outside the generic chat-client interface via a typed capability-based contract:

```go
type AdapterBackend interface {
    Inspect(ctx context.Context) (ServerState, error)
    Prepare(ctx context.Context, spec DeploymentSpec) (Binding, error)
    Verify(ctx context.Context, binding Binding) error
    Activate(ctx context.Context, binding Binding) error
    Observe(ctx context.Context) (ObservedState, error)
    Retire(ctx context.Context, binding Binding) error
}
```

- `ServerState` explicitly advertises `ArtifactFormat`, `DynamicLoad`, `PerRequestSelect`, `GlobalScaleSwitch`, `ConcurrentResidency`, and `ServerIdentity`. `Prepare` returns typed `requires_staging` or `unsupported` errors instead of silently downgrading guarantees.
- **Trusted serving inventory:** Upgrade [`internal/llm/probe.go`](../../../internal/llm/probe.go) so `/models` HTTP 200 and synthetic smoke tests alone never prove resident weights. Require a trusted serving inventory or launch record binding the running server instance to executable build, base digest, quantization, adapter digests, and startup arguments (`base.serving_gguf_sha256 == compatibility.tested_base_gguf_sha256 == actual_served_base_digest` for GGUF deployments).

| Backend Mode | Artifact | New Adapter? | Cutover Behavior | Status in Track |
| --- | --- | --- | --- | --- |
| `llama-server` (`preloaded`) | GGUF | Preloaded `--lora` slots only | Discover via `GET /lora-adapters`, apply full scale vector via `POST /lora-adapters` (explicitly zeroing unrelated slots), read back + smoke; drained admission barrier (zero Bob daemon restart) | **Implemented** |
| `llama-server` (`blue_green`) | GGUF | Yes (second server) | Verify second instance + atomic `PrimaryBinding` swap + drain old instance; true continuous admission when host RAM fits two servers | **Implemented** |
| `llama-server` (`supervised_recycle`) | GGUF | Yes (single-host constrained RAM) | Typed external supervisor contract (`stop`, `start(spec)`, `status`) with drain-before-stop, abort on drain timeout, fresh instance-ID check, and exact prior launch-spec rollback | **Contract only** (process helper external; optional helper deferred to `[B-017]`) |
| `vLLM` (`peft_runtime`) | PEFT dir | Yes (`POST /v1/load_lora_adapter`) | Load under immutable digest-derived unique model name, smoke-test exact model name, atomic `PrimaryBinding` swap, keep prior resident for rollback & in-flight runs; requires separate vLLM compatibility evidence | **Implemented** |

- Update [`eval/LOCAL_SERVING.md`](../../../eval/LOCAL_SERVING.md) with operator runbooks for all supported modes (including manual single-host `llama-server` recycle workflow until `[B-017]` ships).
- Real-backend integration tests run in an isolated environment using explicit **test-only trust roots** that cannot be enabled via production promotion flags.

---

## Milestone 7F (`candidate-qualification`)

Independent scientific qualification track (decoupled from `7C`–`7E` engineering completion):

- Evaluate existing dev baselines (`obs_34_nopro`, `obs_34_nopro_lowhs`, plus any `7A.5` format-anchoring ablation) on the complete `7A` + `7B` development suite with symmetric `max_tokens`, timeouts, and `>=95%` coverage.
- Freeze exactly one candidate, rubric, `v2` policy digest, and disjoint `train_acceptance` cohort before running single-use `eval_seal`.
- Record exact sealed outcome (`PASS` / `FAIL` / `INCONCLUSIVE`) in [`eval/peso/RESULTS.md`](../../../eval/peso/RESULTS.md). Failed sealed runs stay closed; never rerun acceptance or tune on held-out tasks.
- **Conditional recovery rule:** Any future SafeMERGE variant, `[B-014]` (`blackbox-es-adapter-search`) experiment, or Slow LoRA slot unmasking requires a concrete failure to remediate, must compare against both `nopro` baselines, Base, and predecessor on dev across both skills (`module_exact`, `audit_exact`, `strict_pass`), general retention, and `[B-011]` execution integrity, must emit a newly identified immutable manifest with explicit `parents[]` lineage, and must pass the same frozen `v2` gates on a fresh disjoint cohort.

---

## Security & Integrity Invariants

1. **No promotion of ineligible bundles:** Never allow automatic or manual production promotion of `PENDING`, `FAIL`, `INCONCLUSIVE`, dev-only, unsupported-policy, single-cycle-only, or incomplete-evidence artifacts.
2. **Immutable sealed manifests:** Never store mutable lifecycle state inside `adapter_manifest.json` or rewrite sealed manifests when staging files.
3. **No label-only trust:** Never trust `adapter_id`, filename, endpoint label, or HTTP 200 `/models` alone as proof of resident weights.
4. **Single lifecycle writer:** Enforce daemon-level exclusive locking; never allow concurrent independent writers to mutate a shared serving backend.
5. **No silent fallback:** Never silently fall back to an unverified base model or escalate to Tier 2 after server restart, adapter disappearance, or ambiguous reconciliation.
6. **Pin-safe retention:** Never garbage-collect `lora_fast_active`, `lora_fast_prev`, staged artifacts, or run-pinned deployments.
7. **Strict evaluation hygiene:** No acceptance reruns after failure, no asymmetric timeout repair, no held-out tuning, and no threshold relaxation to pass existing candidates.
8. **No production bypass flags:** Test trust roots for real-backend integration suites must remain strictly unreachable from production promotion paths.
