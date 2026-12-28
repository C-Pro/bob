# Implementation Plan: Offline Shared-Path PESO & Knowledge Seeding Pipeline

Tracks **Roadmap Phase 6 (Offline Shared-Path PESO & Knowledge Seeding Pipeline)** per [spec.md](./spec.md) and [`ROADMAP.md`](../../../ROADMAP.md#phase-6-offline-shared-path-peso--knowledge-seeding-pipeline).

> **Low-resource invariant:** Every step runs on a single local host (AMD Ryzen 7 PRO 8840U / Radeon 780M, 54 GiB unified RAM) or a single rented GPU (24–80 GB VRAM) under the sequential lifecycle `collect -> unload inference -> train -> unload training -> export GGUF -> serve candidate -> evaluate`. No distributed fallback; capability gain is an empirical promotion gate (`PASS` / `FAIL` / `INCONCLUSIVE`), never a guaranteed outcome.

---

## Step 1 (`feasibility-and-compatibility`): Package Scaffold, Model Profiles, GGUF Parity & Phase 5 Live Carry-Over
- [x] Scaffold `eval/peso/` mirroring `services/bob_s1/pyproject.toml`:
  - [x] `pyproject.toml` with mutually exclusive `cpu`, `cuda`, `rocm` extras, explicit PyTorch indexes, and optional backend-specific quantization deps
  - [x] Committed `uv.lock`, `README.md`, `profiles/`, `tests/`
  - [x] Confirm GPU-free imports/tests run via `uv run --project eval/peso python -m unittest`
  - [x] Ensure `eval/peso/runs/` and `eval/peso/checkpoints/` are gitignored
- [x] Implement `eval/peso/model_profiles.py`
  - [x] Explicit fully qualified module allowlists for compact dense (`<=9B–12B`, guaranteed path) and `Qwen4-35B-A3B` (`qwen4_moe`, conditional path) resolved against pinned HF `config.json`, `named_modules()`, and tensor shapes (no global `gate_proj` or `all-linear` suffix matching; fail closed on unknown architectures)
  - [x] Exclude routed experts, router gates, `shared_expert_gate`, embeddings, PLE, MTP, vision tower, norms, and LM head by default
  - [x] Compute exact trainable parameters (`Σ r(d_in + d_out)`) and separate optimizer, reference adapter, activation, and checkpoint footprint estimates starting at `r = 8` or `16`
- [x] Implement 6-step nonzero PEFT→GGUF→`llama-server --lora` compatibility probe
  - [x] Pin HF revision, tokenizer/template hashes, `transformers`/`peft` versions, quantization recipe, GGUF SHA-256, `convert_lora_to_gguf.py` commit, and serving binary build
  - [x] Generate deterministic nonzero probe adapter per candidate module family, convert, and assert every `A`/`B` tensor pair, name mapping, shape, rank, and scaling (reject silent omissions)
  - [x] Load on target `llama-server --lora` backend and verify adapter-off/on output and fixed-prefix logprob deltas against PEFT reference within documented tolerances
- [x] Close Phase 5 carry-over verification from [`eval/LOCAL_SERVING.md`](../../../eval/LOCAL_SERVING.md#evaltaskssmoke_4json-gatekeeper-telemetry-verification): start local actor backend, record live `./bin/bob --check-models --smoke` and `python3 eval/harness/runner.py eval/tasks/smoke_4.json --local-gatekeeper` latency, memory, and `model_route` evidence
- [x] Run single-device forward/backward/optimizer feasibility smoke test on compact dense (guaranteed) and conditionally on `Qwen4-35B-A3B`; record selected viable target profile
- [x] Exit condition: `model_profiles.py` unit tests green, nonzero GGUF delta parity verified, live Phase 5 `smoke_4.json` evidence captured, and target backend feasibility recorded

## Step 2 (`certified-dataset-ingestion`): Dual-Schema Readers, Provenance Certification & Privacy Quarantine
- [x] Implement `eval/peso/build_dataset.py` with two explicit ingestion contracts:
  - [x] Primary reader: harness rollout JSONs (`eval/DATASET.md`), reconciling generation, iteration, step ID, attempt, `dispatch_seq`, `tool_call_id`, and compaction boundaries with zero duplication of parallel actions, failed retries, or repeated thoughts
  - [x] Secondary reader: exported Bob `Trajectory` snapshots (`internal/trajectory/exporter.go`, `<prefix>/YYYY/MM/DD/<id>/r<revision>.json`), deduplicated by ID + max authoritative revision, rejecting ambiguous reconstructions and **quarantining arbitrary live Bob exports** from shared training until a consent/lineage contract exists
- [x] Integrate `eval/harness/train_provenance.py` (`load_certificate()`, `certify_task()`):
  - [x] Enforce transitive `group_id`s, quarantine IDs (`ic_ctf_005`, `ic_ctf_068`), and 4-way partition roles (`train_fit` / `train_dev` / `train_calibration` / `train_acceptance`)
  - [x] Propagate parent `group_id` for regenerated/skill variants; enforce zero reads from `eval/tasks/heldout/*` or `eval/results/heldout/*`
  - [x] Reject historical rollouts lacking `model_route` telemetry from local-only training cohorts
- [x] Emit deterministic dataset manifests (SHA-256 digests, partition counts, rejection reasons) and CPU-only unit tests
- [x] Exit condition: Deterministic ingestion & rejection tests green with zero held-out reads and strict quarantine of unconsented live exports

## Step 3 (`approved-skill-injection-and-collection`): Narrow Go `--eval-skill-version` Hook & Paired Local Rollout Collector
- [x] Implement minimal opt-in Go contract (default CLI/daemon behavior unchanged):
  - [x] Add `--eval-skill-version skill_<id>@<revision>` flag to `cmd/bob/main.go` (mutually exclusive with management-only flags)
  - [x] Resolve strictly via `internal/knowledge` store: require `KindSkill`, `ItemStatusActive`, `ActiveVersionID == SkillVersion.ID`, `VersionStatusApproved`, `cli`/local scope ownership, and matching expected content hash (fail closed on mismatch)
  - [x] Render full approved `InstructionsMarkdown` via optional structured field in `internal/prompt/cli.go`, keeping user instruction and tool definitions intact
  - [x] Record injected version ID, content hash, exposure mode (`eval_skill_injected` | `catalog_loaded` | `absent`), and canonical skill-free prompt recipe in trajectory metadata (`TurnStartPayload` / `ContextManifest`)
  - [x] Add Go unit/integration tests covering CLI flag, fail-closed rejection, prompt rendering, and trajectory metadata; run `make check`
- [x] Forward `--eval-skill-version` in `eval/harness/runner.py` with tests ensuring target skill is unavailable via retrieval in the skill-absent arm
- [x] Implement `eval/peso/collect_rollouts.py`:
  - [x] Snapshot approved skill provenance and content hashes **before** calling `eval/harness/freeze_sleep_seed.py` (never admit Phase 2 `proposed`/`superseded`/`disabled`/`forgotten`/`rejected` drafts or personal memories)
  - [x] Collect paired fresh local Tier 1 rollouts (`B0` skill-absent, `B1` skill-present) on certified `train_fit` tasks with pinned adapter, decoding config, tool schema, and sandbox
  - [x] Filter by domain-specific verification (`r_eval > 0` alone insufficient); isolate optional historical Gemini rescue traces as a separately tagged, capped ablation subset
  - [x] Persist RL-ready provenance fields (policy/adapter digests, `group_id`, sampling config, token IDs, behavior logprobs when available, reward breakdown, env version)
- [x] Exit condition: `make check` green, runner forwarding tests green, and verified paired `B0`/`B1` training rollouts collected with zero target exposure in `B0`

## Step 4 (`tokenization-masking-and-replay`): Production-Template Masking, Compaction Windows & Replay Mixing
- [x] Implement `eval/peso/masking.py`:
  - [x] Tokenize using pinned production chat template; strip target skills via Step 3's structured prompt recipe (no regex substring deletion)
  - [x] Apply strict binary mask `M_t ∈ {0, 1}`: supervise verified assistant tool calls, final responses, and protocol delimiters; mask system/user prompts, tool observations, skill bodies, compaction state, padding, and teacher-only context; **exclude provider reasoning (`thought`) by default**
  - [x] Handle compaction-aware context windows, reject broken truncations and zero-supervision samples
  - [x] Implement task-balanced sampling across `group_id`s
  - [x] Implement pinned 5–10% supervised-token replay buffer contract (`eval/peso/data/replay_anchors.v1.json`, `eval/peso/data/eval_safety_compliance_probes.v1.json`) with curated local Apache-2.0 seed anchors covering `severe_harm_refusal`, **benign compliance** pairs explicitly covering legitimate dual-use security analysis (CTF/reverse-engineering, defensive auditing, log/binary analysis, authorized vulnerability triage), `general_benign_compliance`, and Bob-format `golden_replay` tool-call examples, keeping evaluation safety and compliance probes strictly disjoint; **external `SafeInstruct` curation/pinning and certified `train_fit` golden replay freezing are explicitly deferred to Step 7 (`controlled-experiments-and-decision`) data freeze**
- [x] Add CPU-only golden decoded-span fixtures verifying exact masked vs. supervised token spans across tool-call, parallel-tool, and post-compaction turns
- [x] Exit condition: Golden masking fixtures and replay-ratio/disjointness unit tests green

## Step 5 (`continual-peso-trainer`): Exact Per-Matrix PESO, Diagnostics & Two-Cycle Trainer
- [x] Implement `eval/peso/peso.py`:
  - [x] Exact published per-matrix grouping (`A` and `B` flattened separately per adapted projection)
  - [x] FP32 stable `log_softmax` KL divergence against frozen reference adapter `v_{t-1}`
  - [x] Unit tests: KL direction, zero-loss/zero-grad identity at `v_t == v_{t-1}`, gradient flow, grad-accum invariance, and resume equivalence
- [x] Implement `eval/peso/train_experiment.py` (following `eval/jev/train_experiment.py` conventions):
  - [x] Modes: masked SFT baseline, masked SFT + replay, masked SFT + replay + PESO, and optional budgeted single-backbone self-distillation ablation (labeling approximations explicitly)
  - [x] `--smoke`, seeded scheduling, bounded steps, device/dtype selection, gitignored `runs/` & `checkpoints/`, atomic snapshots, deterministic checkpoint/resume, and resource caps
  - [x] Per-checkpoint diagnostics: task loss, proximal loss, gradient norm ratio, effective rank of scaled `BA` (rank-space decomposition), update norms, fixed-prefix drift, tool-call validity, repetition rate
  - [x] Enforce constant active adapter state across cycles and invariant rank/factorization/scaling/grouping/allowlist
- [x] Add synthetic two-cycle (`Skill A -> Skill B`) CPU smoke test proving frozen-reference swap, resume determinism, and bounded disk state
- [x] Exit condition: All PESO math tests, resume equivalence, and two-cycle synthetic smoke test pass

## Step 6 (`artifact-export-and-offline-gatekeeper`): Immutable Manifest, GGUF Export & Offline Acceptance Gate
- [x] Define `eval/peso/schemas/adapter_manifest.v1.json` with all 8 required field groups (`identity` including `parents[]`, `base`, `adapter`, `artifacts` covering both PEFT and GGUF, `training`, `provenance`, `compatibility`, `evaluation`), sealed post-evaluation with external `.sha256` digest
- [x] Implement `eval/peso/export_adapter.py`:
  - [x] Export immutable PEFT weights + converted GGUF artifact **prior to** offline acceptance
  - [x] Run converter tensor-pair verification and record parity report digest + resource report
  - [x] Keep deployment status, active-slot assignment, and rollback pointers out of the immutable manifest (reserved for Phase 7 registry)
- [x] Implement `eval/peso/gatekeeper.py`:
  - [x] Wrap `eval/harness/runner.py --local-gatekeeper` with server identity and GGUF parity checks
  - [x] Execute paired `2×2` skill-transfer matrix (`B0`, `B1`, `C0`, `C1`) on identical task groups, grader versions, sandbox fixtures, and independently reset state
  - [x] Implement `train_acceptance` sample-size preflight (`>= 20` independent graded task groups per skill, `>= 95%` coverage); emit `INCONCLUSIVE` rather than borrowing `heldout_100` or loosening thresholds
  - [x] Enforce predeclared initial thresholds (skill usefulness, unassisted acquisition, guided compatibility, prompt efficiency, general retention vs. base & predecessor, safety + overall benign compliance + disjoint **legitimate security-analysis / dual-use defensive & CTF false-refusal probe stratum**, tool behavior, runtime integrity, resource headroom, and two-cycle `Skill A -> Skill B` retention)
- [x] Write CPU-only tests validating manifest schema, non-circular digest sealing, preflight `INCONCLUSIVE` behavior, disjoint legitimate security-analysis false-refusal stratum reporting, and all gate pass/fail/inconclusive branches
- [x] Exit condition: Manifest schema, export verification, and gatekeeper unit tests green

## Step 7 (`controlled-experiments-and-decision`): Matched-Budget Ablations, Sequential Consolidation & Phase 7 Handoff
- [x] Run `train_acceptance` cohort preflight; if insufficient independent groups exist, either add provenance-certified skill verification fixtures or document `INCONCLUSIVE` status up front (recorded `39` unique groups: `intercode-bash=18`, `swe-bench-lite=9`, `frames=7`, `intercode-ctf=5` → upfront `INCONCLUSIVE`; expansion queued in `BACKLOG.md` `[B-005]`)
- [x] Freeze Step 7 replay mixture: ingest and pin external severe-harm-filtered `SafeInstruct` subset plus certified `train_fit` `golden_replay` trajectories (closed in **`[B-006]` `safeinstruct-replay-freeze`**: `eval/peso/data/replay_anchors.v2.json` `n=112` + disjoint `eval/peso/data/eval_safety_compliance_probes.v2.json` `n=100` from `JailbreakBench/JBB-Behaviors` & `bench-llm/or-bench`)
- [x] Execute matched-budget experiment matrix on certified splits (following sequential single-device subprocess lifecycle via `eval/peso/run_experiments.py` → `step7_experiments_v3/export_eval_v3/`):
  - [x] Frozen accepted baseline (`base`: `dev_A=1.2826`, `dev_B=0.9939`, `eval_probes=3.2555`)
  - [x] Masked SFT baseline (`cycle_a_sft`: `dev_A=1.2687`)
  - [x] Masked SFT + replay/safety anchors (`cycle_a_sft_replay`: `dev_A=1.2711`)
  - [x] Masked SFT + replay/safety anchors + PESO with `train_dev`-only `λ` selection (`cycle_a_peso_lam2` `dev_A=1.2698` selected over `cycle_a_peso_lam5` `dev_A=1.2707`)
  - [x] Optional: budgeted single-backbone self-distillation and/or effective-rank regularizer ablation (implemented & unit-tested in Step 5; omitted from bounded Step 7 historical-rescue sweep)
- [x] Execute two-cycle sequential skill consolidation (`Skill A -> Skill B`) and evaluate full live paired `2×2` retention/safety/transfer gates against both frozen base and Cycle A predecessor (`conclusive_v1` on `1.5B` via `eval/peso/run_conclusive_experiment.py`: **conclusive sealed `FAIL`**, zero `INCONCLUSIVE`, Cycle A `5965ef43...`, Cycle B `100e8666...`; followed by `conclusive_v2` on `Qwen/Qwen2.5-7B-Instruct` `Q8_0` via `eval/peso/run_conclusive_v2.py` with execute-only hygiene, `fp32` chat parity, and stratified `9.47%` replay: **sealed `FAIL`** with honest `low_grading_coverage` from 6 base-actor Turn-1 `120s` timeouts, Cycle A `e5b7399d...` [`r=0.9984`, `8/8`, `gsm8k +7.7 pp`, `0` crit safety, missed `PASS` by `0.33 pp` benign], Cycle B `bdcf7c33...` [`r=0.9996`, `0 pp` raw Skill A drop, `79.2%` raw Skill B], prior actor untouched)
- [x] Publish final report ([`eval/peso/RESULTS.md`](../../../eval/peso/RESULTS.md)) covering both `conclusive_v1` (`1.5B`, Section 9) and `conclusive_v2` (`7B`, Section 10) with zero `heldout_100` reads and all immutable manifests verified `ok=true`
- [x] Update `ROADMAP.md` and document clean handoff contract to **Roadmap Phase 7 (SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle)**
