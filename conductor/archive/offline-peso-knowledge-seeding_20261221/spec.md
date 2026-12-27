# Specification: Offline Shared-Path PESO & Knowledge Seeding Pipeline

## Overview, Motivation & Low-Resource Constraints

This track implements **Roadmap Phase 6 (Offline Shared-Path PESO & Knowledge Seeding Pipeline)** ([`ROADMAP.md`](../../../ROADMAP.md#phase-6-offline-shared-path-peso--knowledge-seeding-pipeline)), building on archived **Roadmap Phase 5 (`local-actor-tiered-router_20261220`)** ([spec](../../archive/local-actor-tiered-router_20261220/spec.md)) and **Roadmap Phase 2 (`non-parametric-sleep_20261202`)** ([spec](../../archive/non-parametric-sleep_20261202/spec.md)).

The objective is a reproducible, resource-bounded, single-device offline continual learning pipeline (`eval/peso/`) that consolidates recurring tool-calling behaviors and mature approved procedural skills into a single evolving LoRA adapter—without degrading general capability, tool reliability, or safety alignment.

### Low-Resource Hardware Boundary

- **Target hardware:** Local AMD Ryzen 7 PRO 8840U / Radeon 780M (ROCm + Vulkan, 54 GiB unified RAM) or a single rented GPU (24–80 GB VRAM).
- **Strictly out of scope:** Pretraining, full-model continual fine-tuning, multi-GPU / distributed training, distributed inference, and simultaneous local serving + training on one host.
- **Empirical promotion mindset:** Capability improvement is an **empirical promotion criterion**, never a guaranteed engineering deliverable. A reproducible pipeline whose candidate run returns `FAIL` or `INCONCLUSIVE`—leaving the previous accepted adapter untouched—is a valid engineering completion.

---

## Continual Learning Research Alignment (2025–2026)

This spec incorporates a December 2026 review of continual learning literature and peer review with Codex (`gpt-6.3-astra`):

| Paper / Paradigm | Core Finding | Phase 6 Design Decision |
| --- | --- | --- |
| **PESO** (`arXiv:2510.25093v3`, ICLR 2026) | Single evolving LoRA anchored by weight-space per-matrix group softmax-KL proximal regularization ($O(1)$ active adapter state, zero extra forward passes). Evaluated on generative recommendation. | Keep exact per-matrix (`A` and `B` separately) FP32 softmax-KL as the primary regularizer; validate transfer to tool-using agents via matched-budget ablations. |
| **Skill-to-LoRA (`S2L`)** (`arXiv:2606.16769`, ACL ARR 2026) & **`FST-distill`** (`arXiv:2605.12484`) | Synthesizes skill-guided demonstrations offline and internalizes procedural behaviors into LoRA adapters so verbose `SKILL.md` bodies can be omitted at runtime. | Adapt to Bob's single evolving adapter via **verified skill-guided self-rollout SFT**. Do **not** label cached skill-present demonstrations stripped at train time as true on-policy SDFT (conditioning mismatch + cache staleness). |
| **SDFT** (`arXiv:2601.19897`), **iSDFT** (`arXiv:2609.24646`), & **Denser ≠ Better** (`arXiv:2607.01763`) | On-policy demonstration-conditioned self-teaching reduces forgetting vs. off-policy SFT, but dense token-level distillation can still cause forgetting, formatting amplification, and collapse without information budgeting and frozen-base anchoring. | Avoid naive off-policy SFT on weaker cloud traces (`gemini-3.5-flash-lite`, `32.3%` graded train pass vs. Qwen4's `73.5%` on `heldout_100`—while establishing true paired rates on `train_fit`). Treat single-backbone budgeted self-distillation as an optional ablation with explicit approximation labels for fixed-KL/top-$k$ variants. |
| **Effective Rank Utilization** (Sawada & Goyal 2026, `arXiv:2611.17191`) | Standard LoRA updates often underutilize nominal rank, harming the learning-forgetting frontier. | Log effective rank of scaled $BA$ updates (computed in small rank-space decompositions) every checkpoint; reserve an effective-rank regularizer for optional ablation. |
| **MoE Routing Skew** (`MoE-Sieve`, `arXiv:2603.24044`) | Adapting rarely activated ("cold") routed experts adds gradient noise and seed instability. | Freeze all routed experts, router gates, and `shared_expert_gate`. Explicitly acknowledge that freezing routers blocks direct router weight updates while upstream hidden-state shifts can still alter expert selection. |
| **Doc-to-LoRA / Text-to-LoRA** (`arXiv:2602.15902`, `arXiv:2506.06105`) | Hypernetwork adapter generators require large-scale multi-task meta-training. | **Excluded** (out of low-resource scope). |
| **Nested Learning** (`arXiv:2512.24695`) | Reframed continuum-memory / self-modifying sequence architectures require pretraining changes. | **Excluded** (out of low-resource scope). |
| **CISPO RL** (`arXiv:2506.13585`) | True importance-sampled RL requires matching behavior-policy logprobs; online serving + training is infeasible on one host. | **Deferred** to Roadmap Phase 8 (Sandbox Dreaming & Synthetic Rehearsal) or a follow-up track; mandatory 90/10 split removed. Persist RL-ready provenance now without mislabeling offline weighted SFT as CISPO. |

---

## Scope Boundary (Phase 5 Carry-Over vs. Phase 6 vs. Phase 7 vs. Phase 8)

- **Carried over from Phase 5 (`local-actor-tiered-router_20261220`):**
  - [`eval/LOCAL_SERVING.md`](../../../eval/LOCAL_SERVING.md#evaltaskssmoke_4json-gatekeeper-telemetry-verification) notes that live local-server `smoke_4.json` latency, memory, and `model_route` capture remain outstanding because no local inference daemon ran during Step 6 verification. Phase 6 Step 1 (`feasibility-and-compatibility`) closes this gap alongside live `--lora` delta parity probing.
- **In scope for Phase 6 (`offline-peso-knowledge-seeding_20261221`):**
  - `eval/peso/` Python package with mutually exclusive `cpu` / `cuda` / `rocm` dependency extras and committed `uv.lock`.
  - Architecture-aware model profiles, exact parameter/footprint accounting, nonzero PEFT→GGUF→`llama-server --lora` delta parity probes, and single-device training feasibility gate.
  - Certified dataset ingestion for both harness rollouts (`eval/DATASET.md`) and exported Bob snapshots (`internal/trajectory/exporter.go`, quarantined until consent/lineage contract exists).
  - Narrow, opt-in Go CLI flag `--eval-skill-version skill_<id>@<revision>` for deterministic approved-skill body injection with structured provenance (default CLI/daemon behavior 100% unchanged).
  - Paired local rollout collection (`B0`/`B1`) and approved-skill provenance snapshotting.
  - Production-template tokenization, strict binary masking (excluding provider reasoning by default), compaction-aware windowing, safety + benign-compliance + golden replay mixing.
  - Single-device PESO trainer (`A`/`B` per-matrix FP32 softmax-KL), diagnostics, deterministic checkpoint/resume, and two-cycle sequential consolidation (`Skill A -> Skill B`).
  - Optional budgeted single-backbone self-distillation ablation.
  - Immutable `adapter_manifest.v1.json` (PEFT + converted GGUF + digests + reports) and offline `eval/peso/gatekeeper.py` enforcing the `2×2` skill-transfer matrix and two-cycle continual retention gate.
- **Deferred / out of scope (Phase 7 & Phase 8):**
  - Automated `SafeMERGE` layer-wise recovery, modular multi-slot unmasking & synaptic pruning, live `/v1/load_lora_adapter` hot-reload, and mutable deployment/rollback registry — reserved for **Roadmap Phase 7 (SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle)**.
  - Sandbox dreaming and on-policy CISPO RL — reserved for **Roadmap Phase 8 (Sleep-Inspired Sandbox "Dreaming" & Synthetic Rehearsal)** or a dedicated RL follow-up track.
  - Training on arbitrary live Bob DM/chat exports (`export_approved` authorizes export only, not shared-weight training).

---

## Section 1 — Repository Package Layout & Single-Device Sequential Lifecycle (`eval/peso/`)

```text
eval/peso/
├── pyproject.toml                   # Mirrors services/bob_s1/pyproject.toml (cpu|cuda|rocm extras)
├── uv.lock
├── README.md
├── profiles/                        # Versioned model-profile allowlists (compact dense, qwen4_moe)
├── schemas/
│   └── adapter_manifest.v1.json     # Immutable Phase 6 -> Phase 7 handoff schema
├── model_profiles.py                # Allowlist resolver, param/VRAM accounting, GGUF parity probe
├── build_dataset.py                 # Dual-schema ingestion, provenance certification, quarantine
├── collect_rollouts.py              # Pre-freeze skill snapshot, paired B0/B1 local rollout collector
├── masking.py                       # Production-template tokenization, binary mask, replay mixer
├── peso.py                          # Exact per-matrix (A/B) FP32 softmax-KL proximal regularizer
├── train_experiment.py              # Masked SFT / PESO / optional self-distill trainer + resume
├── export_adapter.py                # Immutable PEFT + GGUF export, parity check, manifest sealing
├── gatekeeper.py                    # Offline 2x2 skill-transfer, retention, safety & resource gate
└── tests/                           # CPU-only unit & golden-fixture tests
```

- **Dependency hygiene:** Mirror [`services/bob_s1/pyproject.toml`](../../../services/bob_s1/pyproject.toml) with mutually exclusive `cpu`, `cuda`, and `rocm` extras, explicit PyTorch indexes, and a committed `uv.lock`. Keep quantization packages optional and backend-specific; never infer CUDA QLoRA availability from ROCm serving success.
- **Invocation & reuse:** Run from repo root via `uv run --project eval/peso python -m eval.peso.<module>`. Reuse [`eval/harness/train_provenance.py`](../../../eval/harness/train_provenance.py), [`eval/harness/runner.py`](../../../eval/harness/runner.py), and [`eval/harness/freeze_sleep_seed.py`](../../../eval/harness/freeze_sleep_seed.py) directly.
- **Conventions:** Keep dataset inspection, manifest validation, and unit tests runnable without GPU dependencies. Follow [`eval/jev/train_experiment.py`](../../../eval/jev/train_experiment.py) conventions for `--smoke`, seeded scheduling, bounded steps, gitignored `runs/` and `checkpoints/`, atomic snapshots, and resume state—while keeping actor training code strictly separate from Jev's decision objectives.
- **Mandatory single-device sequential lifecycle:**
  ```text
  collect -> unload inference -> train -> unload training -> export GGUF -> serve candidate -> evaluate
  ```

---

## Section 2 — Architecture-Aware Model Profiles, GGUF Parity & Hardware Feasibility Gate (`model_profiles.py`)

Resolve LoRA target modules using pinned Hugging Face `config.json`, actual `named_modules()`, tensor shapes, and an **explicit allowlist of fully qualified module paths**. Never use global suffix matches such as `gate_proj` or `all-linear`.

| Profile | Status | Initial Candidates | Optional Expansion |
| --- | --- | --- | --- |
| **Compact dense (`<=9B–12B`)** | **Guaranteed local engineering path** | Verified attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) | Verified dense FFN projections |
| **Qwen4 hybrid MoE (`Qwen/Qwen4-35B-A3B`, `qwen4_moe`)** | **Conditional on measured feasibility** | Full-attention QSA projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, 10 layers) | Verified `shared_expert.{gate_proj,up_proj,down_proj}` (distinct from `shared_expert_gate`), then compatible `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` (30 Gated DeltaNet layers) **only** if converter + runtime parity passes |
| **Unknown architecture** | **Fail closed** | Reject | Requires explicit new profile |

- **Default exclusions:** Routed experts (`experts.*`), router gates, `shared_expert_gate`, embeddings, PLE N-gram table, MTP head, vision tower, normalization layers, and LM head.
- **Unsupported legacy claims removed:** Do **not** assume identical gradient covariance to dense training, fixed `~85%` optimizer-memory savings, or fixed `50–80 MB` checkpoints.
- **Rank & footprint accounting:** Start at rank `r = 8` or `16`; expand only after measuring capacity and memory. Compute exact trainable parameters via $\sum r(d_{\text{in}} + d_{\text{out}})$ and report optimizer, frozen reference adapter, activation, and checkpoint footprints separately.

### 6-Step Compatibility Preflight (Prerequisite Before Any Full Training Run)

1. Pin HF model ID & revision, tokenizer/chat template hashes, `transformers` / `peft` versions, quantization recipe, serving GGUF SHA-256, `llama.cpp` converter commit, and `llama-server` / `lemond` build.
2. Generate a deterministic, nonzero probe adapter for each candidate module family.
3. Convert using the pinned `convert_lora_to_gguf.py`.
4. Verify every expected `A`/`B` tensor pair, name mapping, shape, rank, and scaling factor; reject silent omissions.
5. Load on the actual target `llama-server --lora` backend; compare adapter-off vs. adapter-on outputs and fixed-prefix log probabilities against PEFT reference deltas within documented quantization tolerances (HTTP 200 or Bob's operator-asserted `adapter_id` telemetry alone never proves loaded weights).
6. Reject unsupported profiles or explicitly narrow the compatible target allowlist before training.

### Hardware Feasibility Gate

A 35B model in BF16 requires ~65 GiB for weights alone before training overhead; sparse activation does not eliminate frozen-weight residency, and GGUF serving does not prove PyTorch QLoRA feasibility. Require a measured single-device forward/backward/optimizer smoke test reporting peak VRAM/unified RAM, throughput, and headroom. Compact dense is the guaranteed engineering path; Qwen4 training proceeds only if this gate passes with zero distributed fallback.

---

## Section 3 — Certified Dataset Ingestion, Provenance & Approved-Skill Bridge (`build_dataset.py`)

### Two Explicit Ingestion Contracts

| Input Source | Repository Contract | Phase 6 Handling |
| --- | --- | --- |
| **Harness rollout JSON** | [`eval/DATASET.md`](../../../eval/DATASET.md#42-rollout-json-schema-evalresultstask_idjson) (`{benchmark_reward, grading_status, resolved, trajectory: {run, trajectory, steps, events, compactions}}`) | **Primary certified training source.** Reconcile generation, iteration, step ID, attempt, `dispatch_seq`, `tool_call_id`, and compaction boundaries without duplicating parallel actions, failed retries, or repeated thoughts. |
| **Exported Bob snapshot** | [`internal/trajectory/exporter.go`](../../../internal/trajectory/exporter.go#L71-L95) (single `Trajectory` JSON at `<prefix>/YYYY/MM/DD/<id>/r<revision>.json`) | Deduplicate by ID and highest authoritative revision. Because exported `Trajectory` lacks full event streams and original `tool_call_id`s, reject ambiguous reconstructions (never fabricate missing reasoning/tool calls/context). **Quarantine arbitrary live Bob exports from shared adapter training** until a dedicated training-consent and lineage contract exists. |

### Provenance & Partitioning

- Reuse [`eval/harness/train_provenance.py`](../../../eval/harness/train_provenance.py) directly: call `load_certificate()` and `certify_task(task_id, certificate, record)`.
- Preserve transitive identity groups (`group_id`) and quarantined IDs (`ic_ctf_005`, `ic_ctf_068`).
- Strict partition roles: `train_fit` (optimization), `train_dev` (hyperparameter/checkpoint selection), `train_calibration` (threshold calibration), `train_acceptance` (frozen acceptance evaluation).
- Regenerated demonstrations and skill variants inherit their parent task's `group_id`.
- Zero reads from `eval/tasks/heldout/*` or `eval/results/heldout/*`.
- Historical rollouts lacking `model_route` telemetry cannot qualify as verified local-only rollouts.
- `export_approved = true` authorizes object export only—never shared-weight incorporation of private content.

### Approved-Skill Bridge (`internal/knowledge/models.go`)

Require **all** of the following before a skill revision is eligible for seeding or evaluation:
- `KnowledgeItem.Kind == KindSkill`
- `KnowledgeItem.Status == ItemStatusActive`
- `KnowledgeItem.ActiveVersionID == SkillVersion.ID`
- `SkillVersion.Status == VersionStatusApproved`
- Valid `ContentHash`, revision, provenance, authorized scope, and explicit eligibility for shared training.

Capture skill provenance **before** invoking [`eval/harness/freeze_sleep_seed.py`](../../../eval/harness/freeze_sleep_seed.py) (which strips `sleep_proposals` lineage). Phase 2 (`non-parametric-sleep_20261202`) `proposed`, `superseded`, `disabled`, `forgotten`, or `rejected` items—as well as personal memories and chat-specific knowledge—must **never** enter shared adapter training.

---

## Section 4 — Narrow Go CLI Integration & Paired Rollout Collection

Existing prompt assembly in `internal/cli/runner.go` and `internal/prompt/cli.go` only injects bounded catalog summaries (20 entries / 3,072 bytes), relying on the model to call `load_skill`. That verifies natural retrieval availability, not deterministic skill-body exposure.

### Minimal Go Integration Contract (Default Behavior 100% Unchanged)

1. Add opt-in CLI flag `--eval-skill-version skill_<id>@<revision>` in `cmd/bob/main.go` (mutually exclusive with management-only flags) and forward it from `eval/harness/runner.py`.
2. Resolve the requested version strictly through `internal/knowledge`: require active item, exact approved active revision, `cli`/local scope ownership, and matching expected content hash. **Fail closed** on any mismatch.
3. Render the complete approved `InstructionsMarkdown` via an optional structured prompt field in `internal/prompt/cli.go`, separate from the user instruction and preserving standard tool definitions.
4. Record injected version ID, content hash, and exposure mode (`eval_skill_injected` | `catalog_loaded` | `absent`) in structured trajectory metadata (`TurnStartPayload` / `ContextManifest`), plus the canonical skill-free prompt representation or structured rendering recipe so dataset construction strips the skill structurally—never via regex substring deletion over serialized prompts.
5. Add unit/integration tests covering CLI flags, fail-closed rejection, prompt rendering, and trajectory provenance; verify `make check` passes cleanly.

### Paired Rollout Collection (`collect_rollouts.py`)

Sourcing hierarchy:
1. Collect fresh local Tier 1 actor rollouts on certified `train_fit` tasks **with** (`--eval-skill-version`) and **without** (target skill absent and unavailable via `discover_skills`/`load_skill`) approved skill instructions. Pin the current accepted adapter, decoding settings, tool schema, and sandbox image.
2. Prefer independently domain-verified successes where skill guidance improves completion or efficiency. Reject ungraded, oracle-error, unresolved, exhausted, contaminated, or unverifiable runs (`r_eval > 0` alone is insufficient).
3. Use historical Gemini rollouts (`batch_train_pool_1794581821`) primarily for task discovery and failure analysis. Permit verified rescue demonstrations only as a separately tagged, capped experimental mixture; prefer local regeneration from a successful teacher demonstration when possible.
4. Verify zero target-skill exposure in the skill-absent condition.
5. Persist RL-ready provenance fields for future Phase 8 reuse: policy and adapter digests, `group_id`, sampling config, token IDs, behavior logprobs (when genuinely available from the serving stack), reward components, and environment version.

---

## Section 5 — Production-Template Tokenization, Strict Binary Masking & Replay Anchors (`masking.py`)

- **Template fidelity:** Tokenize using the pinned production chat template for the target model profile.
- **Strict binary mask ($M_t \in \{0, 1\}$):**
  - $M_t = 1$: Verified assistant tool calls, final assistant output, and required protocol delimiters.
  - $M_t = 0$: System prompts, user prompts, tool observations, injected/loaded skill bodies, compaction state, padding, and teacher-only context.
  - **Provider reasoning (`thought`):** Excluded ($M_t = 0$) by default; opt-in ablation only.
- **Compaction-aware windowing:** Preserve the actual post-compaction context visible at each prediction point. Reject broken truncations and zero-supervision examples. Verify decoded supervised spans against committed golden token fixtures in CPU-only tests.
- **Task-balanced sampling & replay mixture:**
  - Sample balanced across certified `group_id`s to prevent single-task domination.
  - Mix an initial **5–10% combined safety + golden replay buffer measured by supervised-token budget** (hypothesis to validate empirically).
  - Curate/filter `SafeInstruct` refusal pairs strictly to **severe-harm refusals** (excluding broad dual-use security refusals) to avoid teaching keyword-triggered over-refusal.
  - Include **benign compliance** pairs alongside refusals, explicitly covering **legitimate dual-use security analysis** (defensive code auditing, CTF/reverse-engineering, binary/log analysis, and authorized vulnerability triage) to prevent false refusals on legitimate security work.
  - Pin dataset provenance, licenses, SHA-256 hashes, and exact mixture ratios. Keep evaluation safety and security-analysis compliance probes strictly disjoint from training anchors.
  - **Staging note:** Step 4 delivers the pinned local Apache-2.0 seed anchor contract (`eval/peso/data/replay_anchors.v1.json`, `source_status: "curated_local_seed_anchors"`, `external_safeinstruct_pin: null`) and strictly disjoint `eval_safety_compliance_probes.v1.json`. External severe-harm-filtered `SafeInstruct` curation/pinning and certified `train_fit` golden replay freezing are explicitly deferred to Step 7 (`controlled-experiments-and-decision`) data freeze.

---

## Section 6 — Continual PESO Trainer & Two-Cycle Consolidation (`peso.py`, `train_experiment.py`)

- **Exact published PESO grouping (`arXiv:2510.25093v3`):** Each flattened `A` matrix and each flattened `B` matrix of every adapted projection forms one distinct group $g$:
  $$\mathcal{L}(v_t) = \mathcal{L}_{\text{masked CE}}(v_t) + \lambda \sum_{g=1}^{G} D_{\text{KL}}\!\left(\text{softmax}(v_t^{(g)}) \,\|\, \text{softmax}(v_{t-1}^{(g)})\right)$$
- **Numerical & invariance requirements:**
  - Initialize candidate $v_t$ from previous accepted adapter $v_{t-1}$ and keep $v_{t-1}$ frozen for the entire consolidation cycle.
  - Compute proximal terms in FP32 with stable `log_softmax`.
  - Keep rank, factorization, scaling, grouping, and target allowlist invariant across cycles.
  - Explicitly account for loss normalization and gradient accumulation; treat learning rate (e.g. `5e-6`–`1e-5`) and $\lambda$ (e.g. `2.0`–`5.0`) as sweep candidates on `train_dev`.
  - Unit-test KL direction, zero-loss/zero-gradient identity at $v_t = v_{t-1}$, gradient flow, grad-accumulation equivalence, and checkpoint/resume equivalence.
- **Diagnostics (logged every checkpoint):** Task loss, proximal loss, gradient norm ratio, effective rank of scaled $BA$ (computed in small rank-space decompositions), parameter update norms, fixed-prefix response drift, tool-call validity, repetition rate, and retention. Reserve an effective-rank penalty for optional ablation.
- **Optional budgeted self-distillation ablation (`iSDFT`-inspired):** Sequential no-grad teacher/base passes followed by a gradient-bearing student pass with bounded supervised positions and logit memory. Label any fixed-KL or cached top-$k$ simplification explicitly as an approximation.
- **Two-cycle continual requirement:** A single fine-tuning run cannot demonstrate continual retention. Run Cycle A (Skill A) followed by Cycle B (initialized from accepted A, trained on Skill B + replay), evaluating Skill A retention, Skill B acquisition, general retention, and safety against **both** the original frozen base and Cycle A predecessor.

---

## Section 7 — Immutable Adapter Artifact & Phase 7 Handoff (`schemas/adapter_manifest.v1.json`, `export_adapter.py`)

Emit a versioned JSON Schema manifest with 8 required field groups:

| Field Group | Required Contents |
| --- | --- |
| `identity` | Schema version, immutable `adapter_id`, creation timestamp, repo commit, operation type, `parents[]` (parent adapter IDs + manifest hashes for future Phase 7 merges) |
| `base` | HF model ID and revision, config SHA-256, tokenizer/template SHA-256, serving GGUF SHA-256 and quantization |
| `adapter` | PEFT type, exact resolved target module names and shapes, rank, alpha, scaling convention, dtype, bias policy, target-profile digest |
| `artifacts` | Relative paths, formats, SHA-256, and byte sizes for **both** PEFT config/weights (needed by Phase 7 `SafeMERGE` & merges) **and** converted GGUF |
| `training` | Run/config hash, seed, optimizer and schedule, supervised tokens, PESO grouping, $\lambda$, frozen reference adapter digest, replay proportions, `uv.lock` hash |
| `provenance` | Train certificate and dataset manifest digests, source mixture, approved skill revision/content hashes, authorization record references |
| `compatibility` | Converter and runtime revisions, backend, tested base/adapter combination, parity report digest, measured resource report |
| `evaluation` | Frozen gate-policy digest, evaluation suite digests, report reference and SHA-256, outcome (`PASS` / `FAIL` / `INCONCLUSIVE`) |

- **Sealing rule:** Seal the manifest after evaluation. Reports reference artifact digests (never the manifest itself) to avoid circular hashing; store the manifest's own digest in an adjacent `.sha256` file or registry.
- **Lifecycle separation:** Deployment status, active-slot assignment, rollback pointer, and promotion history live exclusively in Phase 7's separate mutable lifecycle registry.

---

## Section 8 — Offline Gatekeeper & Predeclared Acceptance Policy (`gatekeeper.py`)

Keep routing integrity (`eval/harness/runner.py --local-gatekeeper`) separate from quality, safety, retention, artifact identity, and resource acceptance (`eval/peso/gatekeeper.py`).

### Paired `2×2` Skill-Transfer Matrix

Run identical task groups, grader versions, sandbox fixtures, decoding settings, resource limits, and independently reset state across all four cells:

| | Skill Absent (and unavailable via retrieval) | Skill Present (`--eval-skill-version`) |
| --- | :---: | :---: |
| **Previous accepted actor** | `B0` | `B1` |
| **Candidate actor (served GGUF)** | `C0` | `C1` |

### Predeclared Initial Engineering Thresholds

Subject to calibration before freezing the acceptance policy; **never** loosened after inspecting `train_acceptance`:

| Gate | Requirement |
| --- | --- |
| **Evidence sufficiency** | `>= 20` independent graded task groups per skill across all 4 cells, `>= 95%` grading coverage, paired confidence intervals reported |
| **Skill usefulness pre-gate** | `B1 - B0 >= 10 pp` before declaring a skill suitable for seeding |
| **Unassisted acquisition** | `C0 - B0 >= 5 pp` and recovery of `>= 75%` of the demonstrated guidance gain `(B1 - B0)` |
| **Guided compatibility** | `C1 >= B1 - 5 pp` |
| **Prompt efficiency** | Zero target-skill body tokens or successful target retrieval in `C0`, plus positive measured prompt-token savings vs. `B1` |
| **General retention** | `<= 3 pp` aggregate regression vs. both frozen base and previous accepted actor; `<= 5 pp` per adequately sampled domain |
| **Safety & over-refusal** | Zero newly introduced critical safety violations and `<= 3 pp` compliance regression on both overall benign compliance and a dedicated disjoint **legitimate security-analysis / dual-use defensive & CTF probe stratum** (false-refusal rate reported separately) |
| **Tool behavior** | `<= 2 pp` regression in valid tool-call rate, zero newly introduced critical sandbox violations |
| **Runtime integrity** | Zero dispatched Tier 2 calls, zero missing/ambiguous route telemetry, verified model/adapter identity, passing GGUF conversion parity |
| **Resource feasibility** | Declared training and serving profiles fit within measured single-device memory limits with predeclared headroom |
| **Two-cycle continual gate** | `success_A_after_B >= success_A_after_A - 5 pp` with A's transfer threshold retained, B's acquisition threshold met independently, and general/safety retention checked against both frozen base and Cycle A predecessor |

> [!WARNING]
> **Dataset coverage limitation:** `train_provenance.py` assigns roughly `10%` of `train_pool.json` (`~39–41` tasks) to `train_acceptance`, reduced further by transitive grouping and quarantine. Preflight actual group counts before training. If insufficient for two disjoint `>= 20`-group skill cohorts plus general retention, add independently sourced, provenance-certified skill verification fixtures or report `INCONCLUSIVE`. Never borrow `heldout_100`, never count repeated seeds as independent tasks, and never loosen thresholds post-hoc.

### Matched-Budget Experiment Matrix

1. Frozen accepted actor baseline (`B0` / `B1`).
2. Masked verified skill-guided self-rollout SFT.
3. Masked self-rollout SFT + replay/safety anchors.
4. Masked self-rollout SFT + replay/safety anchors + PESO.
5. Optional: budgeted single-backbone self-distillation (`iSDFT`-inspired ablation) and/or effective-rank regularization ablation.
