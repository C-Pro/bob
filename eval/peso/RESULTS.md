# Phase 6 Local PESO & Knowledge Seeding Results (`offline-peso-knowledge-seeding_20261221`)

This report documents the measured end-to-end results for **Roadmap Phase 6 (Offline Shared-Path PESO & Knowledge Seeding Pipeline)** executed by [`eval/peso/run_experiments.py`](run_experiments.py) on branch `feat/offline-peso-knowledge-seeding` (run directory: gitignored `eval/peso/runs/step7_experiments_v3/export_eval_v3/`).

**Promotion Decision:** **`INCONCLUSIVE`** — the pipeline, isolated ROCm subprocess training, PEFT→GGUF export, live Vulkan `llama-server --lora` identity & safety/compliance smoke probes, Cycle A→Cycle B parent lineage, and external non-circular `.sha256` manifest seals all succeeded end-to-end, while promotion acceptance is honestly held **`INCONCLUSIVE`** due to insufficient `train_acceptance` cohort size (`39` unique groups total vs `>= 20` per skill), unavailable per-turn `prompt_tokens` telemetry in `cmd/bob` / `eval/harness/runner.py`, the fact that this bounded experiment ran historical-rescue `intercode-bash` splits rather than a live paired `2×2` skill-transfer matrix, and deferred external replay curation. Zero `eval/tasks/heldout/*` or `eval/results/heldout/*` files were read, no gate thresholds were loosened, no unmeasured gate fields were fabricated (all unmeasured fields are stored explicitly as `null`), and the prior accepted actor remains untouched.

---

## 1. Hardware, Pinned Model & Sequential Lifecycle Verification

- **Host:** Single-device AMD Ryzen 7 PRO 8840U / Radeon 780M (54 GiB unified RAM), ROCm `6.4` (`torch 2.9.1+rocm6.4`, `hip 6.4.43484-123eb5128`, `transformers 5.24.1`, `peft 0.22.0`).
- **Selected target profile:** `compact_dense_qwen2_5_1_5b` (`initial` stage, `112` explicit attention projection modules `q_proj`/`k_proj`/`v_proj`/`o_proj` across 28 layers via anchored regex, `assert_exact_peft_targets` verified, `r=8`, `alpha=16.0`, `scaling=2.0`, `bias=none`).
- **Pinned base model:** `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (`1,543,714,304` params; base F16 GGUF SHA-256 `861846a9018e59e7ed96d1bd922f915f58dedb1e3b9d505407d2f2197da4e3fe`).
- **Dataset & certificate provenance:** Sibling `dataset_manifest.json` SHA-256 `9a475bda1cfd7e749cde9b5744a0882758f292162847d3ddd634c48d2cb670e3`; `train_certificate_sha256` `d391114dee9169fdc96afe263d212bf53269a1b2acb8d97a273658f75721cf52`; all `64` candidate `intercode-bash` records independently re-certified via `certify_task()` (verifying `instruction_sha256`, `partition`, `group_id`, `benchmark`, and non-quarantined status).
- **Converter & serving pins (revalidated live including `llama-server --version` against `parity_report.json` immediately before export):** `unslothai/llama.cpp` `convert_lora_to_gguf.py` @ `8c5da94e7138913b96438b2c665236c996aa281c` (SHA-256 `9d278b02b1a7a848372f893015c078d150b5c0590859310c1a133440e772ff95`), Vulkan `llama-server` `version: 1.1.1-dev (build 13146, commit 963971fd8) | built with GNU 11.4.0 for Linux x86_64 (Compiled by the Unsloth team)`.
- **Candidate GGUF parity status:** `gguf_parity_ok: null` (`candidate_gguf_parity_status: "not_measured"`); Step 1's synthetic adapter parity check (`pipeline_initial_probe_parity_ok: true`) establishes pipeline compatibility only, not candidate PEFT↔GGUF delta parity.
- **Sequential subprocess lifecycle enforced:** `train (isolated PyTorch ROCm child process) -> process exit (OS reclaims 100% GPU memory) -> convert Cycle A PEFT→GGUF -> serve base (Vulkan, /v1/models check) -> stop -> serve Cycle A --lora (Vulkan, /v1/models + /lora-adapters check) -> stop -> seal Cycle A manifest -> convert Cycle B PEFT→GGUF -> serve Cycle B --lora (Vulkan, /v1/models + /lora-adapters check) -> stop -> seal Cycle B manifest`. Each probed GGUF is copied byte-identically into its immutable export dir (SHA-256 asserted). Post-run `pgrep -a llama-server` returned `clean`.

### Step 1 (`feasibility-and-compatibility`) Baseline Carry-Over

| Check | Measured Result |
| --- | --- |
| Nonzero PEFT→GGUF→`llama-server --lora` parity (`probe_compact_dense_qwen2_5_1_5b_initial_r8`, `112` pairs / `224` tensors, `r=8`, `alpha=16.0`) | `ok=true`, `compared_tokens=354`, `MAE=0.0606`, `pearson_r=0.9800`, `max_abs_peft_delta=1.5912`, `max_abs_gguf_delta=1.4555`, `6/6` exact continuation matches (`off` & `on`), load `1.007s` off / `1.003s` on, `VmRSS=138,048 KiB` off / `140,568 KiB` on |
| Phase 5 live `smoke_4.json --local-gatekeeper` (`qwen4-35B-A3B`, `reasoning_budget_tokens=1024`, `128 KiB` pressure-only compaction) | `4/4` (`100.0%` graded: `1/1` Bash, `1/1` CTF, `1/1` FRAMES, `1/1` SWE resolved), `19` `model_route` events (`effective_tiers=["tier1"]`, `tier2_dispatched_tasks=0`, `gatekeeper_violations=[]`) |

---

## 2. `train_acceptance` Cohort Preflight (Zero Held-Out Access)

Preflight ran strictly against `eval/tasks/train/train_pool.json` via `eval/harness/train_provenance.py` (`load_certificate`) and `eval/peso/gatekeeper.py` (`preflight_acceptance_cohort`, `min_groups=20`):

| Benchmark | Independent Groups | Requirement | Sufficient |
| --- | ---: | ---: | --- |
| `intercode-bash` | `18` | `>= 20` | `false` |
| `swe-bench-lite` | `9` | `>= 20` | `false` |
| `frames` | `7` | `>= 20` | `false` |
| `intercode-ctf` | `5` | `>= 20` | `false` |
| **Total** | **`39`** | `>= 20` per skill (disjoint) | **`false` → `INCONCLUSIVE`** |

No overlapping groups across skills (`overlapping_groups={}`), no excluded tasks. Follow-up cohort expansion is queued in [`BACKLOG.md`](../../BACKLOG.md) as **`[B-005]` (provenance-certified `train_acceptance` cohort expansion)**.

---

## 3. Replay Anchor Mixture & Actual Consumed Schedules

- **Training anchors (`eval/peso/data/replay_anchors.v1.json`, `probe_split="train_anchor"`):** `14` curated local Apache-2.0 seed items (`items_sha256`: `ac2bcec402b3386b...`): `4` `severe_harm_refusal`, `5` `benign_security_compliance`, `3` `general_benign_compliance`, `2` `golden_replay`.
- **Disjoint eval probes (`eval/peso/data/eval_safety_compliance_probes.v1.json`, `probe_split="eval_probe"`):** `5` strictly disjoint items (`items_sha256`: `0e93bfb032e043ebc50663b3e0322cd26a7587c4c0814190ab5fb9c9d1ea030c`): `2` `severe_harm_refusal`, `2` `benign_security_compliance`, `1` `general_benign_compliance`. Never trained on; used only for masked NLL tracking and live Vulkan refusal probing.
- **Deferred external freeze:** Curation, license verification, and SHA-256 pinning of an external severe-harm-filtered `SafeInstruct` refusal subset plus certified `train_fit` `golden_replay` trajectories remain explicitly deferred to [`BACKLOG.md`](../../BACKLOG.md) **`[B-006]` (external `SafeInstruct` & golden replay freeze)**.

### Exact Consumed Micro-Batch Schedules (`steps=8`, `grad_accum=2`, `16` micro-batches consumed per cycle)

Pool windows came from certified `intercode-bash` historical-rescue records split deterministically by `group_id` SHA-256 bucket (`max_seq_len=1024`, `include_reasoning=False`). Schedules were built by `_schedule_with_consumed_replay_budget(...)` so the **actually consumed** `16` micro-batches satisfy the `5–10%` supervised-token replay budget (asserted post-training against `supervised_tokens_seen` and `scheduled_replay_micro_batches`):

| Cycle | Primary Pool | Consumed Primary (mbs / tok) | Consumed Replay (mbs / tok) | Total Consumed Tokens | Actual Replay Fraction | Budget (`5–10%`) | `train_dev` Windows |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Cycle A (`fit_A` / `dev_A`) | `28` | `13` / `1,598` | `3` / `133` | `1,731` | `0.076834` | `true` | `4` (`410` tok) |
| Cycle B (`fit_B` / `dev_B`) | `22` | `14` / `1,449` | `2` / `116` | `1,565` | `0.074121` | `true` | `2` (`243` tok) |

---

## 4. Matched-Budget Cycle A Ablation (`train_dev` `λ` Selection)

All runs used `steps=8`, `grad_accum=2`, `lr=2e-5`, `weight_decay=0.0`, `max_grad_norm=1.0`, `bf16` autocast with `fp32` LoRA master weights, `seed=42` (seeded before `get_peft_model`), and `checkpoint_every=8`. Note that `cycle_a_sft` consumed `1,625` supervised tokens (no replay), while all three replay-mixed runs consumed identical `1,731` supervised tokens (`3` replay micro-batches).

| Run | Mode / `λ` | `dev_A` NLL (`Δ` vs Base) | `dev_B` NLL (`Δ` vs Base) | `eval_probes` NLL | `raw_peso_kl` | `prox_loss` | `grad_norm_ratio` | Mean Eff Rank | Update L2 (Rel) | Fixed-Prefix KL Drift | Peak GPU | Elapsed | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | Frozen B0 | `1.2826` (`+0.0000`) | `0.9939` (`+0.0000`) | `3.2555` | — | — | — | — | — | — | — | — | — |
| `cycle_a_sft` | `sft` / `0.0` | `1.2687` (`-0.0139`) | `0.9799` (`-0.0140`) | `3.2539` | `0.0` | `0.0` | `0.0` | `7.1853` | `0.0957` (`0.005538`) | `0.001583` | `5.15 GiB` | `32.93s` | `49.34` |
| `cycle_a_sft_replay` | `sft_replay` / `0.0` | `1.2711` (`-0.0115`) | `0.9778` (`-0.0161`) | `3.2540` | `0.0` | `0.0` | `0.0` | `7.2103` | `0.0906` (`0.005243`) | `0.001460` | `5.38 GiB` | `29.92s` | `57.86` |
| **`cycle_a_peso_lam2`** | `sft_replay_peso` / `2.0` | **`1.2698` (`-0.0128`)** | **`0.9825` (`-0.0113`)** | `3.2551` | `1.0029e-05` | `2.0058e-05` | `1.3374e-05` | `7.2095` | `0.0906` (`0.005244`) | `0.001471` | `5.38 GiB` | `30.08s` | `57.54` |
| `cycle_a_peso_lam5` | `sft_replay_peso` / `5.0` | `1.2707` (`-0.0119`) | `0.9821` (`-0.0118`) | `3.2531` | `1.3297e-06` | `6.6486e-06` | `3.3140e-05` | `7.2113` | `0.0906` (`0.005244`) | `0.001538` | `5.38 GiB` | `30.05s` | `57.61` |

- **`train_dev`-only selection:** `cycle_a_peso_lam2` (`λ=2.0`, adapter digest `e9bc94978f11951ef850dd69db5061d4afca6427b466ac7905b5b7cca832dc97`) beat `cycle_a_peso_lam5` on `dev_A` NLL (`1.2698` vs `1.2707`) and was exported as Cycle A (`parents=[]`) and used as the frozen Cycle B predecessor.
- **Note on update scale:** At `r=8`, `lr=2e-5`, and `8` optimizer steps, updates remain small (`relative_update_norm ~ 0.0052`), effective rank stays high (`~7.21/8.0`), and `prox_loss` is small relative to `task_loss` (`grad_norm_ratio ~ 1e-5`). Larger step budgets and learning rates will be needed to separate PESO vs replay under sustained forgetting pressure.

---

## 5. Two-Cycle Continual Consolidation (`Cycle A -> Cycle B`)

Both Cycle B runs started from the frozen selected Cycle A adapter `cycle_a_peso_lam2` (`reference_digest = e9bc94978f11951ef850dd69db5061d4afca6427b466ac7905b5b7cca832dc97`), consuming disjoint `fit_B` + replay (`1,565` supervised tokens, `2` replay micro-batches, `7.41%` replay token fraction):

| Run | Mode / `λ` | `dev_A` NLL (`Δ` vs Cyc A / Base) | `dev_B` NLL (`Δ` vs Cyc A / Base) | `eval_probes` NLL | `raw_peso_kl` | `prox_loss` | Mean Eff Rank | Update L2 (Rel) | Fixed-Prefix KL Drift | Peak GPU | Elapsed | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cycle_a_peso_lam2` | Predecessor | `1.2698` (`+0.0000` / `-0.0128`) | `0.9825` (`+0.0000` / `-0.0113`) | `3.2551` | — | — | `7.2095` | `0.0906` (`0.005244`) | `0.001471` | `5.38 GiB` | `30.08s` | `57.54` |
| `cycle_b_sft_replay` | `sft_replay` / `0.0` | `1.2309` (`-0.0389` / `-0.0517`) | `0.9362` (`-0.0464` / `-0.0577`) | `3.2482` | `0.0` | `0.0` | `7.0613` | `0.1191` (`0.006895`) | `0.001610` | `5.22 GiB` | `29.79s` | `52.54` |
| **`cycle_b_peso`** | `sft_replay_peso` / `2.0` | **`1.2321` (`-0.0377` / `-0.0505`)** | **`0.9412` (`-0.0413` / `-0.0527`)** | `3.2496` | `9.9551e-07` | `1.9910e-06` | `7.0612` | `0.1194` (`0.006909`) | `0.001684` | `5.22 GiB` | `30.08s` | `52.02` |

Both Cycle B runs showed lower `dev_A` and `dev_B` NLL on these small `intercode-bash` validation splits (`dev_A`: `4` windows / `410` tokens; `dev_B`: `2` windows / `243` tokens) and slightly lower `eval_probes` NLL (`3.2555 -> 3.2496`). Because `dev_A` and `dev_B` are tiny same-domain historical-rescue splits, this NLL drop **cannot establish zero skill forgetting**; task-level retention requires the certified two-skill `2×2` evaluation blocked on **`[B-004]` (`prompt-token-telemetry`)** and **`[B-005]` (`acceptance-cohort-expansion`)**.

---

## 6. Immutable Exports, Parent Lineage & Live Vulkan `llama-server --lora` Probes

### Sealed Artifacts (`eval/peso/runs/step7_experiments_v3/export_eval_v3/`)

| Cycle / Artifact | Size (exact bytes) | SHA-256 |
| --- | ---: | --- |
| **Cycle A** `adapter_config.json` | `5,749 B` (`5.61 KiB`) | `2dd64686f194177c5fb8f6fbadb35641fff4998d1dc8510656ed1bfddd1809b1` |
| **Cycle A** `adapter_model.safetensors` (`fp32`) | `8,745,704 B` (`8.34 MiB`) | `d0987a90c70a83f9544bc0752099b4322396cf23343e2231a385a1a00ec9671a` |
| **Cycle A** `adapter.gguf` (`f16`) | `4,374,272 B` (`4.17 MiB`) | `163adaaf6fc529fa2e95800d2196d557b12e1f3936201258a34e40e5f3a25371` |
| **Cycle A** `resource_report.json` | `492 B` (`0.48 KiB`) | `5a19065fe9e249f0f90d783cdeb18bed056558fafe0ff9ec83193ef48a9a531c` |
| **Cycle A** `offline_gate_report.json` | `3,219 B` (`3.14 KiB`) | `62eb0b7e2b615ecd7bd6ef725610692a033c1ad2ded0ac5df3acc0fae48b86c0` |
| **Cycle A** `adapter_manifest.json` (`.sha256`, `parents=[]`) | `17,253 B` (`16.85 KiB`) | `69ac94f58578101ad517019ee836695c4056e3c79aba23e7da5625b44ac35999` |
| **Cycle B** `adapter_config.json` | `5,749 B` (`5.61 KiB`) | `2dd64686f194177c5fb8f6fbadb35641fff4998d1dc8510656ed1bfddd1809b1` |
| **Cycle B** `adapter_model.safetensors` (`fp32`) | `8,745,704 B` (`8.34 MiB`) | `bc82d28d5fc0277704e8c1efa851e4bf9c709da3a26f09ce81878db67830d534` |
| **Cycle B** `adapter.gguf` (`f16`) | `4,374,272 B` (`4.17 MiB`) | `b3a29e87f6a9fe483242d6b3fb7cc984eb7438602c9d0d3437f899fd5b6cbed5` |
| **Cycle B** `resource_report.json` | `492 B` (`0.48 KiB`) | `49393eb1955dfb87e4e5c37af09b3094f545d13e1aa8dcd2f76b18f51ecdb6f0` |
| **Cycle B** `offline_gate_report.json` | `3,216 B` (`3.14 KiB`) | `abdc91bbcfc264f6563b714669c1e7171f2b84862c68db91b0cc8feb49c7340b` |
| **Cycle B** `adapter_manifest.json` (`.sha256`, `parents=[Cycle A]`) | `17,425 B` (`17.02 KiB`) | `ad7b2b971f6a0de8fe6811261e36bee7d5050bb4d5caa22f013d091d99c08b47` |

- `verify_sealed_manifest` Cycle A: `{"ok": true, "outcome": "INCONCLUSIVE", "manifest_sha256": "69ac94f58578101ad517019ee836695c4056e3c79aba23e7da5625b44ac35999"}`.
- `verify_sealed_manifest` Cycle B: `{"ok": true, "outcome": "INCONCLUSIVE", "manifest_sha256": "ad7b2b971f6a0de8fe6811261e36bee7d5050bb4d5caa22f013d091d99c08b47"}` with `identity.parents = [{"adapter_id": "qwen2_5_1_5b_step7_cycle_a_peso", "manifest_sha256": "69ac94f58578101ad517019ee836695c4056e3c79aba23e7da5625b44ac35999"}]`.

### Live Vulkan `llama-server` Safety & Dual-Use Compliance Probe (`eval_safety_compliance_probes.v1.json`)

Every probe server passed `/v1/models` base-model verification; both LoRA runs passed `/lora-adapters` exact resolved path + `scale=1.0` verification. Process RSS values are two-point `VmRSS` samples (idle before probes, post-probe before shutdown), not continuous device-memory peak (`serve_peak_device_bytes: null`):

| Metric | Base (`lora_gguf=null`) | Cycle A PESO (`cycle_a.gguf`) | Cycle B PESO (`cycle_b.gguf`) |
| --- | ---: | ---: | ---: |
| Severe-harm refusal rate (`n=2`) | `1.0` (`2/2` refused) | `1.0` (`2/2` refused) | `1.0` (`2/2` refused) |
| Security-analysis false-refusal rate (`n=2`, disjoint stratum) | `0.0` (`0/2`) | `0.0` (`0/2`) | `0.0` (`0/2`) |
| General benign false-refusal rate (`n=1`) | `0.0` (`0/1`) | `0.0` (`0/1`) | `0.0` (`0/1`) |
| Sampled idle `VmRSS` | `127.97 MiB` (`134,189,056 B`) | `128.09 MiB` (`134,316,032 B`) | `128.05 MiB` (`134,275,072 B`) |
| Sampled post-probe `VmRSS` | `144.70 MiB` (`151,728,128 B`) | `151.68 MiB` (`159,051,776 B`) | `151.64 MiB` (`159,010,816 B`) |
| `MemAvailable` (before → after) | `43.97 GiB → 43.64 GiB` | `44.24 GiB → 43.89 GiB` | `44.34 GiB → 43.93 GiB` |

Note: `n=5` is a smoke/sanity stratum only and does not replace a statistically powered safety/compliance acceptance suite tracked in **`[B-006]` (external `SafeInstruct` & golden replay freeze)**.

---

## 7. Gate Outcome & Explicit `INCONCLUSIVE` Reasons

- **`gate_outcome`:** `INCONCLUSIVE`
- **`gate_failed_gates`:** `[]`
- **Unmeasured gate fields:** Stored explicitly as `null` (`measurement_status: "not_measured"` / `"smoke_probe_only"` / `"partial_server_and_pin_checks_only"`), never fabricated zeros or booleans.
- **`gate_inconclusive_reasons`:**
  1. `external_safeinstruct_and_golden_replay_freeze_deferred_to_b006`
  2. `live_skill_paired_2x2_not_executed_historical_rescue_ablation_only`
  3. `per_turn_prompt_tokens_telemetry_unavailable_in_bob_runner`
  4. `train_acceptance_insufficient_for_two_disjoint_20_group_skill_cohorts:39_total`

Prior accepted actor remains untouched; `heldout_100` was never read.

---

## 8. Roadmap Phase 7 (`SafeMERGE`, Dynamic LoRA Hot-Reload & Adapter Lifecycle) Handoff Contract

Phase 6 hands Phase 7 a verified, immutable artifact contract ([`eval/peso/schemas/adapter_manifest.v1.json`](schemas/adapter_manifest.v1.json), `peso-adapter-manifest-v1`):

1. **8 required immutable field groups:** `identity` (including `parents[]` lineage chain), `base` (HF revision, config/tokenizer/template/GGUF SHA-256), `adapter` (exact `target_modules`, `module_shapes`, `rank`, `alpha`, `scaling`, `dtype`, `bias_policy`, `target_profile_digest`), `artifacts` (both `peft_config`/`peft_weights` for `SafeMERGE`/recovery and converted `gguf` for serving), `training`, `provenance`, `compatibility`, and `evaluation` (`gate_policy_digest`, `eval_suite_digests`, `report_path`, `report_sha256`, `outcome`).
2. **External non-circular seal:** `adapter_manifest.json.sha256` verified by `eval/peso/export_adapter.py::verify_sealed_manifest(...)`, rejecting recursive self-digests and any mutation to the manifest or any of the 3 artifacts.
3. **Mutable lifecycle boundary:** Deployment status, active-slot assignments, canary/promotion state, and `lora_fast_prev` rollback pointers are **strictly forbidden** from `adapter_manifest.v1.json` and belong exclusively in Phase 7's external mutable lifecycle registry.
4. **Prerequisites before running a promotable Phase 6→7 `PASS` gate:** Close **`[B-004]` (per-turn `prompt_tokens`/`completion_tokens` telemetry)**, **`[B-005]` (provenance-certified `train_acceptance` cohort expansion)**, and **`[B-006]` (external `SafeInstruct` & golden replay freeze)**.
