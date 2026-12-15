# Promoted `bob-s1-0.8b` (`jev114`) Held-Out 100 Evaluation Report

**Batch Directory:** [`eval/results/heldout/batch_heldout_100_jev114_s1/`](heldout/batch_heldout_100_jev114_s1/summary.json) (`4` balanced lanes, `100` tasks total)  
**Task Model:** OpenRouter `qwen/qwen3.6-35b-a3b` (`--max-iterations 500 --timeout 1800`)  
**Seed Snapshot:** [`scratch/openrouter_full/seed_final`](../../scratch/openrouter_full/seed_final) (`4` curated skills, isolated per-task DB)  
**SWE Actor Sandbox:** Rootless Docker `bob-swe-django:local` (`docker_driver_errors = 0`)  
**System-1 Sidecar:** Promoted `bob-s1-0.8b` (`exp_b_v2_jev114_emb_onlymm`, ROCm `bf16`, `max_seq_len=4096`, `loop_guard_mode=hybrid`)  
**Compaction Policy:** Default `--compaction-pressure-only=true --compaction-min-iterations 10`  
**Wall Time / Spend:** `5250.8s` (`87.5m`) | `$4.093044` OpenRouter spend

---

## 1. Locked `heldout_100` Headline Results

Resolved **65/98 gradable tasks (66.3%)** across `100` held-out tasks (2 ungraded).

| Benchmark | New `bob-s1` (`jev114` + Pressure-Only + `bob-swe-django`) | OpenRouter Unseeded Baseline | OpenRouter Seeded (`cb8f317` ROCm) | OpenRouter Seeded (CPU `bf16`) | Local Qwen Hardened System-1 (`cabd362`) |
|---|---:|---:|---:|---:|---:|
| **DeepMind FRAMES** (`35`) | **23/35 (65.7%)** | 18/35 (51.4%) | — | 21/35 (60.0%) | 21/35 (60.0%) |
| **InterCode-Bash** | **11/18 (61.1%)** | 10/18 (55.6%) | — | 11/18 (61.1%) | 11/18 (61.1%) |
| **InterCode-CTF** (`20`) | **19/20 (95.0%)** | 18/20 (90.0%) | — | 18/20 (90.0%) | 19/20 (95.0%) |
| **SWE-bench Lite Resolved** (`25`) | **12/25 (48.0%)** | 10/25 (40.0%) | — | 5/25 (20.0%) | 8/25 (32.0%) |
| **SWE-bench Lite Patched** (`25`) | **25/25 (100.0%)** | 19/25 (76.0%) | — | 20/25 (80.0%) | 21/25 (84.0%) |
| **Overall Graded Pass** | **65/98 (66.3%)** | 56/98 (57.1%) | 60/95 (63.2%) | 55/98 (56.1%) | 59/98 (60.2%) |

- **Resolved SWE-bench Lite tasks (12):** `swe_django__django-12284`, `swe_django__django-12700`, `swe_django__django-13033`, `swe_django__django-13447`, `swe_django__django-13710`, `swe_django__django-13933`, `swe_django__django-14016`, `swe_django__django-14017`, `swe_django__django-14752`, `swe_django__django-14787`, `swe_django__django-14915`, `swe_django__django-15498`
- **Per-benchmark latency & timeouts:**
  - `frames`: avg `58.89s`, timeouts `0`
  - `intercode-bash`: avg `6.58s`, timeouts `0`
  - `intercode-ctf`: avg `109.98s`, timeouts `1`
  - `swe-bench-lite`: avg `361.54s`, timeouts `3`

---

## 2. System-1 & Control-Plane Telemetry (`heldout_100`)

- **Compaction (`cal_v3_jev114_4k` + pressure-only default):**
  - Gate calls: `101` (calibration applied: `101`, unapplied: `0`, skipped probes: `4`, System-1 skips: `4`, deferred to System-2: `0`)
  - Profiles observed: `{'bob-s1-0.8b/compaction/cal_v3_jev114_4k': 101}`
  - Verdicts: `{'compact': 97, 'system1_skip': 4}`
  - Compaction latency: gate `494.4s` + summarizer `3219.7s` = `3714.1s`
- **Loop Guard (`hybrid`):**
  - Total probes: `0`, interventions: `0`
  - Probe triggers: `{}`
  - Model choices: `{}` | Applied actions: `{}`
- **Sidecar reliability:** `fallback_count = 0`, `error_count = 0`, `/healthz` after batch completed `193` requests (`status = ok`).
- **Knowledge usage:** `discover_skills = 6`, `load_skill = 14` (`12` distinct tasks, `0` duplicate loads).

---

## 3. Pre-Eval Live `shadow`-Mode `train_acceptance` Probe Summary (`39` Tasks)

Prior to `heldout_100`, we ran promoted `bob-s1-0.8b` (`cal_v3_jev114_4k`, ROCm `bf16`) in **`shadow`** `loop_guard_mode` across all `39` certified `train_acceptance` tasks (`30` non-SWE + `9` rootless-Docker `swe-bench-lite`; `$0.397263` total OpenRouter spend):

- **Graded outcomes:** **20/36 (55.6%)** — `frames` `4/7`, `intercode-bash` `10/15`, `intercode-ctf` `1/5`, `swe-bench-lite` `5/9` (`9/9` patched, `0` Docker errors).
- **Compaction:** `7/7` probes used `bob-s1-0.8b/compaction/cal_v3_jev114_4k` (`calibration_applied=7`, `fallback_count=0`, `error_count=0`).
- **Shadow `loop_guard` across `208` probes (`20` tasks, `shadow_mode=True` on all `208`):**
  - Triggers: `{'repeated_observation': 90, 'target_revisit': 21, 'periodic_audit': 39, 'recent_failure': 58}`
  - Raw argmax (`choice != "none"`): flagged `6/59` (10.2%) events on `2` **passing** SWE tasks (`swe_django__django-11039`, `swe_django__django-14580`) and `6/147` on `4` failing tasks.
  - Calibrated `10%`-FPR cutoff (`p_stall >= 0.5948`): reduced passing-task false flags to `4/59` (`1` task: `swe_django__django-11039`), with `3` failing tasks flagged.
  - Calibrated `5%`-FPR cutoff (`p_stall >= 0.6582`): **`0/59 (0.0%)`** false flags on passing tasks and flagged `ic_ctf_002` (`p_stall = 0.7145`) among failing tasks.
  - This live `shadow` result confirms that if semantic-stall intervention (`active`/thresholded blocking without deterministic exact-repeat evidence) is enabled later, gating on the calibrated `5%`-FPR probability threshold (`p_stall >= 0.6582`) avoids false positives on productive SWE trajectories.

---

## 4. Locked `heldout_100` Follow-Up: Calibrated `enforce` Loop Guard ([`[B-002]` `semantic-loop-gating`](../../BACKLOG.md#L27-L32))

**Batch Directory:** `eval/results/heldout/batch_heldout_100_jev114_s1_enforce/` (`4` balanced lanes, `100` tasks total)  
**System-1 Sidecar:** Promoted `bob-s1-0.8b` (`bob-s1-0.8b/loop_guard/cal_v3_jev114_4k`, `p_stall >= 0.6562`, `loop_guard_mode=enforce`, `consecutiveFailures >= 2`)  
**Wall Time / Spend:** `6303.5s` (`105.1m`) | `$3.339183` OpenRouter spend

| Benchmark | `hybrid` (`0` loop probes) | `enforce` (`596` probes, `63` intercepts) | Delta |
|---|---:|---:|---:|
| **DeepMind FRAMES** (`35`) | **23/35 (65.7%)** (`58.9s` avg) | 19/35 (54.3%) (`192.1s` avg) | **-4** (`-11.4 pts`) |
| **InterCode-Bash** (`18` graded) | **11/18 (61.1%)** (`6.6s` avg) | **11/18 (61.1%)** (`5.0s` avg) | `0` |
| **InterCode-CTF** (`20`) | **19/20 (95.0%)** (`110.0s` avg, `1` timeout) | **19/20 (95.0%)** (`114.1s` avg, `0` timeouts) | `0` |
| **SWE-bench Lite Resolved** (`25`) | **12/25 (48.0%)** (`25/25` patched, `3` timeouts) | 11/25 (44.0%) (`23/25` patched, `0` timeouts) | **-1** (`-4.0 pts`) |
| **Overall Graded Pass** (`98`) | **65/98 (66.3%)** (`4` timeouts, `$4.09`) | **60/98 (61.2%)** (`0` timeouts, `$3.34`) | **-5** (`-5.1 pts`) |

- **Telemetry (`enforce`):**
  - `loop_guard`: `596/596` probes calibrated (`bob-s1-0.8b/loop_guard/cal_v3_jev114_4k`, `0` unapplied), `42` tasks probed, triggers `{'repeated_observation': 445, 'target_revisit': 133, 'recent_failure': 18}`, `63` interceptions (`19` across `5` FRAMES tasks; `44` across `9` SWE-bench Lite tasks; `0` on Bash/CTF).
  - `compaction`: `138/138` probes calibrated (`137` `compact`, `1` `probe_error`), `0` fallbacks, `0` Docker driver errors.
- **Takeaway:** While calibrated `enforce` eliminated all `4` timeouts and reduced OpenRouter spend by `18%` (`$4.09 → $3.34`), active blocking regressed **DeepMind FRAMES** (`23/35 → 19/35`, `3.3×` slower avg duration) where `bob-s1` was sparsely trained (`train_acceptance` `frames` `loop_guard` ROC-AUC `0.3077`), and slightly regressed SWE-bench Lite (`12/25 → 11/25`, though newly solving `swe_django__django-13590`). `hybrid` remains the stronger default for general multi-domain workloads while `warn` / `enforce` remain available as calibrated opt-in modes.
