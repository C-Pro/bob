# Local `Qwen4-35B-A3B` (`128 KiB` Compaction + `1024` Reasoning Budget) Held-Out 100 Evaluation Report

**Full Batch Directory (local untracked artifact, gitignored):** `eval/results/heldout/batch_heldout_100_qwen4_128k_noreason_rb1024/summary.json` (`100` tasks across `4` benchmark suites, executed sequentially)  
**SWE Sweep Directories (local untracked artifacts, gitignored):** `eval/results/heldout/batch_heldout_swe_qwen4_128k_noreason_rb{512,1024,2048}/summary.json` (`25` SWE-bench Lite tasks each)  
**Actor Model:** Local `qwen4-35B-A3B` (`Qwen4-35B-A3B-GGUF-UD-IQ4_XS` served via `lemond` -> Vulkan `llama-server` with `--ctx-size 131072 --spec-type draft-mtp --spec-draft-n-max 1`)  
**Seed Snapshot (local untracked artifact, gitignored):** `scratch/openrouter_full/seed_final` (`4` curated skills, isolated per-task DB)  
**SWE Actor Sandbox:** Rootless Docker `bob-swe-django:local`  
**Control-Plane Policy:** `compaction_soft_threshold_bytes = 131072` (`128 KiB`), `system1.compaction_enabled = false`, `reasoning_effort = "none"` on compaction calls, normal-mode Qwen4 default `reasoning_budget_tokens = 1024` (`loop_guard_mode = hybrid`)  
**Web Search Chain:** `exa -> tavily -> parallel -> searxng -> wikipedia`  
**Timing (Sequential Execution):** `9.88h` cumulative task execution duration (`355.6s` mean across `100` tasks); `~10h 04m` elapsed wall time (`01:01:42 UTC` to `11:05:49 UTC`, including harness/Docker grading overhead)

> [!WARNING]
> **Calibration Overlap Disclosure (`swe-bench-lite`):** The default `reasoning_budget_tokens = 1024` cap was selected after sweeping `{512, 1024, 2048}` on the `25` held-out SWE-bench Lite tasks (Section 2 below). Consequently, while the `72/98 (73.47%)` score is an accurate end-to-end measurement and the `75` non-SWE tasks (`25/35` FRAMES, `10/18` Bash, `20/20` CTF) were untouched during budget selection, the `17/25 (68.0%)` SWE-bench Lite subset reflects a budget tuned on those `25` tasks rather than an independent out-of-sample test. Future hyperparameter sweeps should use [`eval/tasks/train/`](../DATASET.md).

---

## 1. Locked `heldout_100` Headline Results

Resolved **72/98 gradable tasks (73.47%)** across all `100` held-out tasks (`2` ungraded tasks in `intercode-bash`), exercising Bob's default Qwen4 configuration (`reasoning_budget_tokens_explicit = null` -> `1024` injected in Go transport).

| Benchmark | Qwen4 Default (`rb=1024`, `128 KiB`, No-Reason Comp) | Qwen4 Unbounded (`64 KiB`, S1 Comp) | OpenRouter `qwen3.6` (`bob-s1` `jev114`) | Local `qwen3.6` (`system1_hardened`) |
|---|---:|---:|---:|---:|
| **DeepMind FRAMES** (`35`) | **25/35 (71.4%)** | 24/35 (68.6%) | 23/35 (65.7%) | 21/35 (60.0%) |
| **InterCode-Bash** (`18` graded) | 10/18 (55.6%) | 9/18 (50.0%) | **11/18 (61.1%)** | **11/18 (61.1%)** |
| **InterCode-CTF** (`20`) | **20/20 (100.0%)** | 19/20 (95.0%) | 19/20 (95.0%) | 19/20 (95.0%) |
| **SWE-bench Lite Resolved** (`25`, tuned) | **17/25 (68.0%)** | 11/25 (44.0%) | 12/25 (48.0%) | 8/25 (32.0%) |
| **SWE-bench Lite Patched** (`25`, tuned) | 24/25 (96.0%) | 17/25 (68.0%) | **25/25 (100.0%)** | 21/25 (84.0%) |
| **Overall Graded Pass (`98`)** | **72/98 (73.47%)** | 63/98 (64.29%) | 65/98 (66.33%) | 59/98 (60.20%) |
| **Timeouts (`>=1799s`)** | 6/100 (`5` SWE, `1` FRAMES) | 10/100 (`10` SWE) | **4/100** (`3` SWE, `1` CTF) | 14/100 (`12` SWE, `1` FRAMES, `1` CTF) |
| **Cumulative Task Duration** | `9.88h` (`~10h 04m` wall) | `10.63h` | `3.73h` | `17.59h` |

### Task-Level Deltas vs. Unbounded Qwen4 (`+10` Gained / `-1` Lost)
- **Gained (`10`):** `frames_002`, `frames_030`, `ic_bash_fs1_029`, `ic_ctf_070`, `swe_django__django-11422`, `swe_django__django-12700`, `swe_django__django-13447`, `swe_django__django-13964`, `swe_django__django-14534`, `swe_django__django-15498` (`0` regressions across Bash, CTF, or SWE).
- **Lost (`1`):** `frames_026`.

---

## 2. Reasoning Budget Calibration Sweep (SWE-bench Lite, `25` Held-Out Tasks)

Prior to promoting `1024` as the Qwen4 default, we benchmarked three candidate `reasoning_budget_tokens` limits (`512`, `1024`, `2048`) sequentially on the `25` held-out SWE-bench Lite tasks with the `128 KiB` gate and no-reasoning compaction enabled:

| Config | Resolved | Patched | Timeouts | Avg Dur (Cumulative) | Avg Iters | Mean / p90 / Max Reason (chars) | Compactions (Mean Dur) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4 `rb=512`** | `14/25` (`56.0%`) | **`25/25` (`100.0%`)** | **`4`** | **`814.2s`** (`5.65h`) | `42.8` | `882 / 2,107 / 2,531` | `13` (`63.0s`) |
| **Qwen4 `rb=1024`** | **`15/25` (`60.0%`)** | `24/25` (`96.0%`) | **`4`** | `950.8s` (`6.60h`) | `41.4` | `1,450 / 4,101 / 4,926` | `18` (`57.1s`) |
| **Qwen4 `rb=2048`** | **`15/25` (`60.0%`)** | `21/25` (`84.0%`) | `9` | `1106.6s` (`7.68h`) | `36.3` | `2,124 / 8,069 / 9,197` | `20` (`54.7s`) |
| **Qwen4 Unbounded (`64 KiB` + S1)** | `11/25` (`44.0%`) | `17/25` (`68.0%`) | `10` | `1197.0s` (`8.31h`) | `27.3` | `2,270 / 7,579 / 26,197` | `35` (`162.6s`) |

`1024` matched the top resolution rate (`15/25` in the sweep, reaching `17/25` on the subsequent full `heldout_100` run) while keeping SWE timeouts down at `4–5/25` vs `9/25` at `2048` and `10/25` unbounded.

---

## 3. Control-Plane, Compaction & Search Telemetry (`heldout_100`)

- **Reasoning Cap:** Mean `1,283` chars, median `462`, `p90 = 3,976`, max `4,871` chars across `100` tasks (`avg_turns = 14.8`), eliminating the `26k`-char reasoning stalls seen in unbounded runs (`max = 26,197` chars).
- **Compaction (`128 KiB` + `reasoning_effort: "none"`):** `26` total compactions (down from `36`), minimum trigger size `131,083` bytes, `0` reasoning chars generated during compaction summarization, and **`59.4s`** average compaction duration (down `63.8%` from **`163.9s`** in the `64 KiB` unbounded run).
- **System-1 Gate:** `compaction_gate_calls = 0`, `loop_guard_calls = 0`.
- **Web Search (FRAMES):** `127/127` `web_search` calls succeeded with `0` errors (`127/127` served by `exa`).
