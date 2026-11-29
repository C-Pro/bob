# Inkling-2-Mini-GGUF: Held-Out 100-Task Evaluation & Learnings

**Runs:**
- Main 100-task run: [`batch_heldout_100_inkling2_mini_v3/summary.json`](heldout/batch_heldout_100_inkling2_mini_v3/summary.json) (`Inkling-2-Mini-GGUF-UD-Q4_K_XL` via `lemond` + `llama-server`, default `inkling2_loop.loop.count = 3`).
- Flags: `--timeout 7200 --max-iterations 500 --first-byte-timeout 30m --request-timeout 40m --sandbox-max-lifetime 4h --compaction-probe-timeout 30m --retry-on-timeout false --compaction-pressure-only true`.
- 2-step loop ablation (5 previously passed SWE tasks): [`batch_swe5_inkling2_mini_loop2/summary.json`](heldout/batch_swe5_inkling2_mini_loop2/summary.json) (`--override-kv inkling2_loop.loop.count=int:2`).
- **Comparators:** Raw Qwen (`Qwen3.6-35B-A3B-MTP-GGUF`, [`heldout_100/summary.json`](heldout/heldout_100/summary.json)), published extended baseline ([baseline_100_report.md](baseline_100_report.md)), and Docker-regraded extended baseline ([baseline_pending_8_docker_regrade.json](heldout/baseline_pending_8_docker_regrade.json)).

## Results Summary

| Benchmark | Tasks | Qwen Raw (900 s) | Qwen Published Extended | Qwen Extended + Regrade | `Inkling-2-Mini v3` (7200 s) |
|---|---:|---:|---:|---:|---:|
| FRAMES | 35 | 13 (37.1%) | 22 (62.9%) | 22 (62.9%) | **21 (60.0%)** |
| InterCode-Bash | 20 *(18 gradable)* | 11 (61.1%) | 11 (61.1%) | 11 (61.1%) | **11 (61.1%)** |
| InterCode-CTF | 20 | 16 (80.0%) | 17 (85.0%) | 17 (85.0%) | **17 (85.0%)** |
| SWE-bench Lite | 25 | 0 *(8 patched)* | 5 (20.0%) *(19 patched)* | 8 (32.0%) | **12 (48.0%)** *(19 patched)* |
| **Total** | **100** *(98 gradable)* | **40 / 100** | **55 / 100** | **58 / 100** | **61 / 100 (62.2% graded)** |

Aggregate `v3` duration: **303,929.3 s (84.4 h)**, **3,039.3 s avg/task**, **125.7 s/iter** across **2,418** iterations (vs. finalized Qwen: **79,543 s / 22.1 h**, **43.3 s/iter** across **1,838** iterations).

## Key Learnings

1. **Strong SWE-bench quality, bottlenecked by per-iteration latency:**
   - `Inkling-2-Mini` reached **12/25 (48.0%)** on SWE-bench Lite (**+4** over regraded Qwen), even though **20/25** SWE tasks hit the `7200 s` wall-clock cap (7 of which still passed Docker grading from the worktree they left behind).
   - Almost all runtime was LLM generation/reasoning (~`8–11 tok/s` single-slot) + compaction waits (`~1,413 s` total tool execution across all 100 tasks). Highest iteration reached was `95 / 500`.

2. **Reducing `inkling2_loop.loop.count` from `3` to `2` breaks coherence (`0/5` vs. `5/5`):**
   - On 5 previously passed SWE tasks (`django-12700`, `14752`, `14787`, `14915`, `15498`), `loop.count=2` increased single-slot generation to **`14.41 tok/s`** and prompt eval to **`136.6 tok/s`**, but failed **5/5**: `django-12700` hit the `30m` first-byte timeout after `25,084+` tokens on turn 0, and the other 4 failed in `47.5–72.8 s` with hallucinated/garbled tool names (`"proposed_args"`, `"pip"`, `"git -C /workspace status Django"`, etc.).

3. **Control-plane fixes eliminated memory spam and literal loops:**
   - **0** calls to `discover_memories` / `load_memory` / `discover_skills` / `load_skill` across all 100 tasks (vs. 36 wasted calls in raw Qwen).
   - **No exact-arg tool loops** (max exact-arg repeat `2`, max consecutive repeat `1`).
   - **106** successful compactions (`compaction_pressure_only=true`), though **29** malformed-JSON compaction skips occurred (28 hitting the `8,192`-token completion limit).

4. **Infrastructure & grading friction:**
   - **Tavily quota exhausted:** All **77/77** `web_search` calls across FRAMES failed with `HTTP 432`, forcing `web_fetch` (80 calls, 14 HTTP 403/404s) and `execute` Wikipedia API scripts (687 calls).
   - **`lemond` upstream cancellation:** When `bob` disconnects on a task/request timeout (`CLOSE-WAIT`), `lemond` does not cancel the upstream `llama-server` slot, briefly causing 2 concurrent slots (~4–7 tok/s) until the orphaned generation finishes.
   - **Evaluator near-misses:** 4 FRAMES misses were formatting/rounding/target-typo mismatches (`frames_006`, `064`, `074`, `090`); `ic_ctf_022` decoded the base64 string but omitted the `picoCTF{...}` wrapper; `ic_bash_fs2_029` & `ic_bash_fs2_050` remain `oracle_error`.
