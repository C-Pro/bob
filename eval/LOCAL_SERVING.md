# Local Actor Serving Recipes & Phase 5 Baseline Evidence

Operator runbook for serving a local Tier 1 open-weights actor model (`llm.*`) behind Bob's tiered model router (**Roadmap Phase 5: Local Open-Weights Actor Backend & Tiered Model Router**, [`ROADMAP.md`](../ROADMAP.md#L322-L370)), verifying endpoints with `bob --check-models --smoke`, and running isolated local-only evaluation gatekeeper checks via [`eval/harness/runner.py`](harness/runner.py).

> [!IMPORTANT]
> **Authentication, Loopback & Secret Isolation:** A self-hosted Tier 1 actor does **not** have to be keyless or on loopback. You can host it on another LAN machine (e.g., `https://gpu-box.lan/v1` or `http://192.168.1.50:15432/v1`) or on loopback with Bearer auth (`llm.api_key`) for defense-in-depth. Loopback (`127.0.0.1`, `localhost`, or `::1`) is only required when leaving `llm.api_key` empty; non-loopback endpoints require `llm.api_key`. `teacher.*` and `embedding.*` never inherit `llm.api_key` across origins, and `sleep.proposer_allow_unauthenticated` remains an independent setting solely for unauthenticated sleep-proposer calls.

---

## 1. Serving Recipes

The example commands below expose an OpenAI-compatible `/v1/chat/completions` endpoint bound to loopback (`127.0.0.1`) for single-host convenience. For multi-host LAN deployments, bind a LAN interface (or front the server with a TLS reverse proxy), enable server-side API-key auth (e.g., `--api-key` in `llama-server` or `vLLM`), and set the matching `llm.api_key` in Bob's config. Set `llm.adapter_id` whenever attaching a LoRA adapter so diagnostics and trajectory telemetry record the operator-asserted adapter label.

### A. `lemond` (Vulkan `llama-server` backend, recommended on AMD Radeon iGPUs)

Matches the backend used for Bob's locked `heldout_100` local `Qwen4-35B-A3B` evaluation:

```sh
lemond \
  --model Qwen4-35B-A3B-GGUF-UD-IQ4_XS \
  --host 127.0.0.1 \
  --port 15432 \
  --ctx-size 131072 \
  --spec-type draft-mtp \
  --spec-draft-n-max 1
```

### B. `llama-server` (Direct llama.cpp HTTP server, optional `--lora`)

For direct llama.cpp serving with an optional preloaded LoRA adapter:

```sh
llama-server \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS.gguf \
  --alias qwen4-35B-A3B \
  --host 127.0.0.1 \
  --port 15432 \
  --ctx-size 131072 \
  --spec-type draft-mtp \
  --spec-draft-n-max 1 \
  --jinja \
  --lora /path/to/adapter.gguf
```

### C. `vLLM` (GPU servers with preloaded `--lora-modules`)

For vLLM deployments serving a base model plus a preloaded LoRA adapter:

```sh
vllm serve Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 131072 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --enable-lora \
  --lora-modules bob-actor-v1=/path/to/lora_adapter
```

With vLLM preloaded LoRA, set `llm.model: "bob-actor-v1"` (or the base model name matching your route) and `llm.adapter_id: "bob-actor-v1"` in `~/.config/bob/config.yaml`.

---

## 2. Bob Configuration & Endpoint Verification

Create or update `~/.config/bob/config.yaml` (mode `0600`):

```yaml
llm:
  base_url: "http://127.0.0.1:15432/v1" # Or a LAN/TLS URL (e.g., "https://gpu-box.lan/v1")
  # api_key: "<local-or-lan-token>" # Optional on loopback; required on LAN/non-loopback hosts (recommended for defense-in-depth)
  model: "qwen4-35B-A3B"
  adapter_id: "bob-actor-v1" # Optional operator-asserted LoRA label
  # reasoning_budget_tokens: 1024 # Default for Qwen4* when unset; explicit 0 disables cap

# Optional Tier 2 teacher (remote origins require matching API key)
# teacher:
#   base_url: "https://openrouter.ai/api/v1"
#   api_key: "<openrouter-key>"
#   model: "qwen/qwen4-35b-a3b"
#   reasoning_budget_tokens: 0 # Independent from actor defaults

router:
  mode: "off" # "off" (default, Tier 1 only), "explicit", or "auto"
  allow_private: false
  escalate_on_stall: false
```

Run the sanitized diagnostics probe and synthetic completion + `echo_ping` tool-call smoke check (sends zero user/workspace data):

```sh
./bin/bob --config ~/.config/bob/config.yaml --check-models --smoke
```

Notes:
- `/models` discovery is joined to the normalized configured `base_url` (no hardcoded `/v1/models`). HTTP `404`/`405`/`501` reports `model_listed=unknown`.
- `adapter_verified` remains `operator_asserted` unless the server explicitly reports matching adapter metadata.
- Exit code is non-zero if any configured role is unreachable, returns a discovery HTTP error (e.g., `401`/`403`/`500`), or fails `--smoke` tool-call verification.

---

## 3. Running Local Gatekeeper Evaluations (`smoke_4.json`)

Pin evaluations strictly to Tier 1 and fail on any missing `model_route` telemetry or any Tier 2 dispatch (including failed attempts across any generation):

```sh
python3 eval/harness/runner.py eval/tasks/smoke_4.json \
  --base-url http://127.0.0.1:15432/v1 \
  --model qwen4-35B-A3B \
  --adapter-id bob-actor-v1 \
  --local-gatekeeper \
  --timeout 300
```

`--local-gatekeeper` automatically pins `--tier tier1`, refuses any explicit `--tier` other than `tier1` (including `auto` and `tier2`), supports both keyless loopback and authenticated loopback/LAN Tier 1 hosts (via `--api-key`, `BOB_EVAL_API_KEY` when `BOB_EVAL_BASE_URL` matches or is unset for non-loopback hosts, or matching-origin credentials), records `routing_metrics` in each rollout JSON and `summary.json`, and exits non-zero if any task produces `missing_route_telemetry`, `ambiguous_route_telemetry`, or `tier2_contamination`.

> **Credential Origin Binding:** `runner.py` binds `OPENAI_API_KEY` to `OPENAI_BASE_URL` (default `https://api.openai.com/v1`), binds `GEMINI_API_KEY` to `GEMINI_BASE_URL` (default `https://generativelanguage.googleapis.com/v1beta/openai/`), and ignores `BOB_EVAL_API_KEY` when `BOB_EVAL_BASE_URL` points to a different origin. Pass `--api-key` or `BOB_EVAL_API_KEY` (with matching or unset `BOB_EVAL_BASE_URL`) for custom remote or LAN endpoints.

---

## 4. Phase 5 Baseline Evidence (Measured Values Only)

### Host Hardware & Installed Serving Versions

Observed on the development host on 2026-12-20:

| Component | Measured Value |
| --- | --- |
| **CPU** | `AMD Ryzen 7 PRO 8840U w/ Radeon 780M Graphics` (`16` threads) |
| **System Memory** | `54Gi` total (`45Gi` available at check time) |
| **GPU / Vulkan Device** | `AMD Radeon 780M Graphics (RADV PHOENIX)` |
| **`lemond`** | `lemond version 2026.50.10` |
| **`llama-server`** | `version: 0.3.0-dev (build 1, commit 35999d1)` (`GNU 16.2.1`, Linux `x86_64`) |
| **Running Local Inference Daemon** | None running during Step 6 verification (live token/s throughput and fresh live `smoke_4.json` latency are therefore not fabricated below) |

### Prior Locked Local Actor Baseline (`heldout_100`)

From [`eval/results/qwen4_128k_rb1024_heldout_100_report.md`](results/qwen4_128k_rb1024_heldout_100_report.md) (pinned local actor, `128 KiB` soft compaction threshold with `reasoning_effort: "none"` compaction calls, default `reasoning_budget_tokens = 1024`):

| Field | Measured Value |
| --- | --- |
| **Pinned Model & Quant** | `qwen4-35B-A3B` (`Qwen4-35B-A3B-GGUF-UD-IQ4_XS`) |
| **Serving Stack** | `lemond` -> Vulkan `llama-server` (`--ctx-size 131072 --spec-type draft-mtp --spec-draft-n-max 1`) |
| **Context Size** | `131,072` tokens |
| **Adapter** | Base quantized model (no LoRA adapter attached) |
| **Overall Graded Pass** | `72/98` (`73.47%`; `2` ungraded in `intercode-bash`) |
| **SWE-bench Lite Resolved** | `17/25` (`68.0%`; note the `1024` budget cap was selected via sweep on those `25` SWE tasks) |
| **SWE-bench Lite Patched** | `24/25` (`96.0%`) |
| **Mean Task Duration** | `355.6s` across `100` tasks (`9.88h` cumulative, `~10h 04m` sequential wall time) |
| **Mean Compaction Duration** | `59.4s` across `26` compactions (`0` reasoning chars during summarization) |

### `eval/tasks/smoke_4.json` Gatekeeper Telemetry Verification

- **Manifest Tasks Verified:** `['ic_bash_fs1_000', 'ic_ctf_005', 'frames_019', 'swe_django__django-12983']`
- **Automated Gatekeeper & Routing Verification:** Verified deterministically via `python3 -m unittest discover -s eval/harness -p "test_runner*.py" -v` (`24` tests passing, covering keyless loopback isolation, `tier2_contamination`, `missing_route_telemetry`, blocked-attempt accounting, and non-zero exit enforcement) plus Go unit/integration suites in `internal/llm`, `internal/fsm`, `internal/agent`, `internal/trajectory`, `internal/cli`, and `cmd/bob`.
- **Live End-to-End Verification (Completed 2026-12-21, Phase 6 Step 1 carry-over):**
  - **Server Binary & Flags:** `~/.cache/lemonade/bin/llamacpp/vulkan-unsloth-b13146/llama-server` (`1.1.1-dev`, build `13146`, commit `963971fd8`) serving `Qwen4-35B-A3B-UD-IQ4_XS` (`--alias qwen4-35B-A3B --host 127.0.0.1 --port 15432 --ctx-size 131072 -fa on -b 4096 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 1 --jinja`).
  - **Startup & Memory Footprint:** Ready in `19s`. Idle server `VmRSS=11,532,820 kB` (`VmHWM=11,709,944 kB`), host `Mem` `42,363 MiB` used / `55,866 MiB` total (`13,502 MiB` available). Post-run `VmRSS=VmHWM=13,424,032 kB`, host `Mem` `45,143 MiB` used / `55,866 MiB` total (`10,722 MiB` available).
  - **`./bin/bob --check-models --smoke`:** `[tier1] origin=http://127.0.0.1:15432 model=qwen4-35B-A3B reachable=true model_listed=true http_status=200 tool_call_verified=true` (`4.080s`).
  - **`eval/harness/runner.py eval/tasks/smoke_4.json --local-gatekeeper --timeout 300`:** **4/4 (100.0%)** graded pass in `178.850s` wall time:
    - `ic_bash_fs1_000` (`intercode-bash`): PASS (`17.9s`, `route_event_count=3`, `tier1`)
    - `ic_ctf_005` (`intercode-ctf`): PASS (`17.3s`, `route_event_count=2`, `tier1`)
    - `frames_019` (`frames`): PASS (`37.5s`, `route_event_count=2`, `tier1`)
    - `swe_django__django-12983` (`swe-bench-lite`): PASS & Docker resolved (`76.5s` agent + validation, `1/1 FAIL_TO_PASS`, `15/15 PASS_TO_PASS`, `route_event_count=12`, `tier1`)
  - **Routing Integrity:** `tasks_with_route_telemetry=4`, `tasks_missing_route_telemetry=0`, `route_event_count=19`, `effective_tiers=["tier1"]`, `effective_models=["qwen4-35B-A3B"]`, `tier2_dispatched_tasks=0`, `escalation_blocked_tasks=0`, `gatekeeper_violations=[]`.
  - **Reasoning & Compaction Config:** `reasoning_budget_tokens=1024` (default), `compaction_soft_threshold_bytes=131072`.
