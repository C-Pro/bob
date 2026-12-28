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

---

## 5. Dynamic Adapter Lifecycle & Hot-Reload Runbooks (Phase 7)

Bob separates three operational guarantees during LoRA promotion and rollback (**Roadmap Phase 7**, [`conductor/tracks/adapter-lifecycle-and-hot-reload_20261228/spec.md`](../conductor/tracks/adapter-lifecycle-and-hot-reload_20261228/spec.md)):

| Guarantee | Meaning |
| --- | --- |
| **Bob daemon availability** | The `cmd/agent` process stays running across adapter switches (zero daemon restart required). |
| **Primary inference availability** | Whether new Tier 1 requests are admitted continuously (`blue_green`, `vLLM`) or paused briefly during a drained admission barrier (`preloaded`, `supervised_recycle`). |
| **Run-level weight consistency** | Every active durable FSM run and volatile tool loop stays pinned to the exact immutable `(deployment_id, manifest_sha256)` acquired at admission across retries, tool loops, compaction, synthesis, and fallback. Missing local deployments after S3 restore fail explicitly; Bob never silently reassigns weights or escalates degraded primary traffic to Tier 2. |

> [!NOTE]
> **Current Wiring Status:** `cmd/agent/main.go` currently installs `unconfiguredBackend` by default; automatic daemon config-flag wiring for `LlamaPreloadedBackend`, `LlamaBlueGreenBackend`, and `VLLMBackend` is follow-up integration work. Likewise, `internal/llm/probe.go` enforces `ProbeInventory` validation in unit tests, and no production CLI probe flag currently loads and passes `TrustedInventory` yet.

### A. Trusted Serving Inventory & `weights_verified`

HTTP 200 on `/models` and synthetic `--smoke` tool calls alone **never** prove resident weights. `internal/llm/probe.go` keeps `weights_verified: false` unless a trusted `ProbeInventory` binds successful model discovery (`model_listed=true`) and matching endpoint origin to `instance_id`, `executable_build`, exact expected `base_digest_sha256`, optional expected `quantization`/`startup_args`, and exact expected `active_adapter_sha256` whenever an adapter is configured. On the backend side, `LoadServingInventory` opens the inventory file with `O_NOFOLLOW` + `fstat` ownership/permission checks and strictly validates the endpoint URL (scheme, host, no userinfo/query/fragment).

### B. Supported Backend Modes

| Mode | Artifact | New Adapter Without Restart? | Cutover & Drain Semantics |
| --- | --- | --- | --- |
| `llama-server` (`preloaded`) | GGUF | Preloaded `--lora` slots only | Discovers via `GET /lora-adapters`, binds slot IDs + canonical paths to `ServingInventory`, pauses admission & drains active leases (`GlobalScaleSwitch: true`), sends **full scale vector** (`1.0` target, explicitly `0.0` for all unrelated slots), reads back & runs synthetic smoke probe |
| `llama-server` (`blue_green`) | GGUF | Yes (second server) | Verifies standby instance inventory + health + smoke, atomically swaps `PrimaryBinding`, drains old instance (true continuous admission when host RAM fits two servers) |
| `llama-server` (`supervised_recycle`) | GGUF | Yes (constrained RAM) | **Contract only** (`ExternalServerSupervisor`; optional helper deferred to `[B-017]`): drain-before-stop, abort on drain timeout, fresh instance-ID check, exact prior `LaunchSpec` replay on rollback |
| `vLLM` (`peft_runtime`) | PEFT dir | Yes (`POST /v1/load_lora_adapter`) | Loads under immutable digest-derived name (`peso_lora_<sha[:16]>`), smoke-tests exact model name, atomic `PrimaryBinding` swap, keeps prior resident for rollback & active runs; requires separate vLLM compatibility evidence (GGUF parity alone never certifies vLLM) |

> [!WARNING]
> **Observed `vulkan-unsloth-b13146` Startup Quirk:** On local `llama-server` build `b13146`, preloaded `--lora` slots reported `"scale": 1.0` in `GET /lora-adapters` even when launched with `--lora-init-without-apply`. Always call `InitializeToBase` (or apply an explicit all-zero scale vector via `POST /lora-adapters` and read back) before admitting bare-base traffic on preloaded instances.

### C. Launch Recipes & Manual Single-Host Recycle Workflow (Until `[B-017]` Ships)

#### 1. Manual Single-Host `llama-server` Recycle

Because `cmd/agent` is not yet wired to a built-in supervisor helper (`[B-017]`), **drain or stop active Bob traffic before stopping `llama-server`**:

1. Verify the candidate bundle locally:
   ```sh
   ./bin/bob adapters verify /path/to/adapter_manifest.json --expected-sha256 <manifest-sha256> --backend llama-server --base-gguf-sha256 <base-sha256> --runtime-build <build>
   ```
2. Drain/stop active traffic hitting `llama-server` so no in-flight run loses its pinned backend mid-loop.
3. Record the current running `llama-server` command line and `ServingInventory` so you can replay the exact prior launch spec on rollback.
4. Stop `llama-server`, restart it with the new `--lora /path/to/staged/adapter.gguf` (or preloaded slot list) and updated `ServingInventory` (fresh `instance_id`).
5. Confirm backend health and `bob adapters status` before resuming traffic.

#### 2. `llama-server` Blue/Green Pair (Operator-Managed)

Run two instances on distinct loopback ports with matching `base_digest_sha256`, `executable_build`, and `base_model`, each paired with a mode-`0600` `ServingInventory` JSON file (distinct `instance_id` and `endpoint`):

```sh
# Blue (base or current verified adapter) on :15432
llama-server -m /models/base.gguf --alias qwen4-35B-A3B --host 127.0.0.1 --port 15432 --ctx-size 131072

# Green (candidate adapter) on :15433
llama-server -m /models/base.gguf --alias qwen4-35B-A3B --host 127.0.0.1 --port 15433 --ctx-size 131072 --lora /var/lib/bob/adapters/store/<sha>/gguf/adapter.gguf
```

```json
{
  "backend_kind": "llama-server",
  "instance_id": "green-20261228",
  "endpoint": "http://127.0.0.1:15433",
  "executable_build": "vulkan-unsloth-b13146",
  "base_model": "qwen4-35B-A3B",
  "base_digest_sha256": "<64-char-hex-base-gguf-sha256>",
  "preloaded_slots": [
    {
      "slot_id": 0,
      "path": "/var/lib/bob/adapters/store/<sha>/gguf/adapter.gguf",
      "gguf_sha256": "<64-char-hex-gguf-sha256>",
      "manifest_sha256": "<64-char-hex-manifest-sha256>"
    }
  ]
}
```

#### 3. `vLLM` PEFT Runtime (Operator-Managed)

Enable dynamic LoRA loading on `vLLM` and pair it with a mode-`0600` `ServingInventory` binding `hf_model_id` and a 40-char `hf_revision`. Separate vLLM compatibility evidence is required; GGUF parity alone never certifies vLLM.

```sh
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen4-35B-A3B --revision <40-char-commit> --enable-lora --host 127.0.0.1 --port 18000
```

```json
{
  "backend_kind": "vllm",
  "instance_id": "vllm-20261228",
  "endpoint": "http://127.0.0.1:18000/v1",
  "executable_build": "vllm-0.8.0",
  "base_model": "Qwen/Qwen4-35B-A3B",
  "hf_model_id": "Qwen/Qwen4-35B-A3B",
  "hf_revision": "<40-char-commit>"
}
```

### D. Owner-Only Unix-Socket IPC & Operator CLI

Enable opt-in IPC in `cmd/agent` (`adapters.ipc_enabled: true` / `ADAPTER_IPC_ENABLED=true`, defaulting to `$XDG_RUNTIME_DIR/bob/adapters.sock` in a `0700` directory with `0600` socket permissions and `SO_PEERCRED` UID enforcement). The socket, its parent directory, `<data_dir>/adapters/` (`registry.db` + `store/`), and backend credentials are excluded from all sandbox mounts. Adapter promotion and rollback are **never** exposed through Besedka chat commands, LLM tools, or `bob -p`.

```sh
./bin/bob adapters status
./bin/bob adapters verify /path/to/adapter_manifest.json
./bin/bob adapters promote <manifest-sha256> --expected-generation <n> --manifest /path/to/adapter_manifest.json --wait
./bin/bob adapters rollback --expected-generation <n> --wait
./bin/bob adapters history
```

> [!NOTE]
> Production `POLICY_REGISTRY` and `ProductionTrustPolicy()` remain intentionally empty until human calibration sign-off (`7A.7`) freezes `peso-private-alignment-v2` and a candidate passes single-use `train_acceptance` (`7F`).

