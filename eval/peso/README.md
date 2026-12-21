# `eval/peso` — Offline Shared-Path PESO & Knowledge Seeding Pipeline

Single-device offline continual learning pipeline for **Roadmap Phase 6 (`offline-peso-knowledge-seeding_20261221`)**.

See [`conductor/tracks/offline-peso-knowledge-seeding_20261221/spec.md`](../../conductor/tracks/offline-peso-knowledge-seeding_20261221/spec.md) and [`plan.md`](../../conductor/tracks/offline-peso-knowledge-seeding_20261221/plan.md).

## Single-Device Sequential Lifecycle

```text
collect -> unload inference -> train -> unload training -> export GGUF -> serve candidate -> evaluate
```

Never run `llama-server` and PyTorch ROCm training simultaneously on a unified-RAM host.

## Environment Setup

Always pass an explicit backend extra (`--extra cpu`, `--extra rocm`, or `--extra cuda`) when syncing, and `--no-sync` when running inside an already-synced environment. Do not run unqualified `uv run --project eval/peso`. `cuda-qlora` is an optional companion strictly to `--extra cuda` (declared incompatible with `cpu` and `rocm`).

```bash
# GPU-free inspection / unit tests
uv sync --project eval/peso --extra cpu --group dev

# AMD ROCm host (local Radeon 780M; Python 3.12 cached ROCm 6.4 wheels)
uv sync --project eval/peso --python 3.12 --extra rocm --group dev

# NVIDIA CUDA host (24-80 GB VRAM)
uv sync --project eval/peso --extra cuda --group dev
# Optional CUDA-only QLoRA
uv sync --project eval/peso --extra cuda --extra cuda-qlora --group dev
```

## Running Tests & Tools (from repo root)

```bash
# CPU-only unit tests (no GPU runtime required)
python3 -m unittest discover -s eval/peso/tests -v
uv run --project eval/peso --no-sync python -m unittest discover -s eval/peso/tests -v

# Profile inspection & probes
uv run --project eval/peso --no-sync python -m eval.peso.model_profiles inspect --help
uv run --project eval/peso --no-sync python -m eval.peso.model_profiles probe-parity --help
uv run --project eval/peso --no-sync python -m eval.peso.model_profiles probe-feasibility --help
```

## Documented Parity Tolerances (`probe-parity`)

Exact integer prompt token IDs are shared between PEFT and `llama-server /completion` (with `tokens_evaluated == len(token_ids)` enforced when returned). Default acceptance gates:

| Metric | Default Threshold | Scope |
| --- | :---: | --- |
| `min_nonzero` | `> 1e-3` | Per-prompt max `\|Δ_peft\|` and `\|Δ_gguf\|` |
| `min_overlap` | `>= 32` | Per-prompt overlapping top-`k` token IDs |
| `max_prompt_mae` | `<= 0.35` | Per-prompt logprob delta MAE |
| `min_prompt_corr` | `>= 0.85` | Per-prompt delta Pearson `r` |
| `max_mae` | `<= 0.25` | Aggregate logprob delta MAE |
| `min_corr` | `>= 0.90` | Aggregate delta Pearson `r` |
| `min_continuation_match_rate` | `>= 1.0` | Fraction of off/on greedy 16-token continuations matching PEFT exactly (`F16` default); `peft_changed == gguf_changed` must hold per prompt |

All deltas must be finite (`NaN`/`Inf` rejected), prompt ID sets must match identically without duplicates, and greedy 16-token continuations must pass `validate_continuation_agreement()` for `report["ok"]` to be `true`.

## Step 1 Feasibility & Compatibility Summary (Reverified 2026-12-21)

Host: `AMD Ryzen 7 PRO 8840U w/ Radeon 780M Graphics` (`54 GiB` unified RAM), `torch==2.9.1+rocm6.4` (`HIP 6.4.43484-123eb5128`), `transformers==5.24.1`, `peft==0.22.0`, `llama-server 1.1.1-dev` (`vulkan-unsloth-b13146`, commit `963971fd8`).

### Nonzero PEFT -> GGUF -> `llama-server --lora` Parity (`Qwen/Qwen2.5-1.5B-Instruct`, rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, F16 base GGUF)

| Stage | Target Modules | GGUF Pairs | Rank / Alpha | GGUF Size | Tokens | Max `\|Δ_peft\|` | Max `\|Δ_gguf\|` | MAE | Pearson `r` | Exact Cont. Match (Off / On) | Verdict |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `initial` (`q/k/v/o`) | 112 | 112 | 8 / 16.0 | 4.37 MB | 354 | 1.5912 | 1.4555 | 0.0606 | 0.9800 | 3/3 / 3/3 | **PASS** |
| `expanded` (`q/k/v/o + gate/up/down`) | 196 | 196 | 8 / 16.0 | 18.49 MB | 307 | 3.0729 | 3.2924 | 0.0745 | 0.9934 | 3/3 / 3/3 | **PASS** |

Per-prompt metrics:
- `initial`: `p1_factual` (`n=118`, `MAE=0.0085`, `r=0.9997`), `p2_code` (`n=117`, `MAE=0.0798`, `r=0.9926`), `p3_tool` (`n=119`, `MAE=0.0934`, `r=0.9723`); 2/3 continuations changed under adapter (`p1_factual`, `p3_tool`).
- `expanded`: `p1_factual` (`n=93`, `MAE=0.0085`, `r=0.99996`, top-1 changed in both PEFT and GGUF), `p2_code` (`n=104`, `MAE=0.1409`, `r=0.9956`), `p3_tool` (`n=110`, `MAE=0.0675`, `r=0.9940`); 2/3 continuations changed (`p1_factual`, `p3_tool`).

Provenance pins recorded in `parity_report.json`:
- `convert_lora_to_gguf.py`: `/home/cpro/.unsloth/llama.cpp/convert_lora_to_gguf.py` (SHA-256 `9d278b02b1a7a848372f893015c078d150b5c0590859310c1a133440e772ff95`, `source_commit=8c5da94e7138913b96438b2c665236c996aa281c`, `release_tag=b12966-mix-e49c75f`).
- Base F16 GGUF SHA-256: `861846a9018e59e7ed96d1bd922f915f58dedb1e3b9d505407d2f2197da4e3fe`.
- `chat_template_sha256`: `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`.
- Note on base HF-to-GGUF conversion: `unsloth` `conversion/qwen.py` calls `_set_vocab_sentencepiece()` before checking whether `tokenizer.model` exists, so environments without `sentencepiece` hit `ModuleNotFoundError` instead of falling back to `_set_vocab_gpt2()`.

### Single-Device ROCm Training Feasibility (`Qwen/Qwen2.5-1.5B-Instruct`, `bf16` base, `fp32` PEFT adapters, grad ckpt, `r=8`, `bs=1`)

| Stage | `seq_len` | Trainable Params (Actual = Formula) | Actual Adapter Bytes (`fp32`) | Steady Step Time | Throughput | Peak GPU Alloc / Reserved | GPU Free After (of 50.0 GB) | Host `MemAvailable` Before -> After | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `initial` | 1024 | 2,179,072 = 2,179,072 | 8,716,288 | 3.05 s | 335.8 tok/s | 5.62 GB / 6.48 GB | 43.16 GB | 45.66 GB -> 38.75 GB | **PASS** |
| `expanded` | 2048 | 9,232,384 = 9,232,384 | 36,929,536 | 10.62 s | 192.8 tok/s | 7.98 GB / 9.95 GB | 39.70 GB | 45.78 GB -> 35.60 GB | **PASS** |

Note: Analytical `activation_estimate_bytes` (~0.14–0.28 GB) underestimates peak training memory because it omits the FP32 cross-entropy logits buffer over the 151,936-token vocabulary; rely on measured `probe-feasibility` results when sizing runs.

### Target Profile Selection Verdict

- **Selected viable local engineering target:** `compact_dense_qwen2_5_1_5b` (`Qwen/Qwen2.5-1.5B-Instruct`) — both `initial` and `expanded` stages verified for GGUF delta parity (including 6/6 exact greedy continuation matches) and ROCm training headroom.
- **Conditional profile (`qwen4_35b_a3b_moe`):** Retained and unit-tested for rented single-GPU CUDA hosts (80 GB VRAM). **Not feasible to train locally** on this 54 GiB unified-RAM ROCm host (BF16 frozen weights alone ≈ 65–70 GiB, no CUDA QLoRA on ROCm iGPU, HF safetensors not locally cached).
- **Phase 5 live serving carry-over:** Completed on `Qwen4-35B-A3B-UD-IQ4_XS` (`4/4` on `eval/tasks/smoke_4.json` in `178.85s`, `19` verified `tier1` route events). See [`eval/LOCAL_SERVING.md`](../LOCAL_SERVING.md#evaltaskssmoke_4json-gatekeeper-telemetry-verification).
