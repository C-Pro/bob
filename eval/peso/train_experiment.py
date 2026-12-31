"""Continual PESO trainer with atomic checkpoints, deterministic resume, and diagnostics.

Supports:
  - sft
  - sft_replay
  - sft_replay_peso
  - sft_replay_peso_self_distill (approximation: bounded_sequential_topk_kl)

Follows eval/jev/train_experiment.py conventions: seeded scheduling, bounded steps,
gitignored eval/peso/runs & eval/peso/checkpoints, atomic snapshots, and strict
constant-adapter invariants across consolidation cycles (Skill A -> Skill B).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
from torch.nn import functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from eval.peso.peso import (
    PESO_GROUPING,
    FrozenAdapterReference,
    compute_adapter_diagnostics,
    compute_effective_rank_penalty,
    compute_peso_loss,
    extract_lora_matrix_groups,
    load_adapter_weights_into_model,
)

SUPPORTED_MODES = ("sft", "sft_replay", "sft_replay_peso", "sft_replay_peso_self_distill")
SUPPORTED_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
SELF_DISTILL_APPROX_LABEL = "bounded_sequential_topk_kl"
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEFAULT_CHECKPOINTS_DIR = Path(__file__).resolve().parent / "checkpoints"
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _LoRAParamHolder(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)


class LoRALinear(nn.Module):
    """Minimal LoRA-wrapped linear matching PEFT parameter naming (*.lora_A.<adapter>.weight)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        rank: int,
        alpha: float,
        adapter_name: str = "default",
        init_b_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.adapter_name = adapter_name

        base_w = torch.empty((d_out, d_in), dtype=torch.float32)
        nn.init.kaiming_uniform_(base_w, a=math.sqrt(5))
        self.register_buffer("base_weight", base_w)

        a_w = torch.empty((rank, d_in), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_w, a=math.sqrt(5))
        b_w = torch.zeros((d_out, rank), dtype=torch.float32)
        if init_b_std > 0.0:
            nn.init.normal_(b_w, mean=0.0, std=init_b_std)

        self.lora_A = nn.ModuleDict({adapter_name: _LoRAParamHolder(a_w)})
        self.lora_B = nn.ModuleDict({adapter_name: _LoRAParamHolder(b_w)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.base_weight.to(dtype=x.dtype))
        a_w = self.lora_A[self.adapter_name].weight
        b_w = self.lora_B[self.adapter_name].weight
        delta = F.linear(F.linear(x.to(dtype=a_w.dtype), a_w), b_w) * self.scaling
        return out + delta.to(dtype=out.dtype)


class _TinyAttentionBlock(nn.Module):
    def __init__(self, hidden: int, *, rank: int, alpha: float, adapter_name: str, init_b_std: float) -> None:
        super().__init__()
        self.self_attn = nn.ModuleDict({
            "q_proj": LoRALinear(hidden, hidden, rank=rank, alpha=alpha, adapter_name=adapter_name, init_b_std=init_b_std),
            "k_proj": LoRALinear(hidden, hidden, rank=rank, alpha=alpha, adapter_name=adapter_name, init_b_std=init_b_std),
            "v_proj": LoRALinear(hidden, hidden, rank=rank, alpha=alpha, adapter_name=adapter_name, init_b_std=init_b_std),
            "o_proj": LoRALinear(hidden, hidden, rank=rank, alpha=alpha, adapter_name=adapter_name, init_b_std=init_b_std),
        })
        self.norm = nn.LayerNorm(hidden)
        for p in self.norm.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        q = self.self_attn["q_proj"](h)
        k = self.self_attn["k_proj"](h)
        v = self.self_attn["v_proj"](h)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(h.shape[-1]))
        t_len = scores.shape[-1]
        causal = torch.triu(torch.ones((t_len, t_len), device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return x + self.self_attn["o_proj"](torch.matmul(attn, v))


class TinyLoRALM(nn.Module):
    """Synthetic causal LM with canonical LoRA module naming for CPU smoke & math tests."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 2,
        rank: int = 4,
        alpha: float = 8.0,
        adapter_name: str = "default",
        init_b_std: float = 0.01,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rank = rank
        self.alpha = float(alpha)
        self.adapter_name = adapter_name

        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.embed_tokens.weight.requires_grad_(False)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            _TinyAttentionBlock(hidden_size, rank=rank, alpha=alpha, adapter_name=adapter_name, init_b_std=init_b_std)
            for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


def compute_fixed_prefix_drift(
    model: nn.Module,
    ref_logits: torch.Tensor,
    prefix_ids: torch.Tensor,
) -> float:
    """Mean KL(ref || cand) over a fixed token prefix."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        cand_logits = model(prefix_ids.to(device=next(model.parameters()).device)).logits.to(dtype=torch.float32)
        ref_f = ref_logits.to(device=cand_logits.device, dtype=torch.float32)
        log_ref = F.log_softmax(ref_f, dim=-1)
        log_cand = F.log_softmax(cand_logits, dim=-1)
        kl = torch.sum(log_ref.exp() * (log_ref - log_cand), dim=-1).mean()
        val = float(kl.item())
    if was_training:
        model.train()
    return val


def compute_tool_call_validity(texts: Sequence[str]) -> float:
    total = 0
    valid = 0
    for txt in texts:
        for block in _TOOL_CALL_BLOCK_RE.findall(txt):
            total += 1
            try:
                parsed = json.loads(block)
            except ValueError:
                continue
            if (
                isinstance(parsed, dict)
                and isinstance(parsed.get("name"), str)
                and bool(parsed["name"].strip())
                and isinstance(parsed.get("arguments"), dict)
            ):
                valid += 1
    return 1.0 if total == 0 else valid / total


def compute_repetition_rate(token_seqs: Sequence[Sequence[int]], *, n: int = 4) -> float:
    total_ngrams = 0
    unique_ngrams: set[tuple[int, ...]] = set()
    for seq in token_seqs:
        if len(seq) < n:
            continue
        for i in range(len(seq) - n + 1):
            total_ngrams += 1
            unique_ngrams.add(tuple(seq[i : i + n]))
    if total_ngrams == 0:
        return 0.0
    return 1.0 - (len(unique_ngrams) / total_ngrams)


def _grad_l2_norm(params: Sequence[nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().to(dtype=torch.float32)
            sq += float(torch.sum(g * g).item())
    return math.sqrt(sq)


def _compute_dataset_digest(
    micro_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    replay_flags: Sequence[bool] | None,
    final_turn_masks: Sequence[torch.Tensor] | None = None,
) -> str:
    h = hashlib.sha256()
    for idx, (inp, lbl) in enumerate(micro_batches):
        h.update(f"mb{idx}:{tuple(inp.shape)}:{tuple(lbl.shape)}:".encode("utf-8"))
        h.update(inp.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
        h.update(lbl.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
        if replay_flags is not None:
            h.update(b"R" if replay_flags[idx] else b"P")
        if final_turn_masks is not None:
            h.update(b"FT")
            h.update(final_turn_masks[idx].detach().to(device="cpu", dtype=torch.uint8).contiguous().numpy().tobytes())
    return h.hexdigest()


def _write_checkpoint_contents(
    dst_dir: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    reference: FrozenAdapterReference,
    config_digest: str,
    dataset_digest: str,
    global_step: int,
    supervised_tokens_seen: int,
    adapter_name: str,
    ref_prefix_logits: torch.Tensor | None = None,
    final_turn_sup_tokens_seen: int = 0,
    weighted_sup_tokens_seen: float = 0.0,
) -> None:
    groups, _ = extract_lora_matrix_groups(model, adapter_name=adapter_name, include_frozen=True)
    tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in sorted(groups.items())}
    safetensors_save_file(tensors, str(dst_dir / "adapter.safetensors"))

    rng_tensors: dict[str, torch.Tensor] = {"torch_rng_state": torch.get_rng_state()}
    if torch.cuda.is_available():
        for dev_idx, st in enumerate(torch.cuda.get_rng_state_all()):
            rng_tensors[f"cuda_rng_state_{dev_idx}"] = st.detach().to(device="cpu")
    safetensors_save_file(rng_tensors, str(dst_dir / "rng_torch.safetensors"))

    if ref_prefix_logits is not None:
        safetensors_save_file(
            {"ref_prefix_logits": ref_prefix_logits.detach().to(device="cpu", dtype=torch.float32).contiguous()},
            str(dst_dir / "ref_prefix_logits.safetensors"),
        )

    torch.save(optimizer.state_dict(), dst_dir / "optimizer.pt")
    torch.save(scheduler.state_dict() if scheduler is not None else {}, dst_dir / "scheduler.pt")
    (dst_dir / "rng_python.json").write_text(json.dumps(random.getstate()), encoding="utf-8")
    meta = {
        **reference.to_metadata_dict(),
        "config_digest": config_digest,
        "dataset_digest": dataset_digest,
        "global_step": global_step,
        "supervised_tokens_seen": supervised_tokens_seen,
        "final_turn_sup_tokens_seen": final_turn_sup_tokens_seen,
        "weighted_sup_tokens_seen": weighted_sup_tokens_seen,
    }
    (dst_dir / "checkpoint_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _atomic_save_checkpoint(
    ckpt_dir: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    reference: FrozenAdapterReference,
    config_digest: str,
    dataset_digest: str,
    global_step: int,
    supervised_tokens_seen: int,
    adapter_name: str,
    ref_prefix_logits: torch.Tensor | None = None,
    final_turn_sup_tokens_seen: int = 0,
    weighted_sup_tokens_seen: float = 0.0,
) -> Path:
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt_dir.exists():
        tmp_dir = ckpt_dir.parent / f".{ckpt_dir.name}.tmp_{os.getpid()}_{global_step}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        _write_checkpoint_contents(
            tmp_dir, model=model, optimizer=optimizer, scheduler=scheduler,
            reference=reference, config_digest=config_digest, dataset_digest=dataset_digest,
            global_step=global_step, supervised_tokens_seen=supervised_tokens_seen,
            adapter_name=adapter_name, ref_prefix_logits=ref_prefix_logits,
            final_turn_sup_tokens_seen=final_turn_sup_tokens_seen,
            weighted_sup_tokens_seen=weighted_sup_tokens_seen,
        )
        os.replace(tmp_dir, ckpt_dir)
        return ckpt_dir

    # Crash-safe overwrite: write immutable version directory and atomically swap LATEST.json.
    versions_dir = ckpt_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    version_id = f"v_{global_step}_{os.getpid()}_{time.monotonic_ns()}"
    tmp_dir = versions_dir / f".{version_id}.tmp"
    ver_dir = versions_dir / version_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _write_checkpoint_contents(
        tmp_dir, model=model, optimizer=optimizer, scheduler=scheduler,
        reference=reference, config_digest=config_digest, dataset_digest=dataset_digest,
        global_step=global_step, supervised_tokens_seen=supervised_tokens_seen,
        adapter_name=adapter_name, ref_prefix_logits=ref_prefix_logits,
        final_turn_sup_tokens_seen=final_turn_sup_tokens_seen,
        weighted_sup_tokens_seen=weighted_sup_tokens_seen,
    )
    os.replace(tmp_dir, ver_dir)
    ptr_tmp = ckpt_dir / f".LATEST.json.tmp_{os.getpid()}"
    ptr_tmp.write_text(json.dumps({"version": version_id, "global_step": global_step}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(ptr_tmp, ckpt_dir / "LATEST.json")
    # Prune superseded immutable versions AFTER pointer publication so disk state stays bounded.
    for entry in versions_dir.iterdir():
        if entry.is_dir() and entry.name != version_id and not entry.name.startswith("."):
            shutil.rmtree(entry)
    return ckpt_dir


def _tupleify_rng(obj: Any) -> Any:
    if isinstance(obj, list):
        return tuple(_tupleify_rng(x) for x in obj)
    return obj


def _load_checkpoint(
    ckpt_dir: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    reference: FrozenAdapterReference,
    config_digest: str,
    dataset_digest: str,
    device: torch.device,
    adapter_name: str,
) -> tuple[int, int, torch.Tensor | None, int, float]:
    ptr_path = ckpt_dir / "LATEST.json"
    if ptr_path.is_file():
        ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
        ckpt_dir = ckpt_dir / "versions" / str(ptr["version"])
    meta = json.loads((ckpt_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
    reference.validate_compatibility(meta)
    if str(meta.get("reference_digest") or "") != reference.reference_digest:
        raise ValueError(
            f"Resume reference_digest mismatch: ckpt={meta.get('reference_digest')!r} vs active={reference.reference_digest!r}"
        )
    if str(meta.get("config_digest") or "") != config_digest:
        raise ValueError(
            f"Resume config_digest mismatch: ckpt={meta.get('config_digest')!r} vs active={config_digest!r}"
        )
    if str(meta.get("dataset_digest") or "") != dataset_digest:
        raise ValueError(
            f"Resume dataset_digest mismatch: ckpt={meta.get('dataset_digest')!r} vs active={dataset_digest!r}"
        )

    adapter_tensors = safetensors_load_file(str(ckpt_dir / "adapter.safetensors"), device=str(device))
    groups, _ = extract_lora_matrix_groups(model, adapter_name=adapter_name, include_frozen=True)
    if sorted(groups.keys()) != sorted(adapter_tensors.keys()):
        raise ValueError("Resume adapter keys mismatch")
    with torch.no_grad():
        for k, param in groups.items():
            param.copy_(adapter_tensors[k].to(device=param.device, dtype=param.dtype))

    # Load optimizer/scheduler strictly with weights_only=True.
    opt_state = torch.load(ckpt_dir / "optimizer.pt", map_location=device, weights_only=True)
    optimizer.load_state_dict(opt_state)
    sched_state = torch.load(ckpt_dir / "scheduler.pt", map_location=device, weights_only=True)
    if scheduler is not None and sched_state:
        scheduler.load_state_dict(sched_state)

    rng_py = json.loads((ckpt_dir / "rng_python.json").read_text(encoding="utf-8"))
    random.setstate(_tupleify_rng(rng_py))
    rng_all = safetensors_load_file(str(ckpt_dir / "rng_torch.safetensors"), device="cpu")
    torch.set_rng_state(rng_all["torch_rng_state"].to(dtype=torch.uint8))
    if torch.cuda.is_available():
        cuda_states = [
            rng_all[f"cuda_rng_state_{i}"].to(dtype=torch.uint8)
            for i in range(torch.cuda.device_count())
            if f"cuda_rng_state_{i}" in rng_all
        ]
        if len(cuda_states) == torch.cuda.device_count() and cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)

    ref_prefix_path = ckpt_dir / "ref_prefix_logits.safetensors"
    loaded_prefix = (
        safetensors_load_file(str(ref_prefix_path), device="cpu")["ref_prefix_logits"]
        if ref_prefix_path.is_file()
        else None
    )
    return (
        int(meta["global_step"]),
        int(meta["supervised_tokens_seen"]),
        loaded_prefix,
        int(meta.get("final_turn_sup_tokens_seen", 0)),
        float(meta.get("weighted_sup_tokens_seen", 0.0)),
    )


def _prune_checkpoints(ckpt_root: Path, max_checkpoints: int) -> None:
    if max_checkpoints <= 0:
        return
    step_dirs = sorted(
        [d for d in ckpt_root.iterdir() if d.is_dir() and d.name.startswith("step_")],
        key=lambda d: int(d.name.split("_", 1)[1]),
    )
    while len(step_dirs) > max_checkpoints:
        victim = step_dirs.pop(0)
        shutil.rmtree(victim)


def build_final_turn_mask(labels: torch.Tensor) -> torch.Tensor:
    """Return a boolean mask selecting ONLY the final contiguous supervised block per row.

    Strictly a subset of ``labels != -100``; never unmasks any masked token.
    """
    if labels.ndim != 2:
        raise ValueError(f"labels must be 2D (B, T), got shape {tuple(labels.shape)}")
    valid = labels != -100
    mask = torch.zeros_like(valid, dtype=torch.bool)
    for row_idx in range(labels.shape[0]):
        nz = valid[row_idx].nonzero(as_tuple=False).flatten()
        if nz.numel() == 0:
            continue
        end = int(nz[-1].item())
        start = end
        while start > 0 and bool(valid[row_idx, start - 1].item()):
            start -= 1
        mask[row_idx, start : end + 1] = True
    return mask


@dataclass(frozen=True)
class TrainConfig:
    mode: str = "sft_replay_peso"
    steps: int = 4
    grad_accum_steps: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    peso_lambda: float = 2.0
    rank_reg_weight: float = 0.0
    distill_weight: float = 0.25
    distill_topk: int = 8
    distill_max_positions: int = 64
    final_turn_loss_weight: float = 1.0
    seed: int = 42
    rank: int = 4
    alpha: float = 8.0
    checkpoint_every: int = 2
    max_checkpoints: int = 2
    adapter_name: str = "default"
    device: str = "cpu"
    dtype: str = "fp32"

    def validate(self) -> None:
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode={self.mode!r}; expected one of {SUPPORTED_MODES}")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype={self.dtype!r}; expected one of {sorted(SUPPORTED_DTYPES)}")
        if type(self.steps) is not int or self.steps <= 0:
            raise ValueError(f"steps must be > 0, got {self.steps!r}")
        if type(self.grad_accum_steps) is not int or self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be > 0, got {self.grad_accum_steps!r}")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {self.lr!r}")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be finite and > 0, got {self.max_grad_norm!r}")
        if not math.isfinite(self.peso_lambda) or self.peso_lambda < 0.0:
            raise ValueError(f"peso_lambda must be finite and >= 0, got {self.peso_lambda!r}")
        if isinstance(self.final_turn_loss_weight, bool) or not math.isfinite(self.final_turn_loss_weight) or self.final_turn_loss_weight < 1.0:
            raise ValueError(f"final_turn_loss_weight must be finite and >= 1.0, got {self.final_turn_loss_weight!r}")
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError(f"rank must be > 0, got {self.rank!r}")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError(f"alpha must be finite and > 0, got {self.alpha!r}")
        if type(self.checkpoint_every) is not int or self.checkpoint_every < 0:
            raise ValueError(f"checkpoint_every must be >= 0, got {self.checkpoint_every!r}")
        if type(self.max_checkpoints) is not int or self.max_checkpoints <= 0:
            raise ValueError(f"max_checkpoints must be > 0, got {self.max_checkpoints!r}")
        if type(self.distill_topk) is not int or self.distill_topk <= 0:
            raise ValueError(f"distill_topk must be > 0, got {self.distill_topk!r}")
        if type(self.distill_max_positions) is not int or self.distill_max_positions <= 0:
            raise ValueError(f"distill_max_positions must be > 0, got {self.distill_max_positions!r}")
        if self.dtype == "fp16" and torch.device(self.device).type == "cpu":
            raise ValueError("dtype='fp16' is unsupported on device='cpu'; use 'fp32' or 'bf16'")

    def digest(self) -> str:
        payload: dict[str, Any] = {
            "mode": self.mode,
            "steps": self.steps,
            "grad_accum_steps": self.grad_accum_steps,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "peso_lambda": self.peso_lambda,
            "rank_reg_weight": self.rank_reg_weight,
            "distill_weight": self.distill_weight,
            "distill_topk": self.distill_topk,
            "distill_max_positions": self.distill_max_positions,
            "seed": self.seed,
            "rank": self.rank,
            "alpha": self.alpha,
            "adapter_name": self.adapter_name,
            "dtype": self.dtype,
            "schedule": "cosine_0.1",
        }
        if self.final_turn_loss_weight != 1.0:
            payload["final_turn_loss_weight"] = float(self.final_turn_loss_weight)
        return _sha256_text(_canonical_json(payload))


def _collect_macro_step_distill_cache(
    model: nn.Module,
    reference: FrozenAdapterReference,
    step_mbs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    topk: int,
    max_positions: int,
    adapter_name: str,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Single-backbone sequential adapter switch caching top-k ref logprobs under a macro-step budget."""
    groups, _ = extract_lora_matrix_groups(model, adapter_name=adapter_name, include_frozen=True)
    saved_cand = {k: v.detach().clone() for k, v in groups.items()}
    was_training = model.training
    caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    remaining = max_positions

    try:
        load_adapter_weights_into_model(model, reference, adapter_name=adapter_name)
        model.eval()
        with torch.no_grad():
            for inp, lbl in step_mbs:
                if remaining <= 0:
                    caches.append(None)
                    continue
                inp_d = inp.to(device=device)
                lbl_d = lbl.to(device=device)
                valid_coords = (lbl_d[:, 1:] != -100).nonzero(as_tuple=False)
                if valid_coords.numel() == 0:
                    caches.append(None)
                    continue
                take = min(remaining, int(valid_coords.shape[0]))
                sel_coords = valid_coords[:take]
                remaining -= take
                # Index supervised positions BEFORE casting to FP32 to avoid full-vocab FP32 materialization.
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    raw_logits = model(inp_d).logits[:, :-1, :]
                pos_logits = raw_logits[sel_coords[:, 0], sel_coords[:, 1]].to(dtype=torch.float32)
                k = min(topk, int(pos_logits.shape[-1]))
                top_vals, top_idx = torch.topk(pos_logits, k=k, dim=-1)
                ref_log_probs = F.log_softmax(top_vals, dim=-1)
                caches.append((sel_coords, top_idx, ref_log_probs))
    finally:
        with torch.no_grad():
            for k, param in groups.items():
                param.copy_(saved_cand[k])
        if was_training:
            model.train()
    return caches


def run_training_loop(
    model: nn.Module,
    micro_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    cfg: TrainConfig,
    *,
    run_dir: Path,
    checkpoint_dir: Path,
    init_from_adapter: Path | None = None,
    resume_from_checkpoint: Path | None = None,
    replay_flags: Sequence[bool] | None = None,
    final_turn_masks: Sequence[torch.Tensor] | None = None,
    eval_callback: Callable[[nn.Module, int], Mapping[str, Any]] | None = None,
    fixed_prefix_ids: torch.Tensor | None = None,
    stop_after_step: int | None = None,
) -> dict[str, Any]:
    """Run deterministic single-backbone continual PESO training with grad-accum invariance & resume."""
    cfg.validate()
    if not micro_batches:
        raise ValueError("micro_batches must be non-empty")
    if final_turn_masks is not None:
        if len(final_turn_masks) != len(micro_batches):
            raise ValueError("final_turn_masks length must match micro_batches length")
        for idx, (ft_m, (_, lbl)) in enumerate(zip(final_turn_masks, micro_batches)):
            if ft_m.shape != lbl.shape:
                raise ValueError(f"final_turn_masks[{idx}] shape {tuple(ft_m.shape)} != labels shape {tuple(lbl.shape)}")
            if ft_m.dtype != torch.bool:
                raise ValueError(f"final_turn_masks[{idx}] must have dtype=torch.bool, got {ft_m.dtype}")
            if bool((ft_m & (lbl == -100)).any().item()):
                raise ValueError(f"final_turn_masks[{idx}] attempts to unmask a -100 token")
            # Enforce exact subset of final contiguous supervised block when weighting is active.
            if cfg.final_turn_loss_weight > 1.0:
                allowed_ft = build_final_turn_mask(lbl.detach().to(device="cpu")).to(device=ft_m.device)
                if bool((ft_m & ~allowed_ft).any().item()):
                    raise ValueError(f"final_turn_masks[{idx}] selects tokens outside the final supervised turn")

    is_replay_mode = cfg.mode in ("sft_replay", "sft_replay_peso", "sft_replay_peso_self_distill")
    n_batches = len(micro_batches)
    if is_replay_mode and replay_flags is None:
        raise ValueError(f"mode={cfg.mode!r} requires explicit replay_flags matching micro_batches")
    if replay_flags is not None:
        if len(replay_flags) != n_batches:
            raise ValueError("replay_flags length must match micro_batches length")
        if cfg.mode == "sft" and any(replay_flags):
            raise ValueError("mode='sft' must not contain replay-tagged micro-batches")
        full_scheduled_replay = sum(
            1
            for s in range(cfg.steps)
            for k in range(cfg.grad_accum_steps)
            if replay_flags[(s * cfg.grad_accum_steps + k) % n_batches]
        )
        if is_replay_mode and full_scheduled_replay == 0:
            raise ValueError(
                f"mode={cfg.mode!r} schedules zero replay micro-batches within steps={cfg.steps} * grad_accum={cfg.grad_accum_steps}"
            )
    else:
        full_scheduled_replay = 0

    device = torch.device(cfg.device)
    amp_enabled = cfg.dtype != "fp32"
    amp_dtype = SUPPORTED_DTYPES[cfg.dtype]
    _seed_everything(cfg.seed)
    run_dir = Path(run_dir)
    checkpoint_dir = Path(checkpoint_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    groups, pairs = extract_lora_matrix_groups(model, adapter_name=cfg.adapter_name, include_frozen=False)
    trainable_params = list(groups.values())

    parent_digest: str | None = None
    if init_from_adapter is not None:
        pred_ref = FrozenAdapterReference.load(init_from_adapter, device=device)
        current_meta = FrozenAdapterReference.from_model(
            model, adapter_name=cfg.adapter_name, rank=cfg.rank, alpha=cfg.alpha, device="cpu"
        )
        current_meta.validate_compatibility(pred_ref)
        load_adapter_weights_into_model(model, pred_ref, adapter_name=cfg.adapter_name)
        parent_digest = pred_ref.reference_digest

    reference = FrozenAdapterReference.from_model(
        model,
        adapter_name=cfg.adapter_name,
        rank=cfg.rank,
        alpha=cfg.alpha,
        parent_adapter_digest=parent_digest,
        device=device,
    )
    cfg_digest = cfg.digest()
    ds_digest = _compute_dataset_digest(
        micro_batches,
        replay_flags,
        final_turn_masks if (cfg.final_turn_loss_weight > 1.0 and final_turn_masks is not None) else None,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.steps, 1), eta_min=cfg.lr * 0.1)

    start_step = 0
    sup_tokens_seen = 0
    final_turn_sup_tokens_seen = 0
    weighted_sup_tokens_seen = 0.0
    ref_prefix_logits: torch.Tensor | None = None
    if resume_from_checkpoint is not None:
        (
            start_step,
            sup_tokens_seen,
            ref_prefix_logits,
            final_turn_sup_tokens_seen,
            weighted_sup_tokens_seen,
        ) = _load_checkpoint(
            Path(resume_from_checkpoint),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            reference=reference,
            config_digest=cfg_digest,
            dataset_digest=ds_digest,
            device=device,
            adapter_name=cfg.adapter_name,
        )

    use_peso = cfg.mode in ("sft_replay_peso", "sft_replay_peso_self_distill") and cfg.peso_lambda > 0.0
    use_distill = cfg.mode == "sft_replay_peso_self_distill" and cfg.distill_weight > 0.0

    # Compute fixed-prefix baseline ONLY from initial reference weights (never recompute on resume).
    if fixed_prefix_ids is not None and ref_prefix_logits is None:
        model.eval()
        with torch.no_grad():
            ref_prefix_logits = model(fixed_prefix_ids.to(device=device)).logits.detach().cpu()

    metrics_path = run_dir / "metrics.jsonl"
    metrics_rows: list[dict[str, Any]] = []
    model.train()
    scaling = cfg.alpha / cfg.rank
    t0 = time.monotonic()
    scheduled_replay_seen = 0
    use_ft_weight = cfg.final_turn_loss_weight > 1.0
    end_step = min(cfg.steps, stop_after_step) if stop_after_step is not None else cfg.steps
    for step in range(start_step, end_step):
        optimizer.zero_grad(set_to_none=True)
        step_indices = [(step * cfg.grad_accum_steps + k) % n_batches for k in range(cfg.grad_accum_steps)]
        step_mbs = [micro_batches[idx] for idx in step_indices]
        step_ft_masks: list[torch.Tensor | None] = [
            (final_turn_masks[idx] if final_turn_masks is not None else build_final_turn_mask(micro_batches[idx][1]))
            if use_ft_weight
            else None
            for idx in step_indices
        ]
        if replay_flags is not None:
            scheduled_replay_seen += sum(1 for idx in step_indices if replay_flags[idx])
        step_sup_tokens = sum(int((lbl[:, 1:] != -100).sum().item()) for _, lbl in step_mbs)
        if step_sup_tokens <= 0:
            raise ValueError(f"Step {step} contains zero supervised tokens")
        step_ft_tokens = 0
        step_weighted_tokens = float(step_sup_tokens)
        if use_ft_weight:
            step_weighted_tokens = 0.0
            for (_, lbl), ft_m in zip(step_mbs, step_ft_masks):
                assert ft_m is not None
                valid_s = lbl[:, 1:] != -100
                ft_s = ft_m.bool()[:, 1:] & valid_s
                n_ft = int(ft_s.sum().item())
                n_other = int((valid_s & ~ft_s).sum().item())
                step_ft_tokens += n_ft
                step_weighted_tokens += n_other + n_ft * float(cfg.final_turn_loss_weight)

        distill_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(step_mbs)
        distill_total_positions = 0
        if use_distill:
            distill_caches = _collect_macro_step_distill_cache(
                model,
                reference,
                step_mbs,
                device=device,
                topk=cfg.distill_topk,
                max_positions=cfg.distill_max_positions,
                adapter_name=cfg.adapter_name,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            distill_total_positions = sum(int(c[0].shape[0]) for c in distill_caches if c is not None)

        step_task_loss = 0.0
        step_distill_loss = 0.0

        for (inp, lbl), cached_distill, ft_m in zip(step_mbs, distill_caches, step_ft_masks):
            inp_d = inp.to(device=device)
            lbl_d = lbl.to(device=device)
            mb_sup = int((lbl_d[:, 1:] != -100).sum().item())
            if mb_sup == 0:
                continue

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(inp_d).logits[:, :-1, :]
            logits = logits.to(dtype=torch.float32)
            shift_lbl = lbl_d[:, 1:]
            if use_ft_weight:
                assert ft_m is not None
                valid_s = shift_lbl != -100
                ft_s = ft_m.to(device=device, dtype=torch.bool)[:, 1:] & valid_s
                tok_w = torch.where(
                    valid_s,
                    torch.where(ft_s, float(cfg.final_turn_loss_weight), 1.0),
                    0.0,
                )
                ce_per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    shift_lbl.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                ce_sum = torch.sum(ce_per_tok * tok_w.reshape(-1))
                mb_loss = ce_sum / float(step_weighted_tokens)
                step_task_loss += float((ce_sum.detach() / float(step_weighted_tokens)).item())
            else:
                ce_sum = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    shift_lbl.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                mb_loss = ce_sum / float(step_sup_tokens)
                step_task_loss += float((ce_sum.detach() / float(step_sup_tokens)).item())

            if cached_distill is not None and distill_total_positions > 0:
                coords, top_idx, ref_log_probs = cached_distill
                stud_pos = logits[coords[:, 0], coords[:, 1]].gather(-1, top_idx)
                stud_log_probs = F.log_softmax(stud_pos, dim=-1)
                d_sum = torch.sum(ref_log_probs.exp() * (ref_log_probs - stud_log_probs))
                scaled_d = cfg.distill_weight * (d_sum / float(distill_total_positions))
                mb_loss = mb_loss + scaled_d
                step_distill_loss += float(scaled_d.detach().item())

            mb_loss.backward()

        task_grad_norm = _grad_l2_norm(trainable_params)
        prox_loss_val = 0.0
        raw_kl_val = 0.0
        prox_grad_norm = 0.0

        if use_peso:
            pre_grads = [
                p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                for p in trainable_params
            ]
            prox_tensor, raw_kl_val, _ = compute_peso_loss(
                model, reference, lam=cfg.peso_lambda, adapter_name=cfg.adapter_name
            )
            prox_loss_val = float(prox_tensor.detach().item())
            prox_tensor.backward()
            delta_sq = 0.0
            for p, prev_g in zip(trainable_params, pre_grads):
                cur_g = p.grad.detach() if p.grad is not None else torch.zeros_like(p)
                dg = (cur_g - prev_g).to(dtype=torch.float32)
                delta_sq += float(torch.sum(dg * dg).item())
            prox_grad_norm = math.sqrt(delta_sq)

        if cfg.rank_reg_weight > 0.0:
            erank_pen = compute_effective_rank_penalty(model, scaling=scaling, adapter_name=cfg.adapter_name)
            if erank_pen is not None and erank_pen.requires_grad:
                (cfg.rank_reg_weight * erank_pen).backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        sup_tokens_seen += step_sup_tokens
        final_turn_sup_tokens_seen += step_ft_tokens
        weighted_sup_tokens_seen += step_weighted_tokens
        next_step = step + 1
        diag = compute_adapter_diagnostics(model, reference, scaling=scaling, adapter_name=cfg.adapter_name)
        drift = (
            compute_fixed_prefix_drift(model, ref_prefix_logits, fixed_prefix_ids)
            if (ref_prefix_logits is not None and fixed_prefix_ids is not None)
            else None
        )
        peak_mem = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

        tool_valid_diag: float | None = None
        rep_rate_diag: float | None = None
        diag_source = "unavailable"
        if eval_callback is not None and (
            (cfg.checkpoint_every > 0 and next_step % cfg.checkpoint_every == 0) or next_step == end_step
        ):
            ev_out = eval_callback(model, next_step)
            if isinstance(ev_out, Mapping):
                if "generated_texts" in ev_out and ev_out["generated_texts"] is not None:
                    tool_valid_diag = compute_tool_call_validity(ev_out["generated_texts"])
                    diag_source = "generated"
                if "generated_token_seqs" in ev_out and ev_out["generated_token_seqs"] is not None:
                    rep_rate_diag = compute_repetition_rate(ev_out["generated_token_seqs"], n=4)
                    diag_source = "generated"

        row: dict[str, Any] = {
            "step": next_step,
            "mode": cfg.mode,
            "task_loss": step_task_loss,
            "prox_loss": prox_loss_val,
            "raw_peso_kl": raw_kl_val,
            "distill_loss": step_distill_loss,
            "total_loss": step_task_loss + prox_loss_val + step_distill_loss,
            "task_grad_norm": task_grad_norm,
            "prox_grad_norm": prox_grad_norm,
            "grad_norm_ratio": prox_grad_norm / max(task_grad_norm, 1e-12),
            "mean_effective_rank": diag["mean_effective_rank"],
            "min_effective_rank": diag["min_effective_rank"],
            "max_effective_rank": diag["max_effective_rank"],
            "update_l2_norm": diag["update_l2_norm"],
            "relative_update_norm": diag["relative_update_norm"],
            "fixed_prefix_kl_drift": drift,
            "tool_call_valid_rate": tool_valid_diag,
            "repetition_rate": rep_rate_diag,
            "diagnostics_source": diag_source,
            "supervised_tokens_seen": sup_tokens_seen,
            "final_turn_loss_weight": float(cfg.final_turn_loss_weight),
            "final_turn_sup_tokens_seen": final_turn_sup_tokens_seen,
            "weighted_sup_tokens_seen": weighted_sup_tokens_seen,
            "peak_memory_bytes": peak_mem,
            "elapsed_sec": time.monotonic() - t0,
        }
        if use_distill:
            row["self_distill_approximation"] = SELF_DISTILL_APPROX_LABEL
        metrics_rows.append(row)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

        if cfg.checkpoint_every > 0 and (next_step % cfg.checkpoint_every == 0 or next_step == end_step):
            _atomic_save_checkpoint(
                checkpoint_dir / f"step_{next_step}",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                reference=reference,
                config_digest=cfg_digest,
                dataset_digest=ds_digest,
                global_step=next_step,
                supervised_tokens_seen=sup_tokens_seen,
                adapter_name=cfg.adapter_name,
                ref_prefix_logits=ref_prefix_logits,
                final_turn_sup_tokens_seen=final_turn_sup_tokens_seen,
                weighted_sup_tokens_seen=weighted_sup_tokens_seen,
            )
            _prune_checkpoints(checkpoint_dir, cfg.max_checkpoints)

    final_ref = FrozenAdapterReference.from_model(
        model,
        adapter_name=cfg.adapter_name,
        rank=cfg.rank,
        alpha=cfg.alpha,
        parent_adapter_digest=reference.reference_digest,
        device="cpu",
    )
    final_adapter_dir = run_dir / "final_adapter"
    final_ref.save(final_adapter_dir)

    summary: dict[str, Any] = {
        "mode": cfg.mode,
        "dtype": cfg.dtype,
        "config_digest": cfg_digest,
        "dataset_digest": ds_digest,
        "reference_digest": reference.reference_digest,
        "parent_adapter_digest": parent_digest,
        "final_adapter_digest": final_ref.reference_digest,
        "final_adapter_dir": str(final_adapter_dir),
        "grouping": PESO_GROUPING,
        "rank": cfg.rank,
        "alpha": cfg.alpha,
        "scaling": scaling,
        "num_projections": len(pairs),
        "scheduled_replay_micro_batches": scheduled_replay_seen,
        "full_schedule_replay_micro_batches": full_scheduled_replay,
        "steps_completed": end_step,
        "supervised_tokens_seen": sup_tokens_seen,
        "final_turn_loss_weight": float(cfg.final_turn_loss_weight),
        "final_turn_sup_tokens_seen": final_turn_sup_tokens_seen,
        "weighted_sup_tokens_seen": weighted_sup_tokens_seen,
        "self_distill_approximation": SELF_DISTILL_APPROX_LABEL if use_distill else None,
        "diagnostics_source": metrics_rows[-1]["diagnostics_source"] if metrics_rows else "unavailable",
        "last_metrics": metrics_rows[-1] if metrics_rows else None,
    }
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _make_synthetic_batches(seed: int, *, num_batches: int = 8, seq_len: int = 16, vocab_size: int = 64) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(num_batches):
        inp = torch.randint(0, vocab_size, (1, seq_len), generator=gen)
        lbl = inp.clone()
        lbl[:, : seq_len // 2] = -100
        batches.append((inp, lbl))
    return batches


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Continual PESO trainer (smoke or profile-driven).")
    p.add_argument("--smoke", action="store_true", help="Run synthetic TinyLoRALM smoke training.")
    p.add_argument("--mode", choices=SUPPORTED_MODES, default="sft_replay_peso")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--peso-lambda", type=float, default=2.0)
    p.add_argument("--final-turn-loss-weight", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--alpha", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=2)
    p.add_argument("--max-checkpoints", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=sorted(SUPPORTED_DTYPES.keys()), default="fp32")
    p.add_argument("--run-dir", default=str(DEFAULT_RUNS_DIR / "smoke"))
    p.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINTS_DIR / "smoke"))
    p.add_argument("--init-from-adapter", default=None)
    p.add_argument("--resume", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.smoke:
        raise SystemExit("Full HF/PEFT training requires Step 7 frozen datasets; pass --smoke for synthetic run.")
    cfg = TrainConfig(
        mode=args.mode,
        steps=args.steps,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        peso_lambda=args.peso_lambda,
        final_turn_loss_weight=args.final_turn_loss_weight,
        rank=args.rank,
        alpha=args.alpha,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        max_checkpoints=args.max_checkpoints,
        device=args.device,
        dtype=args.dtype,
    )
    _seed_everything(cfg.seed)
    model = TinyLoRALM(rank=cfg.rank, alpha=cfg.alpha)
    batches = _make_synthetic_batches(cfg.seed)
    replay_flags = ([False, False, False, True] * 2) if cfg.mode != "sft" else ([False] * len(batches))
    prefix = batches[0][0][:, :8]
    summary = run_training_loop(
        model,
        batches,
        cfg,
        run_dir=Path(args.run_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
        init_from_adapter=Path(args.init_from_adapter) if args.init_from_adapter else None,
        resume_from_checkpoint=Path(args.resume) if args.resume else None,
        replay_flags=replay_flags,
        fixed_prefix_ids=prefix,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
