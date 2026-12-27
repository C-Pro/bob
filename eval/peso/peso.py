"""Exact published per-matrix PESO (arXiv:2510.25093v3) proximal regularization & rank-space diagnostics.

Each flattened A matrix and each flattened B matrix of every adapted projection forms one distinct
group g. Proximal loss is computed strictly in FP32 via stable log_softmax:

    L_PESO(v_t) = lam * sum_{g=1}^{G} KL(softmax(v_t^(g)) || softmax(v_{t-1}^(g)))
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch.nn import functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

PESO_GROUPING = "per_matrix_AB"
_LORA_PARAM_RE = re.compile(r"^(?P<prefix>.+)\.lora_(?P<side>A|B)\.(?P<adapter>[^.]+)\.weight$")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _compute_reference_digest(
    weights: Mapping[str, torch.Tensor],
    *,
    adapter_name: str,
    rank: int,
    alpha: float,
    scaling: float,
    target_modules: Sequence[str],
    module_shapes: Mapping[str, Sequence[int]],
    grouping: str,
) -> str:
    h = hashlib.sha256()
    meta_header = _canonical_json({
        "adapter_name": adapter_name,
        "rank": rank,
        "alpha": float(alpha),
        "scaling": float(scaling),
        "target_modules": list(sorted(target_modules)),
        "module_shapes": {k: [int(v[0]), int(v[1])] for k, v in sorted(module_shapes.items())},
        "grouping": grouping,
    })
    h.update(f"META:{meta_header}\n".encode("utf-8"))
    for key in sorted(weights.keys()):
        t = weights[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        header = f"{key}:{tuple(t.shape)}:float32\n".encode("utf-8")
        h.update(header)
        h.update(t.numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def _verify_module_scalings(
    model: nn.Module,
    pairs: Sequence[tuple[str, torch.Tensor, torch.Tensor]],
    *,
    adapter_name: str,
    expected_scaling: float,
) -> None:
    modules_by_name = dict(model.named_modules())
    for prefix, _, _ in pairs:
        mod = modules_by_name.get(prefix)
        if mod is None or not hasattr(mod, "scaling"):
            raise ValueError(f"Module {prefix!r} missing required scaling attribute for LoRA verification")
        raw_scaling = getattr(mod, "scaling")
        if isinstance(raw_scaling, Mapping):
            if adapter_name not in raw_scaling:
                raise ValueError(f"Module {prefix!r} scaling map missing adapter {adapter_name!r}")
            actual = float(raw_scaling[adapter_name])
        else:
            actual = float(raw_scaling)
        if not math.isclose(actual, float(expected_scaling), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"LoRA scaling mismatch on {prefix!r}: module={actual} vs expected={expected_scaling}"
            )


def extract_lora_matrix_groups(
    model: nn.Module,
    *,
    adapter_name: str = "default",
    include_frozen: bool = False,
) -> tuple[dict[str, torch.Tensor], list[tuple[str, torch.Tensor, torch.Tensor]]]:
    """Discover per-matrix LoRA A/B parameter groups and verify exact pairing and shapes."""
    groups: dict[str, torch.Tensor] = {}
    by_prefix: dict[str, dict[str, torch.Tensor]] = {}

    for name, param in model.named_parameters():
        m = _LORA_PARAM_RE.match(name)
        if not m:
            continue
        if m.group("adapter") != adapter_name:
            continue
        if not include_frozen and not param.requires_grad:
            continue
        if param.ndim != 2:
            raise ValueError(f"LoRA parameter {name!r} must be 2D, got shape {tuple(param.shape)}")
        if name in groups:
            raise ValueError(f"Duplicate LoRA parameter name discovered: {name!r}")
        prefix = m.group("prefix")
        side = m.group("side")
        groups[name] = param
        by_prefix.setdefault(prefix, {})[side] = param

    if not by_prefix:
        raise ValueError(f"Zero LoRA A/B projections discovered for adapter {adapter_name!r}")

    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for prefix in sorted(by_prefix.keys()):
        entry = by_prefix[prefix]
        if "A" not in entry or "B" not in entry:
            raise ValueError(f"Unpaired LoRA projection {prefix!r}: found sides {sorted(entry.keys())}")
        a_mat = entry["A"]
        b_mat = entry["B"]
        if a_mat.shape[0] != b_mat.shape[1]:
            raise ValueError(
                f"LoRA rank mismatch for {prefix!r}: A={tuple(a_mat.shape)} vs B={tuple(b_mat.shape)}"
            )
        pairs.append((prefix, a_mat, b_mat))

    ordered_groups = {k: groups[k] for k in sorted(groups.keys())}
    return ordered_groups, pairs


def infer_module_shapes(pairs: Sequence[tuple[str, torch.Tensor, torch.Tensor]]) -> dict[str, tuple[int, int]]:
    return {prefix: (int(a_mat.shape[1]), int(b_mat.shape[0])) for prefix, a_mat, b_mat in pairs}


@dataclass(frozen=True)
class FrozenAdapterReference:
    """Immutable frozen v_{t-1} adapter snapshot used as the PESO KL reference."""

    adapter_name: str
    rank: int
    alpha: float
    scaling: float
    target_modules: tuple[str, ...]
    module_shapes: dict[str, tuple[int, int]]
    grouping: str
    reference_digest: str
    weights: dict[str, torch.Tensor]
    parent_adapter_digest: str | None = None

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        adapter_name: str = "default",
        rank: int,
        alpha: float,
        target_modules: Sequence[str] | None = None,
        module_shapes: Mapping[str, Sequence[int]] | None = None,
        parent_adapter_digest: str | None = None,
        device: torch.device | str | None = None,
    ) -> "FrozenAdapterReference":
        if type(rank) is not int or rank <= 0:
            raise ValueError(f"rank must be a positive int, got {rank!r}")
        if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
            raise ValueError(f"alpha must be finite and > 0, got {alpha!r}")
        groups, pairs = extract_lora_matrix_groups(model, adapter_name=adapter_name, include_frozen=True)
        for prefix, a_mat, b_mat in pairs:
            if int(a_mat.shape[0]) != rank or int(b_mat.shape[1]) != rank:
                raise ValueError(
                    f"Projection {prefix!r} rank mismatch: expected {rank}, got A={tuple(a_mat.shape)} B={tuple(b_mat.shape)}"
                )

        inferred_targets = tuple(prefix for prefix, _, _ in pairs)
        resolved_targets = tuple(sorted(target_modules)) if target_modules is not None else inferred_targets
        if resolved_targets != inferred_targets:
            raise ValueError(
                f"Target module allowlist mismatch: expected {list(resolved_targets)}, discovered {list(inferred_targets)}"
            )

        inferred_shapes = infer_module_shapes(pairs)
        if module_shapes is not None:
            expected_shapes = {k: (int(v[0]), int(v[1])) for k, v in sorted(module_shapes.items())}
            if expected_shapes != inferred_shapes:
                raise ValueError(
                    f"Module shapes mismatch: expected {expected_shapes}, discovered {inferred_shapes}"
                )
        else:
            expected_shapes = inferred_shapes

        scaling = float(alpha) / float(rank)
        _verify_module_scalings(model, pairs, adapter_name=adapter_name, expected_scaling=scaling)

        target_device = torch.device(device) if device is not None else torch.device("cpu")
        cloned: dict[str, torch.Tensor] = {}
        for key, param in groups.items():
            cloned[key] = param.detach().to(device=target_device, dtype=torch.float32).clone().requires_grad_(False)

        digest = _compute_reference_digest(
            cloned,
            adapter_name=adapter_name,
            rank=rank,
            alpha=float(alpha),
            scaling=scaling,
            target_modules=resolved_targets,
            module_shapes=expected_shapes,
            grouping=PESO_GROUPING,
        )
        return cls(
            adapter_name=adapter_name,
            rank=rank,
            alpha=float(alpha),
            scaling=scaling,
            target_modules=resolved_targets,
            module_shapes=expected_shapes,
            grouping=PESO_GROUPING,
            reference_digest=digest,
            weights=cloned,
            parent_adapter_digest=parent_adapter_digest,
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling": self.scaling,
            "target_modules": list(self.target_modules),
            "module_shapes": {k: list(v) for k, v in sorted(self.module_shapes.items())},
            "grouping": self.grouping,
            "reference_digest": self.reference_digest,
            "parent_adapter_digest": self.parent_adapter_digest,
            "num_groups": len(self.weights),
        }

    def validate_compatibility(self, other: "FrozenAdapterReference | Mapping[str, Any]") -> None:
        meta = other.to_metadata_dict() if isinstance(other, FrozenAdapterReference) else dict(other)
        if int(meta.get("rank", -1)) != self.rank:
            raise ValueError(f"Incompatible LoRA rank: ref={self.rank} vs other={meta.get('rank')!r}")
        if not math.isclose(float(meta.get("alpha", -1.0)), self.alpha, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Incompatible LoRA alpha: ref={self.alpha} vs other={meta.get('alpha')!r}")
        if not math.isclose(float(meta.get("scaling", -1.0)), self.scaling, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Incompatible LoRA scaling: ref={self.scaling} vs other={meta.get('scaling')!r}")
        if str(meta.get("grouping") or "") != self.grouping:
            raise ValueError(f"Incompatible PESO grouping: ref={self.grouping!r} vs other={meta.get('grouping')!r}")
        other_targets = tuple(sorted(meta.get("target_modules") or []))
        if other_targets != self.target_modules:
            raise ValueError("Incompatible target_modules allowlist across adapter cycles")
        raw_shapes = meta.get("module_shapes") or {}
        other_shapes = {str(k): (int(v[0]), int(v[1])) for k, v in sorted(raw_shapes.items())}
        if other_shapes != self.module_shapes:
            raise ValueError("Incompatible module_shapes across adapter cycles")

    def save(self, out_dir: Path | str) -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True) if out_path.exists() else out_path.parent.mkdir(parents=True, exist_ok=True)
        # Crash-safe publication: write an immutable version directory and atomically replace LATEST.json.
        version_id = f"v_{self.reference_digest[:12]}_{os.getpid()}"
        if not out_path.exists():
            tmp_dir = out_path.parent / f".{out_path.name}.tmp_{os.getpid()}"
            if tmp_dir.exists():
                import shutil
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in sorted(self.weights.items())}
            safetensors_save_file(tensors, str(tmp_dir / "adapter_ref.safetensors"))
            (tmp_dir / "adapter_ref_meta.json").write_text(
                json.dumps(self.to_metadata_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(tmp_dir, out_path)
            return out_path

        versions_dir = out_path / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        ver_dir = versions_dir / version_id
        if not ver_dir.exists():
            tmp_dir = versions_dir / f".{version_id}.tmp_{os.getpid()}"
            if tmp_dir.exists():
                import shutil
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in sorted(self.weights.items())}
            safetensors_save_file(tensors, str(tmp_dir / "adapter_ref.safetensors"))
            (tmp_dir / "adapter_ref_meta.json").write_text(
                json.dumps(self.to_metadata_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(tmp_dir, ver_dir)

        ptr_tmp = out_path / f".LATEST.json.tmp_{os.getpid()}"
        ptr_tmp.write_text(
            json.dumps({"version": version_id, "reference_digest": self.reference_digest}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(ptr_tmp, out_path / "LATEST.json")
        import shutil
        for entry in versions_dir.iterdir():
            if entry.is_dir() and entry.name != version_id and not entry.name.startswith("."):
                shutil.rmtree(entry)
        return out_path

    @classmethod
    def load(cls, src_dir: Path | str, *, device: torch.device | str = "cpu") -> "FrozenAdapterReference":
        src_path = Path(src_dir)
        ptr_path = src_path / "LATEST.json"
        if ptr_path.is_file():
            ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
            src_path = src_path / "versions" / str(ptr["version"])
        meta = json.loads((src_path / "adapter_ref_meta.json").read_text(encoding="utf-8"))
        loaded = safetensors_load_file(str(src_path / "adapter_ref.safetensors"), device=str(device))
        weights = {
            k: v.detach().to(dtype=torch.float32).requires_grad_(False)
            for k, v in sorted(loaded.items())
        }
        adapter_name = str(meta["adapter_name"])
        rank = int(meta["rank"])
        alpha = float(meta["alpha"])
        scaling = float(meta["scaling"])
        targets = tuple(sorted(meta["target_modules"]))
        shapes = {str(k): (int(v[0]), int(v[1])) for k, v in sorted((meta.get("module_shapes") or {}).items())}
        grouping = str(meta["grouping"])
        if not math.isclose(scaling, alpha / float(rank), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Metadata scaling mismatch in {src_path}: scaling={scaling} vs alpha/rank={alpha/rank}")
        computed_digest = _compute_reference_digest(
            weights,
            adapter_name=adapter_name,
            rank=rank,
            alpha=alpha,
            scaling=scaling,
            target_modules=targets,
            module_shapes=shapes,
            grouping=grouping,
        )
        stored_digest = str(meta.get("reference_digest") or "").strip().lower()
        if not stored_digest or computed_digest != stored_digest:
            raise ValueError(
                f"FrozenAdapterReference digest mismatch in {src_path}: stored={stored_digest!r} computed={computed_digest!r}"
            )
        return cls(
            adapter_name=adapter_name,
            rank=rank,
            alpha=alpha,
            scaling=scaling,
            target_modules=targets,
            module_shapes=shapes,
            grouping=grouping,
            reference_digest=computed_digest,
            weights=weights,
            parent_adapter_digest=meta.get("parent_adapter_digest"),
        )


def compute_peso_loss(
    model: nn.Module,
    reference: FrozenAdapterReference,
    *,
    lam: float,
    adapter_name: str | None = None,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Compute exact per-matrix FP32 KL(softmax(v_t^(g)) || softmax(v_{t-1}^(g))) summed over groups."""
    if not math.isfinite(float(lam)) or float(lam) < 0.0:
        raise ValueError(f"PESO lambda must be finite and >= 0, got {lam!r}")
    name = adapter_name or reference.adapter_name
    groups, _ = extract_lora_matrix_groups(model, adapter_name=name, include_frozen=False)
    ref_keys = sorted(reference.weights.keys())
    cand_keys = sorted(groups.keys())
    if cand_keys != ref_keys:
        raise ValueError(
            f"PESO group key mismatch: candidate has {len(cand_keys)} keys, reference has {len(ref_keys)} keys"
        )

    first_param = groups[cand_keys[0]]
    total_kl = torch.zeros((), dtype=torch.float32, device=first_param.device)
    per_group: dict[str, float] = {}

    for key in cand_keys:
        param = groups[key]
        ref_t = reference.weights[key]
        if tuple(param.shape) != tuple(ref_t.shape):
            raise ValueError(
                f"PESO shape mismatch for {key!r}: candidate={tuple(param.shape)} vs ref={tuple(ref_t.shape)}"
            )
        w_t = param.reshape(-1).to(dtype=torch.float32)
        w_ref = ref_t.to(device=w_t.device, dtype=torch.float32).reshape(-1)
        log_p = F.log_softmax(w_t, dim=0)
        p = log_p.exp()
        log_q = F.log_softmax(w_ref, dim=0)
        kl_g = torch.sum(p * (log_p - log_q))
        total_kl = total_kl + kl_g
        per_group[key] = float(kl_g.detach().item())

    return float(lam) * total_kl, float(total_kl.detach().item()), per_group


def _effective_rank_tensor(a_mat: torch.Tensor, b_mat: torch.Tensor, scaling: float) -> torch.Tensor:
    """Compute differentiable effective rank of scaling * (B @ A) in small rank-space via thin QR."""
    if float(a_mat.detach().abs().max().item()) <= 1e-7 or float(b_mat.detach().abs().max().item()) <= 1e-7:
        return torch.zeros((), dtype=torch.float32, device=a_mat.device)
    _, r_b = torch.linalg.qr(b_mat.to(dtype=torch.float32), mode="reduced")
    _, r_a = torch.linalg.qr(a_mat.to(dtype=torch.float32).T, mode="reduced")
    core = float(scaling) * (r_b @ r_a.T)
    sv = torch.linalg.svdvals(core)
    sv_sum = sv.sum()
    if sv_sum <= 1e-12:
        return torch.zeros((), dtype=torch.float32, device=a_mat.device)
    probs = sv / sv_sum
    entropy = -torch.sum(probs * torch.log(probs.clamp_min(1e-30)))
    return torch.exp(entropy)


def compute_effective_rank_from_pair(a_mat: torch.Tensor, b_mat: torch.Tensor, scaling: float) -> float:
    with torch.no_grad():
        return float(_effective_rank_tensor(a_mat, b_mat, scaling).item())


def compute_effective_rank_penalty(
    model: nn.Module,
    *,
    scaling: float,
    target_min_rank: float | None = None,
    adapter_name: str = "default",
) -> torch.Tensor | None:
    """Optional effective-rank regularizer ablation term; returns None when all updates are zero."""
    _, pairs = extract_lora_matrix_groups(model, adapter_name=adapter_name, include_frozen=False)
    penalties: list[torch.Tensor] = []
    for _, a_mat, b_mat in pairs:
        if float(a_mat.detach().abs().max().item()) <= 1e-7 or float(b_mat.detach().abs().max().item()) <= 1e-7:
            continue
        erank = _effective_rank_tensor(a_mat, b_mat, scaling)
        if not erank.requires_grad:
            continue
        if target_min_rank is not None:
            penalties.append(F.relu(float(target_min_rank) - erank))
        else:
            penalties.append(-erank)
    if not penalties:
        return None
    return torch.stack(penalties).mean()


def compute_adapter_diagnostics(
    model: nn.Module,
    reference: FrozenAdapterReference | None,
    *,
    scaling: float,
    adapter_name: str = "default",
) -> dict[str, float]:
    groups, pairs = extract_lora_matrix_groups(model, adapter_name=adapter_name, include_frozen=True)
    with torch.no_grad():
        eranks = [compute_effective_rank_from_pair(a_mat, b_mat, scaling) for _, a_mat, b_mat in pairs]
        update_sq = 0.0
        ref_sq = 0.0
        if reference is not None:
            for key, param in groups.items():
                if key not in reference.weights:
                    continue
                w_t = param.detach().to(dtype=torch.float32)
                w_ref = reference.weights[key].to(device=w_t.device, dtype=torch.float32)
                diff = w_t - w_ref
                update_sq += float(torch.sum(diff * diff).item())
                ref_sq += float(torch.sum(w_ref * w_ref).item())
        update_norm = math.sqrt(update_sq)
        ref_norm = math.sqrt(ref_sq)
        return {
            "mean_effective_rank": sum(eranks) / len(eranks),
            "min_effective_rank": min(eranks),
            "max_effective_rank": max(eranks),
            "update_l2_norm": update_norm,
            "relative_update_norm": update_norm / max(ref_norm, 1e-12) if ref_norm > 0.0 else 0.0,
            "num_groups": float(len(groups)),
            "num_projections": float(len(pairs)),
        }


def load_adapter_weights_into_model(
    model: nn.Module,
    reference: FrozenAdapterReference,
    *,
    adapter_name: str | None = None,
) -> None:
    """Copy exact frozen reference weights into matching trainable LoRA parameters."""
    name = adapter_name or reference.adapter_name
    groups, _ = extract_lora_matrix_groups(model, adapter_name=name, include_frozen=True)
    if sorted(groups.keys()) != sorted(reference.weights.keys()):
        raise ValueError("Cannot load adapter weights: target model LoRA keys differ from reference")
    with torch.no_grad():
        for key, param in groups.items():
            ref_t = reference.weights[key]
            if tuple(param.shape) != tuple(ref_t.shape):
                raise ValueError(f"Cannot load {key!r}: shape mismatch {tuple(param.shape)} vs {tuple(ref_t.shape)}")
            param.copy_(ref_t.to(device=param.device, dtype=param.dtype))
