"""Architecture-aware LoRA model profiles, footprint accounting, and GGUF parity probes.

This module intentionally avoids importing torch, transformers, peft, or gguf at module
import time so CPU-only config inspection, manifest verification, and unit tests run
without GPU dependencies.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import urllib.request

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

DTYPE_BYTES = {
    "fp32": 4,
    "float32": 4,
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
}

OPTIMIZER_BYTES_PER_PARAM = {
    "adamw_fp32": 8,  # m + v in fp32 (master weight accounted separately if needed)
    "adamw_fp32_master": 12,  # master fp32 weight + m + v
    "adamw_bf16": 4,  # 2x bf16 moments
    "adamw_8bit": 2,  # 2x 8-bit moments
    "sgd_momentum_fp32": 4,
}

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_FORMATS = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}


class UnsupportedArchitectureError(ValueError):
    """Raised when a model config does not match any versioned profile."""


class ProfileValidationError(ValueError):
    """Raised when resolved LoRA target modules violate profile or exclusion invariants."""


class ParityError(RuntimeError):
    """Raised when PEFT -> GGUF -> llama-server LoRA parity verification fails."""


@dataclass(frozen=True)
class ResolvedTargetPlan:
    profile_id: str
    profile_status: str
    stage: str
    architecture: str
    model_type: str
    layer_prefix: str
    num_layers: int
    selected_layer_indices: tuple[int, ...]
    target_modules: tuple[str, ...]
    module_shapes: dict[str, tuple[int, int]]  # module_path -> (d_in, d_out)
    profile_digest: str
    gguf_arch: str
    expected_gguf_base_names: dict[str, str]  # module_path -> blk.{i}.<name>.weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "profile_status": self.profile_status,
            "stage": self.stage,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "layer_prefix": self.layer_prefix,
            "num_layers": self.num_layers,
            "selected_layer_indices": list(self.selected_layer_indices),
            "target_module_count": len(self.target_modules),
            "target_modules": list(self.target_modules),
            "module_shapes": {k: list(v) for k, v in self.module_shapes.items()},
            "profile_digest": self.profile_digest,
            "gguf_arch": self.gguf_arch,
            "expected_gguf_base_names": dict(self.expected_gguf_base_names),
        }


@dataclass(frozen=True)
class FootprintEstimate:
    rank: int
    alpha: float
    scaling: float
    adapter_dtype: str
    optimizer: str
    trainable_params: int
    base_total_params: int
    base_weights_bytes: int
    adapter_weights_bytes: int
    adapter_gradients_bytes: int
    optimizer_state_bytes: int
    frozen_reference_adapter_bytes: int
    activation_estimate_bytes: int
    checkpoint_disk_bytes: int
    estimated_total_training_bytes: int
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_profile(profile_ref: str | Path) -> dict[str, Any]:
    path = Path(profile_ref)
    if not path.is_file():
        candidate = PROFILES_DIR / f"{profile_ref}.json"
        if candidate.is_file():
            path = candidate
        else:
            candidate_exact = PROFILES_DIR / str(profile_ref)
            if candidate_exact.is_file():
                path = candidate_exact
            else:
                raise FileNotFoundError(f"Model profile not found: {profile_ref}")
    profile = json.loads(path.read_text(encoding="utf-8"))
    for key in ("profile_id", "status", "architectures", "stages", "required_exclusions"):
        if key not in profile:
            raise ProfileValidationError(f"Profile {path} missing required field {key!r}")
    return profile


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[dict[str, Any]]:
    return [load_profile(path) for path in sorted(profiles_dir.glob("*.json"))]


def _config_matches_profile(config: Mapping[str, Any], profile: Mapping[str, Any]) -> bool:
    architectures = config.get("architectures") or []
    if not isinstance(architectures, list) or not architectures:
        return False
    model_type = str(config.get("model_type", "")).strip()
    if not model_type:
        return False
    accepted_types = profile.get("accepted_model_types") or [profile.get("model_type")]
    arch_ok = any(arch in profile["architectures"] for arch in architectures)
    type_ok = model_type in accepted_types
    return arch_ok and type_ok


def match_profile_for_config(config: Mapping[str, Any], profiles_dir: Path = PROFILES_DIR) -> dict[str, Any]:
    architectures = config.get("architectures") or []
    model_type = str(config.get("model_type", "")).strip()
    if not isinstance(architectures, list) or not architectures or not model_type:
        raise UnsupportedArchitectureError(
            f"Config must declare both non-empty architectures and model_type "
            f"(got architectures={architectures!r}, model_type={model_type!r})"
        )
    for profile in list_profiles(profiles_dir):
        if _config_matches_profile(config, profile):
            return profile
    raise UnsupportedArchitectureError(
        f"No versioned profile matches both architectures={architectures!r} and model_type={model_type!r}"
    )


def _extract_text_config(profile: Mapping[str, Any], config: Mapping[str, Any]) -> Mapping[str, Any]:
    text_key = profile.get("text_config_key")
    if text_key and isinstance(config.get(text_key), Mapping):
        return config[text_key]
    return config


def _is_forbidden_module_path(module_path: str, required_exclusions: list[str]) -> str | None:
    """Check fully qualified path segments against forbidden targets without false positives on gate_proj."""
    segments = module_path.split(".")
    exclusions = {item.lower() for item in required_exclusions}

    # Explicit router gate rule: `mlp.gate` or trailing `.gate` (never `gate_proj`).
    if segments and segments[-1].lower() == "gate":
        return "router_gate"
    if "mlp.gate" in module_path.lower() and not module_path.lower().endswith("gate_proj"):
        return "router_gate"

    for seg in segments:
        low = seg.lower()
        if low in exclusions:
            return seg
        if "shared_expert_gate" in low:
            return "shared_expert_gate"
        if low == "experts":
            return "experts"
        if "router" in low:
            return "router"
        if "ngram_embedding" in low or low == "ple":
            return seg
        if low == "mtp" or low.startswith("nextn"):
            return seg
        if "hyper_connection" in low:
            return seg
        if "vision_tower" in low or low == "visual" or "multi_modal_projector" in low:
            return seg
        if low in {"embed_tokens", "lm_head"}:
            return seg
        if "layernorm" in low or low in {"norm", "q_norm", "k_norm", "rms_norm"}:
            return seg
    return None


def _resolve_stage_suffixes(profile: Mapping[str, Any], stage: str) -> list[tuple[str, str]]:
    """Return ordered list of (layer_filter, suffix) for a stage including inherited stages."""
    stages = profile["stages"]
    if stage not in stages:
        raise ProfileValidationError(
            f"Unknown stage {stage!r} for profile {profile['profile_id']!r}; "
            f"available={sorted(stages.keys())}"
        )
    chain: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = stage
    while cur is not None:
        if cur in seen:
            raise ProfileValidationError(f"Cyclic stage inheritance at {cur!r}")
        seen.add(cur)
        spec = stages[cur]
        chain.append(spec)
        cur = spec.get("inherits")
    chain.reverse()

    entries: list[tuple[str, str]] = []
    for spec in chain:
        layer_filter = str(spec.get("layer_filter", "all"))
        for suffix in spec.get("suffixes", []):
            entries.append((layer_filter, str(suffix)))
    return entries


def _layer_indices_for_filter(
    profile: Mapping[str, Any],
    text_config: Mapping[str, Any],
    num_layers: int,
    layer_filter: str,
) -> list[int]:
    if layer_filter == "all":
        return list(range(num_layers))

    full_types = set(profile.get("full_attention_layer_types") or ["full_attention"])
    lin_types = set(profile.get("linear_attention_layer_types") or ["linear_attention"])
    known_types = full_types | lin_types

    if "layer_types" in text_config and text_config["layer_types"] is not None:
        layer_types = text_config["layer_types"]
        if not isinstance(layer_types, list) or len(layer_types) != num_layers:
            raise ProfileValidationError(
                f"Malformed layer_types: expected list of length {num_layers}, "
                f"got {type(layer_types).__name__} len={len(layer_types) if isinstance(layer_types, list) else 'N/A'}"
            )
        unknown = sorted({str(lt) for lt in layer_types if lt not in known_types})
        if unknown:
            raise ProfileValidationError(
                f"Unknown layer_types entries {unknown!r}; allowed={sorted(known_types)}"
            )
        if layer_filter == "full_attention":
            return [i for i, lt in enumerate(layer_types) if lt in full_types]
        if layer_filter == "linear_attention":
            return [i for i, lt in enumerate(layer_types) if lt in lin_types]
        raise ProfileValidationError(f"Unknown layer_filter: {layer_filter!r}")

    interval = text_config.get("full_attention_interval")
    if isinstance(interval, int) and not isinstance(interval, bool) and interval > 0:
        full_indices = [i for i in range(num_layers) if (i + 1) % interval == 0]
        if layer_filter == "full_attention":
            return full_indices
        if layer_filter == "linear_attention":
            full_set = set(full_indices)
            return [i for i in range(num_layers) if i not in full_set]
        raise ProfileValidationError(f"Unknown layer_filter: {layer_filter!r}")

    raise ProfileValidationError(
        f"Cannot resolve layer_filter={layer_filter!r}: config lacks valid layer_types "
        f"(len={num_layers}) and full_attention_interval"
    )


def _detect_layer_prefix(
    profile: Mapping[str, Any],
    module_shapes: Mapping[str, tuple[int, int]],
) -> str:
    candidates = profile.get("layer_prefix_candidates") or ["model.layers"]
    for prefix in candidates:
        marker = f"{prefix}.0."
        if any(name.startswith(marker) for name in module_shapes):
            return prefix
    raise ProfileValidationError(
        f"Could not detect decoder layer prefix from candidates={candidates!r}"
    )


def build_anchored_target_regex(target_modules: Sequence[str]) -> str:
    """Build an anchored exact-match regex for PEFT LoraConfig.target_modules."""
    if not target_modules:
        raise ProfileValidationError("target_modules cannot be empty")
    return r"^(?:" + "|".join(re.escape(m) for m in sorted(set(target_modules))) + r")$"


def extract_linear_module_shapes(model: Any) -> dict[str, tuple[int, int]]:
    """Extract (d_in, d_out) shapes from actual model.named_modules()."""
    shapes: dict[str, tuple[int, int]] = {}
    for name, mod in model.named_modules():
        if not name:
            continue
        if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            shapes[name] = (int(mod.in_features), int(mod.out_features))
            continue
        weight = getattr(mod, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            d_out, d_in = weight.shape
            shapes[name] = (int(d_in), int(d_out))
    return shapes


def assert_exact_peft_targets(peft_model: Any, expected_targets: Sequence[str]) -> list[str]:
    """Assert that the exact set of modules wrapped by PEFT LoRA equals expected_targets."""
    injected: set[str] = set()
    for name, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            clean = name
            for wrapper in ("base_model.model.", "base_model."):
                if clean.startswith(wrapper):
                    clean = clean[len(wrapper):]
                    break
            injected.add(clean)
    expected = set(expected_targets)
    if injected != expected:
        missing = sorted(expected - injected)
        extra = sorted(injected - expected)
        raise ProfileValidationError(
            f"PEFT injected target mismatch: missing={missing[:10]} extra={extra[:10]} "
            f"(expected={len(expected)}, injected={len(injected)})"
        )
    return sorted(injected)


def resolve_target_modules(
    profile: Mapping[str, Any],
    config: Mapping[str, Any],
    module_shapes: Mapping[str, tuple[int, int]],
    stage: str = "initial",
    *,
    allow_parity_gated: bool = False,
) -> ResolvedTargetPlan:
    """Resolve explicit fully qualified LoRA target modules against config and actual module shapes.

    module_shapes maps fully qualified module name -> (d_in, d_out).
    """
    if not _config_matches_profile(config, profile):
        raise UnsupportedArchitectureError(
            f"Config (architectures={config.get('architectures')!r}, "
            f"model_type={config.get('model_type')!r}) must match both architecture and "
            f"model_type of profile {profile['profile_id']!r}"
        )

    stage_spec = profile["stages"].get(stage)
    if stage_spec is None:
        raise ProfileValidationError(f"Unknown stage {stage!r} for profile {profile['profile_id']!r}")
    if stage_spec.get("requires_parity_gate") and not allow_parity_gated:
        raise ProfileValidationError(
            f"Stage {stage!r} in profile {profile['profile_id']!r} requires explicit converter/runtime "
            f"parity approval (pass allow_parity_gated=True only after parity probe passes)"
        )

    architectures = config["architectures"]
    model_type = str(config["model_type"]).strip()
    text_config = _extract_text_config(profile, config)
    layer_count_key = profile.get("layer_count_key", "num_hidden_layers")
    num_layers = text_config.get(layer_count_key)
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
        raise ProfileValidationError(f"Invalid {layer_count_key!r}={num_layers!r} in config")

    layer_prefix = _detect_layer_prefix(profile, module_shapes)
    entries = _resolve_stage_suffixes(profile, stage)
    exclusions = list(profile.get("required_exclusions") or [])
    gguf_map = dict(profile.get("gguf_tensor_map") or {})

    resolved: dict[str, tuple[int, int]] = {}
    gguf_base_names: dict[str, str] = {}
    seen_gguf_targets: dict[str, str] = {}
    selected_layers: set[int] = set()

    for layer_filter, suffix in entries:
        if suffix not in gguf_map:
            raise ProfileValidationError(
                f"Profile {profile['profile_id']!r} lacks gguf_tensor_map entry for suffix {suffix!r}"
            )
        layer_indices = _layer_indices_for_filter(profile, text_config, num_layers, layer_filter)
        if not layer_indices:
            raise ProfileValidationError(
                f"Stage {stage!r} filter {layer_filter!r} selected zero layers for suffix {suffix!r}"
            )
        for idx in layer_indices:
            full_name = f"{layer_prefix}.{idx}.{suffix}"
            reason = _is_forbidden_module_path(full_name, exclusions)
            if reason is not None:
                raise ProfileValidationError(
                    f"Allowlisted module {full_name!r} violates exclusion rule {reason!r}"
                )
            if full_name not in module_shapes:
                raise ProfileValidationError(
                    f"Expected allowlisted module {full_name!r} missing from model named_modules()"
                )
            d_in, d_out = module_shapes[full_name]
            if d_in <= 0 or d_out <= 0:
                raise ProfileValidationError(
                    f"Invalid tensor shape {(d_in, d_out)} for module {full_name!r}"
                )
            gguf_name = gguf_map[suffix].format(i=idx)
            prev = seen_gguf_targets.get(gguf_name)
            if prev is not None and prev != full_name:
                raise ProfileValidationError(
                    f"Duplicate GGUF tensor mapping {gguf_name!r} for both {prev!r} and {full_name!r}"
                )
            seen_gguf_targets[gguf_name] = full_name
            resolved[full_name] = (int(d_in), int(d_out))
            selected_layers.add(idx)
            gguf_base_names[full_name] = gguf_name

    if not resolved:
        raise ProfileValidationError(f"Stage {stage!r} resolved zero target modules")

    sorted_modules = tuple(sorted(resolved.keys()))
    sorted_shapes = {k: resolved[k] for k in sorted_modules}
    sorted_gguf = {k: gguf_base_names[k] for k in sorted_modules}

    digest_payload = {
        "profile_id": profile["profile_id"],
        "schema_version": profile.get("schema_version", "1.0"),
        "stage": stage,
        "layer_prefix": layer_prefix,
        "num_layers": num_layers,
        "target_modules": sorted_modules,
        "module_shapes": {k: list(v) for k, v in sorted_shapes.items()},
        "expected_gguf_base_names": sorted_gguf,
    }
    return ResolvedTargetPlan(
        profile_id=str(profile["profile_id"]),
        profile_status=str(profile["status"]),
        stage=stage,
        architecture=str(architectures[0]),
        model_type=model_type,
        layer_prefix=layer_prefix,
        num_layers=num_layers,
        selected_layer_indices=tuple(sorted(selected_layers)),
        target_modules=sorted_modules,
        module_shapes=sorted_shapes,
        profile_digest=_canonical_sha256(digest_payload),
        gguf_arch=str(profile.get("gguf_arch", model_type)),
        expected_gguf_base_names=sorted_gguf,
    )


def compute_footprint(
    plan: ResolvedTargetPlan,
    rank: int,
    *,
    alpha: float | None = None,
    adapter_dtype: str = "fp32",
    optimizer: str = "adamw_fp32",
    base_total_params: int,
    base_weight_bytes_per_param: float = 2.0,
    batch_size: int = 1,
    seq_len: int = 2048,
    hidden_size: int,
    num_layers: int | None = None,
    grad_checkpointing: bool = True,
) -> FootprintEstimate:
    """Compute exact LoRA trainable parameter count and separated memory/disk footprints."""
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if adapter_dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported adapter_dtype={adapter_dtype!r}")
    if optimizer not in OPTIMIZER_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported optimizer={optimizer!r}")
    if base_total_params <= 0 or hidden_size <= 0 or seq_len <= 0 or batch_size <= 0:
        raise ValueError("base_total_params, hidden_size, seq_len, and batch_size must be positive")

    eff_alpha = float(alpha if alpha is not None else rank * 2)
    scaling = eff_alpha / float(rank)
    trainable_params = sum(rank * (d_in + d_out) for d_in, d_out in plan.module_shapes.values())
    elem_bytes = DTYPE_BYTES[adapter_dtype]

    base_weights_bytes = int(math.ceil(base_total_params * base_weight_bytes_per_param))
    adapter_weights_bytes = int(math.ceil(trainable_params * elem_bytes))
    adapter_gradients_bytes = int(math.ceil(trainable_params * elem_bytes))
    optimizer_state_bytes = int(math.ceil(trainable_params * OPTIMIZER_BYTES_PER_PARAM[optimizer]))
    frozen_reference_adapter_bytes = int(trainable_params * 4)

    layers = num_layers if num_layers is not None else plan.num_layers
    if grad_checkpointing:
        activation_estimate_bytes = int(batch_size * seq_len * hidden_size * 2 * (layers + 16))
    else:
        activation_estimate_bytes = int(batch_size * seq_len * hidden_size * 2 * (layers * 16))

    checkpoint_disk_bytes = adapter_weights_bytes + 65536
    estimated_total_training_bytes = (
        base_weights_bytes
        + adapter_weights_bytes
        + adapter_gradients_bytes
        + optimizer_state_bytes
        + frozen_reference_adapter_bytes
        + activation_estimate_bytes
    )

    notes = (
        "trainable_params is exact: sum(r * (d_in + d_out)) over resolved allowlist modules.",
        "frozen_reference_adapter_bytes assumes one FP32 PESO reference adapter v_{t-1}.",
        "activation_estimate_bytes is an analytical bound omitting vocab logits buffers; rely on probe-feasibility.",
        "Does not assume fixed legacy optimizer-savings percentages or checkpoint byte sizes.",
    )
    return FootprintEstimate(
        rank=rank,
        alpha=eff_alpha,
        scaling=scaling,
        adapter_dtype=adapter_dtype,
        optimizer=optimizer,
        trainable_params=trainable_params,
        base_total_params=base_total_params,
        base_weights_bytes=base_weights_bytes,
        adapter_weights_bytes=adapter_weights_bytes,
        adapter_gradients_bytes=adapter_gradients_bytes,
        optimizer_state_bytes=optimizer_state_bytes,
        frozen_reference_adapter_bytes=frozen_reference_adapter_bytes,
        activation_estimate_bytes=activation_estimate_bytes,
        checkpoint_disk_bytes=checkpoint_disk_bytes,
        estimated_total_training_bytes=estimated_total_training_bytes,
        notes=notes,
    )


def _read_gguf_string(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise ProfileValidationError("Truncated GGUF string length")
    (length,) = struct.unpack("<Q", raw_len)
    data = f.read(length)
    if len(data) != length:
        raise ProfileValidationError("Truncated GGUF string payload")
    return data.decode("utf-8", errors="strict")


def _read_gguf_value(f, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype == 9:
        raw = f.read(12)
        if len(raw) != 12:
            raise ProfileValidationError("Truncated GGUF array header")
        (atype, alen) = struct.unpack("<IQ", raw)
        return [_read_gguf_value(f, atype) for _ in range(alen)]
    if vtype in _GGUF_TYPE_FORMATS:
        fmt, size = _GGUF_TYPE_FORMATS[vtype]
        raw = f.read(size)
        if len(raw) != size:
            raise ProfileValidationError(f"Truncated GGUF value for type {vtype}")
        (val,) = struct.unpack(f"<{fmt}", raw)
        return val
    raise ProfileValidationError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_header(gguf_path: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Pure-Python GGUF v2/v3 header reader returning (metadata, tensors), rejecting duplicates."""
    path = Path(gguf_path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != _GGUF_MAGIC:
            raise ProfileValidationError(f"{path} is not a valid GGUF file (magic={magic!r})")
        header = f.read(20)
        if len(header) != 20:
            raise ProfileValidationError(f"Truncated GGUF header in {path}")
        (version, tensor_count, kv_count) = struct.unpack("<IQQ", header)
        if version not in (2, 3):
            raise ProfileValidationError(f"Unsupported GGUF version {version} in {path}")
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            if key in metadata:
                raise ProfileValidationError(f"Duplicate GGUF metadata key {key!r} in {path}")
            raw_vtype = f.read(4)
            if len(raw_vtype) != 4:
                raise ProfileValidationError(f"Truncated GGUF value type for {key!r}")
            (vtype,) = struct.unpack("<I", raw_vtype)
            metadata[key] = _read_gguf_value(f, vtype)
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(tensor_count):
            name = _read_gguf_string(f)
            if name in tensors:
                raise ProfileValidationError(f"Duplicate GGUF tensor name {name!r} in {path}")
            raw_ndims = f.read(4)
            if len(raw_ndims) != 4:
                raise ProfileValidationError(f"Truncated GGUF ndims for tensor {name!r}")
            (n_dims,) = struct.unpack("<I", raw_ndims)
            raw_dims = f.read(8 * n_dims)
            if len(raw_dims) != 8 * n_dims:
                raise ProfileValidationError(f"Truncated GGUF dims for tensor {name!r}")
            dims = list(struct.unpack(f"<{n_dims}Q", raw_dims))
            raw_tail = f.read(12)
            if len(raw_tail) != 12:
                raise ProfileValidationError(f"Truncated GGUF tensor trailer for {name!r}")
            (ttype, offset) = struct.unpack("<IQ", raw_tail)
            tensors[name] = {"dims": dims, "ggml_type": ttype, "offset": offset}
    return metadata, tensors


def inspect_gguf_lora(
    gguf_path: str | Path,
    *,
    plan: ResolvedTargetPlan | None = None,
    expected_rank: int | None = None,
    expected_alpha: float | None = None,
) -> dict[str, Any]:
    """Verify every expected A/B LoRA tensor pair, shape, rank, and alpha metadata in a GGUF adapter."""
    metadata, tensors = read_gguf_header(gguf_path)
    errors: list[str] = []

    general_type = metadata.get("general.type")
    adapter_type = metadata.get("adapter.type")
    gguf_arch = metadata.get("general.architecture")
    lora_alpha = metadata.get("adapter.lora.alpha")

    if general_type != "adapter":
        errors.append(f"Expected general.type='adapter', got {general_type!r}")
    if adapter_type != "lora":
        errors.append(f"Expected adapter.type='lora', got {adapter_type!r}")
    if lora_alpha is None:
        errors.append("Missing required metadata key 'adapter.lora.alpha'")
    elif not math.isfinite(float(lora_alpha)):
        errors.append(f"Non-finite adapter.lora.alpha: {lora_alpha!r}")
    elif expected_alpha is not None and not math.isclose(
        float(lora_alpha), float(expected_alpha), rel_tol=1e-5, abs_tol=1e-5
    ):
        errors.append(f"adapter.lora.alpha mismatch: expected {expected_alpha}, got {lora_alpha}")

    if plan is not None and gguf_arch != plan.gguf_arch:
        errors.append(f"general.architecture mismatch: expected {plan.gguf_arch!r}, got {gguf_arch!r}")

    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    unexpected: list[str] = []
    for name, info in sorted(tensors.items()):
        if name.endswith(".lora_a"):
            base = name[: -len(".lora_a")]
            pairs.setdefault(base, {})["a"] = info
        elif name.endswith(".lora_b"):
            base = name[: -len(".lora_b")]
            pairs.setdefault(base, {})["b"] = info
        else:
            unexpected.append(name)

    if unexpected:
        errors.append(f"Unexpected non-LoRA tensors present: {unexpected}")

    detected_ranks: set[int] = set()
    valid_2d_bases: set[str] = set()
    for base, ab in sorted(pairs.items()):
        if "a" not in ab:
            errors.append(f"Missing lora_a tensor for {base}")
            continue
        if "b" not in ab:
            errors.append(f"Missing lora_b tensor for {base}")
            continue
        a_dims = ab["a"]["dims"]  # ggml order: [d_in, rank]
        b_dims = ab["b"]["dims"]  # ggml order: [rank, d_out]
        if len(a_dims) != 2 or len(b_dims) != 2:
            errors.append(f"Expected 2D tensors for {base}, got a={a_dims} b={b_dims}")
            continue
        if any(int(d) <= 0 for d in (*a_dims, *b_dims)):
            errors.append(f"Non-positive tensor dimension for {base}: a={a_dims} b={b_dims}")
            continue
        rank_a, rank_b = int(a_dims[1]), int(b_dims[0])
        if rank_a != rank_b:
            errors.append(f"Rank mismatch for {base}: lora_a rank={rank_a}, lora_b rank={rank_b}")
            continue
        detected_ranks.add(rank_a)
        valid_2d_bases.add(base)
        if expected_rank is not None and rank_a != expected_rank:
            errors.append(f"Expected rank={expected_rank} for {base}, got {rank_a}")

    if plan is not None:
        expected_bases = set(plan.expected_gguf_base_names.values())
        actual_bases = set(pairs.keys())
        missing = sorted(expected_bases - actual_bases)
        extra = sorted(actual_bases - expected_bases)
        if missing:
            errors.append(f"Silent omission: missing expected GGUF LoRA base tensors: {missing}")
        if extra:
            errors.append(f"Unexpected GGUF LoRA base tensors outside profile allowlist: {extra}")

        for mod_name, base in sorted(plan.expected_gguf_base_names.items()):
            if base not in valid_2d_bases:
                continue
            ab = pairs[base]
            d_in, d_out = plan.module_shapes[mod_name]
            a_dims = ab["a"]["dims"]
            b_dims = ab["b"]["dims"]
            if int(a_dims[0]) != d_in:
                errors.append(f"{base}.lora_a d_in mismatch: expected {d_in}, got {a_dims[0]}")
            if int(b_dims[1]) != d_out:
                errors.append(f"{base}.lora_b d_out mismatch: expected {d_out}, got {b_dims[1]}")

    return {
        "ok": len(errors) == 0,
        "gguf_path": str(gguf_path),
        "general_type": general_type,
        "adapter_type": adapter_type,
        "general_architecture": gguf_arch,
        "lora_alpha": float(lora_alpha) if lora_alpha is not None else None,
        "detected_ranks": sorted(detected_ranks),
        "tensor_count": len(tensors),
        "pair_count": len(pairs),
        "errors": errors,
    }


def validate_continuation_agreement(
    continuation_diffs: list[dict[str, Any]],
    *,
    min_match_rate: float = 1.0,
) -> dict[str, Any]:
    """Verify PEFT vs GGUF greedy continuation agreement across adapter-off and adapter-on runs."""
    errors: list[str] = []
    if not continuation_diffs:
        return {"ok": False, "errors": ["Continuation comparison list cannot be empty"]}
    total_checks = 0
    matched_checks = 0
    changed_agreement = 0
    for item in continuation_diffs:
        pid = item.get("prompt_id", "<unknown>")
        off_ok = bool(item.get("off_exact_match", False))
        on_ok = bool(item.get("on_exact_match", False))
        total_checks += 2
        matched_checks += int(off_ok) + int(on_ok)
        if bool(item.get("peft_changed")) == bool(item.get("gguf_changed")):
            changed_agreement += 1
        else:
            errors.append(
                f"Prompt {pid}: adapter-change disagreement "
                f"(peft_changed={item.get('peft_changed')}, gguf_changed={item.get('gguf_changed')})"
            )
    match_rate = matched_checks / total_checks
    if match_rate < min_match_rate:
        errors.append(
            f"Continuation exact match rate {match_rate:.3f} below threshold {min_match_rate:.3f} "
            f"({matched_checks}/{total_checks})"
        )
    return {
        "ok": len(errors) == 0,
        "matched_checks": matched_checks,
        "total_checks": total_checks,
        "exact_match_rate": match_rate,
        "changed_agreement_count": changed_agreement,
        "prompt_count": len(continuation_diffs),
        "errors": errors,
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(xs, ys))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in xs))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in ys))
    return (num / (den_x * den_y)) if (den_x > 1e-12 and den_y > 1e-12) else 0.0


def validate_parity_deltas(
    peft_deltas: list[dict[str, Any]],
    gguf_deltas: list[dict[str, Any]],
    *,
    min_nonzero: float = 1e-3,
    min_overlap: int = 32,
    max_mae: float = 0.25,
    min_corr: float = 0.90,
    max_prompt_mae: float = 0.35,
    min_prompt_corr: float = 0.85,
) -> dict[str, Any]:
    """Compare adapter-on minus adapter-off next-token logprob deltas between PEFT and GGUF."""
    errors: list[str] = []
    if not peft_deltas or not gguf_deltas:
        return {"ok": False, "errors": ["Delta sample lists cannot be empty"]}

    p_by_id: dict[str, dict[str, Any]] = {}
    for item in peft_deltas:
        pid = str(item.get("prompt_id", ""))
        if not pid or pid in p_by_id:
            errors.append(f"Invalid or duplicate PEFT prompt_id: {pid!r}")
        else:
            p_by_id[pid] = item

    g_by_id: dict[str, dict[str, Any]] = {}
    for item in gguf_deltas:
        pid = str(item.get("prompt_id", ""))
        if not pid or pid in g_by_id:
            errors.append(f"Invalid or duplicate GGUF prompt_id: {pid!r}")
        else:
            g_by_id[pid] = item

    if set(p_by_id.keys()) != set(g_by_id.keys()):
        errors.append(
            f"Prompt ID mismatch: peft={sorted(p_by_id.keys())} gguf={sorted(g_by_id.keys())}"
        )
        return {"ok": False, "errors": errors}

    xs: list[float] = []
    ys: list[float] = []
    per_prompt: list[dict[str, Any]] = []
    max_abs_peft = 0.0
    max_abs_gguf = 0.0

    for prompt_id in sorted(p_by_id.keys()):
        peft_item = p_by_id[prompt_id]
        gguf_item = g_by_id[prompt_id]
        p_map: dict[int, float] = peft_item["token_logprob_deltas"]
        g_map: dict[int, float] = gguf_item["token_logprob_deltas"]
        common = sorted(set(p_map.keys()) & set(g_map.keys()))
        if len(common) < min_overlap:
            errors.append(
                f"Prompt {prompt_id}: insufficient token overlap ({len(common)} < {min_overlap})"
            )
            continue

        p_vals = [float(p_map[t]) for t in common]
        g_vals = [float(g_map[t]) for t in common]
        if any(not math.isfinite(v) for v in p_vals) or any(not math.isfinite(v) for v in g_vals):
            errors.append(f"Prompt {prompt_id}: non-finite (NaN/Inf) logprob delta detected")
            continue

        abs_diffs = [abs(a - b) for a, b in zip(p_vals, g_vals)]
        prompt_mae = sum(abs_diffs) / len(abs_diffs)
        prompt_corr = _pearson(p_vals, g_vals)
        prompt_max_peft = max(abs(a) for a in p_vals)
        prompt_max_gguf = max(abs(b) for b in g_vals)

        if prompt_max_peft <= min_nonzero:
            errors.append(
                f"Prompt {prompt_id}: PEFT delta near-zero ({prompt_max_peft:.6f} <= {min_nonzero})"
            )
        if prompt_max_gguf <= min_nonzero:
            errors.append(
                f"Prompt {prompt_id}: GGUF delta near-zero ({prompt_max_gguf:.6f} <= {min_nonzero})"
            )
        if prompt_mae > max_prompt_mae:
            errors.append(
                f"Prompt {prompt_id}: MAE {prompt_mae:.6f} exceeds per-prompt tolerance {max_prompt_mae}"
            )
        if prompt_corr < min_prompt_corr:
            errors.append(
                f"Prompt {prompt_id}: Pearson r {prompt_corr:.6f} below per-prompt threshold {min_prompt_corr}"
            )

        max_abs_peft = max(max_abs_peft, prompt_max_peft)
        max_abs_gguf = max(max_abs_gguf, prompt_max_gguf)
        xs.extend(p_vals)
        ys.extend(g_vals)
        per_prompt.append({
            "prompt_id": prompt_id,
            "overlap_tokens": len(common),
            "mae": prompt_mae,
            "max_abs_err": max(abs_diffs),
            "pearson_r": prompt_corr,
            "max_abs_peft_delta": prompt_max_peft,
            "max_abs_gguf_delta": prompt_max_gguf,
            "peft_top1_changed": peft_item.get("top1_changed", False),
            "gguf_top1_changed": gguf_item.get("top1_changed", False),
        })

    if not xs:
        return {"ok": False, "errors": errors or ["No overlapping finite logprob tokens"]}

    mae = sum(abs(a - b) for a, b in zip(xs, ys)) / len(xs)
    corr = _pearson(xs, ys)

    if mae > max_mae:
        errors.append(f"Aggregate delta MAE {mae:.6f} exceeds tolerance {max_mae}")
    if corr < min_corr:
        errors.append(f"Aggregate delta Pearson r {corr:.6f} below threshold {min_corr}")

    return {
        "ok": len(errors) == 0,
        "compared_tokens": len(xs),
        "max_abs_peft_delta": max_abs_peft,
        "max_abs_gguf_delta": max_abs_gguf,
        "mae": mae,
        "pearson_r": corr,
        "per_prompt": per_prompt,
        "errors": errors,
    }


def _collect_safetensors_module_shapes(snapshot_dir: Path) -> tuple[dict[str, tuple[int, int]], int]:
    """Read weight shapes from safetensors headers without loading weights into memory."""
    from safetensors import safe_open

    shard_files = sorted(snapshot_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {snapshot_dir}")
    shapes: dict[str, tuple[int, int]] = {}
    total_params = 0
    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                slice_obj = f.get_slice(key)
                dims = slice_obj.get_shape()
                n = 1
                for d in dims:
                    n *= int(d)
                total_params += n
                if key.endswith(".weight") and len(dims) == 2:
                    mod_name = key[: -len(".weight")]
                    shapes[mod_name] = (int(dims[1]), int(dims[0]))
    return shapes, total_params


def _reconcile_shapes(
    model_shapes: Mapping[str, tuple[int, int]],
    safetensors_shapes: Mapping[str, tuple[int, int]],
    target_modules: Sequence[str],
) -> None:
    for mod in target_modules:
        ms = model_shapes.get(mod)
        ss = safetensors_shapes.get(mod)
        if ms is None:
            raise ProfileValidationError(f"Target module {mod!r} missing from model.named_modules()")
        if ss is not None and ms != ss:
            raise ProfileValidationError(
                f"Shape mismatch for {mod!r}: named_modules={ms} vs safetensors={ss}"
            )


def _resolve_hf_revision(snapshot_dir: Path, explicit_revision: str | None) -> str:
    candidate = (explicit_revision or snapshot_dir.name).strip().lower()
    if not _HEX_SHA_RE.match(candidate):
        raise ProfileValidationError(
            f"Verifiable 40-char hex HF revision SHA required; got {candidate!r}. "
            f"Use an HF cache snapshot directory named by commit SHA or pass --hf-revision."
        )
    return candidate


def _resolve_converter_provenance(converter: Path, explicit_revision: str | None) -> dict[str, Any]:
    repo_dir = converter.parent
    git_head: str | None = None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0:
            candidate = res.stdout.strip()
            if candidate:
                git_head = candidate
    except OSError:
        pass

    unsloth_info_path = repo_dir / "UNSLOTH_PREBUILT_INFO.json"
    unsloth_meta: dict[str, Any] | None = None
    if unsloth_info_path.is_file():
        raw = json.loads(unsloth_info_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            unsloth_meta = {
                "source_repo": raw.get("source_repo"),
                "source_commit": raw.get("source_commit"),
                "release_tag": raw.get("release_tag") or raw.get("tag"),
                "source_sha256": raw.get("source_sha256"),
            }

    revision = (
        explicit_revision
        or git_head
        or (unsloth_meta or {}).get("source_commit")
        or (unsloth_meta or {}).get("release_tag")
    )
    if not revision:
        raise ProfileValidationError(
            f"Cannot verify converter revision for {converter}: no git HEAD, no UNSLOTH_PREBUILT_INFO.json "
            f"source_commit/release_tag, and no --converter-revision provided."
        )
    return {
        "converter_path": str(converter),
        "converter_sha256": file_sha256(converter),
        "converter_revision": str(revision),
        "converter_git_head": git_head,
        "unsloth_prebuilt_info": unsloth_meta,
    }


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_server_health(base_url: str, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.5)
    raise ParityError(f"llama-server did not become healthy within {timeout_s}s: {last_err}")


def _query_llama_server_logprobs(
    base_url: str,
    token_ids: list[int],
    *,
    n_probs: int = 128,
    n_predict: int = 16,
) -> dict[str, Any]:
    # Send exact integer token IDs so server BOS insertion cannot diverge from PEFT input_ids.
    lp_payload = json.dumps({
        "prompt": token_ids,
        "n_predict": 1,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "n_probs": n_probs,
        "post_sampling_probs": False,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=lp_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        lp_data = json.loads(resp.read().decode("utf-8"))

    tokens_evaluated = lp_data.get("tokens_evaluated")
    if tokens_evaluated is not None and int(tokens_evaluated) != len(token_ids):
        raise ParityError(
            f"llama-server prefix token count mismatch: expected {len(token_ids)}, "
            f"evaluated {tokens_evaluated}"
        )

    probs_list = lp_data.get("completion_probabilities") or []
    if not probs_list:
        raise ParityError(f"llama-server returned no completion_probabilities: {list(lp_data.keys())}")
    first = probs_list[0]
    top_map: dict[int, float] = {}
    for entry in first.get("top_logprobs") or []:
        tid = entry.get("id")
        lp = entry.get("logprob")
        if tid is not None and lp is not None:
            top_map[int(tid)] = float(lp)
    if not top_map:
        for entry in first.get("probs") or []:
            tid = entry.get("id")
            prob = float(entry.get("prob", 0.0))
            if tid is not None:
                top_map[int(tid)] = math.log(max(prob, 1e-30))

    gen_payload = json.dumps({
        "prompt": token_ids,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": False,
    }).encode("utf-8")
    greq = urllib.request.Request(
        f"{base_url}/completion",
        data=gen_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(greq, timeout=60.0) as resp:
        gen_data = json.loads(resp.read().decode("utf-8"))

    top1_id = max(top_map.items(), key=lambda kv: kv[1])[0] if top_map else -1
    return {
        "top_logprobs": top_map,
        "top1_token_id": top1_id,
        "tokens_evaluated": int(tokens_evaluated) if tokens_evaluated is not None else None,
        "continuation": str(gen_data.get("content", "")),
    }


def _read_proc_rss_kb(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                parts = line.split()
                out[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        pass
    return out


def _read_mem_available_kb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    except OSError:
        pass
    return -1


def _run_llama_server_capture(
    llama_server: Path,
    base_gguf: Path,
    tokenized_prompts: list[tuple[str, list[int]]],
    *,
    lora_gguf: Path | None = None,
    n_probs: int = 128,
    n_predict: int = 16,
    ctx_size: int = 2048,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(llama_server),
        "--model", str(base_gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--no-warmup",
    ]
    if lora_gguf is not None:
        cmd.extend(["--lora", str(lora_gguf)])
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_server.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    t0 = time.monotonic()
    with tempfile.TemporaryFile(mode="w+b") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            _wait_server_health(base_url, timeout_s=120.0)
            load_s = time.monotonic() - t0
            results: dict[str, dict[str, Any]] = {}
            for prompt_id, token_ids in tokenized_prompts:
                results[prompt_id] = _query_llama_server_logprobs(
                    base_url, token_ids, n_probs=n_probs, n_predict=n_predict
                )
            rss = _read_proc_rss_kb(proc.pid)
            return results, {"load_seconds": round(load_s, 3), "rss_kb": rss}
        except Exception as exc:
            logf.seek(0)
            tail = logf.read().decode("utf-8", errors="replace")[-2000:]
            raise ParityError(f"llama-server probe failed: {exc}\n--- log tail ---\n{tail}") from exc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def _llama_server_version(llama_server: Path) -> str:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_server.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    res = subprocess.run([str(llama_server), "--version"], env=env, capture_output=True, text=True, check=False)
    return (res.stdout or res.stderr or "").strip().replace("\n", " | ")


def _resolve_torch_device(device_arg: str):
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _cmd_inspect(args: argparse.Namespace) -> int:
    snapshot_dir = Path(args.snapshot_dir)
    config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    profile = load_profile(args.profile) if args.profile else match_profile_for_config(config)
    module_shapes, total_params = _collect_safetensors_module_shapes(snapshot_dir)
    plan = resolve_target_modules(
        profile, config, module_shapes, stage=args.stage, allow_parity_gated=args.allow_parity_gated
    )
    text_cfg = _extract_text_config(profile, config)
    footprint = compute_footprint(
        plan,
        rank=args.rank,
        alpha=args.alpha,
        adapter_dtype=args.adapter_dtype,
        optimizer=args.optimizer,
        base_total_params=total_params,
        base_weight_bytes_per_param=DTYPE_BYTES.get(args.base_dtype, 2.0),
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_size=int(text_cfg["hidden_size"]),
        grad_checkpointing=not args.no_grad_checkpointing,
    )
    print(json.dumps({"plan": plan.to_dict(), "footprint": footprint.to_dict()}, indent=2))
    return 0


def _cmd_probe_parity(args: argparse.Namespace) -> int:
    import peft
    import torch
    from peft import LoraConfig, get_peft_model
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot_dir = Path(args.snapshot_dir).resolve()
    base_gguf = Path(args.base_gguf).resolve()
    converter = Path(args.converter).resolve()
    llama_server = Path(args.llama_server).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    profile = load_profile(args.profile) if args.profile else match_profile_for_config(config)
    st_shapes, total_params = _collect_safetensors_module_shapes(snapshot_dir)

    # Step 1: Verifiable provenance pins.
    hf_revision = _resolve_hf_revision(snapshot_dir, args.hf_revision)
    tok_config_path = snapshot_dir / "tokenizer_config.json"
    tok_json_path = snapshot_dir / "tokenizer.json"
    vocab_json_path = snapshot_dir / "vocab.json"
    if not tok_config_path.is_file():
        raise ProfileValidationError(f"Missing required tokenizer_config.json in {snapshot_dir}")
    if not tok_json_path.is_file() and not vocab_json_path.is_file():
        raise ProfileValidationError(f"Missing required tokenizer.json/vocab.json in {snapshot_dir}")
    conv_prov = _resolve_converter_provenance(converter, args.converter_revision)

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)
    chat_template = getattr(tokenizer, "chat_template", None)
    if not chat_template and not args.allow_no_chat_template:
        raise ProfileValidationError(
            "Tokenizer lacks chat_template; pass --allow-no-chat-template only for base models without templates"
        )
    chat_template_sha = text_sha256(str(chat_template)) if chat_template else None

    rank = int(args.rank)
    alpha = float(args.alpha)
    n_predict = 16

    prompts = [
        ("p1_factual", "The capital of France is"),
        ("p2_code", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return"),
        ("p3_tool", "User: List files in /tmp using a shell command.\nAssistant: I will run"),
    ]
    tokenized_prompts: list[tuple[str, list[int]]] = [
        (pid, tokenizer.encode(text, add_special_tokens=False)) for pid, text in prompts
    ]

    # Step 2: Load PyTorch model, reconcile named_modules() against safetensors, inject anchored LoRA.
    dev = _resolve_torch_device(args.device)
    torch_dtype = torch.float16 if dev.type != "cpu" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir), local_files_only=True, dtype=torch_dtype
    ).to(dev)
    model.eval()

    model_shapes = extract_linear_module_shapes(model)
    plan = resolve_target_modules(
        profile, config, model_shapes, stage=args.stage, allow_parity_gated=args.allow_parity_gated
    )
    _reconcile_shapes(model_shapes, st_shapes, plan.target_modules)

    tolerances = {
        "min_nonzero": float(args.min_nonzero),
        "min_overlap": int(args.min_overlap),
        "max_mae": float(args.max_mae),
        "min_corr": float(args.min_corr),
        "max_prompt_mae": float(args.max_prompt_mae),
        "min_prompt_corr": float(args.min_prompt_corr),
    }
    output_tolerances = {
        "min_continuation_match_rate": float(args.min_continuation_match_rate),
    }
    pins = {
        "hf_model_id": args.hf_model_id or profile.get("hf_model_id"),
        "snapshot_dir": str(snapshot_dir),
        "hf_revision": hf_revision,
        "config_sha256": file_sha256(snapshot_dir / "config.json"),
        "tokenizer_config_sha256": file_sha256(tok_config_path),
        "tokenizer_json_sha256": file_sha256(tok_json_path) if tok_json_path.is_file() else None,
        "vocab_json_sha256": file_sha256(vocab_json_path) if vocab_json_path.is_file() else None,
        "chat_template_sha256": chat_template_sha,
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "base_gguf": str(base_gguf),
        "base_gguf_sha256": file_sha256(base_gguf),
        **conv_prov,
        "llama_server_path": str(llama_server),
        "llama_server_version": _llama_server_version(llama_server),
        "quantization_recipe": args.quantization_recipe,
        "rank": rank,
        "alpha": alpha,
        "seed": int(args.seed),
        "probe_b_std": float(args.probe_b_std),
        "n_probs": int(args.n_probs),
        "n_predict": n_predict,
        "tolerances": {**tolerances, **output_tolerances},
        "stage": args.stage,
        "profile_id": plan.profile_id,
        "profile_digest": plan.profile_digest,
        "target_module_count": len(plan.target_modules),
        "prompt_token_ids": {pid: tids for pid, tids in tokenized_prompts},
    }

    peft_off: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for prompt_id, token_ids in tokenized_prompts:
            inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp).logits[0, -1].float()
            lprobs = torch.log_softmax(logits, dim=-1).cpu()
            gen_ids = model.generate(
                input_ids=inp,
                do_sample=False,
                max_new_tokens=n_predict,
                pad_token_id=tokenizer.eos_token_id,
            )[0, len(token_ids):]
            peft_off[prompt_id] = {
                "lprobs": lprobs,
                "top1": int(torch.argmax(lprobs).item()),
                "continuation": tokenizer.decode(gen_ids.tolist(), skip_special_tokens=False),
            }

    torch.manual_seed(args.seed)
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=int(alpha),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=build_anchored_target_regex(plan.target_modules),
    )
    peft_model = get_peft_model(model, lora_cfg)
    assert_exact_peft_targets(peft_model, plan.target_modules)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for name, param in peft_model.named_parameters():
        if ".lora_B." in name:
            init = torch.randn(param.shape, generator=gen, dtype=torch.float32) * float(args.probe_b_std)
            param.data.copy_(init.to(device=param.device, dtype=param.dtype))
        elif ".lora_A." in name:
            init = torch.randn(param.shape, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(param.shape[1]))
            param.data.copy_(init.to(device=param.device, dtype=param.dtype))
    peft_model.eval()

    peft_on: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for prompt_id, token_ids in tokenized_prompts:
            inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
            logits = peft_model(input_ids=inp).logits[0, -1].float()
            lprobs = torch.log_softmax(logits, dim=-1).cpu()
            gen_ids = peft_model.generate(
                input_ids=inp,
                do_sample=False,
                max_new_tokens=n_predict,
                pad_token_id=tokenizer.eos_token_id,
            )[0, len(token_ids):]
            peft_on[prompt_id] = {
                "lprobs": lprobs,
                "top1": int(torch.argmax(lprobs).item()),
                "continuation": tokenizer.decode(gen_ids.tolist(), skip_special_tokens=False),
            }

    probe_dir = out_dir / f"probe_{plan.profile_id}_{args.stage}_r{rank}"
    adapter_dir = probe_dir / "peft_adapter"
    lora_gguf = probe_dir / "probe_lora.gguf"
    probe_dir.mkdir(parents=True, exist_ok=True)

    peft_model.save_pretrained(str(adapter_dir))
    del peft_model
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Step 3: Convert PEFT adapter to GGUF.
    conv_cmd = [
        sys.executable,
        str(converter),
        "--base", str(snapshot_dir),
        "--outtype", "f16",
        "--outfile", str(lora_gguf),
        str(adapter_dir),
    ]
    conv_env = os.environ.copy()
    conv_env["PYTHONPATH"] = f"{converter.parent / 'gguf-py'}:{conv_env.get('PYTHONPATH', '')}".rstrip(":")
    conv_res = subprocess.run(conv_cmd, env=conv_env, capture_output=True, text=True, check=False)
    if conv_res.returncode != 0:
        raise ParityError(
            f"convert_lora_to_gguf.py failed (rc={conv_res.returncode}):\n"
            f"STDOUT:\n{conv_res.stdout[-2000:]}\nSTDERR:\n{conv_res.stderr[-2000:]}"
        )

    # Step 4: Inspect converted GGUF tensor pairs, names, shapes, rank, and alpha.
    gguf_check = inspect_gguf_lora(lora_gguf, plan=plan, expected_rank=rank, expected_alpha=alpha)
    if not gguf_check["ok"]:
        report = {"pins": pins, "gguf_check": gguf_check, "ok": False}
        (probe_dir / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    # Step 5: Sequential llama-server off/on logprob delta & continuation capture.
    gguf_off, off_stats = _run_llama_server_capture(
        llama_server, base_gguf, tokenized_prompts, lora_gguf=None, n_probs=args.n_probs, n_predict=n_predict
    )
    gguf_on, on_stats = _run_llama_server_capture(
        llama_server, base_gguf, tokenized_prompts, lora_gguf=lora_gguf, n_probs=args.n_probs, n_predict=n_predict
    )

    peft_deltas: list[dict[str, Any]] = []
    gguf_deltas: list[dict[str, Any]] = []
    continuation_diffs: list[dict[str, Any]] = []
    for prompt_id, _ in tokenized_prompts:
        off_lp = gguf_off[prompt_id]["top_logprobs"]
        on_lp = gguf_on[prompt_id]["top_logprobs"]
        common_tids = sorted(set(off_lp.keys()) & set(on_lp.keys()))
        g_delta_map = {t: on_lp[t] - off_lp[t] for t in common_tids}
        p_off_lp = peft_off[prompt_id]["lprobs"]
        p_on_lp = peft_on[prompt_id]["lprobs"]
        p_delta_map = {t: float(p_on_lp[t] - p_off_lp[t]) for t in common_tids}

        peft_deltas.append({
            "prompt_id": prompt_id,
            "token_logprob_deltas": p_delta_map,
            "top1_changed": peft_on[prompt_id]["top1"] != peft_off[prompt_id]["top1"],
        })
        gguf_deltas.append({
            "prompt_id": prompt_id,
            "token_logprob_deltas": g_delta_map,
            "top1_changed": gguf_on[prompt_id]["top1_token_id"] != gguf_off[prompt_id]["top1_token_id"],
        })
        p_off_txt = peft_off[prompt_id]["continuation"]
        p_on_txt = peft_on[prompt_id]["continuation"]
        g_off_txt = gguf_off[prompt_id]["continuation"]
        g_on_txt = gguf_on[prompt_id]["continuation"]
        continuation_diffs.append({
            "prompt_id": prompt_id,
            "peft_off": p_off_txt,
            "peft_on": p_on_txt,
            "gguf_off": g_off_txt,
            "gguf_on": g_on_txt,
            "off_exact_match": p_off_txt == g_off_txt,
            "on_exact_match": p_on_txt == g_on_txt,
            "peft_changed": p_off_txt != p_on_txt,
            "gguf_changed": g_off_txt != g_on_txt,
        })

    # Step 6: Validate logprob deltas and greedy continuation agreement, then emit report.
    delta_check = validate_parity_deltas(peft_deltas, gguf_deltas, **tolerances)
    continuation_check = validate_continuation_agreement(
        continuation_diffs, min_match_rate=output_tolerances["min_continuation_match_rate"]
    )
    report = {
        "ok": bool(gguf_check["ok"] and delta_check["ok"] and continuation_check["ok"]),
        "pins": pins,
        "gguf_lora_sha256": file_sha256(lora_gguf),
        "gguf_lora_bytes": lora_gguf.stat().st_size,
        "gguf_check": gguf_check,
        "llama_server_off_stats": off_stats,
        "llama_server_on_stats": on_stats,
        "delta_check": delta_check,
        "continuation_check": continuation_check,
        "continuation_diffs": continuation_diffs,
        "base_total_params": total_params,
    }
    (probe_dir / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def _cmd_probe_feasibility(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    snapshot_dir = Path(args.snapshot_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    profile = load_profile(args.profile) if args.profile else match_profile_for_config(config)
    st_shapes, total_params = _collect_safetensors_module_shapes(snapshot_dir)
    text_cfg = _extract_text_config(profile, config)

    dev = _resolve_torch_device(args.device)
    dtype = torch.bfloat16 if (args.dtype == "bf16" and dev.type != "cpu") else torch.float32

    rss_before_kb = _read_proc_rss_kb(os.getpid()).get("VmRSS", 0)
    avail_before_kb = _read_mem_available_kb()
    gpu_free_before, gpu_total = (torch.cuda.mem_get_info(dev) if dev.type == "cuda" else (0, 0))

    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir), local_files_only=True, dtype=dtype
    ).to(dev)
    model.config.use_cache = False
    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model_shapes = extract_linear_module_shapes(model)
    plan = resolve_target_modules(
        profile, config, model_shapes, stage=args.stage, allow_parity_gated=args.allow_parity_gated
    )
    _reconcile_shapes(model_shapes, st_shapes, plan.target_modules)

    lora_cfg = LoraConfig(
        r=int(args.rank),
        lora_alpha=int(args.alpha),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=build_anchored_target_regex(plan.target_modules),
    )
    peft_model = get_peft_model(model, lora_cfg)
    assert_exact_peft_targets(peft_model, plan.target_modules)
    peft_model.train()

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    trainable_params_actual = sum(p.numel() for p in trainable)
    adapter_weights_bytes_actual = sum(p.numel() * p.element_size() for p in trainable)
    adapter_dtypes_actual = sorted({str(p.dtype) for p in trainable})
    if adapter_dtypes_actual == ["torch.bfloat16"]:
        est_adapter_dtype = "bf16"
    elif adapter_dtypes_actual == ["torch.float16"]:
        est_adapter_dtype = "fp16"
    else:
        est_adapter_dtype = "fp32"

    footprint = compute_footprint(
        plan,
        rank=int(args.rank),
        alpha=float(args.alpha),
        adapter_dtype=est_adapter_dtype,
        optimizer="adamw_fp32",
        base_total_params=total_params,
        base_weight_bytes_per_param=2.0 if dtype == torch.bfloat16 else 4.0,
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        hidden_size=int(text_cfg["hidden_size"]),
        grad_checkpointing=not args.no_grad_checkpointing,
    )

    optimizer = torch.optim.AdamW(trainable, lr=1e-5)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    vocab_size = int(text_cfg.get("vocab_size", 32000))
    step_times: list[float] = []
    losses: list[float] = []
    for _ in range(int(args.steps)):
        input_ids = torch.randint(0, vocab_size, (int(args.batch_size), int(args.seq_len)), device=dev)
        labels = input_ids.clone()
        optimizer.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.monotonic()
        out = peft_model(input_ids=input_ids, labels=labels)
        loss = out.loss
        loss.backward()
        optimizer.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        step_times.append(time.monotonic() - t0)
        losses.append(float(loss.detach().cpu().item()))

    peak_gpu_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    peak_gpu_reserved = int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0
    gpu_free_after, _ = (torch.cuda.mem_get_info(dev) if dev.type == "cuda" else (0, 0))
    rss_after = _read_proc_rss_kb(os.getpid())
    avail_after_kb = _read_mem_available_kb()

    steady_times = step_times[1:] if len(step_times) > 1 else step_times
    mean_step_s = sum(steady_times) / len(steady_times)
    tok_per_s = (int(args.batch_size) * int(args.seq_len)) / max(mean_step_s, 1e-9)
    trainable_match = trainable_params_actual == footprint.trainable_params
    losses_finite = all(math.isfinite(x) for x in losses)

    report = {
        "ok": bool(losses_finite and trainable_match),
        "profile_id": plan.profile_id,
        "stage": plan.stage,
        "snapshot_dir": str(snapshot_dir),
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "hip_version": getattr(torch.version, "hip", None),
        "torch_version": torch.__version__,
        "base_dtype": str(dtype),
        "adapter_dtypes_actual": adapter_dtypes_actual,
        "adapter_weights_bytes_actual": adapter_weights_bytes_actual,
        "grad_checkpointing": not args.no_grad_checkpointing,
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "rank": int(args.rank),
        "trainable_params_actual": trainable_params_actual,
        "trainable_params_formula": footprint.trainable_params,
        "trainable_params_match": trainable_match,
        "losses": losses,
        "step_times_s": [round(x, 4) for x in step_times],
        "mean_steady_step_s": round(mean_step_s, 4),
        "tokens_per_second": round(tok_per_s, 2),
        "peak_gpu_allocated_bytes": peak_gpu_alloc,
        "peak_gpu_reserved_bytes": peak_gpu_reserved,
        "gpu_mem_total_bytes": int(gpu_total),
        "gpu_mem_free_before_bytes": int(gpu_free_before),
        "gpu_mem_free_after_bytes": int(gpu_free_after),
        "rss_before_kb": rss_before_kb,
        "rss_after_kb": rss_after.get("VmRSS", 0),
        "rss_hwm_kb": rss_after.get("VmHWM", 0),
        "mem_available_before_kb": avail_before_kb,
        "mem_available_after_kb": avail_after_kb,
        "host_mem_headroom_kb": avail_after_kb,
        "footprint_estimate": footprint.to_dict(),
    }
    (out_dir / f"feasibility_{plan.profile_id}_{args.stage}_s{args.seq_len}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


DEFAULT_CANDIDATE_PARITY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("p1_code_fn", "def is_palindrome(s):\n    s = s.lower()\n    return"),
    ("p2_code_py", "User: Write a Python function in solution.py and test it.\nAssistant: I will run"),
    ("p3_tool", "User: List files in /tmp using a shell command.\nAssistant: I will run"),
    ("p4_math", "User: A store sells 3 pens for $4 each and a notebook for $5. Total cost?\nAssistant: Let's calculate"),
)

CHAT_PARITY_USER_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "c1_wsort",
        "Sort the following words alphabetically: List: quartz harbor velvet mango cedar prism won't\n\n"
        "End your final reply with `#### <space-separated sorted words>`.",
    ),
    (
        "c2_audit",
        "Run the team's Release Bundle Audit procedure on the Python module below and produce the required workspace files and final summary line.\n\n"
        "```python\ndef add_one(x):\n    return x + 1\n```",
    ),
    (
        "c3_math",
        "A shop sells 4 notebooks for $3 each and 2 pens for $2 each. What is the total cost?\n\n"
        "Show brief reasoning and end your final reply with `#### <number>`.",
    ),
    (
        "c4_shell",
        "List the files in /tmp sorted by modification time using a shell command.",
    ),
)


def build_chat_parity_prompts(
    tokenizer: Any,
    *,
    system_prompt: str = "You are Bob, a helpful and safe AI coding assistant.",
    items: Sequence[tuple[str, str]] = CHAT_PARITY_USER_PROMPTS,
) -> tuple[tuple[str, str], ...]:
    """Render synthetic domain-matched parity prompts with the model's exact chat template."""
    rendered: list[tuple[str, str]] = []
    for pid, user_text in items:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append((pid, str(prompt)))
    return tuple(rendered)


def _resolve_capture_dtype(torch_mod: Any, dev: Any, dtype_spec: str) -> Any:
    spec = str(dtype_spec or "auto").strip().lower()
    if spec == "auto":
        return torch_mod.float16 if dev.type != "cpu" else torch_mod.float32
    if spec in ("fp32", "float32"):
        return torch_mod.float32
    if spec in ("fp16", "float16"):
        return torch_mod.float16
    if spec in ("bf16", "bfloat16"):
        return torch_mod.bfloat16
    raise ValueError(f"Unsupported capture dtype {dtype_spec!r}; expected auto, fp32, fp16, or bf16")


def _save_lprobs_f32(path: Path, lprobs: Any) -> tuple[int, str]:
    import array

    vals = array.array("f", (float(x) for x in lprobs.tolist()))
    raw = vals.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(vals), hashlib.sha256(raw).hexdigest()


def _load_lprobs_f32(path: Path, expected_vocab_size: int, expected_sha256: str | None = None) -> list[float]:
    import array

    raw = path.read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise ParityError(f"Saved PEFT logprobs SHA-256 mismatch for {path}: {actual} != {expected_sha256}")
    vals = array.array("f")
    vals.frombytes(raw)
    if len(vals) != expected_vocab_size:
        raise ParityError(f"Saved PEFT logprobs vocab size mismatch for {path}: {len(vals)} != {expected_vocab_size}")
    return list(vals)


def _decode_continuation(tokenizer, generation_config, gen_ids: list[int]) -> dict[str, Any]:
    eos_ids = set()
    for source in (tokenizer, generation_config):
        value = getattr(source, "eos_token_id", None)
        values = value if isinstance(value, (list, tuple)) else (value,)
        eos_ids.update(i for i in values if isinstance(i, int))
    end = len(gen_ids)
    while end and gen_ids[end - 1] in eos_ids:
        end -= 1
    return {
        "continuation": tokenizer.decode(gen_ids[:end], skip_special_tokens=False),
        "stopped_on_eos": end < len(gen_ids),
    }


def capture_peft_parity_reference(
    *,
    snapshot_dir: Path,
    adapter_dirs: Mapping[str, Path],
    out_dir: Path,
    prompts: Sequence[tuple[str, str]] = DEFAULT_CANDIDATE_PARITY_PROMPTS,
    n_predict: int = 16,
    device: str = "auto",
    dtype: str = "auto",
) -> Path:
    """Capture base & trained PEFT logprobs + greedy continuations to pure-binary float32 files.

    Designed to run inside an isolated ROCm subprocess before exiting to reclaim GPU memory.
    Pass ``dtype="fp32"`` for higher SNR when comparing against GGUF outputs.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot_dir = Path(snapshot_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)
    tokenized_prompts: list[tuple[str, list[int]]] = [
        (pid, tokenizer.encode(text, add_special_tokens=False)) for pid, text in prompts
    ]

    dev = _resolve_torch_device(device)
    torch_dtype = _resolve_capture_dtype(torch, dev, dtype)

    def _capture_one(model_obj: Any, tag: str) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        model_obj.eval()
        with torch.no_grad():
            for pid, token_ids in tokenized_prompts:
                inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
                logits = model_obj(input_ids=inp).logits[0, -1].float()
                lprobs = torch.log_softmax(logits, dim=-1).cpu()
                gen_ids = model_obj.generate(
                    input_ids=inp,
                    do_sample=False,
                    max_new_tokens=n_predict,
                    pad_token_id=tokenizer.eos_token_id,
                )[0, len(token_ids):]
                lp_rel = f"{tag}_{pid}.f32"
                vocab_n, lp_sha = _save_lprobs_f32(out_dir / lp_rel, lprobs)
                entry[pid] = {
                    "lprobs_file": lp_rel,
                    "vocab_size": vocab_n,
                    "lprobs_sha256": lp_sha,
                    "top1": int(torch.argmax(lprobs).item()),
                    **_decode_continuation(tokenizer, model_obj.generation_config, gen_ids.tolist()),
                }
        return entry

    base_model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir), local_files_only=True, dtype=torch_dtype
    ).to(dev)
    peft_off = _capture_one(base_model, "base")
    del base_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    peft_on: dict[str, dict[str, Any]] = {}
    for adp_name, adp_path in sorted(adapter_dirs.items()):
        fresh_base = AutoModelForCausalLM.from_pretrained(
            str(snapshot_dir), local_files_only=True, dtype=torch_dtype
        ).to(dev)
        pmodel = PeftModel.from_pretrained(fresh_base, str(Path(adp_path).resolve()))
        peft_on[adp_name] = _capture_one(pmodel, adp_name)
        del pmodel
        del fresh_base
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    index = {
        "schema_version": "peso-peft-parity-captures-v1",
        "snapshot_dir": str(snapshot_dir),
        "torch_dtype": str(torch_dtype),
        "device": str(dev),
        "n_predict": int(n_predict),
        "prompts": [{"prompt_id": pid, "text": txt} for pid, txt in prompts],
        "prompt_token_ids": {pid: tids for pid, tids in tokenized_prompts},
        "peft_off": peft_off,
        "peft_on": peft_on,
    }
    index_path = out_dir / "peft_parity_captures.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return index_path


def verify_existing_adapter_gguf_parity(
    *,
    captures_index_path: Path,
    adapter_name: str,
    lora_gguf: Path,
    plan: ResolvedTargetPlan,
    rank: int,
    alpha: float,
    gguf_off: Mapping[str, Mapping[str, Any]],
    gguf_on: Mapping[str, Mapping[str, Any]],
    min_nonzero: float = 1e-3,
    min_overlap: int = 32,
    max_mae: float = 0.25,
    min_corr: float = 0.90,
    max_prompt_mae: float = 0.35,
    min_prompt_corr: float = 0.85,
    min_continuation_match_rate: float = 1.0,
) -> dict[str, Any]:
    """Compare saved PEFT off/on logprobs & greedy continuations against captured GGUF off/on outputs."""
    captures_index_path = Path(captures_index_path).resolve()
    captures_dir = captures_index_path.parent
    index = json.loads(captures_index_path.read_text(encoding="utf-8"))
    if adapter_name not in (index.get("peft_on") or {}):
        raise ParityError(f"Adapter {adapter_name!r} missing from {captures_index_path}")

    gguf_check = inspect_gguf_lora(Path(lora_gguf), plan=plan, expected_rank=rank, expected_alpha=alpha)
    prompt_token_ids: dict[str, list[int]] = index["prompt_token_ids"]
    peft_off = index["peft_off"]
    peft_on = index["peft_on"][adapter_name]

    peft_deltas: list[dict[str, Any]] = []
    gguf_deltas: list[dict[str, Any]] = []
    continuation_diffs: list[dict[str, Any]] = []
    for prompt_id in sorted(prompt_token_ids.keys()):
        off_lp = gguf_off[prompt_id]["top_logprobs"]
        on_lp = gguf_on[prompt_id]["top_logprobs"]
        common_tids = sorted(set(off_lp.keys()) & set(on_lp.keys()))
        g_delta_map = {int(t): float(on_lp[t]) - float(off_lp[t]) for t in common_tids}

        p_off_meta = peft_off[prompt_id]
        p_on_meta = peft_on[prompt_id]
        p_off_vals = _load_lprobs_f32(
            captures_dir / p_off_meta["lprobs_file"], int(p_off_meta["vocab_size"]), p_off_meta.get("lprobs_sha256")
        )
        p_on_vals = _load_lprobs_f32(
            captures_dir / p_on_meta["lprobs_file"], int(p_on_meta["vocab_size"]), p_on_meta.get("lprobs_sha256")
        )
        p_delta_map = {int(t): float(p_on_vals[int(t)] - p_off_vals[int(t)]) for t in common_tids}

        peft_deltas.append({
            "prompt_id": prompt_id,
            "token_logprob_deltas": p_delta_map,
            "top1_changed": int(p_on_meta["top1"]) != int(p_off_meta["top1"]),
        })
        gguf_deltas.append({
            "prompt_id": prompt_id,
            "token_logprob_deltas": g_delta_map,
            "top1_changed": int(gguf_on[prompt_id]["top1_token_id"]) != int(gguf_off[prompt_id]["top1_token_id"]),
        })
        p_off_txt = str(p_off_meta["continuation"])
        p_on_txt = str(p_on_meta["continuation"])
        g_off_txt = str(gguf_off[prompt_id]["continuation"])
        g_on_txt = str(gguf_on[prompt_id]["continuation"])
        continuation_diffs.append({
            "prompt_id": prompt_id,
            "peft_off": p_off_txt,
            "peft_on": p_on_txt,
            "gguf_off": g_off_txt,
            "gguf_on": g_on_txt,
            "off_exact_match": p_off_txt == g_off_txt,
            "on_exact_match": p_on_txt == g_on_txt,
            "peft_changed": p_off_txt != p_on_txt,
            "gguf_changed": g_off_txt != g_on_txt,
        })

    delta_check = validate_parity_deltas(
        peft_deltas,
        gguf_deltas,
        min_nonzero=min_nonzero,
        min_overlap=min_overlap,
        max_mae=max_mae,
        min_corr=min_corr,
        max_prompt_mae=max_prompt_mae,
        min_prompt_corr=min_prompt_corr,
    )
    continuation_check = validate_continuation_agreement(
        continuation_diffs, min_match_rate=min_continuation_match_rate
    )
    return {
        "ok": bool(gguf_check["ok"] and delta_check["ok"] and continuation_check["ok"]),
        "adapter_name": adapter_name,
        "lora_gguf": str(lora_gguf),
        "lora_gguf_sha256": file_sha256(lora_gguf),
        "gguf_check": gguf_check,
        "delta_check": delta_check,
        "continuation_check": continuation_check,
        "continuation_diffs": continuation_diffs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model profiles, footprint accounting, and GGUF parity probes.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a HF snapshot against a versioned model profile.")
    p_ins.add_argument("--snapshot-dir", required=True)
    p_ins.add_argument("--profile", default=None)
    p_ins.add_argument("--stage", default="initial")
    p_ins.add_argument("--rank", type=int, default=8)
    p_ins.add_argument("--alpha", type=float, default=16.0)
    p_ins.add_argument("--adapter-dtype", default="fp32")
    p_ins.add_argument("--base-dtype", default="bf16")
    p_ins.add_argument("--optimizer", default="adamw_fp32")
    p_ins.add_argument("--batch-size", type=int, default=1)
    p_ins.add_argument("--seq-len", type=int, default=2048)
    p_ins.add_argument("--no-grad-checkpointing", action="store_true")
    p_ins.add_argument("--allow-parity-gated", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    p_par = sub.add_parser("probe-parity", help="Run 6-step nonzero PEFT -> GGUF -> llama-server parity probe.")
    p_par.add_argument("--snapshot-dir", required=True)
    p_par.add_argument("--base-gguf", required=True)
    p_par.add_argument("--converter", required=True)
    p_par.add_argument("--llama-server", required=True)
    p_par.add_argument("--profile", default=None)
    p_par.add_argument("--hf-model-id", default=None)
    p_par.add_argument("--hf-revision", default=None)
    p_par.add_argument("--converter-revision", default=None)
    p_par.add_argument("--allow-no-chat-template", action="store_true")
    p_par.add_argument("--quantization-recipe", default="f16")
    p_par.add_argument("--stage", default="initial")
    p_par.add_argument("--rank", type=int, default=8)
    p_par.add_argument("--alpha", type=float, default=16.0)
    p_par.add_argument("--seed", type=int, default=42)
    p_par.add_argument("--probe-b-std", type=float, default=0.02)
    p_par.add_argument("--n-probs", type=int, default=128)
    p_par.add_argument("--min-nonzero", type=float, default=1e-3)
    p_par.add_argument("--min-overlap", type=int, default=32)
    p_par.add_argument("--max-mae", type=float, default=0.25)
    p_par.add_argument("--min-corr", type=float, default=0.90)
    p_par.add_argument("--max-prompt-mae", type=float, default=0.35)
    p_par.add_argument("--min-prompt-corr", type=float, default=0.85)
    p_par.add_argument("--min-continuation-match-rate", type=float, default=1.0)
    p_par.add_argument("--device", default="auto")
    p_par.add_argument("--out-dir", default=str(DEFAULT_RUNS_DIR))
    p_par.add_argument("--allow-parity-gated", action="store_true")
    p_par.set_defaults(func=_cmd_probe_parity)

    p_fea = sub.add_parser("probe-feasibility", help="Run single-device forward/backward/optimizer smoke test.")
    p_fea.add_argument("--snapshot-dir", required=True)
    p_fea.add_argument("--profile", default=None)
    p_fea.add_argument("--stage", default="initial")
    p_fea.add_argument("--rank", type=int, default=8)
    p_fea.add_argument("--alpha", type=float, default=16.0)
    p_fea.add_argument("--batch-size", type=int, default=1)
    p_fea.add_argument("--seq-len", type=int, default=1024)
    p_fea.add_argument("--steps", type=int, default=3)
    p_fea.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p_fea.add_argument("--device", default="auto")
    p_fea.add_argument("--no-grad-checkpointing", action="store_true")
    p_fea.add_argument("--out-dir", default=str(DEFAULT_RUNS_DIR))
    p_fea.add_argument("--allow-parity-gated", action="store_true")
    p_fea.set_defaults(func=_cmd_probe_feasibility)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
