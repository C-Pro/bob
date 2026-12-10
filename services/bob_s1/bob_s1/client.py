"""High-level Python client API for bob-s1-0.8b embedding and decision classification."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from .calibration import (
    BUILTIN_QUESTIONS,
    DEFAULT_CALIBRATION_PATH,
    CalibrationRegistry,
    score_decision,
)
from .config import (
    DEFAULT_CHECKPOINT_SHA256,
    DEFAULT_HF_REPO,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MODEL_ID,
    MIN_CONFIGURABLE_SEQ_LEN,
    MODEL_MAX_POSITION_EMBEDDINGS,
    SidecarConfig,
)
from .images import configure_pillow_limits, decode_data_uri_image
from .loader import CheckpointOverlayLoader, LoadedModelBundle
from .schemas import SUPPORTED_DIMENSIONS


def _coerce_images(images: Any, *, max_pixels: int = 4096 * 4096) -> list[Image.Image] | None:
    if images is None:
        return None
    if isinstance(images, (str, Path, Image.Image)):
        items: Sequence[Any] = [images]
    elif isinstance(images, Iterable):
        items = list(images)
    else:
        raise TypeError(f"Unsupported images input of type {type(images).__name__}")
    if not items:
        return None
    configure_pillow_limits(max_pixels)
    out: list[Image.Image] = []
    for item in items:
        if isinstance(item, Image.Image):
            out.append(item.convert("RGB"))
        elif isinstance(item, Path):
            with Image.open(item) as im:
                out.append(im.convert("RGB"))
        elif isinstance(item, str):
            if item.startswith("data:"):
                out.append(decode_data_uri_image(item, max_pixels=max_pixels))
            else:
                with Image.open(item) as im:
                    out.append(im.convert("RGB"))
        else:
            raise TypeError(f"Unsupported image element of type {type(item).__name__}")
    return out


def _normalize_options(
    task: str | None,
    question: str | None,
    options: Any,
) -> tuple[str, list[tuple[str, str]], list[str], list[float] | None]:
    if task is not None:
        if task not in BUILTIN_QUESTIONS:
            raise ValueError(f"Unknown built-in task {task!r}; expected one of {sorted(BUILTIN_QUESTIONS)}")
        if question is not None or options is not None:
            raise ValueError("Do not pass custom question or options alongside a built-in task")
        q_text, pairs = BUILTIN_QUESTIONS[task]
        opt_pairs = [(str(k), str(v)) for k, v in pairs]
        opt_ids = [k for k, _ in opt_pairs]
        opt_values = [0.0, 1.0] if len(opt_pairs) == 2 else None
        return q_text, opt_pairs, opt_ids, opt_values

    if not question or not str(question).strip():
        raise ValueError("question is required when task is None")
    if options is None:
        raise ValueError("options are required when task is None")

    opt_pairs = []
    opt_values_raw: list[float] = []
    has_values = False

    if isinstance(options, Mapping):
        for oid, desc in options.items():
            opt_pairs.append((str(oid), str(desc)))
    elif isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        for entry in options:
            if isinstance(entry, Mapping):
                oid = str(entry["id"])
                desc = str(entry["description"])
                opt_pairs.append((oid, desc))
                if entry.get("value") is not None:
                    has_values = True
                    opt_values_raw.append(float(entry["value"]))
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                if len(entry) == 2:
                    opt_pairs.append((str(entry[0]), str(entry[1])))
                elif len(entry) == 3:
                    opt_pairs.append((str(entry[0]), str(entry[1])))
                    has_values = True
                    opt_values_raw.append(float(entry[2]))
                else:
                    raise ValueError(f"Option tuple must have 2 or 3 elements, got {len(entry)}")
            else:
                raise TypeError(f"Unsupported option entry of type {type(entry).__name__}")
    else:
        raise TypeError(f"Unsupported options container of type {type(options).__name__}")

    if len(opt_pairs) < 2:
        raise ValueError("At least 2 options are required")
    opt_ids = [oid for oid, _ in opt_pairs]
    if len(set(opt_ids)) != len(opt_ids):
        raise ValueError("Duplicate option IDs are not allowed")
    opt_values = opt_values_raw if has_values and len(opt_values_raw) == len(opt_pairs) else None
    return str(question).strip(), opt_pairs, opt_ids, opt_values


def _validate_max_seq_len(value: int | None, default: int) -> int:
    seq_len = default if value is None else int(value)
    if seq_len < MIN_CONFIGURABLE_SEQ_LEN or seq_len > MODEL_MAX_POSITION_EMBEDDINGS:
        raise ValueError(
            f"max_seq_len must be in [{MIN_CONFIGURABLE_SEQ_LEN}, {MODEL_MAX_POSITION_EMBEDDINGS}], got {seq_len}"
        )
    return seq_len


class BobS1:
    """Ergonomic Python wrapper for bob-s1-0.8b Matryoshka embeddings and PointerHead decisions."""

    def __init__(self, bundle: LoadedModelBundle, cfg: SidecarConfig, registry: CalibrationRegistry):
        self.bundle = bundle
        self.cfg = cfg
        self.registry = registry

    @property
    def model(self) -> Any:
        return self.bundle.model

    @property
    def device(self) -> str:
        return self.bundle.device

    @property
    def dtype(self) -> str:
        return self.bundle.dtype

    @property
    def checkpoint_id(self) -> str:
        return self.bundle.checkpoint_id

    @property
    def checkpoint_sha256(self) -> str | None:
        return self.bundle.checkpoint_sha256

    @property
    def max_seq_len(self) -> int:
        return self.bundle.max_seq_len

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str | Path = DEFAULT_HF_REPO,
        *,
        revision: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        attn_implementation: str = "eager",
        merge_lora: bool = False,
        verify_sha256: bool = True,
        calibration_path: Path | None = None,
    ) -> "BobS1":
        """Load bob-s1 from a Hugging Face repo ID or local checkpoint file/directory."""
        raw_target = str(repo_id_or_path).strip()
        cand_path = Path(raw_target).expanduser()
        cache_path = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
        expected_sha = DEFAULT_CHECKPOINT_SHA256 if verify_sha256 else None

        if cand_path.is_file():
            ckpt_path = cand_path.resolve()
            ckpt_explicit = True
            hf_repo_id = None
            resolved_local_only = local_files_only
        elif (cand_path / "model.pt").is_file():
            ckpt_path = (cand_path / "model.pt").resolve()
            ckpt_explicit = True
            hf_repo_id = None
            resolved_local_only = local_files_only
        else:
            ckpt_path = Path("model.pt")
            ckpt_explicit = False
            hf_repo_id = raw_target
            resolved_local_only = local_files_only

        seq_len = _validate_max_seq_len(max_seq_len, DEFAULT_MAX_SEQ_LEN)
        cfg = SidecarConfig(
            model_id=DEFAULT_MODEL_ID,
            checkpoint_path=ckpt_path,
            checkpoint_explicit=ckpt_explicit,
            expected_checkpoint_sha256=expected_sha,
            hf_repo_id=hf_repo_id,
            hf_revision=revision,
            hf_cache_dir=cache_path,
            local_files_only=resolved_local_only,
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
            merge_lora=merge_lora,
            max_seq_len=seq_len,
        )
        bundle = CheckpointOverlayLoader(cfg).load()
        registry = CalibrationRegistry.from_file(calibration_path or DEFAULT_CALIBRATION_PATH)
        return cls(bundle=bundle, cfg=cfg, registry=registry)

    def _score_from_prefix(
        self,
        prefix: Any,
        question: str,
        opt_pairs: list[tuple[str, str]],
        scoring_mode: str,
    ) -> tuple[list[float], int]:
        if scoring_mode == "joint":
            suffix_ids, _, _ = self.model.question_ids(question, opt_pairs)
            out = self.model.question_from_prefix(prefix, question, opt_pairs, isolate=True)
            return out["logits"].detach().cpu().float().tolist(), len(suffix_ids)
        if scoring_mode == "equivariant":
            logits: list[float] = []
            branch_tokens = 0
            for opt in opt_pairs:
                opt_suffix_ids, _, _ = self.model.question_ids(question, [opt])
                out = self.model.question_from_prefix(prefix, question, [opt], isolate=True)
                logits.append(float(out["logits"][0].detach().cpu().item()))
                branch_tokens += len(opt_suffix_ids)
            return logits, branch_tokens
        raise ValueError(f"Unsupported scoring_mode {scoring_mode!r}; expected 'joint' or 'equivariant'")

    def embed(
        self,
        text: str = "",
        *,
        images: Any = None,
        dimensions: int = 384,
        max_seq_len: int | None = None,
    ) -> list[float]:
        """Compute an L2-normalized Matryoshka state embedding (128, 256, or 384 dims)."""
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"dimensions must be one of {sorted(SUPPORTED_DIMENSIONS)}, got {dimensions}")
        budget = _validate_max_seq_len(max_seq_len, self.bundle.max_seq_len)
        img_list = _coerce_images(images, max_pixels=self.cfg.max_image_pixels)
        with torch.inference_mode():
            prefix = self.model.encode_prefix(text, max_seq_len=budget, suffix_reserve=0, images=img_list)
        return prefix.embeddings[dimensions].detach().cpu().float().tolist()

    def classify(
        self,
        state: str = "",
        *,
        task: str | None = None,
        question: str | None = None,
        options: Any = None,
        images: Any = None,
        apply_calibration: bool = True,
        require_calibrated: bool = False,
        max_seq_len: int | None = None,
        scoring_mode: str = "joint",
    ) -> dict[str, Any]:
        """Classify an agent/multimodal state against a built-in task or custom option set."""
        q_text, opt_pairs, opt_ids, opt_values = _normalize_options(task, question, options)
        budget = _validate_max_seq_len(max_seq_len, self.bundle.max_seq_len)
        img_list = _coerce_images(images, max_pixels=self.cfg.max_image_pixels)

        suffix_ids, _, _ = self.model.question_ids(q_text, opt_pairs)
        suffix_reserve = len(suffix_ids) + 16
        with torch.inference_mode():
            prefix = self.model.encode_prefix(
                state, max_seq_len=budget, suffix_reserve=suffix_reserve, images=img_list,
            )
            logits, _ = self._score_from_prefix(prefix, q_text, opt_pairs, scoring_mode)

        scored = score_decision(
            logits=logits,
            option_ids=opt_ids,
            option_values=opt_values,
            task=task,
            scoring_mode=scoring_mode,
            prefix_mode="per_question",
            effective_max_seq_len=budget,
            checkpoint_id=self.bundle.checkpoint_id,
            checkpoint_sha256=self.bundle.checkpoint_sha256,
            apply_calibration=apply_calibration,
            require_calibrated=require_calibrated,
            registry=self.registry,
        )
        scored["prefix_tokens"] = len(prefix.input_ids)
        scored["suffix_tokens"] = suffix_reserve
        scored["truncated"] = bool(prefix.truncated)
        return scored

    def classify_and_embed(
        self,
        state: str = "",
        *,
        decisions: list[dict[str, Any]],
        images: Any = None,
        dimensions: int = 128,
        max_seq_len: int | None = None,
    ) -> dict[str, Any]:
        """Compute one shared state prefix, an L2 embedding, and multiple isolated decisions in one pass."""
        if not decisions:
            raise ValueError("decisions must be non-empty")
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"dimensions must be one of {sorted(SUPPORTED_DIMENSIONS)}, got {dimensions}")
        budget = _validate_max_seq_len(max_seq_len, self.bundle.max_seq_len)
        img_list = _coerce_images(images, max_pixels=self.cfg.max_image_pixels)

        parsed_specs = []
        max_reserve = 0
        for idx, spec in enumerate(decisions):
            dec_id = str(spec.get("id") or f"d{idx}")
            t_name = spec.get("task")
            q_text, opt_pairs, opt_ids, opt_values = _normalize_options(
                t_name, spec.get("question"), spec.get("options"),
            )
            s_mode = str(spec.get("scoring_mode") or "joint")
            apply_cal = bool(spec.get("apply_calibration", True))
            req_cal = bool(spec.get("require_calibrated", False))
            reserve = len(self.model.question_ids(q_text, opt_pairs)[0]) + 16
            max_reserve = max(max_reserve, reserve)
            parsed_specs.append((dec_id, t_name, q_text, opt_pairs, opt_ids, opt_values, s_mode, apply_cal, req_cal, reserve))

        with torch.inference_mode():
            prefix = self.model.encode_prefix(
                state, max_seq_len=budget, suffix_reserve=max_reserve, images=img_list,
            )
            vec = prefix.embeddings[dimensions].detach().cpu().float().tolist()
            results = []
            for dec_id, t_name, q_text, opt_pairs, opt_ids, opt_values, s_mode, apply_cal, req_cal, reserve in parsed_specs:
                logits, _ = self._score_from_prefix(prefix, q_text, opt_pairs, s_mode)
                scored = score_decision(
                    logits=logits,
                    option_ids=opt_ids,
                    option_values=opt_values,
                    task=t_name,
                    scoring_mode=s_mode,
                    prefix_mode="shared_prefix",
                    effective_max_seq_len=budget,
                    checkpoint_id=self.bundle.checkpoint_id,
                    checkpoint_sha256=self.bundle.checkpoint_sha256,
                    apply_calibration=apply_cal,
                    require_calibrated=req_cal,
                    registry=self.registry,
                    decision_param=f"decisions[{dec_id}]",
                )
                scored["id"] = dec_id
                scored["task"] = t_name
                scored["prefix_tokens"] = len(prefix.input_ids)
                scored["suffix_tokens"] = reserve
                scored["truncated"] = bool(prefix.truncated)
                results.append(scored)

        return {
            "embedding": vec,
            "dimensions": dimensions,
            "decisions": results,
            "prefix_tokens": len(prefix.input_ids),
            "truncated": bool(prefix.truncated),
        }
