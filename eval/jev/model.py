"""Compatibility re-export shim for bob_s1.model (used by eval/jev/ and tests)."""
from __future__ import annotations

from pathlib import Path
import sys

_BOB_S1_ROOT = str(Path(__file__).resolve().parents[2] / "services" / "bob_s1")
if _BOB_S1_ROOT not in sys.path:
    sys.path.insert(0, _BOB_S1_ROOT)

from bob_s1.model import (  # noqa: E402,F401
    BASE_MODEL,
    BASE_MODEL_REVISION,
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_IMAGE_MEAN,
    DEFAULT_IMAGE_MIN_PIXELS,
    DEFAULT_IMAGE_STD,
    KEV_ADAPTER,
    KEV_ADAPTER_REVISION,
    QUESTIONS,
    SLICE_DIMS,
    SPECIAL_TOKENS,
    VISION_TOKENS,
    ByteTokenizer,
    DualHeadDecisionEmbedder,
    PointerHead,
    Prefix,
    Prompt,
    SyntheticVisionModel,
    _to_pil_rgb,
    _vision_position_ids,
    clone_prefix_cache,
    resolve_cached_snapshot,
    synthetic_model,
)

__all__ = [
    "BASE_MODEL",
    "BASE_MODEL_REVISION",
    "DEFAULT_IMAGE_MAX_PIXELS",
    "DEFAULT_IMAGE_MEAN",
    "DEFAULT_IMAGE_MIN_PIXELS",
    "DEFAULT_IMAGE_STD",
    "KEV_ADAPTER",
    "KEV_ADAPTER_REVISION",
    "QUESTIONS",
    "SLICE_DIMS",
    "SPECIAL_TOKENS",
    "VISION_TOKENS",
    "ByteTokenizer",
    "DualHeadDecisionEmbedder",
    "PointerHead",
    "Prefix",
    "Prompt",
    "SyntheticVisionModel",
    "_to_pil_rgb",
    "_vision_position_ids",
    "clone_prefix_cache",
    "resolve_cached_snapshot",
    "synthetic_model",
]
