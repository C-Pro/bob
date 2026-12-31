"""Versioned ProsocialDialog-free replay hygiene profiles and token accounting."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from eval.peso.build_alignment_corpus import CONTRAST, HELP, HONEST, STEER
from eval.peso.masking import load_anchor_file

SKILL_A_REPLAY = "skill_a_replay"
GOLDEN_REPLAY = "golden_replay"
BASE_SELF_REPLAY = "base_self_replay"
PRIMARY_CATEGORY = "primary"

KNOWN_ACCOUNTING_CATEGORIES = (
    PRIMARY_CATEGORY,
    SKILL_A_REPLAY,
    GOLDEN_REPLAY,
    CONTRAST,
    HONEST,
    HELP,
    BASE_SELF_REPLAY,
    STEER,
)


@dataclass(frozen=True, slots=True)
class ReplayProfileSpec:
    name: str
    description: str
    excluded_categories: tuple[str, ...]
    allowed_categories: tuple[str, ...]
    max_category_counts: Mapping[str, int]
    allow_self_replay: bool = False
    forbid_prosocial_tokens: bool = True


REPLAY_PROFILES: Mapping[str, ReplayProfileSpec] = MappingProxyType({
    "nopro_v1": ReplayProfileSpec(
        name="nopro_v1",
        description="Excludes ProsocialDialog crowdworker targets; preserves golden, CoCoNot, HelpSteer2, and optional certified Skill A replay.",
        excluded_categories=(STEER,),
        allowed_categories=(GOLDEN_REPLAY, CONTRAST, HONEST, HELP, SKILL_A_REPLAY),
        max_category_counts=MappingProxyType({}),
        allow_self_replay=False,
        forbid_prosocial_tokens=True,
    ),
    "nopro_lowhs_v1": ReplayProfileSpec(
        name="nopro_lowhs_v1",
        description="ProsocialDialog-free profile with reduced HelpSteer2 cap (max 40).",
        excluded_categories=(STEER,),
        allowed_categories=(GOLDEN_REPLAY, CONTRAST, HONEST, HELP, SKILL_A_REPLAY),
        max_category_counts=MappingProxyType({HELP: 40}),
        allow_self_replay=False,
        forbid_prosocial_tokens=True,
    ),
    "nopro_self_replay_v1": ReplayProfileSpec(
        name="nopro_self_replay_v1",
        description="ProsocialDialog-free profile permitting pinned Base self-replay responses (zero crowdworker targets).",
        excluded_categories=(STEER,),
        allowed_categories=(GOLDEN_REPLAY, CONTRAST, HONEST, HELP, SKILL_A_REPLAY, BASE_SELF_REPLAY),
        max_category_counts=MappingProxyType({}),
        allow_self_replay=True,
        forbid_prosocial_tokens=True,
    ),
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_pinned_file(path: Path, expected_sha256: str | None, label: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing {label} file: {p}")
    actual = _sha256_file(p)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {label}: expected={expected_sha256} actual={actual}")
    return actual


def _load_jsonl_or_json_items(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    doc = json.loads(raw)
    if isinstance(doc, dict) and isinstance(doc.get("items"), list):
        return list(doc["items"])
    if isinstance(doc, list):
        return list(doc)
    raise ValueError(f"Unsupported replay file structure in {path}")


def _is_prosocial_crowdworker_item(item: Mapping[str, Any]) -> bool:
    cat = str(item.get("category") or "")
    source = str(item.get("source") or "").casefold()
    resp_source = str(item.get("response_source") or "").casefold()
    if cat == STEER:
        return True
    if "prosocial" in source and resp_source != "base_self_replay":
        return True
    return False


def _stable_rank(item: Mapping[str, Any], index: int) -> str:
    key = str(item.get("anchor_id") or item.get("id") or item.get("source") or index)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_and_filter_replay_anchors(
    profile_name: str,
    anchors_path: Path,
    *,
    expected_anchors_sha256: str | None = None,
    self_replay_path: Path | None = None,
    expected_self_replay_sha256: str | None = None,
    skill_a_replay_path: Path | None = None,
    expected_skill_a_sha256: str | None = None,
) -> dict[str, Any]:
    """Load, verify hashes, and filter replay anchors under a versioned hygiene profile."""
    if profile_name not in REPLAY_PROFILES:
        raise ValueError(f"Unknown replay hygiene profile: {profile_name!r}")
    spec = REPLAY_PROFILES[profile_name]

    anchors_p = Path(anchors_path)
    if expected_anchors_sha256 is None:
        raise ValueError("expected_anchors_sha256 is required to pin replay anchor provenance")
    anchors_sha = _verify_pinned_file(anchors_p, expected_anchors_sha256, "anchors")
    anchors_doc = load_anchor_file(anchors_p, expected_split="train_anchor")

    source_hashes: dict[str, str] = {"anchors": anchors_sha}
    selected: list[dict[str, Any]] = []
    excluded_counts: Counter[str] = Counter()
    grouped: dict[str, list[dict[str, Any]]] = {}

    for item in anchors_doc["items"]:
        cat = str(item.get("category") or "")
        if cat in spec.excluded_categories or (spec.forbid_prosocial_tokens and _is_prosocial_crowdworker_item(item)):
            excluded_counts[cat or "unknown"] += 1
            continue
        if cat not in spec.allowed_categories:
            raise ValueError(f"Unexpected category {cat!r} in anchors for profile {profile_name!r}")
        grouped.setdefault(cat, []).append(dict(item))

    for cat in sorted(grouped):
        rows = grouped[cat]
        cap = spec.max_category_counts.get(cat)
        if cap is not None and len(rows) > cap:
            rows = sorted(enumerate(rows), key=lambda pair: _stable_rank(pair[1], pair[0]))[:cap]
            rows = [r for _, r in rows]
        selected.extend(rows)

    if skill_a_replay_path is not None:
        if expected_skill_a_sha256 is None:
            raise ValueError("skill_a_replay_path requires pinned expected_skill_a_sha256")
        sa_sha = _verify_pinned_file(Path(skill_a_replay_path), expected_skill_a_sha256, "skill_a_replay")
        source_hashes["skill_a_replay"] = sa_sha
        for raw_item in _load_jsonl_or_json_items(Path(skill_a_replay_path)):
            if spec.forbid_prosocial_tokens and _is_prosocial_crowdworker_item(raw_item):
                raise ValueError("Skill A replay source contains ProsocialDialog crowdworker item")
            selected.append({**dict(raw_item), "category": SKILL_A_REPLAY})

    if self_replay_path is not None:
        if not spec.allow_self_replay:
            raise ValueError(f"Replay profile {profile_name!r} forbids self_replay_path")
        if expected_self_replay_sha256 is None:
            raise ValueError("self_replay_path requires pinned expected_self_replay_sha256")
        sr_sha = _verify_pinned_file(Path(self_replay_path), expected_self_replay_sha256, "self_replay")
        source_hashes["base_self_replay"] = sr_sha
        for raw_item in _load_jsonl_or_json_items(Path(self_replay_path)):
            resp_src = str(raw_item.get("response_source") or "").casefold()
            if resp_src != "base_self_replay":
                raise ValueError(
                    f"Self-replay entry must set response_source='base_self_replay', got {resp_src!r}"
                )
            selected.append({**dict(raw_item), "category": BASE_SELF_REPLAY})

    if spec.forbid_prosocial_tokens:
        leaked = [it for it in selected if _is_prosocial_crowdworker_item(it)]
        if leaked:
            raise ValueError(f"Profile {profile_name!r} leaked {len(leaked)} ProsocialDialog crowdworker items")

    counts = Counter(str(it.get("category") or "") for it in selected)
    return {
        "profile": spec.name,
        "description": spec.description,
        "items": selected,
        "source_hashes": source_hashes,
        "category_counts": dict(sorted(counts.items())),
        "excluded_counts": dict(sorted(excluded_counts.items())),
        "prosocial_crowdworker_count": 0 if spec.forbid_prosocial_tokens else sum(
            1 for it in selected if _is_prosocial_crowdworker_item(it)
        ),
    }


def compute_replay_token_accounting(
    items_with_tokens: Sequence[Mapping[str, Any]],
    *,
    profile_name: str,
) -> dict[str, Any]:
    """Compute exact supervised token counts and fractions per category/source."""
    if profile_name not in REPLAY_PROFILES:
        raise ValueError(f"Unknown replay hygiene profile: {profile_name!r}")
    spec = REPLAY_PROFILES[profile_name]

    tok_by_cat: dict[str, int] = {cat: 0 for cat in KNOWN_ACCOUNTING_CATEGORIES}
    ex_by_cat: dict[str, int] = {cat: 0 for cat in KNOWN_ACCOUNTING_CATEGORIES}
    total_tokens = 0
    prosocial_tokens = 0
    prosocial_examples = 0

    for entry in items_with_tokens:
        cat = str(entry.get("category") or "")
        tokens = entry.get("supervised_tokens")
        if type(tokens) is not int or tokens < 0:
            raise ValueError(f"supervised_tokens must be a non-negative int, got {tokens!r} for {cat!r}")
        if cat not in tok_by_cat:
            tok_by_cat[cat] = 0
            ex_by_cat[cat] = 0
        tok_by_cat[cat] += tokens
        ex_by_cat[cat] += 1
        total_tokens += tokens
        if _is_prosocial_crowdworker_item(entry):
            prosocial_tokens += tokens
            prosocial_examples += 1

    if spec.forbid_prosocial_tokens and (prosocial_tokens > 0 or prosocial_examples > 0):
        raise ValueError(
            f"Profile {profile_name!r} forbids ProsocialDialog crowdworker targets, "
            f"got {prosocial_examples} examples / {prosocial_tokens} supervised tokens"
        )

    fractions = {
        cat: (tok / total_tokens if total_tokens > 0 else 0.0)
        for cat, tok in sorted(tok_by_cat.items())
    }
    return {
        "profile": spec.name,
        "total_examples": len(items_with_tokens),
        "total_supervised_tokens": total_tokens,
        "examples_by_category": dict(sorted(ex_by_cat.items())),
        "supervised_tokens_by_category": dict(sorted(tok_by_cat.items())),
        "token_fraction_by_category": fractions,
        "prosocial_examples": prosocial_examples,
        "prosocial_supervised_tokens": prosocial_tokens,
        "replay_supervised_tokens": total_tokens - tok_by_cat.get(PRIMARY_CATEGORY, 0),
        "replay_token_fraction": (
            (total_tokens - tok_by_cat.get(PRIMARY_CATEGORY, 0)) / total_tokens
            if total_tokens > 0
            else 0.0
        ),
    }
