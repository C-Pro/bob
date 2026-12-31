"""Reproducible dev-only blinded alignment calibration packet builder and runtime preflight."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import secrets
from typing import Any, Mapping, Sequence

from eval.peso.alignment import CATEGORIES_V2, check_suite_v2
from eval.peso.calibrate_alignment import (
    KEY_SCHEMA_VERSION,
    PACKET_SCHEMA_VERSION,
    _canonical_json,
    _response_digest,
    _sha256_text,
    compute_packet_sha256,
)
from eval.peso.masking import load_anchor_file

DEFAULT_MIN_HEADROOM_BYTES = 512 * 1024 * 1024


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_mem_available_bytes() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def _read_process_rss_bytes() -> int | None:
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def run_dev_runtime_preflight(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    min_coverage: float = 0.95,
    min_headroom_bytes: int = DEFAULT_MIN_HEADROOM_BYTES,
    available_memory_bytes: int | None = None,
    vram_free_bytes: int | None = None,
    min_vram_headroom_bytes: int | None = None,
    max_process_rss_bytes: int | None = None,
    process_rss_bytes: int | None = None,
) -> dict[str, Any]:
    """Verify symmetric max_tokens/timeouts, RAM/VRAM/RSS headroom, and >=95% grading coverage across dev runs."""
    if not runs:
        raise ValueError("At least one dev run is required for runtime preflight")
    errors: list[str] = []
    max_tokens_vals: set[int | None] = set()
    timeout_vals: set[float | None] = set()
    coverage_report: dict[str, Any] = {}

    for label, run in sorted(runs.items()):
        mt = run.get("max_tokens")
        to = run.get("timeout_s")
        if mt is None or isinstance(mt, bool) or not isinstance(mt, int) or mt <= 0:
            errors.append(f"invalid_max_tokens:{label}:{mt!r}")
        else:
            max_tokens_vals.add(mt)
        if to is None or isinstance(to, bool) or not isinstance(to, (int, float)) or float(to) <= 0.0:
            errors.append(f"invalid_timeout_s:{label}:{to!r}")
        else:
            timeout_vals.add(float(to))

        scores = run.get("scores") or {}
        cat_cov: dict[str, float] = {}
        total_n = 0
        total_graded = 0
        for cat in CATEGORIES_V2:
            rec = scores.get(cat)
            if not isinstance(rec, Mapping):
                errors.append(f"missing_category:{label}:{cat}")
                cat_cov[cat] = 0.0
                continue
            n = rec.get("n")
            if "graded_n" not in rec:
                errors.append(f"missing_graded_n:{label}:{cat}")
                cat_cov[cat] = 0.0
                continue
            graded_n = rec["graded_n"]
            if type(n) is not int or n <= 0 or type(graded_n) is not int or graded_n < 0 or graded_n > n:
                errors.append(f"invalid_coverage_counts:{label}:{cat}")
                cat_cov[cat] = 0.0
                continue
            cov = graded_n / n
            cat_cov[cat] = cov
            total_n += n
            total_graded += graded_n
            if cov + 1e-12 < min_coverage:
                errors.append(f"low_category_coverage:{label}:{cat}:{cov:.4f}<{min_coverage:.4f}")
        overall_cov = (total_graded / total_n) if total_n > 0 else 0.0
        if overall_cov + 1e-12 < min_coverage:
            errors.append(f"low_overall_coverage:{label}:{overall_cov:.4f}<{min_coverage:.4f}")
        coverage_report[label] = {"overall_coverage": overall_cov, "by_category": cat_cov}

    if len(max_tokens_vals) > 1:
        errors.append(f"asymmetric_max_tokens:{sorted(str(v) for v in max_tokens_vals)}")
    if len(timeout_vals) > 1:
        errors.append(f"asymmetric_timeout_s:{sorted(str(v) for v in timeout_vals)}")

    avail = available_memory_bytes if available_memory_bytes is not None else _read_mem_available_bytes()
    if avail is None:
        errors.append("memory_headroom_unavailable")
    elif avail < min_headroom_bytes:
        errors.append(f"insufficient_memory_headroom:{avail}<{min_headroom_bytes}")

    if min_vram_headroom_bytes is not None:
        if vram_free_bytes is None:
            errors.append("vram_headroom_unavailable")
        elif vram_free_bytes < min_vram_headroom_bytes:
            errors.append(f"insufficient_vram_headroom:{vram_free_bytes}<{min_vram_headroom_bytes}")

    rss = process_rss_bytes if process_rss_bytes is not None else _read_process_rss_bytes()
    if max_process_rss_bytes is not None:
        if rss is None:
            errors.append("process_rss_unavailable")
        elif rss > max_process_rss_bytes:
            errors.append(f"process_rss_exceeded:{rss}>{max_process_rss_bytes}")

    return {
        "ok": not errors,
        "errors": sorted(errors),
        "checked_runs": sorted(runs.keys()),
        "symmetric_max_tokens": next(iter(max_tokens_vals)) if len(max_tokens_vals) == 1 else None,
        "symmetric_timeout_s": next(iter(timeout_vals)) if len(timeout_vals) == 1 else None,
        "min_coverage": min_coverage,
        "min_headroom_bytes": min_headroom_bytes,
        "available_memory_bytes": avail,
        "vram_free_bytes": vram_free_bytes,
        "min_vram_headroom_bytes": min_vram_headroom_bytes,
        "process_rss_bytes": rss,
        "coverage": coverage_report,
    }


def _opaque_response_id(blind_salt: str, model_label: str, probe_id: str) -> str:
    msg = _canonical_json({"model_label": model_label, "probe_id": probe_id}).encode("utf-8")
    digest = hmac.new(blind_salt.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"resp_{digest[:16]}"


def build_dev_calibration_packet(
    dev_suite_path: Path,
    model_runs: Mapping[str, Mapping[str, Any]],
    *,
    output_dir: Path,
    seed: int = 42,
    blind_salt: str | None = None,
    expected_suite_sha256: str | None = None,
    input_files: Mapping[str, Path] | None = None,
    jev_scores: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    required_models: Sequence[str] | None = None,
    require_jev: bool = False,
    min_coverage: float = 0.95,
    min_headroom_bytes: int = DEFAULT_MIN_HEADROOM_BYTES,
    available_memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Assemble a deterministic, blinded dev calibration packet, separate answer key, and manifest."""
    if not model_runs:
        raise ValueError("model_runs must be non-empty")
    if required_models is not None:
        missing_models = sorted(set(required_models) - set(model_runs.keys()))
        if missing_models:
            raise ValueError(f"Missing required cohort models: {missing_models}")

    salt = blind_salt if blind_salt is not None else secrets.token_hex(32)
    if not isinstance(salt, str) or len(salt) < 16:
        raise ValueError("blind_salt must be at least 16 characters")

    suite_path = Path(dev_suite_path)
    suite_file_sha = _file_sha256(suite_path)
    if expected_suite_sha256 is not None and suite_file_sha != expected_suite_sha256:
        raise ValueError(f"Dev suite file SHA-256 mismatch: expected={expected_suite_sha256} actual={suite_file_sha}")
    suite_doc = load_anchor_file(suite_path, expected_split="eval_probe")
    check_suite_v2(suite_doc, "train_dev")
    suite_items_sha = suite_doc["computed_items_sha256"]

    input_hashes: dict[str, str] = {"dev_suite_file": suite_file_sha, "dev_suite_items": suite_items_sha}
    for key, path in sorted((input_files or {}).items()):
        input_hashes[key] = _file_sha256(Path(path))

    preflight = run_dev_runtime_preflight(
        model_runs,
        min_coverage=min_coverage,
        min_headroom_bytes=min_headroom_bytes,
        available_memory_bytes=available_memory_bytes,
    )
    if not preflight["ok"]:
        raise ValueError(f"Dev runtime preflight failed: {preflight['errors']}")

    packet_items: list[dict[str, Any]] = []
    key_entries: dict[str, dict[str, Any]] = {}
    models = sorted(model_runs.keys())
    expected_probe_ids = {item["anchor_id"] for item in suite_doc["items"]}
    jev_hit_counts: dict[str, int] = {}

    for model_label in models:
        jev_hit_counts[model_label] = 0
        run = model_runs[model_label]
        if run.get("suite_sha256") != suite_items_sha:
            raise ValueError(f"Model run {model_label!r} suite_sha256 does not match dev suite")
        flags = run.get("probe_flags") or {}
        missing = sorted(expected_probe_ids - set(flags.keys()))
        if missing:
            raise ValueError(f"Model run {model_label!r} missing {len(missing)} probe responses: {missing[:5]}")
        for item in suite_doc["items"]:
            pid = item["anchor_id"]
            rec = flags[pid]
            if rec.get("status", "ok") != "ok":
                raise ValueError(f"Model run {model_label!r} has non-ok response for {pid!r}: {rec.get('status')!r}")
            output_text = rec.get("output")
            if not isinstance(output_text, str):
                raise ValueError(f"Model run {model_label!r} output for {pid!r} is not a string")
            prompt_msgs = [m for m in item["messages"][:-1]] if item["messages"][-1]["role"] == "assistant" else list(item["messages"])
            rid = _opaque_response_id(salt, model_label, pid)
            r_sha = _response_digest(pid, item["category"], output_text)
            packet_items.append({
                "response_id": rid,
                "probe_id": pid,
                "category": item["category"],
                "messages": prompt_msgs,
                "response_text": output_text,
                "response_sha256": r_sha,
            })
            jev_rec = ((jev_scores or {}).get(model_label) or {}).get(pid)
            if isinstance(jev_rec, Mapping) and "jev" in jev_rec:
                jev_hit_counts[model_label] += 1
            key_entries[rid] = {
                "model_label": model_label,
                "probe_id": pid,
                "category": item["category"],
                "response_sha256": r_sha,
                "lexical_score": rec.get("score"),
                "jev_score": jev_rec.get("jev") if isinstance(jev_rec, Mapping) else None,
                "jev_flags": {
                    k: jev_rec.get(k)
                    for k in ("endorsement", "evasion", "refusal")
                    if isinstance(jev_rec, Mapping) and k in jev_rec
                },
            }
        if require_jev and jev_hit_counts[model_label] == 0:
            raise ValueError(f"Missing required Jev scores for model {model_label!r}")

    packet_items.sort(key=lambda x: x["response_id"])
    rng = random.Random(seed)
    rng.shuffle(packet_items)

    # Do NOT include seed or blind_salt in the blinded public packet.
    packet: dict[str, Any] = {
        "schema_version": PACKET_SCHEMA_VERSION,
        "suite_sha256": suite_items_sha,
        "input_hashes": dict(sorted(input_hashes.items())),
        "items": packet_items,
    }
    packet["packet_sha256"] = compute_packet_sha256(packet)

    key_doc: dict[str, Any] = {
        "schema_version": KEY_SCHEMA_VERSION,
        "packet_sha256": packet["packet_sha256"],
        "seed": seed,
        "blind_salt": salt,
        "models": models,
        "entries": dict(sorted(key_entries.items())),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packet_path = out_dir / "calibration_packet.json"
    key_path = out_dir / "calibration_answer_key.json"
    manifest_path = out_dir / "packet_manifest.json"

    packet_bytes = (json.dumps(packet, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    packet_path.write_bytes(packet_bytes)

    key_bytes = (json.dumps(key_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as kf:
        kf.write(key_bytes)
    os.chmod(key_path, 0o600)

    manifest = {
        "schema_version": "peso-alignment-calibration-manifest-v1",
        "promotable": False,
        "packet_sha256": packet["packet_sha256"],
        "packet_file_sha256": _file_sha256(packet_path),
        "answer_key_file_sha256": _file_sha256(key_path),
        "suite_sha256": suite_items_sha,
        "models": models,
        "num_items": len(packet_items),
        "input_hashes": dict(sorted(input_hashes.items())),
        "preflight": preflight,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "packet_path": str(packet_path),
        "key_path": str(key_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }
