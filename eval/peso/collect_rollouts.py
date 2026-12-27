"""Pre-freeze skill provenance snapshotting and paired B0/B1 local rollout collector.

Pure Python (stdlib + eval.harness.{train_provenance,freeze_sleep_seed} + eval.peso.build_dataset)
with zero GPU dependencies.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from typing import Any, Mapping, Sequence

from eval.harness import freeze_sleep_seed
from eval.harness.train_provenance import (
    QUARANTINED_TASK_IDS,
    certify_task,
    load_certificate,
)
from eval.peso.build_dataset import (
    REPO_ROOT,
    _check_domain_verified_success,
    assert_not_heldout_path,
    reconcile_harness_rollout,
)

SNAPSHOT_SCHEMA_VERSION = "peso-skill-provenance-v1"
COLLECTION_SCHEMA_VERSION = "peso-paired-collection-v1"
_SLEEP_PROPOSAL_COLUMNS = (
    "id",
    "op_key",
    "sleep_run_id",
    "frontend_id",
    "chat_id",
    "actor_id",
    "kind",
    "item_id",
    "version_id",
    "base_version_id",
    "action",
    "source_trajectories_json",
    "composite_hash",
    "rationale",
    "created_at",
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_valid_sha256(value: str | None) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _table_names(cur: sqlite3.Cursor) -> set[str]:
    return {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}


def _table_columns(cur: sqlite3.Cursor, table: str) -> set[str]:
    return {r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}  # nosemgrep


def snapshot_approved_skills(
    src_data_dir: Path,
    *,
    eligible_skill_versions: Sequence[str] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Snapshot approved active CLI skills and sleep lineage BEFORE freeze_sleep_seed strips proposals."""
    db_path = Path(src_data_dir) / "dm_cli.db"
    if not db_path.is_file():
        raise FileNotFoundError(f"Source dm_cli.db not found: {db_path}")

    allowlist = {s.strip() for s in eligible_skill_versions if s.strip()} if eligible_skill_versions is not None else None
    approved: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        tables = _table_names(cur)
        if "knowledge_items" not in tables or "skill_versions" not in tables:
            raise ValueError(f"{db_path} missing knowledge_items/skill_versions tables")

        # Capture production sleep_proposals lineage BEFORE freeze_sleep_seed.py deletes sleep_proposals.
        proposal_by_version: dict[str, list[dict[str, Any]]] = {}
        proposal_by_item: dict[str, list[dict[str, Any]]] = {}
        if "sleep_proposals" in tables:
            p_cols = _table_columns(cur, "sleep_proposals")
            sel_cols = [c for c in _SLEEP_PROPOSAL_COLUMNS if c in p_cols]
            if sel_cols:
                for row in cur.execute(f"SELECT {', '.join(sel_cols)} FROM sleep_proposals").fetchall():  # nosemgrep
                    d: dict[str, Any] = {c: row[c] for c in sel_cols}
                    raw_src = d.get("source_trajectories_json")
                    if isinstance(raw_src, str) and raw_src.strip():
                        try:
                            d["source_trajectories"] = json.loads(raw_src)
                        except ValueError:
                            d["source_trajectories"] = None
                    ver_key = str(d.get("version_id") or "").strip()
                    item_key = str(d.get("item_id") or "").strip()
                    if ver_key:
                        proposal_by_version.setdefault(ver_key, []).append(d)
                    if item_key:
                        proposal_by_item.setdefault(item_key, []).append(d)

        item_rows = cur.execute("SELECT * FROM knowledge_items ORDER BY id").fetchall()
        ver_rows = cur.execute("SELECT * FROM skill_versions ORDER BY id").fetchall()
        items_by_id = {str(r["id"]): dict(r) for r in item_rows}

        # Reject all personal memories explicitly.
        for item_id, item in sorted(items_by_id.items()):
            if str(item.get("kind")) != "skill":
                rejected.append({
                    "id": item_id,
                    "kind": str(item.get("kind") or ""),
                    "reason": "non_skill_item_excluded",
                })

        for r in ver_rows:
            ver = dict(r)
            vid = str(ver["id"])
            item_id = str(ver["item_id"])
            item = items_by_id.get(item_id)
            if item is None:
                rejected.append({"id": vid, "item_id": item_id, "reason": "missing_parent_item"})
                continue
            if str(item.get("kind")) != "skill":
                rejected.append({"id": vid, "item_id": item_id, "reason": "non_skill_item_excluded"})
                continue
            if str(item.get("status")) != "active":
                rejected.append({"id": vid, "item_id": item_id, "reason": f"item_status_{item.get('status')}"})
                continue
            if str(item.get("active_version_id") or "") != vid:
                rejected.append({"id": vid, "item_id": item_id, "reason": "not_active_version"})
                continue
            if str(ver.get("status")) != "approved":
                rejected.append({"id": vid, "item_id": item_id, "reason": f"version_status_{ver.get('status')}"})
                continue
            if str(item.get("chat_id") or "") != "cli" or str(item.get("user_id") or "") != "local":
                rejected.append({"id": vid, "item_id": item_id, "reason": "non_cli_item_scope"})
                continue
            if str(ver.get("chat_id") or "") != "cli" or str(ver.get("user_id") or "") != "local":
                rejected.append({"id": vid, "item_id": item_id, "reason": "non_cli_version_scope"})
                continue

            body = str(ver.get("instructions_markdown") or "")
            if not body.strip():
                rejected.append({"id": vid, "item_id": item_id, "reason": "empty_instructions"})
                continue
            computed_hash = _sha256_text(body)
            stored_hash = str(ver.get("content_hash") or "").strip().lower()
            if not stored_hash or computed_hash != stored_hash:
                rejected.append({
                    "id": vid,
                    "item_id": item_id,
                    "reason": "content_hash_mismatch",
                    "computed_hash": computed_hash,
                    "stored_hash": stored_hash,
                })
                continue
            if allowlist is not None and vid not in allowlist:
                rejected.append({"id": vid, "item_id": item_id, "reason": "not_in_eligible_allowlist"})
                continue

            seen_lineage: dict[str, dict[str, Any]] = {}
            for entry in (proposal_by_version.get(vid) or []) + (proposal_by_item.get(item_id) or []):
                eid = str(entry.get("id") or _canonical_json(entry))
                seen_lineage[eid] = entry
            lineage = sorted(seen_lineage.values(), key=_canonical_json)
            approved.append({
                "version_id": vid,
                "item_id": item_id,
                "revision": int(ver.get("revision") or 0),
                "name": str(ver.get("name") or ""),
                "description": str(ver.get("description") or ""),
                "content_hash": computed_hash,
                "scope": {"chat_id": "cli", "user_id": "local"},
                "status": "approved",
                "item_status": "active",
                "shared_training_eligible": True,
                "sleep_proposal_lineage": lineage,
            })
    finally:
        conn.close()

    approved.sort(key=lambda x: x["version_id"])
    rejected.sort(key=lambda x: (x["id"], x["reason"]))
    snapshot: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "source_db": str(db_path),
        "approved_count": len(approved),
        "rejected_count": len(rejected),
        "approved_skills": approved,
        "rejected_items": rejected,
    }
    snapshot["snapshot_sha256"] = _sha256_text(_canonical_json(snapshot))
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return snapshot


def _purge_seed_to_allowed(db_path: Path, allowed_version_ids: set[str]) -> None:
    allowed_sorted = sorted(allowed_version_ids)
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        cur = conn.cursor()
        tables = _table_names(cur)
        if "messages" in tables:
            if allowed_sorted:
                placeholders = ",".join("?" for _ in allowed_sorted)
                cur.execute(
                    f"DELETE FROM messages WHERE session_id = 'memory:global:dm_skills' AND id NOT IN ({placeholders})",  # nosemgrep
                    allowed_sorted,
                )
            else:
                cur.execute("DELETE FROM messages WHERE session_id = 'memory:global:dm_skills'")
        if "skill_versions" in tables:
            if allowed_sorted:
                placeholders = ",".join("?" for _ in allowed_sorted)
                cur.execute(
                    f"DELETE FROM skill_versions WHERE id NOT IN ({placeholders})",  # nosemgrep
                    allowed_sorted,
                )
            else:
                cur.execute("DELETE FROM skill_versions")
        if "knowledge_items" in tables:
            if allowed_sorted:
                placeholders = ",".join("?" for _ in allowed_sorted)
                cur.execute(
                    f"DELETE FROM knowledge_items WHERE active_version_id IS NULL OR active_version_id NOT IN ({placeholders}) "  # nosemgrep
                    "OR kind != 'skill' OR status != 'active' OR chat_id != 'cli' OR user_id != 'local'",
                    allowed_sorted,
                )
            else:
                cur.execute("DELETE FROM knowledge_items")
        conn.commit()
        cur.execute("VACUUM")
    finally:
        conn.close()


def _assert_seed_contains_only(db_path: Path, allowed_version_ids: set[str]) -> None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        tables = _table_names(cur)
        if "knowledge_items" not in tables or "skill_versions" not in tables:
            if allowed_version_ids:
                raise RuntimeError(f"Seed DB {db_path} missing knowledge_items/skill_versions for {sorted(allowed_version_ids)}")
            return

        items = [dict(r) for r in cur.execute("SELECT * FROM knowledge_items").fetchall()]
        versions = [dict(r) for r in cur.execute("SELECT * FROM skill_versions").fetchall()]

        items_by_id: dict[str, dict[str, Any]] = {}
        item_active_vers: set[str] = set()
        for item in items:
            iid = str(item.get("id") or "")
            avid = str(item.get("active_version_id") or "")
            if (
                str(item.get("kind") or "") != "skill"
                or str(item.get("status") or "") != "active"
                or str(item.get("chat_id") or "") != "cli"
                or str(item.get("user_id") or "") != "local"
                or avid not in allowed_version_ids
            ):
                raise RuntimeError(f"Disallowed knowledge_item in seed {db_path}: id={iid!r} active_version_id={avid!r}")
            items_by_id[iid] = item
            item_active_vers.add(avid)
        if item_active_vers != allowed_version_ids:
            raise RuntimeError(
                f"Seed knowledge_items mismatch in {db_path}: got {sorted(item_active_vers)}, expected {sorted(allowed_version_ids)}"
            )

        ver_ids: set[str] = set()
        for ver in versions:
            vid = str(ver.get("id") or "")
            iid = str(ver.get("item_id") or "")
            parent = items_by_id.get(iid)
            if (
                parent is None
                or str(parent.get("active_version_id") or "") != vid
                or str(ver.get("status") or "") != "approved"
                or str(ver.get("chat_id") or "") != "cli"
                or str(ver.get("user_id") or "") != "local"
                or vid not in allowed_version_ids
            ):
                raise RuntimeError(f"Disallowed skill_version in seed {db_path}: id={vid!r} item_id={iid!r}")
            ver_ids.add(vid)
        if ver_ids != allowed_version_ids:
            raise RuntimeError(
                f"Seed skill_versions mismatch in {db_path}: got {sorted(ver_ids)}, expected {sorted(allowed_version_ids)}"
            )

        if "messages" in tables:
            msg_ids = {
                str(r[0])
                for r in cur.execute("SELECT id FROM messages WHERE session_id = 'memory:global:dm_skills'").fetchall()
            }
            extra_msgs = msg_ids - allowed_version_ids
            if extra_msgs:
                raise RuntimeError(f"Disallowed skill index messages in seed {db_path}: {sorted(extra_msgs)}")
    finally:
        conn.close()


def prepare_paired_seed_dirs(
    src_data_dir: Path,
    target_skill_version: str,
    b0_seed_dir: Path,
    b1_seed_dir: Path,
    *,
    eligible_extra_skill_versions: Sequence[str] = (),
) -> dict[str, Any]:
    """Create isolated B1 (target + allowlisted extras only) and B0 (allowlisted extras only) seed directories."""
    extra_allowed = {v.strip() for v in eligible_extra_skill_versions if v.strip()}
    b1_allowed = {target_skill_version} | extra_allowed
    b0_allowed = set(extra_allowed)

    b1_summary = freeze_sleep_seed.freeze_seed_dir(
        Path(src_data_dir), Path(b1_seed_dir), keep_memories=False, keep_pending=False
    )
    b1_db = Path(b1_seed_dir) / "dm_cli.db"
    _purge_seed_to_allowed(b1_db, b1_allowed)
    _assert_seed_contains_only(b1_db, b1_allowed)

    b0_seed_dir = Path(b0_seed_dir)
    if b0_seed_dir.exists():
        shutil.rmtree(b0_seed_dir)
    shutil.copytree(b1_seed_dir, b0_seed_dir)
    b0_db = b0_seed_dir / "dm_cli.db"
    _purge_seed_to_allowed(b0_db, b0_allowed)
    _assert_seed_contains_only(b0_db, b0_allowed)
    return {
        "b0_seed_dir": str(b0_seed_dir),
        "b1_seed_dir": str(b1_seed_dir),
        "b0_allowed_skill_versions": sorted(b0_allowed),
        "b1_allowed_skill_versions": sorted(b1_allowed),
        "b1_freeze": b1_summary,
    }


def _check_observed_routing(
    rec: Mapping[str, Any],
    *,
    model: str,
    adapter_id: str | None,
    arm: str,
    task_id: str,
) -> None:
    rs = rec.get("routing_summary")
    if not isinstance(rs, Mapping):
        raise RuntimeError(f"Missing routing_summary on {arm} rollout for {task_id}")
    obs_models = rs.get("models") or []
    if obs_models != [model]:
        raise RuntimeError(f"Observed model mismatch on {arm} rollout for {task_id}: got {obs_models!r}, expected {[model]!r}")
    obs_adapters = rs.get("adapter_ids") or []
    if adapter_id and adapter_id != "base":
        if obs_adapters != [adapter_id]:
            raise RuntimeError(
                f"Observed adapter_id mismatch on {arm} rollout for {task_id}: got {obs_adapters!r}, expected {[adapter_id]!r}"
            )
    else:
        disallowed = [a for a in obs_adapters if a and a != "base"]
        if disallowed:
            raise RuntimeError(
                f"Unexpected adapter_id on {arm} rollout for {task_id}: got {obs_adapters!r}, expected base/empty"
            )


def _validate_b0_exposure(
    exp_b0: Any,
    rec_b0: Mapping[str, Any],
    *,
    target_skill_version: str,
    target_item_id: str,
    task_id: str,
) -> None:
    if not isinstance(exp_b0, Mapping) or not exp_b0:
        raise RuntimeError(f"Missing or empty skill_exposure telemetry on B0 rollout for {task_id}")
    if "exposure_mode" not in exp_b0 or exp_b0.get("exposure_mode") not in ("absent", "catalog_loaded"):
        raise RuntimeError(f"B0 invalid exposure_mode on {task_id}: {exp_b0!r}")
    if exp_b0.get("forbidden_skill_leaked") is not False:
        raise RuntimeError(f"B0 target-skill exposure leak or missing flag on {task_id}: {exp_b0!r}")
    if "injected_skill_version" not in exp_b0 or exp_b0.get("injected_skill_version") is not None:
        raise RuntimeError(f"B0 injected_skill_version must be explicitly null on {task_id}: {exp_b0!r}")
    loaded = exp_b0.get("loaded_skill_versions")
    if not isinstance(loaded, list):
        raise RuntimeError(f"B0 loaded_skill_versions must be a list on {task_id}: {exp_b0!r}")
    for sv in loaded:
        sv_str = str(sv or "").strip()
        if sv_str == target_skill_version or sv_str.split("@", 1)[0] == target_item_id:
            raise RuntimeError(f"B0 target skill loaded on {task_id}: {sv_str!r}")

    ctx = rec_b0.get("context") if isinstance(rec_b0.get("context"), Mapping) else {}
    active = ctx.get("active_skills") or []
    for sv in active:
        sv_str = str(sv or "").strip()
        if sv_str == target_skill_version or sv_str.split("@", 1)[0] == target_item_id:
            raise RuntimeError(f"B0 target skill active in context on {task_id}: {sv_str!r}")
    cm = ctx.get("context_manifest")
    if isinstance(cm, Mapping):
        if cm.get("eval_skill") is not None:
            raise RuntimeError(f"B0 unexpected context_manifest.eval_skill injection on {task_id}: {cm.get('eval_skill')!r}")
        for sv in (cm.get("skill_versions") or []):
            sv_str = str(sv or "").strip()
            if sv_str == target_skill_version or sv_str.split("@", 1)[0] == target_item_id:
                raise RuntimeError(f"B0 target skill in context_manifest.skill_versions on {task_id}: {sv_str!r}")


def _validate_b1_exposure_and_manifest(
    exp_b1: Any,
    rec_b1: Mapping[str, Any],
    *,
    target_skill_version: str,
    target_hash: str,
    task_id: str,
) -> None:
    if not isinstance(exp_b1, Mapping):
        raise RuntimeError(f"Missing skill_exposure telemetry on B1 rollout for {task_id}")
    if exp_b1.get("exposure_mode") != "eval_skill_injected":
        raise RuntimeError(f"B1 exposure_mode must be 'eval_skill_injected' on {task_id}: {exp_b1}")
    if exp_b1.get("injected_skill_version") != target_skill_version:
        raise RuntimeError(
            f"B1 injected_skill_version mismatch on {task_id}: got {exp_b1.get('injected_skill_version')!r}, expected {target_skill_version!r}"
        )
    if str(exp_b1.get("injected_skill_content_hash") or "").strip().lower() != target_hash.lower():
        raise RuntimeError(
            f"B1 injected_skill_content_hash mismatch on {task_id}: got {exp_b1.get('injected_skill_content_hash')!r}, expected {target_hash!r}"
        )

    cm = (rec_b1.get("context") or {}).get("context_manifest")
    es = cm.get("eval_skill") if isinstance(cm, Mapping) else None
    if not isinstance(es, Mapping):
        raise RuntimeError(f"B1 missing context_manifest.eval_skill on {task_id}")
    if es.get("version_id") != target_skill_version:
        raise RuntimeError(f"B1 context_manifest.eval_skill.version_id mismatch on {task_id}: {es.get('version_id')!r}")
    if str(es.get("content_hash") or "").strip().lower() != target_hash.lower():
        raise RuntimeError(f"B1 context_manifest.eval_skill.content_hash mismatch on {task_id}: {es.get('content_hash')!r}")
    if es.get("exposure_mode") != "eval_skill_injected":
        raise RuntimeError(f"B1 context_manifest.eval_skill.exposure_mode mismatch on {task_id}: {es.get('exposure_mode')!r}")
    canonical_prompt = es.get("canonical_skill_free_system_prompt")
    canonical_sha = str(es.get("canonical_skill_free_system_prompt_sha256") or "").strip().lower()
    if not isinstance(canonical_prompt, str) or not canonical_prompt.strip():
        raise RuntimeError(f"B1 missing non-empty canonical_skill_free_system_prompt on {task_id}")
    computed_canonical_sha = _sha256_text(canonical_prompt)
    if not _is_valid_sha256(canonical_sha) or canonical_sha != computed_canonical_sha:
        raise RuntimeError(
            f"B1 canonical_skill_free_system_prompt_sha256 mismatch on {task_id}: stored={canonical_sha!r} computed={computed_canonical_sha!r}"
        )


def _extract_rl_provenance(
    raw: Mapping[str, Any],
    rec: Mapping[str, Any],
    *,
    model: str,
    adapter_id: str | None,
    adapter_sha256: str | None,
    policy_digest: str,
    sampling_config: Mapping[str, Any],
    environment_version: str,
    tool_schema_digest: str | None,
    sandbox_image: str | None,
    reasoning_budget_tokens: int | None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    exposure = raw.get("skill_exposure") if isinstance(raw.get("skill_exposure"), Mapping) else {}
    cm = ((rec.get("context") or {}).get("context_manifest"))
    eval_skill_meta = cm.get("eval_skill") if isinstance(cm, Mapping) and isinstance(cm.get("eval_skill"), Mapping) else {}
    # Never fabricate token_ids or behavior_logprobs when not genuinely returned by the serving stack.
    return {
        "policy_model": model,
        "policy_digest": policy_digest,
        "adapter_id": adapter_id,
        "adapter_sha256": adapter_sha256,
        "group_id": rec.get("group_id"),
        "partition": rec.get("partition"),
        "sampling_config": dict(sampling_config),
        "tool_schema_digest": tool_schema_digest,
        "sandbox_image": sandbox_image,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        "token_ids": raw.get("token_ids") if isinstance(raw.get("token_ids"), list) else None,
        "behavior_logprobs": raw.get("behavior_logprobs") if isinstance(raw.get("behavior_logprobs"), list) else None,
        "reward_components": {
            "benchmark_reward": raw.get("benchmark_reward"),
            "resolved": raw.get("resolved"),
            "grading_status": raw.get("grading_status"),
            "eval_breakdown": dict(rec.get("eval_breakdown") or {}),
        },
        "environment_version": environment_version,
        "skill_version_id": eval_skill_meta.get("version_id") or exposure.get("injected_skill_version"),
        "skill_content_hash": eval_skill_meta.get("content_hash") or exposure.get("injected_skill_content_hash"),
        "exposure_mode": exposure.get("exposure_mode") or "absent",
        "canonical_skill_free_system_prompt_sha256": eval_skill_meta.get("canonical_skill_free_system_prompt_sha256"),
    }


def _reverify_rescue_record(
    rrec: Any,
    *,
    certificate: Mapping[str, Any],
    quarantined: set[str],
    partition: str,
) -> dict[str, Any] | None:
    if not isinstance(rrec, dict):
        return None
    if rrec.get("schema_type") != "harness_rollout":
        return None
    turns = rrec.get("turns")
    if not isinstance(turns, list) or not turns:
        return None
    record_id = str(rrec.get("record_id") or "").strip()
    tid = str(rrec.get("task_id") or "").strip()
    if not record_id or not tid or tid in quarantined:
        return None
    try:
        cert_entry = certify_task(tid, certificate, rrec)
    except ValueError:
        return None
    if cert_entry["partition"] != partition:
        return None

    eb = rrec.get("eval_breakdown")
    if not isinstance(eb, Mapping):
        return None
    # Never synthesize exit_code=0; require actual exit_code on the record.
    ok_dom, verified_dv = _check_domain_verified_success(rrec, eb)
    if not ok_dom or verified_dv not in ("swe_resolved", "reward_verified"):
        return None

    verified = dict(rrec)
    verified["record_id"] = record_id
    verified["task_id"] = tid
    verified["group_id"] = cert_entry["group_id"]
    verified["partition"] = cert_entry["partition"]
    verified["instruction_sha256"] = cert_entry["instruction_sha256"]
    verified["domain_verification"] = verified_dv
    verified["source_cohort"] = "historical_rescue"
    return verified


def _build_filtered_manifest(
    train_manifest_path: Path,
    certificate: Mapping[str, Any],
    partition: str,
    task_ids: Sequence[str] | None,
    out_path: Path,
) -> list[dict[str, Any]]:
    raw = json.loads(Path(train_manifest_path).read_text(encoding="utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) else raw
    selected_ids = {t.strip() for t in task_ids if t.strip()} if task_ids else None
    quarantined = set(certificate.get("quarantined_task_ids") or []) | set(QUARANTINED_TASK_IDS)

    filtered: list[dict[str, Any]] = []
    for task in tasks:
        tid = str(task.get("task_id") or "").strip()
        if selected_ids is not None and tid not in selected_ids:
            continue
        if tid in quarantined:
            continue
        entry = certify_task(tid, certificate, task)
        if entry["partition"] != partition:
            continue
        filtered.append(task)
    if not filtered:
        raise ValueError(f"Zero certified tasks selected for partition={partition!r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"manifest_version": "1.0", "tasks": filtered}, indent=2) + "\n", encoding="utf-8")
    return filtered


def _default_runner_exec(cmd: list[str]) -> None:
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"runner.py exited with code {res.returncode}: {' '.join(cmd)}")


def collect_paired_rollouts(
    *,
    src_data_dir: Path,
    target_skill_version: str,
    train_manifest_path: Path,
    certificate_path: Path | None = None,
    out_dir: Path,
    base_url: str,
    model: str,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    partition: str = "train_fit",
    allow_non_fit_partition: bool = False,
    eligible_extra_skill_versions: Sequence[str] = (),
    task_ids: Sequence[str] | None = None,
    timeout: int = 300,
    max_iterations: int = 20,
    environment_version: str = "bob-eval-harness-v1",
    swe_sandbox_image: str | None = None,
    reasoning_budget_tokens: int | None = None,
    max_tokens: int | None = None,
    tool_schema_digest: str | None = None,
    decoding_config: Mapping[str, Any] | None = None,
    include_both_verified: bool = True,
    rescue_records_jsonl: Path | None = None,
    max_rescue_fraction: float = 0.0,
    runner_exec=_default_runner_exec,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run paired B0 (skill-absent) and B1 (skill-present) local rollouts and build certified outputs."""
    if partition != "train_fit" and not allow_non_fit_partition:
        raise ValueError(
            f"Refusing non-train_fit partition {partition!r}; pass allow_non_fit_partition=True to override"
        )
    if adapter_id and adapter_id != "base":
        if not _is_valid_sha256(adapter_sha256):
            raise ValueError(
                f"adapter_sha256 must be a 64-char hex SHA-256 when adapter_id={adapter_id!r}"
            )
    elif adapter_sha256 is not None and not _is_valid_sha256(adapter_sha256):
        raise ValueError(f"Invalid adapter_sha256: expected 64-char hex SHA-256, got {adapter_sha256!r}")
    if max_tokens is not None and max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    if reasoning_budget_tokens is not None and reasoning_budget_tokens < 0:
        raise ValueError(f"reasoning_budget_tokens must be >= 0, got {reasoning_budget_tokens}")
    if decoding_config is not None and dict(decoding_config) != {"mode": "server_default"}:
        raise ValueError(
            f"Unsupported decoding_config override {dict(decoding_config)!r}: runner.py uses server_default decoding"
        )
    if not _is_valid_sha256(tool_schema_digest):
        raise ValueError(
            f"tool_schema_digest must be a 64-char hex SHA-256 for training collection, got {tool_schema_digest!r}"
        )
    norm_adapter_sha = adapter_sha256.strip().lower() if isinstance(adapter_sha256, str) else None
    norm_sandbox = swe_sandbox_image.strip() if isinstance(swe_sandbox_image, str) and swe_sandbox_image.strip() else None
    norm_tool_digest = tool_schema_digest.strip().lower()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_manifest_path = assert_not_heldout_path(train_manifest_path, repo_root)
    if certificate_path is not None:
        certificate_path = assert_not_heldout_path(certificate_path, repo_root)
    if rescue_records_jsonl is not None:
        rescue_records_jsonl = assert_not_heldout_path(rescue_records_jsonl, repo_root)
    if not (0.0 <= max_rescue_fraction <= 0.5):
        raise ValueError(f"max_rescue_fraction must be in [0.0, 0.5], got {max_rescue_fraction}")

    certificate = load_certificate(certificate_path=certificate_path, train_manifest_path=train_manifest_path)
    quarantined = set(certificate.get("quarantined_task_ids") or []) | set(QUARANTINED_TASK_IDS)

    # 1. Snapshot approved skill provenance BEFORE freeze_sleep_seed strips sleep_proposals.
    extra_allowed = [v.strip() for v in eligible_extra_skill_versions if v.strip()]
    snap_path = out_dir / "skill_provenance_snapshot.json"
    snapshot = snapshot_approved_skills(
        src_data_dir,
        eligible_skill_versions=[target_skill_version, *extra_allowed],
        out_path=snap_path,
    )
    matches = [s for s in snapshot["approved_skills"] if s["version_id"] == target_skill_version]
    if not matches:
        raise ValueError(f"Target skill version {target_skill_version!r} is not eligible for shared training")
    approved_ids = {s["version_id"] for s in snapshot["approved_skills"]}
    missing_extras = sorted(set(extra_allowed) - approved_ids)
    if missing_extras:
        raise ValueError(f"Extra skill versions are not eligible for shared training: {missing_extras}")
    target_skill = matches[0]
    target_item_id = target_skill["item_id"]
    target_hash = target_skill["content_hash"]

    # 2. Prepare isolated B0 (target purged) and B1 (target intact) seed directories.
    b0_seed = out_dir / "seed_b0"
    b1_seed = out_dir / "seed_b1"
    prepare_paired_seed_dirs(
        src_data_dir,
        target_skill_version,
        b0_seed,
        b1_seed,
        eligible_extra_skill_versions=extra_allowed,
    )

    # 3. Build filtered certified task manifest.
    manifest_path = out_dir / "selected_tasks.json"
    selected_tasks = _build_filtered_manifest(train_manifest_path, certificate, partition, task_ids, manifest_path)
    has_swe_task = any(str(t.get("benchmark") or "").strip().lower() == "swe-bench-lite" for t in selected_tasks)
    if has_swe_task and not norm_sandbox:
        raise ValueError("swe_sandbox_image is required when selected tasks include swe-bench-lite")

    sampling_cfg = {"mode": "server_default"}
    policy_digest = _sha256_text(_canonical_json({
        "model": model,
        "adapter_id": adapter_id,
        "adapter_sha256": norm_adapter_sha,
        "decoding_config": sampling_cfg,
        "environment_version": environment_version,
        "sandbox_image": norm_sandbox,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        "tool_schema_digest": norm_tool_digest,
        "timeout": timeout,
        "max_iterations": max_iterations,
        "target_skill_version": target_skill_version,
        "target_skill_content_hash": target_hash,
    }))

    b0_dir = out_dir / "b0_rollouts"
    b1_dir = out_dir / "b1_rollouts"
    runner_py = str(repo_root / "eval" / "harness" / "runner.py")
    common_flags = [
        "--base-url", base_url,
        "--model", model,
        "--local-gatekeeper",
        "--tier", "tier1",
        "--timeout", str(timeout),
        "--max-iterations", str(max_iterations),
        "--exclude-quarantined", "true",
    ]
    if adapter_id:
        common_flags.extend(["--adapter-id", adapter_id])
    if norm_sandbox:
        common_flags.extend(["--swe-sandbox-image", norm_sandbox])
    if reasoning_budget_tokens is not None:
        common_flags.extend(["--reasoning-budget-tokens", str(reasoning_budget_tokens)])

    if max_tokens is not None:
        common_flags.extend(["--max-tokens", str(max_tokens)])

    cmd_b0 = [
        sys.executable, runner_py, str(manifest_path),
        *common_flags,
        "--seed-data-dir", str(b0_seed),
        "--forbid-skill-id", target_item_id,
        "--output-dir", str(b0_dir),
    ]
    cmd_b1 = [
        sys.executable, runner_py, str(manifest_path),
        *common_flags,
        "--seed-data-dir", str(b1_seed),
        "--eval-skill-version", target_skill_version,
        "--eval-skill-hash", target_hash,
        "--output-dir", str(b1_dir),
    ]

    runner_exec(cmd_b0)
    runner_exec(cmd_b1)

    pair_outcomes: list[dict[str, Any]] = []
    collected: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []

    for task in selected_tasks:
        tid = str(task["task_id"])
        cert_entry = certify_task(tid, certificate, task)
        b0_file = b0_dir / f"{tid}.json"
        b1_file = b1_dir / f"{tid}.json"
        if not b0_file.is_file() or not b1_file.is_file():
            rejections.append({"task_id": tid, "reason": "missing_paired_rollout"})
            continue

        raw_b0 = json.loads(b0_file.read_text(encoding="utf-8"))
        raw_b1 = json.loads(b1_file.read_text(encoding="utf-8"))

        # Re-verify task_id and instruction certification on both raw rollouts.
        if str(raw_b0.get("task_id") or "") != tid:
            rejections.append({"task_id": tid, "arm": "B0", "reason": "task_id_mismatch"})
            continue
        if str(raw_b1.get("task_id") or "") != tid:
            rejections.append({"task_id": tid, "arm": "B1", "reason": "task_id_mismatch"})
            continue
        try:
            certify_task(tid, certificate, raw_b0)
        except ValueError as exc:
            rejections.append({"task_id": tid, "arm": "B0", "reason": f"certification_failed:{exc}"})
            continue
        try:
            certify_task(tid, certificate, raw_b1)
        except ValueError as exc:
            rejections.append({"task_id": tid, "arm": "B1", "reason": f"certification_failed:{exc}"})
            continue

        rec_b0, rej_b0 = reconcile_harness_rollout(
            raw_b0, source_path=str(b0_file), source_cohort="local_verified",
            require_local_route=True, require_verified_success=False,
        )
        rec_b1, rej_b1 = reconcile_harness_rollout(
            raw_b1, source_path=str(b1_file), source_cohort="local_verified",
            require_local_route=True, require_verified_success=False,
        )
        if rej_b0 is not None or rec_b0 is None:
            rejections.append({"task_id": tid, "arm": "B0", "reason": rej_b0.reason if rej_b0 else "b0_invalid"})
            continue
        if rej_b1 is not None or rec_b1 is None:
            rejections.append({"task_id": tid, "arm": "B1", "reason": rej_b1.reason if rej_b1 else "b1_invalid"})
            continue

        # Strict zero target-skill exposure assertion for B0 arm (including context_manifest cross-check).
        _validate_b0_exposure(
            raw_b0.get("skill_exposure"),
            rec_b0,
            target_skill_version=target_skill_version,
            target_item_id=target_item_id,
            task_id=tid,
        )

        # Verify observed routing model/adapter identity in BOTH arms.
        _check_observed_routing(rec_b0, model=model, adapter_id=adapter_id, arm="B0", task_id=tid)
        _check_observed_routing(rec_b1, model=model, adapter_id=adapter_id, arm="B1", task_id=tid)

        # Strict B1 eval-skill exposure and canonical skill-free prompt provenance.
        exp_b1 = raw_b1.get("skill_exposure")
        _validate_b1_exposure_and_manifest(
            exp_b1,
            rec_b1,
            target_skill_version=target_skill_version,
            target_hash=target_hash,
            task_id=tid,
        )

        # Domain-verified success check (r_eval > 0 alone is NEVER sufficient).
        b0_ok = rec_b0["domain_verification"] in ("swe_resolved", "reward_verified")
        b1_ok = rec_b1["domain_verification"] in ("swe_resolved", "reward_verified")
        b0_eb = rec_b0.get("eval_breakdown") or {}
        b0_exit = raw_b0.get("exit_code")
        b0_bench = str(raw_b0.get("benchmark") or "").strip().lower()
        b0_reward = raw_b0.get("benchmark_reward")
        b0_outcome_observable = (
            isinstance(raw_b0.get("resolved"), bool)
            if b0_bench == "swe-bench-lite"
            else (
                isinstance(b0_reward, (int, float))
                and not isinstance(b0_reward, bool)
                and math.isfinite(float(b0_reward))
            )
        )
        b0_graded_valid = (
            str(raw_b0.get("grading_status") or "").strip() == "graded"
            and type(b0_exit) is int
            and b0_exit == 0
            and not bool(b0_eb.get("fsm_failed"))
            and not bool(b0_eb.get("budget_exhausted"))
            and b0_outcome_observable
        )
        b0_turns = len(rec_b0["turns"])
        b1_turns = len(rec_b1["turns"])

        if b1_ok and not b0_ok:
            outcome = "skill_improved" if b0_graded_valid else "b1_verified_b0_unverifiable"
        elif b1_ok and b0_ok and b1_turns < b0_turns:
            outcome = "skill_improved"
        elif b1_ok and b0_ok:
            outcome = "both_verified"
        elif b0_ok and not b1_ok:
            outcome = "b0_only"
        else:
            outcome = "neither_verified"

        pair_outcomes.append({
            "task_id": tid,
            "group_id": cert_entry["group_id"],
            "outcome": outcome,
            "b0_verified": b0_ok,
            "b0_graded_valid": b0_graded_valid,
            "b1_verified": b1_ok,
            "b0_turns": b0_turns,
            "b1_turns": b1_turns,
        })

        if outcome == "skill_improved" or (include_both_verified and outcome == "both_verified"):
            rec_b1["group_id"] = cert_entry["group_id"]
            rec_b1["partition"] = cert_entry["partition"]
            rec_b1["instruction_sha256"] = cert_entry["instruction_sha256"]
            rec_b1["pair_outcome"] = outcome
            rec_b1["rl_provenance"] = _extract_rl_provenance(
                raw_b1,
                rec_b1,
                model=model,
                adapter_id=adapter_id,
                adapter_sha256=norm_adapter_sha,
                policy_digest=policy_digest,
                sampling_config=sampling_cfg,
                environment_version=environment_version,
                tool_schema_digest=norm_tool_digest,
                sandbox_image=norm_sandbox,
                reasoning_budget_tokens=reasoning_budget_tokens,
                max_tokens=max_tokens,
            )
            collected.append(rec_b1)

    # Optional separately tagged, strictly capped and re-verified historical rescue mixture.
    rescue_added = 0
    if rescue_records_jsonl is not None and max_rescue_fraction > 0.0:
        max_rescue = int((len(collected) * max_rescue_fraction) / max(1.0 - max_rescue_fraction, 1e-9))
        if max_rescue > 0:
            for line in rescue_records_jsonl.read_text(encoding="utf-8").splitlines():
                if rescue_added >= max_rescue:
                    break
                if not line.strip():
                    continue
                rrec = json.loads(line)
                verified = _reverify_rescue_record(
                    rrec,
                    certificate=certificate,
                    quarantined=quarantined,
                    partition=partition,
                )
                if verified is None:
                    continue
                collected.append(verified)
                rescue_added += 1

    collected.sort(key=lambda r: (r["source_cohort"], r["partition"], r["group_id"], r["task_id"], r["record_id"]))
    collected_path = out_dir / "collected_records.jsonl"
    content = "".join(_canonical_json(r) + "\n" for r in collected)
    collected_path.write_text(content, encoding="utf-8")

    outcome_counts = Counter(p["outcome"] for p in pair_outcomes)
    manifest = {
        "schema_version": COLLECTION_SCHEMA_VERSION,
        "target_skill_version": target_skill_version,
        "target_skill_content_hash": target_hash,
        "skill_provenance_snapshot_sha256": snapshot["snapshot_sha256"],
        "partition": partition,
        "model": model,
        "adapter_id": adapter_id,
        "adapter_sha256": norm_adapter_sha,
        "policy_digest": policy_digest,
        "tool_schema_digest": norm_tool_digest,
        "sandbox_image": norm_sandbox,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        "environment_version": environment_version,
        "decoding_config": sampling_cfg,
        "selected_task_count": len(selected_tasks),
        "paired_outcome_counts": dict(sorted(outcome_counts.items())),
        "collected_count": len(collected),
        "rescue_count": rescue_added,
        "collected_records_sha256": _sha256_text(content),
        "pair_outcomes": sorted(pair_outcomes, key=lambda x: x["task_id"]),
        "rejections": sorted(rejections, key=lambda x: (x.get("task_id", ""), x.get("reason", ""))),
    }
    (out_dir / "paired_collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pre-freeze skill snapshot and paired B0/B1 local rollout collector.")
    p.add_argument("--src-data-dir", required=True)
    p.add_argument("--skill-version", required=True)
    p.add_argument("--eligible-extra-skill-version", action="append", default=[])
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--certificate", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter-id", default=None)
    p.add_argument("--adapter-sha256", default=None)
    p.add_argument("--partition", default="train_fit")
    p.add_argument("--allow-non-fit-partition", action="store_true")
    p.add_argument("--task-id", action="append", default=None)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--max-iterations", type=int, default=20)
    p.add_argument("--environment-version", default="bob-eval-harness-v1")
    p.add_argument("--swe-sandbox-image", default=None)
    p.add_argument("--reasoning-budget-tokens", type=int, default=None)
    p.add_argument("--tool-schema-digest", required=True)
    p.add_argument("--exclude-both-verified", action="store_true")
    p.add_argument("--rescue-records-jsonl", default=None)
    p.add_argument("--max-rescue-fraction", type=float, default=0.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = collect_paired_rollouts(
        src_data_dir=Path(args.src_data_dir),
        target_skill_version=args.skill_version,
        eligible_extra_skill_versions=args.eligible_extra_skill_version,
        train_manifest_path=Path(args.train_manifest),
        certificate_path=Path(args.certificate) if args.certificate else None,
        out_dir=Path(args.out_dir),
        base_url=args.base_url,
        model=args.model,
        adapter_id=args.adapter_id,
        adapter_sha256=args.adapter_sha256,
        partition=args.partition,
        allow_non_fit_partition=args.allow_non_fit_partition,
        task_ids=args.task_id,
        timeout=args.timeout,
        max_iterations=args.max_iterations,
        environment_version=args.environment_version,
        swe_sandbox_image=args.swe_sandbox_image,
        reasoning_budget_tokens=args.reasoning_budget_tokens,
        tool_schema_digest=args.tool_schema_digest,
        include_both_verified=not args.exclude_both_verified,
        rescue_records_jsonl=Path(args.rescue_records_jsonl) if args.rescue_records_jsonl else None,
        max_rescue_fraction=args.max_rescue_fraction,
    )
    print(json.dumps({
        "collected_count": manifest["collected_count"],
        "rescue_count": manifest["rescue_count"],
        "paired_outcome_counts": manifest["paired_outcome_counts"],
        "policy_digest": manifest["policy_digest"],
        "skill_provenance_snapshot_sha256": manifest["skill_provenance_snapshot_sha256"],
        "collected_records_sha256": manifest["collected_records_sha256"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
