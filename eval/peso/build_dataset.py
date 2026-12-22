"""Certified dual-schema dataset ingestion and privacy quarantine for eval/peso.

Pure Python (stdlib + eval.harness.train_provenance) with zero GPU dependencies.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import unicodedata

from eval.harness.train_provenance import (
    PARTITIONS,
    QUARANTINED_TASK_IDS,
    certify_task,
    list_rollout_json_paths,
    load_certificate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_SCHEMA_VERSION = "peso-dataset-manifest-v1"
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")
REV_FILE_RE = re.compile(r"^r([1-9][0-9]*)\.json$")
YEAR_RE = re.compile(r"^[0-9]{4}$")
MONTH_DAY_RE = re.compile(r"^[0-9]{2}$")


class HeldOutAccessError(PermissionError):
    """Raised when any input path or symlink resolves into a held-out directory."""


@dataclass(frozen=True)
class Rejection:
    source_path: str
    record_id: str
    task_id: str
    reason: str
    detail: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _safe_int(value: Any, *, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _rel_display_path(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def assert_not_heldout_path(path: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve symlinks and reject any path inside eval/tasks/heldout or eval/results/heldout."""
    raw = Path(path)
    resolved = raw.resolve()
    root = repo_root.resolve()
    forbidden_roots = (
        root / "eval" / "tasks" / "heldout",
        root / "eval" / "results" / "heldout",
    )
    for forbidden in forbidden_roots:
        if resolved == forbidden or forbidden in resolved.parents:
            raise HeldOutAccessError(f"Refusing held-out path access: {raw} -> {resolved}")

    parts = resolved.parts
    for idx in range(len(parts) - 2):
        if parts[idx] == "eval" and parts[idx + 1] in ("tasks", "results") and parts[idx + 2] == "heldout":
            raise HeldOutAccessError(f"Refusing held-out path access: {raw} -> {resolved}")
    return resolved


def _extract_observation_text(step: Mapping[str, Any] | None, attempt_payload: Mapping[str, Any] | None) -> str:
    if isinstance(step, Mapping):
        rj = _parse_json_maybe(step.get("result_json"))
        if isinstance(rj, Mapping):
            inner = rj.get("result")
            if isinstance(inner, Mapping) and "content" in inner and inner["content"] is not None:
                return str(inner["content"])
            return _canonical_json(rj)
        if rj is not None and str(rj) != "":
            return str(rj)
    if isinstance(attempt_payload, Mapping) and attempt_payload.get("observation") is not None:
        return str(attempt_payload["observation"])
    return ""


def _parse_iso_utc_date(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y/%m/%d")


def _check_domain_verified_success(
    raw: Mapping[str, Any],
    eval_breakdown: Mapping[str, Any],
) -> tuple[bool, str]:
    grading_status = str(raw.get("grading_status", "")).strip()
    if grading_status != "graded":
        return False, f"ungraded_status:{grading_status or 'missing'}"
    exit_code = raw.get("exit_code")
    if exit_code != 0:
        return False, f"nonzero_exit_code:{exit_code}"
    if bool(eval_breakdown.get("fsm_failed")):
        return False, "fsm_failed"
    if bool(eval_breakdown.get("budget_exhausted")):
        return False, "budget_exhausted"

    benchmark = str(raw.get("benchmark", "")).strip().lower()
    if benchmark == "swe-bench-lite":
        if raw.get("resolved") is not True:
            return False, "swe_unresolved"
        return True, "swe_resolved"

    reward = raw.get("benchmark_reward")
    if (
        not isinstance(reward, (int, float))
        or isinstance(reward, bool)
        or not math.isfinite(float(reward))
        or float(reward) < 1.0
    ):
        return False, f"reward_below_threshold:{reward}"
    return True, "reward_verified"


def _evaluate_routing(
    raw: Mapping[str, Any],
    all_events: Sequence[Mapping[str, Any]],
    auth_gen: int,
    auth_llm_events: Sequence[Mapping[str, Any]],
) -> tuple[bool, str, dict[str, Any]]:
    route_events_all: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    tiers_all: set[str] = set()
    models_all: set[str] = set()
    adapters_all: set[str] = set()
    tier2_contaminated = False
    malformed_route = False

    for ev in all_events:
        if ev.get("event_type") != "model_route":
            continue
        pl = _parse_json_maybe(ev.get("payload"))
        if not isinstance(pl, Mapping):
            malformed_route = True
            continue
        route_events_all.append((ev, pl))
        target = str(pl.get("target_tier") or "").strip().lower()
        selected = str(pl.get("selected_tier") or "").strip().lower()
        if target:
            tiers_all.add(target)
        if selected:
            tiers_all.add(selected)
        model = str(pl.get("model") or "").strip()
        if model:
            models_all.add(model)
        adapter_id = str(pl.get("adapter_id") or "").strip()
        if adapter_id:
            adapters_all.add(adapter_id)
        if target == "tier2" or selected == "tier2":
            tier2_contaminated = True

    rm = raw.get("routing_metrics") if isinstance(raw.get("routing_metrics"), Mapping) else {}
    rm_violation = rm.get("gatekeeper_violation")
    if rm.get("tier2_dispatched") is True:
        tier2_contaminated = True

    auth_routes: dict[int, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {}
    for ev, pl in route_events_all:
        ev_gen = _safe_int(ev.get("generation"), default=0)
        if ev_gen != auth_gen:
            continue
        seq = _safe_int(pl.get("dispatch_seq"))
        if seq is None or seq <= 0:
            malformed_route = True
            continue
        auth_routes.setdefault(seq, []).append((ev, pl))

    telemetry_meta = {
        "route_event_count_all_gens": len(route_events_all),
        "route_event_count_auth_gen": sum(len(v) for v in auth_routes.values()),
        "tiers": sorted(tiers_all),
        "models": sorted(models_all),
        "adapter_ids": sorted(adapters_all),
        "tier2_contaminated": tier2_contaminated,
        "gatekeeper_violation": rm_violation,
    }

    if tier2_contaminated:
        return False, "tier2_contamination", telemetry_meta
    if malformed_route or rm_violation:
        return False, "ambiguous_route_telemetry", telemetry_meta
    if not auth_routes:
        return False, "missing_model_route_telemetry", telemetry_meta

    # Verify EVERY retained authoritative llm_response regardless of phase.
    for ev in auth_llm_events:
        phase = str(ev.get("phase") or "").strip()
        if not phase:
            return False, "ambiguous_route_telemetry", telemetry_meta
        pl = _parse_json_maybe(ev.get("payload"))
        if not isinstance(pl, Mapping):
            return False, "ambiguous_route_telemetry", telemetry_meta
        seq = _safe_int(pl.get("dispatch_seq"))
        if seq is None or seq <= 0:
            return False, "missing_model_route_telemetry", telemetry_meta
        matches = auth_routes.get(seq) or []
        succeeded = [
            (rev, rpl) for rev, rpl in matches
            if str(rpl.get("outcome") or "").lower() == "succeeded"
        ]
        if len(succeeded) != 1:
            return False, "ambiguous_route_telemetry", telemetry_meta
        r_ev, r_pl = succeeded[0]
        sel_tier = str(r_pl.get("selected_tier") or "").strip().lower()
        if sel_tier != "tier1":
            return False, ("tier2_contamination" if sel_tier == "tier2" else "ambiguous_route_telemetry"), telemetry_meta

        # Cross-check phase, attempt, tier, model, and adapter consistency when present on both.
        # On Go FSM repair retries, model_route logs phase="repair" while the recovered llm_response logs phase="loop".
        r_phase = str(r_pl.get("phase") or r_ev.get("phase") or "").strip()
        if r_phase and r_phase != phase and not (r_phase == "repair" and phase == "loop"):
            return False, "ambiguous_route_telemetry", telemetry_meta
        llm_att = _safe_int(ev.get("attempt"), default=1)
        r_att = _safe_int(r_pl.get("attempt") if "attempt" in r_pl else r_ev.get("attempt"), default=1)
        if llm_att is None or r_att is None or llm_att != r_att:
            return False, "ambiguous_route_telemetry", telemetry_meta
        llm_tier = str(pl.get("tier") or "").strip().lower()
        if llm_tier and llm_tier != sel_tier:
            return False, "ambiguous_route_telemetry", telemetry_meta
        llm_model = str(pl.get("model") or "").strip()
        r_model = str(r_pl.get("model") or "").strip()
        if llm_model and r_model and llm_model != r_model:
            return False, "ambiguous_route_telemetry", telemetry_meta
        llm_adapter = str(pl.get("adapter_id") or "").strip()
        r_adapter = str(r_pl.get("adapter_id") or "").strip()
        if llm_adapter and r_adapter and llm_adapter != r_adapter:
            return False, "ambiguous_route_telemetry", telemetry_meta

    return True, "verified_local_tier1", telemetry_meta


def _extract_compactions(
    traj_obj: Mapping[str, Any],
    auth_events: Sequence[Mapping[str, Any]],
    turns: Sequence[Mapping[str, Any]],
    llm_event_index_to_turn: Mapping[int, int],
) -> tuple[list[dict[str, Any]] | None, str | None, str]:
    by_version: dict[int, dict[str, Any]] = {}
    for comp in traj_obj.get("compactions") or []:
        if not isinstance(comp, Mapping):
            return None, "invalid_compaction", "non-object compaction record"
        ver = _safe_int(comp.get("version"))
        up_to = _safe_int(comp.get("compacted_up_to_iter"))
        if ver is None or ver <= 0 or up_to is None or up_to <= 0:
            return None, "invalid_compaction", f"version={comp.get('version')} compacted_up_to_iter={comp.get('compacted_up_to_iter')}"
        parent_ver = _safe_int(comp.get("parent_version"), default=0)
        in_b = _safe_int(comp.get("input_bytes"), default=0)
        out_b = _safe_int(comp.get("output_bytes"), default=0)
        if parent_ver is None or in_b is None or out_b is None:
            return None, "invalid_compaction", f"malformed numeric field in compaction v{ver}"
        entry = {
            "version": ver,
            "parent_version": parent_ver,
            "compacted_up_to_iter": up_to,
            "rubric_verdict": str(comp.get("rubric_verdict") or ""),
            "input_bytes": in_b,
            "output_bytes": out_b,
            "state_json": _parse_json_maybe(comp.get("state_json")),
            "event_iteration": None,
            "event_after_turn_index": None,
        }
        prev = by_version.get(ver)
        if prev is not None and (
            prev["compacted_up_to_iter"] != entry["compacted_up_to_iter"]
            or _canonical_json(prev["state_json"]) != _canonical_json(entry["state_json"])
        ):
            return None, "conflicting_compaction", f"conflicting stored compaction v{ver}"
        by_version[ver] = entry

    last_turn_seen = -1
    for ev_pos, ev in enumerate(auth_events):
        if ev_pos in llm_event_index_to_turn:
            last_turn_seen = llm_event_index_to_turn[ev_pos]
        if ev.get("event_type") != "compaction":
            continue
        pl = _parse_json_maybe(ev.get("payload"))
        if not isinstance(pl, Mapping):
            return None, "invalid_compaction", "non-object compaction event payload"
        if not bool(pl.get("should_compact", True)):
            continue
        ver = _safe_int(pl.get("version"))
        up_to = _safe_int(pl.get("compacted_up_to_iter"))
        ev_iter = _safe_int(ev.get("iteration"), default=0)
        if ver is None or ver <= 0 or up_to is None or up_to <= 0 or ev_iter is None:
            return None, "invalid_compaction", f"event version={pl.get('version')} compacted_up_to_iter={pl.get('compacted_up_to_iter')}"
        if ev_iter < up_to:
            return None, "invalid_compaction", f"event_iteration={ev_iter} < compacted_up_to_iter={up_to}"
        ev_state = _parse_json_maybe(pl.get("state_json"))
        prev = by_version.get(ver)
        if prev is not None:
            if prev["compacted_up_to_iter"] != up_to:
                return None, "conflicting_compaction", f"v{ver} cutoff stored={prev['compacted_up_to_iter']} vs event={up_to}"
            if ev_state is not None and prev["state_json"] is not None and _canonical_json(prev["state_json"]) != _canonical_json(ev_state):
                return None, "conflicting_compaction", f"v{ver} state_json mismatch between store and event"
            if prev["event_after_turn_index"] is not None:
                return None, "conflicting_compaction", f"duplicate applied compaction event v{ver}"
            prev["event_iteration"] = ev_iter
            prev["event_after_turn_index"] = last_turn_seen
        else:
            parent_ver = _safe_int(pl.get("parent_version"), default=0)
            in_b = _safe_int(pl.get("input_bytes"), default=0)
            out_b = _safe_int(pl.get("output_bytes"), default=0)
            if parent_ver is None or in_b is None or out_b is None:
                return None, "invalid_compaction", f"malformed numeric field in compaction event v{ver}"
            by_version[ver] = {
                "version": ver,
                "parent_version": parent_ver,
                "compacted_up_to_iter": up_to,
                "rubric_verdict": str(pl.get("rubric_verdict") or ""),
                "input_bytes": in_b,
                "output_bytes": out_b,
                "state_json": ev_state,
                "event_iteration": ev_iter,
                "event_after_turn_index": last_turn_seen,
            }

    out: list[dict[str, Any]] = []
    for ver in sorted(by_version.keys(), key=lambda v: (v, by_version[v]["compacted_up_to_iter"])):
        item = dict(by_version[ver])
        up_to = item["compacted_up_to_iter"]
        # Derive coverage strictly from matched FSM step iterations (llm at iter i produces steps at i+1).
        coverage_after_turn_idx = -1
        for turn in turns:
            obs_iters = [
                int(obs["step_iteration"])
                for obs in turn.get("observations") or []
                if isinstance(obs.get("step_iteration"), int) and not isinstance(obs.get("step_iteration"), bool)
            ]
            if obs_iters and max(obs_iters) <= up_to:
                coverage_after_turn_idx = int(turn["turn_index"])
        item["coverage_after_turn_index"] = coverage_after_turn_idx
        item["after_turn_index"] = (
            item["event_after_turn_index"]
            if item["event_after_turn_index"] is not None
            else coverage_after_turn_idx
        )
        out.append(item)
    return out, None, ""


def reconcile_harness_rollout(
    raw: Mapping[str, Any],
    *,
    source_path: str = "",
    source_cohort: str = "local_verified",
    require_local_route: bool = True,
    require_verified_success: bool = False,
) -> tuple[dict[str, Any] | None, Rejection | None]:
    """Reconcile a single harness rollout JSON (eval/DATASET.md) without duplication or fabrication."""
    task_id = str(raw.get("task_id") or "").strip()
    traj_wrap = raw.get("trajectory")
    if not isinstance(traj_wrap, Mapping):
        return None, Rejection(source_path, task_id, task_id, "missing_trajectory")

    traj_meta = traj_wrap.get("trajectory")
    if not isinstance(traj_meta, Mapping):
        return None, Rejection(source_path, task_id, task_id, "missing_trajectory_meta")

    record_id = str(traj_meta.get("id") or traj_meta.get("run_id") or task_id).strip()
    all_events = [ev for ev in (traj_wrap.get("events") or []) if isinstance(ev, Mapping)]
    steps = [st for st in (traj_wrap.get("steps") or []) if isinstance(st, Mapping)]

    # Determine authoritative generation strictly.
    auth_gen_raw = traj_meta.get("generation")
    auth_gen = _safe_int(auth_gen_raw)
    if auth_gen is None or auth_gen <= 0:
        if auth_gen_raw is not None:
            return None, Rejection(source_path, record_id, task_id, "invalid_generation", str(auth_gen_raw))
        term_gens = []
        for ev in all_events:
            if ev.get("event_type") == "turn_terminal":
                g = _safe_int(ev.get("generation"))
                if g is not None and g > 0:
                    term_gens.append(g)
        auth_gen = max(term_gens) if term_gens else 0
    if auth_gen <= 0:
        return None, Rejection(source_path, record_id, task_id, "invalid_generation", str(auth_gen_raw))

    auth_events: list[Mapping[str, Any]] = []
    auth_llm_events: list[Mapping[str, Any]] = []
    llm_event_index_to_turn: dict[int, int] = {}
    for ev in all_events:
        ev_gen = _safe_int(ev.get("generation"))
        if ev_gen is None:
            return None, Rejection(source_path, record_id, task_id, "invalid_generation", f"event generation={ev.get('generation')!r}")
        if ev_gen == auth_gen:
            ev_pos = len(auth_events)
            auth_events.append(ev)
            if ev.get("event_type") == "llm_response":
                llm_event_index_to_turn[ev_pos] = len(auth_llm_events)
                auth_llm_events.append(ev)
    if not auth_llm_events:
        return None, Rejection(source_path, record_id, task_id, "missing_llm_response_events")

    # Route integrity across ALL generations.
    route_verified, route_reason, routing_summary = _evaluate_routing(
        raw, all_events, auth_gen, auth_llm_events
    )
    if require_local_route and not route_verified:
        return None, Rejection(source_path, record_id, task_id, route_reason)

    # Verify dispatch_seq monotonicity when present on authoritative llm_response events.
    prev_seq: int | None = None
    for ev in auth_llm_events:
        pl = _parse_json_maybe(ev.get("payload"))
        if isinstance(pl, Mapping) and pl.get("dispatch_seq") is not None:
            seq = _safe_int(pl.get("dispatch_seq"))
            if seq is None or seq <= 0:
                return None, Rejection(source_path, record_id, task_id, "invalid_dispatch_seq", str(pl.get("dispatch_seq")))
            if prev_seq is not None and seq <= prev_seq:
                return None, Rejection(source_path, record_id, task_id, "non_monotonic_dispatch_seq", f"{prev_seq}->{seq}")
            prev_seq = seq

    # Index steps uniquely by step_id, tool_call_id, and (iteration, step_index).
    steps_by_id: dict[str, Mapping[str, Any]] = {}
    steps_by_tc_id: dict[str, Mapping[str, Any]] = {}
    steps_by_iter_idx: dict[tuple[int, int], Mapping[str, Any]] = {}
    for st in steps:
        sid = str(st.get("id") or "").strip()
        if not sid:
            return None, Rejection(source_path, record_id, task_id, "missing_step_id")
        if sid in steps_by_id:
            return None, Rejection(source_path, record_id, task_id, "duplicate_step_id", sid)
        steps_by_id[sid] = st
        tcid = str(st.get("tool_call_id") or "").strip()
        if tcid:
            if tcid in steps_by_tc_id:
                return None, Rejection(source_path, record_id, task_id, "duplicate_tool_call_id", tcid)
            steps_by_tc_id[tcid] = st
        it = _safe_int(st.get("iteration"))
        sidx = _safe_int(st.get("step_index"))
        if it is None or sidx is None:
            return None, Rejection(source_path, record_id, task_id, "invalid_step_coord", f"step={sid}")
        key = (it, sidx)
        if key in steps_by_iter_idx:
            return None, Rejection(source_path, record_id, task_id, "duplicate_step_coord", str(key))
        steps_by_iter_idx[key] = st

    # Index authoritative tool_attempt events by (step_id, attempt), rejecting conflicting duplicates.
    attempts_by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    for ev in auth_events:
        if ev.get("event_type") != "tool_attempt":
            continue
        sid = str(ev.get("step_id") or "").strip()
        att = _safe_int(ev.get("attempt"), default=1)
        if not sid or att is None or att <= 0:
            return None, Rejection(source_path, record_id, task_id, "invalid_tool_attempt", f"step={sid!r} att={ev.get('attempt')!r}")
        pl = _parse_json_maybe(ev.get("payload"))
        if not isinstance(pl, Mapping):
            return None, Rejection(source_path, record_id, task_id, "invalid_tool_attempt", f"non-object payload for {sid}")
        ak = (sid, att)
        prev = attempts_by_key.get(ak)
        if prev is not None and _canonical_json(prev) != _canonical_json(pl):
            return None, Rejection(source_path, record_id, task_id, "conflicting_tool_attempt", f"step={sid} att={att}")
        attempts_by_key[ak] = pl

    # Reconstruct one assistant turn per authoritative llm_response (no thought/retry duplication).
    turns: list[dict[str, Any]] = []
    consumed_step_ids: set[str] = set()
    for turn_idx, ev in enumerate(auth_llm_events):
        pl = _parse_json_maybe(ev.get("payload"))
        if not isinstance(pl, Mapping):
            return None, Rejection(source_path, record_id, task_id, "invalid_llm_response_payload")
        ev_iter = _safe_int(ev.get("iteration"), default=0)
        if ev_iter is None or ev_iter < 0:
            return None, Rejection(source_path, record_id, task_id, "invalid_iteration", str(ev.get("iteration")))
        raw_tcs = pl.get("tool_calls") or []
        if not isinstance(raw_tcs, list):
            return None, Rejection(source_path, record_id, task_id, "invalid_tool_calls_payload")

        tool_calls_out: list[dict[str, Any]] = []
        observations_out: list[dict[str, Any]] = []
        for tc_idx, tc in enumerate(raw_tcs):
            if not isinstance(tc, Mapping):
                return None, Rejection(source_path, record_id, task_id, "ambiguous_tool_reconciliation", "non-object tool_call")
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
            tc_id = str(tc.get("id") or "").strip()
            tool_name = str(fn.get("name") or tc.get("name") or "").strip()
            args_raw = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
            if isinstance(args_raw, (dict, list)):
                args_json = args_raw
                args_raw_str = _canonical_json(args_raw)
            else:
                args_raw_str = "" if args_raw is None else str(args_raw)
                args_json = _parse_json_maybe(args_raw_str)

            matched_step: Mapping[str, Any] | None = None
            if tc_id:
                matched_step = steps_by_tc_id.get(tc_id)
                if matched_step is None:
                    # On non-training evaluation reads, Go FSM may terminate right after a SKIPPED step
                    # before recording a step for the LLM's trailing unexecuted tool_call at ev_iter.
                    has_prior_skipped = any(
                        _safe_int(st.get("iteration")) == ev_iter
                        and str(st.get("status") or "").strip().upper() == "SKIPPED"
                        for st in steps
                        if isinstance(st, Mapping)
                    )
                    has_next_step = any(
                        _safe_int(st.get("iteration")) == ev_iter + 1
                        for st in steps
                        if isinstance(st, Mapping)
                    )
                    if not require_verified_success and has_prior_skipped and not has_next_step:
                        continue
                    return None, Rejection(source_path, record_id, task_id, "ambiguous_tool_reconciliation", f"unmatched tool_call_id={tc_id}")
            else:
                matched_step = steps_by_iter_idx.get((ev_iter + 1, tc_idx))
                if matched_step is None:
                    return None, Rejection(source_path, record_id, task_id, "ambiguous_tool_reconciliation", f"no step at ({ev_iter + 1}, {tc_idx})")

            step_id = str(matched_step["id"])
            step_iter = _safe_int(matched_step.get("iteration"))
            step_name = str(matched_step.get("tool_name") or "").strip()
            if step_iter != ev_iter + 1:
                return None, Rejection(
                    source_path, record_id, task_id, "ambiguous_tool_reconciliation",
                    f"iteration mismatch for {step_id}: step_iter={step_iter} != llm_iter+1={ev_iter + 1}",
                )
            if tool_name and step_name and tool_name != step_name:
                return None, Rejection(
                    source_path, record_id, task_id, "ambiguous_tool_reconciliation",
                    f"tool_name mismatch for {step_id}: {tool_name!r} != {step_name!r}",
                )
            if step_id in consumed_step_ids:
                return None, Rejection(source_path, record_id, task_id, "ambiguous_tool_reconciliation", f"reused step_id={step_id}")
            consumed_step_ids.add(step_id)

            step_status = str(matched_step.get("status") or "").strip().upper()
            win_attempt = _safe_int(matched_step.get("attempt"), default=1)
            if win_attempt is None or win_attempt < 0 or (win_attempt == 0 and step_status != "SKIPPED"):
                return None, Rejection(source_path, record_id, task_id, "invalid_step_attempt", f"step={step_id}")

            # Prevent fallback-generation responses from consuming stale durable FSM steps.
            att_pl = attempts_by_key.get((step_id, win_attempt))
            if auth_gen > 1 and att_pl is None:
                return None, Rejection(
                    source_path, record_id, task_id, "ambiguous_tool_reconciliation",
                    f"step {step_id} lacks tool_attempt in authoritative generation {auth_gen}",
                )

            obs_text = _extract_observation_text(matched_step, att_pl)
            exit_code = att_pl.get("exit_code") if isinstance(att_pl, Mapping) else None

            tool_calls_out.append({
                "tool_call_id": tc_id or str(matched_step.get("tool_call_id") or ""),
                "tool_name": tool_name or step_name,
                "arguments_raw": args_raw_str,
                "arguments_json": args_json,
            })
            observations_out.append({
                "tool_call_id": tc_id or str(matched_step.get("tool_call_id") or ""),
                "step_id": step_id,
                "step_iteration": step_iter,
                "attempt": win_attempt,
                "status": str(matched_step.get("status") or ""),
                "execution_mode": str(matched_step.get("execution_mode") or ""),
                "exit_code": exit_code,
                "observation": obs_text,
            })

        turns.append({
            "turn_index": turn_idx,
            "iteration": ev_iter,
            "dispatch_seq": pl.get("dispatch_seq"),
            "phase": str(ev.get("phase") or ""),
            "model": str(pl.get("model") or ""),
            "tier": str(pl.get("tier") or ""),
            "assistant_content": str(pl.get("content") or ""),
            "reasoning_content": str(pl.get("reasoning_content") or ""),
            "tool_calls": tool_calls_out,
            "observations": observations_out,
        })

    # Extract turn_start metadata and terminal info.
    turn_start: Mapping[str, Any] = {}
    turn_terminal: Mapping[str, Any] = {}
    for ev in auth_events:
        if ev.get("event_type") == "turn_start" and not turn_start:
            pl = _parse_json_maybe(ev.get("payload"))
            if isinstance(pl, Mapping):
                turn_start = pl
        elif ev.get("event_type") == "turn_terminal":
            pl = _parse_json_maybe(ev.get("payload"))
            if isinstance(pl, Mapping):
                turn_terminal = pl

    traj_payload = _parse_json_maybe(traj_meta.get("payload"))
    if not isinstance(traj_payload, Mapping):
        traj_payload = {}
    eval_breakdown = traj_payload.get("eval_breakdown")
    if not isinstance(eval_breakdown, Mapping):
        eval_breakdown = {}

    if require_verified_success:
        ok_domain, domain_reason = _check_domain_verified_success(raw, eval_breakdown)
        if not ok_domain:
            return None, Rejection(source_path, record_id, task_id, domain_reason)
    else:
        _, domain_reason = _check_domain_verified_success(raw, eval_breakdown)

    compactions, comp_err, comp_detail = _extract_compactions(
        traj_wrap, auth_events, turns, llm_event_index_to_turn
    )
    if comp_err is not None or compactions is None:
        return None, Rejection(source_path, record_id, task_id, comp_err or "invalid_compaction", comp_detail)

    final_output = str(
        turns[-1]["assistant_content"]
        if (turns and not turns[-1]["tool_calls"] and turns[-1]["assistant_content"])
        else (turn_terminal.get("final_reply") or traj_payload.get("y") or "")
    )
    user_input = str(turn_start.get("input") or traj_payload.get("x") or raw.get("instruction") or "")
    instruction = str(raw.get("instruction") or "")

    rec = {
        "record_id": record_id,
        "schema_type": "harness_rollout",
        "source_path": source_path,
        "source_cohort": source_cohort,
        "task_id": task_id,
        "parent_task_id": str(raw.get("parent_task_id") or "").strip() or None,
        "benchmark": str(raw.get("benchmark") or "").strip(),
        "instruction": instruction,
        "actual_instruction_sha256": _sha256_text(_normalize_text(instruction)),
        "user_input": user_input,
        "final_output": final_output,
        "authoritative_generation": auth_gen,
        "route_verified_local": route_verified,
        "route_status": route_reason,
        "routing_summary": routing_summary,
        "grading_status": str(raw.get("grading_status") or ""),
        "exit_code": raw.get("exit_code"),
        "benchmark_reward": raw.get("benchmark_reward"),
        "resolved": raw.get("resolved"),
        "patch_generated": raw.get("patch_generated"),
        "domain_verification": domain_reason,
        "eval_breakdown": dict(eval_breakdown),
        "context": {
            "task_state": str(turn_start.get("task_state") or traj_payload.get("phi_task") or ""),
            "active_skills": list(turn_start.get("active_skills") or traj_payload.get("active_skills") or []),
            "active_memories": list(turn_start.get("active_memories") or traj_payload.get("active_memories") or []),
            "context_manifest": _parse_json_maybe(turn_start.get("context_manifest")),
            "frontend_id": str(turn_start.get("frontend_id") or traj_meta.get("frontend_id") or ""),
            "scope_id": str(turn_start.get("scope_id") or traj_meta.get("scope_id") or ""),
            "privacy_level": str(turn_start.get("privacy_level") or traj_meta.get("privacy_level") or ""),
            "export_approved": bool(turn_start.get("export_approved") if "export_approved" in turn_start else traj_meta.get("export_approved")),
        },
        "turns": turns,
        "compactions": compactions,
        "rl_provenance": {
            "model": str(traj_payload.get("final_model") or traj_payload.get("model") or turn_start.get("model") or ""),
            "adapter_id": str(traj_payload.get("final_adapter_id") or "").strip() or None,
            "reward_components": dict(eval_breakdown),
        },
    }
    return rec, None


def _parse_export_path(path: Path) -> tuple[str, str, int] | None:
    """Parse trailing YYYY/MM/DD/<trajectory_id>/r<revision>.json from an exported snapshot path."""
    parts = path.parts
    if len(parts) < 5:
        return None
    year, month, day, traj_id, rev_file = parts[-5], parts[-4], parts[-3], parts[-2], parts[-1]
    if not (YEAR_RE.match(year) and MONTH_DAY_RE.match(month) and MONTH_DAY_RE.match(day)):
        return None
    if not SAFE_ID_RE.match(traj_id):
        return None
    m = REV_FILE_RE.match(rev_file)
    if not m:
        return None
    return f"{year}/{month}/{day}", traj_id, int(m.group(1))


def ingest_exported_snapshots(
    export_dirs: Sequence[Path],
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[dict[str, Any]], list[Rejection], list[dict[str, Any]]]:
    """Read, deduplicate, validate, and strictly quarantine exported Bob Trajectory snapshots."""
    candidates_by_id: dict[str, list[tuple[int, str, Path, Mapping[str, Any], str]]] = {}
    rejections: list[Rejection] = []
    input_files: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    for exp_dir in export_dirs:
        resolved_dir = assert_not_heldout_path(exp_dir, repo_root)
        if not resolved_dir.is_dir():
            rejections.append(Rejection(_rel_display_path(resolved_dir, repo_root), "", "", "missing_export_dir"))
            continue
        for file_path in sorted(resolved_dir.rglob("*.json")):
            resolved_file = assert_not_heldout_path(file_path, repo_root)
            if resolved_file in seen_paths:
                continue
            seen_paths.add(resolved_file)
            rel_path = _rel_display_path(resolved_file, repo_root)
            input_files.append({
                "path": rel_path,
                "sha256": _file_sha256(resolved_file),
                "bytes": resolved_file.stat().st_size,
            })
            parsed_path = _parse_export_path(resolved_file)
            if parsed_path is None:
                rejections.append(Rejection(rel_path, "", "", "path_metadata_mismatch", "invalid export key layout"))
                continue
            path_date, path_id, path_rev = parsed_path
            try:
                obj = json.loads(resolved_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                rejections.append(Rejection(rel_path, path_id, "", "invalid_json", str(exc)))
                continue
            if not isinstance(obj, Mapping):
                rejections.append(Rejection(rel_path, path_id, "", "invalid_json", "root must be object"))
                continue

            obj_id = str(obj.get("id") or "").strip()
            obj_rev = _safe_int(obj.get("revision"))
            created_date = _parse_iso_utc_date(obj.get("created_at"))
            if obj_id != path_id or obj_rev is None or obj_rev != path_rev:
                rejections.append(
                    Rejection(
                        rel_path,
                        obj_id or path_id,
                        "",
                        "path_metadata_mismatch",
                        f"path=({path_id},r{path_rev}) vs obj=({obj_id},r{obj.get('revision')})",
                    )
                )
                continue
            if created_date is not None and created_date != path_date:
                rejections.append(
                    Rejection(
                        rel_path,
                        obj_id,
                        "",
                        "path_metadata_mismatch",
                        f"path_date={path_date} vs created_at_date={created_date}",
                    )
                )
                continue

            candidates_by_id.setdefault(obj_id, []).append((obj_rev, rel_path, resolved_file, obj, path_date))

    quarantined_exports: list[dict[str, Any]] = []
    for traj_id in sorted(candidates_by_id.keys()):
        entries = sorted(candidates_by_id[traj_id], key=lambda item: (item[0], item[1]))
        winner_rev = entries[-1][0]
        top_entries = [item for item in entries if item[0] == winner_rev]
        older_entries = [item for item in entries if item[0] < winner_rev]

        for rev, rel_path, _, _, _ in older_entries:
            rejections.append(
                Rejection(rel_path, traj_id, "", "superseded_revision", f"r{rev} < r{winner_rev}")
            )

        # Reject conflicting equal-revision snapshots; deduplicate identical copies.
        winner_canonical = _canonical_json(top_entries[0][3])
        conflict = any(_canonical_json(item[3]) != winner_canonical for item in top_entries[1:])
        if conflict:
            for _, rel_path, _, _, _ in top_entries:
                rejections.append(
                    Rejection(rel_path, traj_id, "", "conflicting_revision_export", f"conflicting copies of r{winner_rev}")
                )
            continue
        for _, rel_path, _, _, _ in top_entries[1:]:
            rejections.append(
                Rejection(rel_path, traj_id, "", "duplicate_export_copy", f"identical copy of r{winner_rev}")
            )

        _, winner_path, _, winner_obj, _ = top_entries[0]

        steps = winner_obj.get("steps") or []
        if not isinstance(steps, list):
            rejections.append(Rejection(winner_path, traj_id, "", "invalid_export_steps"))
            continue

        seen_iters: set[int] = set()
        seen_coords: set[tuple[int, int]] = set()
        prev_iter = -1
        ambiguous_reason: str | None = None
        for st in steps:
            if not isinstance(st, Mapping):
                ambiguous_reason = "invalid_export_steps"
                break
            it = _safe_int(st.get("iteration"), default=0)
            idx = _safe_int(st.get("index"), default=0)
            att = _safe_int(st.get("attempt"), default=1)
            if it is None or idx is None or att is None:
                ambiguous_reason = "invalid_export_steps"
                break
            if att > 1:
                ambiguous_reason = "ambiguous_retry_export"
                break
            if (it, idx) in seen_coords:
                ambiguous_reason = "ambiguous_retry_export"
                break
            if it in seen_iters:
                ambiguous_reason = "ambiguous_parallel_export"
                break
            if it < prev_iter:
                ambiguous_reason = "ambiguous_order_export"
                break
            seen_coords.add((it, idx))
            seen_iters.add(it)
            prev_iter = it

        if ambiguous_reason is not None:
            rejections.append(Rejection(winner_path, traj_id, "", ambiguous_reason))
            continue

        eb = winner_obj.get("eval_breakdown") if isinstance(winner_obj.get("eval_breakdown"), Mapping) else {}
        term_reason = str(eb.get("termination_reason") or "").strip()
        if term_reason == "completed" and (
            not str(winner_obj.get("x") or "").strip() or not str(winner_obj.get("y") or "").strip()
        ):
            rejections.append(Rejection(winner_path, traj_id, "", "incomplete_export_snapshot"))
            continue

        quarantine_reason = "quarantined_live_export_no_training_consent"
        rejections.append(
            Rejection(
                winner_path,
                traj_id,
                "",
                quarantine_reason,
                f"privacy_level={winner_obj.get('privacy_level')!r} export_approved={winner_obj.get('export_approved')!r}",
            )
        )
        quarantined_exports.append({
            "trajectory_id": traj_id,
            "revision": winner_rev,
            "source_path": winner_path,
            "privacy_level": str(winner_obj.get("privacy_level") or ""),
            "export_approved": bool(winner_obj.get("export_approved")),
            "reason": quarantine_reason,
        })

    return quarantined_exports, rejections, input_files


def _certify_record(
    raw: Mapping[str, Any],
    certificate: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None, str]:
    task_id = str(raw.get("task_id") or "").strip()
    parent_raw = raw.get("parent_task_id")
    parent_task_id = str(parent_raw or "").strip()
    if not task_id:
        return None, "uncertified_task", "missing task_id"
    if parent_raw is not None and not parent_task_id:
        return None, "invalid_parent_lineage", "empty parent_task_id"

    quarantined = set(certificate.get("quarantined_task_ids") or []) | set(QUARANTINED_TASK_IDS)
    if task_id in quarantined or (parent_task_id and parent_task_id in quarantined):
        return None, "quarantined_task", (parent_task_id or task_id)

    assignments = certificate.get("assignments") or {}
    try:
        if parent_task_id:
            if parent_task_id == task_id:
                return None, "invalid_parent_lineage", f"self-parenting {task_id}"
            parent_record = {
                "task_id": parent_task_id,
                "instruction": str(raw.get("parent_instruction") or raw.get("instruction") or ""),
            }
            parent_entry = certify_task(parent_task_id, certificate, parent_record)
            # Prevent an already-certified task in another group/partition from stealing a parent's partition.
            if task_id in assignments:
                child_entry = assignments[task_id]
                if (
                    child_entry["group_id"] != parent_entry["group_id"]
                    or child_entry["partition"] != parent_entry["partition"]
                ):
                    return None, "conflicting_parent_lineage", (
                        f"task {task_id} ({child_entry['partition']}/{child_entry['group_id']}) "
                        f"conflicts with parent {parent_task_id} ({parent_entry['partition']}/{parent_entry['group_id']})"
                    )
            out = dict(parent_entry)
            out["parent_instruction_sha256"] = parent_entry["instruction_sha256"]
            return out, None, ""
        entry = certify_task(task_id, certificate, dict(raw))
        out = dict(entry)
        out["parent_instruction_sha256"] = None
        return out, None, ""
    except ValueError as exc:
        msg = str(exc)
        if "instruction mismatch" in msg.lower():
            return None, "instruction_mismatch", msg
        return None, "uncertified_task", msg


def build_dataset(
    *,
    certificate_path: Path | None = None,
    train_manifest_path: Path | None = None,
    rollout_dirs: Sequence[Path] = (),
    export_dirs: Sequence[Path] = (),
    out_dir: Path,
    source_cohort: str = "local_verified",
    allow_nonlocal_route: bool = False,
    require_verified_success: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Ingest certified harness rollouts and quarantined live exports deterministically."""
    if source_cohort not in ("local_verified", "historical_rescue"):
        raise ValueError(f"Invalid source_cohort={source_cohort!r}")
    if allow_nonlocal_route and source_cohort != "historical_rescue":
        raise ValueError("--allow-nonlocal-route is only permitted with --cohort historical_rescue")
    require_local_route = not allow_nonlocal_route

    if certificate_path is not None:
        certificate_path = assert_not_heldout_path(certificate_path, repo_root)
    if train_manifest_path is not None:
        train_manifest_path = assert_not_heldout_path(train_manifest_path, repo_root)
    certificate = load_certificate(
        certificate_path=certificate_path,
        train_manifest_path=train_manifest_path,
    )

    accepted_by_id: dict[tuple[str, str], dict[str, Any]] = {}
    conflicting_keys: set[tuple[str, str]] = set()
    rejections: list[Rejection] = []
    input_files: list[dict[str, Any]] = []
    seen_rollout_paths: set[Path] = set()

    for rdir in rollout_dirs:
        resolved_dir = assert_not_heldout_path(rdir, repo_root)
        if not resolved_dir.is_dir():
            rejections.append(Rejection(_rel_display_path(resolved_dir, repo_root), "", "", "missing_rollout_dir"))
            continue
        for file_path in list_rollout_json_paths(resolved_dir):
            resolved_file = assert_not_heldout_path(file_path, repo_root)
            if resolved_file in seen_rollout_paths:
                continue
            seen_rollout_paths.add(resolved_file)
            rel_path = _rel_display_path(resolved_file, repo_root)
            input_files.append({
                "path": rel_path,
                "sha256": _file_sha256(resolved_file),
                "bytes": resolved_file.stat().st_size,
            })
            try:
                raw = json.loads(resolved_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                rejections.append(Rejection(rel_path, "", "", "invalid_json", str(exc)))
                continue
            if not isinstance(raw, Mapping):
                rejections.append(Rejection(rel_path, "", "", "invalid_json", "root must be object"))
                continue

            task_id = str(raw.get("task_id") or "").strip()
            cert_entry, cert_err, cert_detail = _certify_record(raw, certificate)
            if cert_err is not None or cert_entry is None:
                rejections.append(Rejection(rel_path, task_id, task_id, cert_err or "uncertified_task", cert_detail))
                continue

            rec, rej = reconcile_harness_rollout(
                raw,
                source_path=rel_path,
                source_cohort=source_cohort,
                require_local_route=require_local_route,
                require_verified_success=require_verified_success,
            )
            if rej is not None or rec is None:
                rejections.append(rej or Rejection(rel_path, task_id, task_id, "reconciliation_failed"))
                continue

            rec["group_id"] = cert_entry["group_id"]
            rec["partition"] = cert_entry["partition"]
            rec["instruction_sha256"] = rec["actual_instruction_sha256"]
            rec["parent_instruction_sha256"] = cert_entry["parent_instruction_sha256"]

            key = (rec["task_id"], rec["record_id"])
            if key in conflicting_keys:
                rejections.append(Rejection(rel_path, rec["record_id"], rec["task_id"], "conflicting_duplicate_record"))
                continue
            if key in accepted_by_id:
                prev = accepted_by_id[key]
                prev_cmp = {k: v for k, v in prev.items() if k != "source_path"}
                cur_cmp = {k: v for k, v in rec.items() if k != "source_path"}
                if _canonical_json(prev_cmp) == _canonical_json(cur_cmp):
                    rejections.append(Rejection(rel_path, rec["record_id"], rec["task_id"], "duplicate_record_copy"))
                else:
                    del accepted_by_id[key]
                    conflicting_keys.add(key)
                    rejections.append(Rejection(prev["source_path"], prev["record_id"], prev["task_id"], "conflicting_duplicate_record"))
                    rejections.append(Rejection(rel_path, rec["record_id"], rec["task_id"], "conflicting_duplicate_record"))
                continue
            accepted_by_id[key] = rec

    quarantined_exports, export_rejections, export_files = ingest_exported_snapshots(
        export_dirs, repo_root=repo_root
    )
    rejections.extend(export_rejections)
    input_files.extend(export_files)

    accepted = sorted(
        accepted_by_id.values(),
        key=lambda r: (r["partition"], r["group_id"], r["task_id"], r["record_id"]),
    )
    rejections.sort(key=lambda r: (r.source_path, r.record_id, r.reason))
    input_files.sort(key=lambda item: item["path"])
    quarantined_exports.sort(key=lambda item: (item["trajectory_id"], item["revision"], item["source_path"]))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    records_content = "".join(_canonical_json(rec) + "\n" for rec in accepted)
    records_path.write_text(records_content, encoding="utf-8")
    records_sha256 = hashlib.sha256(records_content.encode("utf-8")).hexdigest()

    part_task_counts = {p: 0 for p in PARTITIONS}
    part_groups: dict[str, set[str]] = {p: set() for p in PARTITIONS}
    bench_counts: Counter[str] = Counter()
    cohort_counts: Counter[str] = Counter()
    for rec in accepted:
        p = rec["partition"]
        part_task_counts[p] += 1
        part_groups[p].add(rec["group_id"])
        bench_counts[rec["benchmark"]] += 1
        cohort_counts[rec["source_cohort"]] += 1

    rej_counts = Counter(r.reason for r in rejections)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "source_cohort": source_cohort,
        "require_local_route": require_local_route,
        "require_verified_success": require_verified_success,
        "certificate_sha256": certificate["certificate_sha256"],
        "train_manifest_sha256": certificate["manifest_sha256"],
        "quarantined_task_ids": list(certificate["quarantined_task_ids"]),
        "input_file_count": len(input_files),
        "input_files": input_files,
        "records_jsonl": "records.jsonl",
        "records_jsonl_sha256": records_sha256,
        "accepted_count": len(accepted),
        "rejected_count": len(rejections),
        "quarantined_exports_count": len(quarantined_exports),
        "partition_task_counts": part_task_counts,
        "partition_group_counts": {p: len(part_groups[p]) for p in PARTITIONS},
        "benchmark_counts": dict(sorted(bench_counts.items())),
        "source_cohort_counts": dict(sorted(cohort_counts.items())),
        "rejection_reason_counts": dict(sorted(rej_counts.items())),
        "quarantined_exports": quarantined_exports,
        "rejected_records": [r.to_dict() for r in rejections],
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build certified, provenance-checked dataset manifests for eval/peso.")
    parser.add_argument("--train-manifest", default=None, help="Path to train_pool.json manifest.")
    parser.add_argument("--certificate", default=None, help="Path to train-allowlist-v1 certificate JSON.")
    parser.add_argument("--rollout-dir", action="append", default=[], help="Harness rollout batch directory (repeatable).")
    parser.add_argument("--export-dir", action="append", default=[], help="Exported Bob snapshot directory (quarantined).")
    parser.add_argument("--out-dir", required=True, help="Output directory for records.jsonl and dataset_manifest.json.")
    parser.add_argument("--cohort", default="local_verified", choices=["local_verified", "historical_rescue"])
    parser.add_argument("--allow-nonlocal-route", action="store_true", help="Permit missing model_route (historical_rescue only).")
    parser.add_argument("--require-verified-success", action="store_true", help="Require domain-verified success (resolved=True for SWE).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.train_manifest and not args.certificate:
        parser.error("At least one of --train-manifest or --certificate is required")
    manifest = build_dataset(
        certificate_path=Path(args.certificate) if args.certificate else None,
        train_manifest_path=Path(args.train_manifest) if args.train_manifest else None,
        rollout_dirs=[Path(p) for p in args.rollout_dir],
        export_dirs=[Path(p) for p in args.export_dir],
        out_dir=Path(args.out_dir),
        source_cohort=args.cohort,
        allow_nonlocal_route=args.allow_nonlocal_route,
        require_verified_success=args.require_verified_success,
    )
    print(json.dumps({
        "accepted_count": manifest["accepted_count"],
        "rejected_count": manifest["rejected_count"],
        "quarantined_exports_count": manifest["quarantined_exports_count"],
        "records_jsonl_sha256": manifest["records_jsonl_sha256"],
        "partition_task_counts": manifest["partition_task_counts"],
        "partition_group_counts": manifest["partition_group_counts"],
        "rejection_reason_counts": manifest["rejection_reason_counts"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
