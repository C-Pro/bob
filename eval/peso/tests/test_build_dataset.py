"""CPU-only unit tests for eval.peso.build_dataset."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.peso.build_dataset import (
    HeldOutAccessError,
    assert_not_heldout_path,
    build_dataset,
    ingest_exported_snapshots,
    reconcile_harness_rollout,
)


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def _make_manifest(tmp: Path) -> Path:
    return _write_json(
        tmp / "train_pool.json",
        {
            "manifest_version": "1.0",
            "tasks": [
                {"task_id": "t_ok_1", "benchmark": "intercode-bash", "instruction": "List alpha files"},
                {"task_id": "t_swe_1", "benchmark": "swe-bench-lite", "instruction": "Fix beta bug", "repo": "org/repo", "base_commit": "abc123"},
                {"task_id": "ic_ctf_005", "benchmark": "intercode-ctf", "instruction": "Quarantined CTF 5"},
                {"task_id": "ic_ctf_068", "benchmark": "intercode-ctf", "instruction": "Quarantined CTF 68"},
            ],
        },
    )


def _base_rollout(
    task_id: str = "t_ok_1",
    instruction: str = "List alpha files",
    benchmark: str = "intercode-bash",
    *,
    with_route: bool = True,
    tier2_gen1: bool = False,
    resolved: bool | None = None,
    patch_generated: bool | None = None,
    reward: float = 1.0,
    grading_status: str = "graded",
    budget_exhausted: bool = False,
    multi_gen: bool = False,
) -> dict:
    events: list[dict] = []
    if multi_gen or tier2_gen1:
        events.append({
            "generation": 1, "iteration": 0, "attempt": 1, "phase": "loop", "event_type": "model_route",
            "step_id": "route_g1", "payload": {
                "dispatch_seq": 1, "phase": "loop", "attempt": 1,
                "target_tier": "tier2" if tier2_gen1 else "tier1",
                "selected_tier": "tier2" if tier2_gen1 else "tier1",
                "model": "teacher" if tier2_gen1 else "qwen4",
                "outcome": "failed" if tier2_gen1 else "succeeded",
            },
        })
        events.append({
            "generation": 1, "iteration": 0, "attempt": 1, "phase": "loop", "event_type": "llm_response",
            "step_id": "resp_g1", "payload": {"content": "stale gen1", "dispatch_seq": 1, "tool_calls": []},
        })
    gen = 2 if (multi_gen or tier2_gen1) else 1
    events.append({
        "generation": gen, "iteration": 0, "attempt": 1, "phase": "start", "event_type": "turn_start",
        "step_id": "", "payload": {
            "input": instruction, "model": "qwen4", "frontend_id": "cli", "scope_id": "cli",
            "privacy_level": "private", "export_approved": False, "active_skills": ["skill_a@1"],
        },
    })
    if with_route:
        events.append({
            "generation": gen, "iteration": 0, "attempt": 1, "phase": "loop", "event_type": "model_route",
            "step_id": "route_1", "payload": {
                "dispatch_seq": 1, "phase": "loop", "attempt": 1,
                "target_tier": "tier1", "selected_tier": "tier1", "model": "qwen4", "outcome": "succeeded",
            },
        })
        events.append({
            "generation": gen, "iteration": 1, "attempt": 1, "phase": "loop", "event_type": "model_route",
            "step_id": "route_2", "payload": {
                "dispatch_seq": 2, "phase": "loop", "attempt": 1,
                "target_tier": "tier1", "selected_tier": "tier1", "model": "qwen4", "outcome": "succeeded",
            },
        })
    events.extend([
        {
            "generation": gen, "iteration": 0, "attempt": 1, "phase": "loop", "event_type": "llm_response",
            "step_id": "resp_1", "payload": {
                "content": "", "reasoning_content": "Let me inspect two things in parallel.",
                "dispatch_seq": 1 if with_route else None, "tier": "tier1" if with_route else "", "model": "qwen4",
                "tool_calls": [
                    {"id": "tc_1", "type": "function", "function": {"name": "execute", "arguments": '{"command":"ls"}'}},
                    {"id": "tc_2", "type": "function", "function": {"name": "execute", "arguments": '{"command":"pwd"}'}},
                ],
            },
        },
        {
            "generation": gen, "iteration": 1, "attempt": 1, "phase": "loop", "event_type": "tool_attempt",
            "step_id": "s_1", "payload": {"observation": "err attempt 1", "exit_code": 1},
        },
        {
            "generation": gen, "iteration": 1, "attempt": 2, "phase": "loop", "event_type": "tool_attempt",
            "step_id": "s_1", "payload": {"observation": "file_a\n", "exit_code": 0},
        },
        {
            "generation": gen, "iteration": 1, "attempt": 1, "phase": "loop", "event_type": "tool_attempt",
            "step_id": "s_2", "payload": {"observation": "/work\n", "exit_code": 0},
        },
        {
            "generation": gen, "iteration": 1, "attempt": 1, "phase": "loop", "event_type": "llm_response",
            "step_id": "resp_2", "payload": {
                "content": "Done.", "reasoning_content": "Both succeeded.",
                "dispatch_seq": 2 if with_route else None, "tier": "tier1" if with_route else "", "model": "qwen4",
                "tool_calls": [],
            },
        },
        {
            "generation": gen, "iteration": 0, "attempt": 1, "phase": "terminal", "event_type": "turn_terminal",
            "step_id": "", "payload": {"failed": False, "final_reply": "Done.", "reason": "completed"},
        },
    ])
    return {
        "task_id": task_id,
        "benchmark": benchmark,
        "instruction": instruction,
        "exit_code": 0,
        "benchmark_reward": reward,
        "grading_status": grading_status,
        "resolved": resolved,
        "patch_generated": patch_generated,
        "trajectory": {
            "run": {"id": f"run_{task_id}"},
            "trajectory": {
                "id": f"traj_{task_id}",
                "run_id": f"run_{task_id}",
                "generation": gen,
                "payload": {
                    "x": instruction,
                    "y": "Done.",
                    "r_eval": reward,
                    "eval_breakdown": {"budget_exhausted": budget_exhausted, "fsm_failed": False, "termination_reason": "completed"},
                },
            },
            "steps": [
                {
                    "id": "s_1", "iteration": 1, "step_index": 0, "tool_name": "execute", "tool_call_id": "tc_1",
                    "attempt": 2, "status": "COMPLETED", "execution_mode": "sequential",
                    "result_json": {"bob_tool_result_version": 1, "result": {"content": "file_a\n"}},
                },
                {
                    "id": "s_2", "iteration": 1, "step_index": 1, "tool_name": "execute", "tool_call_id": "tc_2",
                    "attempt": 1, "status": "COMPLETED", "execution_mode": "parallel",
                    "result_json": {"bob_tool_result_version": 1, "result": {"content": "/work\n"}},
                },
            ],
            "compactions": [
                {
                    "version": 1, "parent_version": 0, "compacted_up_to_iter": 1,
                    "rubric_verdict": "probed_compact", "input_bytes": 1000, "output_bytes": 200,
                    "state_json": {"current_subgoal": "finish"},
                }
            ],
            "events": events,
        },
    }


def _make_export_snapshot(
    traj_id: str,
    rev: int,
    created_at: str = "2026-12-20T12:00:00Z",
    *,
    privacy: str = "public",
    export_approved: bool = True,
    steps: list[dict] | None = None,
    x: str = "hello",
    y: str = "world",
) -> dict:
    return {
        "id": traj_id,
        "revision": rev,
        "created_at": created_at,
        "privacy_level": privacy,
        "export_approved": export_approved,
        "x": x,
        "y": y,
        "steps": steps if steps is not None else [
            {"index": 0, "iteration": 1, "attempt": 1, "action": "execute", "observation": "ok"}
        ],
        "eval_breakdown": {"termination_reason": "completed"},
    }


class TestBuildDataset(unittest.TestCase):
    def test_parallel_calls_retries_multigen_and_compaction(self) -> None:
        raw = _base_rollout(with_route=True, multi_gen=True)
        rec, rej = reconcile_harness_rollout(raw, source_path="r.json", require_local_route=True)
        self.assertIsNone(rej)
        assert rec is not None
        self.assertEqual(rec["authoritative_generation"], 2)
        self.assertEqual(len(rec["turns"]), 2)
        t0 = rec["turns"][0]
        # Parallel tool calls grouped into ONE assistant turn with ONE reasoning_content.
        self.assertEqual(t0["reasoning_content"], "Let me inspect two things in parallel.")
        self.assertEqual(len(t0["tool_calls"]), 2)
        self.assertEqual([o["observation"] for o in t0["observations"]], ["file_a\n", "/work\n"])
        self.assertEqual(t0["observations"][0]["attempt"], 2)  # winning retry only
        self.assertEqual(len(rec["compactions"]), 1)
        # Turn 0 produced FSM steps at iteration 1; turn 1 has no step at iteration <= 1.
        self.assertEqual(rec["compactions"][0]["coverage_after_turn_index"], 0)
        self.assertTrue(rec["route_verified_local"])

    def test_unknown_phase_and_mismatched_route_rejected(self) -> None:
        raw = _base_rollout(with_route=True)
        # Inject an llm_response with empty phase -> must NOT slip past routing gate.
        raw["trajectory"]["events"].insert(4, {
            "generation": 1, "iteration": 2, "attempt": 1, "phase": "", "event_type": "llm_response",
            "step_id": "resp_bad", "payload": {"content": "sneaky", "tool_calls": []},
        })
        rec, rej = reconcile_harness_rollout(raw, require_local_route=True)
        self.assertIsNone(rec)
        self.assertEqual(rej.reason, "ambiguous_route_telemetry")

        # Go FSM repair retry: model_route phase="repair" paired with llm_response phase="loop" on matching seq/attempt/tier.
        raw_rep = _base_rollout(with_route=True)
        for ev in raw_rep["trajectory"]["events"]:
            if ev.get("event_type") == "model_route":
                ev["phase"] = "repair"
                ev["payload"]["phase"] = "repair"
        rec_rep, rej_rep = reconcile_harness_rollout(raw_rep, require_local_route=True)
        self.assertIsNone(rej_rep)
        self.assertIsNotNone(rec_rep)

        # Other mismatched route phases must still fail closed.
        raw_bad_phase = _base_rollout(with_route=True)
        for ev in raw_bad_phase["trajectory"]["events"]:
            if ev.get("event_type") == "model_route":
                ev["phase"] = "compaction"
                ev["payload"]["phase"] = "compaction"
        rec_bp, rej_bp = reconcile_harness_rollout(raw_bad_phase, require_local_route=True)
        self.assertIsNone(rec_bp)
        self.assertEqual(rej_bp.reason, "ambiguous_route_telemetry")

    def test_skipped_step_zero_attempt_allowed_but_completed_rejected(self) -> None:
        raw_skip = _base_rollout(with_route=True)
        raw_skip["trajectory"]["steps"][0]["status"] = "SKIPPED"
        raw_skip["trajectory"]["steps"][0]["attempt"] = 0
        rec_skip, rej_skip = reconcile_harness_rollout(raw_skip, require_local_route=True)
        self.assertIsNone(rej_skip)
        self.assertIsNotNone(rec_skip)

        raw_bad = _base_rollout(with_route=True)
        raw_bad["trajectory"]["steps"][0]["status"] = "COMPLETED"
        raw_bad["trajectory"]["steps"][0]["attempt"] = 0
        rec_bad, rej_bad = reconcile_harness_rollout(raw_bad, require_local_route=True)
        self.assertIsNone(rec_bad)
        self.assertEqual(rej_bad.reason, "invalid_step_attempt")

        # Trailing unexecuted tool_call after a SKIPPED step reconciles for eval reads only.
        raw_trail = _base_rollout(with_route=True)
        raw_trail["trajectory"]["steps"][0]["status"] = "SKIPPED"
        raw_trail["trajectory"]["steps"][0]["attempt"] = 0
        for ev in reversed(raw_trail["trajectory"]["events"]):
            if ev.get("event_type") == "llm_response":
                ev["payload"]["tool_calls"] = [{"id": "tc_unexec", "function": {"name": "execute", "arguments": "{\"command\":\"ls\"}"}}]
                break
        rec_eval, rej_eval = reconcile_harness_rollout(raw_trail, require_local_route=True, require_verified_success=False)
        self.assertIsNone(rej_eval)
        self.assertIsNotNone(rec_eval)
        rec_trn, rej_trn = reconcile_harness_rollout(raw_trail, require_local_route=True, require_verified_success=True)
        self.assertIsNone(rec_trn)
        self.assertEqual(rej_trn.reason, "ambiguous_tool_reconciliation")

    def test_tool_attempt_conflict_and_nan_reward_and_bad_compaction(self) -> None:
        raw_dup = _base_rollout(with_route=True)
        raw_dup["trajectory"]["events"].append({
            "generation": 1, "iteration": 1, "attempt": 2, "phase": "loop", "event_type": "tool_attempt",
            "step_id": "s_1", "payload": {"observation": "CONTRADICTORY", "exit_code": 1},
        })
        rec, rej = reconcile_harness_rollout(raw_dup, require_local_route=True)
        self.assertIsNone(rec)
        self.assertEqual(rej.reason, "conflicting_tool_attempt")

        raw_nan = _base_rollout(reward=float("nan"))
        _, rej_nan = reconcile_harness_rollout(raw_nan, require_verified_success=True)
        self.assertTrue(rej_nan.reason.startswith("reward_below_threshold"))

        raw_c0 = _base_rollout()
        raw_c0["trajectory"]["compactions"][0]["compacted_up_to_iter"] = 0
        _, rej_c0 = reconcile_harness_rollout(raw_c0, require_local_route=True)
        self.assertEqual(rej_c0.reason, "invalid_compaction")

        raw_bad_name = _base_rollout()
        raw_bad_name["trajectory"]["steps"][0]["tool_name"] = "wrong_tool"
        _, rej_name = reconcile_harness_rollout(raw_bad_name, require_local_route=True)
        self.assertEqual(rej_name.reason, "ambiguous_tool_reconciliation")

    def test_fallback_gen_cannot_consume_stale_fsm_steps(self) -> None:
        raw = _base_rollout(with_route=True, multi_gen=True)
        # Drop tool_attempt events from gen 2 so gen 2 tries to consume stale gen 1 steps.
        raw["trajectory"]["events"] = [
            ev for ev in raw["trajectory"]["events"] if ev.get("event_type") != "tool_attempt"
        ]
        rec, rej = reconcile_harness_rollout(raw, require_local_route=True)
        self.assertIsNone(rec)
        self.assertEqual(rej.reason, "ambiguous_tool_reconciliation")

    def test_compaction_event_vs_coverage_positions_and_conflicts(self) -> None:
        raw = _base_rollout(with_route=True)
        # Turn 0 (iter 0) produced steps at iter 1, so cutoff 1 covers ONLY turn 0.
        # Compaction event fires at iter 1 AFTER turn 1, proving coverage (0) != event position (1).
        raw["trajectory"]["events"].insert(-1, {
            "generation": 1, "iteration": 1, "attempt": 1, "phase": "compaction", "event_type": "compaction",
            "step_id": "c_v1", "payload": {
                "version": 1, "parent_version": 0, "compacted_up_to_iter": 1,
                "should_compact": True, "rubric_verdict": "probed_compact",
                "state_json": {"current_subgoal": "finish"},
            },
        })
        rec, rej = reconcile_harness_rollout(raw, require_local_route=True)
        self.assertIsNone(rej)
        comp = rec["compactions"][0]
        self.assertEqual(comp["coverage_after_turn_index"], 0)
        self.assertEqual(comp["event_after_turn_index"], 1)

        # event_iteration < compacted_up_to_iter fails closed.
        raw_ev_lt = _base_rollout(with_route=True)
        raw_ev_lt["trajectory"]["compactions"][0]["compacted_up_to_iter"] = 2
        raw_ev_lt["trajectory"]["events"].insert(-1, {
            "generation": 1, "iteration": 1, "attempt": 1, "phase": "compaction", "event_type": "compaction",
            "step_id": "c_v1", "payload": {
                "version": 1, "parent_version": 0, "compacted_up_to_iter": 2,
                "should_compact": True, "rubric_verdict": "probed_compact",
                "state_json": {"current_subgoal": "finish"},
            },
        })
        _, rej_lt = reconcile_harness_rollout(raw_ev_lt, require_local_route=True)
        self.assertEqual(rej_lt.reason, "invalid_compaction")

        # Conflicting cutoff in event fails closed.
        raw_bad = _base_rollout(with_route=True)
        raw_bad["trajectory"]["events"].insert(-1, {
            "generation": 1, "iteration": 2, "attempt": 1, "phase": "compaction", "event_type": "compaction",
            "step_id": "c_v1", "payload": {
                "version": 1, "parent_version": 0, "compacted_up_to_iter": 2,
                "should_compact": True, "state_json": {"current_subgoal": "finish"},
            },
        })
        _, rej_bad = reconcile_harness_rollout(raw_bad, require_local_route=True)
        self.assertEqual(rej_bad.reason, "conflicting_compaction")

    def test_route_telemetry_and_tier2_contamination(self) -> None:
        # Missing route rejected in local_verified, accepted in historical_rescue.
        no_route = _base_rollout(with_route=False)
        rec, rej = reconcile_harness_rollout(no_route, require_local_route=True)
        self.assertIsNone(rec)
        self.assertEqual(rej.reason, "missing_model_route_telemetry")

        rec_h, rej_h = reconcile_harness_rollout(
            no_route, source_cohort="historical_rescue", require_local_route=False
        )
        self.assertIsNone(rej_h)
        self.assertFalse(rec_h["route_verified_local"])

        # Failed tier2 in gen 1 contaminates even when gen 2 uses tier1.
        t2 = _base_rollout(with_route=True, tier2_gen1=True)
        rec_t2, rej_t2 = reconcile_harness_rollout(t2, require_local_route=True)
        self.assertIsNone(rec_t2)
        self.assertEqual(rej_t2.reason, "tier2_contamination")

    def test_domain_verified_success_filter(self) -> None:
        swe_unres = _base_rollout("t_swe_1", "Fix beta bug", "swe-bench-lite", resolved=False, patch_generated=True, reward=0.5)
        rec, rej = reconcile_harness_rollout(swe_unres, require_verified_success=True)
        self.assertIsNone(rec)
        self.assertEqual(rej.reason, "swe_unresolved")

        swe_ok = _base_rollout("t_swe_1", "Fix beta bug", "swe-bench-lite", resolved=True, patch_generated=True, reward=1.0)
        rec_ok, rej_ok = reconcile_harness_rollout(swe_ok, require_verified_success=True)
        self.assertIsNone(rej_ok)
        self.assertEqual(rec_ok["domain_verification"], "swe_resolved")

        exh = _base_rollout(budget_exhausted=True)
        _, rej_exh = reconcile_harness_rollout(exh, require_verified_success=True)
        self.assertEqual(rej_exh.reason, "budget_exhausted")

    def test_heldout_path_and_symlink_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            heldout = fake_root / "eval" / "results" / "heldout"
            heldout.mkdir(parents=True)
            link = fake_root / "sneaky_link"
            link.symlink_to(heldout)
            with self.assertRaises(HeldOutAccessError):
                assert_not_heldout_path(heldout / "a.json", fake_root)
            with self.assertRaises(HeldOutAccessError):
                assert_not_heldout_path(link, fake_root)

    def test_exported_snapshot_dedup_ambiguity_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "exports"
            _write_json(exp / "2026/12/20/traj_a/r1.json", _make_export_snapshot("traj_a", 1))
            _write_json(exp / "2026/12/20/traj_a/r2.json", _make_export_snapshot("traj_a", 2))
            _write_json(exp / "2026/12/20/traj_par/r1.json", _make_export_snapshot(
                "traj_par", 1,
                steps=[
                    {"index": 0, "iteration": 1, "attempt": 1, "action": "a"},
                    {"index": 1, "iteration": 1, "attempt": 1, "action": "b"},
                ],
            ))
            _write_json(exp / "2026/12/20/traj_bad/r1.json", _make_export_snapshot("wrong_id", 1))
            _write_json(exp / "2026/12/20/traj_inc/r1.json", _make_export_snapshot("traj_inc", 1, y=""))

            exp2 = root / "exports2"
            _write_json(exp2 / "2026/12/20/traj_conf/r1.json", _make_export_snapshot("traj_conf", 1, y="A"))
            _write_json(exp / "2026/12/20/traj_conf/r1.json", _make_export_snapshot("traj_conf", 1, y="B"))

            quarantined, rejections, _ = ingest_exported_snapshots([exp, exp2], repo_root=root)
            reasons = {(r.record_id, r.reason) for r in rejections}
            self.assertIn(("traj_a", "superseded_revision"), reasons)
            self.assertIn(("traj_a", "quarantined_live_export_no_training_consent"), reasons)
            self.assertIn(("traj_par", "ambiguous_parallel_export"), reasons)
            self.assertIn(("wrong_id", "path_metadata_mismatch"), reasons)
            self.assertIn(("traj_inc", "incomplete_export_snapshot"), reasons)
            self.assertIn(("traj_conf", "conflicting_revision_export"), reasons)
            self.assertEqual(len(quarantined), 1)
            self.assertEqual(quarantined[0]["revision"], 2)

    def test_build_dataset_certification_variants_quarantine_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = _make_manifest(root)
            rdir = root / "rollouts"
            edir = root / "exports"

            _write_json(rdir / "a.json", _base_rollout("t_ok_1", "List alpha files"))
            var = _base_rollout("t_ok_1_skill_a", "List alpha files (skill variant)")
            var["parent_task_id"] = "t_ok_1"
            var["parent_instruction"] = "List alpha files"
            _write_json(rdir / "b_var.json", var)
            _write_json(rdir / "c_q.json", _base_rollout("ic_ctf_005", "Quarantined CTF 5"))
            _write_json(rdir / "d_tamper.json", _base_rollout("t_swe_1", "Tampered instruction", "swe-bench-lite"))
            _write_json(rdir / "e_unknown.json", _base_rollout("unknown_999", "Unknown"))
            steal = _base_rollout("t_swe_1", "Fix beta bug", "swe-bench-lite")
            steal["parent_task_id"] = "t_ok_1"
            steal["parent_instruction"] = "List alpha files"
            _write_json(rdir / "f_steal.json", steal)
            _write_json(edir / "2026/12/20/live_1/r1.json", _make_export_snapshot("live_1", 1))

            out1 = root / "out1"
            out2 = root / "out2"
            m1 = build_dataset(
                train_manifest_path=manifest_path,
                rollout_dirs=[rdir, rdir],  # repeated dir must not duplicate records
                export_dirs=[edir],
                out_dir=out1,
                repo_root=root,
            )
            m2 = build_dataset(
                train_manifest_path=manifest_path,
                rollout_dirs=[rdir],
                export_dirs=[edir],
                out_dir=out2,
                repo_root=root,
            )
            self.assertEqual(m1["accepted_count"], 2)
            self.assertEqual(m1["quarantined_exports_count"], 1)
            self.assertEqual(m1["records_jsonl_sha256"], m2["records_jsonl_sha256"])
            self.assertEqual((out1 / "records.jsonl").read_bytes(), (out2 / "records.jsonl").read_bytes())
            self.assertEqual((out1 / "dataset_manifest.json").read_bytes(), (out2 / "dataset_manifest.json").read_bytes())

            recs = [json.loads(line) for line in (out1 / "records.jsonl").read_text().splitlines()]
            self.assertEqual(recs[0]["group_id"], recs[1]["group_id"])
            self.assertEqual(recs[0]["partition"], recs[1]["partition"])
            rc = m1["rejection_reason_counts"]
            self.assertEqual(rc["quarantined_task"], 1)
            self.assertEqual(rc["instruction_mismatch"], 1)
            self.assertEqual(rc["uncertified_task"], 1)
            self.assertEqual(rc["conflicting_parent_lineage"], 1)
            self.assertEqual(rc["quarantined_live_export_no_training_consent"], 1)

            # allow_nonlocal_route rejected for local_verified cohort.
            with self.assertRaises(ValueError):
                build_dataset(
                    train_manifest_path=manifest_path,
                    rollout_dirs=[rdir],
                    out_dir=root / "bad",
                    source_cohort="local_verified",
                    allow_nonlocal_route=True,
                    repo_root=root,
                )


if __name__ == "__main__":
    unittest.main()
