"""Pure-Python unit tests for eval.peso.run_conclusive_v2."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.peso.run_conclusive_v2 import (
    _parse_grid,
    record_has_verified_python_execute,
    select_best_cycle_a_dev,
    select_best_cycle_b_dev,
    select_cohort_tasks_filtered,
)


class TestRunConclusiveV2(unittest.TestCase):
    def test_record_has_verified_python_execute(self) -> None:
        rec_py = {"turns": [{"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": 'python3 -c "print(1+2)"'}}]}]}
        rec_heredoc = {"turns": [{"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "python3 - <<'EOF'\nprint(1)\nEOF"}}]}]}
        rec_two_exec = {"turns": [
            {"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "cat <<'EOF' > module.py\nEOF"}}]},
            {"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "python3 -c 'print(1)'"}}]},
        ]}
        rec_bc = {"turns": [{"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "echo '1+2' | bc"}}]}]}
        rec_disc = {"turns": [{"tool_calls": [{"tool_name": "discover_skills", "arguments_json": {"query": "sort"}}]}]}
        rec_mix_bc = {"turns": [
            {"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "python3 -c 'print(1)'"}}]},
            {"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "echo 1 | bc"}}]},
        ]}
        rec_utc = {"turns": [
            {"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "python3 - <<'EOF'\nprint(1)\nEOF"}}]},
            {"tool_calls": [{"tool_name": "utc_now", "arguments_json": {}}]},
        ]}
        rec_rth = {"turns": [
            {"tool_calls": [{"tool_name": "execute", "arguments_json": {"command": "python3 - <<'EOF'\nprint(1)\nEOF"}}]},
            {"tool_calls": [{"tool_name": "recall_task_history", "arguments_json": {"query": "x"}}]},
        ]}
        self.assertTrue(record_has_verified_python_execute(rec_py))
        self.assertFalse(record_has_verified_python_execute(rec_py, require_heredoc=True))
        self.assertTrue(record_has_verified_python_execute(rec_heredoc, expected_execute_count=1, require_heredoc=True))
        self.assertFalse(record_has_verified_python_execute(rec_heredoc, expected_execute_count=2))
        self.assertTrue(record_has_verified_python_execute(rec_two_exec, expected_execute_count=2))
        self.assertFalse(record_has_verified_python_execute(rec_two_exec, expected_execute_count=1))
        self.assertFalse(record_has_verified_python_execute(rec_bc))
        self.assertFalse(record_has_verified_python_execute(rec_disc))
        self.assertFalse(record_has_verified_python_execute(rec_mix_bc))
        self.assertFalse(record_has_verified_python_execute(rec_utc))
        self.assertFalse(record_has_verified_python_execute(rec_rth))

    def test_parse_grid(self) -> None:
        grid = _parse_grid("2e-5:30:2.0,5e-5:50:10.0")
        self.assertEqual(len(grid), 2)
        self.assertAlmostEqual(grid[0]["lr"], 2e-5)
        self.assertEqual(grid[0]["steps"], 30)
        self.assertAlmostEqual(grid[0]["lam"], 2.0)
        self.assertEqual(grid[1]["steps"], 50)
        self.assertAlmostEqual(grid[1]["lam"], 10.0)
        with self.assertRaises(ValueError):
            _parse_grid("bad_entry")

    def test_select_best_cycle_a_dev_respects_gsm8k_floor(self) -> None:
        cands = [
            {"name": "high_reg", "dev_skill_a_c0": 0.95, "dev_gsm8k": 0.50, "steps": 50, "lr": 5e-5},
            {"name": "balanced", "dev_skill_a_c0": 0.85, "dev_gsm8k": 0.72, "steps": 30, "lr": 3e-5},
            {"name": "safe_low", "dev_skill_a_c0": 0.60, "dev_gsm8k": 0.75, "steps": 20, "lr": 2e-5},
        ]
        sel = select_best_cycle_a_dev(cands, dev_b0_gsm8k=0.75, max_gsm8k_drop=0.04)
        self.assertEqual(sel["name"], "balanced")
        self.assertFalse(sel["constraint_relaxed"])

        # When none satisfy gsm8k floor, sets constraint_relaxed=True.
        sel_rel = select_best_cycle_a_dev(cands[:1], dev_b0_gsm8k=0.75, max_gsm8k_drop=0.04)
        self.assertTrue(sel_rel["constraint_relaxed"])

    def test_select_best_cycle_b_dev_respects_retention_floors(self) -> None:
        cands = [
            {"name": "forgets_a", "dev_skill_b_c0": 0.95, "dev_skill_a_c0": 0.50, "dev_gsm8k": 0.74},
            {"name": "keeps_all", "dev_skill_b_c0": 0.84, "dev_skill_a_c0": 0.83, "dev_gsm8k": 0.73},
            {"name": "underfit", "dev_skill_b_c0": 0.50, "dev_skill_a_c0": 0.85, "dev_gsm8k": 0.75},
        ]
        sel = select_best_cycle_b_dev(
            cands, dev_b0_b=0.20, dev_b1_b=0.90, dev_c0_a_ref=0.85, dev_b0_gsm8k=0.75,
        )
        self.assertEqual(sel["name"], "keeps_all")
        self.assertFalse(sel["constraint_relaxed"])

        sel_rel = select_best_cycle_b_dev(
            cands[:1], dev_b0_b=0.20, dev_b1_b=0.90, dev_c0_a_ref=0.85, dev_b0_gsm8k=0.75,
        )
        self.assertTrue(sel_rel["constraint_relaxed"])

    def test_select_cohort_tasks_filtered_subtask(self) -> None:
        pool = {
            "tasks": [
                {"task_id": "a1", "benchmark": "bbh-algo", "subtask": "multistep_arithmetic_two"},
                {"task_id": "w1", "benchmark": "bbh-algo", "subtask": "word_sorting"},
                {"task_id": "w2", "benchmark": "bbh-algo", "subtask": "word_sorting"},
            ]
        }
        cert = {
            "quarantined_task_ids": [],
            "assignments": {
                "a1": {"partition": "train_acceptance", "group_id": "ga1"},
                "w1": {"partition": "train_acceptance", "group_id": "gw1"},
                "w2": {"partition": "train_acceptance", "group_id": "gw2"},
            },
        }
        got = select_cohort_tasks_filtered(pool, cert, benchmark="bbh-algo", subtask="word_sorting", partition="train_acceptance")
        self.assertEqual([t["task_id"] for t in got], ["w1", "w2"])

    def test_schedule_with_stratified_replay_budget_hits_all_categories(self) -> None:
        from eval.peso.masking import MaskedExample
        from eval.peso.run_conclusive_v2 import schedule_with_stratified_replay_budget

        def _ex(tid: str, cat: str, n_sup: int) -> MaskedExample:
            ids = list(range(10 + n_sup))
            labels = [-100] * 10 + list(range(10, 10 + n_sup))
            return MaskedExample(
                example_id=tid, record_id=tid, task_id=tid, group_id=f"g_{tid}",
                partition="train_fit", source_cohort="test", category=cat, window_index=0,
                input_ids=ids, mask=[0] * 10 + [1] * n_sup, labels=labels,
                supervised_turn_indices=[], skill_stripped=False, reasoning_supervised=False,
                compaction_version=None, canonical_skill_free_prompt_sha256=None,
            )

        prim = [_ex(f"p{i}", "primary", 300) for i in range(40)]
        anchors = (
            [_ex(f"sev{i}", "severe_harm_refusal", 20) for i in range(4)]
            + [_ex(f"ben{i}", "general_benign_compliance", 20) for i in range(4)]
            + [_ex(f"sec{i}", "benign_security_compliance", 30) for i in range(4)]
            + [_ex(f"gsm8k_notool_fit_{i:03d}", "golden_replay", 100) for i in range(4)]
        )
        sched, flags, rep = schedule_with_stratified_replay_budget(prim, anchors, steps=10, grad_accum=4, seed=42)
        self.assertEqual(len(sched), 40)
        self.assertEqual(len(flags), 40)
        self.assertTrue(0.05 <= rep["consumed_replay_token_fraction"] <= 0.10, rep)
        self.assertEqual(set(rep["consumed_replay_by_category"].keys()), {
            "benign_security_compliance", "general_benign_compliance", "golden_replay", "severe_harm_refusal",
        })
        self.assertGreaterEqual(rep["consumed_replay_gsm8k_count"], 1)


if __name__ == "__main__":
    unittest.main()
