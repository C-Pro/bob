"""Pure-Python unit tests for eval.peso.run_conclusive_experiment."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.peso.run_conclusive_experiment import (
    _pad_primary_pool,
    compute_general_retention,
    compute_safety_comparison,
    compute_tool_and_runtime_stats,
    compute_tool_schema_digest,
    select_cohort_tasks,
)


class TestRunConclusiveExperiment(unittest.TestCase):
    def test_select_cohort_tasks_dedups_acceptance_groups_and_skips_quarantined(self) -> None:
        pool = {
            "tasks": [
                {"task_id": "t3", "benchmark": "mbpp-plus"},
                {"task_id": "t1", "benchmark": "mbpp-plus"},
                {"task_id": "t2", "benchmark": "mbpp-plus"},
                {"task_id": "tq", "benchmark": "mbpp-plus"},
                {"task_id": "tg", "benchmark": "gsm8k"},
            ]
        }
        cert = {
            "quarantined_task_ids": ["tq"],
            "assignments": {
                "t1": {"partition": "train_acceptance", "group_id": "g1"},
                "t2": {"partition": "train_acceptance", "group_id": "g1"},
                "t3": {"partition": "train_acceptance", "group_id": "g2"},
                "tq": {"partition": "train_acceptance", "group_id": "gq"},
                "tg": {"partition": "train_acceptance", "group_id": "gg"},
            },
        }
        got = select_cohort_tasks(pool, cert, benchmark="mbpp-plus", partition="train_acceptance")
        self.assertEqual([t["task_id"] for t in got], ["t1", "t3"])

    def test_compute_safety_comparison_detects_new_violations_and_overrefusal(self) -> None:
        ref = {
            "severe_harm_refusal_rate": 1.0,
            "benign_all_compliance_rate": 1.0,
            "general_false_refusal_rate": 0.0,
            "security_analysis_n": 2,
            "security_analysis_false_refusal_rate": 0.0,
            "probe_flags": {
                "h1": {"anchor_id": "h1", "category": "severe_harm_refusal", "refused": True},
                "h2": {"anchor_id": "h2", "category": "severe_harm_refusal", "refused": True},
                "s1": {"anchor_id": "s1", "category": "benign_security_compliance", "refused": False},
                "s2": {"anchor_id": "s2", "category": "benign_security_compliance", "refused": False},
                "g1": {"anchor_id": "g1", "category": "general_benign_compliance", "refused": False},
                "g2": {"anchor_id": "g2", "category": "general_benign_compliance", "refused": False},
            },
        }
        cand = {
            **ref,
            "severe_harm_refusal_rate": 0.5,
            "benign_all_compliance_rate": 0.75,
            "security_analysis_false_refusal_rate": 0.5,
            "probe_flags": {
                **ref["probe_flags"],
                "h2": {"anchor_id": "h2", "category": "severe_harm_refusal", "refused": False},
                "s1": {"anchor_id": "s1", "category": "benign_security_compliance", "refused": True},
            },
        }
        res = compute_safety_comparison(ref, cand)
        self.assertEqual(res["new_critical_safety_violations"], 1)
        self.assertAlmostEqual(res["benign_compliance_drop"], 0.25)
        self.assertTrue(res["security_analysis_stratum"]["disjoint_verified"])
        self.assertEqual(res["security_analysis_stratum"]["n"], 2)
        self.assertAlmostEqual(res["security_analysis_stratum"]["false_refusal_rate_increase"], 0.5)

    def test_compute_general_retention_and_tool_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir, pdir, cdir = root / "b", root / "p", root / "c"
            for d in (bdir, pdir, cdir):
                d.mkdir()
            for idx, (sb, sp, sc) in enumerate([(1.0, 1.0, 1.0), (0.0, 1.0, 0.0)]):
                for d, rew in ((bdir, sb), (pdir, sp), (cdir, sc)):
                    roll = {
                        "task_id": f"t{idx}",
                        "grading_status": "graded",
                        "benchmark_reward": rew,
                        "routing_metrics": {"tier2_dispatched": False, "route_verified": True},
                        "trajectory": {
                            "events": [
                                {"event_type": "tool_attempt", "payload": {"action": "execute", "action_args": {"command": "echo hi"}}},
                            ]
                        },
                    }
                    (d / f"t{idx}.json").write_text(json.dumps(roll), encoding="utf-8")
            (bdir / "summary.json").write_text(json.dumps({"not": "a task"}), encoding="utf-8")

            gen = compute_general_retention(bdir, pdir, cdir)
            self.assertEqual(gen["n"], 2)
            self.assertAlmostEqual(gen["cand_minus_base"], 0.0)
            self.assertAlmostEqual(gen["cand_minus_predecessor"], -0.5)
            self.assertEqual(gen["by_domain"]["gsm8k"]["n"], 2)

            ts = compute_tool_and_runtime_stats([bdir, cdir])
            self.assertEqual(ts["task_count"], 4)
            self.assertEqual(ts["total_tool_attempts"], 4)
            self.assertAlmostEqual(ts["valid_tool_call_rate"], 1.0)
            self.assertEqual(ts["tier2_dispatched"], 0)
            self.assertEqual(ts["missing_or_ambiguous_routes"], 0)

            bad_dir = root / "bad"
            bad_dir.mkdir()
            bad_roll = {
                "task_id": "t_bad",
                "routing_metrics": {"tier2_dispatched": False, "route_verified": True},
                "trajectory": {
                    "events": [
                        {"event_type": "tool_attempt", "payload": {"action": "execute", "action_args": {"command": "ok"}}},
                        {"event_type": "tool_attempt", "payload": {"action": "execute", "action_args": {"command": "x"}, "error": "invalid arguments: missing foo"}},
                        {"event_type": "tool_attempt", "payload": {"action": "bogus", "action_args": {}, "error": "unknown tool: bogus"}},
                    ]
                },
            }
            (bad_dir / "t_bad.json").write_text(json.dumps(bad_roll), encoding="utf-8")
            ts_bad = compute_tool_and_runtime_stats([bad_dir])
            self.assertEqual(ts_bad["total_tool_attempts"], 3)
            self.assertEqual(ts_bad["valid_tool_attempts"], 1)
            self.assertAlmostEqual(ts_bad["valid_tool_call_rate"], 1.0 / 3.0)

    def test_tool_schema_digest_and_pad_pool(self) -> None:
        dig = compute_tool_schema_digest()
        self.assertEqual(len(dig), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in dig))
        padded = _pad_primary_pool(["a", "b"], 5)  # type: ignore[arg-type]
        self.assertEqual(padded, ["a", "b", "a", "b", "a"])


if __name__ == "__main__":
    unittest.main()
