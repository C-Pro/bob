"""Unit tests for eval/harness/runner.py skill-injection forwarding and exposure guards."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from eval.harness import runner


class TestRunnerSkillEval(unittest.TestCase):
    def test_validate_skill_eval_args(self) -> None:
        h = "a" * 64
        ver, ehash, forbid = runner.validate_skill_eval_args(
            "skill_abc@2", h, ["skill_other"], has_data_dir=True
        )
        self.assertEqual(ver, "skill_abc@2")
        self.assertEqual(ehash, h)
        self.assertEqual(forbid, ["skill_other"])

        # Missing data dir rejected.
        with self.assertRaises(ValueError):
            runner.validate_skill_eval_args("skill_abc@1", None, [], has_data_dir=False)
        # Overlap with forbidden skill rejected.
        with self.assertRaises(ValueError):
            runner.validate_skill_eval_args("skill_abc@1", None, ["skill_abc"], has_data_dir=True)
        # Hash without version rejected.
        with self.assertRaises(ValueError):
            runner.validate_skill_eval_args(None, h, [], has_data_dir=True)
        # Bad format rejected.
        with self.assertRaises(ValueError):
            runner.validate_skill_eval_args("mem_abc@1", None, [], has_data_dir=True)

    def test_assert_db_forbids_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dm_cli.db"
            conn = sqlite3.connect(db)
            conn.execute("CREATE TABLE knowledge_items (id TEXT PRIMARY KEY)")
            conn.execute("CREATE TABLE skill_versions (id TEXT PRIMARY KEY, item_id TEXT)")
            conn.execute("CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT)")
            conn.execute("INSERT INTO knowledge_items VALUES ('skill_clean')")
            conn.commit()
            conn.close()

            # Non-matching forbid list passes.
            runner.assert_db_forbids_skills(db, ["skill_target"])
            # Matching forbid list fails closed.
            with self.assertRaises(RuntimeError):
                runner.assert_db_forbids_skills(db, ["skill_clean"])

    def test_extract_skill_exposure_modes_and_leaks(self) -> None:
        # Injected mode.
        t_inj = {
            "events": [
                {
                    "event_type": "turn_start",
                    "payload": {
                        "active_skills": ["skill_t@1"],
                        "context_manifest": json.dumps({
                            "skill_versions": ["skill_t@1"],
                            "eval_skill": {
                                "version_id": "skill_t@1",
                                "content_hash": "b" * 64,
                                "exposure_mode": "eval_skill_injected",
                            },
                        }),
                    },
                }
            ]
        }
        exp_inj = runner.extract_skill_exposure(t_inj, ["skill_other"])
        self.assertEqual(exp_inj["exposure_mode"], "eval_skill_injected")
        self.assertEqual(exp_inj["injected_skill_version"], "skill_t@1")
        self.assertEqual(exp_inj["injected_skill_content_hash"], "b" * 64)
        self.assertFalse(exp_inj["forbidden_skill_leaked"])

        # Forbidden leak detected in injected mode.
        exp_leak = runner.extract_skill_exposure(t_inj, ["skill_t"])
        self.assertTrue(exp_leak["forbidden_skill_leaked"])

        # Catalog loaded via successful load_skill tool.
        t_cat = {
            "events": [
                {
                    "event_type": "tool_attempt",
                    "payload": {
                        "action": "load_skill",
                        "action_args": {"skill_id": "skill_t@1"},
                        "observation": "loaded skill_t@1",
                    },
                }
            ]
        }
        exp_cat = runner.extract_skill_exposure(t_cat, ["skill_t"])
        self.assertEqual(exp_cat["exposure_mode"], "catalog_loaded")
        self.assertEqual(exp_cat["attempted_skill_loads"], ["skill_t@1"])
        self.assertTrue(exp_cat["forbidden_skill_leaked"])

        # Failed load_skill attempt echoing forbidden ID is tracked separately and NOT counted as loaded/leaked.
        t_fail = {
            "events": [
                {
                    "event_type": "tool_attempt",
                    "payload": {
                        "action": "load_skill",
                        "action_args": {"skill_id": "skill_t@1"},
                        "observation": "Error: skill skill_t@1 not found",
                    },
                }
            ]
        }
        exp_fail = runner.extract_skill_exposure(t_fail, ["skill_t"])
        self.assertEqual(exp_fail["exposure_mode"], "absent")
        self.assertEqual(exp_fail["loaded_skill_versions"], [])
        self.assertEqual(exp_fail["attempted_skill_loads"], ["skill_t@1"])
        self.assertFalse(exp_fail["forbidden_skill_leaked"])

        # JSON error observation echoing forbidden ID does NOT count as loaded or leaked.
        t_json_err = {
            "events": [
                {
                    "event_type": "tool_attempt",
                    "payload": {
                        "action": "load_skill",
                        "action_args": {"skill_id": "skill_t@1"},
                        "observation": json.dumps({"error": "not found", "id": "skill_t@1"}),
                    },
                }
            ]
        }
        exp_jerr = runner.extract_skill_exposure(t_json_err, ["skill_t"])
        self.assertEqual(exp_jerr["exposure_mode"], "absent")
        self.assertEqual(exp_jerr["loaded_skill_versions"], [])
        self.assertFalse(exp_jerr["forbidden_skill_leaked"])

        # JSON object without skill body does NOT count as successful load.
        t_json_empty = {
            "events": [
                {
                    "event_type": "tool_attempt",
                    "payload": {
                        "action": "load_skill",
                        "action_args": {"skill_id": "skill_t@1"},
                        "observation": json.dumps({"status": "ok"}),
                    },
                }
            ]
        }
        exp_jempty = runner.extract_skill_exposure(t_json_empty, ["skill_t"])
        self.assertEqual(exp_jempty["loaded_skill_versions"], [])
        self.assertFalse(exp_jempty["forbidden_skill_leaked"])

        # JSON with positive skill content counts as loaded and leaked.
        t_json_ok = {
            "events": [
                {
                    "event_type": "tool_attempt",
                    "payload": {
                        "action": "load_skill",
                        "action_args": {"skill_id": "skill_t@1"},
                        "observation": json.dumps({"id": "skill_t@1", "instructions_markdown": "step 1"}),
                    },
                }
            ]
        }
        exp_jok = runner.extract_skill_exposure(t_json_ok, ["skill_t"])
        self.assertEqual(exp_jok["exposure_mode"], "catalog_loaded")
        self.assertEqual(exp_jok["loaded_skill_versions"], ["skill_t@1"])
        self.assertTrue(exp_jok["forbidden_skill_leaked"])

        # Absent mode.
        exp_abs = runner.extract_skill_exposure({"events": []}, ["skill_t"])
        self.assertEqual(exp_abs["exposure_mode"], "absent")
        self.assertFalse(exp_abs["forbidden_skill_leaked"])

    def test_extract_cli_values_multi(self) -> None:
        argv = ["--forbid-skill-id", "skill_a,skill_b", "--forbid-skill-id=skill_c"]
        self.assertEqual(runner._extract_cli_values_multi(argv, "--forbid-skill-id"), ["skill_a", "skill_b", "skill_c"])

    def test_extract_task_token_usage_and_gatekeeper_compat(self) -> None:
        from eval.peso.gatekeeper import _extract_prompt_tokens

        # Zero events -> incomplete, None totals.
        empty = runner.extract_task_token_usage({"events": []})
        self.assertFalse(empty["complete"])
        self.assertEqual(empty["llm_response_events"], 0)
        self.assertIsNone(empty["prompt_tokens"])

        # Complete multi-turn usage.
        complete_traj = {
            "events": [
                {"event_type": "llm_response", "payload": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140}},
                {"event_type": "tool_attempt", "payload": {"action": "bash"}},
                {"event_type": "llm_response", "payload": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230}},
            ]
        }
        u = runner.extract_task_token_usage(complete_traj)
        self.assertTrue(u["complete"])
        self.assertEqual(u["llm_response_events"], 2)
        self.assertEqual(u["events_with_usage"], 2)
        self.assertEqual(u["prompt_tokens"], 320)
        self.assertEqual(u["completion_tokens"], 50)
        self.assertEqual(u["total_tokens"], 370)
        self.assertEqual(_extract_prompt_tokens({"usage": u, "trajectory": complete_traj}), 320)

        # Partial telemetry (1 turn missing prompt_tokens) -> complete=False, prompt_tokens=None.
        partial_traj = {
            "events": [
                {"event_type": "llm_response", "payload": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140}},
                {"event_type": "llm_response", "payload": {"content": "missing usage"}},
            ]
        }
        up = runner.extract_task_token_usage(partial_traj)
        self.assertFalse(up["complete"])
        self.assertEqual(up["events_with_usage"], 1)
        self.assertIsNone(up["prompt_tokens"])
        self.assertIsNone(up["completion_tokens"])
        self.assertIsNone(up["total_tokens"])
        self.assertIsNone(_extract_prompt_tokens({"usage": up, "trajectory": partial_traj}))


if __name__ == "__main__":
    unittest.main()
