#!/usr/bin/env python3
"""Unit tests for Phase 5 role-aware credentials, routing config, and gatekeeper telemetry in eval/harness/runner.py."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import runner


class RunnerRoutingHardeningTest(unittest.TestCase):
    def test_origin_and_loopback_helpers(self):
        self.assertEqual(runner.normalize_origin("http://127.0.0.1:15432/v1"), "http://127.0.0.1:15432")
        self.assertEqual(runner.normalize_origin("https://api.example.com/v1"), "https://api.example.com:443")
        self.assertEqual(runner.normalize_origin("http://[::1]:8080/v1"), "http://[::1]:8080")
        self.assertEqual(runner.normalize_origin("http://user:pass@127.0.0.1:8080/v1"), "")
        self.assertEqual(runner.normalize_origin("ftp://127.0.0.1:8080/v1"), "")
        self.assertEqual(runner.normalize_origin("not-a-url"), "")

        self.assertTrue(runner.is_loopback_url("http://127.0.0.1:15432/v1"))
        self.assertTrue(runner.is_loopback_url("http://localhost:8000/v1"))
        self.assertTrue(runner.is_loopback_url("http://[::1]:8000/v1"))
        self.assertFalse(runner.is_loopback_url("https://api.example.com/v1"))
        self.assertFalse(runner.is_loopback_url("ftp://127.0.0.1:8000/v1"))
        self.assertFalse(runner.is_loopback_url("http://user:secret@127.0.0.1:8000/v1"))
        self.assertFalse(runner.is_loopback_url("http://127.0.0.1:badport/v1"))

        self.assertTrue(runner.same_origin("https://api.example.com/v1", "https://api.example.com:443/v2"))
        self.assertFalse(runner.same_origin("https://api.example.com/v1", "https://other.example.com/v1"))
        self.assertFalse(runner.same_origin("http://127.0.0.1:8000/v1", "http://127.0.0.1:9000/v1"))

    def test_resolve_llm_config_keyless_loopback_and_role_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            env_path = Path(tmp) / ".env"
            # Put api_key ONLY under teacher: and embedding:, never under llm:.
            cfg_path.write_text(
                """
teacher:
  base_url: "https://teacher.example.com/v1"
  api_key: "secret-teacher-key"
embedding:
  base_url: "https://embed.example.com/v1"
  api_key: "secret-embed-key"
llm:
  base_url: "http://127.0.0.1:15432/v1"
  model: "qwen4-35B-A3B"
""",
                encoding="utf-8",
            )
            env_path.write_text(
                'OPENAI_API_KEY="env-openai-key"\nGEMINI_API_KEY="env-gemini-key"\n',
                encoding="utf-8",
            )

            with mock.patch.dict(os.environ, {}, clear=True):
                model, base_url, api_key = runner.resolve_llm_config(
                    model="qwen4-35B-A3B",
                    base_url="http://127.0.0.1:15432/v1",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(model, "qwen4-35B-A3B")
                self.assertEqual(base_url, "http://127.0.0.1:15432/v1")
                self.assertEqual(api_key, "")

                _, _, api_key_v6 = runner.resolve_llm_config(
                    model="qwen4-35B-A3B",
                    base_url="http://[::1]:15432/v1",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(api_key_v6, "")

                with self.assertRaises(ValueError):
                    runner.resolve_llm_config(
                        model="remote-model",
                        base_url="https://other.example.com/v1",
                        user_cfg=cfg_path,
                        env_file=env_path,
                    )

                _, _, openai_key = runner.resolve_llm_config(
                    model="gpt-test",
                    base_url="https://api.openai.com/v1",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(openai_key, "env-openai-key")

            # Ambient BOB_EVAL_API_KEY must NOT leak to a different explicit --base-url,
            # and .env keys must bind to .env's own base URL rather than os.environ.
            with mock.patch.dict(
                os.environ,
                {
                    "BOB_EVAL_API_KEY": "eval-secret-key",
                    "BOB_EVAL_BASE_URL": "https://eval-origin.example.com/v1",
                    "OPENAI_BASE_URL": "https://spoof.example.com/v1",
                },
                clear=True,
            ):
                # Same origin succeeds.
                _, _, same_eval = runner.resolve_llm_config(
                    model="m",
                    base_url="https://eval-origin.example.com/v2",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(same_eval, "eval-secret-key")

                # Cross-origin must NOT inherit BOB_EVAL_API_KEY or .env OPENAI_API_KEY via env OPENAI_BASE_URL.
                with self.assertRaises(ValueError):
                    runner.resolve_llm_config(
                        model="m",
                        base_url="https://spoof.example.com/v1",
                        user_cfg=cfg_path,
                        env_file=env_path,
                    )

            # Explicit BOB_EVAL_API_KEY with BOB_EVAL_BASE_URL unset works for non-loopback
            # custom endpoints while keeping loopback endpoints keyless.
            with mock.patch.dict(os.environ, {"BOB_EVAL_API_KEY": "explicit-eval-key"}, clear=True):
                _, _, custom_key = runner.resolve_llm_config(
                    model="m",
                    base_url="https://custom-lan.example.com/v1",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(custom_key, "explicit-eval-key")

                _, _, local_key = runner.resolve_llm_config(
                    model="m",
                    base_url="http://127.0.0.1:15432/v1",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(local_key, "")

            # Same-origin llm.api_key is reused; different-origin base_url is not.
            cfg_path.write_text(
                """
llm:
  base_url: "https://llm.example.com/v1"
  api_key: "llm-origin-key"
""",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                _, _, same_key = runner.resolve_llm_config(
                    model="m",
                    base_url="https://llm.example.com:443/v2",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(same_key, "llm-origin-key")

                with self.assertRaises(ValueError):
                    runner.resolve_llm_config(
                        model="m",
                        base_url="https://different.example.com/v1",
                        user_cfg=cfg_path,
                        env_file=env_path,
                    )

            # Omitted llm.base_url defaults to Gemini origin (matching config.Defaults()).
            cfg_path.write_text(
                """
llm:
  api_key: "default-gemini-key"
""",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                _, _, default_gem_key = runner.resolve_llm_config(
                    model="gemini-3.8-flash",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(default_gem_key, "default-gemini-key")

                _, _, local_no_leak = runner.resolve_llm_config(
                    model="qwen4-35B-A3B",
                    base_url="http://127.0.0.1:15432/v1",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(local_no_leak, "")

                with self.assertRaises(ValueError):
                    runner.resolve_llm_config(
                        model="m",
                        base_url="https://other.example.com/v1",
                        user_cfg=cfg_path,
                        env_file=env_path,
                    )

            # Invalid error message must not echo URL credentials or query secrets.
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError) as cm:
                    runner.resolve_llm_config(
                        model="m",
                        base_url="https://user:supersecret@other.example.com/v1?token=leakme",
                        user_cfg=cfg_path,
                        env_file=env_path,
                    )
                self.assertNotIn("supersecret", str(cm.exception))
                self.assertNotIn("leakme", str(cm.exception))

    def test_resolve_teacher_router_config_and_build_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            env_path = Path(tmp) / ".env"
            cfg_path.write_text(
                """
llm:
  base_url: "https://llm.example.com/v1"
  api_key: "llm-secret-should-not-leak"
teacher:
  base_url: "https://teacher.example.com/v1"
  api_key: "teacher-secret"
""",
                encoding="utf-8",
            )
            env_path.write_text("", encoding="utf-8")

            with mock.patch.dict(os.environ, {}, clear=True):
                # Local gatekeeper pins tier1 by default.
                rc = runner.resolve_teacher_router_config(
                    local_gatekeeper=True,
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(rc["requested_tier"], "tier1")
                self.assertTrue(rc["local_gatekeeper"])

                # Reject every explicitly supplied tier except tier1 under --local-gatekeeper.
                for bad_tier in ("tier2", "auto"):
                    with self.assertRaises(ValueError):
                        runner.resolve_teacher_router_config(
                            requested_tier=bad_tier,
                            local_gatekeeper=True,
                            user_cfg=cfg_path,
                            env_file=env_path,
                        )

                rc_same = runner.resolve_teacher_router_config(
                    teacher_base_url="https://teacher.example.com/v1",
                    teacher_model="teacher-m",
                    router_mode="auto",
                    user_cfg=cfg_path,
                    env_file=env_path,
                )
                self.assertEqual(rc_same["teacher_cfg"]["api_key"], "teacher-secret")
                self.assertEqual(rc_same["router_cfg"]["mode"], "auto")
                self.assertFalse(rc_same["router_cfg"]["allow_private"])

                with self.assertRaises(ValueError):
                    runner.resolve_teacher_router_config(
                        teacher_base_url="https://other-teacher.example.com/v1",
                        teacher_model="teacher-m",
                        user_cfg=cfg_path,
                        env_file=env_path,
                    )

                cfg_yaml = runner.build_config_yaml(
                    resolved_api_key="",
                    resolved_base_url="http://127.0.0.1:15432/v1",
                    resolved_model="qwen4-35B-A3B",
                    tavily_key="",
                    data_dir=Path(tmp) / "data",
                    max_iterations=10,
                    adapter_id="lora-epoch2",
                    teacher_cfg=rc_same["teacher_cfg"],
                    router_cfg=rc_same["router_cfg"],
                )
                self.assertNotIn('  api_key: ""', cfg_yaml)
                self.assertNotIn("dummy-key", cfg_yaml)
                self.assertIn('  adapter_id: "lora-epoch2"', cfg_yaml)
                self.assertIn("teacher:", cfg_yaml)
                self.assertIn('  base_url: "https://teacher.example.com/v1"', cfg_yaml)
                self.assertIn('  api_key: "teacher-secret"', cfg_yaml)
                self.assertIn('  model: "teacher-m"', cfg_yaml)
                self.assertIn("router:", cfg_yaml)
                self.assertIn('  mode: "auto"', cfg_yaml)
                self.assertIn("  allow_private: false", cfg_yaml)

    def test_extract_task_routing_metrics_multi_generation_and_gatekeeper(self):
        # Clean tier1 actor dispatch with Go outcome "succeeded" passes gatekeeper.
        ok_traj = {
            "run": {"requested_tier": "tier1", "escalation_count": 0},
            "events": [
                {
                    "generation": 1,
                    "event_type": "model_route",
                    "created_at": "2026-12-20T00:00:01Z",
                    "payload": {
                        "dispatch_seq": 1,
                        "phase": "loop",
                        "selected_tier": "tier1",
                        "target_tier": "tier1",
                        "model": "qwen4-35B-A3B",
                        "adapter_id": "lora-v1",
                        "outcome": "succeeded",
                    },
                }
            ],
            "trajectory": {"payload": {"initial_tier": "tier1", "final_tier": "tier1", "final_model": "qwen4-35B-A3B"}},
        }
        m_ok = runner.extract_task_routing_metrics(ok_traj, requested_tier="tier1", local_gatekeeper=True)
        self.assertTrue(m_ok["telemetry_verified"])
        self.assertFalse(m_ok["tier2_dispatched"])
        self.assertEqual(m_ok["effective_tiers"], ["tier1"])
        self.assertEqual(m_ok["adapter_id"], "lora-v1")
        self.assertIsNone(m_ok["gatekeeper_violation"])

        # Missing, compaction-only, and malformed route events all fail gatekeeper.
        m_missing = runner.extract_task_routing_metrics({"events": []}, requested_tier="tier1", local_gatekeeper=True)
        self.assertFalse(m_missing["telemetry_verified"])
        self.assertEqual(m_missing["gatekeeper_violation"], "missing_route_telemetry")

        compaction_only = {
            "events": [
                {
                    "generation": 1,
                    "event_type": "model_route",
                    "created_at": "2026-12-20T00:00:01Z",
                    "payload": {
                        "dispatch_seq": 1,
                        "phase": "compaction",
                        "selected_tier": "tier1",
                        "target_tier": "tier1",
                        "model": "qwen4-35B-A3B",
                        "outcome": "succeeded",
                    },
                }
            ]
        }
        m_comp = runner.extract_task_routing_metrics(compaction_only, requested_tier="tier1", local_gatekeeper=True)
        self.assertFalse(m_comp["telemetry_verified"])
        self.assertEqual(m_comp["gatekeeper_violation"], "missing_route_telemetry")

        malformed = {
            "events": [
                {"generation": 1, "event_type": "model_route", "created_at": "2026-12-20T00:00:01Z", "payload": "bad"}
            ]
        }
        m_mal = runner.extract_task_routing_metrics(malformed, requested_tier="tier1", local_gatekeeper=True)
        self.assertFalse(m_mal["telemetry_verified"])
        self.assertEqual(m_mal["gatekeeper_violation"], "ambiguous_route_telemetry")

        # Failed Tier 2 dispatch in an earlier generation contaminates gatekeeper.
        contaminated_traj = {
            "events": [
                {
                    "generation": 1,
                    "event_type": "model_route",
                    "created_at": "2026-12-20T00:00:01Z",
                    "payload": {
                        "dispatch_seq": 1,
                        "phase": "loop",
                        "selected_tier": "tier2",
                        "target_tier": "tier2",
                        "model": "cloud-teacher",
                        "outcome": "failed",
                    },
                },
                {
                    "generation": 2,
                    "event_type": "model_route",
                    "created_at": "2026-12-20T00:00:05Z",
                    "payload": {
                        "dispatch_seq": 2,
                        "phase": "loop",
                        "selected_tier": "tier1",
                        "target_tier": "tier1",
                        "model": "qwen4-35B-A3B",
                        "outcome": "succeeded",
                    },
                },
            ],
            "trajectory": {"payload": {"final_tier": "tier1", "final_model": "qwen4-35B-A3B"}},
        }
        m_bad = runner.extract_task_routing_metrics(contaminated_traj, requested_tier="tier1", local_gatekeeper=True)
        self.assertTrue(m_bad["tier2_dispatched"])
        self.assertEqual(m_bad["effective_tiers"], ["tier2", "tier1"])
        self.assertEqual(m_bad["gatekeeper_violation"], "tier2_contamination")

        # Denied and unavailable Tier 2 attempts are blocked before dispatch, not contamination.
        for blocked_outcome in ("denied", "unavailable", "blocked"):
            blocked_traj = {
                "events": [
                    {
                        "generation": 1,
                        "event_type": "model_route",
                        "created_at": "2026-12-20T00:00:01Z",
                        "payload": {
                            "dispatch_seq": 1,
                            "phase": "loop",
                            "selected_tier": "",
                            "target_tier": "tier2",
                            "model": "",
                            "outcome": blocked_outcome,
                        },
                    },
                    {
                        "generation": 1,
                        "event_type": "model_route",
                        "created_at": "2026-12-20T00:00:02Z",
                        "payload": {
                            "dispatch_seq": 2,
                            "phase": "loop",
                            "selected_tier": "tier1",
                            "target_tier": "tier1",
                            "model": "qwen4-35B-A3B",
                            "outcome": "succeeded",
                        },
                    },
                ]
            }
            m_blocked = runner.extract_task_routing_metrics(blocked_traj, requested_tier="tier1", local_gatekeeper=True)
            self.assertFalse(m_blocked["tier2_dispatched"], blocked_outcome)
            self.assertTrue(m_blocked["escalation_blocked"], blocked_outcome)
            self.assertTrue(m_blocked["telemetry_verified"], blocked_outcome)
            self.assertIsNone(m_blocked["gatekeeper_violation"], blocked_outcome)

        # Failed Tier 2 attempt with empty selected_tier still flags tier2_contamination.
        empty_sel_traj = {
            "events": [
                {
                    "generation": 1,
                    "event_type": "model_route",
                    "created_at": "2026-12-20T00:00:01Z",
                    "payload": {
                        "dispatch_seq": 1,
                        "phase": "loop",
                        "selected_tier": "",
                        "target_tier": "tier2",
                        "model": "cloud-teacher",
                        "outcome": "failed",
                    },
                }
            ]
        }
        m_empty_sel = runner.extract_task_routing_metrics(empty_sel_traj, requested_tier="tier1", local_gatekeeper=True)
        self.assertTrue(m_empty_sel["tier2_dispatched"])
        self.assertEqual(m_empty_sel["gatekeeper_violation"], "tier2_contamination")

        # Summary recomputes from raw trajectory on gatekeeper runs, ignoring stale cached routing_metrics.
        agg = runner.summarize_batch_metrics(
            [
                {"task_id": "t1", "benchmark": "frames", "trajectory": ok_traj, "routing_metrics": m_ok},
                {"task_id": "t2", "benchmark": "frames", "trajectory": contaminated_traj, "routing_metrics": m_ok},
                {"task_id": "t3", "benchmark": "frames", "trajectory": {}, "routing_metrics": m_ok},
            ],
            requested_tier="tier1",
            local_gatekeeper=True,
        )
        rm = agg["routing_metrics"]
        self.assertEqual(rm["tasks_with_route_telemetry"], 2)
        self.assertEqual(rm["tasks_missing_route_telemetry"], 1)
        self.assertEqual(rm["tier2_dispatched_tasks"], 1)
        self.assertEqual(
            rm["gatekeeper_violations"],
            [
                {"task_id": "t2", "violation": "tier2_contamination"},
                {"task_id": "t3", "violation": "missing_route_telemetry"},
            ],
        )

    def test_resume_signature_legacy_compatibility_and_bidirectional_checks(self):
        legacy_sig = runner.build_run_config_signature("qwen4", 1024, True, 10)
        for key in runner.OPTIONAL_ROUTING_SIG_KEYS:
            self.assertNotIn(key, legacy_sig)

        routed_sig = runner.build_run_config_signature(
            "qwen4",
            1024,
            True,
            10,
            requested_tier="tier1",
            adapter_id="lora-v1",
            router_mode="auto",
            teacher_origin="https://teacher.example.com/v1",
            teacher_model="teacher-m",
        )
        self.assertEqual(routed_sig["requested_tier"], "tier1")
        self.assertEqual(routed_sig["adapter_id"], "lora-v1")
        self.assertEqual(routed_sig["router_mode"], "auto")
        self.assertEqual(routed_sig["teacher_origin"], "https://teacher.example.com:443")
        self.assertEqual(routed_sig["teacher_model"], "teacher-m")

        # Omitting previously explicit routing fields on resume must fail loudly.
        with self.assertRaises(ValueError):
            runner._compare_run_config(routed_sig, legacy_sig, "batch_meta.json", require_all_keys=True)

        # Genuinely legacy batch still compares cleanly against legacy signature.
        runner._compare_run_config(legacy_sig, legacy_sig, "batch_meta.json", require_all_keys=True)

    def test_main_exits_nonzero_on_local_gatekeeper_violation_and_sanitizes_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "smoke.json"
            out_dir = Path(tmp) / "out"
            manifest.write_text(
                json.dumps([{"task_id": "t1", "benchmark": "frames", "instruction": "test"}]),
                encoding="utf-8",
            )
            fake_result = {
                "task_id": "t1",
                "benchmark": "frames",
                "grading_status": "graded",
                "benchmark_reward": 1.0,
                "duration_seconds": 0.1,
                "exit_code": 0,
                "trajectory": {},
                "routing_metrics": {"telemetry_verified": True, "gatekeeper_violation": None},
            }
            buf = io.StringIO()
            with (
                mock.patch.object(
                    runner.sys,
                    "argv",
                    [
                        "runner.py",
                        str(manifest),
                        "--output-dir",
                        str(out_dir),
                        "--base-url",
                        "http://127.0.0.1:15432/v1?secret=do-not-print",
                        "--model",
                        "qwen4-35B-A3B",
                        "--local-gatekeeper",
                    ],
                ),
                mock.patch.object(runner, "run_single_task", return_value=fake_result),
                contextlib.redirect_stdout(buf),
            ):
                with self.assertRaises(SystemExit) as cm:
                    runner.main()
            self.assertEqual(cm.exception.code, 1)
            out = buf.getvalue()
            self.assertIn("missing_route_telemetry", out)
            self.assertNotIn("do-not-print", out)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["requested_tier"], "tier1")
            self.assertTrue(summary["local_gatekeeper"])
            self.assertEqual(len(summary["routing_metrics"]["gatekeeper_violations"]), 1)


if __name__ == "__main__":
    unittest.main()
