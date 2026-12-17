#!/usr/bin/env python3
"""Unit tests for System-1 sidecar support in eval/harness/runner.py."""

import contextlib
import http.server
import io
import json
import os
import threading
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import runner


class RunnerSystemOneTest(unittest.TestCase):
    def test_resolve_system1_config_defaults_and_env(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = runner.resolve_system1_config()
            self.assertFalse(cfg["enabled"])
            self.assertEqual(cfg["url"], "")
            self.assertEqual(cfg["model"], "bob-s1-0.8b")
            self.assertEqual(cfg["loop_guard_mode"], "hybrid")
            self.assertTrue(cfg["fallback_on_error"])

        with mock.patch.dict(
            os.environ,
            {
                "BOB_EVAL_SYSTEM1_URL": "http://127.0.0.1:8090/v1",
                "BOB_EVAL_SYSTEM1_MODEL": "bob-s1-custom",
                "BOB_EVAL_SYSTEM1_LOOP_GUARD_MODE": "shadow",
                "BOB_EVAL_SYSTEM1_FALLBACK_ON_ERROR": "false",
            },
            clear=True,
        ):
            cfg = runner.resolve_system1_config()
            self.assertTrue(cfg["enabled"])
            self.assertEqual(cfg["url"], "http://127.0.0.1:8090/v1")
            self.assertEqual(cfg["model"], "bob-s1-custom")
            self.assertEqual(cfg["loop_guard_mode"], "shadow")
            self.assertFalse(cfg["fallback_on_error"])

        # CLI args override environment.
        with mock.patch.dict(os.environ, {"BOB_EVAL_SYSTEM1_URL": "http://127.0.0.1:8090/v1"}, clear=True):
            cfg = runner.resolve_system1_config(
                system1_url="http://127.0.0.1:8099",
                system1_model="bob-s1-v2",
                system1_loop_guard_mode="enforce",
                system1_fallback_on_error="false",
            )
            self.assertEqual(cfg["url"], "http://127.0.0.1:8099")
            self.assertEqual(cfg["model"], "bob-s1-v2")
            self.assertEqual(cfg["loop_guard_mode"], "enforce")
            self.assertFalse(cfg["fallback_on_error"])

        with self.assertRaises(ValueError):
            runner.resolve_system1_config(system1_loop_guard_mode="invalid")

        for bad_thr in ("-inf", "-1e999", "inf", "nan", "1.2", "not-a-float"):
            with self.assertRaises(ValueError):
                runner.resolve_system1_config(system1_loop_guard_stall_threshold=bad_thr)

        for good_thr, expected in (("-1.0", -1.0), ("0", 0.0), ("0.6562", 0.6562)):
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg = runner.resolve_system1_config(system1_loop_guard_stall_threshold=good_thr)
                self.assertAlmostEqual(cfg["loop_guard_stall_threshold"], expected)

    def test_derive_system1_health_url_and_check_health(self):
        self.assertEqual(runner.derive_system1_health_url("http://127.0.0.1:8090"), "http://127.0.0.1:8090/healthz")
        self.assertEqual(runner.derive_system1_health_url("http://127.0.0.1:8090/v1"), "http://127.0.0.1:8090/healthz")
        self.assertEqual(runner.derive_system1_health_url("http://127.0.0.1:8090/v1/"), "http://127.0.0.1:8090/healthz")

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/healthz":
                    body = json.dumps({"status": "ok", "ready": True, "model": "bob-s1-0.8b"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                return

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}/v1"
            payload = runner.check_system1_health(url)
            self.assertEqual(payload["status"], "ok")
            self.assertTrue(payload["ready"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_build_config_yaml_and_cli_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            yaml_no_s1 = runner.build_config_yaml(
                "dummy", "http://127.0.0.1:15432/v1", "Qwen3.6", "", data_dir, 30,
                system1_cfg=runner.resolve_system1_config(),
                exa_key="exa-dummy",
                parallel_key="parallel-dummy",
            )
            self.assertNotIn("system1:", yaml_no_s1)
            self.assertIn('exa_api_key: "exa-dummy"', yaml_no_s1)
            self.assertIn('parallel_api_key: "parallel-dummy"', yaml_no_s1)

            env_path = Path(tmp) / ".env"
            env_path.write_text(
                'export EXA_API_KEY="exa-from-env"\nPARALLEL_API_KEY=\'par-from-env\'\n',
                encoding="utf-8",
            )
            missing_cfg = Path(tmp) / "missing.yaml"
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    runner.resolve_web_api_key("EXA_API_KEY", "exa_api_key", env_file=env_path, user_cfg=missing_cfg),
                    "exa-from-env",
                )
                self.assertEqual(
                    runner.resolve_web_api_key("PARALLEL_API_KEY", "parallel_api_key", env_file=env_path, user_cfg=missing_cfg),
                    "par-from-env",
                )
            with mock.patch.dict(os.environ, {"EXA_API_KEY": "exa-override"}, clear=True):
                self.assertEqual(
                    runner.resolve_web_api_key("EXA_API_KEY", "exa_api_key", env_file=env_path, user_cfg=missing_cfg),
                    "exa-override",
                )

            s1_cfg = runner.resolve_system1_config(
                system1_url="http://127.0.0.1:8090/v1",
                system1_model="bob-s1-0.8b",
                system1_loop_guard_mode="hybrid",
                system1_fallback_on_error="false",
            )
            yaml_s1 = runner.build_config_yaml(
                "dummy", "http://127.0.0.1:15432/v1", "Qwen3.6", "", data_dir, 30,
                system1_cfg=s1_cfg,
            )
            self.assertIn("system1:", yaml_s1)
            self.assertIn('base_url: "http://127.0.0.1:8090/v1"', yaml_s1)
            self.assertIn('model: "bob-s1-0.8b"', yaml_s1)
            self.assertIn('loop_guard_mode: "hybrid"', yaml_s1)
            self.assertIn("fallback_on_error: false", yaml_s1)

        argv = [
            "runner.py", "manifest.json",
            "--system1-url=http://127.0.0.1:8090/v1",
            "--system1-fallback-on-error",
            "--limit", "4",
        ]
        self.assertEqual(runner._extract_cli_value(argv, "--system1-url"), "http://127.0.0.1:8090/v1")
        self.assertEqual(runner._extract_cli_bool(argv, "--system1-fallback-on-error"), "true")
        self.assertEqual(runner._extract_cli_value(argv, "--limit"), "4")

    def test_local_model_config_defaults_and_overrides(self):
        args = ("dummy", "http://127.0.0.1:15432/v1", "local", "", Path("data"), 30)
        default_yaml = runner.build_config_yaml(*args)
        self.assertIn("  retry_on_timeout: true\n", default_yaml)
        self.assertIn('  compaction_probe_timeout: "5m"\n', default_yaml)
        self.assertIn("  compaction_pressure_only: true\n", default_yaml)
        self.assertIn("  compaction_min_iterations: 10\n", default_yaml)

        local_yaml = runner.build_config_yaml(
            *args, retry_on_timeout=False, compaction_probe_timeout="12m", compaction_pressure_only=False,
            compaction_min_iterations=3, reasoning_budget_tokens=1024,
        )
        self.assertIn("  retry_on_timeout: false\n", local_yaml)
        self.assertIn("  reasoning_budget_tokens: 1024\n", local_yaml)
        self.assertIn("  compaction_soft_threshold_bytes: 131072\n", local_yaml)
        self.assertIn('  compaction_probe_timeout: "12m"\n', local_yaml)
        self.assertIn("  compaction_pressure_only: false\n", local_yaml)
        self.assertIn("  compaction_min_iterations: 3\n", local_yaml)
        self.assertNotIn("reasoning_budget_tokens:", default_yaml)

        zero_yaml = runner.build_config_yaml(*args, reasoning_budget_tokens=0)
        self.assertIn("  reasoning_budget_tokens: 0\n", zero_yaml)

        self.assertEqual(runner.effective_reasoning_budget_tokens("qwen4-35B-A3B", None), 1024)
        self.assertEqual(runner.effective_reasoning_budget_tokens("qwen4-35B-A3B", 0), 0)
        self.assertEqual(runner.effective_reasoning_budget_tokens("openrouter/qwen/qwen-4-35b", None), 1024)
        self.assertEqual(runner.effective_reasoning_budget_tokens("qwen40", None), 0)
        self.assertEqual(runner.effective_reasoning_budget_tokens("myqwen4test", None), 0)
        self.assertEqual(runner.effective_reasoning_budget_tokens("Qwen3.6", None), 0)

    def test_benchmark_filter_validation(self):
        import contextlib
        import io
        import json
        import tempfile
        from unittest import mock

        tasks = [
            {"task_id": "t1", "benchmark": "frames"},
            {"task_id": "t2", "benchmark": "swe-bench-lite"},
            {"task_id": "t3", "benchmark": "intercode-ctf"},
        ]
        self.assertEqual(len(runner.filter_tasks_by_benchmark(tasks, "swe-bench-lite")), 1)
        self.assertEqual(len(runner.filter_tasks_by_benchmark(tasks, "frames, intercode-ctf")), 2)
        with self.assertRaises(ValueError):
            runner.filter_tasks_by_benchmark(tasks, "swe-bench")
        with self.assertRaises(ValueError):
            runner.filter_tasks_by_benchmark(tasks, "frames,invalid-suite")
        with self.assertRaises(ValueError):
            runner.filter_tasks_by_benchmark(tasks, " , ")

        # Trailing bare --benchmark or --reasoning-budget-tokens must fail cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps(tasks))
            for bad_flag in ("--benchmark", "--reasoning-budget-tokens"):
                with (
                    mock.patch.object(runner.sys, "argv", ["runner.py", str(manifest), bad_flag]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        runner.main()
                    self.assertEqual(ctx.exception.code, 2)

    def test_resolve_web_api_key_parsing_and_precedence(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_file = tmp_path / ".env"
            cfg_file = tmp_path / "config.yaml"

            env_file.write_text(
                '# comment\n'
                'export EXA_API_KEY="exa#quoted" # trailing comment\n'
                'PARALLEL_API_KEY=par_plain # inline comment\n'
                "TAVILY_API_KEY='tav#single'\n"
            )
            # Include decoy key under unrelated llm section before web section.
            cfg_file.write_text(
                "llm:\n"
                "  exa_api_key: decoy-from-llm\n"
                "web:\n"
                '  exa_api_key: "yaml#exa" # comment\n'
            )

            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    runner.resolve_web_api_key("EXA_API_KEY", "exa_api_key", env_file=env_file, user_cfg=cfg_file),
                    "yaml#exa",
                )
                self.assertEqual(
                    runner.resolve_web_api_key("PARALLEL_API_KEY", "parallel_api_key", env_file=env_file, user_cfg=cfg_file),
                    "par_plain",
                )
                self.assertEqual(
                    runner.resolve_web_api_key("TAVILY_API_KEY", "tavily_api_key", env_file=env_file, user_cfg=cfg_file),
                    "tav#single",
                )

            with mock.patch.dict(os.environ, {"EXA_API_KEY": "env-wins"}, clear=True):
                self.assertEqual(
                    runner.resolve_web_api_key("EXA_API_KEY", "exa_api_key", env_file=env_file, user_cfg=cfg_file),
                    "env-wins",
                )

            # Verify matching YAML key in non-web section is ignored.
            cfg_file.write_text("llm:\n  exa_api_key: decoy-from-llm\nweb:\n  tavily_api_key: t\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    runner.resolve_web_api_key("EXA_API_KEY", "exa_api_key", env_file=env_file, user_cfg=cfg_file),
                    "exa#quoted",
                )

    def test_resume_rejects_incompatible_budget_or_model(self):
        import contextlib
        import io
        import json
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = tmp_path / "manifest.json"
            manifest.write_text(json.dumps([{"task_id": "t1", "benchmark": "frames"}]))
            out_dir = tmp_path / "out"
            out_dir.mkdir()
            (out_dir / "t1.json").write_text(json.dumps({
                "task_id": "t1",
                "benchmark": "frames",
                "grading_status": "graded",
                "benchmark_reward": 1.0,
                "run_config": {
                    "model": "qwen4-35B-A3B",
                    "reasoning_budget_tokens": 512,
                    "compaction_pressure_only": True,
                    "compaction_min_iterations": 10,
                    "compaction_soft_threshold_bytes": 131072,
                    "system1_compaction_enabled": False,
                },
            }))

            # Mismatched reasoning budget (default 1024 vs recorded 512) must fail.
            argv_mismatch_rb = ["runner.py", str(manifest), "--output-dir", str(out_dir), "--model", "qwen4-35B-A3B", "--resume"]
            with (
                mock.patch.object(runner.sys, "argv", argv_mismatch_rb),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(runner, "run_single_task") as run_task,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main()
                self.assertEqual(ctx.exception.code, 2)
                run_task.assert_not_called()

            # Explicit zero vs recorded 512 must also fail.
            argv_zero = ["runner.py", str(manifest), "--output-dir", str(out_dir), "--model", "qwen4-35B-A3B", "--reasoning-budget-tokens", "0", "--resume"]
            with (
                mock.patch.object(runner.sys, "argv", argv_zero),
                mock.patch.dict(os.environ, {}, clear=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main()
                self.assertEqual(ctx.exception.code, 2)

            # Matching explicit 512 resumes cleanly without re-running t1.
            argv_ok = ["runner.py", str(manifest), "--output-dir", str(out_dir), "--model", "qwen4-35B-A3B", "--reasoning-budget-tokens", "512", "--resume"]
            with (
                mock.patch.object(runner.sys, "argv", argv_ok),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(runner, "run_single_task") as run_task,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.main()
                run_task.assert_not_called()

            # Changed model vs batch_meta.json must fail.
            argv_model = ["runner.py", str(manifest), "--output-dir", str(out_dir), "--model", "Qwen3.6", "--resume"]
            with (
                mock.patch.object(runner.sys, "argv", argv_model),
                mock.patch.dict(os.environ, {}, clear=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main()
                self.assertEqual(ctx.exception.code, 2)

            # Different compaction_soft_threshold_bytes or system1_compaction_enabled must fail.
            (out_dir / "t1.json").write_text(json.dumps({
                "task_id": "t1",
                "benchmark": "frames",
                "grading_status": "graded",
                "benchmark_reward": 1.0,
                "run_config": {
                    "model": "qwen4-35B-A3B",
                    "reasoning_budget_tokens": 512,
                    "compaction_pressure_only": True,
                    "compaction_min_iterations": 10,
                    "compaction_soft_threshold_bytes": 65536,
                    "system1_compaction_enabled": True,
                },
            }))
            (out_dir / "batch_meta.json").unlink()
            with (
                mock.patch.object(runner.sys, "argv", argv_ok),
                mock.patch.dict(os.environ, {}, clear=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main()
                self.assertEqual(ctx.exception.code, 2)

            # Legacy rollout without run_config or batch_meta.json must fail unless --allow-legacy-resume is passed.
            legacy_dir = tmp_path / "legacy_out"
            legacy_dir.mkdir()
            (legacy_dir / "t1.json").write_text(json.dumps({
                "task_id": "t1",
                "benchmark": "frames",
                "grading_status": "graded",
                "benchmark_reward": 1.0,
            }))
            argv_legacy = ["runner.py", str(manifest), "--output-dir", str(legacy_dir), "--model", "qwen4-35B-A3B", "--resume"]
            with (
                mock.patch.object(runner.sys, "argv", argv_legacy),
                mock.patch.dict(os.environ, {}, clear=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main()
                self.assertEqual(ctx.exception.code, 2)

            with (
                mock.patch.object(runner.sys, "argv", [*argv_legacy, "--allow-legacy-resume"]),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(runner, "run_single_task") as run_task,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.main()
                run_task.assert_not_called()

    def test_swe_actor_image_config_is_opt_in_and_allowlisted(self):
        args = ("dummy", "http://127.0.0.1:15432/v1", "local", "", Path("data"), 30)
        self.assertIn('default_driver: "bwrap"', runner.build_config_yaml(*args))
        config = runner.build_config_yaml(
            *args, swe_sandbox_image="bob-swe-django:local", docker_socket="/run/user/1000/docker.sock",
        )
        self.assertIn('default_driver: "docker"', config)
        self.assertIn('docker_socket: "/run/user/1000/docker.sock"', config)
        self.assertIn('docker_image: "bob-swe-django:local"', config)
        self.assertIn('allowed_images: ["bob-swe-django:local"]', config)

    def test_resolve_docker_socket_priority(self):
        with mock.patch.dict(os.environ, {"SANDBOX_DOCKER_SOCKET": "/explicit/docker.sock", "DOCKER_HOST": "unix:///other.sock"}, clear=True):
            self.assertEqual(runner.resolve_docker_socket(), "/explicit/docker.sock")
        with mock.patch.dict(os.environ, {"DOCKER_HOST": "unix:///run/user/1000/docker.sock"}, clear=True):
            self.assertEqual(runner.resolve_docker_socket(), "/run/user/1000/docker.sock")

    def test_local_model_cli_flags_reach_task_runner(self):
        cases = [
            ([], (True, "5m", True, 10)),
            (["--retry-on-timeout=false", "--compaction-probe-timeout", "12m", "--compaction-pressure-only=false", "--compaction-min-iterations", "3"],
             (False, "12m", False, 3)),
            (["--retry-on-timeout", "true", "--compaction-probe-timeout=90s", "--compaction-pressure-only=true"],
             (True, "90s", True, 10)),
        ]
        for flags, (retry, timeout, pressure_only, minimum) in cases:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                manifest = Path(tmp) / "manifest.json"
                manifest.write_text(json.dumps([{"task_id": "test-task"}]))
                argv = ["runner.py", str(manifest), "--output-dir", str(Path(tmp) / "output"), *flags]
                with (
                    mock.patch.object(runner.sys, "argv", argv),
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch.object(
                        runner, "run_single_task", return_value={"task_id": "test-task", "benchmark": "test"},
                    ) as run_task,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    runner.main()

                run_task.assert_called_once()
                self.assertIs(run_task.call_args.kwargs["retry_on_timeout"], retry)
                self.assertEqual(run_task.call_args.kwargs["compaction_probe_timeout"], timeout)
                self.assertIs(run_task.call_args.kwargs["compaction_pressure_only"], pressure_only)
                self.assertEqual(run_task.call_args.kwargs["compaction_min_iterations"], minimum)

    def test_extract_and_summarize_telemetry(self):
        traj = {
            "events": [
                {
                    "event_type": "system1_decision",
                    "payload": {
                        "task": "compaction",
                        "calibration_applied": True,
                        "latency_ms": 14,
                        "applied_action": "skip",
                        "fallback_used": False,
                    },
                },
                {
                    "event_type": "compaction",
                    "payload": {
                        "should_compact": False,
                        "decision_source": "system1_skip",
                        "system1_latency_ms": 14,
                        "summarizer_latency_ms": 0,
                    },
                },
                {
                    "event_type": "system1_decision",
                    "payload": {
                        "task": "compaction",
                        "calibration_applied": True,
                        "latency_ms": 18,
                        "applied_action": "defer_to_system2",
                        "fallback_used": False,
                    },
                },
                {
                    "event_type": "compaction",
                    "payload": {
                        "should_compact": True,
                        "decision_source": "system2",
                        "system1_latency_ms": 18,
                        "summarizer_latency_ms": 620,
                    },
                },
                {
                    "event_type": "system1_decision",
                    "payload": {
                        "task": "loop_guard",
                        "calibration_applied": False,
                        "latency_ms": 9,
                        "applied_action": "warn",
                        "fallback_used": False,
                    },
                },
            ]
        }

        m = runner.extract_task_system1_metrics(traj)
        self.assertEqual(m["decision_events"], 3)
        self.assertEqual(m["compaction_gate_calls"], 2)
        self.assertEqual(m["compaction_calibration_applied"], 2)
        self.assertEqual(m["compaction_calibration_unapplied"], 0)
        self.assertEqual(m["compaction_system1_skipped_probes"], 1)
        self.assertEqual(m["compaction_deferred_to_system2"], 1)
        self.assertEqual(m["compaction_gate_latency_ms"], 32)
        self.assertEqual(m["compaction_summarizer_latency_ms"], 620)
        self.assertEqual(m["compaction_total_latency_ms"], 652)
        self.assertEqual(m["loop_guard_calls"], 1)
        self.assertEqual(m["loop_guard_interventions"], 1)
        self.assertEqual(m["fallback_count"], 0)
        self.assertEqual(m["error_count"], 0)

        batch = runner.summarize_batch_metrics([
            {
                "task_id": "t1",
                "benchmark": "frames",
                "grading_status": "graded",
                "benchmark_reward": 1.0,
                "system1_metrics": m,
            },
            {
                "task_id": "t2",
                "benchmark": "swe-bench-lite",
                "grading_status": "graded",
                "benchmark_reward": 0.0,
                "patch_generated": True,
                "resolved": False,
                "trajectory": {"events": []},
            },
        ])
        self.assertEqual(batch["per_benchmark"]["frames"]["passed"], 1)
        self.assertEqual(batch["per_benchmark"]["swe-bench-lite"]["swe_patched"], 1)
        self.assertEqual(batch["system1_metrics"]["compaction_total_latency_ms"], 652)

    def test_evaluate_swe_patch_docker_isolates_cwd(self):
        from unittest import mock

        observed_cwds = []

        def fake_run(cmd, cwd=None, capture_output=True, text=True, timeout=None):
            observed_cwds.append(Path(cwd))
            run_id = cmd[cmd.index("-id") + 1]
            inst_id = cmd[cmd.index("-i") + 1]
            rep_dir = Path(cwd) / "logs" / "run_evaluation" / run_id / "bob" / inst_id
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "report.json").write_text(json.dumps({
                inst_id: {
                    "resolved": True,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": ["test_a"], "failure": []},
                        "PASS_TO_PASS": {"success": ["test_b"], "failure": []},
                    },
                }
            }))
            return mock.Mock(returncode=0)

        with mock.patch("runner.resolve_swebench_python", return_value="python3"), \
             mock.patch("runner.subprocess.run", side_effect=fake_run):
            resolved, msg = runner.evaluate_swe_patch_docker("swe_django__django-12345", "diff --git a/x b/x")

        self.assertTrue(resolved)
        self.assertIn("Resolved", msg)
        self.assertEqual(len(observed_cwds), 1)
        self.assertFalse(observed_cwds[0].exists(), "temp swebench work_dir should be cleaned up")

    def test_resolve_swebench_python_resolves_relative_override_preserving_symlink(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target_bin = tmp_path / "base_python"
            target_bin.write_text("#!/bin/sh\n")
            venv_bin = tmp_path / ".venv" / "bin"
            venv_bin.mkdir(parents=True)
            symlink_py = venv_bin / "python"
            symlink_py.symlink_to(target_bin)

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                with mock.patch.dict(os.environ, {"BOB_EVAL_SWEBENCH_PYTHON": ".venv/bin/python"}):
                    resolved = runner.resolve_swebench_python()
            finally:
                os.chdir(orig_cwd)

            self.assertTrue(os.path.isabs(resolved))
            self.assertEqual(resolved, os.path.abspath(str(symlink_py)))
            self.assertNotEqual(resolved, str(target_bin.resolve()))

        with mock.patch.dict(os.environ, {"BOB_EVAL_SWEBENCH_PYTHON": "python3"}):
            bare = runner.resolve_swebench_python()
        self.assertEqual(bare, "python3")


if __name__ == "__main__":
    unittest.main()
