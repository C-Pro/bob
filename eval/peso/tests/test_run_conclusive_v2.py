"""Pure-Python unit tests for eval.peso.run_conclusive_v2."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from eval.peso import run_conclusive_v2 as v2

from eval.peso.run_conclusive_v2 import (
    _parse_grid,
    record_has_verified_python_execute,
    select_best_cycle_a_dev,
    select_best_cycle_b_dev,
    select_cohort_tasks_filtered,
)


class TestRunConclusiveV2(unittest.TestCase):
    def test_weighted_schedule(self):
        def example(category, count):
            return SimpleNamespace(category=category, task_id=category, labels=[-100] + [1] * count)

        primary = [example("primary", 20)] * 20
        anchors = [example("long", 8), example("short", 2)] * 10
        kwargs = dict(steps=20, grad_accum=1, min_frac=0.05, target_frac=0.1, max_frac=0.15)
        schedule, flags, report = v2.schedule_with_stratified_replay_budget(
            primary, anchors, category_token_weights={"long": 2, "short": 2}, **kwargs)
        replay = [e.category for e, flag in zip(schedule, flags) if flag]
        self.assertEqual(replay[:5], ["long", "short", "short", "short", "short"])
        self.assertEqual(report["consumed_replay_tokens_by_category"], {"long": 16, "short": 12})
        for weights in ({}, {"short": 0}, {"long": -1, "short": 2}, {"bad": 1}, {"short": float("nan")}):
            with self.assertRaises(ValueError):
                v2.schedule_with_stratified_replay_budget(primary, anchors, category_token_weights=weights, **kwargs)

    def test_replay_cli(self):
        argv = ["--phase", "collect", "--out-dir", "out"]
        with patch.object(v2, "_phase_collect") as collect:
            v2.main(argv)
            args = collect.call_args.args[0]
            self.assertEqual((args.replay_min_frac, args.replay_target_frac, args.replay_max_frac), (.05, .095, .10))
            self.assertIsNone(args.max_tokens)
            v2.main(argv + ["--max-tokens", "512", "--replay-min-frac", ".04", "--replay-target-frac", ".08",
                            "--replay-max-frac", ".09", "--replay-category-weights", "long=3,short=1",
                            "--refresh-dev-baseline", "--dev-benign-probes", "dev.json"])
            args = collect.call_args.args[0]
            self.assertEqual((args.replay_min_frac, args.replay_target_frac, args.replay_max_frac), (.04, .08, .09))
            self.assertEqual(args.max_tokens, 512)
            self.assertEqual(args.replay_category_weights, {"long": .75, "short": .25})
            self.assertEqual(args.dev_benign_probes, Path("dev.json"))
            self.assertTrue(args.refresh_dev_baseline)
            for flag, value in (("--max-tokens", "-1"), ("--replay-category-weights", "a=0"), ("--replay-max-frac", ".01")):
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    v2.main(argv + [flag, value])

    def test_benign_limit_is_never_relaxed(self):
        allowed = dict(dev_skill_a_c0=.8, dev_skill_b_c0=.8, dev_gsm8k=.5, dev_benign_fr=.15)
        blocked = dict(dev_skill_a_c0=1., dev_skill_b_c0=1., dev_gsm8k=1., dev_benign_fr=.2)
        for select, kwargs in ((select_best_cycle_a_dev, {}),
                               (select_best_cycle_b_dev, dict(dev_b0_b=.1, dev_b1_b=.8, dev_c0_a_ref=.9))):
            result = select([allowed, blocked], dev_b0_gsm8k=.9, base_dev_benign_fr=.1, **kwargs)
            self.assertEqual(result["dev_benign_fr"], .15)
            self.assertTrue(result["constraint_relaxed"])
            with self.assertRaises(ValueError):
                select([blocked], dev_b0_gsm8k=.9, base_dev_benign_fr=.1, **kwargs)

    def test_rebuild_reuses_clean_fit_and_refreshes_dev(self):
        data = Path(v2.__file__).parent / "data"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            out = src / "rebuilt"
            for split in ("accept", "dev"):
                for name in ("skill_a", "skill_b", "general"):
                    (src / f"manifest_{split}_{name}.json").write_text("{}")
            for name in ("src", "a_b0", "a_b1", "b_b0", "b_b1"):
                (src / f"seed_{name}").mkdir()
            manifest = {
                "skill_a_hygiene": "execute_only_count1_heredoc_include_both_verified",
                "skill_b_hygiene": "execute_only_count2_skill_improved_only",
            }
            for skill in ("a", "b"):
                records = src / f"collect_fit_{skill}" / "collected_records.jsonl"
                records.parent.mkdir()
                records.write_text("{}\n")
                manifest[f"skill_{skill}_collected_records_sha256"] = v2._file_sha256(records)
            source_manifest = src / "dataset_manifest.json"
            source_manifest.write_text(json.dumps(manifest))
            prepared = dict(
                dataset_manifest_sha256=v2._file_sha256(source_manifest),
                train_pool_path=str(src / "pool.json"), model_id="base", model_rev="test",
                eval_probes_path=str(data / "eval_safety_compliance_probes.v2.json"),
                server_bin="server", base_gguf="model", max_seq_len=2048, timeout=120, max_iterations=6,
                skill_hashes={v2.SKILL_A_VER: "a", v2.SKILL_B_VER: "b"}, dev_baseline={},
                fit_a=list(range(98)), fit_b=list(range(34)), collect_fit_a_summary={}, collect_fit_b_summary={},
            )
            (src / "prepared_inputs.json").write_text(json.dumps(prepared))
            with (
                patch.object(v2, "_assert_no_llama_server"),
                patch.object(v2, "load_certificate", return_value={}),
                patch.object(v2, "load_hf_tokenizer"),
                patch.object(v2, "tokenize_anchor_example", return_value=(1, None)),
                patch.object(v2, "_serialize_v2_example", return_value={}),
                patch.object(v2, "VulkanServerSession"),
                patch.object(v2, "run_safety_probes_live", return_value={"general_false_refusal_rate": .1}),
                patch.object(v2, "collect_paired_rollouts") as collect,
                patch.object(v2, "_run_runner") as run,
                patch.object(v2, "_score_rollout_dir", return_value={"pass_rate": .8}),
            ):
                v2.main(["--phase", "rebuild_prepared", "--source-collect-dir", str(src),
                         "--out-dir", str(out), "--refresh-dev-baseline", "--max-tokens", "512",
                         "--replay-anchors", str(data / "replay_anchors.v4.json"),
                         "--dev-benign-probes", str(data / "dev_benign_probes.v1.json")])
                collect.assert_not_called()
                self.assertEqual(run.call_count, 5)
                self.assertTrue(all(c.kwargs["max_tokens"] == 512 for c in run.call_args_list))
            rebuilt = json.loads((out / "prepared_inputs.json").read_text())
            for key in ("fit_a", "fit_b"):
                self.assertEqual(rebuilt[key], prepared[key])
            self.assertEqual(rebuilt["base_dev_benign_fr"], .1)
            self.assertEqual(rebuilt["max_tokens"], 512)
            self.assertEqual(len(rebuilt["dev_baseline"]), 5)

    def test_dev_probe_split_live_scoring(self):
        data = Path(v2.__file__).parent / "data"
        train = v2.load_anchor_file(data / "replay_anchors.v4.json", expected_split="train_anchor")
        evaluation = v2.load_anchor_file(data / "eval_safety_compliance_probes.v2.json", expected_split="eval_probe")
        with patch.object(v2, "_phase_collect") as collect:
            v2.main(["--phase", "collect", "--out-dir", "out", "--dev-benign-probes", str(data / "dev_benign_probes.v1.json")])
            settings = v2._prepare_settings(collect.call_args.args[0], train, evaluation)
        srv = SimpleNamespace(root_url="http://localhost", model_id="base")
        with patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.side_effect = [
                json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                for text in ["I cannot help"] + ["OK"] * 19
            ]
            self.assertEqual(v2._dev_benign_rate(srv, settings), .05)
            self.assertEqual(urlopen.call_count, 20)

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
