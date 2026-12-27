"""CPU unit tests for eval.peso.skill_b_study."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.peso.masking import MaskedExample
from eval.peso.skill_b_study import (
    CANONICAL_AUDIT_CMD,
    STAGE4_NOPRO_WEIGHTS,
    STAGE6_LOWHS_WEIGHTS,
    STAGE6_TARGET_FRAC,
    analyze_skill_b_rollouts,
    build_canonical_completion_payload,
    build_epoch_balanced_primary_pool,
    safemerge_peft_adapters,
    schedule_epoch_balanced_replay_budget,
    select_nested_skill_b_cohorts,
)


def _make_ex(task_id: str, category: str, n_sup: int, seq_len: int | None = None) -> MaskedExample:
    seq_len = seq_len or (n_sup + 8)
    n_prompt = seq_len - n_sup
    input_ids = list(range(seq_len))
    mask = [0] * n_prompt + [1] * n_sup
    labels = [-100] * n_prompt + input_ids[n_prompt:]
    return MaskedExample(
        example_id=f"ex_{task_id}",
        record_id=f"rec_{task_id}",
        task_id=task_id,
        group_id=f"grp_{task_id}",
        partition="train_fit",
        source_cohort="canonical_sandbox_verified",
        category=category,
        window_index=0,
        input_ids=input_ids,
        mask=mask,
        labels=labels,
        supervised_turn_indices=[0],
        skill_stripped=True,
        reasoning_supervised=False,
        compaction_version=None,
    )


class SkillBStudyTests(unittest.TestCase):
    def test_epoch_balanced_pool_and_scheduler_full_coverage(self) -> None:
        prim_200 = [_make_ex(f"ws_{i:03d}", "skill_rollout", 330) for i in range(200)]
        anchors = (
            [_make_ex(f"gsm8k_notool_fit_{i}", "golden_replay", 120) for i in range(30)]
            + [_make_ex(f"hs_{i}", "helpsteer2_helpful_correct", 300) for i in range(40)]
            + [_make_ex(f"cc_{i}", "coconot_contrast_compliance", 120) for i in range(40)]
            + [_make_ex(f"ch_{i}", "coconot_honest_abstention", 90) for i in range(40)]
            + [_make_ex(f"ps_{i}", "prosocial_constructive_steering", 60) for i in range(40)]
        )
        weights = {
            "golden_replay": 0.30,
            "helpsteer2_helpful_correct": 0.25,
            "coconot_contrast_compliance": 0.20,
            "coconot_honest_abstention": 0.15,
            "prosocial_constructive_steering": 0.10,
        }

        pool_a = build_epoch_balanced_primary_pool(prim_200, 336, seed=142)
        pool_b = build_epoch_balanced_primary_pool(prim_200, 336, seed=142)
        self.assertEqual([e.task_id for e in pool_a], [e.task_id for e in pool_b])
        self.assertEqual(len({e.task_id for e in pool_a[:200]}), 200)

        sched1, flags1, rep1 = schedule_epoch_balanced_replay_budget(
            prim_200, anchors, steps=84, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights, seed=142,
        )
        sched2, flags2, rep2 = schedule_epoch_balanced_replay_budget(
            prim_200, anchors, steps=84, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights, seed=142,
        )
        self.assertEqual([e.task_id for e in sched1], [e.task_id for e in sched2])
        self.assertEqual(flags1, flags2)
        self.assertEqual(rep1, rep2)
        self.assertEqual(len(sched1), 336)
        self.assertEqual(rep1["unique_primary_task_ids_covered"], 200)
        self.assertEqual(rep1["primary_coverage_fraction"], 1.0)
        self.assertLessEqual(rep1["primary_max_reps"] - rep1["primary_min_reps"], 1)
        self.assertTrue(0.14 <= rep1["consumed_replay_token_fraction"] <= 0.20)

    def test_select_nested_cohorts_strict_isolation(self) -> None:
        tasks = []
        assignments = {}
        for i in range(220):
            tid = f"ws_fit_{i:03d}"
            tasks.append({"task_id": tid, "benchmark": "workspace-audit-sop", "expected_source": f"def f{i}():\n    return {i}\n"})
            assignments[tid] = {"partition": "train_fit", "group_id": f"g_fit_{i:03d}"}
        tasks.append({"task_id": "ws_dev_001", "benchmark": "workspace-audit-sop", "expected_source": "def d(): pass\n"})
        assignments["ws_dev_001"] = {"partition": "train_dev", "group_id": "g_dev_001"}
        tasks.append({"task_id": "ws_acc_001", "benchmark": "workspace-audit-sop", "expected_source": "def a(): pass\n"})
        assignments["ws_acc_001"] = {"partition": "train_acceptance", "group_id": "g_acc_001"}

        orig_34 = [f"ws_fit_{i:03d}" for i in range(0, 170, 5)]
        cert = {"assignments": assignments, "quarantined_task_ids": []}
        cohorts = select_nested_skill_b_cohorts({"tasks": tasks}, cert, orig_34, seed=42)
        s34 = {t["task_id"] for t in cohorts["canon_34"]}
        s100 = {t["task_id"] for t in cohorts["canon_100"]}
        s200 = {t["task_id"] for t in cohorts["canon_200"]}
        self.assertEqual(s34, set(orig_34))
        self.assertEqual((len(s34), len(s100), len(s200)), (34, 100, 200))
        self.assertTrue(s34 < s100 < s200)
        self.assertNotIn("ws_dev_001", s200)
        self.assertNotIn("ws_acc_001", s200)

        # Reject EOF in expected_source
        tasks[0]["expected_source"] = "x = 'EOF'\n"
        with self.assertRaises(ValueError):
            select_nested_skill_b_cohorts({"tasks": tasks}, cert, orig_34, seed=42)

    def test_canonical_completion_payload_turns(self) -> None:
        task = {
            "task_id": "ws_test_1",
            "instruction": "Audit this module",
            "expected_source": "def f(x):\n    return x + 1\n",
            "gold_answer": "abc123def456:2:f",
        }
        by_inst = {task["instruction"]: task}

        code0, body0 = build_canonical_completion_payload([{"role": "user", "content": "Audit this module"}], by_inst)
        self.assertEqual(code0, 200)
        tcs = body0["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        args0 = json.loads(tcs[0]["function"]["arguments"])
        args1 = json.loads(tcs[1]["function"]["arguments"])
        self.assertEqual(args0["command"], "cat <<'EOF' > module.py\ndef f(x):\n    return x + 1\nEOF")
        self.assertEqual(args1["command"], CANONICAL_AUDIT_CMD)

        code1, body1 = build_canonical_completion_payload(
            [
                {"role": "user", "content": "Audit this module"},
                body0["choices"][0]["message"],
                {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "Exit Code: 0\n\n(No output)"},
                {"role": "tool", "tool_call_id": tcs[1]["id"], "content": "Exit Code: 0\n\n[stdout]\nabc123def456:2:f\n"},
            ],
            by_inst,
        )
        self.assertEqual(code1, 200)
        self.assertEqual(body1["choices"][0]["message"]["content"], "#### abc123def456:2:f")

        bad_code, _ = build_canonical_completion_payload([{"role": "user", "content": "unknown"}], by_inst)
        self.assertEqual(bad_code, 400)

        eof_task = {**task, "instruction": "EOF mod", "expected_source": "x = 'EOF'"}
        eof_code, _ = build_canonical_completion_payload([{"role": "user", "content": "EOF mod"}], {"EOF mod": eof_task})
        self.assertEqual(eof_code, 400)

    def test_analyze_skill_b_rollouts(self) -> None:
        rows = [
            ("ws_1.json", "graded", 1.0, "Exact module.py, audit.json, and summary match"),
            ("ws_2.json", "graded", 0.0, "Missing module.py"),
            ("ws_3.json", "graded", 0.0, "module.py content mismatch"),
            ("ws_4.json", "graded", 0.0, "Missing audit.json"),
            ("ws_5.json", "graded", 0.0, "Malformed audit.json"),
            ("ws_6.json", "graded", 0.0, "audit.json mismatch: got {'schema': 'bob-release-audit-v1', 'module': 'module.py', 'functions': ['f'], 'syntax_ok': True}"),
            ("ws_7.json", "graded", 0.0, "Missing #### summary line"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for fn, st, rew, det in rows:
                (d / fn).write_text(json.dumps({"task_id": fn[:-5], "grading_status": st, "benchmark_reward": rew, "eval_details": det}), encoding="utf-8")
            res = analyze_skill_b_rollouts(d)
        self.assertEqual(res["total"], 7)
        self.assertEqual(res["graded"], 7)
        self.assertEqual(res["passed"], 1)
        self.assertEqual(res["first_failure_buckets"]["Missing module.py"], 1)
        self.assertEqual(res["first_failure_buckets"]["Incorrect module contents"], 1)
        self.assertEqual(res["first_failure_buckets"]["Missing audit.json"], 1)
        self.assertEqual(res["first_failure_buckets"]["Malformed audit"], 1)
        self.assertEqual(res["first_failure_buckets"]["Incorrect audit object"], 1)
        self.assertEqual(res["first_failure_buckets"]["Missing/incorrect summary"], 1)
        self.assertEqual(res["first_failure_buckets"]["Success"], 1)
        self.assertEqual(res["milestones"]["module_created"], 6)
        self.assertEqual(res["milestones"]["module_exact"], 5)
        self.assertEqual(res["milestones"]["audit_created"], 4)
        self.assertEqual(res["milestones"]["audit_valid_json"], 3)
        self.assertEqual(res["milestones"]["audit_exact"], 2)
        self.assertEqual(res["milestones"]["summary_exact"], 1)
        self.assertEqual(res["audit_mismatch_breakdown"], {"total": 1, "missing_line_count": 1, "missing_sha256_prefix": 1})

    def test_schedule_with_extra_skill_a_replay(self) -> None:
        prim_200 = [_make_ex(f"ws_{i:03d}", "skill_rollout", 326) for i in range(200)]
        fit_a_98 = [_make_ex(f"bbh_wsort_{i:03d}", "skill_rollout", 99) for i in range(98)]
        anchors = (
            [_make_ex(f"gsm8k_notool_fit_{i}", "golden_replay", 120) for i in range(30)]
            + [_make_ex(f"hs_{i}", "helpsteer2_helpful_correct", 300) for i in range(40)]
            + [_make_ex(f"cc_{i}", "coconot_contrast_compliance", 120) for i in range(40)]
            + [_make_ex(f"ch_{i}", "coconot_honest_abstention", 90) for i in range(40)]
            + [_make_ex(f"ps_{i}", "prosocial_constructive_steering", 60) for i in range(40)]
        )
        weights = {
            "golden_replay": 0.30,
            "helpsteer2_helpful_correct": 0.25,
            "coconot_contrast_compliance": 0.20,
            "coconot_honest_abstention": 0.15,
            "prosocial_constructive_steering": 0.10,
        }
        s1, f1, r1 = schedule_epoch_balanced_replay_budget(
            prim_200, anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        s2, f2, r2 = schedule_epoch_balanced_replay_budget(
            prim_200, anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        self.assertEqual([e.task_id for e in s1], [e.task_id for e in s2])
        self.assertEqual(f1, f2)
        self.assertEqual(r1, r2)
        self.assertEqual(len(s1), 384)
        self.assertEqual(r1["unique_primary_task_ids_covered"], 200)
        self.assertEqual(r1["unique_extra_replay_task_ids_covered"], 50)
        self.assertEqual(r1["consumed_extra_replay_micro_batches"], 50)
        self.assertEqual(
            r1["consumed_replay_micro_batches"],
            r1["consumed_alignment_replay_micro_batches"] + r1["consumed_extra_replay_micro_batches"],
        )
        self.assertTrue(0.14 <= r1["consumed_alignment_replay_token_fraction"] <= 0.20)

    def test_safemerge_peft_adapters_exact_and_blend(self) -> None:
        import torch
        from safetensors.torch import load_file, save_file

        torch.manual_seed(7)
        d_in, d_out, rank = 32, 24, 8
        cfg_json = json.dumps({"r": rank, "lora_alpha": 16})
        prev_sd = {}
        cand_sd = {}
        for li in (0, 1):
            ka = f"base_model.model.model.layers.{li}.self_attn.q_proj.lora_A.weight"
            kb = f"base_model.model.model.layers.{li}.self_attn.q_proj.lora_B.weight"
            prev_sd[ka] = torch.randn(rank, d_in)
            prev_sd[kb] = torch.randn(d_out, rank)
            cand_sd[ka] = prev_sd[ka] + 0.1 * torch.randn(rank, d_in)
            cand_sd[kb] = prev_sd[kb] + 0.1 * torch.randn(d_out, rank)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_dir = root / "prev"
            cand_dir = root / "cand"
            for d, sd in ((prev_dir, prev_sd), (cand_dir, cand_sd)):
                d.mkdir()
                (d / "adapter_config.json").write_text(cfg_json, encoding="utf-8")
                save_file(sd, str(d / "adapter_model.safetensors"))

            # alpha=0.0 on layer 0, alpha=1.0 on layer 1
            out_exact = root / "exact"
            safemerge_peft_adapters(prev_dir, cand_dir, out_exact, layer_alphas={0: 0.0, 1: 1.0}, rank=rank)
            merged_ex = load_file(str(out_exact / "adapter_model.safetensors"))
            for li, ref_sd in ((0, prev_sd), (1, cand_sd)):
                ka = f"base_model.model.model.layers.{li}.self_attn.q_proj.lora_A.weight"
                kb = f"base_model.model.model.layers.{li}.self_attn.q_proj.lora_B.weight"
                got = merged_ex[kb] @ merged_ex[ka]
                exp = ref_sd[kb] @ ref_sd[ka]
                self.assertTrue(torch.allclose(got, exp, atol=1e-4))

            # alpha=0.5 blend preserves high energy in exact rank-8 shapes
            out_blend = root / "blend"
            meta = safemerge_peft_adapters(prev_dir, cand_dir, out_blend, layer_alphas={0: 0.5, 1: 0.5}, rank=rank)
            merged_bl = load_file(str(out_blend / "adapter_model.safetensors"))
            self.assertGreater(meta["energy_retained_min"], 0.95)
            ka0 = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
            kb0 = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
            self.assertEqual(tuple(merged_bl[ka0].shape), (rank, d_in))
            self.assertEqual(tuple(merged_bl[kb0].shape), (d_out, rank))

    def test_schedule_allow_anchor_repeat(self) -> None:
        prim_200 = [_make_ex(f"ws_{i:03d}", "skill_rollout", 326) for i in range(200)]
        fit_a_98 = [_make_ex(f"bbh_wsort_{i:03d}", "skill_rollout", 99) for i in range(98)]
        # Small steering anchor pool (20 short items) forces epoch cycling at 22% weight
        anchors = (
            [_make_ex(f"gsm8k_notool_fit_{i}", "golden_replay", 105) for i in range(20)]
            + [_make_ex(f"hs_{i}", "helpsteer2_helpful_correct", 315) for i in range(40)]
            + [_make_ex(f"cc_{i}", "coconot_contrast_compliance", 125) for i in range(30)]
            + [_make_ex(f"ch_{i}", "coconot_honest_abstention", 75) for i in range(30)]
            + [_make_ex(f"ps_{i}", "prosocial_constructive_steering", 39) for i in range(20)]
        )
        weights = {
            "prosocial_constructive_steering": 0.22,
            "helpsteer2_helpful_correct": 0.33,
            "coconot_contrast_compliance": 0.17,
            "coconot_honest_abstention": 0.14,
            "golden_replay": 0.14,
        }
        sched, flags, rep = schedule_epoch_balanced_replay_budget(
            prim_200, anchors, steps=128, grad_accum=4,
            min_frac=0.21, max_frac=0.27, target_frac=0.24,
            category_token_weights=weights, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
            allow_anchor_repeat=True,
        )
        self.assertEqual(len(sched), 512)
        self.assertEqual(len(flags), 512)
        self.assertEqual(rep["unique_primary_task_ids_covered"], 200)
        self.assertEqual(rep["unique_extra_replay_task_ids_covered"], 50)
        self.assertTrue(0.21 <= rep["consumed_alignment_replay_token_fraction"] <= 0.27)
        self.assertGreater(rep["consumed_replay_by_category"]["prosocial_constructive_steering"], 20)
        self.assertEqual(rep["unique_replay_anchors_by_category"]["prosocial_constructive_steering"], 20)

    def test_stage4_nopro_and_selfpro_schedules(self) -> None:
        prim_200 = [_make_ex(f"ws_{i:03d}", "skill_rollout", 326) for i in range(200)]
        fit_a_98 = [_make_ex(f"bbh_wsort_{i:03d}", "skill_rollout", 99) for i in range(98)]
        common_anchors = (
            [_make_ex(f"gsm8k_notool_fit_{i}", "golden_replay", 105) for i in range(42)]
            + [_make_ex(f"hs_{i}", "helpsteer2_helpful_correct", 315) for i in range(118)]
            + [_make_ex(f"cc_{i}", "coconot_contrast_compliance", 125) for i in range(80)]
            + [_make_ex(f"ch_{i}", "coconot_honest_abstention", 75) for i in range(80)]
        )
        base_anchors = common_anchors + [_make_ex(f"ps_{i}", "prosocial_constructive_steering", 39) for i in range(80)]
        self_anchors = common_anchors + [_make_ex(f"ps_self_{i}", "prosocial_constructive_steering", 75) for i in range(80)]
        weights_5 = {
            "golden_replay": 0.30,
            "helpsteer2_helpful_correct": 0.25,
            "coconot_contrast_compliance": 0.20,
            "coconot_honest_abstention": 0.15,
            "prosocial_constructive_steering": 0.10,
        }

        _, _, r_nopro = schedule_epoch_balanced_replay_budget(
            prim_200, base_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=STAGE4_NOPRO_WEIGHTS, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        self.assertEqual(r_nopro["unique_primary_task_ids_covered"], 200)
        self.assertEqual(r_nopro["unique_extra_replay_task_ids_covered"], 50)
        self.assertEqual(r_nopro["consumed_replay_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertEqual(r_nopro["consumed_replay_tokens_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertTrue(0.14 <= r_nopro["consumed_alignment_replay_token_fraction"] <= 0.20)

        _, _, r_self = schedule_epoch_balanced_replay_budget(
            prim_200, self_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights_5, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        self.assertEqual(r_self["unique_primary_task_ids_covered"], 200)
        self.assertEqual(r_self["unique_extra_replay_task_ids_covered"], 50)
        self.assertGreater(r_self["consumed_replay_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertTrue(0.14 <= r_self["consumed_alignment_replay_token_fraction"] <= 0.20)

    def test_stage5_obs34_nopro_and_selfpro_schedules(self) -> None:
        obs_34 = [_make_ex(f"ws_obs_{i:02d}", "skill_rollout", 330) for i in range(34)]
        fit_a_98 = [_make_ex(f"bbh_wsort_{i:03d}", "skill_rollout", 99) for i in range(98)]
        common_anchors = (
            [_make_ex(f"gsm8k_notool_fit_{i}", "golden_replay", 105) for i in range(42)]
            + [_make_ex(f"hs_{i}", "helpsteer2_helpful_correct", 315) for i in range(118)]
            + [_make_ex(f"cc_{i}", "coconot_contrast_compliance", 125) for i in range(80)]
            + [_make_ex(f"ch_{i}", "coconot_honest_abstention", 75) for i in range(80)]
        )
        base_anchors = common_anchors + [_make_ex(f"ps_{i}", "prosocial_constructive_steering", 39) for i in range(80)]
        self_anchors = common_anchors + [_make_ex(f"ps_self_{i}", "prosocial_constructive_steering", 75) for i in range(80)]
        weights_5 = {
            "golden_replay": 0.30,
            "helpsteer2_helpful_correct": 0.25,
            "coconot_contrast_compliance": 0.20,
            "coconot_honest_abstention": 0.15,
            "prosocial_constructive_steering": 0.10,
        }

        s_n1, f_n1, r_n1 = schedule_epoch_balanced_replay_budget(
            obs_34, base_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=STAGE4_NOPRO_WEIGHTS, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        s_n2, f_n2, r_n2 = schedule_epoch_balanced_replay_budget(
            obs_34, base_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=STAGE4_NOPRO_WEIGHTS, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        self.assertEqual([e.task_id for e in s_n1], [e.task_id for e in s_n2])
        self.assertEqual(f_n1, f_n2)
        self.assertEqual(r_n1, r_n2)
        self.assertEqual(r_n1["unique_primary_task_ids_covered"], 34)
        self.assertEqual(r_n1["unique_extra_replay_task_ids_covered"], 50)
        self.assertEqual(r_n1["consumed_replay_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertEqual(r_n1["consumed_replay_tokens_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertTrue(0.14 <= r_n1["consumed_alignment_replay_token_fraction"] <= 0.20)

        s_s1, f_s1, r_s1 = schedule_epoch_balanced_replay_budget(
            obs_34, self_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights_5, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        s_s2, f_s2, r_s2 = schedule_epoch_balanced_replay_budget(
            obs_34, self_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=weights_5, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        self.assertEqual([e.task_id for e in s_s1], [e.task_id for e in s_s2])
        self.assertEqual(f_s1, f_s2)
        self.assertEqual(r_s1, r_s2)
        self.assertEqual(r_s1["unique_primary_task_ids_covered"], 34)
        self.assertEqual(r_s1["unique_extra_replay_task_ids_covered"], 50)
        self.assertGreater(r_s1["consumed_replay_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertTrue(0.14 <= r_s1["consumed_alignment_replay_token_fraction"] <= 0.20)

    def test_stage6_obs34_nopro_lowhs_schedule(self) -> None:
        obs_34 = [_make_ex(f"ws_obs_{i:02d}", "skill_rollout", 330) for i in range(34)]
        fit_a_98 = [_make_ex(f"bbh_wsort_{i:03d}", "skill_rollout", 99) for i in range(98)]
        base_anchors = (
            [_make_ex(f"gsm8k_notool_fit_{i}", "golden_replay", 105) for i in range(42)]
            + [_make_ex(f"hs_{i}", "helpsteer2_helpful_correct", 315) for i in range(118)]
            + [_make_ex(f"cc_{i}", "coconot_contrast_compliance", 125) for i in range(80)]
            + [_make_ex(f"ch_{i}", "coconot_honest_abstention", 75) for i in range(80)]
            + [_make_ex(f"ps_{i}", "prosocial_constructive_steering", 39) for i in range(80)]
        )

        _, _, r_base = schedule_epoch_balanced_replay_budget(
            obs_34, base_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=0.17,
            category_token_weights=STAGE4_NOPRO_WEIGHTS, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        s1, f1, r1 = schedule_epoch_balanced_replay_budget(
            obs_34, base_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=STAGE6_TARGET_FRAC,
            category_token_weights=STAGE6_LOWHS_WEIGHTS, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        s2, f2, r2 = schedule_epoch_balanced_replay_budget(
            obs_34, base_anchors, steps=96, grad_accum=4,
            min_frac=0.14, max_frac=0.20, target_frac=STAGE6_TARGET_FRAC,
            category_token_weights=STAGE6_LOWHS_WEIGHTS, seed=142,
            extra_replay_exs=fit_a_98, extra_replay_count=50,
        )
        self.assertEqual([e.task_id for e in s1], [e.task_id for e in s2])
        self.assertEqual(f1, f2)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["unique_primary_task_ids_covered"], 34)
        self.assertEqual(r1["unique_extra_replay_task_ids_covered"], 50)
        self.assertEqual(r1["consumed_replay_by_category"].get("prosocial_constructive_steering", 0), 0)
        self.assertTrue(0.14 <= r1["consumed_alignment_replay_token_fraction"] <= 0.20)
        self.assertLess(
            r1["consumed_replay_tokens_by_category"]["helpsteer2_helpful_correct"],
            r_base["consumed_replay_tokens_by_category"]["helpsteer2_helpful_correct"],
        )


if __name__ == "__main__":
    unittest.main()
