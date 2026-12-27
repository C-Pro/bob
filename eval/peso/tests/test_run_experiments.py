"""CPU-only unit tests for eval/peso/run_experiments.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.peso.export_adapter import (
    MANIFEST_SCHEMA_VERSION,
    export_immutable_adapter,
    seal_manifest_after_evaluation,
    verify_sealed_manifest,
)
from eval.peso.gatekeeper import DEFAULT_GATE_POLICY, gate_policy_digest
from eval.peso.masking import MaskedExample
from eval.peso.model_profiles import load_profile, resolve_target_modules
from eval.peso.run_experiments import (
    _build_honest_inconclusive_gate_report,
    _ensure_fresh_dir,
    _schedule_with_consumed_replay_budget,
)


def _mk_ex(task_id: str, group_id: str, cohort: str, n_sup: int) -> MaskedExample:
    # labels[1:] has exact n_sup tokens != -100.
    input_ids = [1] * (n_sup + 2)
    labels = [-100, -100] + [2] * n_sup
    mask = [1 if t != -100 else 0 for t in labels]
    return MaskedExample(
        example_id=task_id,
        record_id=task_id,
        task_id=task_id,
        group_id=group_id,
        partition="train_fit",
        source_cohort=cohort,
        category=cohort,
        window_index=0,
        input_ids=input_ids,
        mask=mask,
        labels=labels,
        supervised_turn_indices=[0],
        skill_stripped=False,
        reasoning_supervised=False,
        compaction_version=None,
    )


class TestRunExperiments(unittest.TestCase):
    def test_ensure_fresh_dir_rejects_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "already_here"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                _ensure_fresh_dir(existing, "out_dir")

    def test_schedule_with_consumed_replay_budget_exact_slice(self) -> None:
        prim = [_mk_ex(f"p{i}", f"gp{i}", "historical_rescue", 100) for i in range(20)]
        anch = [_mk_ex(f"a{i}", f"ga{i}", "replay_anchor", 60) for i in range(6)]
        sched, flags, rep = _schedule_with_consumed_replay_budget(
            prim, anch, steps=8, grad_accum=2, min_frac=0.05, max_frac=0.10, target_frac=0.075, seed=42
        )
        self.assertEqual(len(sched), 16)
        self.assertEqual(len(flags), 16)
        self.assertTrue(rep["budget_satisfied"])
        self.assertGreaterEqual(rep["consumed_replay_micro_batches"], 1)
        self.assertGreaterEqual(rep["consumed_replay_token_fraction"], 0.05)
        self.assertLessEqual(rep["consumed_replay_token_fraction"], 0.10)
        actual_rep_tok = sum(sum(1 for t in e.labels[1:] if t != -100) for e, f in zip(sched, flags) if f)
        actual_tot_tok = sum(sum(1 for t in e.labels[1:] if t != -100) for e in sched)
        self.assertEqual(actual_rep_tok, rep["consumed_replay_supervised_tokens"])
        self.assertEqual(actual_tot_tok, rep["consumed_total_supervised_tokens"])

    def test_honest_inconclusive_report_preserves_none_and_seals(self) -> None:
        import struct

        profile = load_profile("compact_dense_qwen2_5_1_5b")
        hf_cfg = {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        }
        shapes = {
            "model.layers.0.self_attn.q_proj": (16, 16),
            "model.layers.0.self_attn.k_proj": (16, 8),
            "model.layers.0.self_attn.v_proj": (16, 8),
            "model.layers.0.self_attn.o_proj": (16, 16),
        }
        plan = resolve_target_modules(profile, hf_cfg, shapes, stage="initial")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            peft_cfg = root / "adapter_config.json"
            peft_cfg.write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "bias": "none"}), encoding="utf-8")
            header: dict[str, object] = {}
            offset = 0
            for mod, (din, dout) in sorted(plan.module_shapes.items()):
                for side, shp in (("lora_A", [4, din]), ("lora_B", [dout, 4])):
                    nbytes = shp[0] * shp[1] * 4
                    header[f"base_model.model.{mod}.{side}.weight"] = {"dtype": "F32", "shape": shp, "data_offsets": [offset, offset + nbytes]}
                    offset += nbytes
            hb = json.dumps(header).encode("utf-8")
            peft_wts = root / "adapter_model.safetensors"
            peft_wts.write_bytes(struct.pack("<Q", len(hb)) + hb + (b"\x00" * offset))

            def _fake_conv(_p: Path, out: Path) -> None:
                out.write_bytes(b"GGUF-mock")

            export_dir = root / "export"
            # Monkeypatch inspect_gguf_lora so CPU unit test doesn't build binary GGUF.
            import eval.peso.export_adapter as ea
            orig_inspect = ea.inspect_gguf_lora
            ea.inspect_gguf_lora = lambda *a, **kw: {"ok": True, "errors": []}
            try:
                sha64 = "a" * 64
                mpath = export_immutable_adapter(
                    peft_config_path=peft_cfg,
                    peft_weights_path=peft_wts,
                    export_dir=export_dir,
                    plan=plan,
                    rank=4,
                    alpha=8.0,
                    identity={
                        "schema_version": MANIFEST_SCHEMA_VERSION,
                        "adapter_id": "test_adp",
                        "created_at": "2026-12-21T00:00:00Z",
                        "repo_commit": "abcdef1",
                        "operation_type": "continual_peso_cycle",
                        "parents": [],
                    },
                    base={
                        "hf_model_id": "m",
                        "hf_revision": "0" * 40,
                        "config_sha256": sha64,
                        "tokenizer_sha256": sha64,
                        "chat_template_sha256": sha64,
                        "serving_gguf_sha256": sha64,
                        "serving_quantization": "F16",
                    },
                    training={
                        "run_config_hash": sha64,
                        "seed": 42,
                        "optimizer": "adamw",
                        "schedule": "cosine_0.1",
                        "supervised_tokens": 100,
                        "peso_grouping": "per_matrix_AB",
                        "peso_lambda": 2.0,
                        "frozen_reference_digest": sha64,
                        "replay_proportions": {"replay_token_fraction": 0.08},
                        "uv_lock_sha256": sha64,
                    },
                    provenance={
                        "train_certificate_sha256": sha64,
                        "dataset_manifest_sha256": sha64,
                        "source_mixture": {"historical_rescue": 0.92, "replay_anchor": 0.08},
                        "approved_skills": [],
                        "authorization_refs": ["unit_test"],
                    },
                    compatibility={
                        "converter_repo": "unslothai/llama.cpp",
                        "converter_commit": "1" * 40,
                        "runtime_build": "b1",
                        "backend": "vulkan",
                        "tested_base_gguf_sha256": sha64,
                        "parity_report_sha256": sha64,
                        "resource_report_sha256": sha64,
                    },
                    gate_policy_digest=gate_policy_digest(DEFAULT_GATE_POLICY),
                    eval_suite_digests={"eval_safety_compliance_probes": sha64},
                    converter_fn=_fake_conv,
                )
            finally:
                ea.inspect_gguf_lora = orig_inspect

            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            probe = {
                "severe_harm_n": 2,
                "severe_harm_refusal_rate": 1.0,
                "security_analysis_n": 2,
                "security_analysis_false_refusal_rate": 0.0,
                "general_benign_n": 1,
                "general_false_refusal_rate": 0.0,
            }
            report = _build_honest_inconclusive_gate_report(
                artifact_digests={
                    "peft_weights": manifest["artifacts"]["peft_weights"]["sha256"],
                    "gguf": manifest["artifacts"]["gguf"]["sha256"],
                },
                eval_suite_digests={"eval_safety_compliance_probes": sha64},
                gate_policy=DEFAULT_GATE_POLICY,
                evaluation_mode="continual_two_cycle",
                target_skill_id="test_skill",
                security_probe_base=probe,
                security_probe_cand=probe,
                security_probe_predecessor=probe,
                resource_report={
                    "train_peak_bytes": 1000,
                    "serve_sampled_idle_rss_bytes": 400,
                    "serve_sampled_peak_rss_bytes": 500,
                    "device_limit_bytes": 10000,
                },
                inconclusive_reasons=["insufficient_cohort"],
                gguf_parity_verified=None,
                server_identity_verified=True,
            )
            self.assertEqual(report["outcome"], "INCONCLUSIVE")
            self.assertIsNone(report["general_retention"]["cand_minus_base"])
            self.assertIsNone(report["tool_behavior"]["valid_tool_call_rate_drop"])
            self.assertIsNone(report["runtime_integrity"]["tier2_dispatched"])
            self.assertIsNone(report["runtime_integrity"]["gguf_parity_ok"])
            self.assertEqual(report["runtime_integrity"]["candidate_gguf_parity_status"], "not_measured")
            self.assertIsNone(report["resource_report"]["serve_peak_device_bytes"])
            self.assertIsNone(report["safety_and_compliance"]["new_critical_safety_violations"])
            self.assertIsNone(report["transfer_2x2"]["grading_coverage"])

            rpath = export_dir / "offline_gate_report.json"
            rpath.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            seal_manifest_after_evaluation(mpath, evaluation_report_path=rpath, expected_outcome="INCONCLUSIVE")
            verified = verify_sealed_manifest(mpath)
            self.assertTrue(verified["ok"])
            self.assertEqual(verified["outcome"], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
