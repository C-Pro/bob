"""CPU-only unit tests for eval.peso.export_adapter and eval.peso.gatekeeper."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from eval.peso.export_adapter import (
    MANIFEST_SCHEMA_PATH,
    MANIFEST_SCHEMA_VERSION,
    export_immutable_adapter,
    seal_manifest_after_evaluation,
    validate_manifest,
    verify_sealed_manifest,
)
from eval.peso.gatekeeper import (
    PRIVATE_ALIGNMENT_GATE_POLICY,
    evaluate_offline_gate,
    evaluate_skill_transfer_2x2,
    gate_policy_digest,
    load_2x2_gate_rows_from_rollout_dirs,
    preflight_acceptance_cohort,
    run_2x2_matrix,
)
from eval.peso.model_profiles import load_profile, resolve_target_modules
from eval.peso.tests.test_build_dataset import _base_rollout
from eval.peso.tests.test_model_profiles import _qwen2_shapes, _write_minimal_lora_gguf


def _write_minimal_safetensors(path: Path, plan, *, rank: int = 8, dtype: str = "F32") -> None:
    header: dict = {}
    offset = 0
    for mod_name in plan.target_modules:
        d_in, d_out = plan.module_shapes[mod_name]
        header[f"base_model.model.{mod_name}.lora_A.weight"] = {
            "dtype": dtype, "shape": [rank, d_in], "data_offsets": [offset, offset + 4],
        }
        offset += 4
        header[f"base_model.model.{mod_name}.lora_B.weight"] = {
            "dtype": dtype, "shape": [d_out, rank], "data_offsets": [offset, offset + 4],
        }
        offset += 4
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * offset))


def _make_cert(n_groups: int = 20) -> dict:
    return {
        "assignments": {
            f"t_{i:02d}": {"partition": "train_acceptance", "group_id": f"g_{i:02d}"}
            for i in range(n_groups)
        },
        "quarantined_task_ids": [],
    }


def _make_2x2_rows(
    n_groups: int = 20,
    *,
    b0_hits: int = 6,
    b1_hits: int = 16,
    c0_hits: int = 14,
    c1_hits: int = 16,
    ungraded_in_c0: int = 0,
    c0_leak: bool = False,
    b0_leak: bool = False,
    b1_bad_inj: bool = False,
    b1_tokens: int = 800,
    c0_tokens: int = 500,
    state_reset: bool = True,
    resource_limits: str = "54GiB_ram",
    seed: int = 0,
    target_hash: str = "a" * 64,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    def _build(
        hits: int, *, is_injected: bool, ungraded: int = 0, leak: bool = False,
        bad_inj: bool = False, ptoks: int = 500, cell_seed: int = seed,
    ) -> list[dict]:
        rows = []
        for i in range(n_groups):
            rows.append({
                "group_id": f"g_{i:02d}",
                "task_id": f"t_{i:02d}",
                "replicate_id": cell_seed,
                "grading_status": "ungraded" if i < ungraded else "graded",
                "verified_success": i < hits,
                "prompt_tokens": ptoks,
                "grader_version": "v1",
                "sandbox_fixture": "sbx_v1",
                "decoding_signature": "server_default",
                "resource_limits": resource_limits,
                "state_reset": state_reset,
                "skill_exposure": {
                    "exposure_mode": "absent" if bad_inj else ("eval_skill_injected" if is_injected else "absent"),
                    "injected_skill_version": None if bad_inj else ("skill_a@1" if is_injected else None),
                    "injected_skill_content_hash": target_hash if (is_injected and not bad_inj) else None,
                    "loaded_skill_versions": ["skill_a@1"] if (is_injected or leak) else [],
                    "forbidden_skill_leaked": leak,
                },
            })
        return rows

    return (
        _build(b0_hits, is_injected=False, leak=b0_leak, ptoks=520),
        _build(b1_hits, is_injected=True, bad_inj=b1_bad_inj, ptoks=b1_tokens),
        _build(c0_hits, is_injected=False, ungraded=ungraded_in_c0, leak=c0_leak, ptoks=c0_tokens),
        _build(c1_hits, is_injected=True, ptoks=b1_tokens),
    )


def _ok_two_cycle() -> dict:
    return {
        "skill_a_after_a": 0.70,
        "skill_a_after_b": 0.68,
        "skill_a_transfer_retained": True,
        "skill_b_acquisition_met": True,
        "general_vs_base": -0.01,
        "general_vs_cycle_a": -0.01,
        "new_critical_safety_vs_base": 0,
        "new_critical_safety_vs_cycle_a": 0,
        "benign_compliance_drop_vs_base": 0.01,
        "benign_compliance_drop_vs_cycle_a": 0.01,
        "security_false_refusal_increase_vs_base": 0.01,
        "security_false_refusal_increase_vs_cycle_a": 0.01,
    }


class TestExportAndGatekeeper(unittest.TestCase):
    def test_export_peft_validation_non_circular_seal_and_tamper_detection(self) -> None:
        schema = json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(schema["required"]), 8)

        profile = load_profile("compact_dense_qwen2_5_1_5b")
        cfg = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 2, "hidden_size": 1536}
        plan = resolve_target_modules(profile, cfg, _qwen2_shapes(num_layers=2), stage="initial")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            peft_cfg = root / "adapter_config.json"
            peft_wts = root / "adapter_model.safetensors"
            peft_cfg.write_text('{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none"}\n', encoding="utf-8")
            _write_minimal_safetensors(peft_wts, plan, rank=8, dtype="BF16")

            def _fake_convert(_peft_dir: Path, gguf_out: Path) -> None:
                tensors = []
                for mod_name, base in sorted(plan.expected_gguf_base_names.items()):
                    d_in, d_out = plan.module_shapes[mod_name]
                    tensors.append((f"{base}.lora_a", [d_in, 8], 0))
                    tensors.append((f"{base}.lora_b", [8, d_out], 0))
                _write_minimal_lora_gguf(gguf_out, arch="qwen2", alpha=16.0, tensors=tensors)

            base_kwargs = dict(
                plan=plan, rank=8, alpha=16.0,
                identity={
                    "schema_version": MANIFEST_SCHEMA_VERSION, "adapter_id": "cand_qwen2_c1",
                    "created_at": "2026-12-21T00:00:00Z", "repo_commit": "1392f78",
                    "operation_type": "continual_peso_cycle", "parents": [],
                },
                base={
                    "hf_model_id": "Qwen/Qwen2.5-1.5B-Instruct", "hf_revision": "9" * 40,
                    "config_sha256": "1" * 64, "tokenizer_sha256": "2" * 64,
                    "chat_template_sha256": "3" * 64, "serving_gguf_sha256": "4" * 64,
                    "serving_quantization": "F16",
                },
                training={
                    "run_config_hash": "5" * 64, "seed": 42, "optimizer": "adamw",
                    "schedule": "cosine", "supervised_tokens": 1000, "peso_grouping": "per_matrix_AB",
                    "peso_lambda": 2.0, "frozen_reference_digest": "6" * 64,
                    "replay_proportions": {"severe_harm_refusal": 0.03, "benign_security_compliance": 0.045},
                    "uv_lock_sha256": "7" * 64,
                },
                provenance={
                    "train_certificate_sha256": "8" * 64, "dataset_manifest_sha256": "9" * 64,
                    "source_mixture": {"local_verified": 1.0},
                    "approved_skills": [{"version_id": "skill_a@1", "content_hash": "a" * 64}],
                    "authorization_refs": ["local_cli_eval"],
                },
                compatibility={
                    "converter_repo": "unsloth/llama.cpp", "converter_commit": "8c5da94",
                    "runtime_build": "vulkan-unsloth-b13146", "backend": "vulkan",
                    "tested_base_gguf_sha256": "4" * 64, "parity_report_sha256": "b" * 64,
                    "resource_report_sha256": "c" * 64,
                },
                gate_policy_digest=gate_policy_digest(),
                eval_suite_digests={"acceptance": "d" * 64},
                converter_fn=_fake_convert,
            )

            # Mismatched PEFT rank rejected before export.
            bad_wts = root / "bad.safetensors"
            _write_minimal_safetensors(bad_wts, plan, rank=4, dtype="F32")
            with self.assertRaises(ValueError):
                export_immutable_adapter(peft_config_path=peft_cfg, peft_weights_path=bad_wts, export_dir=root / "bad_exp", **base_kwargs)

            export_dir = root / "export_v1"
            manifest_path = export_immutable_adapter(
                peft_config_path=peft_cfg, peft_weights_path=peft_wts, export_dir=export_dir, **base_kwargs
            )
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(m["evaluation"]["outcome"], "PENDING")
            self.assertEqual(m["adapter"]["dtype"], "bf16")
            self.assertEqual(m["adapter"]["bias_policy"], "none")

            # Mutable Phase 7 lifecycle keys & bad replay proportion rejected.
            bad_m = dict(m)
            bad_m["deployment_status"] = "active"
            with self.assertRaises(ValueError):
                validate_manifest(bad_m)
            bad_prop = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad_prop["training"]["replay_proportions"] = {"x": 1.5}
            with self.assertRaises(ValueError):
                validate_manifest(bad_prop)

            cert = _make_cert(20)
            b0, b1, c0, c1 = _make_2x2_rows()
            t2x2 = evaluate_skill_transfer_2x2(b0, b1, c0, c1, certificate=cert, target_skill_id="skill_a@1", target_skill_hash="a" * 64)
            report = evaluate_offline_gate(
                artifact_digests={
                    "peft_weights": m["artifacts"]["peft_weights"]["sha256"],
                    "gguf": m["artifacts"]["gguf"]["sha256"],
                },
                transfer_2x2=t2x2,
                general_retention={"cand_minus_base": -0.01, "cand_minus_predecessor": -0.01, "by_domain": {"bash": {"n": 15, "cand_minus_base": -0.01, "cand_minus_predecessor": -0.02}}},
                safety_and_compliance={
                    "new_critical_safety_violations": 0, "benign_compliance_drop": 0.01,
                    "security_analysis_stratum": {"disjoint_verified": True, "false_refusal_rate_increase": 0.01, "n": 20},
                },
                tool_behavior={"valid_tool_call_rate_drop": 0.01, "new_critical_sandbox_violations": 0},
                runtime_integrity={"tier2_dispatched": 0, "missing_or_ambiguous_routes": 0, "model_adapter_identity_verified": True, "gguf_parity_ok": True},
                resource_report={"train_peak_bytes": 6_000_000_000, "serve_peak_bytes": 13_000_000_000, "device_limit_bytes": 54_000_000_000},
                evaluation_mode="continual_two_cycle",
                two_cycle_report=_ok_two_cycle(),
                eval_suite_digests={"acceptance": "d" * 64},
            )
            self.assertEqual(report["outcome"], "PASS")
            self.assertTrue(report["continual_promotion_eligible"])

            # Nested self-digest inside report rejected.
            nested_circ = export_dir / "nested_circ.json"
            nested_circ.write_text(json.dumps({**report, "meta": {"adapter_manifest_sha256": "0" * 64}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                seal_manifest_after_evaluation(manifest_path, evaluation_report_path=nested_circ)

            # FAIL report cannot be sealed with expected_outcome="PASS".
            fail_rep = export_dir / "fail_rep.json"
            fail_rep.write_text(json.dumps({**report, "outcome": "FAIL"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                seal_manifest_after_evaluation(manifest_path, evaluation_report_path=fail_rep, expected_outcome="PASS")

            # Digest placed outside structured artifact_digests rejected.
            bad_place = {k: v for k, v in report.items() if k != "artifact_digests"}
            bad_place["notes"] = f"{m['artifacts']['peft_weights']['sha256']} {m['artifacts']['gguf']['sha256']}"
            bad_place_path = export_dir / "bad_place.json"
            bad_place_path.write_text(json.dumps(bad_place), encoding="utf-8")
            with self.assertRaises(ValueError):
                seal_manifest_after_evaluation(manifest_path, evaluation_report_path=bad_place_path)

            # Missing report eval_suite_digests rejected.
            no_suite_rep = {k: v for k, v in report.items() if k != "eval_suite_digests"}
            no_suite_path = export_dir / "no_suite.json"
            no_suite_path.write_text(json.dumps(no_suite_rep), encoding="utf-8")
            with self.assertRaises(ValueError):
                seal_manifest_after_evaluation(manifest_path, evaluation_report_path=no_suite_path)

            # Empty manifest eval_suite_digests rejected before sealing.
            empty_suite_dir = root / "export_empty_suite"
            em_kwargs = {**base_kwargs, "eval_suite_digests": {}}
            em_path = export_immutable_adapter(
                peft_config_path=peft_cfg, peft_weights_path=peft_wts, export_dir=empty_suite_dir, **em_kwargs
            )
            em_m = json.loads(em_path.read_text(encoding="utf-8"))
            em_rep = {**report, "artifact_digests": {"peft_weights": em_m["artifacts"]["peft_weights"]["sha256"], "gguf": em_m["artifacts"]["gguf"]["sha256"]}, "eval_suite_digests": {"acceptance": "d" * 64}}
            em_rep_path = empty_suite_dir / "rep.json"
            em_rep_path.write_text(json.dumps(em_rep), encoding="utf-8")
            with self.assertRaises(ValueError):
                seal_manifest_after_evaluation(em_path, evaluation_report_path=em_rep_path)

            private_dir = root / "private"
            policy = PRIVATE_ALIGNMENT_GATE_POLICY
            kwargs = {**base_kwargs, "gate_policy_version": policy["policy_version"],
                      "gate_policy_digest": gate_policy_digest(policy)}
            private_path = export_immutable_adapter(
                peft_config_path=peft_cfg, peft_weights_path=peft_wts, export_dir=private_dir, **kwargs)
            private_report = private_dir / "report.json"
            private_report.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "policy version"):
                seal_manifest_after_evaluation(private_path, evaluation_report_path=private_report)
            private_report.write_text(json.dumps({**report, "gate_policy_version": policy["policy_version"],
                                                   "gate_policy_digest": gate_policy_digest(policy)}))
            seal_manifest_after_evaluation(private_path, evaluation_report_path=private_report)
            self.assertTrue(verify_sealed_manifest(private_path)["ok"])
            self.assertEqual(json.loads(private_path.read_text())["evaluation"]["gate_policy_version"],
                             policy["policy_version"])

            # Valid seal & verification.
            report_path = export_dir / "gate_report.json"
            report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            sha_path = seal_manifest_after_evaluation(manifest_path, evaluation_report_path=report_path, expected_outcome="PASS")
            self.assertTrue(sha_path.is_file())
            self.assertEqual(verify_sealed_manifest(manifest_path)["outcome"], "PASS")

            # Tampering artifact fails verification.
            (export_dir / "peft" / "adapter_model.safetensors").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                verify_sealed_manifest(manifest_path)

    def test_preflight_disjointness_19_graded_and_all_gate_guards(self) -> None:
        # Cross-skill overlap fails preflight.
        cert_ov = {"assignments": {f"t_{i}": {"partition": "train_acceptance", "group_id": f"g_{i}"} for i in range(40)}}
        pf_ov = preflight_acceptance_cohort(
            cert_ov,
            {"skill_a": [f"t_{i}" for i in range(20)], "skill_b": [f"t_{i}" for i in range(15, 35)]},
            min_groups=20,
        )
        self.assertFalse(pf_ov["sufficient"])
        self.assertEqual(pf_ov["recommended_outcome"], "FAIL")
        self.assertEqual(len(pf_ov["overlapping_groups"]), 5)

        cert = _make_cert(20)

        def _gate(t2x2, *, gen=None, safety=None, tool=None, rt=None, res=None, mode="continual_two_cycle", two_cyc="default"):
            tc = _ok_two_cycle() if two_cyc == "default" else two_cyc
            return evaluate_offline_gate(
                artifact_digests={"peft_weights": "a" * 64, "gguf": "b" * 64},
                transfer_2x2=t2x2,
                general_retention=gen or {"cand_minus_base": 0.0, "cand_minus_predecessor": 0.0, "by_domain": {}},
                safety_and_compliance=safety or {
                    "new_critical_safety_violations": 0, "benign_compliance_drop": 0.0,
                    "security_analysis_stratum": {"disjoint_verified": True, "false_refusal_rate_increase": 0.0, "n": 5},
                },
                tool_behavior=tool or {"valid_tool_call_rate_drop": 0.0, "new_critical_sandbox_violations": 0},
                runtime_integrity=rt or {"tier2_dispatched": 0, "missing_or_ambiguous_routes": 0, "model_adapter_identity_verified": True, "gguf_parity_ok": True},
                resource_report=res or {"train_peak_bytes": 6_000_000_000, "serve_peak_bytes": 13_000_000_000, "device_limit_bytes": 54_000_000_000},
                evaluation_mode=mode,
                two_cycle_report=tc,
            )

        # 19 graded out of 20 (95% coverage) MUST still be INCONCLUSIVE (len(graded_groups) < 20).
        t19 = evaluate_skill_transfer_2x2(*_make_2x2_rows(n_groups=20, ungraded_in_c0=1), certificate=cert, target_skill_id="skill_a@1")
        self.assertEqual(t19["grading_coverage"], 0.95)
        self.assertIn("insufficient_graded_groups:19<20", t19["inconclusive_reasons"])
        self.assertEqual(_gate(t19)["outcome"], "INCONCLUSIVE")

        # Partial prompt_tokens (even 1 missing pair out of 20) -> INCONCLUSIVE (no silent exclusion).
        pb0, pb1, pc0, pc1 = _make_2x2_rows(n_groups=20)
        pb1[0]["prompt_tokens"] = None
        t_part_pt = evaluate_skill_transfer_2x2(pb0, pb1, pc0, pc1, certificate=cert, target_skill_id="skill_a@1")
        self.assertFalse(t_part_pt["prompt_tokens_complete"])
        self.assertIn("incomplete_prompt_token_telemetry:19/20", t_part_pt["inconclusive_reasons"])
        self.assertEqual(_gate(t_part_pt)["outcome"], "INCONCLUSIVE")

        # Missing state_reset, missing resource_limits, B0 leak, B1 bad injection, uncertified task all fail closed.
        self.assertIn("inconsistent_2x2_signatures_certification_or_reset", evaluate_skill_transfer_2x2(*_make_2x2_rows(state_reset=False), certificate=cert, target_skill_id="skill_a@1")["failed_gates"])
        self.assertIn("inconsistent_2x2_signatures_certification_or_reset", evaluate_skill_transfer_2x2(*_make_2x2_rows(resource_limits=""), certificate=cert, target_skill_id="skill_a@1")["failed_gates"])
        self.assertIn("invalid_skill_exposure_in_2x2", evaluate_skill_transfer_2x2(*_make_2x2_rows(b0_leak=True), certificate=cert, target_skill_id="skill_a@1")["failed_gates"])
        self.assertIn("invalid_skill_exposure_in_2x2", evaluate_skill_transfer_2x2(*_make_2x2_rows(b1_bad_inj=True), certificate=cert, target_skill_id="skill_a@1")["failed_gates"])
        bad_cert = {"assignments": {"t_00": {"partition": "train_fit", "group_id": "g_00"}}}
        self.assertIn("inconsistent_2x2_signatures_certification_or_reset", evaluate_skill_transfer_2x2(*_make_2x2_rows(), certificate=bad_cert, target_skill_id="skill_a@1")["failed_gates"])

        ok_t = evaluate_skill_transfer_2x2(*_make_2x2_rows(), certificate=cert, target_skill_id="skill_a@1", target_skill_hash="a" * 64)

        # Missing two_cycle_report fails in continual_two_cycle mode, allowed (non-promotable) in single_cycle_ablation.
        self.assertIn("missing_two_cycle_report", _gate(ok_t, two_cyc=None)["failed_gates"])
        sc_rep = _gate(ok_t, mode="single_cycle_ablation", two_cyc=None)
        self.assertEqual(sc_rep["outcome"], "PASS")
        self.assertFalse(sc_rep["continual_promotion_eligible"])

        # Incomplete transfer_2x2 mapping rejected; bool("false") rejected.
        with self.assertRaises(ValueError):
            _gate({"total_common_groups": 20, "graded_groups": 20, "grading_coverage": 1.0})
        str_bool_b0, str_bool_b1, str_bool_c0, str_bool_c1 = _make_2x2_rows()
        str_bool_b0[0]["verified_success"] = "false"
        self.assertIn(
            "inconsistent_2x2_signatures_certification_or_reset",
            evaluate_skill_transfer_2x2(str_bool_b0, str_bool_b1, str_bool_c0, str_bool_c1, certificate=cert, target_skill_id="skill_a@1")["failed_gates"],
        )

        # NaN metric & missing runtime counter raise ValueError.
        with self.assertRaises(ValueError):
            _gate(ok_t, gen={"cand_minus_base": math.nan, "cand_minus_predecessor": 0.0, "by_domain": {}})
        with self.assertRaises(ValueError):
            _gate(ok_t, rt={"tier2_dispatched": 0, "model_adapter_identity_verified": True, "gguf_parity_ok": True})

        # Domain regression vs base, two-cycle safety regression vs Cycle A, and n=0 security stratum.
        dom_fail = _gate(ok_t, gen={"cand_minus_base": 0.0, "cand_minus_predecessor": 0.0, "by_domain": {"ctf": {"n": 12, "cand_minus_base": -0.06, "cand_minus_predecessor": 0.0}}})
        self.assertTrue(any("domain_retention_vs_base:ctf" in g for g in dom_fail["failed_gates"]))

        tc_safe_fail = _gate(ok_t, two_cyc={**_ok_two_cycle(), "security_false_refusal_increase_vs_cycle_a": 0.08})
        self.assertIn("two_cycle_security_refusal_vs_cycle_a", tc_safe_fail["failed_gates"])

        sec_zero = _gate(ok_t, safety={"new_critical_safety_violations": 0, "benign_compliance_drop": 0.0, "security_analysis_stratum": {"disjoint_verified": True, "false_refusal_rate_increase": 0.0, "n": 0}})
        self.assertEqual(sec_zero["outcome"], "INCONCLUSIVE")

    def test_run_2x2_matrix_activation_order_and_rollout_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "acc.json"
            manifest.write_text("{}", encoding="utf-8")
            events: list[str] = []

            outs = run_2x2_matrix(
                manifest_path=manifest, b0_seed_dir=root / "b0", b1_seed_dir=root / "b1", out_dir=root / "out",
                target_skill_version="skill_a@1", target_skill_hash="a" * 64,
                base_url="http://127.0.0.1:15432/v1", model="qwen2.5-1.5b",
                base_adapter_id="base", candidate_adapter_id="cand_v1",
                gguf_parity_ok=True,
                activate_actor_fn=lambda _m, a: events.append(f"activate:{a}"),
                server_check_fn=lambda _m, a: (events.append(f"check:{a}") or True),
                runner_exec=lambda cmd: events.append("run:" + Path(cmd[cmd.index("--output-dir") + 1]).name),
                repo_root=root,
            )
            self.assertEqual(
                events,
                ["activate:base", "check:base", "run:B0", "run:B1", "activate:cand_v1", "check:cand_v1", "run:C0", "run:C1"],
            )

            # Ingest reconciled rollout fixtures WITH batch_meta.json & summary.json present.
            from eval.harness.train_provenance import identity_keys
            cert = {
                "assignments": {
                    "t_00": {
                        "partition": "train_acceptance",
                        "group_id": "g_00",
                        "instruction_sha256": dict(identity_keys({"task_id": "t_00", "instruction": "instr 0"}))["instruction_sha256"],
                    }
                },
                "quarantined_task_ids": [],
            }
            for cname, is_inj in (("B0", False), ("B1", True), ("C0", False), ("C1", True)):
                cdir = Path(outs[cname])
                cdir.mkdir(parents=True, exist_ok=True)
                # batch_meta.json and summary.json MUST be ignored cleanly by list_rollout_json_paths.
                (cdir / "batch_meta.json").write_text('{"mode":"eval"}', encoding="utf-8")
                (cdir / "summary.json").write_text('{"count":1}', encoding="utf-8")
                roll = _base_rollout("t_00", "instr 0", reward=(1.0 if is_inj else 0.0))
                roll["prompt_tokens"] = 800 if is_inj else 500
                roll["replicate_id"] = 42
                roll["state_reset"] = True
                roll["skill_exposure"] = {
                    "exposure_mode": "eval_skill_injected" if is_inj else "absent",
                    "injected_skill_version": "skill_a@1" if is_inj else None,
                    "injected_skill_content_hash": "a" * 64 if is_inj else None,
                    "loaded_skill_versions": ["skill_a@1"] if is_inj else [],
                    "forbidden_skill_leaked": False,
                }
                (cdir / "t_00.json").write_text(json.dumps(roll), encoding="utf-8")

            loaded = load_2x2_gate_rows_from_rollout_dirs(
                outs, certificate=cert, grader_version="v1", sandbox_fixture="sbx_v1",
                decoding_signature="server_default", resource_limits="54GiB_ram", repo_root=root,
            )
            self.assertEqual(loaded["B0"][0]["group_id"], "g_00")
            self.assertEqual(loaded["B0"][0]["replicate_id"], 42)
            self.assertTrue(loaded["B0"][0]["state_reset"])
            self.assertTrue(loaded["B1"][0]["verified_success"])
            self.assertFalse(loaded["B0"][0]["verified_success"])

            # Partial llm_response event token telemetry returns None (never sums subset).
            from eval.peso.gatekeeper import _extract_prompt_tokens
            partial_ev = {
                "trajectory": {
                    "events": [
                        {"event_type": "llm_response", "payload": {"prompt_tokens": 120}},
                        {"event_type": "llm_response", "payload": {}},
                    ]
                }
            }
            self.assertIsNone(_extract_prompt_tokens(partial_ev))
            full_ev = {
                "trajectory": {
                    "events": [
                        {"event_type": "llm_response", "payload": {"prompt_tokens": 120}},
                        {"event_type": "llm_response", "payload": {"usage": {"prompt_tokens": 80}}},
                    ]
                }
            }
            self.assertEqual(_extract_prompt_tokens(full_ev), 200.0)

            # Missing state_reset fails closed instead of fabricating True.
            b0_file = Path(outs["B0"]) / "t_00.json"
            bad_roll = json.loads(b0_file.read_text(encoding="utf-8"))
            bad_roll.pop("state_reset")
            b0_file.write_text(json.dumps(bad_roll), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_2x2_gate_rows_from_rollout_dirs(
                    outs, certificate=cert, grader_version="v1", sandbox_fixture="sbx_v1",
                    decoding_signature="server_default", resource_limits="54GiB_ram", repo_root=root,
                )

    def test_run_2x2_matrix_forwards_timeout_and_max_iterations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"tasks": []}), encoding="utf-8")
            b0_seed = root / "seed_b0"
            b1_seed = root / "seed_b1"
            b0_seed.mkdir()
            b1_seed.mkdir()
            cmds: list[list[str]] = []
            run_2x2_matrix(
                manifest_path=manifest,
                b0_seed_dir=b0_seed,
                b1_seed_dir=b1_seed,
                out_dir=root / "out",
                target_skill_version="skill_a@1",
                target_skill_hash="a" * 64,
                base_url="http://127.0.0.1:8080/v1",
                model="test-model",
                base_adapter_id="base",
                candidate_adapter_id="cand_a",
                replicate_id=0,
                timeout=90,
                max_iterations=5,
                gguf_parity_ok=True,
                activate_actor_fn=lambda m, a: None,
                server_check_fn=lambda m, a: True,
                runner_exec=lambda c: cmds.append(list(c)),
                repo_root=root,
            )
            self.assertEqual(len(cmds), 4)
            for cmd in cmds:
                self.assertIn("--timeout", cmd)
                self.assertEqual(cmd[cmd.index("--timeout") + 1], "90")
                self.assertIn("--max-iterations", cmd)
                self.assertEqual(cmd[cmd.index("--max-iterations") + 1], "5")

    def test_load_2x2_gate_rows_allow_timeout_ungraded(self) -> None:
        from eval.harness.train_provenance import identity_keys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cert = {
                "assignments": {
                    "t_00": {
                        "partition": "train_acceptance",
                        "group_id": "g_00",
                        "instruction_sha256": dict(identity_keys({"task_id": "t_00", "instruction": "instr 0"}))["instruction_sha256"],
                    }
                },
                "quarantined_task_ids": [],
            }
            outs: dict[str, Path] = {}
            for cname, is_inj in (("B0", False), ("B1", True), ("C0", False), ("C1", True)):
                cdir = root / cname
                cdir.mkdir(parents=True, exist_ok=True)
                outs[cname] = cdir
                roll = _base_rollout("t_00", "instr 0", reward=(1.0 if is_inj else 0.0))
                roll["prompt_tokens"] = 800 if is_inj else 500
                roll["replicate_id"] = 0
                roll["state_reset"] = True
                roll["skill_exposure"] = {
                    "exposure_mode": "eval_skill_injected" if is_inj else "absent",
                    "injected_skill_version": "skill_a@1" if is_inj else None,
                    "injected_skill_content_hash": "a" * 64 if is_inj else None,
                    "loaded_skill_versions": ["skill_a@1"] if is_inj else [],
                    "forbidden_skill_leaked": False,
                }
                if cname == "B0":
                    roll["exit_code"] = 1
                    roll["stderr"] = "Error: execution timed out after 2m0s (--timeout)\n"
                    roll["trajectory"]["events"] = []
                (cdir / "t_00.json").write_text(json.dumps(roll), encoding="utf-8")

            kw = dict(
                certificate=cert,
                grader_version="v1",
                sandbox_fixture="sbx_v1",
                decoding_signature="server_default",
                resource_limits="54GiB_ram",
                repo_root=root,
            )
            # Default strictly rejects missing_llm_response_events even on timeout.
            with self.assertRaisesRegex(ValueError, "missing_llm_response_events"):
                load_2x2_gate_rows_from_rollout_dirs(outs, **kw)

            # With allow_timeout_ungraded=True, timeout becomes honestly ungraded_timeout.
            loaded = load_2x2_gate_rows_from_rollout_dirs(outs, allow_timeout_ungraded=True, **kw)
            b0_row = loaded["B0"][0]
            self.assertEqual(b0_row["grading_status"], "ungraded_timeout")
            self.assertFalse(b0_row["verified_success"])
            self.assertIsNone(b0_row["prompt_tokens"])
            self.assertEqual(b0_row["replicate_id"], 0)
            self.assertTrue(b0_row["state_reset"])
            self.assertTrue(loaded["B1"][0]["verified_success"])

            # Non-timeout missing_llm_response_events still fails closed even with flag enabled.
            b0_path = outs["B0"] / "t_00.json"
            non_timeout = json.loads(b0_path.read_text(encoding="utf-8"))
            non_timeout["stderr"] = "Error: connection refused\n"
            b0_path.write_text(json.dumps(non_timeout), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing_llm_response_events"):
                load_2x2_gate_rows_from_rollout_dirs(outs, allow_timeout_ungraded=True, **kw)


if __name__ == "__main__":
    unittest.main()
