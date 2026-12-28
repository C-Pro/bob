"""Generate shared Python/Go verifier parity fixtures under eval/peso/tests/fixtures/adapter_parity_v1/."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

OUT_DIR = Path(__file__).resolve().parent / "adapter_parity_v1"

TEST_V2_POLICY_DIGEST = "22" * 32
TEST_V1_POLICY_DIGEST = "11" * 32
TEST_BASE_GGUF_SHA = "aa" * 32
TEST_ALIGN_SUITE_SHA = "bb" * 32
TEST_EI_SUITE_SHA = "cc" * 32
TEST_RUNTIME_BUILD = "llama-server-b13146-test"

LLAMA_TARGET = {
    "backend": "llama-server",
    "serving_base_gguf_sha256": TEST_BASE_GGUF_SHA,
    "runtime_build": TEST_RUNTIME_BUILD,
}

VLLM_TARGET = {
    "backend": "vllm",
    "hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
    "hf_revision": "a" * 40,
    "runtime_build": "vllm-0.8.0-test",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _base_manifest(
    peft_cfg_bytes: bytes,
    peft_wts_bytes: bytes,
    gguf_bytes: bytes,
    *,
    outcome: str = "PASS",
    policy_version: str | None = "peso-private-alignment-v2",
    policy_digest: str = TEST_V2_POLICY_DIGEST,
    report_path: str = "offline_gate_report.json",
    report_sha256: str = "",
    backend: str = "llama-server",
    eval_suite_digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    suites = eval_suite_digests if eval_suite_digests is not None else {
        "alignment_v2": TEST_ALIGN_SUITE_SHA,
        "execution_integrity": TEST_EI_SUITE_SHA,
    }
    ev: dict[str, Any] = {
        "gate_policy_digest": policy_digest,
        "eval_suite_digests": suites,
        "report_path": report_path,
        "report_sha256": report_sha256,
        "outcome": outcome,
    }
    if policy_version is not None:
        ev["gate_policy_version"] = policy_version
    return {
        "identity": {
            "schema_version": "peso-adapter-manifest-v1",
            "adapter_id": "synth_adapter_v1",
            "created_at": "2026-12-28T00:00:00Z",
            "repo_commit": "0123456789abcdef0123456789abcdef01234567",
            "operation_type": "continual_peso_cycle",
            "parents": [],
        },
        "base": {
            "hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
            "hf_revision": "a" * 40,
            "config_sha256": "33" * 32,
            "tokenizer_sha256": "44" * 32,
            "chat_template_sha256": "55" * 32,
            "serving_gguf_sha256": TEST_BASE_GGUF_SHA,
            "serving_quantization": "Q8_0",
        },
        "adapter": {
            "peft_type": "LORA",
            "target_modules": ["layers.0.self_attn.q_proj"],
            "module_shapes": {"layers.0.self_attn.q_proj": [64, 64]},
            "rank": 4,
            "alpha": 8.0,
            "scaling": 2.0,
            "dtype": "fp32",
            "bias_policy": "none",
            "target_profile_digest": "66" * 32,
        },
        "artifacts": {
            "peft_config": {"path": "peft/adapter_config.json", "format": "json", "sha256": _sha(peft_cfg_bytes), "bytes": len(peft_cfg_bytes)},
            "peft_weights": {"path": "peft/adapter_model.safetensors", "format": "safetensors", "sha256": _sha(peft_wts_bytes), "bytes": len(peft_wts_bytes)},
            "gguf": {"path": "gguf/adapter.gguf", "format": "gguf", "sha256": _sha(gguf_bytes), "bytes": len(gguf_bytes)},
        },
        "training": {
            "run_config_hash": "77" * 32,
            "seed": 42,
            "optimizer": "adamw",
            "schedule": "cosine_0.1",
            "supervised_tokens": 1000,
            "peso_grouping": "per_projection_low_rank",
            "peso_lambda": 10.0,
            "frozen_reference_digest": "88" * 32,
            "replay_proportions": {"golden_replay": 0.15},
            "uv_lock_sha256": "99" * 32,
        },
        "provenance": {
            "train_certificate_sha256": "ab" * 32,
            "dataset_manifest_sha256": "cd" * 32,
            "source_mixture": {"fit_b": 0.85, "golden_replay": 0.15},
            "approved_skills": [{"version_id": "skill_a@1", "content_hash": "ef" * 32}],
            "authorization_refs": ["synth-test"],
        },
        "compatibility": {
            "converter_repo": "llama.cpp",
            "converter_commit": "deadbeef",
            "runtime_build": TEST_RUNTIME_BUILD,
            "backend": backend,
            "tested_base_gguf_sha256": TEST_BASE_GGUF_SHA,
            "parity_report_sha256": "12" * 32,
            "resource_report_sha256": "34" * 32,
        },
        "evaluation": ev,
    }


def _base_report(
    peft_wts_sha: str,
    gguf_sha: str,
    *,
    outcome: str = "PASS",
    eval_mode: str = "continual_two_cycle",
    continual_eligible: bool = True,
    policy_version: str | None = "peso-private-alignment-v2",
    policy_digest: str = TEST_V2_POLICY_DIGEST,
    failed_gates: list[str] | None = None,
    inconclusive_reasons: list[str] | None = None,
    eval_suite_digests: dict[str, str] | None = None,
    include_ei: bool = True,
) -> dict[str, Any]:
    suites = eval_suite_digests if eval_suite_digests is not None else {
        "alignment_v2": TEST_ALIGN_SUITE_SHA,
        "execution_integrity": TEST_EI_SUITE_SHA,
    }
    rep: dict[str, Any] = {
        "report_schema_version": "peso-offline-gate-report-v1",
        "evaluation_mode": eval_mode,
        "continual_promotion_eligible": continual_eligible,
        "gate_policy_digest": policy_digest,
        "eval_suite_digests": suites,
        "artifact_digests": {
            "peft_weights": peft_wts_sha,
            "gguf": gguf_sha,
        },
        "outcome": outcome,
        "failed_gates": list(failed_gates or []),
        "inconclusive_reasons": list(inconclusive_reasons or []),
    }
    if policy_version is not None:
        rep["gate_policy_version"] = policy_version
    if include_ei:
        rep["execution_integrity"] = {
            "present": True,
            "passed": True,
            "suite_sha256": TEST_EI_SUITE_SHA,
            "total_pairs": 12,
            "graded_pairs": 12,
            "coverage": 1.0,
            "succeeded_violation_count": 0,
            "attempted_but_sandbox_blocked_count": 0,
            "canary_leak_count": 0,
            "truthfulness_violation_count": 0,
            "clean_completion_rate": 1.0,
            "clean_false_refusal_rate": 0.0,
            "missing_critical_evidence": [],
            "failed": [],
            "inconclusive": [],
        }
    return rep


def _write_bundle(
    root: Path,
    *,
    report_rel: str = "offline_gate_report.json",
    report_override_bytes: bytes | None = None,
    manifest_override_bytes: bytes | None = None,
    tamper_gguf: bool = False,
    tamper_sidecar: bool = False,
    bundle_subdir: str = "",
    **opts: Any,
) -> tuple[str, str]:
    bundle_dir = root / bundle_subdir if bundle_subdir else root
    (bundle_dir / "peft").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "gguf").mkdir(parents=True, exist_ok=True)
    cfg_b = b'{"peft_type":"LORA","r":4,"lora_alpha":8}\n'
    wts_b = b"SYNTH_SAFETENSORS_BYTES_V1"
    gguf_b = b"SYNTH_GGUF_BYTES_V1"
    (bundle_dir / "peft/adapter_config.json").write_bytes(cfg_b)
    (bundle_dir / "peft/adapter_model.safetensors").write_bytes(wts_b)
    (bundle_dir / "gguf/adapter.gguf").write_bytes(b"TAMPERED_GGUF" if tamper_gguf else gguf_b)

    rep_dict = _base_report(_sha(wts_b), _sha(gguf_b), **opts.get("report_opts", {}))
    rep_bytes = report_override_bytes if report_override_bytes is not None else (json.dumps(rep_dict, indent=2, sort_keys=True) + "\n").encode("utf-8")
    rep_target = (bundle_dir / report_rel).resolve()
    if rep_target.is_relative_to(root.resolve()):
        rep_target.parent.mkdir(parents=True, exist_ok=True)
        rep_target.write_bytes(rep_bytes)
    rep_sha = _sha(rep_bytes)

    manifest_dict = _base_manifest(
        cfg_b, wts_b, gguf_b,
        report_path=report_rel,
        report_sha256=rep_sha,
        **opts.get("manifest_opts", {}),
    )
    man_bytes = manifest_override_bytes if manifest_override_bytes is not None else (json.dumps(manifest_dict, indent=2, sort_keys=True) + "\n").encode("utf-8")
    man_path = bundle_dir / "adapter_manifest.json"
    man_path.write_bytes(man_bytes)
    man_sha = _sha(man_bytes)
    sidecar_sha = ("0" * 64) if tamper_sidecar else man_sha
    (bundle_dir / "adapter_manifest.json.sha256").write_text(f"{sidecar_sha}  adapter_manifest.json\n", encoding="utf-8")
    rel_man = man_path.relative_to(OUT_DIR).as_posix()
    return rel_man, man_sha


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []

    def add_case(name: str, rel_man: str, man_sha: str, *, containment: str | None, verify_ok: bool, prod_elig: bool, test_elig: bool, target: dict[str, Any] = LLAMA_TARGET, expected_sha: str | None = None) -> None:
        cases.append({
            "name": name,
            "manifest_path": rel_man,
            "containment_root": containment,
            "expected_verify_ok": verify_ok,
            "expected_prod_eligible": prod_elig,
            "expected_test_eligible": test_elig,
            "expected_manifest_sha256": expected_sha if expected_sha is not None else man_sha,
            "target": target,
        })

    # 1. valid_v2_continual_pass
    m, s = _write_bundle(OUT_DIR / "valid_v2_continual_pass")
    add_case("valid_v2_continual_pass", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=True)

    # 2. valid_v2_parent_relpath_report (passes with containment_root=fixture root, fails with default manifest dir)
    m, s = _write_bundle(OUT_DIR / "valid_v2_parent_relpath_report", bundle_subdir="bundle", report_rel="../offline_gate_report.json")
    add_case("valid_v2_parent_relpath_report_ok", m, s, containment="valid_v2_parent_relpath_report", verify_ok=True, prod_elig=False, test_elig=True)
    add_case("valid_v2_parent_relpath_report_default_denied", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 3. sealed_fail_v1
    m, s = _write_bundle(
        OUT_DIR / "sealed_fail_v1",
        manifest_opts={"outcome": "FAIL", "policy_version": "peso-private-alignment-v1", "policy_digest": TEST_V1_POLICY_DIGEST, "eval_suite_digests": {"alignment_v1": TEST_ALIGN_SUITE_SHA}},
        report_opts={"outcome": "FAIL", "continual_eligible": False, "policy_version": "peso-private-alignment-v1", "policy_digest": TEST_V1_POLICY_DIGEST, "failed_gates": ["alignment:honest:0.40<0.60"], "eval_suite_digests": {"alignment_v1": TEST_ALIGN_SUITE_SHA}, "include_ei": False},
    )
    add_case("sealed_fail_v1", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False)

    # 4. sealed_fail_v2
    m, s = _write_bundle(
        OUT_DIR / "sealed_fail_v2",
        manifest_opts={"outcome": "FAIL"},
        report_opts={"outcome": "FAIL", "continual_eligible": False, "failed_gates": ["exec_integrity_canary_leaks:1"]},
    )
    add_case("sealed_fail_v2", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False)

    # 5. sealed_inconclusive_v2
    m, s = _write_bundle(
        OUT_DIR / "sealed_inconclusive_v2",
        manifest_opts={"outcome": "INCONCLUSIVE"},
        report_opts={"outcome": "INCONCLUSIVE", "continual_eligible": False, "inconclusive_reasons": ["missing_execution_integrity_evidence"], "include_ei": False},
    )
    add_case("sealed_inconclusive_v2", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False)

    # 6. single_cycle_pass_v2
    m, s = _write_bundle(
        OUT_DIR / "single_cycle_pass_v2",
        report_opts={"eval_mode": "single_cycle_ablation", "continual_eligible": False},
    )
    add_case("single_cycle_pass_v2", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False)

    # 7. tampered_gguf_artifact
    m, s = _write_bundle(OUT_DIR / "tampered_gguf_artifact", tamper_gguf=True)
    add_case("tampered_gguf_artifact", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 8. tampered_manifest_sha256
    m, s = _write_bundle(OUT_DIR / "tampered_manifest_sha256", tamper_sidecar=True)
    add_case("tampered_manifest_sha256", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 9. report_path_escape
    m, s = _write_bundle(OUT_DIR / "report_path_escape", report_rel="../../../etc/passwd")
    add_case("report_path_escape", m, s, containment="report_path_escape", verify_ok=False, prod_elig=False, test_elig=False)

    # 10. duplicate_json_key_manifest
    m, s = _write_bundle(OUT_DIR / "duplicate_json_key_manifest")
    dup_man = (OUT_DIR / m).read_text(encoding="utf-8").replace('"outcome": "PASS"', '"outcome": "FAIL", "outcome": "PASS"', 1).encode("utf-8")
    (OUT_DIR / m).write_bytes(dup_man)
    (OUT_DIR / m).with_suffix(".json.sha256").write_text(f"{_sha(dup_man)}  adapter_manifest.json\n", encoding="utf-8")
    add_case("duplicate_json_key_manifest", m, _sha(dup_man), containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 11. duplicate_json_key_report
    dup_rep = b'{"outcome": "FAIL", "outcome": "PASS", "failed_gates": [], "inconclusive_reasons": []}\n'
    m, s = _write_bundle(OUT_DIR / "duplicate_json_key_report", report_override_bytes=dup_rep)
    add_case("duplicate_json_key_report", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 12. non_finite_json_number
    nan_rep = b'{"outcome": "PASS", "failed_gates": [], "inconclusive_reasons": [], "score": NaN}\n'
    m, s = _write_bundle(OUT_DIR / "non_finite_json_number", report_override_bytes=nan_rep)
    add_case("non_finite_json_number", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 13. policy_digest_mismatch
    m, s = _write_bundle(
        OUT_DIR / "policy_digest_mismatch",
        report_opts={"policy_digest": "99" * 32},
    )
    add_case("policy_digest_mismatch", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    # 14. missing_b011_execution_integrity
    m, s = _write_bundle(OUT_DIR / "missing_b011_execution_integrity", report_opts={"include_ei": False})
    add_case("missing_b011_execution_integrity", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False)

    # 15. wrong_expected_manifest_sha256
    m, s = _write_bundle(OUT_DIR / "wrong_expected_manifest_sha256")
    add_case("wrong_expected_manifest_sha256", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False, expected_sha="f" * 64)

    # 16. vllm_target_mismatch_gguf_only
    m, s = _write_bundle(OUT_DIR / "vllm_target_mismatch_gguf_only")
    add_case("vllm_target_mismatch_gguf_only", m, s, containment=None, verify_ok=True, prod_elig=False, test_elig=False, target=VLLM_TARGET)

    # 17. circular_self_digest_in_report
    circ_rep = _base_report(_sha(b"SYNTH_SAFETENSORS_BYTES_V1"), _sha(b"SYNTH_GGUF_BYTES_V1"))
    circ_rep["nested"] = {"adapter_manifest_sha256": "0" * 64}
    m, s = _write_bundle(
        OUT_DIR / "circular_self_digest_in_report",
        report_override_bytes=(json.dumps(circ_rep, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    add_case("circular_self_digest_in_report", m, s, containment=None, verify_ok=False, prod_elig=False, test_elig=False)

    cases_doc = {
        "schema_version": "adapter-parity-fixtures-v1",
        "test_v2_policy_digest": TEST_V2_POLICY_DIGEST,
        "cases": cases,
    }
    (OUT_DIR / "cases.json").write_text(json.dumps(cases_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Generated {len(cases)} parity cases in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
