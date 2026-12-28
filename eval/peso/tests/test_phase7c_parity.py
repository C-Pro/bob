"""Cross-verifier parity tests for Phase 7 Milestone 7C.1/7C.2 (Python side)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from eval.peso.export_adapter import (
    PRODUCTION_TRUST_POLICY,
    PromotionTrustPolicy,
    check_promotion_eligibility,
    verify_bundle,
    verify_sealed_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "adapter_parity_v1"


class TestPhase7CParityPython(unittest.TestCase):
    def test_all_shared_parity_fixtures(self) -> None:
        cases_doc = json.loads((FIXTURES_DIR / "cases.json").read_text(encoding="utf-8"))
        test_trust = PromotionTrustPolicy(allowed_v2_policy_digests=frozenset({cases_doc["test_v2_policy_digest"]}))
        self.assertEqual(len(cases_doc["cases"]), 18)

        for case in cases_doc["cases"]:
            name = case["name"]
            man_path = FIXTURES_DIR / case["manifest_path"]
            c_root = (FIXTURES_DIR / case["containment_root"]) if case["containment_root"] else None

            if case["expected_verify_ok"]:
                res = verify_bundle(man_path, containment_root=c_root)
                self.assertTrue(res["ok"], msg=name)
                self.assertTrue(verify_sealed_manifest(man_path, containment_root=c_root)["ok"], msg=name)

                # Production trust policy must reject every synthetic fixture.
                if case["expected_prod_eligible"]:
                    check_promotion_eligibility(
                        res,
                        expected_manifest_sha256=case["expected_manifest_sha256"],
                        target=case["target"],
                        trust_policy=PRODUCTION_TRUST_POLICY,
                    )
                else:
                    with self.assertRaises(ValueError, msg=f"prod should reject {name}"):
                        check_promotion_eligibility(
                            res,
                            expected_manifest_sha256=case["expected_manifest_sha256"],
                            target=case["target"],
                            trust_policy=PRODUCTION_TRUST_POLICY,
                        )

                # Test trust policy must match expected_test_eligible exactly.
                if case["expected_test_eligible"]:
                    elig = check_promotion_eligibility(
                        res,
                        expected_manifest_sha256=case["expected_manifest_sha256"],
                        target=case["target"],
                        trust_policy=test_trust,
                    )
                    self.assertTrue(elig["eligible"], msg=name)
                else:
                    with self.assertRaises(ValueError, msg=f"test trust should reject {name}"):
                        check_promotion_eligibility(
                            res,
                            expected_manifest_sha256=case["expected_manifest_sha256"],
                            target=case["target"],
                            trust_policy=test_trust,
                        )
            else:
                with self.assertRaises((ValueError, FileNotFoundError), msg=f"verify should fail {name}"):
                    verify_bundle(man_path, containment_root=c_root)

    def test_symlink_artifact_and_report_escape_rejected(self) -> None:
        src = FIXTURES_DIR / "valid_v2_continual_pass"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = root / "bundle"
            shutil.copytree(src, bundle)
            outside_gguf = root / "outside.gguf"
            outside_gguf.write_bytes((bundle / "gguf/adapter.gguf").read_bytes())
            (bundle / "gguf/adapter.gguf").unlink()
            os.symlink(outside_gguf, bundle / "gguf/adapter.gguf")
            with self.assertRaisesRegex(ValueError, "Symlink forbidden"):
                verify_bundle(bundle / "adapter_manifest.json")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = root / "bundle"
            shutil.copytree(src, bundle)
            outside_rep = root / "outside_report.json"
            outside_rep.write_bytes((bundle / "offline_gate_report.json").read_bytes())
            (bundle / "offline_gate_report.json").unlink()
            os.symlink(outside_rep, bundle / "offline_gate_report.json")
            with self.assertRaisesRegex(ValueError, "Symlink forbidden"):
                verify_bundle(bundle / "adapter_manifest.json")

    def test_overflowing_json_float_and_post_verify_mutation_rejected(self) -> None:
        from eval.peso.export_adapter import _strict_json_loads
        with self.assertRaisesRegex(ValueError, "overflowing"):
            _strict_json_loads('{"x": 1e999}', "test")

        cases_doc = json.loads((FIXTURES_DIR / "cases.json").read_text(encoding="utf-8"))
        test_trust = PromotionTrustPolicy(allowed_v2_policy_digests=frozenset({cases_doc["test_v2_policy_digest"]}))
        case = cases_doc["cases"][0]
        res = verify_bundle(FIXTURES_DIR / case["manifest_path"])
        # Mutating parsed manifest/report dicts after verify_bundle must NOT bypass raw-byte SHA check.
        res["report"]["execution_integrity"]["canary_leak_count"] = 99
        elig = check_promotion_eligibility(
            res,
            expected_manifest_sha256=case["expected_manifest_sha256"],
            target=case["target"],
            trust_policy=test_trust,
        )
        self.assertTrue(elig["eligible"])
        # Mutating raw_manifest bytes MUST fail eligibility!
        res["raw_manifest"] = res["raw_manifest"] + b" "
        with self.assertRaisesRegex(ValueError, "raw manifest bytes"):
            check_promotion_eligibility(
                res,
                expected_manifest_sha256=case["expected_manifest_sha256"],
                target=case["target"],
                trust_policy=test_trust,
            )

    def test_any_existing_repo_sealed_manifests_rejected_by_prod_eligibility(self) -> None:
        # Check any sealed manifests under eval/peso/runs (if present on disk).
        for man_path in sorted((REPO_ROOT / "eval").rglob("adapter_manifest.json")):
            if not man_path.with_suffix(".json.sha256").is_file():
                continue
            try:
                res = verify_bundle(man_path)
            except (ValueError, FileNotFoundError):
                continue
            with self.assertRaises(ValueError, msg=f"Existing manifest {man_path} must NOT be eligible"):
                check_promotion_eligibility(
                    res,
                    expected_manifest_sha256=res["manifest_sha256"],
                    target={"backend": "llama-server", "serving_base_gguf_sha256": res["manifest"]["base"]["serving_gguf_sha256"]},
                    trust_policy=PRODUCTION_TRUST_POLICY,
                )


if __name__ == "__main__":
    unittest.main()
