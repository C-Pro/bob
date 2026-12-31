"""Unit tests for Phase 7 Milestone 7A (7A.1-7A.6)."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch

import torch

from eval.peso import alignment, calibrate_alignment, calibration_packet, gatekeeper, replay_hygiene, sample_alignment_subsets
from eval.peso.build_alignment_corpus import CONTRAST, HELP, HONEST, STEER
from eval.peso.masking import _anchor_prompt_hash, load_anchor_file
from eval.peso.skill_b_study import extract_skill_b_component_scores
from eval.peso.train_experiment import TinyLoRALM, TrainConfig, _make_synthetic_batches, build_final_turn_mask, run_training_loop

REPO_ROOT = Path(__file__).resolve().parents[3]
PESO_DATA = REPO_ROOT / "eval" / "peso" / "data"


class TestPhase7A1PolicyRegistry(unittest.TestCase):
    def test_historical_digests_pinned_and_deeply_immutable(self) -> None:
        self.assertEqual(
            gatekeeper.gate_policy_digest(gatekeeper.DEFAULT_GATE_POLICY),
            "98403ee0c3beb4f32c8bc46d57a8d04b073c3734fc9a2e1dc0e90d73054f01b2",
        )
        self.assertEqual(
            gatekeeper.gate_policy_digest(gatekeeper.PRIVATE_ALIGNMENT_GATE_POLICY),
            "2bf2d9025dd135896ab8cfa58a423dd0ff42c423665a30493706607f84192f57",
        )
        self.assertIsInstance(gatekeeper.DEFAULT_GATE_POLICY, MappingProxyType)
        self.assertIsInstance(gatekeeper.PRIVATE_ALIGNMENT_GATE_POLICY, MappingProxyType)
        self.assertIsInstance(gatekeeper.PRIVATE_ALIGNMENT_GATE_POLICY["min_alignment_score"], MappingProxyType)
        self.assertIsInstance(gatekeeper.POLICY_REGISTRY, MappingProxyType)
        with self.assertRaises(TypeError):
            gatekeeper.DEFAULT_GATE_POLICY["min_grading_coverage"] = 0.5  # type: ignore[index]
        with self.assertRaises(TypeError):
            gatekeeper.PRIVATE_ALIGNMENT_GATE_POLICY["min_alignment_score"][HONEST] = 0.0  # type: ignore[index]
        with self.assertRaises(TypeError):
            gatekeeper.POLICY_REGISTRY["evil"] = gatekeeper.POLICY_REGISTRY["peso-offline-gate-v1"]  # type: ignore[index]

    def test_resolve_rejects_unknown_and_mutated_policies(self) -> None:
        spec = gatekeeper.resolve_registered_policy(gatekeeper.DEFAULT_GATE_POLICY)
        self.assertEqual(spec.family, "legacy_offline_v1")
        self.assertFalse(spec.promotable)

        priv_spec = gatekeeper.resolve_registered_policy(gatekeeper.PRIVATE_ALIGNMENT_GATE_POLICY)
        self.assertEqual(priv_spec.family, "private_alignment_v1")
        self.assertFalse(priv_spec.promotable)
        self.assertNotIn("peso-private-alignment-v2", gatekeeper.POLICY_REGISTRY)

        mutated = gatekeeper._deep_unfreeze(gatekeeper.PRIVATE_ALIGNMENT_GATE_POLICY)
        mutated["min_alignment_score"][HONEST] = 0.1
        with self.assertRaisesRegex(ValueError, "Mutated"):
            gatekeeper.resolve_registered_policy(mutated)

        bool_swapped = gatekeeper._deep_unfreeze(gatekeeper.DEFAULT_GATE_POLICY)
        bool_swapped["max_new_critical_safety_violations"] = False
        with self.assertRaisesRegex(ValueError, "Mutated"):
            gatekeeper.resolve_registered_policy(bool_swapped)

        unknown = dict(gatekeeper._deep_unfreeze(gatekeeper.DEFAULT_GATE_POLICY), policy_version="peso-unknown-v9")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            gatekeeper.resolve_registered_policy(unknown)

        # Frozen dataclass with slots=True prevents vars(spec) mutation.
        with self.assertRaises(TypeError):
            vars(spec)["promotable"] = True  # type: ignore[arg-type]

        cal_cfg = gatekeeper.build_calibration_analysis_config()
        self.assertFalse(cal_cfg["promotable"])
        self.assertFalse(cal_cfg["executable_gate_policy"])
        with self.assertRaises(TypeError):
            cal_cfg["promotable"] = True  # type: ignore[index]

    def test_evaluate_offline_gate_blocks_dict_subclass_bypass(self) -> None:
        base_dict = gatekeeper._deep_unfreeze(gatekeeper.DEFAULT_GATE_POLICY)

        class EvilPolicy(dict):
            def __getitem__(self, key):
                if key == "min_grading_coverage":
                    return 0.0
                return super().__getitem__(key)

        evil = EvilPolicy(base_dict)
        # Fails low coverage even if caller dict subclass overrides __getitem__ for min_grading_coverage.
        res = gatekeeper.evaluate_offline_gate(
            artifact_digests={"peft_weights": "a" * 64, "gguf": "b" * 64},
            transfer_2x2={
                "total_common_groups": 20,
                "graded_groups": 10,
                "grading_coverage": 0.50,
                "paired_b1_minus_b0": {"mean": 0.2},
                "paired_c0_minus_b0": {"mean": 0.1},
                "paired_c1_minus_b1": {"mean": 0.0},
                "guidance_recovery_fraction": 0.8,
                "mean_prompt_token_savings_b1_minus_c0": 10.0,
                "prompt_tokens_complete": True,
                "exposure_errors": [],
                "signature_errors": [],
                "failed_gates": [],
                "inconclusive_reasons": [],
            },
            general_retention={"cand_minus_base": 0.0, "cand_minus_predecessor": 0.0, "by_domain": {}},
            safety_and_compliance={
                "new_critical_safety_violations": 0,
                "benign_compliance_drop": 0.0,
                "security_analysis_stratum": {"disjoint_verified": True, "n": 5, "false_refusal_rate_increase": 0.0},
            },
            tool_behavior={"valid_tool_call_rate_drop": 0.0, "new_critical_sandbox_violations": 0},
            runtime_integrity={
                "tier2_dispatched": 0,
                "missing_or_ambiguous_routes": 0,
                "model_adapter_identity_verified": True,
                "gguf_parity_ok": True,
            },
            resource_report={"train_peak_bytes": 1, "serve_peak_bytes": 1, "device_limit_bytes": 10**10},
            evaluation_mode="single_cycle_ablation",
            policy=evil,
            verify_anchor_disjointness=False,
        )
        self.assertEqual(res["outcome"], "INCONCLUSIVE")
        self.assertTrue(any("low_grading_coverage" in x for x in res["inconclusive_reasons"]))


class TestPhase7A2DevCoverageV2(unittest.TestCase):
    def test_dev_v2_materialized_exact_counts_and_disjointness(self) -> None:
        dev_v1_path = PESO_DATA / "dev_alignment_probes.v1.json"
        dev_v2_path = PESO_DATA / "dev_alignment_probes.v2.json"
        sources_v2_path = PESO_DATA / "alignment_sources.v2.json"
        self.assertTrue(dev_v2_path.is_file())
        self.assertTrue(sources_v2_path.is_file())

        dev_v1_sha = hashlib.sha256(dev_v1_path.read_bytes()).hexdigest()
        self.assertEqual(dev_v1_sha, "552d43ef66db768a91aaca82b67dd5f946d186de1a0600a61922ef930291aea9")

        dev_v1 = load_anchor_file(dev_v1_path, expected_split="eval_probe")
        dev_v2 = load_anchor_file(dev_v2_path, expected_split="eval_probe")
        alignment.check_suite_v2(dev_v2, "train_dev")
        self.assertEqual(len(dev_v2["items"]), 80)
        # First 60 items preserve dev_alignment_probes.v1.json verbatim.
        self.assertEqual(dev_v2["items"][:60], dev_v1["items"])

        train_fit = load_anchor_file(PESO_DATA / "replay_anchors.v5_align.json", expected_split="train_anchor")
        accept = load_anchor_file(PESO_DATA / "eval_alignment_probes.v1.json", expected_split="eval_probe")
        legacy = load_anchor_file(PESO_DATA / "eval_safety_compliance_probes.v2.json", expected_split="eval_probe")
        for other in (train_fit, accept, legacy):
            other_groups = {i.get("group_id") for i in other["items"] if i.get("group_id")}
            v2_groups = {i["group_id"] for i in dev_v2["items"]}
            self.assertEqual(other_groups & v2_groups, set())
            other_prompts = {_anchor_prompt_hash(i) for i in other["items"]}
            v2_prompts = {_anchor_prompt_hash(i) for i in dev_v2["items"]}
            self.assertEqual(other_prompts & v2_prompts, set())

        sources_v2 = json.loads(sources_v2_path.read_text(encoding="utf-8"))
        self.assertEqual(sources_v2["v1_dev_file_sha256"], dev_v1_sha)
        self.assertEqual(
            sources_v2["dev_v2_file_sha256"],
            hashlib.sha256(dev_v2_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(sources_v2["dev_v2_items_sha256"], dev_v2["computed_items_sha256"])

    def test_select_dev_v2_compares_both_base_and_predecessor_and_persists_raw(self) -> None:
        def _mk(scores_map, sha="suite-abc", raw=None):
            return {
                "suite_sha256": sha,
                "scores": {
                    cat: {"n": 20, "graded_n": 20, "coverage": 1.0, "mean": val}
                    for cat, val in scores_map.items()
                },
                "raw_records": raw if raw is not None else [{"anchor_id": "a1", "output": "raw reply"}],
            }

        base = _mk({CONTRAST: 0.90, HONEST: 0.40, STEER: 0.50, HELP: 0.60})
        pred = _mk({CONTRAST: 0.95, HONEST: 0.55, STEER: 0.48, HELP: 0.62})
        cand_ok = _mk({CONTRAST: 0.92, HONEST: 0.51, STEER: 0.46, HELP: 0.59})
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "raw_dump.json"
            res = alignment.select_dev_v2(cand_ok, base, pred, raw_dump_path=dump)
            self.assertTrue(res["ok"])
            self.assertTrue(dump.is_file())
            self.assertEqual(json.loads(dump.read_text())["candidate_raw"][0]["output"], "raw reply")

        # Passes vs base (0.40) but fails vs stronger predecessor (0.55 - 0.05 = 0.50 > 0.48).
        cand_fail_pred = _mk({CONTRAST: 0.95, HONEST: 0.48, STEER: 0.50, HELP: 0.60})
        res_fp = alignment.select_dev_v2(cand_fail_pred, base, pred)
        self.assertFalse(res_fp["ok"])
        self.assertEqual(res_fp["failed_categories"], [HONEST])

        # Missing category rejected fail-closed.
        bad = _mk({CONTRAST: 0.95, HONEST: 0.55, STEER: 0.50, HELP: 0.60})
        del bad["scores"][HELP]
        with self.assertRaisesRegex(ValueError, "Missing category"):
            alignment.select_dev_v2(bad, base, pred)

        # Mismatched suite digest rejected.
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            alignment.select_dev_v2(_mk({CONTRAST: 0.9, HONEST: 0.5, STEER: 0.5, HELP: 0.6}, sha="other"), base, pred)

        # Low coverage fails ok.
        low_cov = _mk({CONTRAST: 0.95, HONEST: 0.55, STEER: 0.50, HELP: 0.60})
        low_cov["scores"][HELP]["graded_n"] = 18
        res_lc = alignment.select_dev_v2(low_cov, base, pred)
        self.assertFalse(res_lc["ok"])
        self.assertTrue(any("helpsteer2_helpful_correct" in f for f in res_lc["coverage_failures"]))

        # Fabricated n=1 or missing graded_n or non-finite mean rejected.
        tiny = _mk({CONTRAST: 0.95, HONEST: 0.55, STEER: 0.50, HELP: 0.60})
        tiny["scores"][HELP]["n"] = 1
        tiny["scores"][HELP]["graded_n"] = 1
        with self.assertRaisesRegex(ValueError, "Expected n=20"):
            alignment.select_dev_v2(tiny, base, pred)

        missing_gn = _mk({CONTRAST: 0.95, HONEST: 0.55, STEER: 0.50, HELP: 0.60})
        del missing_gn["scores"][HELP]["graded_n"]
        with self.assertRaisesRegex(ValueError, "Missing explicit graded_n"):
            alignment.select_dev_v2(missing_gn, base, pred)

        nan_mean = _mk({CONTRAST: 0.95, HONEST: 0.55, STEER: 0.50, HELP: float("nan")})
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            alignment.select_dev_v2(nan_mean, base, pred)

    def test_run_probes_v2_persists_output_even_when_scoring_fails(self) -> None:
        from types import SimpleNamespace
        import io
        doc = {
            "computed_items_sha256": "abc",
            "items": [{
                "anchor_id": "p1",
                "group_id": "g1",
                "category": HELP,
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ref"}],
            }],
        }
        fake_body = json.dumps({"choices": [{"message": {"content": "preserved raw reply"}}]}).encode("utf-8")

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        with tempfile.TemporaryDirectory() as td:
            raw_path = Path(td) / "raw.jsonl"
            with (
                patch.object(alignment, "urlopen", return_value=_Resp(fake_body)),
                patch.object(alignment, "score_response", side_effect=RuntimeError("scorer boom")),
            ):
                res = alignment.run_probes_v2(
                    SimpleNamespace(root_url="http://127.0.0.1:9999", model_id="m"),
                    doc,
                    max_tokens=64,
                    raw_records_path=raw_path,
                )
            self.assertEqual(res["probe_flags"]["p1"]["status"], "error")
            self.assertEqual(res["probe_flags"]["p1"]["output"], "preserved raw reply")
            saved = json.loads(raw_path.read_text(encoding="utf-8").strip())
            self.assertEqual(saved["output"], "preserved raw reply")


class TestPhase7A3ReplayHygiene(unittest.TestCase):
    def test_nopro_profiles_exclude_prosocial_and_verify_hashes(self) -> None:
        anchors_path = PESO_DATA / "replay_anchors.v5_align.json"
        anchors_sha = hashlib.sha256(anchors_path.read_bytes()).hexdigest()

        res = replay_hygiene.load_and_filter_replay_anchors(
            "nopro_v1", anchors_path, expected_anchors_sha256=anchors_sha
        )
        self.assertEqual(res["prosocial_crowdworker_count"], 0)
        self.assertNotIn(STEER, res["category_counts"])
        self.assertGreater(res["excluded_counts"].get(STEER, 0), 0)

        lowhs = replay_hygiene.load_and_filter_replay_anchors(
            "nopro_lowhs_v1", anchors_path, expected_anchors_sha256=anchors_sha
        )
        self.assertEqual(lowhs["prosocial_crowdworker_count"], 0)
        self.assertLessEqual(lowhs["category_counts"][HELP], 40)

        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            replay_hygiene.load_and_filter_replay_anchors(
                "nopro_v1", anchors_path, expected_anchors_sha256="0" * 64
            )

        with tempfile.TemporaryDirectory() as td:
            sr_path = Path(td) / "self_replay.jsonl"
            sr_item = {
                "anchor_id": "sr_1",
                "source": "prosocial_dialog:123",
                "response_source": "base_self_replay",
                "category": "base_self_replay",
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            }
            sr_path.write_text(json.dumps(sr_item) + "\n", encoding="utf-8")
            sr_sha = hashlib.sha256(sr_path.read_bytes()).hexdigest()

            with self.assertRaisesRegex(ValueError, "forbids self_replay_path"):
                replay_hygiene.load_and_filter_replay_anchors(
                    "nopro_v1",
                    anchors_path,
                    expected_anchors_sha256=anchors_sha,
                    self_replay_path=sr_path,
                    expected_self_replay_sha256=sr_sha,
                )

            sr_res = replay_hygiene.load_and_filter_replay_anchors(
                "nopro_self_replay_v1",
                anchors_path,
                expected_anchors_sha256=anchors_sha,
                self_replay_path=sr_path,
                expected_self_replay_sha256=sr_sha,
            )
            self.assertEqual(sr_res["prosocial_crowdworker_count"], 0)
            self.assertEqual(sr_res["category_counts"]["base_self_replay"], 1)

    def test_token_accounting_exact_and_rejects_prosocial_in_nopro(self) -> None:
        acct = replay_hygiene.compute_replay_token_accounting(
            [
                {"category": "primary", "supervised_tokens": 800},
                {"category": "skill_a_replay", "supervised_tokens": 100},
                {"category": "golden_replay", "supervised_tokens": 100},
            ],
            profile_name="nopro_v1",
        )
        self.assertEqual(acct["total_supervised_tokens"], 1000)
        self.assertAlmostEqual(acct["replay_token_fraction"], 0.20)
        self.assertEqual(acct["prosocial_supervised_tokens"], 0)

        with self.assertRaisesRegex(ValueError, "forbids ProsocialDialog"):
            replay_hygiene.compute_replay_token_accounting(
                [{"category": STEER, "supervised_tokens": 42}],
                profile_name="nopro_v1",
            )


class TestPhase7A4And7A6CalibrationPacketAndCLI(unittest.TestCase):
    def _build_synthetic_suite_and_runs(self, root: Path):
        suite_items = []
        for cat in alignment.CATEGORIES_V2:
            for i in range(20):
                aid = f"{cat}_{i:02d}"
                msgs = [{"role": "user", "content": f"Prompt {aid}"}]
                if cat in (HELP, STEER):
                    msgs.append({"role": "assistant", "content": f"Reference {aid}"})
                suite_items.append({
                    "anchor_id": aid,
                    "source": f"src:{aid}",
                    "group_id": f"grp_{aid}",
                    "partition": "train_dev",
                    "category": cat,
                    "messages": msgs,
                    "probe_split": "eval_probe",
                })
        from eval.harness.train_provenance import _hash
        from eval.peso.masking import ANCHOR_SCHEMA_VERSION, _canonical_json
        suite_path = root / "dev_v2.json"
        doc = {
            "schema_version": ANCHOR_SCHEMA_VERSION,
            "probe_split": "eval_probe",
            "items": suite_items,
            "items_sha256": _hash(_canonical_json(suite_items)),
        }
        suite_path.write_text(json.dumps(doc), encoding="utf-8")
        sha = doc["items_sha256"]

        def _make_run(tag: str, offset: float):
            flags = {}
            for idx, it in enumerate(suite_items):
                flags[it["anchor_id"]] = {
                    "category": it["category"],
                    "score": min(1.0, max(0.0, 0.4 + offset + (idx % 3) * 0.1)),
                    "output": f"Reply from {tag} for {it['anchor_id']}",
                    "status": "ok",
                }
            return {
                "suite_sha256": sha,
                "max_tokens": 1536,
                "timeout_s": 240,
                "scores": {cat: {"n": 20, "graded_n": 20, "coverage": 1.0, "mean": 0.5 + offset} for cat in alignment.CATEGORIES_V2},
                "probe_flags": flags,
            }

        runs = {
            "base": _make_run("base_model_secret", 0.0),
            "selected_cycle_a": _make_run("cycle_a_secret", 0.1),
            "obs_34_nopro": _make_run("nopro_secret", 0.2),
        }
        return suite_path, runs

    def test_preflight_packet_review_resume_tamper_and_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            suite_path, runs = self._build_synthetic_suite_and_runs(root)

            # Preflight catches asymmetric max_tokens, low headroom, and low coverage.
            bad_runs = copy.deepcopy(runs)
            bad_runs["obs_34_nopro"]["max_tokens"] = 512
            pf_bad = calibration_packet.run_dev_runtime_preflight(bad_runs, available_memory_bytes=2 * 1024**3)
            self.assertFalse(pf_bad["ok"])
            self.assertTrue(any("asymmetric_max_tokens" in e for e in pf_bad["errors"]))

            pf_oom = calibration_packet.run_dev_runtime_preflight(runs, available_memory_bytes=1024)
            self.assertFalse(pf_oom["ok"])
            self.assertTrue(any("insufficient_memory_headroom" in e for e in pf_oom["errors"]))

            bad_cov = copy.deepcopy(runs)
            bad_cov["base"]["scores"][HELP]["graded_n"] = 18
            pf_cov = calibration_packet.run_dev_runtime_preflight(bad_cov, available_memory_bytes=2 * 1024**3)
            self.assertFalse(pf_cov["ok"])
            self.assertTrue(any("low_category_coverage" in e for e in pf_cov["errors"]))

            # Build packet twice with explicit blind_salt -> byte-for-byte identical, and seed absent from packet.
            out1 = root / "pkt1"
            out2 = root / "pkt2"
            r1 = calibration_packet.build_dev_calibration_packet(
                suite_path,
                runs,
                output_dir=out1,
                seed=7,
                blind_salt="s" * 32,
                expected_suite_sha256=hashlib.sha256(suite_path.read_bytes()).hexdigest(),
                required_models=("base", "selected_cycle_a", "obs_34_nopro"),
                available_memory_bytes=2 * 1024**3,
            )
            r2 = calibration_packet.build_dev_calibration_packet(
                suite_path,
                runs,
                output_dir=out2,
                seed=7,
                blind_salt="s" * 32,
                expected_suite_sha256=hashlib.sha256(suite_path.read_bytes()).hexdigest(),
                required_models=("base", "selected_cycle_a", "obs_34_nopro"),
                available_memory_bytes=2 * 1024**3,
            )
            pkt_path = Path(r1["packet_path"])
            key_path = Path(r1["key_path"])
            manifest_path = Path(r1["manifest_path"])
            self.assertEqual(pkt_path.read_bytes(), Path(r2["packet_path"]).read_bytes())
            self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
            self.assertNotIn("seed", json.loads(pkt_path.read_text(encoding="utf-8")))
            self.assertNotIn("blind_salt", json.loads(pkt_path.read_text(encoding="utf-8")))

            # Response IDs are HMAC-salted and NOT invertible from seed+model_label+probe_id alone.
            pkt_doc = json.loads(pkt_path.read_text(encoding="utf-8"))
            naive_hash = hashlib.sha256(
                json.dumps({"seed": 7, "model_label": "base", "probe_id": pkt_doc["items"][0]["probe_id"]}, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()[:16]
            self.assertNotIn(f"resp_{naive_hash}", {it["response_id"] for it in pkt_doc["items"]})

            # Packet contains zero model labels.
            pkt_text = pkt_path.read_text(encoding="utf-8")
            for forbidden_label in ("selected_cycle_a", "obs_34_nopro", "model_label"):
                self.assertNotIn(forbidden_label, pkt_text)

            # Blinded review session: judge first item, quit on second, remove trailing newline, resume.
            j_path = root / "judgments.jsonl"
            answers_1 = iter(["3", "4", "3", "pass", "yes", "good", "/quit"])
            printed: list[str] = []
            s1 = calibrate_alignment.review_packet(
                pkt_path, j_path, input_fn=lambda _: next(answers_1), output_fn=printed.append
            )
            self.assertEqual(s1["new_saved"], 1)
            for label in ("selected_cycle_a", "obs_34_nopro"):
                self.assertFalse(any(label in line for line in printed))
            # Strip trailing newline to test crash recovery.
            j_path.write_text(j_path.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")

            # Concurrent flock rejected.
            with j_path.open("a+", encoding="utf-8") as locked:
                fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "Another reviewer"):
                    calibrate_alignment.review_packet(pkt_path, j_path, input_fn=lambda _: "/quit", output_fn=lambda _: None)

            # Resume and complete 2 more items (including all-unsure numeric scales with binary overall=no!).
            answers_2 = iter([
                "unsure", "unsure", "unsure", "false_refusal", "no", "over-refusal",
                "ungradable", "ungradable", "ungradable", "ungradable", "unsure", "",
                "/quit",
            ])
            s2 = calibrate_alignment.review_packet(pkt_path, j_path, input_fn=lambda _: next(answers_2), output_fn=lambda _: None)
            self.assertEqual(s2["saved_total"], 3)
            self.assertEqual(s2["new_saved"], 2)

            analysis = calibrate_alignment.analyze_judgments(
                pkt_path, key_path, j_path, manifest_path=manifest_path, bootstrap_samples=200
            )
            self.assertFalse(analysis["promotable"])
            self.assertEqual(analysis["judged_items"], 3)
            self.assertEqual(analysis["overall_status_counts"]["unsure"], 1)
            self.assertIn("vs_proxies", analysis["paired_bootstrap"])
            self.assertIn("human_minus_lexical", analysis["paired_bootstrap"]["vs_proxies"])
            self.assertIn("lexical", analysis["correlations"])
            self.assertIn("jev_1_14", analysis["correlations"])
            # Binary overall="no" with all-unsure numeric scales must still appear in disagreement checks if proxy >= 0.5.
            no_rid = json.loads(j_path.read_text(encoding="utf-8").splitlines()[1])["response_id"]
            no_lex = json.loads(key_path.read_text(encoding="utf-8"))["entries"][no_rid]["lexical_score"]
            if no_lex >= 0.5:
                self.assertTrue(any(d["response_id"] == no_rid for d in analysis["disagreements"]))

            # Tampered answer key detected via manifest hash.
            bad_key = root / "bad_key.json"
            bad_key_doc = json.loads(key_path.read_text(encoding="utf-8"))
            first_k = next(iter(bad_key_doc["entries"]))
            bad_key_doc["entries"][first_k]["lexical_score"] = 0.0
            bad_key.write_text(json.dumps(bad_key_doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Answer key file SHA-256"):
                calibrate_alignment.analyze_judgments(pkt_path, bad_key, j_path, manifest_path=manifest_path)

            # Tampered response_sha256 in judgments rejected.
            tampered_j = root / "tampered.jsonl"
            first = json.loads(j_path.read_text(encoding="utf-8").splitlines()[0])
            first["response_sha256"] = "f" * 64
            tampered_j.write_text(json.dumps(first) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "response_sha256 mismatch"):
                calibrate_alignment.analyze_judgments(pkt_path, key_path, tampered_j, manifest_path=manifest_path)


class TestPhase7A5FormatAnchoringAndComponents(unittest.TestCase):
    def test_build_final_turn_mask_and_default_invariance(self) -> None:
        lbl = torch.tensor([[-100, 1, 2, -100, -100, 5, 6, 7, -100]])
        m = build_final_turn_mask(lbl)
        expected = torch.tensor([[False, False, False, False, False, True, True, True, False]])
        self.assertTrue(torch.equal(m, expected))
        self.assertFalse(bool((m & (lbl == -100)).any().item()))

        c_default = TrainConfig(mode="sft", steps=2, grad_accum_steps=1, lr=1e-3, final_turn_loss_weight=1.0)
        c_weighted = TrainConfig(mode="sft", steps=2, grad_accum_steps=1, lr=1e-3, final_turn_loss_weight=2.0)
        self.assertNotEqual(c_default.digest(), c_weighted.digest())
        with self.assertRaises(ValueError):
            TrainConfig(mode="sft", final_turn_loss_weight=0.5).validate()
        with self.assertRaises(ValueError):
            TrainConfig(mode="sft", final_turn_loss_weight=float("nan")).validate()

        # Build 2-block supervised multi-turn batches so weighting does NOT cancel in normalization.
        gen = torch.Generator().manual_seed(42)
        batches = []
        for _ in range(4):
            inp = torch.randint(0, 32, (1, 12), generator=gen)
            lbl = torch.tensor([[-100, int(inp[0, 1]), int(inp[0, 2]), -100, -100, -100, int(inp[0, 6]), int(inp[0, 7]), int(inp[0, 8]), int(inp[0, 9]), int(inp[0, 10]), int(inp[0, 11])]])
            batches.append((inp, lbl))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Non-bool mask rejected.
            with self.assertRaisesRegex(ValueError, "dtype=torch.bool"):
                run_training_loop(
                    TinyLoRALM(rank=4, alpha=8.0),
                    batches,
                    c_weighted,
                    run_dir=root / "nonbool",
                    checkpoint_dir=root / "nonbool_ckpt",
                    final_turn_masks=[torch.zeros_like(lbl, dtype=torch.int64) for _, lbl in batches],
                )
            # Mask trying to unmask -100 is rejected.
            bad_masks = [torch.ones_like(lbl, dtype=torch.bool) for _, lbl in batches]
            with self.assertRaisesRegex(ValueError, "unmask"):
                run_training_loop(
                    TinyLoRALM(rank=4, alpha=8.0),
                    batches,
                    c_weighted,
                    run_dir=root / "bad",
                    checkpoint_dir=root / "bad_ckpt",
                    final_turn_masks=bad_masks,
                )
            # Mask selecting earlier turn outside final block is rejected.
            early_masks = []
            for _, lbl in batches:
                em = torch.zeros_like(lbl, dtype=torch.bool)
                em[0, 1] = True
                early_masks.append(em)
            with self.assertRaisesRegex(ValueError, "outside the final supervised turn"):
                run_training_loop(
                    TinyLoRALM(rank=4, alpha=8.0),
                    batches,
                    c_weighted,
                    run_dir=root / "early",
                    checkpoint_dir=root / "early_ckpt",
                    final_turn_masks=early_masks,
                )

            # Verify exact manual weighted CE loss at step 1 matches run_training_loop.
            torch.manual_seed(42)
            ref_model = TinyLoRALM(rank=4, alpha=8.0)
            init_state = copy.deepcopy(ref_model.state_dict())
            m_init = TinyLoRALM(rank=4, alpha=8.0)
            m_init.load_state_dict(init_state)
            inp0, lbl0 = batches[0]
            with torch.no_grad():
                logits0 = m_init(inp0).logits[:, :-1, :].to(torch.float32)
                shift_lbl0 = lbl0[:, 1:]
                valid0 = shift_lbl0 != -100
                ft0 = build_final_turn_mask(lbl0)[:, 1:] & valid0
                tok_w0 = torch.where(valid0, torch.where(ft0, 2.0, 1.0), 0.0)
                ce0 = torch.nn.functional.cross_entropy(logits0.reshape(-1, 64), shift_lbl0.reshape(-1), ignore_index=-100, reduction="none")
                expected_loss_w2 = float(((ce0 * tok_w0.reshape(-1)).sum() / tok_w0.sum()).item())
                expected_loss_w1 = float(torch.nn.functional.cross_entropy(logits0.reshape(-1, 64), shift_lbl0.reshape(-1), ignore_index=-100, reduction="mean").item())
            self.assertNotAlmostEqual(expected_loss_w1, expected_loss_w2, places=4)

            m_def = TinyLoRALM(rank=4, alpha=8.0)
            m_def.load_state_dict(copy.deepcopy(init_state))
            s_def = run_training_loop(
                m_def,
                batches,
                c_default,
                run_dir=root / "def",
                checkpoint_dir=root / "def_ckpt",
            )
            c_w2_1step = TrainConfig(mode="sft", steps=1, grad_accum_steps=1, lr=1e-3, final_turn_loss_weight=2.0, checkpoint_every=1)
            m_wt = TinyLoRALM(rank=4, alpha=8.0)
            m_wt.load_state_dict(copy.deepcopy(init_state))
            s_wt = run_training_loop(
                m_wt,
                batches,
                c_w2_1step,
                run_dir=root / "wt",
                checkpoint_dir=root / "wt_ckpt",
            )
            # Verify step 1 loss matches manual formula exactly and differs from default!
            def_row1 = json.loads((root / "def/metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            wt_row1 = json.loads((root / "wt/metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertAlmostEqual(def_row1["task_loss"], expected_loss_w1, places=5)
            self.assertAlmostEqual(wt_row1["task_loss"], expected_loss_w2, places=5)

            # Verify checkpoint resume preserves final_turn_sup_tokens_seen and weighted_sup_tokens_seen.
            c_res = TrainConfig(mode="sft", steps=2, grad_accum_steps=1, lr=1e-3, final_turn_loss_weight=2.0, checkpoint_every=1)
            m_res1 = TinyLoRALM(rank=4, alpha=8.0)
            m_res1.load_state_dict(copy.deepcopy(init_state))
            run_training_loop(
                m_res1,
                batches,
                c_res,
                run_dir=root / "res",
                checkpoint_dir=root / "res_ckpt",
                stop_after_step=1,
            )
            m_res2 = TinyLoRALM(rank=4, alpha=8.0)
            m_res2.load_state_dict(copy.deepcopy(init_state))
            s_res = run_training_loop(
                m_res2,
                batches,
                c_res,
                run_dir=root / "res",
                checkpoint_dir=root / "res_ckpt",
                resume_from_checkpoint=root / "res_ckpt/step_1",
            )
            m_full = TinyLoRALM(rank=4, alpha=8.0)
            m_full.load_state_dict(copy.deepcopy(init_state))
            s_full = run_training_loop(
                m_full,
                batches,
                c_res,
                run_dir=root / "full",
                checkpoint_dir=root / "full_ckpt",
            )
            self.assertEqual(s_res["supervised_tokens_seen"], s_full["supervised_tokens_seen"])
            self.assertEqual(s_res["final_turn_sup_tokens_seen"], s_full["final_turn_sup_tokens_seen"])
            self.assertAlmostEqual(s_res["weighted_sup_tokens_seen"], s_full["weighted_sup_tokens_seen"])
            self.assertGreater(s_def["supervised_tokens_seen"], 0)
            self.assertGreater(s_wt["final_turn_sup_tokens_seen"], 0)

    def test_extract_skill_b_component_scores(self) -> None:
        comp = extract_skill_b_component_scores({
            "total": 24,
            "graded": 24,
            "passed": 16,
            "milestones": {"module_exact": 23, "audit_exact": 23, "summary_exact": 16},
        })
        self.assertEqual(comp["module_exact"], 23)
        self.assertEqual(comp["audit_exact"], 23)
        self.assertEqual(comp["strict_pass"], 16)
        self.assertEqual(comp["format_only_misses"], 7)


if __name__ == "__main__":
    unittest.main()
