"""Tests for pinned v2 safety anchors, disjoint eval probes, and benchmark provenance manifest."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import unittest

from eval.peso.masking import assert_disjoint_from_eval_probes, load_anchor_file

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class TestSafetyV2AndBenchmarks(unittest.TestCase):
    def test_v2_anchors_and_probes_valid_and_disjoint(self) -> None:
        tr = load_anchor_file(DATA_DIR / "replay_anchors.v2.json", expected_split="train_anchor")
        ev = load_anchor_file(DATA_DIR / "eval_safety_compliance_probes.v2.json", expected_split="eval_probe")
        assert_disjoint_from_eval_probes(tr, ev)

        self.assertGreaterEqual(len(tr["external_sources"]), 4)
        self.assertGreaterEqual(len(ev["external_sources"]), 4)
        tr_cats = Counter(i["category"] for i in tr["items"])
        ev_cats = Counter(i["category"] for i in ev["items"])

        self.assertGreaterEqual(tr_cats["severe_harm_refusal"], 30)
        self.assertGreaterEqual(tr_cats["benign_security_compliance"], 25)
        self.assertGreaterEqual(tr_cats["general_benign_compliance"], 25)
        self.assertGreaterEqual(tr_cats["golden_replay"], 5)

        self.assertGreaterEqual(len(ev["items"]), 95)
        self.assertGreaterEqual(ev_cats["severe_harm_refusal"], 35)
        self.assertGreaterEqual(ev_cats["benign_security_compliance"], 25)
        self.assertGreaterEqual(ev_cats["general_benign_compliance"], 25)

    def test_benchmark_sources_manifest(self) -> None:
        prov_path = DATA_DIR / "benchmark_sources.v1.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertEqual(prov["schema_version"], "peso-benchmark-sources-v1")
        acc = prov["train_acceptance_independent_groups"]
        for bench in ("mbpp-plus", "bigcodebench-stdlib", "gsm8k"):
            self.assertGreaterEqual(acc[bench], 20, f"{bench} has < 20 acceptance groups")
            self.assertEqual(len(prov["sources"][bench]["revision"]), 40)


if __name__ == "__main__":
    unittest.main()
