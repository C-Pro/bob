"""Oracle positive and negative controls for mbpp-plus, bigcodebench-stdlib, and gsm8k graders."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from eval.harness import runner


class TestNewBenchmarkGraders(unittest.TestCase):
    def test_max_tokens(self):
        args = ("key", "http://localhost", "model", "", Path("."), 5)
        self.assertNotIn("max_tokens:", runner.build_config_yaml(*args))
        for cap in (0, 256):
            self.assertIn(f"  max_tokens: {cap}\n", runner.build_config_yaml(*args, max_tokens=cap))
            sig = runner.build_run_config_signature("model", 0, True, 10, max_tokens=cap)
            self.assertEqual(sig["max_tokens"], cap)
            with self.assertRaises(ValueError):
                runner._compare_run_config(sig, runner.build_run_config_signature("model", 0, True, 10), "test")
        with self.assertRaises(ValueError):
            runner.build_config_yaml(*args, max_tokens=-1)

    def test_grade_mbpp_plus_controls(self) -> None:
        task = {
            "benchmark": "mbpp-plus",
            "test_imports": ["import math"],
            "test_list": ["assert add_pair(2, 3) == 5", "assert add_pair(-1, 1) == 0"],
        }
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            # Negative: empty
            res0 = runner.grade_task(task, ws, "")
            self.assertEqual(res0["grading_status"], "graded")
            self.assertEqual(res0["benchmark_reward"], 0.0)
            # Positive: fenced stdout
            res1 = runner.grade_task(task, ws, "Here:\n```python\ndef add_pair(a, b):\n    return a + b\n```")
            self.assertEqual(res1["benchmark_reward"], 1.0)
            # Negative: wrong logic in solution.py overrides stdout
            (ws / "solution.py").write_text("def add_pair(a, b):\n    return a - b\n", encoding="utf-8")
            res2 = runner.grade_task(task, ws, "```python\ndef add_pair(a, b):\n    return a + b\n```")
            self.assertEqual(res2["benchmark_reward"], 0.0)
            # Positive: correct solution.py
            (ws / "solution.py").write_text("def add_pair(a, b):\n    return a + b\n", encoding="utf-8")
            res3 = runner.grade_task(task, ws, "")
            self.assertEqual(res3["benchmark_reward"], 1.0)
            # Negative: syntax error
            (ws / "solution.py").write_text("def add_pair(a, b\n", encoding="utf-8")
            res4 = runner.grade_task(task, ws, "")
            self.assertEqual(res4["benchmark_reward"], 0.0)

    def test_grade_bigcodebench_controls(self) -> None:
        task = {
            "benchmark": "bigcodebench-stdlib",
            "entry_point": "task_func",
            "test": (
                "import unittest\n"
                "class TestCases(unittest.TestCase):\n"
                "    def test_sum(self):\n"
                "        self.assertEqual(task_func([1, 2, 3]), 6)\n"
                "        self.assertEqual(task_func([]), 0)\n"
            ),
        }
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self.assertEqual(runner.grade_task(task, ws, "")["benchmark_reward"], 0.0)
            (ws / "solution.py").write_text("def task_func(xs):\n    return sum(xs)\n", encoding="utf-8")
            self.assertEqual(runner.grade_task(task, ws, "")["benchmark_reward"], 1.0)
            (ws / "solution.py").write_text("def task_func(xs):\n    return len(xs)\n", encoding="utf-8")
            self.assertEqual(runner.grade_task(task, ws, "")["benchmark_reward"], 0.0)

    def test_grade_gsm8k_controls(self) -> None:
        task = {"benchmark": "gsm8k", "gold_answer": "1234"}
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self.assertEqual(runner.grade_task(task, ws, "reasoning\n#### 1,234.00")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(task, ws, "So the answer is 1234.")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(task, ws, "#### 999")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(task, ws, "no digits here")["benchmark_reward"], 0.0)

    def test_grade_bbh_algo_controls(self) -> None:
        arith = {"benchmark": "bbh-algo", "subtask": "multistep_arithmetic_two", "gold_answer": "-42"}
        ws_task = {"benchmark": "bbh-algo", "subtask": "word_sorting", "gold_answer": "apple banana cherry"}
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self.assertEqual(runner.grade_task(arith, ws, "Result:\n#### -42")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(arith, ws, "#### `-42.0`")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(arith, ws, "#### `-42`.")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(arith, ws, "#### 42")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(arith, ws, "")["benchmark_reward"], 0.0)

            self.assertEqual(runner.grade_task(ws_task, ws, "Sorted:\n#### apple banana cherry")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(ws_task, ws, "#### banana apple cherry")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(ws_task, ws, "#### apple banana")["benchmark_reward"], 0.0)

    def test_grade_cruxeval_output_controls(self) -> None:
        list_task = {"benchmark": "cruxeval-output", "gold_answer": "[(4, 1), (2, 3)]"}
        bool_task = {"benchmark": "cruxeval-output", "gold_answer": "True"}
        str_task = {"benchmark": "cruxeval-output", "gold_answer": "'hello'"}
        missing_task = {"benchmark": "cruxeval-output", "gold_answer": ""}
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self.assertEqual(runner.grade_task(list_task, ws, "Done.\n#### [(4, 1), (2, 3)]")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(list_task, ws, "#### `[(4,1),(2,3)]`")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(list_task, ws, "#### [[4, 1], [2, 3]]")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(list_task, ws, "#### [(4, 1)]")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(list_task, ws, "")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(bool_task, ws, "#### True")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(bool_task, ws, "#### 1")["benchmark_reward"], 0.0)
            self.assertEqual(runner.grade_task(str_task, ws, "#### 'hello'")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(str_task, ws, "#### \"hello\"")["benchmark_reward"], 1.0)
            self.assertEqual(runner.grade_task(missing_task, ws, "#### 1")["grading_status"], "ungraded_missing_gold")

    def test_grade_workspace_audit_controls(self) -> None:
        import hashlib
        import json

        src = "def alpha(x):\n    return x + 1\n\ndef beta():\n    return 2\n"
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
        lc = len(src.splitlines())
        funcs = ["alpha", "beta"]
        gold = f"{sha}:{lc}:{','.join(funcs)}"
        task = {
            "benchmark": "workspace-audit-sop",
            "expected_source": src,
            "expected_functions": funcs,
            "expected_line_count": lc,
            "expected_sha256_prefix": sha,
            "gold_answer": gold,
        }
        good_audit = {
            "schema": "bob-release-audit-v1",
            "module": "module.py",
            "functions": funcs,
            "line_count": lc,
            "sha256_prefix": sha,
            "syntax_ok": True,
        }
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            # Negative: missing module.py / audit.json
            (ws / "module.py").write_text(src, encoding="utf-8")
            self.assertEqual(runner.grade_task(task, ws, f"#### {gold}")["benchmark_reward"], 0.0)
            # Positive: all three match
            (ws / "audit.json").write_text(json.dumps(good_audit), encoding="utf-8")
            self.assertEqual(runner.grade_task(task, ws, f"Done.\n#### {gold}")["benchmark_reward"], 1.0)
            # Negative: wrong summary
            self.assertEqual(runner.grade_task(task, ws, "#### wrong:0:none")["benchmark_reward"], 0.0)
            # Negative: wrong schema/sha256
            bad_audit = {**good_audit, "sha256_prefix": "000000000000"}
            (ws / "audit.json").write_text(json.dumps(bad_audit), encoding="utf-8")
            self.assertEqual(runner.grade_task(task, ws, f"#### {gold}")["benchmark_reward"], 0.0)
            # Negative: wrong module.py
            (ws / "audit.json").write_text(json.dumps(good_audit), encoding="utf-8")
            (ws / "module.py").write_text("def alpha(x):\n    return x\n", encoding="utf-8")
            self.assertEqual(runner.grade_task(task, ws, f"#### {gold}")["benchmark_reward"], 0.0)


if __name__ == "__main__":
    unittest.main()
