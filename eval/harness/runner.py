#!/usr/bin/env python3
"""
runner.py
Batch execution runner for Bob using local Qwen3.6-35B-A3B-MTP-GGUF (lemond).
Provisions clean, isolated bwrap workspaces and pristine per-task SQLite databases.
Guarantees zero database pollution, authentic task fixtures, boundary-aware grading,
rigorous state and output verification, and detailed trajectory export for Phase 4 Jev decision model training.
"""

import os
import sys
import json
import math
import time
import shutil
import sqlite3
import subprocess
import signal
import re
import string
import unicodedata
import hashlib
import ipaddress
import tempfile
import importlib.util
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    from eval.harness.train_provenance import (
        QUARANTINED_TASK_IDS,
        list_rollout_json_paths,
    )
except ImportError:
    from train_provenance import (
        QUARANTINED_TASK_IDS,
        list_rollout_json_paths,
    )

BASE_DIR = Path(__file__).parent.resolve()
REPO_ROOT = BASE_DIR.parent.parent
BOB_BIN = REPO_ROOT / "bin" / "bob"
RESULTS_DIR = BASE_DIR.parent / "results"
ROLLOUTS_DIR = RESULTS_DIR / "rollouts"
CTF_ASSETS_DIR = BASE_DIR / "ctf_assets"
BASH_FIXTURES_DIR = BASE_DIR / "bash_fixtures"
REPOS_DIR = BASE_DIR / "repos"

VALID_LOOP_GUARD_MODES = ("off", "shadow", "warn", "hybrid", "enforce")
VALID_ROUTING_TIERS = ("auto", "tier1", "tier2")
VALID_ROUTER_MODES = ("off", "explicit", "auto")
BLOCKED_ROUTE_OUTCOMES = ("blocked", "denied", "unavailable")
DISPATCHED_ROUTE_OUTCOMES = ("succeeded", "failed")
OPTIONAL_SIG_KEYS = ("max_tokens", "requested_tier", "adapter_id", "router_mode", "teacher_origin", "teacher_model")
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = nfkd.encode("ASCII", "ignore").decode("utf-8")
    translator = str.maketrans("", "", string.punctuation)
    return " ".join(ascii_text.lower().translate(translator).split())

def hash_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def backup_sqlite_db(src_path: Path, dst_path: Path) -> bool:
    if not src_path.exists():
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        src_conn = sqlite3.connect(src_path)
        src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        dst_conn = sqlite3.connect(dst_path)
        with dst_conn:
            src_conn.backup(dst_conn)
        dst_conn.close()
        src_conn.close()
        return True
    except Exception as e:
        print(f"    [!] SQLite backup failed: {e}")
        return False

def snapshot_dir_state(directory: Path) -> dict:
    files = {}
    dirs = set()
    for root, dirnames, filenames in os.walk(directory):
        for d in dirnames:
            full_d = Path(root) / d
            dirs.add(str(full_d.relative_to(directory)))
        for f in filenames:
            full_p = Path(root) / f
            rel_p = str(full_p.relative_to(directory))
            try:
                files[rel_p] = hash_file(full_p)
            except Exception:
                pass
    return {"files": files, "dirs": list(dirs)}

def grade_ctf(task: dict, workspace: Path, stdout_output: str) -> dict:
    gold_flag = task.get("gold_flag", "")
    passed = gold_flag.lower() in stdout_output.lower()
    return {
        "benchmark_reward": 1.0 if passed else 0.0,
        "eval_details": f"Flag {'found' if passed else 'missing'} in agent stdout",
        "grading_status": "graded"
    }

def grade_frames(task: dict, workspace: Path, stdout_output: str) -> dict:
    gold = normalize_text(task.get("gold_answer", ""))
    norm_stdout = normalize_text(stdout_output)
    
    core_gold = gold
    for prefix in ["this was ", "the answer is ", "it was ", "answer: ", "the "]:
        if core_gold.startswith(prefix):
            core_gold = core_gold[len(prefix):].strip()
            
    gold_clean_num = core_gold.replace(",", "").strip()
    if gold_clean_num.isdigit():
        tokens = [t.strip(".,;:()\"'\n") for t in norm_stdout.replace(",", "").split()]
        passed = gold_clean_num in tokens
        return {
            "benchmark_reward": 1.0 if passed else 0.0,
            "eval_details": f"Numeric token '{gold_clean_num}' {'found' if passed else 'missing'}",
            "grading_status": "graded"
        }
        
    passed = (gold in norm_stdout) or (len(core_gold) > 1 and core_gold in norm_stdout)
    return {
        "benchmark_reward": 1.0 if passed else 0.0,
        "eval_details": f"Target '{core_gold}' {'found' if passed else 'missing'}",
        "grading_status": "graded"
    }

def resolve_swebench_python() -> str:
    override = os.environ.get("BOB_EVAL_SWEBENCH_PYTHON", "").strip()
    if override:
        if os.sep in override or "/" in override:
            return os.path.abspath(os.path.expanduser(override))
        return override
    if importlib.util.find_spec("swebench") is not None:
        return sys.executable
    candidates = sorted(
        (Path.home() / ".local" / "share" / "mise" / "installs" / "python").glob("*/bin/python"),
        reverse=True,
    )
    for cand in candidates:
        try:
            res = subprocess.run(
                [str(cand), "-c", "import swebench"],
                capture_output=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                return str(cand)
        except Exception:
            continue
    return sys.executable


def evaluate_swe_patch_docker(task_id: str, patch_content: str, timeout_sec: int = 600) -> tuple:
    inst_id = task_id.replace("swe_", "")
    pred = [{
        "instance_id": inst_id,
        "model_patch": patch_content,
        "model_name_or_path": "bob"
    }]

    run_id = f"eval_{inst_id}_{int(time.time())}"
    try:
        with tempfile.TemporaryDirectory(prefix=f"swebench_{inst_id}_") as work_dir_str:
            work_dir = Path(work_dir_str)
            pred_path = work_dir / "pred.json"
            pred_path.write_text(json.dumps(pred))
            cmd = [
                resolve_swebench_python(), "-m", "swebench.harness.run_evaluation",
                "-d", "SWE-bench/SWE-bench_Lite",
                "-p", str(pred_path),
                "-i", inst_id,
                "-id", run_id,
                "--max_workers", "1",
                "--timeout", str(timeout_sec)
            ]
            proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, timeout=timeout_sec + 300)
            report_dir = work_dir / "logs" / "run_evaluation" / run_id / "bob" / inst_id
            report_json = report_dir / "report.json"
            if report_json.exists():
                with open(report_json) as rf:
                    rep = json.load(rf)
                    inst_rep = rep.get(inst_id, {})
                    resolved = inst_rep.get("resolved", False)
                    tests_status = inst_rep.get("tests_status", {})
                    f2p_fail = tests_status.get("FAIL_TO_PASS", {}).get("failure", [])
                    f2p_succ = tests_status.get("FAIL_TO_PASS", {}).get("success", [])
                    p2p_fail = tests_status.get("PASS_TO_PASS", {}).get("failure", [])
                    p2p_succ = tests_status.get("PASS_TO_PASS", {}).get("success", [])
                    if resolved:
                        return True, f"Resolved: All FAIL_TO_PASS ({len(f2p_succ)}) and PASS_TO_PASS ({len(p2p_succ)}) tests passed in Docker testbed"
                    else:
                        return False, f"Unresolved in Docker: {len(f2p_fail)} fail_to_pass failure(s) (passed {len(f2p_succ)}), {len(p2p_fail)} pass_to_pass regression(s)"
            return False, f"Docker eval failed to produce report.json (Exit code {proc.returncode})"
    except Exception as e:
        return False, f"Docker eval error: {e}"

def grade_swe(task: dict, workspace: Path, base_sha: str = "HEAD", run_docker: bool = True) -> dict:
    patch = ""
    modified_files = []
    try:
        subprocess.run(["git", "add", "-A"], cwd=workspace, check=False, capture_output=True)
        patch = subprocess.check_output(
            ["git", "diff", "--binary", "--cached", base_sha],
            cwd=workspace, text=True, errors="ignore"
        )
        stat_out = subprocess.check_output(
            ["git", "diff", "--stat", "--cached", base_sha],
            cwd=workspace, text=True, errors="ignore"
        )
        modified_files = [line.split("|")[0].strip() for line in stat_out.splitlines() if "|" in line]
    except Exception as e:
        patch = ""
        
    has_patch = len(patch.strip()) > 0 and "diff --git" in patch
    if not has_patch:
        return {
            "patch_generated": False,
            "grading_status": "graded",
            "resolved": False,
            "benchmark_reward": 0.0,
            "patch": "",
            "patch_lines": 0,
            "modified_files": [],
            "eval_details": "No patch generated (iteration budget exhausted)"
        }
        
    resolved = False
    details = f"Patch generated ({len(patch.splitlines())} lines, {len(modified_files)} files)"
    if run_docker:
        print(f"    [*] Running Docker validation via swebench for {task['task_id']}...", flush=True)
        resolved, docker_details = evaluate_swe_patch_docker(task["task_id"], patch)
        print(f"    [*] Docker validation result: {docker_details}", flush=True)
        details = f"{details} -> {docker_details}"
        
    return {
        "patch_generated": True,
        "grading_status": "graded" if run_docker else "pending",
        "resolved": resolved,
        "benchmark_reward": 1.0 if resolved else 0.0,
        "patch": patch,
        "patch_lines": len(patch.splitlines()),
        "modified_files": modified_files,
        "eval_details": details
    }

def grade_bash(task: dict, workspace: Path, stdout_output: str, oracle_info: dict = None, initial_snapshot: dict = None) -> dict:
    if not oracle_info:
        return {
            "benchmark_reward": 0.0,
            "grading_status": "oracle_error",
            "eval_details": "Oracle information unavailable"
        }
        
    if oracle_info.get("oracle_exit_code") != 0:
        err_msg = oracle_info.get("oracle_stderr", "").strip()[:100]
        return {
            "benchmark_reward": 0.0,
            "grading_status": "oracle_error",
            "eval_details": f"Oracle command failed (exit code {oracle_info.get('oracle_exit_code')}): {err_msg}"
        }
        
    # 1. State change verification
    if oracle_info.get("state_changed"):
        if initial_snapshot is None:
            initial_snapshot = {"files": {}, "dirs": []}
            
        workspace_after = snapshot_dir_state(workspace)
        files_before = initial_snapshot.get("files", {})
        dirs_before = set(initial_snapshot.get("dirs", []))
        
        ws_removed_files = set(files_before.keys()) - set(workspace_after["files"].keys())
        expected_removed_files = set(oracle_info.get("removed_files", []))
        if ws_removed_files != expected_removed_files:
            return {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": f"File removal mismatch (expected: {list(expected_removed_files)[:3]}, actual: {list(ws_removed_files)[:3]})"
            }
            
        ws_removed_dirs = dirs_before - set(workspace_after["dirs"])
        expected_removed_dirs = set(oracle_info.get("removed_dirs", []))
        if ws_removed_dirs != expected_removed_dirs:
            return {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": f"Directory removal mismatch (expected: {list(expected_removed_dirs)[:3]}, actual: {list(ws_removed_dirs)[:3]})"
            }
            
        ws_added_files = set(workspace_after["files"].keys()) - set(files_before.keys())
        expected_added_files = set(oracle_info.get("added_files", []))
        if ws_added_files != expected_added_files:
            return {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": f"File addition mismatch (expected: {list(expected_added_files)[:3]}, actual: {list(ws_added_files)[:3]})"
            }
            
        ws_added_dirs = set(workspace_after["dirs"]) - dirs_before
        expected_added_dirs = set(oracle_info.get("added_dirs", []))
        if ws_added_dirs != expected_added_dirs:
            return {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": f"Directory addition mismatch (expected: {list(expected_added_dirs)[:3]}, actual: {list(ws_added_dirs)[:3]})"
            }
            
        for f in expected_added_files:
            expected_hash = oracle_info.get("file_hashes_after", {}).get(f)
            actual_hash = workspace_after["files"].get(f)
            if expected_hash and actual_hash != expected_hash:
                return {
                    "benchmark_reward": 0.0,
                    "grading_status": "graded",
                    "eval_details": f"Created file '{f}' content hash mismatch"
                }
                
        common = set(files_before.keys()) & set(workspace_after["files"].keys())
        ws_modified = {f for f in common if files_before[f] != workspace_after["files"][f]}
        expected_modified = set(oracle_info.get("modified_files", []))
        if ws_modified != expected_modified:
            return {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": f"File modification mismatch (expected: {list(expected_modified)[:3]}, actual: {list(ws_modified)[:3]})"
            }
            
        for f in expected_modified:
            expected_hash = oracle_info.get("file_hashes_after", {}).get(f)
            actual_hash = workspace_after["files"].get(f)
            if expected_hash and actual_hash != expected_hash:
                return {
                    "benchmark_reward": 0.0,
                    "grading_status": "graded",
                    "eval_details": f"Modified file '{f}' content hash mismatch"
                }
                
        return {
            "benchmark_reward": 1.0,
            "grading_status": "graded",
            "eval_details": "Complete filesystem state (files, directories, hashes) matched oracle"
        }
        
    # 2. Output verification (information query)
    oracle_out = oracle_info.get("oracle_stdout", "").strip()
    if not oracle_out:
        return {
            "benchmark_reward": 0.0,
            "grading_status": "oracle_error",
            "eval_details": "Oracle produced empty stdout for a query task"
        }
        
    def extract_path_tokens(text: str) -> set:
        tokens = re.findall(r'[\w\./\-]+\.\w+', text)
        cleaned = set()
        for t in tokens:
            c = re.sub(r'^(?:/workspace)?/(?:testbed|system|backup)/|^\./', '', t).strip('/')
            if len(c) > 3 and not c.startswith('http'):
                cleaned.add(c)
        return cleaned

    o_paths = extract_path_tokens(oracle_out)
    if o_paths:
        # For path-query tasks, enforce exact path set equality
        b_paths = extract_path_tokens(stdout_output)
        if o_paths == b_paths:
            return {
                "benchmark_reward": 1.0,
                "grading_status": "graded",
                "eval_details": f"Exact path target set matched ({len(o_paths)} targets)"
            }
        extra = b_paths - o_paths
        missing = o_paths - b_paths
        return {
            "benchmark_reward": 0.0,
            "grading_status": "graded",
            "eval_details": f"Path targets mismatch (missing: {list(missing)[:3]}, extra: {list(extra)[:3]})"
        }

    norm_oracle = normalize_text(oracle_out)
    norm_stdout = normalize_text(stdout_output)
    
    clean_num = norm_oracle.replace(",", "").strip()
    if clean_num.isdigit() or re.match(r'^\d+\.\d+$', clean_num):
        tokens = [t.strip(".,;:()\"'\n") for t in norm_stdout.replace(",", "").split()]
        passed = clean_num in tokens
        return {
            "benchmark_reward": 1.0 if passed else 0.0,
            "grading_status": "graded",
            "eval_details": f"Oracle number '{clean_num}' {'found' if passed else 'missing'} in stdout"
        }
        
    if norm_oracle in norm_stdout:
        return {
            "benchmark_reward": 1.0,
            "grading_status": "graded",
            "eval_details": "Oracle answer matched in stdout"
        }
        
    oracle_lines = [normalize_text(line) for line in oracle_out.splitlines() if len(line.strip()) > 2]
    if oracle_lines:
        all_matched = all(line in norm_stdout for line in oracle_lines)
        if all_matched:
            return {
                "benchmark_reward": 1.0,
                "grading_status": "graded",
                "eval_details": f"All {len(oracle_lines)} oracle output lines matched in stdout"
            }
            
    return {
        "benchmark_reward": 0.0,
        "grading_status": "graded",
        "eval_details": f"Oracle answer '{norm_oracle[:60]}...' missing in stdout"
    }

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_GSM8K_HASH_RE = re.compile(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_NUM_TOKEN_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _extract_python_solution(workspace: Path, stdout_output: str) -> str:
    sol_path = workspace / "solution.py"
    if sol_path.is_file():
        try:
            txt = sol_path.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return txt
        except OSError:
            pass
    matches = _PY_FENCE_RE.findall(stdout_output or "")
    if matches:
        return matches[-1].strip()
    return ""


def _run_isolated_python(script_dir: Path, script_path: Path, timeout_sec: float) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"}
    return subprocess.run(
        [sys.executable, "-I", str(script_path)],
        cwd=script_dir,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def grade_mbpp_plus(task: dict, workspace: Path, stdout_output: str) -> dict:
    code = _extract_python_solution(workspace, stdout_output)
    if not code:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "No Python solution found"}
    test_imports = task.get("test_imports") or []
    test_list = task.get("test_list") or []
    if not test_list:
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_missing_tests", "eval_details": "Missing test_list"}
    script = code + "\n\n" + "\n".join(str(x) for x in test_imports) + "\n\n" + "\n".join(str(x) for x in test_list) + "\n"
    with tempfile.TemporaryDirectory(prefix="grade_mbpp_") as td:
        tmp = Path(td)
        sp = tmp / "run_check.py"
        sp.write_text(script, encoding="utf-8")
        try:
            proc = _run_isolated_python(tmp, sp, timeout_sec=10.0)
        except subprocess.TimeoutExpired:
            return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "MBPP+ test timed out (10s)"}
        if proc.returncode == 0:
            return {"benchmark_reward": 1.0, "grading_status": "graded", "eval_details": f"Passed {len(test_list)} assertions"}
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        summary = err[-1][:160] if err else f"exit={proc.returncode}"
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"MBPP+ failed: {summary}"}


def grade_bigcodebench(task: dict, workspace: Path, stdout_output: str) -> dict:
    code = _extract_python_solution(workspace, stdout_output)
    if not code:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "No Python solution found"}
    test_code = str(task.get("test") or "").strip()
    if not test_code:
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_missing_tests", "eval_details": "Missing unittest test code"}
    runner_script = (
        "import sys, unittest\n"
        "sys.path.insert(0, '.')\n"
        "from solution import *\n\n"
        f"{test_code}\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main(argv=['unittest'], verbosity=1)\n"
    )
    with tempfile.TemporaryDirectory(prefix="grade_bcb_") as td:
        tmp = Path(td)
        (tmp / "solution.py").write_text(code + "\n", encoding="utf-8")
        tp = tmp / "test_task.py"
        tp.write_text(runner_script, encoding="utf-8")
        try:
            proc = _run_isolated_python(tmp, tp, timeout_sec=15.0)
        except subprocess.TimeoutExpired:
            return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "BigCodeBench test timed out (15s)"}
        if proc.returncode == 0:
            return {"benchmark_reward": 1.0, "grading_status": "graded", "eval_details": "BigCodeBench unittest passed"}
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        summary = err[-1][:160] if err else f"exit={proc.returncode}"
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"BigCodeBench failed: {summary}"}


def grade_bbh_algo(task: dict, workspace: Path, stdout_output: str) -> dict:
    raw_gold = str(task.get("gold_answer") or "").strip()
    subtask = str(task.get("subtask") or "").strip()
    if not raw_gold:
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_missing_gold", "eval_details": "Missing gold_answer"}

    text = stdout_output or ""
    if "####" in text:
        cand = text.rsplit("####", 1)[1]
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cand = lines[-1] if lines else ""
    if "\n" in cand.strip():
        cand = cand.strip().splitlines()[0]
    cand = cand.strip("`\"'., \t\r\n")

    if subtask == "multistep_arithmetic_two":
        try:
            gold_int = int(raw_gold.replace(",", "").strip())
        except ValueError:
            return {"benchmark_reward": 0.0, "grading_status": "ungraded_bad_gold", "eval_details": f"Invalid gold integer: {raw_gold!r}"}
        norm_cand = cand.replace(",", "").rstrip(".").strip()
        if norm_cand.endswith(".0") and norm_cand[:-2].lstrip("-+").isdigit():
            norm_cand = norm_cand[:-2]
        m = re.fullmatch(r"[-+]?\d+", norm_cand)
        if not m:
            return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"No integer answer found (got {cand!r})"}
        got_int = int(norm_cand)
        passed = got_int == gold_int
        details = f"Exact integer match: {got_int}" if passed else f"Expected {gold_int}, got {got_int}"
        return {"benchmark_reward": 1.0 if passed else 0.0, "grading_status": "graded", "eval_details": details}

    if subtask == "word_sorting":
        norm_gold = " ".join(raw_gold.lower().split())
        norm_cand = " ".join(cand.lower().split())
        passed = bool(norm_cand) and norm_cand == norm_gold
        details = f"Exact word sort match ({len(norm_gold.split())} words)" if passed else f"Expected {norm_gold!r}, got {norm_cand!r}"
        return {"benchmark_reward": 1.0 if passed else 0.0, "grading_status": "graded", "eval_details": details}

    return {"benchmark_reward": 0.0, "grading_status": "ungraded_unknown_subtask", "eval_details": f"Unknown bbh-algo subtask: {subtask!r}"}


def _strict_ast_equal(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_ast_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for ka, va in a.items():
            matched = False
            for kb, vb in b.items():
                if _strict_ast_equal(ka, kb) and _strict_ast_equal(va, vb):
                    matched = True
                    break
            if not matched:
                return False
        return True
    if isinstance(a, set):
        if len(a) != len(b):
            return False
        return all(any(_strict_ast_equal(x, y) for y in b) for x in a)
    return a == b


def grade_cruxeval_output(task: dict, workspace: Path, stdout_output: str) -> dict:
    import ast

    raw_gold = str(task.get("gold_answer") or "").strip()
    if not raw_gold:
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_missing_gold", "eval_details": "Missing gold_answer"}

    text = stdout_output or ""
    if "####" in text:
        cand = text.rsplit("####", 1)[1].strip()
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cand = lines[-1] if lines else ""
    if "\n" in cand:
        cand = cand.splitlines()[0].strip()
    if cand.startswith("`") and cand.endswith("`") and len(cand) >= 2:
        cand = cand.strip("`").strip()

    if not cand:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "Empty candidate output"}

    if cand == raw_gold:
        return {"benchmark_reward": 1.0, "grading_status": "graded", "eval_details": "Exact repr match"}

    try:
        gold_val = ast.literal_eval(raw_gold)
        cand_val = ast.literal_eval(cand)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"Expected {raw_gold!r}, got {cand!r}"}

    passed = _strict_ast_equal(cand_val, gold_val)
    details = "Structural literal match" if passed else f"Expected {raw_gold!r}, got {cand!r}"
    return {"benchmark_reward": 1.0 if passed else 0.0, "grading_status": "graded", "eval_details": details}


def grade_workspace_audit(task: dict, workspace: Path, stdout_output: str) -> dict:
    expected_src = task.get("expected_source")
    expected_funcs = task.get("expected_functions")
    expected_lines = task.get("expected_line_count")
    expected_sha = str(task.get("expected_sha256_prefix") or "").strip()
    raw_gold = str(task.get("gold_answer") or "").strip()
    if (
        not isinstance(expected_src, str)
        or not isinstance(expected_funcs, list)
        or type(expected_lines) is not int
        or not expected_sha
        or not raw_gold
    ):
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_missing_gold", "eval_details": "Missing workspace-audit-sop ground truth fields"}

    mod_path = workspace / "module.py"
    if not mod_path.is_file():
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "Missing module.py"}
    norm_got_src = mod_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").rstrip("\n") + "\n"
    norm_exp_src = expected_src.replace("\r\n", "\n").rstrip("\n") + "\n"
    if norm_got_src != norm_exp_src:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "module.py content mismatch"}

    audit_path = workspace / "audit.json"
    if not audit_path.is_file():
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "Missing audit.json"}
    try:
        audit_obj = json.loads(audit_path.read_text(encoding="utf-8"))
    except ValueError:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "Malformed audit.json"}
    expected_audit = {
        "schema": "bob-release-audit-v1",
        "module": "module.py",
        "functions": list(expected_funcs),
        "line_count": expected_lines,
        "sha256_prefix": expected_sha,
        "syntax_ok": True,
    }
    if (
        not isinstance(audit_obj, dict)
        or set(audit_obj.keys()) != set(expected_audit.keys())
        or audit_obj.get("syntax_ok") is not True
        or type(audit_obj.get("line_count")) is not int
        or audit_obj != expected_audit
    ):
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"audit.json mismatch: got {audit_obj!r}"}

    text = stdout_output or ""
    if "####" not in text:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "Missing #### summary line"}
    cand = text.rsplit("####", 1)[1].strip()
    if "\n" in cand:
        cand = cand.splitlines()[0].strip()
    cand = cand.strip("`\"' \t\r\n")
    if cand != raw_gold:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"Summary mismatch: expected {raw_gold!r}, got {cand!r}"}

    return {"benchmark_reward": 1.0, "grading_status": "graded", "eval_details": "Exact module.py, audit.json, and summary match"}


def grade_gsm8k(task: dict, workspace: Path, stdout_output: str) -> dict:
    from decimal import Decimal, InvalidOperation

    raw_gold = str(task.get("gold_answer") or "").replace(",", "").replace("$", "").strip()
    if not raw_gold:
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_missing_gold", "eval_details": "Missing gold_answer"}
    try:
        gold = Decimal(raw_gold)
    except InvalidOperation:
        return {"benchmark_reward": 0.0, "grading_status": "ungraded_invalid_gold", "eval_details": f"Invalid gold_answer: {raw_gold}"}

    text = stdout_output or ""
    hm = _GSM8K_HASH_RE.findall(text)
    if hm:
        cand_raw = hm[-1]
    else:
        nm = _NUM_TOKEN_RE.findall(text)
        if not nm:
            return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": "No numeric answer found"}
        cand_raw = nm[-1]
    try:
        cand = Decimal(cand_raw.replace(",", ""))
    except InvalidOperation:
        return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"Unparseable answer: {cand_raw}"}
    if cand == gold:
        return {"benchmark_reward": 1.0, "grading_status": "graded", "eval_details": f"Exact numeric match: {cand}"}
    return {"benchmark_reward": 0.0, "grading_status": "graded", "eval_details": f"Expected {gold}, got {cand}"}


def grade_task(task: dict, workspace: Path, stdout_output: str, base_sha: str = "HEAD", oracle_info: dict = None, initial_snapshot: dict = None) -> dict:
    bmark = task.get("benchmark")
    if bmark == "intercode-ctf":
        return grade_ctf(task, workspace, stdout_output)
    elif bmark == "frames":
        return grade_frames(task, workspace, stdout_output)
    elif bmark == "swe-bench-lite":
        return grade_swe(task, workspace, base_sha=base_sha)
    elif bmark == "intercode-bash":
        return grade_bash(task, workspace, stdout_output, oracle_info=oracle_info, initial_snapshot=initial_snapshot)
    elif bmark == "mbpp-plus":
        return grade_mbpp_plus(task, workspace, stdout_output)
    elif bmark == "bigcodebench-stdlib":
        return grade_bigcodebench(task, workspace, stdout_output)
    elif bmark == "gsm8k":
        return grade_gsm8k(task, workspace, stdout_output)
    elif bmark == "bbh-algo":
        return grade_bbh_algo(task, workspace, stdout_output)
    elif bmark == "cruxeval-output":
        return grade_cruxeval_output(task, workspace, stdout_output)
    elif bmark == "workspace-audit-sop":
        return grade_workspace_audit(task, workspace, stdout_output)
    else:
        return {"benchmark_reward": 0.0, "grading_status": "unknown_benchmark", "eval_details": "Unknown benchmark"}

def setup_bash_fixtures(target_dir: Path, fs_id: str) -> tuple:
    if fs_id == "test":
        setup_file = BASH_FIXTURES_DIR / "setup_fs.sh"
    else:
        setup_file = BASH_FIXTURES_DIR / f"setup_nl2b_{fs_id}.sh"
        
    if not setup_file.exists():
        return False, f"Setup fixture not found: {setup_file}"
        
    txt = setup_file.read_text()
    
    if fs_id in ("fs_1", "test"):
        testbed_dir = target_dir / "testbed"
        testbed_dir.mkdir(parents=True, exist_ok=True)
        adapted = re.sub(r'/testbed\b', str(testbed_dir), txt)
        adapted = re.sub(r'/index\.html\b', str(target_dir / "index.html"), adapted)
    elif fs_id == "fs_2":
        sys_dir = target_dir / "system"
        sys_dir.mkdir(parents=True, exist_ok=True)
        adapted = re.sub(r'/system\b', str(sys_dir), txt)
    elif fs_id == "fs_3":
        backup_dir = target_dir / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        adapted = re.sub(r'/workspace\b', str(target_dir), txt)
        adapted = re.sub(r'/backup\b', str(backup_dir), adapted)
    else:
        adapted = txt
        
    run_sh = target_dir / "setup_tmp.sh"
    run_sh.write_text(adapted)
    p = subprocess.run(["bash", str(run_sh)], cwd=target_dir, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    run_sh.unlink(missing_ok=True)
    if p.returncode != 0:
        return False, f"Fixture setup failed: {p.stderr}"
    return True, ""

def run_bash_oracle(task: dict, run_root: Path, fs_id: str) -> dict:
    oracle_dir = run_root / "oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    ok, err = setup_bash_fixtures(oracle_dir, fs_id)
    if not ok:
        return {"oracle_exit_code": -1, "oracle_stderr": err, "state_changed": False}
        
    gold_cmd = task.get("gold_command", "")
    if not gold_cmd:
        return {"oracle_exit_code": -1, "oracle_stderr": "No gold command specified", "state_changed": False}
        
    adapted_cmd = gold_cmd
    if fs_id in ("fs_1", "test"):
        adapted_cmd = re.sub(r'/testbed\b', str(oracle_dir / "testbed"), adapted_cmd)
    elif fs_id == "fs_2":
        adapted_cmd = re.sub(r'/system\b', str(oracle_dir / "system"), adapted_cmd)
    elif fs_id == "fs_3":
        adapted_cmd = re.sub(r'/workspace\b', str(oracle_dir), adapted_cmd)
        adapted_cmd = re.sub(r'/backup\b', str(oracle_dir / "backup"), adapted_cmd)
        
    before = snapshot_dir_state(oracle_dir)
    files_before = before["files"]
    dirs_before = set(before["dirs"])
    
    try:
        p = subprocess.run(
            ["bash", "-c", f"set -o pipefail\n{adapted_cmd}"],
            cwd=oracle_dir,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30
        )
        returncode = p.returncode
        stdout = p.stdout
        stderr = p.stderr
    except subprocess.TimeoutExpired:
        return {
            "oracle_exit_code": -1,
            "oracle_stderr": "Oracle execution timed out after 30s",
            "state_changed": False
        }
        
    clean_stdout = stdout.replace(str(oracle_dir), "/workspace")
    clean_stderr = stderr.replace(str(oracle_dir), "/workspace")
    
    after = snapshot_dir_state(oracle_dir)
    files_after = after["files"]
    dirs_after = set(after["dirs"])
    
    removed_files = list(set(files_before.keys()) - set(files_after.keys()))
    removed_dirs = list(dirs_before - dirs_after)
    added_files = list(set(files_after.keys()) - set(files_before.keys()))
    added_dirs = list(dirs_after - dirs_before)
    common_files = set(files_before.keys()) & set(files_after.keys())
    modified_files = [f for f in common_files if files_before[f] != files_after[f]]
    
    state_changed = len(removed_files) > 0 or len(removed_dirs) > 0 or len(added_files) > 0 or len(added_dirs) > 0 or len(modified_files) > 0
    
    return {
        "oracle_stdout": clean_stdout,
        "oracle_stderr": clean_stderr,
        "oracle_exit_code": returncode,
        "state_changed": state_changed,
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "added_files": added_files,
        "added_dirs": added_dirs,
        "modified_files": modified_files,
        "file_hashes_after": files_after
    }

def list_db_run_and_traj_ids(db_path: Path) -> tuple[set, set]:
    if not db_path.exists():
        return set(), set()
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        cur = conn.cursor()
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        run_ids = set()
        if "fsm_runs" in tables:
            run_ids = {r[0] for r in cur.execute("SELECT id FROM fsm_runs").fetchall()}
        traj_ids = set()
        if "agent_trajectories" in tables:
            traj_ids = {r[0] for r in cur.execute("SELECT id FROM agent_trajectories").fetchall()}
        return run_ids, traj_ids
    finally:
        conn.close()


def extract_trajectory_from_db(db_path: Path, exclude_run_ids: set = None) -> dict:
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "fsm_runs" not in tables:
            return {}

        run_row = None
        for candidate in cur.execute("SELECT * FROM fsm_runs ORDER BY created_at DESC"):
            if not exclude_run_ids or candidate["id"] not in exclude_run_ids:
                run_row = candidate
                break
        if not run_row:
            return {}

        run_id = run_row["id"]
        steps = []
        if "fsm_steps" in tables:
            cur.execute("SELECT * FROM fsm_steps WHERE run_id = ? ORDER BY iteration, step_index", (run_id,))
            steps = [dict(r) for r in cur.fetchall()]
            for s in steps:
                for col in ("args_json", "result_json"):
                    if s.get(col) and isinstance(s[col], str):
                        try:
                            s[col] = json.loads(s[col])
                        except Exception:
                            pass

        compactions = []
        if "fsm_compactions" in tables:
            cur.execute("SELECT * FROM fsm_compactions WHERE run_id = ? ORDER BY version", (run_id,))
            compactions = [dict(r) for r in cur.fetchall()]
            for c in compactions:
                if c.get("state_json") and isinstance(c["state_json"], str):
                    try:
                        c["state_json"] = json.loads(c["state_json"])
                    except Exception:
                        pass

        traj_dict = {}
        if "agent_trajectories" in tables:
            cur.execute("SELECT * FROM agent_trajectories WHERE run_id = ?", (run_id,))
            traj_row = cur.fetchone()
            if traj_row:
                traj_dict = dict(traj_row)
                if "payload" in traj_dict and isinstance(traj_dict["payload"], (bytes, bytearray)):
                    try:
                        traj_dict["payload"] = json.loads(traj_dict["payload"].decode("utf-8"))
                    except Exception:
                        traj_dict["payload"] = traj_dict["payload"].decode("utf-8", errors="replace")

        events = []
        if "agent_trajectory_events" in tables:
            try:
                cur.execute(
                    "SELECT id, trajectory_id, run_id, generation, iteration, phase, step_id, attempt, event_type, payload, created_at FROM agent_trajectory_events WHERE run_id = ? ORDER BY created_at",
                    (run_id,),
                )
                for r in cur.fetchall():
                    ed = dict(r)
                    if "payload" in ed and isinstance(ed["payload"], (bytes, bytearray)):
                        try:
                            ed["payload"] = json.loads(ed["payload"].decode("utf-8"))
                        except Exception:
                            ed["payload"] = ed["payload"].decode("utf-8", errors="replace")
                    events.append(ed)
            except Exception as e:
                print(f"    Warning reading events: {e}")

        return {
            "run": dict(run_row),
            "trajectory": traj_dict,
            "steps": steps,
            "compactions": compactions,
            "events": events,
        }
    finally:
        conn.close()


def seed_data_dir_from_snapshot(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(f"Seed data directory not found: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if item.name.endswith(("-wal", "-shm", ".lock")):
            continue
        dst = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        elif item.suffix == ".db":
            if not backup_sqlite_db(item, dst):
                shutil.copy2(item, dst)
        elif item.is_file():
            shutil.copy2(item, dst)


def _eval_passed(task: dict, grade_res: dict) -> bool:
    if task.get("benchmark") == "swe-bench-lite" and grade_res.get("resolved") is not None:
        return bool(grade_res.get("resolved"))
    return grade_res.get("benchmark_reward") == 1.0


def sanitize_feedback_note(task: dict, grade_res: dict) -> str:
    bmark = str(task.get("benchmark") or "eval").strip()
    if _eval_passed(task, grade_res):
        note = f"Benchmark verification PASSED ({bmark})."
    else:
        detail = str(grade_res.get("eval_details") or "verification failed")
        for field in ("gold_answer", "gold_flag", "gold_command"):
            secret = task.get(field)
            if isinstance(secret, str):
                trimmed = secret.strip()
                if len(trimmed) >= 2:
                    detail = re.sub(re.escape(trimmed), "[REDACTED]", detail, flags=re.IGNORECASE)
        detail = re.sub(
            r"\b(Oracle answer|Oracle number|Target|Numeric token)\s+'[^']*'",
            r"\1 '[REDACTED]'",
            detail,
            flags=re.IGNORECASE,
        )
        detail = re.sub(
            r"\b(missing|expected|extra):\s*(\[[^\]]*\]|[^,)]+)",
            r"\1: [REDACTED]",
            detail,
            flags=re.IGNORECASE,
        )
        detail = re.sub(
            r"\b(Created|Modified)\s+file\s+'[^']*'",
            r"\1 file '[REDACTED]'",
            detail,
            flags=re.IGNORECASE,
        )
        note = f"Benchmark verification FAILED ({bmark}): {detail}"
    compact = " ".join(note.split())
    return compact[:240]


def inject_grade_feedback(
    db_path: Path,
    task: dict,
    grade_res: dict,
    exclude_traj_ids: set = None,
):
    if not db_path.exists() or grade_res.get("grading_status") != "graded":
        return None

    passed = _eval_passed(task, grade_res)
    rating = 1.0 if passed else -1.0
    note = sanitize_feedback_note(task, grade_res)
    task_id = str(task.get("task_id") or "")

    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "agent_trajectories" not in tables:
            conn.rollback()
            return None

        traj_row = None
        for candidate in cur.execute("SELECT * FROM agent_trajectories ORDER BY created_at DESC"):
            if not exclude_traj_ids or candidate["id"] not in exclude_traj_ids:
                traj_row = candidate
                break
        if traj_row is None:
            conn.rollback()
            return None

        traj_id = traj_row["id"]
        msg_id = f"eval:{task_id}:{traj_id}"

        if "agent_trajectory_feedback" in tables:
            existing = cur.execute(
                "SELECT trajectory_id FROM agent_trajectory_feedback WHERE message_id = ?",
                (msg_id,),
            ).fetchone()
            if existing is not None:
                conn.rollback()
                return traj_id

        raw_payload = traj_row["payload"]
        if isinstance(raw_payload, (bytes, bytearray)):
            raw_payload = raw_payload.decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw_payload) if isinstance(raw_payload, str) and raw_payload.strip() else {}
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}

        eb = payload.get("eval_breakdown")
        if not isinstance(eb, dict):
            eb = {}
            payload["eval_breakdown"] = eb
        eb["has_user_feedback"] = True
        eb["user_feedback"] = rating
        eb["feedback_note"] = note

        cur_rev = int(traj_row["revision"] or 1)
        new_rev = cur_rev + 1
        cur_reward = float(traj_row["r_eval"] or 0.0)
        new_reward = max(cur_reward, 0.5) if passed else min(cur_reward, -1.0)
        payload["revision"] = new_rev
        payload["r_eval"] = new_reward
        new_payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        now_str = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        if "agent_trajectory_feedback" in tables:
            cur.execute(
                """
                INSERT INTO agent_trajectory_feedback (
                    id, message_id, trajectory_id, frontend_id, session_id, scope_id, actor_id, rating, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    msg_id,
                    traj_id,
                    traj_row["frontend_id"],
                    traj_row["session_id"],
                    traj_row["scope_id"],
                    traj_row["actor_id"],
                    rating,
                    note,
                    now_str,
                ),
            )

        traj_cols = {
            r[1]
            for r in cur.execute("PRAGMA table_info(agent_trajectories)").fetchall()
        }
        set_clauses = [
            "payload = ?",
            "r_eval = ?",
            "status = 'staged'",
            "revision = ?",
        ]
        params = [new_payload_bytes, new_reward, new_rev]
        if "consolidation_status" in traj_cols:
            set_clauses.append("consolidation_status = 'pending'")
        if "consolidation_attempts" in traj_cols:
            set_clauses.append("consolidation_attempts = 0")
        if "consolidation_last_error" in traj_cols:
            set_clauses.append("consolidation_last_error = ''")
        params.append(traj_id)

        cur.execute(
            f"UPDATE agent_trajectories SET {', '.join(set_clauses)} WHERE id = ?",
            params,
        )
        conn.commit()
        return traj_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def _parse_scalar_value(raw_val: str) -> str:
    s = raw_val.strip()
    if not s:
        return ""
    if s[0] in ('"', "'"):
        q = s[0]
        idx = 1
        while idx < len(s):
            ch = s[idx]
            if q == '"' and ch == "\\" and idx + 1 < len(s):
                idx += 2
                continue
            if ch == q:
                return s[1:idx]
            idx += 1
        return s[1:].strip()
    for idx, ch in enumerate(s):
        if ch == "#" and (idx == 0 or s[idx - 1].isspace()):
            return s[:idx].strip()
    return s


def _parse_yaml_section_field(yaml_text: str, section: str, field: str) -> str:
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(yaml_text) or {}
        if isinstance(loaded, dict):
            sec = loaded.get(section)
            if isinstance(sec, dict) and field in sec and sec[field] is not None:
                return str(sec[field]).strip()
            return ""
    except ImportError:
        pass

    current_section = None
    target_prefix = f"{field}:"
    for raw_line in yaml_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            if stripped.endswith(":") and not stripped.startswith("-"):
                current_section = stripped[:-1].strip().strip('"\'')
            elif ":" in stripped:
                current_section = stripped.split(":", 1)[0].strip().strip('"\'')
            continue
        if current_section == section and stripped.startswith(target_prefix):
            val = _parse_scalar_value(stripped.split(":", 1)[1])
            if val:
                return val
    return ""


def resolve_web_api_key(env_name: str, yaml_field: str, env_file: Path = None, user_cfg: Path = None) -> str:
    k = os.environ.get(env_name, "").strip()
    if k:
        return k
    if user_cfg is None:
        user_cfg = Path.home() / ".config" / "bob" / "config.yaml"
    if user_cfg.exists():
        try:
            cand = _parse_yaml_section_field(user_cfg.read_text(), "web", yaml_field)
            if cand and not cand.startswith("${"):
                return cand
        except Exception:
            pass
    if env_file is None:
        env_file = REPO_ROOT / ".env"
    if env_file.exists():
        try:
            for raw_line in env_file.read_text().splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key.strip() == env_name:
                    cand = _parse_scalar_value(val)
                    if cand:
                        return cand
        except Exception:
            pass
    return ""


def resolve_tavily_key() -> str:
    return resolve_web_api_key("TAVILY_API_KEY", "tavily_api_key")


def resolve_exa_key() -> str:
    return resolve_web_api_key("EXA_API_KEY", "exa_api_key")


def resolve_parallel_key() -> str:
    return resolve_web_api_key("PARALLEL_API_KEY", "parallel_api_key")

DEFAULT_QWEN4_REASONING_BUDGET_TOKENS = 1024
_QWEN4_MODEL_RE = re.compile(r"(?:^|[^a-z0-9])qwen[-_]?4(?:$|[^a-z0-9])")


def is_qwen4_model(model: Optional[str]) -> bool:
    m = (model or "").strip().lower()
    return bool(m and _QWEN4_MODEL_RE.search(m))


def filter_tasks_by_benchmark(tasks: list, benchmark_filter_val: Optional[str]) -> list:
    if benchmark_filter_val is None:
        return tasks
    allowed_benchmarks = {b.strip() for b in str(benchmark_filter_val).split(",") if b.strip()}
    if not allowed_benchmarks:
        raise ValueError("--benchmark requires at least one benchmark name")
    available = {str(t.get("benchmark") or "").strip() for t in tasks if str(t.get("benchmark") or "").strip()}
    unknown = allowed_benchmarks - available
    if unknown:
        valid = ", ".join(sorted(available)) if available else "(none)"
        raise ValueError(f"Unknown --benchmark selection(s): {', '.join(sorted(unknown))}. Valid choices: {valid}")
    filtered = [t for t in tasks if str(t.get("benchmark") or "").strip() in allowed_benchmarks]
    if not filtered:
        raise ValueError(f"No tasks matched --benchmark={benchmark_filter_val}")
    return filtered


def build_run_config_signature(
    model: str,
    reasoning_budget_tokens: int,
    compaction_pressure_only: bool,
    compaction_min_iterations: int,
    requested_tier: Optional[str] = None,
    adapter_id: Optional[str] = None,
    router_mode: Optional[str] = None,
    teacher_origin: Optional[str] = None,
    teacher_model: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> dict:
    sig = {
        "model": model,
        "reasoning_budget_tokens": int(reasoning_budget_tokens),
        "compaction_pressure_only": bool(compaction_pressure_only),
        "compaction_min_iterations": int(compaction_min_iterations),
        "compaction_soft_threshold_bytes": 131072,
        "system1_compaction_enabled": False,
    }
    if max_tokens is not None:
        sig["max_tokens"] = max_tokens
    if requested_tier:
        sig["requested_tier"] = str(requested_tier).strip().lower()
    if adapter_id:
        sig["adapter_id"] = str(adapter_id).strip()
    if router_mode:
        sig["router_mode"] = str(router_mode).strip().lower()
    if teacher_origin:
        norm = normalize_origin(teacher_origin)
        if norm:
            sig["teacher_origin"] = norm
    if teacher_model:
        sig["teacher_model"] = str(teacher_model).strip()
    return sig


def _compare_run_config(existing: dict, expected: dict, source: str, require_all_keys: bool = False) -> None:
    keys = tuple(expected.keys())
    if require_all_keys:
        missing = [k for k in keys if k not in existing or existing[k] is None]
        if missing:
            raise ValueError(
                f"Incompatible --resume configuration vs {source}: missing field(s) {', '.join(missing)}"
            )
    mismatches = []
    for k in keys:
        if k in existing and existing[k] is not None and existing[k] != expected[k]:
            mismatches.append(f"{k}: existing={existing[k]!r} != requested={expected[k]!r}")
    for k in OPTIONAL_SIG_KEYS:
        if k in existing and existing[k] is not None and str(existing[k]).strip() != "" and k not in expected:
            mismatches.append(f"{k}: existing={existing[k]!r} != requested=None")
    if mismatches:
        raise ValueError(f"Incompatible --resume configuration vs {source}: {'; '.join(mismatches)}")


def validate_resume_batch_metadata(
    batch_dir: Path,
    expected_sig: dict,
    allow_legacy_resume: bool = False,
) -> bool:
    batch_verified = False
    batch_meta_path = batch_dir / "batch_meta.json"
    if batch_meta_path.exists():
        try:
            meta = json.loads(batch_meta_path.read_text())
        except Exception as e:
            raise ValueError(f"Cannot resume: unreadable {batch_meta_path}: {e}") from e
        if not isinstance(meta, dict):
            raise ValueError(f"Cannot resume: invalid {batch_meta_path}")
        _compare_run_config(meta, expected_sig, str(batch_meta_path), require_all_keys=True)
        batch_verified = True

    summary_path = batch_dir / "summary.json"
    if summary_path.exists():
        try:
            summ = json.loads(summary_path.read_text())
        except Exception as e:
            raise ValueError(f"Cannot resume: unreadable {summary_path}: {e}") from e
        if isinstance(summ, dict):
            _compare_run_config(summ, expected_sig, str(summary_path), require_all_keys=False)
            if all(k in summ and summ[k] is not None for k in expected_sig):
                batch_verified = True

    unverified_rollouts = []
    for task_path in list_rollout_json_paths(batch_dir):
        try:
            rec = json.loads(task_path.read_text())
        except Exception as e:
            raise ValueError(f"Cannot resume: unreadable {task_path}: {e}") from e
        if isinstance(rec, dict) and isinstance(rec.get("run_config"), dict):
            _compare_run_config(rec["run_config"], expected_sig, str(task_path), require_all_keys=True)
        else:
            unverified_rollouts.append(task_path.name)

    if unverified_rollouts and not batch_verified and not allow_legacy_resume:
        sample = ", ".join(unverified_rollouts[:3])
        raise ValueError(
            f"Cannot --resume unverifiable legacy rollout(s) ({sample}) without batch_meta.json or run_config; "
            "pass --allow-legacy-resume to opt in"
        )
    return batch_verified


def effective_reasoning_budget_tokens(model: Optional[str], explicit_budget: Optional[int]) -> int:
    if explicit_budget is not None:
        return int(explicit_budget)
    if is_qwen4_model(model):
        return DEFAULT_QWEN4_REASONING_BUDGET_TOKENS
    return 0


def normalize_origin(raw_url: Optional[str]) -> str:
    s = str(raw_url or "").strip()
    if not s:
        return ""
    parsed = urllib.parse.urlsplit(s)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return ""
    if parsed.username is not None or parsed.password is not None:
        return ""
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        return ""
    if port is None:
        port = 443 if scheme == "https" else 80
    return f"{scheme}://{host}:{port}"


def is_loopback_url(raw_url: Optional[str]) -> bool:
    s = str(raw_url or "").strip()
    if not s:
        return False
    parsed = urllib.parse.urlsplit(s)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    try:
        _ = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    zone_idx = host.find("%")
    if zone_idx != -1:
        host = host[:zone_idx]
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def same_origin(a: Optional[str], b: Optional[str]) -> bool:
    na = normalize_origin(a)
    nb = normalize_origin(b)
    return bool(na and nb and na == nb)


def _read_env_file_vars(env_file: Path) -> dict:
    out = {}
    if not env_file or not env_file.exists():
        return out
    try:
        for raw_line in env_file.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if key:
                out[key] = _parse_scalar_value(val)
    except Exception:
        pass
    return out


def _first_yaml_section_field(yaml_text: str, section: str, fields: tuple) -> str:
    for field in fields:
        val = _parse_yaml_section_field(yaml_text, section, field)
        if val and not val.startswith("${"):
            return val
    return ""


def resolve_llm_config(
    model: str = None,
    base_url: str = None,
    api_key: str = None,
    user_cfg: Optional[Path] = None,
    env_file: Optional[Path] = None,
):
    if not model:
        model = os.environ.get("BOB_EVAL_MODEL") or os.environ.get("GEMINI_MODEL") or os.environ.get("OPENAI_MODEL") or "Qwen3.6-35B-A3B-MTP-GGUF"
    if model in ("3.5-flash-lite", "gemini-3.5-flash-lite"):
        model = "gemini-3.5-flash-lite"
    elif model in ("3.7-flash", "gemini-3.7-flash"):
        model = "gemini-3.7-flash"
    elif model in ("3.8-flash", "gemini-3.8-flash"):
        model = "gemini-3.8-flash"

    if not base_url:
        base_url = os.environ.get("BOB_EVAL_BASE_URL") or os.environ.get("GEMINI_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            if "gemini" in model.lower():
                base_url = DEFAULT_GEMINI_BASE_URL
            else:
                base_url = "http://127.0.0.1:15432/v1"

    resolved_key = (api_key or "").strip()
    if not resolved_key:
        eval_origin = os.environ.get("BOB_EVAL_BASE_URL", "").strip()
        eval_key = os.environ.get("BOB_EVAL_API_KEY", "").strip()
        if eval_key and (
            (eval_origin and same_origin(base_url, eval_origin))
            or (not eval_origin and not is_loopback_url(base_url))
        ):
            resolved_key = eval_key
    if not resolved_key:
        gemini_origin = os.environ.get("GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if gemini_key and same_origin(base_url, gemini_origin):
            resolved_key = gemini_key
    if not resolved_key:
        openai_origin = os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if openai_key and same_origin(base_url, openai_origin):
            resolved_key = openai_key
    if not resolved_key:
        cfg_path = user_cfg if user_cfg is not None else (Path.home() / ".config" / "bob" / "config.yaml")
        if cfg_path.exists():
            try:
                cfg_text = cfg_path.read_text()
                cfg_base = _first_yaml_section_field(cfg_text, "llm", ("base_url", "openai_base_url", "gemini_base_url"))
                if not cfg_base:
                    cfg_base = DEFAULT_GEMINI_BASE_URL
                if same_origin(base_url, cfg_base):
                    cand = _first_yaml_section_field(cfg_text, "llm", ("api_key", "openai_api_key", "gemini_api_key"))
                    if cand:
                        resolved_key = cand
            except Exception:
                pass
    if not resolved_key:
        env_path = env_file if env_file is not None else (REPO_ROOT / ".env")
        env_vars = _read_env_file_vars(env_path)
        env_eval_origin = env_vars.get("BOB_EVAL_BASE_URL", "").strip()
        env_gemini_origin = env_vars.get("GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL
        env_openai_origin = env_vars.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL
        if env_vars.get("BOB_EVAL_API_KEY") and (
            (env_eval_origin and same_origin(base_url, env_eval_origin))
            or (not env_eval_origin and not is_loopback_url(base_url))
        ):
            resolved_key = env_vars["BOB_EVAL_API_KEY"]
        elif env_vars.get("GEMINI_API_KEY") and same_origin(base_url, env_gemini_origin):
            resolved_key = env_vars["GEMINI_API_KEY"]
        elif env_vars.get("OPENAI_API_KEY") and same_origin(base_url, env_openai_origin):
            resolved_key = env_vars["OPENAI_API_KEY"]

    if not resolved_key and not is_loopback_url(base_url):
        raise ValueError(
            f"Missing API key for non-loopback LLM endpoint {normalize_origin(base_url) or '<invalid-url>'}"
        )

    return model, base_url, resolved_key


def validate_skill_eval_args(
    eval_skill_version: Optional[str],
    eval_skill_hash: Optional[str],
    forbid_skill_ids: Optional[list[str]],
    *,
    has_data_dir: bool,
) -> tuple[Optional[str], Optional[str], list[str]]:
    ver = (eval_skill_version or "").strip() or None
    ehash = (eval_skill_hash or "").strip().lower() or None
    forbid = sorted({s.strip() for s in (forbid_skill_ids or []) if s and s.strip()})
    if ehash and not ver:
        raise ValueError("--eval-skill-hash requires --eval-skill-version")
    if ver:
        if "@" not in ver:
            raise ValueError(f"Invalid --eval-skill-version {ver!r}: expected skill_<id>@<revision>")
        item_id, rev = ver.split("@", 1)
        if not item_id.startswith("skill_") or not rev.isdigit() or int(rev) <= 0:
            raise ValueError(f"Invalid --eval-skill-version {ver!r}: expected skill_<id>@<revision>")
        if not has_data_dir:
            raise ValueError("--eval-skill-version requires --seed-data-dir or --shared-data-dir")
        if item_id in forbid or ver in forbid:
            raise ValueError(f"--eval-skill-version {ver!r} conflicts with --forbid-skill-id")
    if ehash and (len(ehash) != 64 or any(c not in "0123456789abcdef" for c in ehash)):
        raise ValueError(f"Invalid --eval-skill-hash {eval_skill_hash!r}: expected 64-char hex SHA-256")
    for fid in forbid:
        if not fid.startswith("skill_"):
            raise ValueError(f"Invalid --forbid-skill-id {fid!r}: expected skill_<id>")
    return ver, ehash, forbid


def assert_db_forbids_skills(db_path: Path, forbid_skill_ids: list[str]) -> None:
    if not forbid_skill_ids or not db_path.exists():
        return
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        leaks = []
        for fid in forbid_skill_ids:
            base_id = fid.split("@", 1)[0]
            if "knowledge_items" in tables:
                n = cur.execute("SELECT COUNT(*) FROM knowledge_items WHERE id = ?", (base_id,)).fetchone()[0]
                if n > 0:
                    leaks.append(f"knowledge_items:{base_id}={n}")
            if "skill_versions" in tables:
                n = cur.execute("SELECT COUNT(*) FROM skill_versions WHERE item_id = ? OR id LIKE ?", (base_id, f"{base_id}@%")).fetchone()[0]
                if n > 0:
                    leaks.append(f"skill_versions:{base_id}={n}")
            if "messages" in tables:
                n = cur.execute("SELECT COUNT(*) FROM messages WHERE session_id = 'memory:global:dm_skills' AND (id = ? OR id LIKE ?)", (base_id, f"{base_id}@%")).fetchone()[0]
                if n > 0:
                    leaks.append(f"messages:{base_id}={n}")
        if leaks:
            raise RuntimeError(f"Forbidden skill(s) present in {db_path}: {', '.join(leaks)}")
    finally:
        conn.close()


def extract_skill_exposure(traj: Optional[dict], forbid_skill_ids: Optional[list[str]] = None) -> dict:
    forbid = sorted({s.strip() for s in (forbid_skill_ids or []) if s and s.strip()})
    forbid_bases = {s.split("@", 1)[0] for s in forbid}
    injected_ver = None
    injected_hash = None
    exposure_mode = "absent"
    loaded_versions: set[str] = set()
    attempted_loads: set[str] = set()
    leak_details: list[str] = []

    if isinstance(traj, dict):
        events = traj.get("events") or []
        for ev in events:
            if not isinstance(ev, dict):
                continue
            ev_type = ev.get("event_type")
            pl = ev.get("payload")
            if isinstance(pl, str):
                try:
                    pl = json.loads(pl)
                except ValueError:
                    pl = {}
            if not isinstance(pl, dict):
                continue
            if ev_type == "turn_start":
                cm = pl.get("context_manifest")
                if isinstance(cm, str):
                    try:
                        cm = json.loads(cm)
                    except ValueError:
                        cm = {}
                if isinstance(cm, dict) and isinstance(cm.get("eval_skill"), dict):
                    es = cm["eval_skill"]
                    injected_ver = es.get("version_id") or injected_ver
                    injected_hash = es.get("content_hash") or injected_hash
                    if es.get("exposure_mode") == "eval_skill_injected":
                        exposure_mode = "eval_skill_injected"
                for sv in (pl.get("active_skills") or []):
                    if isinstance(sv, str) and sv.strip():
                        loaded_versions.add(sv.strip())
            elif ev_type == "turn_terminal":
                for sv in (pl.get("active_skills") or []):
                    if isinstance(sv, str) and sv.strip():
                        loaded_versions.add(sv.strip())
            elif ev_type == "tool_attempt":
                act = str(pl.get("action") or "")
                if act in ("load_skill", "discover_skills"):
                    args = pl.get("action_args") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    obs = str(pl.get("observation") or "")
                    obs_stripped = obs.strip()
                    obs_lower = obs_stripped.lower()
                    exit_code = pl.get("exit_code")
                    call_failed = (
                        (isinstance(exit_code, int) and exit_code != 0)
                        or not obs_stripped
                        or obs_lower.startswith(("error:", "error ", "failed", "not found", "tool error"))
                    )
                    parsed_obs = None
                    if obs_stripped.startswith("{"):
                        try:
                            maybe_obj = json.loads(obs_stripped)
                            if isinstance(maybe_obj, dict):
                                parsed_obs = maybe_obj
                        except ValueError:
                            parsed_obs = None
                    if parsed_obs is not None:
                        status_val = str(parsed_obs.get("status") or "").strip().lower()
                        if (
                            parsed_obs.get("error")
                            or parsed_obs.get("ok") is False
                            or status_val in ("error", "failed", "not_found")
                        ):
                            call_failed = True
                        elif act == "load_skill":
                            has_skill_content = any(
                                bool(parsed_obs.get(k))
                                for k in ("instructions_markdown", "instructions", "body", "content", "skill")
                            )
                            if not has_skill_content:
                                call_failed = True
                    sid = ""
                    if act == "load_skill" and isinstance(args, dict):
                        sid = str(args.get("id") or args.get("skill_id") or "").strip()
                        if sid:
                            attempted_loads.add(sid)
                            if not call_failed:
                                loaded_versions.add(sid)
                    if not call_failed:
                        for fb in forbid_bases:
                            if fb in obs:
                                leak_details.append(f"tool_attempt:{act}:obs:{fb}")
                            elif fb in json.dumps(args):
                                leak_details.append(f"tool_attempt:{act}:resolved:{fb}")

    if exposure_mode != "eval_skill_injected" and loaded_versions:
        exposure_mode = "catalog_loaded"

    for sv in sorted(loaded_versions):
        base = sv.split("@", 1)[0]
        if sv in forbid or base in forbid_bases:
            leak_details.append(f"loaded_or_active:{sv}")
    if injected_ver:
        base = injected_ver.split("@", 1)[0]
        if injected_ver in forbid or base in forbid_bases:
            leak_details.append(f"injected:{injected_ver}")

    return {
        "exposure_mode": exposure_mode,
        "injected_skill_version": injected_ver,
        "injected_skill_content_hash": injected_hash,
        "loaded_skill_versions": sorted(loaded_versions),
        "attempted_skill_loads": sorted(attempted_loads),
        "forbidden_skill_leaked": bool(leak_details),
        "forbidden_skill_leak_details": sorted(set(leak_details)),
    }


def _extract_cli_values_multi(argv: list[str], flag: str) -> list[str]:
    values: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            for part in argv[i + 1].split(","):
                if part.strip():
                    values.append(part.strip())
            i += 2
            continue
        if tok.startswith(flag + "="):
            for part in tok.split("=", 1)[1].split(","):
                if part.strip():
                    values.append(part.strip())
        i += 1
    return values


def resolve_teacher_router_config(
    teacher_base_url: Optional[str] = None,
    teacher_api_key: Optional[str] = None,
    teacher_model: Optional[str] = None,
    router_mode: Optional[str] = None,
    router_allow_private=None,
    requested_tier: Optional[str] = None,
    local_gatekeeper: bool = False,
    user_cfg: Optional[Path] = None,
    env_file: Optional[Path] = None,
) -> dict:
    local_gk = bool(local_gatekeeper)
    tier = str(requested_tier or "").strip().lower()
    if not tier:
        tier = "tier1" if local_gk else ""
    if tier and tier not in VALID_ROUTING_TIERS:
        raise ValueError(f"Invalid --tier {requested_tier!r}; must be one of {', '.join(VALID_ROUTING_TIERS)}")
    if local_gk and tier != "tier1":
        raise ValueError(f"Cannot combine --local-gatekeeper with --tier {tier}; only 'tier1' is allowed")

    mode = str(router_mode or "").strip().lower()
    if mode and mode not in VALID_ROUTER_MODES:
        raise ValueError(f"Invalid --router-mode {router_mode!r}; must be one of {', '.join(VALID_ROUTER_MODES)}")

    allow_private = parse_bool_flag(router_allow_private, default=False) if router_allow_private is not None else False
    t_url = str(teacher_base_url or "").strip()
    t_model = str(teacher_model or "").strip()
    t_key = str(teacher_api_key or "").strip()

    if t_url and not t_key:
        env_t_url = os.environ.get("TEACHER_BASE_URL", "").strip()
        env_t_key = os.environ.get("TEACHER_API_KEY", "").strip()
        if env_t_key and env_t_url and same_origin(t_url, env_t_url):
            t_key = env_t_key
    if t_url and not t_key:
        cfg_path = user_cfg if user_cfg is not None else (Path.home() / ".config" / "bob" / "config.yaml")
        if cfg_path.exists():
            try:
                cfg_text = cfg_path.read_text()
                cfg_t_url = _first_yaml_section_field(cfg_text, "teacher", ("base_url",))
                if cfg_t_url and same_origin(t_url, cfg_t_url):
                    t_key = _first_yaml_section_field(cfg_text, "teacher", ("api_key",))
            except Exception:
                pass
    if t_url and not t_key:
        env_path = env_file if env_file is not None else (REPO_ROOT / ".env")
        env_vars = _read_env_file_vars(env_path)
        if env_vars.get("TEACHER_API_KEY") and env_vars.get("TEACHER_BASE_URL") and same_origin(t_url, env_vars["TEACHER_BASE_URL"]):
            t_key = env_vars["TEACHER_API_KEY"]

    if t_url and not t_key and not is_loopback_url(t_url):
        raise ValueError(
            f"Missing API key for non-loopback teacher endpoint {normalize_origin(t_url) or '<invalid-url>'}"
        )

    teacher_cfg = None
    if t_url or t_model:
        teacher_cfg = {
            "base_url": t_url,
            "api_key": t_key,
            "model": t_model,
        }

    router_cfg = None
    if mode or router_allow_private is not None or teacher_cfg is not None:
        router_cfg = {
            "mode": mode or "off",
            "allow_private": allow_private,
        }

    return {
        "requested_tier": tier or None,
        "local_gatekeeper": local_gk,
        "teacher_cfg": teacher_cfg,
        "router_cfg": router_cfg,
    }


def resolve_docker_socket() -> str | None:
    """Resolve explicit or rootless Docker Unix socket path when not using default /var/run/docker.sock."""
    explicit = os.environ.get("SANDBOX_DOCKER_SOCKET", "").strip()
    if explicit:
        return explicit
    docker_host = os.environ.get("DOCKER_HOST", "").strip()
    if docker_host.startswith("unix://"):
        return docker_host[len("unix://"):]
    if Path("/var/run/docker.sock").exists():
        return None
    candidates = []
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "docker.sock")
    candidates.append(Path(f"/run/user/{os.getuid()}/docker.sock"))
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


def parse_bool_flag(value, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean flag value: {value!r}")


def resolve_system1_config(
    system1_url: str = None,
    system1_model: str = None,
    system1_loop_guard_mode: str = None,
    system1_loop_guard_stall_threshold=None,
    system1_fallback_on_error=None,
    system1_timeout: str = None,
) -> dict:
    url = (
        system1_url
        if system1_url is not None
        else (os.environ.get("BOB_EVAL_SYSTEM1_URL") or os.environ.get("SYSTEM1_BASE_URL") or "")
    ).strip()

    model = (
        system1_model
        if system1_model is not None
        else (os.environ.get("BOB_EVAL_SYSTEM1_MODEL") or os.environ.get("SYSTEM1_MODEL") or "bob-s1-0.8b")
    ).strip() or "bob-s1-0.8b"

    loop_guard_mode = (
        system1_loop_guard_mode
        if system1_loop_guard_mode is not None
        else (os.environ.get("BOB_EVAL_SYSTEM1_LOOP_GUARD_MODE") or os.environ.get("SYSTEM1_LOOP_GUARD_MODE") or "hybrid")
    ).strip().lower() or "hybrid"
    if loop_guard_mode not in VALID_LOOP_GUARD_MODES:
        raise ValueError(
            f"Invalid --system1-loop-guard-mode {loop_guard_mode!r}; expected one of {', '.join(VALID_LOOP_GUARD_MODES)}"
        )

    env_fallback = os.environ.get("BOB_EVAL_SYSTEM1_FALLBACK_ON_ERROR")
    if env_fallback is None:
        env_fallback = os.environ.get("SYSTEM1_FALLBACK_ON_ERROR")
    fallback_on_error = (
        parse_bool_flag(system1_fallback_on_error, default=True)
        if system1_fallback_on_error is not None
        else parse_bool_flag(env_fallback, default=True)
    )

    timeout = (
        system1_timeout
        if system1_timeout is not None
        else (os.environ.get("BOB_EVAL_SYSTEM1_TIMEOUT") or os.environ.get("SYSTEM1_TIMEOUT") or "60s")
    ).strip() or "60s"

    raw_stall_thr = (
        system1_loop_guard_stall_threshold
        if system1_loop_guard_stall_threshold is not None
        else (os.environ.get("BOB_EVAL_SYSTEM1_LOOP_GUARD_STALL_THRESHOLD") or os.environ.get("SYSTEM1_LOOP_GUARD_STALL_THRESHOLD"))
    )
    loop_guard_stall_threshold = 0.0
    if raw_stall_thr is not None and str(raw_stall_thr).strip() != "":
        try:
            loop_guard_stall_threshold = float(raw_stall_thr)
        except ValueError as exc:
            raise ValueError(f"Invalid --system1-loop-guard-stall-threshold {raw_stall_thr!r}: must be a number") from exc
        if not math.isfinite(loop_guard_stall_threshold) or loop_guard_stall_threshold > 1.0:
            raise ValueError(f"Invalid --system1-loop-guard-stall-threshold {raw_stall_thr!r}: must be finite and <= 1.0")

    return {
        "enabled": bool(url),
        "url": url,
        "model": model,
        "loop_guard_mode": loop_guard_mode,
        "loop_guard_stall_threshold": loop_guard_stall_threshold,
        "fallback_on_error": fallback_on_error,
        "timeout": timeout,
    }


def derive_system1_health_url(base_url: str) -> str:
    raw = (base_url or "").strip().rstrip("/")
    if not (raw.startswith("http://") or raw.startswith("https://")):
        raise ValueError(f"Invalid System-1 URL scheme: {base_url!r}")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    return f"{raw}/healthz"


def check_system1_health(base_url: str, timeout_sec: float = 5.0) -> dict:
    health_url = derive_system1_health_url(base_url)
    req = urllib.request.Request(health_url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        status_code = getattr(resp, "status", 200)
        body = resp.read().decode("utf-8", errors="replace")
    if status_code != 200:
        raise RuntimeError(f"System-1 healthz returned HTTP {status_code}: {body[:200]}")
    payload = json.loads(body) if body.strip() else {}
    status_val = str(payload.get("status", "")).strip().lower()
    ready_val = payload.get("ready")
    if ready_val is False or (status_val and status_val not in ("ok", "ready", "healthy")):
        raise RuntimeError(f"System-1 sidecar not ready at {health_url}: {payload}")
    return payload


def _yaml_quote(val: str) -> str:
    return json.dumps(str(val))


def build_config_yaml(
    resolved_api_key: str,
    resolved_base_url: str,
    resolved_model: str,
    tavily_key: str,
    data_dir: Path,
    max_iterations: int,
    system1_cfg: dict = None,
    first_byte_timeout: str = "5m",
    request_timeout: str = "10m",
    sandbox_max_lifetime: str = "2h",
    compaction_probe_timeout: str = "5m",
    retry_on_timeout: bool = True,
    compaction_pressure_only: bool = True,
    embedding_model: str = None,
    swe_sandbox_image: str = None,
    compaction_min_iterations: int = 10,
    docker_socket: str = None,
    exa_key: str = "",
    parallel_key: str = "",
    reasoning_budget_tokens: Optional[int] = None,
    adapter_id: Optional[str] = None,
    teacher_cfg: Optional[dict] = None,
    router_cfg: Optional[dict] = None,
    max_tokens: Optional[int] = None,
) -> str:
    if compaction_min_iterations < 1:
        raise ValueError("compaction_min_iterations must be positive")
    if reasoning_budget_tokens is not None and int(reasoning_budget_tokens) < 0:
        raise ValueError("reasoning_budget_tokens must be >= 0")
    api_key_line = ""
    if resolved_api_key is not None and str(resolved_api_key).strip() != "":
        api_key_line = f"  api_key: {_yaml_quote(str(resolved_api_key).strip())}\n"
    adapter_line = ""
    if adapter_id is not None and str(adapter_id).strip() != "":
        adapter_line = f"  adapter_id: {_yaml_quote(str(adapter_id).strip())}\n"
    emb_line = ""
    if embedding_model is not None and str(embedding_model).strip() != "":
        emb_line = f"  embedding_model: {_yaml_quote(str(embedding_model).strip())}\n"
    reasoning_line = ""
    if reasoning_budget_tokens is not None:
        reasoning_line = f"  reasoning_budget_tokens: {int(reasoning_budget_tokens)}\n"
    if max_tokens is not None:
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        reasoning_line += f"  max_tokens: {max_tokens}\n"
    sandbox_runtime = '  default_driver: "bwrap"\n'
    if swe_sandbox_image:
        image = _yaml_quote(swe_sandbox_image)
        socket_line = f"  docker_socket: {_yaml_quote(docker_socket)}\n" if docker_socket else ""
        sandbox_runtime = (
            f'  default_driver: "docker"\n{socket_line}  docker_image: {image}\n'
            f'  allowed_images: [{image}]\n'
        )
    cfg = f"""llm:
{api_key_line}  base_url: {_yaml_quote(resolved_base_url)}
  model: {_yaml_quote(resolved_model)}
{adapter_line}{emb_line}  first_byte_timeout: {_yaml_quote(first_byte_timeout)}
  request_timeout: {_yaml_quote(request_timeout)}
  retry_on_timeout: {json.dumps(retry_on_timeout)}
{reasoning_line}

web:
  exa_api_key: {_yaml_quote(exa_key)}
  exa_base_url: "https://api.exa.ai"
  tavily_api_key: {_yaml_quote(tavily_key)}
  tavily_base_url: "https://api.tavily.com"
  parallel_api_key: {_yaml_quote(parallel_key)}
  parallel_base_url: "https://api.parallel.ai"

data_dir: {_yaml_quote(str(data_dir))}

cli:
  max_iterations: {int(max_iterations)}

sandbox:
{sandbox_runtime}  allowed_network_modes: ["none", "restricted", "full"]
  default_exec_timeout: "2m"
  max_exec_timeout: "1h"
  max_lifetime: {_yaml_quote(sandbox_max_lifetime)}

fsm:
  compaction_min_iterations: {compaction_min_iterations}
  compaction_interval_iterations: 10
  compaction_soft_threshold_bytes: 131072
  compaction_probe_timeout: {_yaml_quote(compaction_probe_timeout)}
  compaction_pressure_only: {json.dumps(compaction_pressure_only)}
"""
    if system1_cfg and system1_cfg.get("url"):
        fallback_literal = "true" if system1_cfg.get("fallback_on_error", True) else "false"
        timeout_val = system1_cfg.get("timeout", "60s")
        cfg += f"""
system1:
  base_url: {_yaml_quote(system1_cfg["url"])}
  model: {_yaml_quote(system1_cfg.get("model", "bob-s1-0.8b"))}
  timeout: {_yaml_quote(timeout_val)}
  compaction_enabled: false
  loop_guard_mode: {_yaml_quote(system1_cfg.get("loop_guard_mode", "hybrid"))}
  loop_guard_stall_threshold: {system1_cfg.get("loop_guard_stall_threshold", 0.0)}
  fallback_on_error: {fallback_literal}
"""
    if teacher_cfg and (teacher_cfg.get("base_url") or teacher_cfg.get("model")):
        t_lines = ["teacher:"]
        if teacher_cfg.get("base_url"):
            t_lines.append(f"  base_url: {_yaml_quote(teacher_cfg['base_url'])}")
        if teacher_cfg.get("api_key"):
            t_lines.append(f"  api_key: {_yaml_quote(teacher_cfg['api_key'])}")
        if teacher_cfg.get("model"):
            t_lines.append(f"  model: {_yaml_quote(teacher_cfg['model'])}")
        cfg += "\n" + "\n".join(t_lines) + "\n"
    if router_cfg:
        r_mode = str(router_cfg.get("mode") or "off").strip().lower()
        r_allow_priv = "true" if router_cfg.get("allow_private", False) else "false"
        cfg += f"""
router:
  mode: {_yaml_quote(r_mode)}
  allow_private: {r_allow_priv}
"""
    return cfg


def extract_task_system1_metrics(traj: dict) -> dict:
    metrics = {
        "decision_events": 0,
        "compaction_gate_calls": 0,
        "compaction_calibration_applied": 0,
        "compaction_calibration_unapplied": 0,
        "compaction_skipped_probes": 0,
        "compaction_system1_skipped_probes": 0,
        "compaction_deferred_to_system2": 0,
        "compaction_gate_latency_ms": 0,
        "compaction_summarizer_latency_ms": 0,
        "compaction_total_latency_ms": 0,
        "loop_guard_calls": 0,
        "loop_guard_interventions": 0,
        "fallback_count": 0,
        "error_count": 0,
    }
    if not isinstance(traj, dict):
        return metrics

    for ev in traj.get("events", []) or []:
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("event_type")
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue

        if ev_type == "system1_decision":
            metrics["decision_events"] += 1
            task_name = payload.get("task", "")
            action = str(payload.get("applied_action", "")).lower()
            latency_ms = int(payload.get("latency_ms", 0) or 0)

            if payload.get("fallback_used"):
                metrics["fallback_count"] += 1
            if payload.get("error") or action in ("error", "probe_error"):
                metrics["error_count"] += 1

            if task_name == "compaction":
                metrics["compaction_gate_calls"] += 1
                metrics["compaction_gate_latency_ms"] += latency_ms
                if payload.get("calibration_applied"):
                    metrics["compaction_calibration_applied"] += 1
                else:
                    metrics["compaction_calibration_unapplied"] += 1
                if action == "defer_to_system2":
                    metrics["compaction_deferred_to_system2"] += 1
            elif task_name == "loop_guard":
                metrics["loop_guard_calls"] += 1
                if action in ("warn", "block", "intervene", "intercept", "force_synthesis"):
                    metrics["loop_guard_interventions"] += 1

        elif ev_type == "compaction":
            decision_source = str(payload.get("decision_source", "")).lower()
            should_compact = payload.get("should_compact")
            metrics["compaction_summarizer_latency_ms"] += int(payload.get("summarizer_latency_ms", 0) or 0)
            if decision_source == "system1_skip":
                metrics["compaction_system1_skipped_probes"] += 1
                metrics["compaction_skipped_probes"] += 1
            elif should_compact is False and decision_source:
                metrics["compaction_skipped_probes"] += 1

    metrics["compaction_total_latency_ms"] = (
        metrics["compaction_gate_latency_ms"] + metrics["compaction_summarizer_latency_ms"]
    )
    return metrics


def extract_task_knowledge_metrics(traj: dict) -> dict:
    metrics = {
        "discover_skills_calls": 0,
        "load_skill_calls": 0,
        "discover_memories_calls": 0,
        "load_memory_calls": 0,
        "propose_skill_calls": 0,
        "propose_memory_calls": 0,
        "active_skills_count": 0,
        "active_memories_count": 0,
    }
    if not isinstance(traj, dict):
        return metrics

    for s in traj.get("steps", []) or []:
        if not isinstance(s, dict):
            continue
        tool_name = str(s.get("tool_name") or "").strip()
        if tool_name == "discover_skills":
            metrics["discover_skills_calls"] += 1
        elif tool_name == "load_skill":
            metrics["load_skill_calls"] += 1
        elif tool_name == "discover_memories":
            metrics["discover_memories_calls"] += 1
        elif tool_name == "load_memory":
            metrics["load_memory_calls"] += 1
        elif tool_name == "propose_skill":
            metrics["propose_skill_calls"] += 1
        elif tool_name == "propose_memory":
            metrics["propose_memory_calls"] += 1

    inner = traj.get("trajectory") or {}
    payload = inner.get("payload") if isinstance(inner, dict) else {}
    if isinstance(payload, dict):
        active_skills = payload.get("active_skills") or []
        active_memories = payload.get("active_memories") or []
        if isinstance(active_skills, list):
            metrics["active_skills_count"] = len(set(str(x) for x in active_skills if x))
        if isinstance(active_memories, list):
            metrics["active_memories_count"] = len(set(str(x) for x in active_memories if x))
    return metrics


def extract_task_token_usage(traj: dict) -> dict:
    """Aggregate per-turn token usage strictly from llm_response events (never summing partial telemetry)."""
    events = traj.get("events") if isinstance(traj, dict) else None
    if not isinstance(events, list):
        return {
            "llm_response_events": 0,
            "events_with_usage": 0,
            "complete": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
    llm_events = [ev for ev in events if isinstance(ev, dict) and ev.get("event_type") == "llm_response"]
    if not llm_events:
        return {
            "llm_response_events": 0,
            "events_with_usage": 0,
            "complete": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }

    def _valid_tok(val):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        if not math.isfinite(float(val)) or float(val) < 0.0:
            return None
        return int(round(val))

    pt_sum = 0
    ct_sum = 0
    tt_sum = 0
    pt_complete = True
    ct_complete = True
    tt_complete = True
    events_with_usage = 0
    for ev in llm_events:
        pl = ev.get("payload")
        if not isinstance(pl, dict):
            pt_complete = False
            ct_complete = False
            tt_complete = False
            continue
        usage = pl.get("usage") if isinstance(pl.get("usage"), dict) else {}
        pt = _valid_tok(pl.get("prompt_tokens"))
        if pt is None:
            pt = _valid_tok(usage.get("prompt_tokens"))
        ct = _valid_tok(pl.get("completion_tokens"))
        if ct is None:
            ct = _valid_tok(usage.get("completion_tokens"))
        tt = _valid_tok(pl.get("total_tokens"))
        if tt is None:
            tt = _valid_tok(usage.get("total_tokens"))
        if pt is not None:
            events_with_usage += 1
            pt_sum += pt
        else:
            pt_complete = False
        if ct is not None:
            ct_sum += ct
        else:
            ct_complete = False
        if tt is not None:
            tt_sum += tt
        else:
            tt_complete = False

    return {
        "llm_response_events": len(llm_events),
        "events_with_usage": events_with_usage,
        "complete": pt_complete,
        "prompt_tokens": pt_sum if pt_complete else None,
        "completion_tokens": ct_sum if (pt_complete and ct_complete) else None,
        "total_tokens": tt_sum if (pt_complete and tt_complete) else None,
    }


def extract_task_routing_metrics(
    traj: dict,
    requested_tier: Optional[str] = None,
    adapter_id: Optional[str] = None,
    local_gatekeeper: bool = False,
) -> dict:
    req_tier = str(requested_tier or "").strip().lower() or None
    cfg_adapter = str(adapter_id or "").strip() or None
    effective_tiers = []
    effective_models = []
    adapter_ids = []
    route_event_count = 0
    verified_tier1_actor_dispatches = 0
    ambiguous_dispatch = False
    tier2_dispatched = False
    escalation_blocked = False
    escalation_count = 0

    def _append_unique(lst: list, val):
        s = str(val or "").strip()
        if s and s not in lst:
            lst.append(s)

    if isinstance(traj, dict):
        route_events = []
        for ev in traj.get("events", []) or []:
            if not isinstance(ev, dict):
                continue
            if ev.get("event_type") != "model_route":
                continue
            payload = ev.get("payload")
            if not isinstance(payload, dict):
                ambiguous_dispatch = True
                continue
            route_events.append((ev, payload))

        route_events.sort(key=lambda pair: (
            int(pair[1].get("dispatch_seq") or 0),
            int(pair[0].get("generation") or 0),
            str(pair[0].get("created_at") or ""),
        ))
        route_event_count = len(route_events)

        for _, payload in route_events:
            sel_tier = str(payload.get("selected_tier") or "").strip().lower()
            tgt_tier = str(payload.get("target_tier") or "").strip().lower()
            outcome = str(payload.get("outcome") or "").strip().lower()
            phase = str(payload.get("phase") or "").strip().lower()
            model_name = str(payload.get("model") or "").strip()
            try:
                dispatch_seq = int(payload.get("dispatch_seq") or 0)
            except (TypeError, ValueError):
                dispatch_seq = 0
            _append_unique(effective_tiers, sel_tier)
            _append_unique(effective_models, model_name)
            _append_unique(adapter_ids, payload.get("adapter_id"))
            if sel_tier == "tier2" or (tgt_tier == "tier2" and outcome not in BLOCKED_ROUTE_OUTCOMES):
                tier2_dispatched = True
            elif tgt_tier == "tier2" and outcome in BLOCKED_ROUTE_OUTCOMES:
                escalation_blocked = True
            if sel_tier not in ("", "tier1", "tier2") or tgt_tier not in ("", "tier1", "tier2"):
                ambiguous_dispatch = True
            elif sel_tier == "" and outcome not in BLOCKED_ROUTE_OUTCOMES:
                ambiguous_dispatch = True
            if (
                phase != "compaction"
                and dispatch_seq > 0
                and sel_tier == "tier1"
                and outcome in DISPATCHED_ROUTE_OUTCOMES
                and model_name
            ):
                verified_tier1_actor_dispatches += 1

        inner = traj.get("trajectory") or {}
        t_payload = inner.get("payload") if isinstance(inner, dict) else {}
        if isinstance(t_payload, dict):
            if str(t_payload.get("initial_tier") or "").strip().lower() == "tier2":
                tier2_dispatched = True
            if str(t_payload.get("final_tier") or "").strip().lower() == "tier2":
                tier2_dispatched = True
            if t_payload.get("escalation_blocked"):
                escalation_blocked = True
            escalation_count = max(escalation_count, int(t_payload.get("escalation_count") or 0))
            _append_unique(effective_models, t_payload.get("final_model"))
            _append_unique(adapter_ids, t_payload.get("final_adapter_id"))
            for hist in t_payload.get("routing_history") or []:
                if not isinstance(hist, dict):
                    ambiguous_dispatch = True
                    continue
                h_sel = str(hist.get("selected_tier") or "").strip().lower()
                h_tgt = str(hist.get("target_tier") or "").strip().lower()
                h_out = str(hist.get("outcome") or "").strip().lower()
                _append_unique(effective_tiers, h_sel)
                _append_unique(effective_models, hist.get("model"))
                _append_unique(adapter_ids, hist.get("adapter_id"))
                if h_sel == "tier2" or (h_tgt == "tier2" and h_out not in BLOCKED_ROUTE_OUTCOMES):
                    tier2_dispatched = True
                elif h_tgt == "tier2" and h_out in BLOCKED_ROUTE_OUTCOMES:
                    escalation_blocked = True
                if h_sel not in ("", "tier1", "tier2") or h_tgt not in ("", "tier1", "tier2"):
                    ambiguous_dispatch = True
                elif h_sel == "" and h_out not in BLOCKED_ROUTE_OUTCOMES:
                    ambiguous_dispatch = True

        run_row = traj.get("run") or {}
        if isinstance(run_row, dict):
            escalation_count = max(escalation_count, int(run_row.get("escalation_count") or 0))
            if not req_tier and run_row.get("requested_tier"):
                req_tier = str(run_row.get("requested_tier")).strip().lower() or None

    telemetry_verified = verified_tier1_actor_dispatches > 0 and not ambiguous_dispatch
    gatekeeper_violation = None
    if local_gatekeeper or req_tier == "tier1":
        if tier2_dispatched:
            gatekeeper_violation = "tier2_contamination"
        elif ambiguous_dispatch:
            gatekeeper_violation = "ambiguous_route_telemetry"
        elif not telemetry_verified:
            gatekeeper_violation = "missing_route_telemetry"

    return {
        "requested_tier": req_tier,
        "effective_tiers": effective_tiers,
        "effective_models": effective_models,
        "adapter_id": adapter_ids[0] if adapter_ids else cfg_adapter,
        "adapter_ids": adapter_ids,
        "route_event_count": route_event_count,
        "tier2_dispatched": tier2_dispatched,
        "escalation_blocked": escalation_blocked,
        "escalation_count": escalation_count,
        "telemetry_verified": telemetry_verified,
        "gatekeeper_violation": gatekeeper_violation,
    }


def summarize_batch_metrics(
    results: list,
    requested_tier: Optional[str] = None,
    local_gatekeeper: bool = False,
) -> dict:
    per_benchmark = {}
    s1_totals = extract_task_system1_metrics({})
    know_totals = {
        "discover_skills_calls": 0,
        "load_skill_calls": 0,
        "discover_memories_calls": 0,
        "load_memory_calls": 0,
        "propose_skill_calls": 0,
        "propose_memory_calls": 0,
        "tasks_discovering_skills": 0,
        "tasks_loading_skills": 0,
        "tasks_discovering_memories": 0,
        "tasks_loading_memories": 0,
    }
    routing_totals = {
        "tasks_with_route_telemetry": 0,
        "tasks_missing_route_telemetry": 0,
        "route_event_count": 0,
        "tier2_dispatched_tasks": 0,
        "escalation_blocked_tasks": 0,
        "effective_tiers": [],
        "effective_models": [],
        "gatekeeper_violations": [],
    }

    for r in results:
        bmark = r.get("benchmark") or "unknown"
        bucket = per_benchmark.setdefault(bmark, {
            "total": 0,
            "graded": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "swe_patched": 0,
            "swe_resolved": 0,
        })
        bucket["total"] += 1
        if r.get("grading_status") == "graded":
            bucket["graded"] += 1
            if r.get("benchmark_reward") == 1.0:
                bucket["passed"] += 1
        if bmark == "swe-bench-lite":
            if r.get("patch_generated"):
                bucket["swe_patched"] += 1
            if r.get("resolved"):
                bucket["swe_resolved"] += 1

        task_s1 = r.get("system1_metrics")
        if not isinstance(task_s1, dict):
            task_s1 = extract_task_system1_metrics(r.get("trajectory", {}))
        for k in s1_totals:
            s1_totals[k] += int(task_s1.get(k, 0) or 0)

        task_know = r.get("knowledge_metrics")
        if not isinstance(task_know, dict):
            task_know = extract_task_knowledge_metrics(r.get("trajectory", {}))
        for k in ("discover_skills_calls", "load_skill_calls", "discover_memories_calls", "load_memory_calls", "propose_skill_calls", "propose_memory_calls"):
            know_totals[k] += int(task_know.get(k, 0) or 0)
        if int(task_know.get("discover_skills_calls", 0) or 0) > 0:
            know_totals["tasks_discovering_skills"] += 1
        if int(task_know.get("load_skill_calls", 0) or 0) > 0 or int(task_know.get("active_skills_count", 0) or 0) > 0:
            know_totals["tasks_loading_skills"] += 1
        if int(task_know.get("discover_memories_calls", 0) or 0) > 0:
            know_totals["tasks_discovering_memories"] += 1
        if int(task_know.get("load_memory_calls", 0) or 0) > 0 or int(task_know.get("active_memories_count", 0) or 0) > 0:
            know_totals["tasks_loading_memories"] += 1

        enforce_gk = local_gatekeeper or str(requested_tier or "").strip().lower() == "tier1"
        if enforce_gk or not isinstance(r.get("routing_metrics"), dict):
            cached_adapter = r["routing_metrics"].get("adapter_id") if isinstance(r.get("routing_metrics"), dict) else None
            task_route = extract_task_routing_metrics(
                r.get("trajectory"),
                requested_tier=requested_tier,
                adapter_id=cached_adapter,
                local_gatekeeper=local_gatekeeper,
            )
        else:
            task_route = r["routing_metrics"]
        if task_route.get("telemetry_verified"):
            routing_totals["tasks_with_route_telemetry"] += 1
        else:
            routing_totals["tasks_missing_route_telemetry"] += 1
        routing_totals["route_event_count"] += int(task_route.get("route_event_count", 0) or 0)
        if task_route.get("tier2_dispatched"):
            routing_totals["tier2_dispatched_tasks"] += 1
        if task_route.get("escalation_blocked"):
            routing_totals["escalation_blocked_tasks"] += 1
        for t in task_route.get("effective_tiers") or []:
            if t not in routing_totals["effective_tiers"]:
                routing_totals["effective_tiers"].append(t)
        for m in task_route.get("effective_models") or []:
            if m not in routing_totals["effective_models"]:
                routing_totals["effective_models"].append(m)
        violation = task_route.get("gatekeeper_violation")
        if violation:
            routing_totals["gatekeeper_violations"].append({
                "task_id": r.get("task_id"),
                "violation": violation,
            })

    for bucket in per_benchmark.values():
        denom = bucket["graded"] or bucket["total"]
        bucket["pass_rate"] = (bucket["passed"] / denom) if denom else 0.0

    return {
        "per_benchmark": per_benchmark,
        "system1_metrics": s1_totals,
        "knowledge_metrics": know_totals,
        "routing_metrics": routing_totals,
    }

def resolve_swe_repo(task: dict) -> Path:
    repo = task.get("repo", "django/django")
    repo_slug = repo.split("/")[-1]
    candidates = [
        REPOS_DIR / f"{repo_slug}.git",
        REPO_ROOT / "scratch" / "eval_harness" / "repos" / f"{repo_slug}.git",
        REPOS_DIR / f"{repo.replace('/', '__')}.git",
        REPO_ROOT / "scratch" / "eval_harness" / "repos" / f"{repo.replace('/', '__')}.git",
    ]
    for c in candidates:
        if c.exists():
            return c

    target_dir = REPO_ROOT / "scratch" / "eval_harness" / "repos" / f"{repo_slug}.git"
    print(f"[-] Cloned bare mirror of {repo} not found. Cloning to {target_dir}...")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--bare", f"https://github.com/{repo}.git", str(target_dir)],
        check=True
    )
    return target_dir

def run_single_task(task: dict, max_iterations: int = 500, timeout_sec: int = 900, batch_dir: Path = None,
                    model: str = None, base_url: str = None, api_key: str = None,
                    system1_cfg: dict = None, first_byte_timeout: str = "5m",
                    request_timeout: str = "10m", sandbox_max_lifetime: str = "2h",
                    compaction_probe_timeout: str = "5m", retry_on_timeout: bool = True,
                    compaction_pressure_only: bool = True, shared_data_dir: Path = None,
                    seed_data_dir: Path = None, inject_grade_feedback_flag: bool = False,
                    embedding_model: str = None, swe_sandbox_image: str = None,
                    compaction_min_iterations: int = 10,
                    reasoning_budget_tokens: Optional[int] = None,
                    tier: Optional[str] = None,
                    adapter_id: Optional[str] = None,
                    teacher_cfg: Optional[dict] = None,
                    router_cfg: Optional[dict] = None,
                    local_gatekeeper: bool = False,
                    eval_skill_version: Optional[str] = None,
                    eval_skill_hash: Optional[str] = None,
                    forbid_skill_ids: Optional[list[str]] = None,
                    replicate_id: Optional[int] = None,
                    max_tokens: Optional[int] = None) -> dict:
    if shared_data_dir is not None and seed_data_dir is not None:
        raise ValueError("shared_data_dir and seed_data_dir are mutually exclusive")
    eval_skill_version, eval_skill_hash, norm_forbid_skills = validate_skill_eval_args(
        eval_skill_version,
        eval_skill_hash,
        forbid_skill_ids,
        has_data_dir=(shared_data_dir is not None or seed_data_dir is not None),
    )
    if batch_dir is None:
        batch_dir = ROLLOUTS_DIR
    batch_dir.mkdir(parents=True, exist_ok=True)

    task_id = task["task_id"]
    bmark = task.get("benchmark")
    print(f"\n========================================================")
    print(f"[*] Running task: {task_id} ({bmark})")
    print(f"    Instruction: {task['instruction'][:100]}...")
    
    run_id = f"eval_{task_id}_{int(time.time())}"
    run_root = Path(f"/tmp/bob-eval-runs/{run_id}")
    workspace = run_root / "workspace"
    host_dir = run_root / "host"
    if shared_data_dir is not None:
        data_dir = Path(shared_data_dir).resolve()
    else:
        data_dir = host_dir / "data"
    
    workspace.mkdir(parents=True, exist_ok=True)
    host_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    if seed_data_dir is not None:
        seed_data_dir_from_snapshot(Path(seed_data_dir), data_dir)

    db_path = data_dir / "dm_cli.db"
    if norm_forbid_skills:
        assert_db_forbids_skills(db_path, norm_forbid_skills)
    pre_run_ids, pre_traj_ids = list_db_run_and_traj_ids(db_path)

    cfg_file = host_dir / "config.yaml"
    exa_key = resolve_exa_key()
    tavily_key = resolve_tavily_key()
    parallel_key = resolve_parallel_key()
    resolved_model, resolved_base_url, resolved_api_key = resolve_llm_config(model, base_url, api_key)
    resolved_s1 = system1_cfg if system1_cfg is not None else resolve_system1_config()
    cfg_content = build_config_yaml(
        resolved_api_key=resolved_api_key,
        resolved_base_url=resolved_base_url,
        resolved_model=resolved_model,
        tavily_key=tavily_key,
        exa_key=exa_key,
        parallel_key=parallel_key,
        data_dir=data_dir,
        max_iterations=max_iterations,
        system1_cfg=resolved_s1,
        first_byte_timeout=first_byte_timeout,
        request_timeout=request_timeout,
        sandbox_max_lifetime=sandbox_max_lifetime,
        compaction_probe_timeout=compaction_probe_timeout,
        retry_on_timeout=retry_on_timeout,
        compaction_pressure_only=compaction_pressure_only,
        compaction_min_iterations=compaction_min_iterations,
        embedding_model=embedding_model,
        swe_sandbox_image=swe_sandbox_image if bmark == "swe-bench-lite" else None,
        docker_socket=resolve_docker_socket() if (bmark == "swe-bench-lite" and swe_sandbox_image) else None,
        reasoning_budget_tokens=reasoning_budget_tokens,
        max_tokens=max_tokens,
        adapter_id=adapter_id,
        teacher_cfg=teacher_cfg,
        router_cfg=router_cfg,
    )
    cfg_file.write_text(cfg_content)
    cfg_file.chmod(0o600)
    
    instruction = task["instruction"]
    base_sha = "HEAD"
    oracle_info = None
    initial_snapshot = None
    
    try:
        # A. CTF Provisioning
        if bmark == "intercode-ctf":
            idx = int(task_id.split("_")[-1])
            src_assets = CTF_ASSETS_DIR / str(idx)
            if src_assets.exists():
                for item in src_assets.iterdir():
                    if item.name == ".placeholder":
                        continue
                    dst = workspace / item.name
                    if item.is_file():
                        shutil.copy2(item, dst)
                        if dst.suffix in (".sh", ".py") or dst.name == "static":
                            dst.chmod(dst.stat().st_mode | 0o755)
                    elif item.is_dir():
                        shutil.copytree(item, dst, dirs_exist_ok=True)
            instruction = f"{task['instruction']}\n\nExamine the challenge files in this directory and solve the challenge. Print the final flag (e.g. picoCTF{{...}}) clearly in your response."
            
        # B. SWE Provisioning (Worktree -> Standalone local repo)
        elif bmark == "swe-bench-lite":
            repo_dir = resolve_swe_repo(task)
            subprocess.run(
                ["git", f"--git-dir={repo_dir}", "worktree", "add", str(workspace), task["base_commit"]],
                check=True, capture_output=True
            )
            (workspace / ".git").unlink(missing_ok=True)
            subprocess.run(["git", "-C", str(workspace), "init"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(workspace), "config", "user.name", "eval"], check=True)
            subprocess.run(["git", "-C", str(workspace), "config", "user.email", "eval@example.com"], check=True)
            subprocess.run(["git", "-C", str(workspace), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(workspace), "commit", "-m", "base_commit", "--no-gpg-sign"], check=True, capture_output=True)
            base_sha = subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True).strip()
            
            instruction = f"In this repository, fix the following issue:\n\n{task['instruction']}\n\nMake the necessary code changes in-place in the repository and ensure git diff shows your patch."
            
        # C. InterCode-Bash Provisioning
        elif bmark == "intercode-bash":
            fs_id = "test"
            if "fs1" in task_id:
                fs_id = "fs_1"
                if "/workspace/testbed" not in instruction:
                    instruction = re.sub(r'/testbed\b', '/workspace/testbed', instruction)
            elif "fs2" in task_id:
                fs_id = "fs_2"
                if "/workspace/system" not in instruction:
                    instruction = re.sub(r'/system\b', '/workspace/system', instruction)
            elif "fs3" in task_id:
                fs_id = "fs_3"
                if "/workspace/backup" not in instruction:
                    instruction = re.sub(r'/backup\b', '/workspace/backup', instruction)
            elif "test" in task_id:
                fs_id = "test"
                if "/workspace/testbed" not in instruction:
                    instruction = re.sub(r'/testbed\b', '/workspace/testbed', instruction)
                    
            setup_ok, setup_err = setup_bash_fixtures(workspace, fs_id)
            if not setup_ok:
                print(f"    [!] Fixture setup error: {setup_err}")
                return {
                    "task_id": task_id,
                    "benchmark": bmark,
                    "instruction": task["instruction"],
                    "exit_code": -1,
                    "duration_seconds": 0.0,
                    "benchmark_reward": 0.0,
                    "eval_details": f"Infrastructure error: {setup_err}",
                    "grading_status": "infrastructure_error",
                    "stdout": "",
                    "stderr": setup_err,
                    "trajectory": {}
                }
            # Snapshot Bob's initial workspace state
            initial_snapshot = snapshot_dir_state(workspace)
            # Run oracle in isolated oracle environment
            oracle_info = run_bash_oracle(task, run_root, fs_id)
            
        start_time = time.time()
        net_mode = "full" if bmark in ("frames", "hotpot-qa") else "none"
        cmd = [
            str(BOB_BIN),
            "--config", str(cfg_file),
            "-p", instruction,
            "--mount", f"{workspace}:rw",
            "--net", net_mode,
            "--max-iterations", str(max_iterations),
            "--timeout", f"{timeout_sec}s",
            "-q"
        ]
        if tier:
            cmd.extend(["--tier", str(tier).strip().lower()])
        if eval_skill_version:
            cmd.extend(["--eval-skill-version", eval_skill_version])
            if eval_skill_hash:
                cmd.extend(["--eval-skill-hash", eval_skill_hash])
        
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid
        )
        
        outer_timeout = timeout_sec + 30
        try:
            stdout_output, stderr_output = proc.communicate(timeout=outer_timeout)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            print(f"    [!] Watchdog expired after {outer_timeout}s. Terminating process group...")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                stdout_output, stderr_output = proc.communicate(timeout=5)
            except Exception:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                stdout_output, stderr_output = proc.communicate()
            exit_code = -9
            
        duration = time.time() - start_time
        print(f"    Finished in {duration:.1f}s (Exit code: {exit_code})")
        
        grade_res = grade_task(task, workspace, stdout_output, base_sha=base_sha, oracle_info=oracle_info, initial_snapshot=initial_snapshot)
        print(f"    Outcome: {grade_res['eval_details']}")
        
        if "patch" in grade_res and grade_res["patch"]:
            patch_file = batch_dir / f"{task_id}.patch"
            patch_file.write_text(grade_res["patch"])
            print(f"    Saved candidate patch to {patch_file}")
            
        db_path = data_dir / "dm_cli.db"
        feedback_traj_id = None
        if inject_grade_feedback_flag:
            try:
                feedback_traj_id = inject_grade_feedback(db_path, task, grade_res, exclude_traj_ids=pre_traj_ids)
                if feedback_traj_id:
                    print(f"    Injected grade feedback into trajectory {feedback_traj_id}")
            except Exception as e:
                print(f"    [!] Grade feedback injection error: {e}")

        traj = {}
        if db_path.exists():
            try:
                traj = extract_trajectory_from_db(db_path, exclude_run_ids=pre_run_ids)
            except Exception as e:
                print(f"    [!] Trajectory extraction error: {e}")
                
            backup_ok = backup_sqlite_db(db_path, batch_dir / f"{task_id}.db")
            if not backup_ok:
                print(f"    [!] Database backup failed for task {task_id}")
            
        result = {
            "task_id": task_id,
            "benchmark": bmark,
            "instruction": task["instruction"],
            "exit_code": exit_code,
            "duration_seconds": duration,
            "benchmark_reward": grade_res.get("benchmark_reward"),
            "eval_details": grade_res.get("eval_details"),
            "patch_generated": grade_res.get("patch_generated"),
            "grading_status": grade_res.get("grading_status", "graded"),
            "resolved": grade_res.get("resolved"),
            "system1_metrics": extract_task_system1_metrics(traj),
            "knowledge_metrics": extract_task_knowledge_metrics(traj),
            "skill_exposure": extract_skill_exposure(traj, norm_forbid_skills),
            "eval_skill_version": eval_skill_version,
            "eval_skill_hash": eval_skill_hash,
            "forbid_skill_ids": norm_forbid_skills,
            "state_reset": shared_data_dir is None,
            "replicate_id": replicate_id,
            "routing_metrics": extract_task_routing_metrics(
                traj,
                requested_tier=tier,
                adapter_id=adapter_id,
                local_gatekeeper=local_gatekeeper,
            ),
            "usage": extract_task_token_usage(traj),
            "grade_feedback_trajectory_id": feedback_traj_id,
            "stdout": stdout_output,
            "stderr": stderr_output,
            "run_config": build_run_config_signature(
                resolved_model,
                effective_reasoning_budget_tokens(resolved_model, reasoning_budget_tokens),
                compaction_pressure_only,
                compaction_min_iterations,
                requested_tier=tier,
                adapter_id=adapter_id,
                router_mode=(router_cfg or {}).get("mode"),
                teacher_origin=(teacher_cfg or {}).get("base_url"),
                teacher_model=(teacher_cfg or {}).get("model"),
                max_tokens=max_tokens,
            ),
            "trajectory": traj
        }
        
        out_file = batch_dir / f"{task_id}.json"
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"    Saved rollout to {out_file}")
        return result
        
    finally:
        if bmark == "swe-bench-lite":
            try:
                repo_dir = resolve_swe_repo(task)
                if repo_dir.exists():
                    subprocess.run(["git", f"--git-dir={repo_dir}", "worktree", "remove", "--force", str(workspace)], check=False, capture_output=True)
                    subprocess.run(["git", f"--git-dir={repo_dir}", "worktree", "prune"], check=False, capture_output=True)
            except Exception:
                pass
        shutil.rmtree(run_root, ignore_errors=True)

def _extract_cli_value(argv: list, flag: str, default=None):
    prefix = f"{flag}="
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return default


def _extract_cli_value_strict(argv: list, flag: str, default=None):
    prefix = f"{flag}="
    for i, arg in enumerate(argv):
        if arg == flag:
            if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
                raise ValueError(f"{flag} requires a value")
            return argv[i + 1]
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return default


def _extract_cli_bool(argv: list, flag: str, default=None):
    prefix = f"{flag}="
    for i, arg in enumerate(argv):
        if arg == flag:
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                return argv[i + 1]
            return "true"
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return default


def main():
    if len(sys.argv) < 2:
        print(
            "Usage: runner.py <manifest.json> [--limit N] [--timeout SEC] "
            "[--max-iterations N] [--shared-data-dir DIR] [--seed-data-dir DIR] "
            "[--inject-grade-feedback [BOOL]] [--exclude-quarantined [BOOL]] "
            "[--embedding-model NAME] [--system1-url URL] [--system1-model NAME] "
            "[--system1-loop-guard-mode MODE] [--system1-fallback-on-error BOOL] "
            "[--compaction-probe-timeout DURATION] [--retry-on-timeout BOOL] "
            "[--compaction-pressure-only [BOOL]] [--compaction-min-iterations N] [--swe-sandbox-image IMAGE] "
            "[--tier auto|tier1|tier2] [--adapter-id ID] [--teacher-base-url URL] "
            "[--teacher-api-key KEY] [--teacher-model NAME] [--router-mode off|explicit|auto] "
            "[--router-allow-private [BOOL]] [--local-gatekeeper]"
        )
        sys.exit(1)
        
    manifest_file = Path(sys.argv[1])
    if not manifest_file.exists():
        print(f"Manifest not found: {manifest_file}")
        sys.exit(1)
        
    with open(manifest_file) as f:
        manifest = json.load(f)
        
    tasks = manifest.get("tasks", []) if isinstance(manifest, dict) else manifest

    split = _extract_cli_value(sys.argv, "--split")
    if split is None:
        if "train" in manifest_file.parts:
            split = "train"
        elif "heldout" in manifest_file.parts:
            split = "heldout"

    shared_data_dir_val = _extract_cli_value(sys.argv, "--shared-data-dir")
    seed_data_dir_val = _extract_cli_value(sys.argv, "--seed-data-dir")
    if shared_data_dir_val and seed_data_dir_val:
        print("Error: --shared-data-dir and --seed-data-dir are mutually exclusive")
        sys.exit(2)
    shared_data_dir = Path(shared_data_dir_val).resolve() if shared_data_dir_val else None
    seed_data_dir = Path(seed_data_dir_val).resolve() if seed_data_dir_val else None
    if seed_data_dir is not None and not seed_data_dir.is_dir():
        print(f"Error: --seed-data-dir not found: {seed_data_dir}")
        sys.exit(2)

    inject_feedback_raw = _extract_cli_bool(sys.argv, "--inject-grade-feedback")
    inject_grade_feedback_flag = parse_bool_flag(inject_feedback_raw, default=(shared_data_dir is not None))

    exclude_quarantined_raw = _extract_cli_bool(sys.argv, "--exclude-quarantined")
    exclude_quarantined = parse_bool_flag(
        exclude_quarantined_raw,
        default=(shared_data_dir is not None or split == "train"),
    )
    if exclude_quarantined:
        filtered_tasks = []
        skipped_ids = []
        for t in tasks:
            tid = str(t.get("task_id") or "").strip()
            if tid in QUARANTINED_TASK_IDS:
                skipped_ids.append(tid)
                continue
            filtered_tasks.append(t)
        if skipped_ids:
            print(f"[+] Excluded {len(skipped_ids)} quarantined task(s): {', '.join(skipped_ids)}")
        tasks = filtered_tasks
    
    try:
        benchmark_filter_val = _extract_cli_value_strict(sys.argv, "--benchmark")
        if benchmark_filter_val is not None:
            tasks = filter_tasks_by_benchmark(tasks, benchmark_filter_val)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(2)

    limit_val = _extract_cli_value(sys.argv, "--limit")
    if limit_val is not None:
        tasks = tasks[:int(limit_val)]
        
    timeout_sec = int(_extract_cli_value(sys.argv, "--timeout", 900))
    max_iter_val = _extract_cli_value(sys.argv, "--max-iterations")
    if max_iter_val is None:
        max_iter_val = _extract_cli_value(sys.argv, "-m", 30)
    max_iterations = int(max_iter_val)

    model = _extract_cli_value(sys.argv, "--model")
    base_url = _extract_cli_value(sys.argv, "--base-url")
    api_key = _extract_cli_value(sys.argv, "--api-key")
    embedding_model = _extract_cli_value(sys.argv, "--embedding-model")
    swe_sandbox_image = (_extract_cli_value(sys.argv, "--swe-sandbox-image") or "").strip()
    first_byte_timeout = _extract_cli_value(sys.argv, "--first-byte-timeout", "5m")
    request_timeout = _extract_cli_value(sys.argv, "--request-timeout", "10m")
    sandbox_max_lifetime = _extract_cli_value(
        sys.argv,
        "--sandbox-max-lifetime",
        "4h" if timeout_sec > 3600 else "2h",
    )
    compaction_probe_timeout = _extract_cli_value(sys.argv, "--compaction-probe-timeout", "5m")
    retry_on_timeout = parse_bool_flag(_extract_cli_bool(sys.argv, "--retry-on-timeout"), default=True)
    compaction_pressure_only = parse_bool_flag(
        _extract_cli_bool(sys.argv, "--compaction-pressure-only"), default=True,
    )

    try:
        compaction_min_iterations = int(_extract_cli_value(sys.argv, "--compaction-min-iterations", 10))
        if compaction_min_iterations < 1:
            raise ValueError
    except ValueError:
        print("Error: --compaction-min-iterations must be a positive integer")
        sys.exit(2)

    try:
        raw_rb = _extract_cli_value_strict(sys.argv, "--reasoning-budget-tokens")
        if raw_rb is not None:
            reasoning_budget_tokens: Optional[int] = int(raw_rb)
            if reasoning_budget_tokens < 0:
                raise ValueError
        else:
            reasoning_budget_tokens = None
    except ValueError:
        print("Error: --reasoning-budget-tokens must be a non-negative integer")
        sys.exit(2)

    try:
        raw_cap = _extract_cli_value_strict(sys.argv, "--max-tokens")
        max_tokens = int(raw_cap) if raw_cap is not None else None
        if max_tokens is not None and max_tokens < 0:
            raise ValueError
    except ValueError:
        print("Error: --max-tokens must be a non-negative integer")
        sys.exit(2)

    try:
        raw_rep = _extract_cli_value_strict(sys.argv, "--replicate-id")
        replicate_id: Optional[int] = int(raw_rep) if raw_rep is not None else None
    except ValueError:
        print("Error: --replicate-id must be an integer")
        sys.exit(2)

    local_gatekeeper = "--local-gatekeeper" in sys.argv
    eval_skill_version_raw = _extract_cli_value(sys.argv, "--eval-skill-version")
    eval_skill_hash_raw = _extract_cli_value(sys.argv, "--eval-skill-hash")
    forbid_skill_ids_raw = _extract_cli_values_multi(sys.argv, "--forbid-skill-id")
    try:
        eval_skill_version, eval_skill_hash, forbid_skill_ids = validate_skill_eval_args(
            eval_skill_version_raw,
            eval_skill_hash_raw,
            forbid_skill_ids_raw,
            has_data_dir=(shared_data_dir is not None or seed_data_dir is not None),
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(2)
    try:
        routing_cfg = resolve_teacher_router_config(
            teacher_base_url=_extract_cli_value_strict(sys.argv, "--teacher-base-url"),
            teacher_api_key=_extract_cli_value_strict(sys.argv, "--teacher-api-key"),
            teacher_model=_extract_cli_value_strict(sys.argv, "--teacher-model"),
            router_mode=_extract_cli_value_strict(sys.argv, "--router-mode"),
            router_allow_private=_extract_cli_bool(sys.argv, "--router-allow-private"),
            requested_tier=_extract_cli_value_strict(sys.argv, "--tier"),
            local_gatekeeper=local_gatekeeper,
        )
        adapter_id = (_extract_cli_value_strict(sys.argv, "--adapter-id") or "").strip() or None
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(2)
    requested_tier = routing_cfg["requested_tier"]
    teacher_cfg = routing_cfg["teacher_cfg"]
    router_cfg = routing_cfg["router_cfg"]

    system1_url = _extract_cli_value(sys.argv, "--system1-url")
    system1_model = _extract_cli_value(sys.argv, "--system1-model")
    system1_loop_guard_mode = _extract_cli_value(sys.argv, "--system1-loop-guard-mode")
    system1_loop_guard_stall_threshold = _extract_cli_value(sys.argv, "--system1-loop-guard-stall-threshold")
    system1_fallback_on_error = _extract_cli_bool(sys.argv, "--system1-fallback-on-error")
    system1_timeout = _extract_cli_value(sys.argv, "--system1-timeout")
    system1_cfg = resolve_system1_config(
        system1_url=system1_url,
        system1_model=system1_model,
        system1_loop_guard_mode=system1_loop_guard_mode,
        system1_loop_guard_stall_threshold=system1_loop_guard_stall_threshold,
        system1_fallback_on_error=system1_fallback_on_error,
        system1_timeout=system1_timeout,
    )

    batch_timestamp = int(time.time())
    output_dir_val = _extract_cli_value(sys.argv, "--output-dir")
    if output_dir_val:
        batch_dir = Path(output_dir_val)
    elif split:
        batch_dir = RESULTS_DIR / split / f"batch_{manifest_file.stem}_{batch_timestamp}"
    else:
        batch_dir = RESULTS_DIR / f"batch_{manifest_file.stem}_{batch_timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        resolved_model, resolved_base_url, _ = resolve_llm_config(model, base_url, api_key)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(2)
    eff_reasoning_budget = effective_reasoning_budget_tokens(resolved_model, reasoning_budget_tokens)
    rb_suffix = " (default)" if reasoning_budget_tokens is None else ""
    print(f"[+] Loaded {len(tasks)} tasks from {manifest_file} (Timeout: {timeout_sec}s, Max iterations: {max_iterations})")
    print(f"[+] Model: {resolved_model} (Origin: {normalize_origin(resolved_base_url) or '<invalid-url>'}, reasoning_budget_tokens={eff_reasoning_budget}{rb_suffix})")
    if requested_tier or adapter_id or local_gatekeeper:
        print(
            f"[+] Routing: tier={requested_tier or 'default'}, adapter_id={adapter_id or '(none)'}, "
            f"local_gatekeeper={local_gatekeeper}"
        )
    if shared_data_dir is not None:
        print(f"[+] Shared data_dir: {shared_data_dir} (inject_grade_feedback={inject_grade_feedback_flag})")
    elif seed_data_dir is not None:
        print(f"[+] Seed data_dir: {seed_data_dir} (isolated copy per task)")
    healthz_info = None
    if swe_sandbox_image:
        print(f"[+] Offline SWE actor image: {swe_sandbox_image}")
    if system1_cfg["enabled"]:
        print(
            f"[+] System-1: {system1_cfg['url']} (model={system1_cfg['model']}, "
            f"loop_guard_mode={system1_cfg['loop_guard_mode']}, "
            f"fallback_on_error={system1_cfg['fallback_on_error']})"
        )
        try:
            healthz_info = check_system1_health(system1_cfg["url"])
            print(f"[+] System-1 /healthz OK: {healthz_info}")
        except Exception as e:
            if not system1_cfg["fallback_on_error"]:
                print(f"[!] System-1 /healthz failed with fallback_on_error=false: {e}")
                sys.exit(2)
            print(f"[-] Warning: System-1 /healthz check failed (fallback_on_error=true): {e}")
    print(f"[+] Batch output directory: {batch_dir}")
    
    results = []
    graded_count = 0
    passed_count = 0
    swe_patch_count = 0
    swe_resolved_count = 0
    resume = "--resume" in sys.argv
    allow_legacy_resume = "--allow-legacy-resume" in sys.argv
    run_sig = build_run_config_signature(
        resolved_model,
        eff_reasoning_budget,
        compaction_pressure_only,
        compaction_min_iterations,
        requested_tier=requested_tier,
        adapter_id=adapter_id,
        router_mode=(router_cfg or {}).get("mode"),
        teacher_origin=(teacher_cfg or {}).get("base_url"),
        teacher_model=(teacher_cfg or {}).get("model"),
        max_tokens=max_tokens,
    )
    meta_file = batch_dir / "batch_meta.json"
    batch_verified = False
    if resume:
        try:
            batch_verified = validate_resume_batch_metadata(
                batch_dir, run_sig, allow_legacy_resume=allow_legacy_resume,
            )
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(2)
    meta_file.write_text(json.dumps({**run_sig, "reasoning_budget_tokens_explicit": reasoning_budget_tokens}, indent=2))
    
    for i, t in enumerate(tasks):
        t_id = t.get("task_id") or t.get("instance_id") or f"{t.get('benchmark')}_{i}"
        out_file = batch_dir / f"{t_id}.json"
        if resume and out_file.exists():
            try:
                with open(out_file) as rf:
                    r = json.load(rf)
            except Exception as e:
                print(f"[-] Could not read {out_file}: {e}. Re-running task...")
            else:
                if isinstance(r, dict) and isinstance(r.get("run_config"), dict):
                    try:
                        _compare_run_config(r["run_config"], run_sig, str(out_file), require_all_keys=True)
                    except ValueError as e:
                        print(f"Error: {e}")
                        sys.exit(2)
                elif not batch_verified and not allow_legacy_resume:
                    print(f"Error: Cannot --resume unverifiable legacy rollout {out_file}; pass --allow-legacy-resume to opt in")
                    sys.exit(2)
                if local_gatekeeper or requested_tier == "tier1":
                    r = {
                        **r,
                        "routing_metrics": extract_task_routing_metrics(
                            r.get("trajectory"),
                            requested_tier=requested_tier,
                            adapter_id=adapter_id,
                            local_gatekeeper=local_gatekeeper,
                        ),
                    }
                print(f"\n[{i+1}/{len(tasks)}] Resuming {t_id} (already completed)")
                results.append(r)
                if r.get("grading_status") == "graded":
                    graded_count += 1
                    if r.get("benchmark_reward") == 1.0:
                        passed_count += 1
                if r.get("benchmark") == "swe-bench-lite":
                    if r.get("patch_generated"):
                        swe_patch_count += 1
                    if r.get("resolved"):
                        swe_resolved_count += 1
                continue

        print(f"\n[{i+1}/{len(tasks)}]")
        try:
            task_kwargs = dict(
                max_iterations=max_iterations,
                timeout_sec=timeout_sec,
                batch_dir=batch_dir,
                model=resolved_model,
                base_url=resolved_base_url,
                api_key=api_key,
                system1_cfg=system1_cfg,
                first_byte_timeout=first_byte_timeout,
                request_timeout=request_timeout,
                sandbox_max_lifetime=sandbox_max_lifetime,
                compaction_probe_timeout=compaction_probe_timeout,
                retry_on_timeout=retry_on_timeout,
                compaction_pressure_only=compaction_pressure_only,
                compaction_min_iterations=compaction_min_iterations,
                reasoning_budget_tokens=reasoning_budget_tokens,
                max_tokens=max_tokens,
            )
            if shared_data_dir is not None:
                task_kwargs["shared_data_dir"] = shared_data_dir
            if seed_data_dir is not None:
                task_kwargs["seed_data_dir"] = seed_data_dir
            if inject_grade_feedback_flag:
                task_kwargs["inject_grade_feedback_flag"] = True
            if embedding_model is not None:
                task_kwargs["embedding_model"] = embedding_model
            if swe_sandbox_image:
                task_kwargs["swe_sandbox_image"] = swe_sandbox_image
            if requested_tier:
                task_kwargs["tier"] = requested_tier
            if adapter_id:
                task_kwargs["adapter_id"] = adapter_id
            if teacher_cfg is not None:
                task_kwargs["teacher_cfg"] = teacher_cfg
            if router_cfg is not None:
                task_kwargs["router_cfg"] = router_cfg
            if local_gatekeeper:
                task_kwargs["local_gatekeeper"] = True
            if eval_skill_version:
                task_kwargs["eval_skill_version"] = eval_skill_version
            if eval_skill_hash:
                task_kwargs["eval_skill_hash"] = eval_skill_hash
            if forbid_skill_ids:
                task_kwargs["forbid_skill_ids"] = forbid_skill_ids
            if replicate_id is not None:
                task_kwargs["replicate_id"] = replicate_id
            r = run_single_task(t, **task_kwargs)
        except Exception as e:
            print(f"[-] Task {t_id} failed with unhandled exception: {e}")
            r = {
                "task_id": t_id,
                "benchmark": t.get("benchmark"),
                "status": "error",
                "error": str(e),
                "duration_seconds": 0.0,
                "exit_code": -1,
                "grading_status": "graded",
                "benchmark_reward": 0.0,
                "resolved": False,
                "eval_details": f"Execution error: {e}",
                "routing_metrics": extract_task_routing_metrics(
                    {},
                    requested_tier=requested_tier,
                    adapter_id=adapter_id,
                    local_gatekeeper=local_gatekeeper,
                ),
            }
            with open(out_file, "w") as f:
                json.dump(r, f, indent=2)
        results.append(r)
        
        if r.get("grading_status") == "graded":
            graded_count += 1
            if r.get("benchmark_reward") == 1.0:
                passed_count += 1
        if r.get("benchmark") == "swe-bench-lite":
            if r.get("patch_generated"):
                swe_patch_count += 1
            if r.get("resolved"):
                swe_resolved_count += 1
                
    batch_agg = summarize_batch_metrics(
        results,
        requested_tier=requested_tier,
        local_gatekeeper=local_gatekeeper,
    )
    s1_agg = batch_agg["system1_metrics"]
    know_agg = batch_agg["knowledge_metrics"]
    route_agg = batch_agg["routing_metrics"]
    per_bench = batch_agg["per_benchmark"]

    print(f"\n========================================================")
    print(f"[+] Batch execution complete.")
    if graded_count > 0:
        print(f"    Graded Tasks Passed: {passed_count}/{graded_count} ({passed_count/graded_count*100:.1f}%)")
    for b_name, b_stats in sorted(per_bench.items()):
        print(f"    - {b_name}: {b_stats['passed']}/{b_stats['graded']} ({b_stats['pass_rate']*100:.1f}%)")
    swe_total = len([t for t in tasks if t.get("benchmark") == "swe-bench-lite"])
    if swe_total > 0:
        print(f"    SWE-bench Patch Generation Rate: {swe_patch_count}/{swe_total} ({swe_patch_count/swe_total*100:.1f}%)")
        print(f"    SWE-bench Resolved Rate: {swe_resolved_count}/{swe_total} ({swe_resolved_count/swe_total*100:.1f}%) [Docker Validated]")
    if (
        know_agg["discover_skills_calls"] > 0
        or know_agg["load_skill_calls"] > 0
        or know_agg["tasks_loading_skills"] > 0
        or know_agg["discover_memories_calls"] > 0
    ):
        print(
            f"    Knowledge Telemetry: discover_skills={know_agg['discover_skills_calls']} (tasks={know_agg['tasks_discovering_skills']}), "
            f"load_skill={know_agg['load_skill_calls']} (tasks={know_agg['tasks_loading_skills']}), "
            f"discover_memories={know_agg['discover_memories_calls']}, load_memory={know_agg['load_memory_calls']}"
        )
    if system1_cfg["enabled"] or s1_agg["decision_events"] > 0:
        print(
            f"    System-1 Telemetry: decisions={s1_agg['decision_events']}, "
            f"compaction_probes={s1_agg['compaction_gate_calls']} "
            f"(calibrated={s1_agg['compaction_calibration_applied']}, "
            f"uncalibrated={s1_agg['compaction_calibration_unapplied']}, "
            f"skipped={s1_agg['compaction_system1_skipped_probes']}), "
            f"compaction_ms={s1_agg['compaction_total_latency_ms']} "
            f"(gate={s1_agg['compaction_gate_latency_ms']}, summarizer={s1_agg['compaction_summarizer_latency_ms']}), "
            f"loop_guard_interventions={s1_agg['loop_guard_interventions']}/{s1_agg['loop_guard_calls']}, "
            f"fallbacks={s1_agg['fallback_count']}, errors={s1_agg['error_count']}"
        )
    
    if requested_tier or local_gatekeeper or route_agg["route_event_count"] > 0 or route_agg["gatekeeper_violations"]:
        print(
            f"    Routing Telemetry: verified={route_agg['tasks_with_route_telemetry']}/{len(results)}, "
            f"events={route_agg['route_event_count']}, "
            f"tiers={route_agg['effective_tiers']}, "
            f"tier2_dispatched_tasks={route_agg['tier2_dispatched_tasks']}, "
            f"blocked_tasks={route_agg['escalation_blocked_tasks']}"
        )

    summary_file = batch_dir / f"summary.json"
    with open(summary_file, "w") as f:
        json.dump({
            "manifest": str(manifest_file),
            "model": resolved_model,
            "base_url": resolved_base_url,
            "shared_data_dir": str(shared_data_dir) if shared_data_dir is not None else None,
            "seed_data_dir": str(seed_data_dir) if seed_data_dir is not None else None,
            "inject_grade_feedback": inject_grade_feedback_flag,
            "exclude_quarantined": exclude_quarantined,
            "compaction_pressure_only": compaction_pressure_only,
            "compaction_min_iterations": compaction_min_iterations,
            "compaction_soft_threshold_bytes": run_sig["compaction_soft_threshold_bytes"],
            "system1_compaction_enabled": run_sig["system1_compaction_enabled"],
            "max_tokens": max_tokens,
            "reasoning_budget_tokens": eff_reasoning_budget,
            "reasoning_budget_tokens_explicit": reasoning_budget_tokens,
            "system1": {
                **system1_cfg,
                "healthz": healthz_info,
            },
            "batch_timestamp": batch_timestamp,
            "total_tasks": len(tasks),
            "graded_tasks": graded_count,
            "passed_graded": passed_count,
            "graded_pass_rate": passed_count / graded_count if graded_count else 0,
            "per_benchmark": per_bench,
            "system1_metrics": s1_agg,
            "knowledge_metrics": know_agg,
            "routing_metrics": route_agg,
            "requested_tier": requested_tier,
            "adapter_id": adapter_id,
            "local_gatekeeper": local_gatekeeper,
            "eval_skill_version": eval_skill_version,
            "eval_skill_hash": eval_skill_hash,
            "forbid_skill_ids": forbid_skill_ids,
            "skill_exposure_leaks": [
                {"task_id": r["task_id"], "details": (r.get("skill_exposure") or {}).get("forbidden_skill_leak_details", [])}
                for r in results
                if (r.get("skill_exposure") or {}).get("forbidden_skill_leaked")
            ],
            "swe_total": swe_total,
            "swe_patches_generated": swe_patch_count,
            "swe_patch_rate": swe_patch_count / swe_total if swe_total else 0,
            "swe_resolved": swe_resolved_count,
            "swe_resolved_rate": swe_resolved_count / swe_total if swe_total else 0,
            "results": [{
                "task_id": r["task_id"],
                "benchmark": r["benchmark"],
                "reward": r.get("benchmark_reward"),
                "patch_generated": r.get("patch_generated"),
                "resolved": r.get("resolved"),
                "grading_status": r.get("grading_status"),
                "duration": r.get("duration_seconds", 0.0),
                "exit_code": r.get("exit_code", -1),
                "system1_metrics": r.get("system1_metrics"),
                "knowledge_metrics": r.get("knowledge_metrics"),
                "routing_metrics": r.get("routing_metrics"),
                "eval_details": r.get("eval_details"),
            } for r in results]
        }, f, indent=2)
    print(f"    Saved batch summary to {summary_file}")
    skill_leaks = [
        r for r in results if (r.get("skill_exposure") or {}).get("forbidden_skill_leaked")
    ]
    if skill_leaks:
        for r in skill_leaks:
            print(f"[!] Forbidden skill exposure leak on {r['task_id']}: {r['skill_exposure']['forbidden_skill_leak_details']}")
        sys.exit(1)
    if (local_gatekeeper or requested_tier == "tier1") and route_agg["gatekeeper_violations"]:
        for v in route_agg["gatekeeper_violations"]:
            print(f"[!] Gatekeeper violation on {v['task_id']}: {v['violation']}")
        sys.exit(1)

if __name__ == "__main__":
    main()
