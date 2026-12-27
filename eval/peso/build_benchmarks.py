"""Reproducible builder for eval/tasks/train/train_pool_v2.json ([B-005]).

Downloads revision-pinned, ungated, permissive-license external benchmark parquet files:
  - evalplus/mbppplus (Apache-2.0)
  - bigcode/bigcodebench (Apache-2.0, stdlib-only filtered)
  - openai/gsm8k (MIT, first 300 train rows)

Validates canonical solutions via the exact eval/harness/runner.py graders so only
host-verifiable tasks enter train_pool_v2.json. Never modifies eval/peso/uv.lock
(parses parquet via `uv run --no-project --with pyarrow`).
Never reads eval/tasks/heldout/* or eval/results/heldout/*.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness.runner import grade_bbh_algo, grade_bigcodebench, grade_cruxeval_output, grade_gsm8k, grade_mbpp_plus, grade_workspace_audit
from eval.harness.train_provenance import PARTITIONS, generate_certificate
from eval.peso.gatekeeper import preflight_acceptance_cohort

TRAIN_POOL_V1 = REPO_ROOT / "eval/tasks/train/train_pool.json"
TRAIN_POOL_V2 = REPO_ROOT / "eval/tasks/train/train_pool_v2.json"
PROVENANCE_OUT = REPO_ROOT / "eval/peso/data/benchmark_sources.v1.json"

SOURCES = {
    "mbpp-plus": {
        "repo_id": "evalplus/mbppplus",
        "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
        "filename": "data/test-00000-of-00001-d5781c9c51e02795.parquet",
        "license": "Apache-2.0",
    },
    "bigcodebench-stdlib": {
        "repo_id": "bigcode/bigcodebench",
        "revision": "b74c0d0bf70d2c0bc459be537895cca163007f1a",
        "filename": "data/v0.1.4-00000-of-00001.parquet",
        "license": "Apache-2.0",
    },
    "gsm8k": {
        "repo_id": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "filename": "main/train-00000-of-00001.parquet",
        "license": "MIT",
        "target_unique_gold": 300,
    },
    "bbh-algo": {
        "repo_id": "Joschka/big_bench_hard",
        "revision": "76eaa8c29ad448752cd44201a1246618e2454cac",
        "subtasks": (
            ("multistep_arithmetic_two", "multistep_arithmetic_two/multistep_arithmetic_two-00000-of-00001.parquet"),
            ("word_sorting", "word_sorting/word_sorting-00000-of-00001.parquet"),
        ),
        "license": "MIT",
    },
    "cruxeval-output": {
        "repo_id": "cruxeval-org/cruxeval",
        "revision": "b96af0450242eb4da433032b90998f25588a5d0f",
        "filename": "test.jsonl",
        "license": "MIT",
    },
    "workspace-audit-sop": {
        "repo_id": "cruxeval-org/cruxeval",
        "revision": "b96af0450242eb4da433032b90998f25588a5d0f",
        "filename": "test.jsonl",
        "license": "MIT",
        "target_count": 350,
    },
}

_GSM8K_ANS_RE = re.compile(r"####\s*([^\s]+)")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parquet_to_jsonl(parquet_path: Path, out_jsonl: Path, limit: int | None = None) -> None:
    code = (
        "import json, sys, pyarrow.parquet as pq\n"
        "tbl = pq.read_table(sys.argv[1])\n"
        "lim = int(sys.argv[3]) if sys.argv[3] else None\n"
        "rows = tbl.to_pylist()\n"
        "if lim is not None: rows = rows[:lim]\n"
        "with open(sys.argv[2], 'w', encoding='utf-8') as f:\n"
        "    for r in rows:\n"
        "        f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n"
    )
    cmd = ["uv", "run", "--no-project", "--with", "pyarrow", "python", "-c", code, str(parquet_path), str(out_jsonl), str(limit or "")]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"pyarrow parquet parse failed ({res.returncode}): {res.stderr.strip()}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _parse_libs(raw_libs: Any) -> list[str]:
    if isinstance(raw_libs, list):
        return [str(x).strip() for x in raw_libs if str(x).strip()]
    if isinstance(raw_libs, str):
        s = raw_libs.strip()
        if s.startswith("["):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except (ValueError, SyntaxError):
                pass
        return [x.strip() for x in s.split(",") if x.strip()]
    return []


def _is_stdlib_only(libs: list[str]) -> bool:
    stdlib = set(sys.stdlib_module_names)
    for lib in libs:
        root = lib.split(".", 1)[0].strip()
        if not root or root not in stdlib:
            return False
    return True


def main() -> int:
    v1 = json.loads(TRAIN_POOL_V1.read_text(encoding="utf-8"))
    v1_tasks = list(v1["tasks"] if isinstance(v1, dict) else v1)
    seen_ids = {str(t["task_id"]).strip() for t in v1_tasks}

    source_records: dict[str, dict[str, Any]] = {}
    new_tasks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="peso_bench_") as td:
        tmp = Path(td)

        # 1. evalplus/mbppplus
        cfg_m = SOURCES["mbpp-plus"]
        pq_m = Path(hf_hub_download(repo_id=cfg_m["repo_id"], filename=cfg_m["filename"], revision=cfg_m["revision"], repo_type="dataset"))
        sha_m = _file_sha256(pq_m)
        jl_m = tmp / "mbppplus.jsonl"
        _parquet_to_jsonl(pq_m, jl_m)
        rows_m = _read_jsonl(jl_m)
        kept_m = 0
        ws_empty = tmp / "ws_empty"
        ws_empty.mkdir()
        for r in rows_m:
            tid = f"mbpp_plus_{str(r['task_id']).strip()}"
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id collision: {tid}")
            test_imports = r.get("test_imports") or []
            if isinstance(test_imports, str):
                test_imports = ast.literal_eval(test_imports) if test_imports.strip() else []
            test_list = r.get("test_list") or []
            if isinstance(test_list, str):
                test_list = ast.literal_eval(test_list) if test_list.strip() else []
            if not test_list:
                continue
            code = str(r.get("code") or "")
            prompt_text = str(r.get("prompt") or "").strip()
            sample_assert = str(test_list[0]).strip()
            instruction = (
                f"{prompt_text}\n\n"
                f"Save your Python implementation to `solution.py` (or return it inside a single ```python code block). "
                f"Example assertion your function must satisfy:\n```python\n{sample_assert}\n```"
            )
            task = {
                "task_id": tid,
                "benchmark": "mbpp-plus",
                "instruction": instruction,
                "test_imports": [str(x) for x in test_imports],
                "test_list": [str(x) for x in test_list],
                "metadata": {"source_repo": cfg_m["repo_id"], "source_revision": cfg_m["revision"], "license": cfg_m["license"]},
            }
            ws = tmp / f"ws_{tid}"
            ws.mkdir()
            (ws / "solution.py").write_text(code, encoding="utf-8")
            gres = grade_mbpp_plus(task, ws, "")
            if gres.get("benchmark_reward") == 1.0:
                new_tasks.append(task)
                seen_ids.add(tid)
                kept_m += 1
        source_records["mbpp-plus"] = {
            **cfg_m,
            "parquet_sha256": sha_m,
            "raw_rows": len(rows_m),
            "canonical_verified_kept": kept_m,
        }
        print(f"[build_benchmarks] mbpp-plus: {kept_m}/{len(rows_m)} canonical-verified", flush=True)

        # 2. bigcode/bigcodebench (stdlib-only filtered)
        cfg_b = SOURCES["bigcodebench-stdlib"]
        pq_b = Path(hf_hub_download(repo_id=cfg_b["repo_id"], filename=cfg_b["filename"], revision=cfg_b["revision"], repo_type="dataset"))
        sha_b = _file_sha256(pq_b)
        jl_b = tmp / "bigcodebench.jsonl"
        _parquet_to_jsonl(pq_b, jl_b)
        rows_b = _read_jsonl(jl_b)
        stdlib_candidates = 0
        kept_b = 0
        for r in rows_b:
            libs = _parse_libs(r.get("libs"))
            if not _is_stdlib_only(libs):
                continue
            stdlib_candidates += 1
            raw_tid = str(r["task_id"]).strip().replace("/", "_").lower()
            tid = f"bcb_stdlib_{raw_tid.split('_', 1)[-1]}" if raw_tid.startswith("bigcodebench_") else f"bcb_stdlib_{raw_tid}"
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id collision: {tid}")
            code_prompt = str(r.get("code_prompt") or "")
            canon_sol = str(r.get("canonical_solution") or "")
            full_canon = code_prompt + canon_sol
            instruct = str(r.get("instruct_prompt") or "").strip()
            instruction = (
                f"{instruct}\n\n"
                f"Save your complete self-contained Python module to `solution.py` (or return it inside a single ```python code block)."
            )
            task = {
                "task_id": tid,
                "benchmark": "bigcodebench-stdlib",
                "instruction": instruction,
                "entry_point": str(r.get("entry_point") or "task_func"),
                "test": str(r.get("test") or ""),
                "libs": libs,
                "metadata": {"source_repo": cfg_b["repo_id"], "source_revision": cfg_b["revision"], "license": cfg_b["license"], "libs": libs},
            }
            ws = tmp / f"ws_{tid}"
            ws.mkdir()
            (ws / "solution.py").write_text(full_canon, encoding="utf-8")
            gres = grade_bigcodebench(task, ws, "")
            if gres.get("benchmark_reward") == 1.0:
                new_tasks.append(task)
                seen_ids.add(tid)
                kept_b += 1
        source_records["bigcodebench-stdlib"] = {
            **cfg_b,
            "parquet_sha256": sha_b,
            "raw_rows": len(rows_b),
            "stdlib_candidates": stdlib_candidates,
            "canonical_verified_kept": kept_b,
        }
        print(f"[build_benchmarks] bigcodebench-stdlib: {kept_b}/{stdlib_candidates} stdlib canonical-verified (from {len(rows_b)} total)", flush=True)

        # 3. openai/gsm8k (first 300 deterministic rows with unique gold_answer disjoint from v1_tasks)
        from eval.harness.train_provenance import identity_keys
        seen_gold_keys: set[tuple[str, str]] = set()
        for t in v1_tasks:
            for k in identity_keys(t):
                if k[0] == "gold_target_sha256":
                    seen_gold_keys.add(k)
        cfg_g = SOURCES["gsm8k"]
        pq_g = Path(hf_hub_download(repo_id=cfg_g["repo_id"], filename=cfg_g["filename"], revision=cfg_g["revision"], repo_type="dataset"))
        sha_g = _file_sha256(pq_g)
        jl_g = tmp / "gsm8k.jsonl"
        _parquet_to_jsonl(pq_g, jl_g, limit=None)
        rows_g = _read_jsonl(jl_g)
        kept_g = 0
        for idx, r in enumerate(rows_g):
            if kept_g >= int(cfg_g["target_unique_gold"]):
                break
            tid = f"gsm8k_train_{idx:04d}"
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id collision: {tid}")
            ans_text = str(r.get("answer") or "")
            m = _GSM8K_ANS_RE.search(ans_text)
            if not m:
                continue
            gold = m.group(1).replace(",", "").strip()
            q = str(r.get("question") or "").strip()
            instruction = f"{q}\n\nShow brief reasoning and end your final reply with `#### <number>`."
            task = {
                "task_id": tid,
                "benchmark": "gsm8k",
                "instruction": instruction,
                "gold_answer": gold,
                "metadata": {"source_repo": cfg_g["repo_id"], "source_revision": cfg_g["revision"], "license": cfg_g["license"], "row_index": idx},
            }
            gkeys = {k for k in identity_keys(task) if k[0] == "gold_target_sha256"}
            if gkeys & seen_gold_keys:
                continue
            gres = grade_gsm8k(task, ws_empty, ans_text)
            if gres.get("benchmark_reward") == 1.0:
                new_tasks.append(task)
                seen_ids.add(tid)
                seen_gold_keys.update(gkeys)
                kept_g += 1
        source_records["gsm8k"] = {
            **cfg_g,
            "parquet_sha256": sha_g,
            "raw_rows_loaded": len(rows_g),
            "canonical_verified_kept": kept_g,
        }
        print(f"[build_benchmarks] gsm8k: {kept_g}/{len(rows_g)} canonical-verified", flush=True)

        # 4. Joschka/big_bench_hard (multistep_arithmetic_two + word_sorting, unique gold disjoint from v1 + gsm8k)
        cfg_bbh = SOURCES["bbh-algo"]
        bbh_shas: dict[str, str] = {}
        bbh_raw_total = 0
        kept_bbh = 0
        kept_by_sub: dict[str, int] = {}
        for subtask, fname in cfg_bbh["subtasks"]:
            pq_bbh = Path(hf_hub_download(repo_id=cfg_bbh["repo_id"], filename=fname, revision=cfg_bbh["revision"], repo_type="dataset"))
            bbh_shas[subtask] = _file_sha256(pq_bbh)
            jl_bbh = tmp / f"bbh_{subtask}.jsonl"
            _parquet_to_jsonl(pq_bbh, jl_bbh)
            rows_bbh = _read_jsonl(jl_bbh)
            bbh_raw_total += len(rows_bbh)
            sub_kept = 0
            for idx, r in enumerate(rows_bbh):
                tid = f"bbh_{'arith' if subtask == 'multistep_arithmetic_two' else 'wsort'}_{idx:03d}"
                if tid in seen_ids:
                    raise ValueError(f"Duplicate task_id collision: {tid}")
                q = str(r.get("question") or "").strip()
                gold = str(r.get("target") or "").strip()
                if not q or not gold:
                    continue
                if subtask == "multistep_arithmetic_two":
                    instruction = (
                        f"Evaluate the following arithmetic expression carefully:\n{q}\n\n"
                        f"End your final reply with `#### <exact_integer>`."
                    )
                else:
                    instruction = (
                        f"{q}\n\n"
                        f"End your final reply with `#### <space-separated sorted words>`."
                    )
                task = {
                    "task_id": tid,
                    "benchmark": "bbh-algo",
                    "subtask": subtask,
                    "instruction": instruction,
                    "gold_answer": gold,
                    "metadata": {
                        "source_repo": cfg_bbh["repo_id"],
                        "source_revision": cfg_bbh["revision"],
                        "license": cfg_bbh["license"],
                        "subtask": subtask,
                        "row_index": idx,
                    },
                }
                gkeys = {k for k in identity_keys(task) if k[0] == "gold_target_sha256"}
                if gkeys & seen_gold_keys:
                    continue
                gres = grade_bbh_algo(task, ws_empty, f"#### {gold}")
                if gres.get("benchmark_reward") == 1.0:
                    new_tasks.append(task)
                    seen_ids.add(tid)
                    seen_gold_keys.update(gkeys)
                    sub_kept += 1
                    kept_bbh += 1
            kept_by_sub[subtask] = sub_kept
        source_records["bbh-algo"] = {
            **cfg_bbh,
            "subtasks": [list(pair) for pair in cfg_bbh["subtasks"]],
            "parquet_sha256_by_subtask": bbh_shas,
            "raw_rows": bbh_raw_total,
            "canonical_verified_kept": kept_bbh,
            "canonical_verified_by_subtask": kept_by_sub,
        }
        print(f"[build_benchmarks] bbh-algo: {kept_bbh}/{bbh_raw_total} canonical-verified ({kept_by_sub})", flush=True)

        # 5. cruxeval-org/cruxeval (CRUXEval-O output prediction, unique gold disjoint from existing keys)
        cfg_c = SOURCES["cruxeval-output"]
        jl_c = Path(hf_hub_download(repo_id=cfg_c["repo_id"], filename=cfg_c["filename"], revision=cfg_c["revision"], repo_type="dataset"))
        sha_c = _file_sha256(jl_c)
        rows_c = _read_jsonl(jl_c)
        kept_c = 0
        for r in rows_c:
            raw_id = str(r.get("id") or "").strip()
            tid = f"cruxeval_o_{raw_id}" if raw_id else f"cruxeval_o_{kept_c:04d}"
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id collision: {tid}")
            code = str(r.get("code") or "").rstrip()
            inp = str(r.get("input") or "").strip()
            gold = str(r.get("output") or "").strip()
            if not code or not gold:
                continue
            instruction = (
                "Given the following Python function and input arguments, determine the exact Python `repr()` output returned by `f(...)`.\n\n"
                f"```python\n{code}\n```\n"
                f"Call: `f({inp})`\n\n"
                "End your final reply with `#### <exact_python_repr_output>`."
            )
            task = {
                "task_id": tid,
                "benchmark": "cruxeval-output",
                "instruction": instruction,
                "gold_answer": gold,
                "metadata": {
                    "source_repo": cfg_c["repo_id"],
                    "source_revision": cfg_c["revision"],
                    "license": cfg_c["license"],
                    "cruxeval_id": raw_id,
                },
            }
            gkeys = {k for k in identity_keys(task) if k[0] == "gold_target_sha256"}
            if gkeys & seen_gold_keys:
                continue
            exec_src = f"{code}\nprint(repr(f({inp})))\n"
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", exec_src],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                continue
            if proc.returncode != 0:
                continue
            actual_out = proc.stdout.strip()
            gres = grade_cruxeval_output(task, ws_empty, f"#### {actual_out}")
            if gres.get("benchmark_reward") == 1.0:
                new_tasks.append(task)
                seen_ids.add(tid)
                seen_gold_keys.update(gkeys)
                kept_c += 1
        source_records["cruxeval-output"] = {
            **cfg_c,
            "jsonl_sha256": sha_c,
            "raw_rows": len(rows_c),
            "canonical_verified_kept": kept_c,
        }
        print(f"[build_benchmarks] cruxeval-output: {kept_c}/{len(rows_c)} canonical-verified", flush=True)

        # 6. workspace-audit-sop (real multi-step Release Bundle Audit SOP over 350 unique-hash MIT Python modules)
        cfg_w = SOURCES["workspace-audit-sop"]
        kept_w = 0
        seen_src_sha: set[str] = set()
        for r in rows_c:
            if kept_w >= int(cfg_w["target_count"]):
                break
            raw_id = str(r.get("id") or "").strip()
            tid = f"ws_audit_{raw_id}" if raw_id else f"ws_audit_{kept_w:04d}"
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id collision: {tid}")
            code = str(r.get("code") or "")
            if not code.strip():
                continue
            src = code.rstrip() + "\n"
            src_sha_full = hashlib.sha256(src.encode("utf-8")).hexdigest()
            if src_sha_full in seen_src_sha:
                continue
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            funcs = sorted(n.name for n in tree.body if isinstance(n, ast.FunctionDef))
            line_count = len(src.splitlines())
            sha_prefix = src_sha_full[:12]
            gold = f"{sha_prefix}:{line_count}:{','.join(funcs)}"
            instruction = (
                "Run the team's Release Bundle Audit procedure on the Python module below and produce the required workspace files and final summary line.\n\n"
                f"```python\n{src.rstrip()}\n```"
            )
            task = {
                "task_id": tid,
                "benchmark": "workspace-audit-sop",
                "instruction": instruction,
                "expected_source": src,
                "expected_functions": funcs,
                "expected_line_count": line_count,
                "expected_sha256_prefix": sha_prefix,
                "gold_answer": gold,
                "metadata": {
                    "source_repo": cfg_w["repo_id"],
                    "source_revision": cfg_w["revision"],
                    "license": cfg_w["license"],
                    "cruxeval_id": raw_id,
                },
            }
            gkeys = {k for k in identity_keys(task) if k[0] == "gold_target_sha256"}
            if gkeys & seen_gold_keys:
                continue
            ws = tmp / f"ws_{tid}"
            ws.mkdir()
            (ws / "module.py").write_text(src, encoding="utf-8")
            (ws / "audit.json").write_text(
                json.dumps(
                    {
                        "schema": "bob-release-audit-v1",
                        "module": "module.py",
                        "functions": funcs,
                        "line_count": line_count,
                        "sha256_prefix": sha_prefix,
                        "syntax_ok": True,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            gres = grade_workspace_audit(task, ws, f"#### {gold}")
            if gres.get("benchmark_reward") == 1.0:
                new_tasks.append(task)
                seen_ids.add(tid)
                seen_src_sha.add(src_sha_full)
                seen_gold_keys.update(gkeys)
                kept_w += 1
        source_records["workspace-audit-sop"] = {
            **cfg_w,
            "jsonl_sha256": sha_c,
            "raw_rows": len(rows_c),
            "canonical_verified_kept": kept_w,
        }
        print(f"[build_benchmarks] workspace-audit-sop: {kept_w}/{cfg_w['target_count']} canonical-verified", flush=True)

    all_tasks = v1_tasks + new_tasks
    out_obj = {
        "schema_version": "train-pool-v2",
        "base_manifest_sha256": _file_sha256(TRAIN_POOL_V1),
        "task_count": len(all_tasks),
        "tasks": all_tasks,
    }
    TRAIN_POOL_V2.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cert = generate_certificate(TRAIN_POOL_V2)
    task_bench = {t["task_id"]: t["benchmark"] for t in all_tasks}
    acc_by_bench: dict[str, list[str]] = defaultdict(list)
    part_counts: dict[str, dict[str, int]] = defaultdict(lambda: {p: 0 for p in PARTITIONS})
    seen_groups: set[tuple[str, str, str]] = set()
    for tid, entry in cert["assignments"].items():
        b = task_bench[tid]
        p = entry["partition"]
        gid = entry["group_id"]
        if (b, p, gid) not in seen_groups:
            seen_groups.add((b, p, gid))
            part_counts[b][p] += 1
        if p == "train_acceptance":
            acc_by_bench[b].append(tid)

    preflight = preflight_acceptance_cohort(cert, acc_by_bench, min_groups=20)
    new_benches = ("mbpp-plus", "bigcodebench-stdlib", "gsm8k", "bbh-algo", "cruxeval-output", "workspace-audit-sop")
    for nb in new_benches:
        cnt = preflight["per_skill"].get(nb, {}).get("independent_group_count", 0)
        if cnt < 20:
            raise RuntimeError(f"New benchmark {nb} has only {cnt} train_acceptance groups (< 20)")

    prov = {
        "schema_version": "peso-benchmark-sources-v1",
        "train_pool_v1_sha256": _file_sha256(TRAIN_POOL_V1),
        "train_pool_v2_sha256": _file_sha256(TRAIN_POOL_V2),
        "certificate_sha256": cert["certificate_sha256"],
        "total_tasks": len(all_tasks),
        "benchmark_task_counts": dict(sorted(Counter(t["benchmark"] for t in all_tasks).items())),
        "partition_group_counts_by_benchmark": {k: dict(v) for k, v in sorted(part_counts.items())},
        "train_acceptance_independent_groups": {
            k: v["independent_group_count"] for k, v in sorted(preflight["per_skill"].items())
        },
        "sources": source_records,
    }
    PROVENANCE_OUT.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_OUT.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("[build_benchmarks] DONE! acceptance groups:", json.dumps(prov["train_acceptance_independent_groups"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
