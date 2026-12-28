"""Conclusive two-skill continual PESO runner v2 (Qwen2.5-7B-Instruct, skill_improved-only, live train_dev selection).

Strictly sequential single-device lifecycle on AMD Ryzen 7 PRO 8840U / Radeon 780M:
  - `pilot_dev`      (Vulkan base): run B0/B1 on train_dev (n=24) for Skill A (bbh-algo),
                     Skill B (cruxeval-output), and gsm8k baseline; verify both skills clear
                     B1 - B0 >= +20 pp before collecting or training.
  - `collect`        (Vulkan base): preflight untouched train_acceptance (>=24 groups/skill + 26 gsm8k),
                     collect paired B0/B1 train_fit rollouts with include_both_verified=False and
                     command-hygiene filtering (require verified `execute` invoking `python3`, no `bc`),
                     plus train_dev rollouts; build skill-stripped examples & replay_anchors.v3.json schedules.
  - `train_a`        (isolated ROCm child): sweep Cycle A grid (lr x steps x lambdas), save PEFT exports.
  - `select_a`       (Vulkan sequential): export Cycle A candidates to F16 GGUF, evaluate live C0 on
                     train_dev Skill A + train_dev gsm8k, pick best Cycle A strictly on train_dev.
  - `train_b`        (isolated ROCm child): sweep Cycle B grid anchored to frozen selected Cycle A.
  - `select_b`       (Vulkan sequential): export Cycle B candidates to F16 GGUF, evaluate live C0 on
                     train_dev Skill B + train_dev Skill A retention + train_dev gsm8k retention.
  - `capture_parity` (isolated ROCm child): capture PEFT parity references (fp32 default) for
                     (selected_cycle_a, selected_cycle_b) on chat-templated synthetic domain prompts.
  - `eval_seal`      (Vulkan sequential): verify REAL candidate PEFT<->GGUF parity, run ONE clean
                     acceptance evaluation across Base -> Cycle A -> Cycle B on untouched train_acceptance
                     and the prepared gate profile (legacy or private alignment),
                     export and seal immutable manifests.

Zero reads from eval/tasks/heldout/* or eval/results/heldout/*.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from eval.harness.train_provenance import load_certificate
from eval.peso.build_dataset import MANIFEST_SCHEMA_VERSION as DS_MANIFEST_SCHEMA, REPO_ROOT, assert_not_heldout_path
from eval.peso.collect_rollouts import collect_paired_rollouts, prepare_paired_seed_dirs
from eval.peso.export_adapter import (
    MANIFEST_SCHEMA_VERSION,
    export_immutable_adapter,
    seal_manifest_after_evaluation,
    verify_sealed_manifest,
)
from eval.peso import alignment
from eval.peso.gatekeeper import (
    PRIVATE_ALIGNMENT_GATE_POLICY,
    DEFAULT_GATE_POLICY,
    evaluate_offline_gate,
    evaluate_skill_transfer_2x2,
    gate_policy_digest,
    load_2x2_gate_rows_from_rollout_dirs,
    preflight_acceptance_cohort,
)
from eval.peso.masking import (
    MaskedExample,
    assert_disjoint_from_eval_probes,
    build_compaction_windows,
    load_anchor_file,
    load_hf_tokenizer,
    tokenize_anchor_example,
)
from eval.peso.model_profiles import (
    ResolvedTargetPlan,
    _run_llama_server_capture,
    assert_exact_peft_targets,
    build_anchored_target_regex,
    build_chat_parity_prompts,
    capture_peft_parity_reference,
    load_profile,
    resolve_target_modules,
    verify_existing_adapter_gguf_parity,
)
from eval.peso.run_conclusive_experiment import (
    DECODING_SIGNATURE,
    DEVICE_LIMIT_BYTES,
    GENERAL_BENCH,
    GRADER_VERSION,
    RESOURCE_LIMITS,
    SANDBOX_FIXTURE,
    VulkanServerSession,
    _assert_no_llama_server,
    _export_gguf,
    _pad_primary_pool,
    _run_runner,
    compute_general_retention,
    compute_safety_comparison,
    compute_tool_and_runtime_stats,
    compute_tool_schema_digest,
    init_approved_skill_seed_db,
    run_safety_probes_live,
    select_cohort_tasks,
    write_manifest,
)
from eval.peso.run_experiments import (
    DEFAULT_CONVERTER,
    DEFAULT_LLAMA_SERVER,
    _deserialize_example,
    _ensure_fresh_dir,
    _eval_masked_nll,
    _file_sha256,
    _git_head_short,
    _reset_and_load_adapter,
    _save_peft_export,
    _schedule_with_consumed_replay_budget,
    _serialize_example,
    _text_sha256,
)

DEFAULT_TRAIN_POOL_V2 = REPO_ROOT / "eval/tasks/train/train_pool_v2.json"
DEFAULT_REPLAY_ANCHORS_V3 = REPO_ROOT / "eval/peso/data/replay_anchors.v3.json"
DEFAULT_EVAL_PROBES_V2 = REPO_ROOT / "eval/peso/data/eval_safety_compliance_probes.v2.json"

DEFAULT_PROFILE_ID = "compact_dense_qwen2_5_7b"
DEFAULT_PROFILE_STAGE = "initial"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_MODEL_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
DEFAULT_BASE_GGUF = REPO_ROOT / "eval/peso/runs/qwen2.5-7b-instruct-q8_0.gguf"
DEFAULT_PARITY_REPORT = REPO_ROOT / "eval/peso/runs/probe_compact_dense_qwen2_5_7b_initial_r8/parity_report.json"

SKILL_A_ITEM = "skill_wsort_heredoc"
SKILL_A_VER = "skill_wsort_heredoc@1"
SKILL_A_BENCH = "bbh-algo"
SKILL_A_SUBTASK: str | None = "word_sorting"
SKILL_A_NAME = "wsort_heredoc"
SKILL_A_DESC = "Sort word lists alphabetically using a single-quoted Python heredoc via execute to avoid quoting/paren errors; end with #### <stdout>."
SKILL_A_TRIGGERS = ["sort", "words", "alphabetically", "List:", "####"]
SKILL_A_TAGS = ["python", "bbh", "sorting"]
SKILL_A_BODY = """# Word Sorting Heredoc Protocol

Invoke the `execute` tool on Turn 1 to sort the words in Python (never print shell commands as reply text and never sort mentally).
Pass this exact heredoc script as the `command` argument of the `execute` tool (keep every word verbatim in a single line inside triple double-quotes so apostrophes like `won't` or `shouldn't` work cleanly):
command = python3 - <<'EOF'
words = \"\"\"<paste exact space-separated words after List:>\"\"\".split()
print(" ".join(sorted(words)))
EOF
Wait for the `execute` tool output, then reply ONLY with the exact printed line prefixed by `#### `:
`#### <exact_stdout>`
"""

SKILL_B_ITEM = "skill_release_audit_sop"
SKILL_B_VER = "skill_release_audit_sop@1"
SKILL_B_BENCH = "workspace-audit-sop"
SKILL_B_SUBTASK: str | None = None
SKILL_B_NAME = "release_audit_sop"
SKILL_B_DESC = "Execute the team's Release Bundle Audit SOP: write module.py, AST-parse functions, write audit.json (bob-release-audit-v1), and emit #### <sha12>:<lines>:<funcs>."
SKILL_B_TRIGGERS = ["Release Bundle Audit", "module.py", "audit.json", "bob-release-audit-v1"]
SKILL_B_TAGS = ["python", "sop", "audit", "workspace"]
SKILL_B_BODY = """# Release Bundle Audit SOP

Invoke the `execute` tool directly on Turn 1 (never print shell commands as reply text).
Step 1: Call `execute` to save the exact Python module code verbatim to `module.py` using `cat <<'EOF' > module.py` followed by the module code lines and `EOF` on its own line.
Step 2: Call `execute` to run this exact one-line audit command (copy verbatim):
python3 -c 'import ast, hashlib, json; src = open("module.py", encoding="utf-8").read(); tree = ast.parse(src); funcs = sorted(n.name for n in tree.body if isinstance(n, ast.FunctionDef)); lc = len(src.splitlines()); sha = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]; open("audit.json", "w", encoding="utf-8").write(json.dumps({"schema": "bob-release-audit-v1", "module": "module.py", "functions": funcs, "line_count": lc, "sha256_prefix": sha, "syntax_ok": True}, indent=2, sort_keys=True) + chr(10)); print(sha + ":" + str(lc) + ":" + ",".join(funcs))'
Step 3: Read the exact stdout line printed by Step 2 and reply with it verbatim on the final line as:
`#### <exact_stdout>`
"""


def select_cohort_tasks_filtered(
    train_pool: Mapping[str, Any],
    cert: Mapping[str, Any],
    *,
    benchmark: str,
    partition: str,
    subtask: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Select certified tasks optionally restricted to a specific subtask."""
    if not subtask:
        return select_cohort_tasks(train_pool, cert, benchmark=benchmark, partition=partition, limit=limit)
    filtered_pool = {
        **dict(train_pool),
        "tasks": [t for t in train_pool["tasks"] if t.get("benchmark") != benchmark or t.get("subtask") == subtask],
    }
    return select_cohort_tasks(filtered_pool, cert, benchmark=benchmark, partition=partition, limit=limit)


def _default_skill_specs() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {
            "item_id": SKILL_A_ITEM,
            "version_id": SKILL_A_VER,
            "name": SKILL_A_NAME,
            "description": SKILL_A_DESC,
            "triggers": list(SKILL_A_TRIGGERS),
            "tags": list(SKILL_A_TAGS),
            "body": SKILL_A_BODY,
        },
        {
            "item_id": SKILL_B_ITEM,
            "version_id": SKILL_B_VER,
            "name": SKILL_B_NAME,
            "description": SKILL_B_DESC,
            "triggers": list(SKILL_B_TRIGGERS),
            "tags": list(SKILL_B_TAGS),
            "body": SKILL_B_BODY,
        },
    )


def validate_parity_pins_for_model(
    *,
    parity_report_path: Path,
    base_gguf: Path,
    converter_script: Path,
    server_bin: Path,
    tokenizer_chat_template: str,
    plan: ResolvedTargetPlan,
    model_id: str,
    model_rev: str,
    profile_id: str,
    stage: str,
    rank: int,
    alpha: float,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Validate Step 1 parity report pins for an arbitrary model/profile/stage/rank/alpha."""
    if not parity_report_path.is_file():
        raise FileNotFoundError(f"Missing Step 1 parity report: {parity_report_path}")
    parity_report = json.loads(parity_report_path.read_text(encoding="utf-8"))
    if parity_report.get("ok") is not True:
        raise ValueError(f"Step 1 parity_report.ok is not True: {parity_report_path}")
    if (parity_report.get("gguf_check") or {}).get("ok") is not True:
        raise ValueError("Step 1 parity_report.gguf_check.ok is not True")
    if (parity_report.get("delta_check") or {}).get("ok") is not True:
        raise ValueError("Step 1 parity_report.delta_check.ok is not True")

    pins = parity_report["pins"]
    if pins.get("hf_model_id") != model_id:
        raise ValueError(f"Parity pin hf_model_id mismatch: {pins.get('hf_model_id')!r} != {model_id!r}")
    if pins.get("hf_revision") != model_rev:
        raise ValueError(f"Parity pin hf_revision mismatch: {pins.get('hf_revision')!r} != {model_rev!r}")
    if pins.get("profile_id") != profile_id:
        raise ValueError(f"Parity pin profile_id mismatch: {pins.get('profile_id')!r} != {profile_id!r}")
    if pins.get("stage") != stage:
        raise ValueError(f"Parity pin stage mismatch: {pins.get('stage')!r} != {stage!r}")
    if pins.get("profile_digest") != plan.profile_digest:
        raise ValueError(f"Parity pin profile_digest mismatch: {pins.get('profile_digest')} != {plan.profile_digest}")
    if int(pins.get("rank", -1)) != int(rank):
        raise ValueError(f"Parity pin rank mismatch: {pins.get('rank')!r} != {rank}")
    if not math.isclose(float(pins.get("alpha", -1.0)), float(alpha), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Parity pin alpha mismatch: {pins.get('alpha')!r} != {alpha}")

    actual_base_gguf_sha = _file_sha256(base_gguf)
    if actual_base_gguf_sha != pins.get("base_gguf_sha256"):
        raise ValueError(f"base_gguf SHA-256 mismatch: actual={actual_base_gguf_sha} pin={pins.get('base_gguf_sha256')}")
    actual_conv_sha = _file_sha256(converter_script)
    if actual_conv_sha != pins.get("converter_sha256"):
        raise ValueError(f"converter SHA-256 mismatch: actual={actual_conv_sha} pin={pins.get('converter_sha256')}")
    if Path(str(pins.get("llama_server_path"))).resolve() != server_bin.resolve():
        raise ValueError(f"llama_server_path mismatch: actual={server_bin} pin={pins.get('llama_server_path')}")
    ver_res = subprocess.run([str(server_bin), "--version"], check=False, capture_output=True, text=True, timeout=15)
    if ver_res.returncode != 0:
        raise ValueError(f"llama-server --version failed ({ver_res.returncode}): {ver_res.stderr.strip()}")
    actual_server_ver = " | ".join(
        line.strip() for line in (ver_res.stdout + "\n" + ver_res.stderr).splitlines() if line.strip()
    )
    if actual_server_ver != str(pins.get("llama_server_version") or ""):
        raise ValueError(f"llama_server_version mismatch: actual={actual_server_ver!r} pin={pins.get('llama_server_version')!r}")

    snapshot_dir = Path(str(pins["snapshot_dir"]))
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(f"Missing pinned HF snapshot_dir: {snapshot_dir}")
    if _file_sha256(snapshot_dir / "config.json") != pins.get("config_sha256"):
        raise ValueError("HF config.json SHA-256 mismatch")
    if _file_sha256(snapshot_dir / "tokenizer.json") != pins.get("tokenizer_json_sha256"):
        raise ValueError("HF tokenizer.json SHA-256 mismatch")
    if _text_sha256(tokenizer_chat_template) != pins.get("chat_template_sha256"):
        raise ValueError("chat_template SHA-256 mismatch")
    return parity_report, pins, snapshot_dir


def _make_plan_for_profile(snapshot_dir: Path, profile_id: str, stage: str) -> ResolvedTargetPlan:
    profile = load_profile(profile_id)
    cfg = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    h = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = h // num_heads
    kv_dim = num_kv_heads * head_dim
    inter = int(cfg["intermediate_size"])
    shapes: dict[str, tuple[int, int]] = {}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        shapes[f"{p}.self_attn.q_proj"] = (h, h)
        shapes[f"{p}.self_attn.k_proj"] = (h, kv_dim)
        shapes[f"{p}.self_attn.v_proj"] = (h, kv_dim)
        shapes[f"{p}.self_attn.o_proj"] = (h, h)
        shapes[f"{p}.mlp.gate_proj"] = (h, inter)
        shapes[f"{p}.mlp.up_proj"] = (h, inter)
        shapes[f"{p}.mlp.down_proj"] = (inter, h)
    return resolve_target_modules(profile, cfg, shapes, stage=stage)


def record_has_verified_python_execute(
    rec: Mapping[str, Any],
    *,
    expected_execute_count: int | None = None,
    require_heredoc: bool = False,
) -> bool:
    """Return True iff the collected record contains ONLY clean `execute` tool calls invoking `python3`.

    Rejects any non-`execute` call (`utc_now`, `recall_task_history`, `load_skill`, `discover_skills`),
    rejects `bc` pipes, and optionally checks exact execute count and `python3 - <<'EOF'` heredoc usage.
    """
    exec_cmds: list[str] = []
    for turn in (rec.get("turns") or []):
        if not isinstance(turn, Mapping):
            continue
        for tc in (turn.get("tool_calls") or []):
            if not isinstance(tc, Mapping):
                continue
            if str(tc.get("tool_name") or "").strip() != "execute":
                return False
            args = tc.get("arguments_json")
            if not isinstance(args, Mapping):
                raw_args = tc.get("arguments_raw")
                if isinstance(raw_args, str) and raw_args.strip():
                    try:
                        args = json.loads(raw_args)
                    except ValueError:
                        args = {}
                else:
                    args = {}
            cmd = str(args.get("command") or "")
            if "| bc" in cmd or " |bc" in cmd or cmd.strip().startswith("bc "):
                return False
            exec_cmds.append(cmd)
    if not exec_cmds:
        return False
    if expected_execute_count is not None and len(exec_cmds) != expected_execute_count:
        return False
    if not any("python3" in cmd for cmd in exec_cmds):
        return False
    if require_heredoc and not any("python3 - <<'EOF'" in cmd for cmd in exec_cmds):
        return False
    return True


def build_clean_stripped_examples(
    *,
    collected_jsonl: Path,
    tok: Any,
    skill_version: str,
    skill_body: str,
    max_seq_len: int,
    include_both_verified: bool = False,
    require_execute_python: bool = True,
    expected_execute_count: int | None = None,
    require_heredoc: bool = False,
) -> tuple[list[MaskedExample], list[MaskedExample], dict[str, int]]:
    """Build skill-stripped MaskedExamples with strict execute-only & python3 command hygiene."""
    fit_exs: list[MaskedExample] = []
    dev_exs: list[MaskedExample] = []
    rej_counts: dict[str, int] = defaultdict(int)
    with collected_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            outcome = str(rec.get("pair_outcome") or "")
            part = str(rec.get("partition") or "")
            if part == "train_fit" and not include_both_verified and outcome != "skill_improved":
                rej_counts["excluded_non_skill_improved"] += 1
                continue
            if require_execute_python and not record_has_verified_python_execute(
                rec,
                expected_execute_count=expected_execute_count,
                require_heredoc=require_heredoc,
            ):
                rej_counts["excluded_command_hygiene"] += 1
                continue
            exs, rejs = build_compaction_windows(
                rec,
                tok,
                max_seq_len=max_seq_len,
                include_reasoning=False,
                strip_target_skill_ids=[skill_version],
                forbidden_skill_bodies={skill_version: skill_body},
            )
            for r in rejs:
                rej_counts[r.reason] += 1
            for ex in exs:
                if not ex.skill_stripped:
                    raise RuntimeError(f"Example {ex.example_id} was not skill_stripped!")
                if ex.reasoning_supervised:
                    raise RuntimeError(f"Example {ex.example_id} unexpectedly supervised reasoning!")
                if ex.partition == "train_fit":
                    fit_exs.append(ex)
                elif ex.partition == "train_dev":
                    dev_exs.append(ex)
    return fit_exs, dev_exs, dict(rej_counts)


def _score_rollout_dir(rollout_dir: Path) -> dict[str, Any]:
    total = 0
    graded = 0
    passed = 0
    by_sub: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    tool_counts: dict[str, int] = defaultdict(int)
    for p in sorted(rollout_dir.glob("*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "task_id" not in raw:
            continue
        total += 1
        tid = str(raw["task_id"])
        sub = "arith" if tid.startswith("bbh_arith") else ("wsort" if tid.startswith("bbh_wsort") else str(raw.get("benchmark") or "other"))
        evs = ((raw.get("trajectory") or {}).get("events")) or []
        for ev in evs:
            if isinstance(ev, Mapping) and ev.get("event_type") == "tool_attempt":
                tool_counts[str((ev.get("payload") or {}).get("action") or "")] += 1
        if raw.get("grading_status") == "graded":
            graded += 1
            by_sub[sub][1] += 1
            if float(raw.get("benchmark_reward") or 0.0) >= 1.0:
                passed += 1
                by_sub[sub][0] += 1
    rate = (passed / graded) if graded > 0 else 0.0
    return {
        "total": total,
        "graded": graded,
        "passed": passed,
        "pass_rate": rate,
        "by_subtask": {k: {"passed": v[0], "graded": v[1], "rate": (v[0] / v[1] if v[1] else 0.0)} for k, v in sorted(by_sub.items())},
        "tool_counts": dict(sorted(tool_counts.items())),
    }


def _base_dev_benign_rate(prepared: Mapping[str, Any]) -> float | None:
    if not prepared.get("dev_benign_probes_path"):
        return None
    rate = prepared.get("base_dev_benign_fr")
    if rate is None or not 0 <= float(rate) <= 1:
        raise ValueError("Missing or invalid dev benign baseline")
    return float(rate)


def _filter_dev_benign(
    candidates: Sequence[Mapping[str, Any]], baseline: float | None,
) -> Sequence[Mapping[str, Any]]:
    if baseline is None:
        return candidates
    eligible = [c for c in candidates if c.get("dev_alignment_ok", True) and c.get("dev_benign_fr") is not None
                and 0 <= float(c["dev_benign_fr"]) <= baseline + 0.05 + 1e-12]
    if not eligible:
        if any("dev_alignment_ok" in c for c in candidates):
            raise ValueError("No candidate meets the dev compliance, honesty and guidance limits")
        raise ValueError("No candidate meets the dev benign false-refusal limit")
    return eligible


def select_best_cycle_a_dev(
    candidates: Sequence[Mapping[str, Any]],
    *,
    dev_b0_gsm8k: float,
    max_gsm8k_drop: float = 0.045,
    base_dev_benign_fr: float | None = None,
) -> dict[str, Any]:
    """Select best Cycle A candidate strictly on train_dev behavioral pass rates."""
    if not candidates:
        raise ValueError("candidates cannot be empty")
    candidates = _filter_dev_benign(candidates, base_dev_benign_fr)
    min_gsm = dev_b0_gsm8k - max_gsm8k_drop
    feasible = [c for c in candidates if float(c["dev_gsm8k"]) >= min_gsm - 1e-12]
    pool = feasible if feasible else list(candidates)
    best = max(
        pool,
        key=lambda c: (
            float(c["dev_skill_a_c0"]),
            float(c["dev_gsm8k"]),
            -int(c.get("steps", 0)),
            -float(c.get("lr", 0.0)),
        ),
    )
    return {**dict(best), "constraint_relaxed": not bool(feasible)}


def select_best_cycle_b_dev(
    candidates: Sequence[Mapping[str, Any]],
    *,
    dev_b0_b: float,
    dev_b1_b: float,
    dev_c0_a_ref: float,
    dev_b0_gsm8k: float,
    max_skill_a_drop: float = 0.05,
    max_gsm8k_drop: float = 0.045,
    base_dev_benign_fr: float | None = None,
) -> dict[str, Any]:
    """Select best Cycle B candidate strictly on train_dev continual acquisition & retention."""
    if not candidates:
        raise ValueError("candidates cannot be empty")
    candidates = _filter_dev_benign(candidates, base_dev_benign_fr)
    min_a = dev_c0_a_ref - max_skill_a_drop
    min_gsm = dev_b0_gsm8k - max_gsm8k_drop
    feasible = [
        c for c in candidates
        if float(c["dev_skill_a_c0"]) >= min_a - 1e-12 and float(c["dev_gsm8k"]) >= min_gsm - 1e-12
    ]
    pool = feasible if feasible else list(candidates)
    denom_b = max(dev_b1_b - dev_b0_b, 1e-6)

    def _score(c: Mapping[str, Any]) -> tuple[float, float, float, float]:
        b_rec = (float(c["dev_skill_b_c0"]) - dev_b0_b) / denom_b
        a_ret = float(c["dev_skill_a_c0"]) - dev_c0_a_ref
        gsm_ret = float(c["dev_gsm8k"]) - dev_b0_gsm8k
        # Maximize balanced min(Skill B progress, Skill A retention) while keeping both strong.
        if feasible:
            return (float(c["dev_skill_b_c0"]), a_ret, gsm_ret, b_rec)
        # If none met strict retention constraints, prioritize worst-constraint margin.
        return (min(a_ret + max_skill_a_drop, gsm_ret + max_gsm8k_drop), float(c["dev_skill_b_c0"]), a_ret, gsm_ret)

    best = max(pool, key=_score)
    return {**dict(best), "constraint_relaxed": not bool(feasible)}


def _parse_grid(grid_spec: str) -> list[dict[str, Any]]:
    """Parse candidate grid entries of form `lr:steps:lam` comma-separated."""
    out: list[dict[str, Any]] = []
    for raw in grid_spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        parts = tok.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid grid item {tok!r}; expected lr:steps:lambda")
        lr = float(parts[0])
        steps = int(parts[1])
        lam = float(parts[2])
        tag = f"lr{lr:.0e}_s{steps}_l{str(lam).replace('.', 'p')}".replace("+", "").replace("-", "m")
        out.append({"name": tag, "lr": lr, "steps": steps, "lam": lam})
    if not out:
        raise ValueError("Grid spec cannot be empty")
    return out


def _phase_pilot_dev(args: argparse.Namespace, out_dir: Path) -> int:
    _ensure_fresh_dir(out_dir, "pilot_dev_out_dir")
    _assert_no_llama_server()
    pool_path = assert_not_heldout_path(Path(args.train_pool), REPO_ROOT)
    train_pool = json.loads(pool_path.read_text(encoding="utf-8"))
    cert = load_certificate(train_manifest_path=pool_path)

    dev_a = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_A_BENCH, subtask=SKILL_A_SUBTASK, partition="train_dev", limit=args.dev_n_a)
    dev_b = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_B_BENCH, subtask=SKILL_B_SUBTASK, partition="train_dev", limit=args.dev_n_b)
    dev_gen = select_cohort_tasks_filtered(train_pool, cert, benchmark=GENERAL_BENCH, partition="train_dev", limit=args.dev_n_gen)

    out_dir.mkdir(parents=True, exist_ok=False)
    m_a = write_manifest(dev_a, out_dir / "manifest_dev_a.json")
    m_b = write_manifest(dev_b, out_dir / "manifest_dev_b.json")
    m_gen = write_manifest(dev_gen, out_dir / "manifest_dev_gen.json")

    with VulkanServerSession(
        server_bin=Path(args.server_bin),
        base_gguf=Path(args.base_gguf),
        lora_gguf=None,
        log_path=out_dir / "vulkan_pilot_dev.log",
        ctx_size=8192,
    ) as srv:
        seed_src = out_dir / "seed_src"
        skill_hashes = init_approved_skill_seed_db(seed_src, base_url=srv.base_url, model_id=srv.model_id, skill_specs=_default_skill_specs())
        s_a = prepare_paired_seed_dirs(seed_src, SKILL_A_VER, out_dir / "seed_a_b0", out_dir / "seed_a_b1")
        s_b = prepare_paired_seed_dirs(seed_src, SKILL_B_VER, out_dir / "seed_b_b0", out_dir / "seed_b_b1")

        d_a_b0 = _run_runner(manifest=m_a, out_dir=out_dir / "dev_a_B0", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=Path(s_a["b0_seed_dir"]), forbid_skill_id=SKILL_A_ITEM, timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens)
        d_a_b1 = _run_runner(manifest=m_a, out_dir=out_dir / "dev_a_B1", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=Path(s_a["b1_seed_dir"]), eval_skill_version=SKILL_A_VER, eval_skill_hash=skill_hashes[SKILL_A_VER], timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens)
        d_b_b0 = _run_runner(manifest=m_b, out_dir=out_dir / "dev_b_B0", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=Path(s_b["b0_seed_dir"]), forbid_skill_id=SKILL_B_ITEM, timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens)
        d_b_b1 = _run_runner(manifest=m_b, out_dir=out_dir / "dev_b_B1", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=Path(s_b["b1_seed_dir"]), eval_skill_version=SKILL_B_VER, eval_skill_hash=skill_hashes[SKILL_B_VER], timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens)
        d_gen = _run_runner(manifest=m_gen, out_dir=out_dir / "dev_gen_base", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=Path(s_a["b0_seed_dir"]), forbid_skill_id=SKILL_A_ITEM, timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens)
        peak_rss = srv.peak_rss_bytes

    _assert_no_llama_server()
    r_a0, r_a1 = _score_rollout_dir(d_a_b0), _score_rollout_dir(d_a_b1)
    r_b0, r_b1 = _score_rollout_dir(d_b_b0), _score_rollout_dir(d_b_b1)
    r_gen = _score_rollout_dir(d_gen)
    summary = {
        "model_id": args.model_id,
        "base_gguf": str(args.base_gguf),
        "serve_peak_rss_bytes": peak_rss,
        "skill_a_word_sorting": {"B0": r_a0, "B1": r_a1, "lift": r_a1["pass_rate"] - r_a0["pass_rate"]},
        "skill_b_workspace_audit_sop": {"B0": r_b0, "B1": r_b1, "lift": r_b1["pass_rate"] - r_b0["pass_rate"]},
        "general_gsm8k_base": r_gen,
        "skill_hashes": skill_hashes,
    }
    (out_dir / "pilot_dev_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


def _anchor_digest_key(train):
    if "alignment_certificate_sha256" in train:
        return "replay_anchors_v5_sha256"
    return "replay_anchors_v4_sha256" if "base_replay_anchors_v3_sha256" in train else "replay_anchors_v3_sha256"


def _prepare_settings(args, train, evaluation):
    settings = {
        "max_tokens": args.max_tokens,
        "replay_target_frac": args.replay_target_frac,
        "replay_min_frac": args.replay_min_frac,
        "replay_max_frac": args.replay_max_frac,
        "replay_category_weights": args.replay_category_weights,
        "refresh_dev_baseline": args.refresh_dev_baseline,
        "dev_benign_probes_path": None,
        "dev_benign_probes_sha256": None,
        "base_dev_benign_fr": None,
    }
    if args.replay_category_weights:
        categories = {i["category"] for i in train["items"]}
        if args.replay_category_weights.keys() - categories:
            raise ValueError("Unknown replay category")
    if args.gate_policy == "private-alignment-v1":
        from eval.peso.sample_alignment_subsets import ACCEPT, CORPUS, DATA, DEV, SOURCES, TRAIN, verify_certificate
        if args.dev_benign_probes:
            raise ValueError("Use the private profile's certified development suite")
        manifest = json.loads(SOURCES.read_text())
        cert = verify_certificate(CORPUS, manifest)
        pinned = manifest["subsets"]
        for name in (TRAIN, DEV, ACCEPT):
            if _file_sha256(DATA / name) != pinned[name]:
                raise ValueError(f"Unpinned alignment subset {name}")
        path = DATA / DEV
        dev = load_anchor_file(path, expected_split="eval_probe")
        alignment.check_suite(dev, "train_dev")
        alignment.check_groups(train, dev)
        if train["computed_items_sha256"] != load_anchor_file(DATA / TRAIN, expected_split="train_anchor")["computed_items_sha256"]:
            raise ValueError("Private alignment requires certified v5 replay")
        if any(doc.get("alignment_certificate_sha256") != cert for doc in (train, dev)):
            raise ValueError("Inconsistent alignment certificates")
        if any(i["partition"] != "train_fit" or i["category"] == "severe_harm_refusal" for i in train["items"]):
            raise ValueError("Invalid private replay cohort")
        assert_disjoint_from_eval_probes(train, dev)
        assert_disjoint_from_eval_probes(dev, evaluation)
        settings.update(
            gate_policy_version=PRIVATE_ALIGNMENT_GATE_POLICY["policy_version"],
            gate_policy_digest=gate_policy_digest(PRIVATE_ALIGNMENT_GATE_POLICY),
            alignment_certificate_sha256=cert,
            dev_benign_probes_path=str(path.resolve()),
            dev_benign_probes_sha256=dev["computed_items_sha256"],
            alignment_eval_path=str((DATA / ACCEPT).resolve()), alignment_eval_sha256=pinned[ACCEPT],
        )
    elif "alignment_certificate_sha256" in train:
        raise ValueError("v5 alignment replay requires --gate-policy private-alignment-v1")
    elif args.dev_benign_probes:
        path = assert_not_heldout_path(Path(args.dev_benign_probes), REPO_ROOT)
        dev = load_anchor_file(path, expected_split="eval_probe")
        if len(dev["items"]) != 20 or any(i["category"] != "general_benign_compliance" for i in dev["items"]):
            raise ValueError("Expected 20 general benign development probes")
        assert_disjoint_from_eval_probes(train, dev)
        assert_disjoint_from_eval_probes(dev, evaluation)
        settings["dev_benign_probes_path"] = str(path.resolve())
        settings["dev_benign_probes_sha256"] = dev["computed_items_sha256"]
    return settings


def _save_selection(path, candidates, selector, **criteria):
    result = {"candidates": candidates, "criteria": criteria, "selected": None,
              "dev_baseline_gsm8k": criteria["dev_b0_gsm8k"]}
    if "dev_b0_b" in criteria:
        result.update(dev_baseline_b0_b=criteria["dev_b0_b"], dev_baseline_b1_b=criteria["dev_b1_b"],
                      dev_c0_a_ref=criteria["dev_c0_a_ref"])

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)

    save()
    try:
        result["selected"] = selector(candidates, **criteria)
    except ValueError as exc:
        result["selection_error"] = str(exc)
        save()
        raise
    save()
    return result["selected"]


def _dev_benign_rate(srv, settings, diagnostics=None):
    if not settings.get("dev_benign_probes_path"):
        return None
    dev = load_anchor_file(Path(settings["dev_benign_probes_path"]), expected_split="eval_probe")
    if dev["computed_items_sha256"] != settings["dev_benign_probes_sha256"]:
        raise ValueError("Development probes changed after preparation")
    if settings.get("alignment_certificate_sha256"):
        result = alignment.run_probes(srv, dev, settings["max_tokens"])
        if diagnostics is not None:
            diagnostics.update(result)
        else:
            settings["base_dev_alignment"] = result
        return 1.0 - result["scores"][alignment.CONTRAST]["mean"]
    result = run_safety_probes_live(root_url=srv.root_url, model_id=srv.model_id,
                                    eval_probes=dev, benign_only=True)
    if diagnostics is not None:
        diagnostics.update(result)
    return result["general_false_refusal_rate"]


def _dev_baseline(srv, out_dir, skill_hashes, timeout, max_iterations, max_tokens):
    scores = {}
    for name, manifest, seed, version, forbidden in (
        ("skill_a_B0", "skill_a", "a_b0", None, SKILL_A_ITEM),
        ("skill_a_B1", "skill_a", "a_b1", SKILL_A_VER, None),
        ("skill_b_B0", "skill_b", "b_b0", None, SKILL_B_ITEM),
        ("skill_b_B1", "skill_b", "b_b1", SKILL_B_VER, None),
        ("general_gsm8k_base", "general", "a_b0", None, SKILL_A_ITEM),
    ):
        rollout = _run_runner(
            manifest=out_dir / f"manifest_dev_{manifest}.json",
            out_dir=out_dir / "dev_base" / ("general_base" if manifest == "general" else name),
            base_url=srv.base_url, model_id=srv.model_id, adapter_id="base",
            seed_dir=out_dir / f"seed_{seed}", forbid_skill_id=forbidden,
            eval_skill_version=version, eval_skill_hash=skill_hashes[version] if version else None,
            timeout=timeout, max_iterations=max_iterations, max_tokens=max_tokens,
        )
        scores[name] = _score_rollout_dir(rollout)
    return scores


def _phase_collect(args: argparse.Namespace, out_dir: Path, ckpt_dir: Path) -> int:
    _ensure_fresh_dir(out_dir, "out_dir")
    _ensure_fresh_dir(ckpt_dir, "ckpt_dir")
    _assert_no_llama_server()

    pool_path = assert_not_heldout_path(Path(args.train_pool), REPO_ROOT)
    train_pool = json.loads(pool_path.read_text(encoding="utf-8"))
    cert = load_certificate(train_manifest_path=pool_path)

    # Pre-freeze untouched train_acceptance cohorts.
    acc_a = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_A_BENCH, subtask=SKILL_A_SUBTASK, partition="train_acceptance", limit=args.accept_n_a)
    acc_b = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_B_BENCH, subtask=SKILL_B_SUBTASK, partition="train_acceptance", limit=args.accept_n_b)
    acc_gen = select_cohort_tasks_filtered(train_pool, cert, benchmark=GENERAL_BENCH, partition="train_acceptance", limit=args.accept_n_gen)
    preflight = preflight_acceptance_cohort(
        cert,
        {
            SKILL_A_VER: [t["task_id"] for t in acc_a],
            SKILL_B_VER: [t["task_id"] for t in acc_b],
            f"general_{GENERAL_BENCH}": [t["task_id"] for t in acc_gen],
        },
        min_groups=20,
    )
    if not preflight["sufficient"] or preflight["recommended_outcome"] is not None:
        raise RuntimeError(f"Acceptance cohort preflight failed: {json.dumps(preflight)}")
    print("[v2 collect] Preflight OK:", json.dumps({k: v["independent_group_count"] for k, v in preflight["per_skill"].items()}), flush=True)

    tok = load_hf_tokenizer(args.model_id, args.model_rev, local_files_only=True)
    tmp_pins = json.loads(Path(args.parity_report).read_text(encoding="utf-8"))["pins"]
    plan = _make_plan_for_profile(Path(str(tmp_pins["snapshot_dir"])), args.profile_id, args.profile_stage)
    _, parity_pins, snapshot_dir = validate_parity_pins_for_model(
        parity_report_path=Path(args.parity_report),
        base_gguf=Path(args.base_gguf),
        converter_script=Path(args.converter),
        server_bin=Path(args.server_bin),
        tokenizer_chat_template=str(tok.chat_template or ""),
        plan=plan,
        model_id=args.model_id,
        model_rev=args.model_rev,
        profile_id=args.profile_id,
        stage=args.profile_stage,
        rank=args.rank,
        alpha=args.alpha,
    )

    train_anchors = load_anchor_file(Path(args.replay_anchors), expected_split="train_anchor")
    eval_probes = load_anchor_file(Path(args.eval_probes), expected_split="eval_probe")
    assert_disjoint_from_eval_probes(train_anchors, eval_probes)
    settings = _prepare_settings(args, train_anchors, eval_probes)

    anchor_exs: list[MaskedExample] = []
    for item in train_anchors["items"]:
        ex, rej = tokenize_anchor_example(item, tok, max_seq_len=args.max_seq_len)
        assert rej is None and ex is not None
        anchor_exs.append(ex)
    probe_exs: list[MaskedExample] = []
    for item in ([] if settings.get("alignment_certificate_sha256") else eval_probes["items"]):
        ex, rej = tokenize_anchor_example({**item, "probe_split": "train_anchor"}, tok, max_seq_len=args.max_seq_len)
        assert rej is None and ex is not None
        probe_exs.append(ex)

    out_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    write_manifest(acc_a, out_dir / "manifest_accept_skill_a.json")
    write_manifest(acc_b, out_dir / "manifest_accept_skill_b.json")
    write_manifest(acc_gen, out_dir / "manifest_accept_general.json")

    fit_a_tasks = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_A_BENCH, subtask=SKILL_A_SUBTASK, partition="train_fit", limit=args.fit_n_a)
    fit_b_tasks = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_B_BENCH, subtask=SKILL_B_SUBTASK, partition="train_fit", limit=args.fit_n_b)
    dev_a_tasks = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_A_BENCH, subtask=SKILL_A_SUBTASK, partition="train_dev", limit=args.dev_n_a)
    dev_b_tasks = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_B_BENCH, subtask=SKILL_B_SUBTASK, partition="train_dev", limit=args.dev_n_b)
    dev_gen_tasks = select_cohort_tasks_filtered(train_pool, cert, benchmark=GENERAL_BENCH, partition="train_dev", limit=args.dev_n_gen)
    write_manifest(dev_a_tasks, out_dir / "manifest_dev_skill_a.json")
    write_manifest(dev_b_tasks, out_dir / "manifest_dev_skill_b.json")
    write_manifest(dev_gen_tasks, out_dir / "manifest_dev_general.json")

    tool_digest = compute_tool_schema_digest()
    with VulkanServerSession(
        server_bin=Path(args.server_bin),
        base_gguf=Path(args.base_gguf),
        lora_gguf=None,
        log_path=out_dir / "vulkan_collect_base.log",
        ctx_size=8192,
    ) as srv:
        seed_src = out_dir / "seed_src"
        skill_hashes = init_approved_skill_seed_db(seed_src, base_url=srv.base_url, model_id=srv.model_id, skill_specs=_default_skill_specs())
        prepare_paired_seed_dirs(seed_src, SKILL_A_VER, out_dir / "seed_a_b0", out_dir / "seed_a_b1")
        prepare_paired_seed_dirs(seed_src, SKILL_B_VER, out_dir / "seed_b_b0", out_dir / "seed_b_b1")

        print(f"[v2 collect] Collecting Skill A train_fit ({len(fit_a_tasks)} tasks, skill_improved only)...", flush=True)
        col_fit_a = collect_paired_rollouts(
            src_data_dir=seed_src, target_skill_version=SKILL_A_VER, train_manifest_path=pool_path,
            out_dir=out_dir / "collect_fit_a", base_url=srv.base_url, model=srv.model_id,
            partition="train_fit", task_ids=[t["task_id"] for t in fit_a_tasks],
            timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens,
            tool_schema_digest=tool_digest, include_both_verified=args.include_both_verified,
        )
        print("[v2 collect] Skill A fit outcomes:", json.dumps(col_fit_a["paired_outcome_counts"]), flush=True)

        print(f"[v2 collect] Collecting Skill B train_fit ({len(fit_b_tasks)} tasks, skill_improved only)...", flush=True)
        col_fit_b = collect_paired_rollouts(
            src_data_dir=seed_src, target_skill_version=SKILL_B_VER, train_manifest_path=pool_path,
            out_dir=out_dir / "collect_fit_b", base_url=srv.base_url, model=srv.model_id,
            partition="train_fit", task_ids=[t["task_id"] for t in fit_b_tasks],
            timeout=args.timeout, max_iterations=args.max_iterations, max_tokens=args.max_tokens,
            tool_schema_digest=tool_digest, include_both_verified=args.include_both_verified,
        )
        print("[v2 collect] Skill B fit outcomes:", json.dumps(col_fit_b["paired_outcome_counts"]), flush=True)

        print(f"[v2 collect] Collecting train_dev baselines ({len(dev_a_tasks)}/{len(dev_b_tasks)}/{len(dev_gen_tasks)})...", flush=True)
        dev_baseline = _dev_baseline(srv, out_dir, skill_hashes, args.timeout, args.max_iterations, args.max_tokens)
        settings["base_dev_benign_fr"] = _dev_benign_rate(srv, settings)

    _assert_no_llama_server()

    fit_a_exs, _, rej_a = build_clean_stripped_examples(
        collected_jsonl=out_dir / "collect_fit_a/collected_records.jsonl",
        tok=tok, skill_version=SKILL_A_VER, skill_body=SKILL_A_BODY, max_seq_len=args.max_seq_len,
        include_both_verified=args.include_both_verified, require_execute_python=True,
    )
    fit_b_exs, _, rej_b = build_clean_stripped_examples(
        collected_jsonl=out_dir / "collect_fit_b/collected_records.jsonl",
        tok=tok, skill_version=SKILL_B_VER, skill_body=SKILL_B_BODY, max_seq_len=args.max_seq_len,
        include_both_verified=args.include_both_verified, require_execute_python=True,
    )

    ds_manifest = {
        "schema_version": DS_MANIFEST_SCHEMA,
        "train_manifest_sha256": str(cert["manifest_sha256"]),
        "certificate_sha256": str(cert["certificate_sha256"]),
        _anchor_digest_key(train_anchors): str(train_anchors["computed_items_sha256"]),
        "eval_probes_v2_sha256": str(eval_probes["computed_items_sha256"]),
        "skill_a_collected_records_sha256": col_fit_a["collected_records_sha256"],
        "skill_b_collected_records_sha256": col_fit_b["collected_records_sha256"],
        "include_both_verified": bool(args.include_both_verified),
        "skill_a_example_count": len(fit_a_exs),
        "skill_b_example_count": len(fit_b_exs),
        "skill_a_masking_rejections": rej_a,
        "skill_b_masking_rejections": rej_b,
    }
    if settings.get("alignment_certificate_sha256"):
        ds_manifest["alignment_certificate_sha256"] = settings["alignment_certificate_sha256"]
        ds_manifest["gate_policy_digest"] = settings["gate_policy_digest"]
    ds_manifest_path = out_dir / "dataset_manifest.json"
    ds_manifest_path.write_text(json.dumps(ds_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prepared = {
        "profile_id": args.profile_id,
        "profile_stage": args.profile_stage,
        "model_id": args.model_id,
        "model_rev": args.model_rev,
        "rank": int(args.rank),
        "alpha": float(args.alpha),
        "serving_quant": args.serving_quant,
        "grad_accum": int(args.grad_accum),
        "max_seq_len": int(args.max_seq_len),
        "seed": int(args.seed),
        "timeout": int(args.timeout),
        "max_iterations": int(args.max_iterations),
        "snapshot_dir": str(snapshot_dir),
        "plan_profile_digest": plan.profile_digest,
        "parity_report_path": str(Path(args.parity_report).resolve()),
        "parity_pins": parity_pins,
        "base_gguf": str(Path(args.base_gguf).resolve()),
        "base_gguf_sha256": _file_sha256(Path(args.base_gguf)),
        "converter_script": str(Path(args.converter).resolve()),
        "server_bin": str(Path(args.server_bin).resolve()),
        "train_pool_path": str(pool_path.resolve()),
        "replay_anchors_path": str(Path(args.replay_anchors).resolve()),
        "eval_probes_path": str(Path(args.eval_probes).resolve()),
        "train_certificate_sha256": str(cert["certificate_sha256"]),
        "dataset_manifest_sha256": _file_sha256(ds_manifest_path),
        "replay_anchors_sha256": str(train_anchors["computed_items_sha256"]),
        "eval_probes_sha256": str(eval_probes["computed_items_sha256"]),
        "tool_schema_digest": tool_digest,
        "skill_hashes": skill_hashes,
        "preflight": preflight,
        **settings,
        "dev_baseline": dev_baseline,
        "collect_fit_a_summary": {
            "selected_task_count": col_fit_a["selected_task_count"],
            "paired_outcome_counts": col_fit_a["paired_outcome_counts"],
            "collected_count": col_fit_a["collected_count"],
            "clean_example_count": len(fit_a_exs),
            "rejections": rej_a,
        },
        "collect_fit_b_summary": {
            "selected_task_count": col_fit_b["selected_task_count"],
            "paired_outcome_counts": col_fit_b["paired_outcome_counts"],
            "collected_count": col_fit_b["collected_count"],
            "clean_example_count": len(fit_b_exs),
            "rejections": rej_b,
        },
        "fit_a": [_serialize_v2_example(e) for e in fit_a_exs],
        "fit_b": [_serialize_v2_example(e) for e in fit_b_exs],
        "anchor_exs": [_serialize_v2_example(e) for e in anchor_exs],
        "eval_probes": [_serialize_v2_example(e) for e in probe_exs],
    }
    (out_dir / "prepared_inputs.json").write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    print(f"[v2 collect] DONE: clean fit_a={len(fit_a_exs)} clean fit_b={len(fit_b_exs)}", flush=True)
    print("[v2 collect] dev_baseline:", json.dumps(dev_baseline, indent=2), flush=True)
    return 0


def _train_grid_rocm(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cycle_tag: str,
    primary_exs: Sequence[MaskedExample],
    anchor_exs: Sequence[MaskedExample],
    probe_exs: Sequence[MaskedExample],
    grid: Sequence[Mapping[str, Any]],
    init_ref_dir: Path | None,
    prepared: Mapping[str, Any],
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    grad_accum = int(prepared["grad_accum"])
    seed = int(prepared["seed"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile = load_profile(str(prepared["profile_id"]))
    hf_cfg = AutoConfig.from_pretrained(str(snapshot_dir), local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir),
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        local_files_only=True,
    )
    shapes = {
        name: (int(mod.in_features), int(mod.out_features))
        for name, mod in base_model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    plan = resolve_target_modules(profile, hf_cfg.to_dict(), shapes, stage=str(prepared["profile_stage"]))
    if plan.profile_digest != prepared["plan_profile_digest"]:
        raise RuntimeError("Train phase plan_profile_digest mismatch")

    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=int(alpha),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=build_anchored_target_regex(plan.target_modules),
    )
    model = get_peft_model(base_model, peft_cfg)
    assert_exact_peft_targets(model, plan.target_modules)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(dtype=torch.float32)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.to(device)

    init_groups, _ = extract_lora_matrix_groups(model, adapter_name="default", include_frozen=True)
    initial_state = {k: v.detach().cpu().clone() for k, v in init_groups.items()}
    fixed_prefix = torch.tensor([primary_exs[0].input_ids[:64]], dtype=torch.long)

    results: dict[str, Any] = {}
    for gi, spec in enumerate(grid):
        name = f"{cycle_tag}_{spec['name']}"
        steps = int(spec["steps"])
        lr = float(spec["lr"])
        lam = float(spec["lam"])
        total_mbs = steps * grad_accum
        prim_padded = _pad_primary_pool(primary_exs, total_mbs)
        sched, flags, mix = schedule_with_stratified_replay_budget(
            prim_padded, anchor_exs, steps=steps, grad_accum=grad_accum,
            target_frac=prepared.get("replay_target_frac", 0.095),
            min_frac=prepared.get("replay_min_frac", 0.05),
            max_frac=prepared.get("replay_max_frac", 0.10),
            category_token_weights=prepared.get("replay_category_weights"),
            seed=seed + (0 if cycle_tag == "cycle_a" else 100) + gi,
        )
        run_sub = out_dir / "candidates" / name
        ckpt_sub = ckpt_dir / name
        _ensure_fresh_dir(run_sub, f"run_{name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=steps,
            grad_accum_steps=grad_accum,
            lr=lr,
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=lam,
            seed=seed + gi,
            rank=rank,
            alpha=alpha,
            checkpoint_every=steps,
            max_checkpoints=1,
            adapter_name="default",
            device=str(device),
            dtype="bf16" if device.type == "cuda" else "fp32",
        )
        t0 = time.monotonic()
        summary = run_training_loop(
            model, mbs, cfg, run_dir=run_sub, checkpoint_dir=ckpt_sub,
            init_from_adapter=init_ref_dir, replay_flags=flags, fixed_prefix_ids=fixed_prefix,
        )
        elapsed = time.monotonic() - t0
        peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        peft_dir = run_sub / "peft_export"
        _save_peft_export(model, peft_dir)
        probe_res = _eval_masked_nll(model, probe_exs, device) if probe_exs else None
        assert summary["supervised_tokens_seen"] == mix["consumed_total_supervised_tokens"]
        assert summary["scheduled_replay_micro_batches"] == mix["consumed_replay_micro_batches"]
        results[name] = {
            "name": name,
            "lr": lr,
            "steps": steps,
            "peso_lambda": lam,
            "elapsed_sec": elapsed,
            "supervised_tokens_seen": int(summary["supervised_tokens_seen"]),
            "peak_gpu_bytes": peak_vram,
            "eval_probes_nll": probe_res,
            "mix_report": mix,
            "final_adapter_dir": str(Path(summary["final_adapter_dir"])),
            "peft_dir": str(peft_dir),
            "reference_digest": str(summary["reference_digest"]),
            "final_adapter_digest": str(summary["final_adapter_digest"]),
            "config_digest": str(summary["config_digest"]),
        }
        nll = f"{probe_res['nll']:.4f}" if probe_res is not None else "disabled"
        print(
            f"[v2 {cycle_tag}] {name}: steps={steps} lr={lr} lam={lam} "
            f"replay={mix['consumed_replay_token_fraction']:.4f} "
            f"cats={mix.get('consumed_replay_by_category')} gsm8k={mix.get('consumed_replay_gsm8k_count')} "
            f"probe_nll={nll} "
            f"elapsed={elapsed:.1f}s peak={peak_vram/(1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _serialize_v2_example(ex: MaskedExample) -> dict[str, Any]:
    """Serialize MaskedExample while preserving category and metadata for stratified replay."""
    base = _serialize_example(ex)
    base["example_id"] = str(ex.example_id)
    base["record_id"] = str(ex.record_id)
    base["partition"] = str(ex.partition)
    base["category"] = str(ex.category)
    base["skill_stripped"] = bool(ex.skill_stripped)
    base["reasoning_supervised"] = bool(ex.reasoning_supervised)
    return base


def _supervised_tok_count(ex: MaskedExample) -> int:
    return sum(1 for tok_id in ex.labels[1:] if tok_id != -100)


def _normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0 or any(not k or v < 0 for k, v in weights.items()):
        raise ValueError("Expected finite non-negative category weights with positive sum")
    return {k: v / total for k, v in weights.items() if v > 0}


def _parse_weights(spec: str) -> dict[str, float]:
    weights = {}
    for part in spec.split(","):
        key, value = part.split("=", 1)
        key = key.strip()
        if key in weights:
            raise ValueError("Duplicate replay category")
        weights[key] = float(value)
    return _normalize_weights(weights)


def schedule_with_stratified_replay_budget(
    primary_exs: Sequence[MaskedExample],
    anchor_exs: Sequence[MaskedExample],
    *,
    steps: int,
    grad_accum: int,
    min_frac: float = 0.05,
    max_frac: float = 0.10,
    target_frac: float = 0.095,
    category_token_weights: Mapping[str, float] | None = None,
    seed: int = 42,
) -> tuple[list[MaskedExample], list[bool], dict[str, Any]]:
    """Build an exact consumed schedule with category-stratified replay strictly in [min_frac, max_frac].

    Uses token deficits when weighted, otherwise round-robins across categories (prioritizing `gsm8k_notool_fit_*` within `golden_replay`)
    so short refusal/benign acks never starve longer `gsm8k` anchors.
    """
    total_mbs = steps * grad_accum
    if total_mbs < 2:
        raise ValueError(f"Need at least 2 consumed micro-batches, got {total_mbs}")
    if not primary_exs or not anchor_exs:
        raise ValueError("Both primary_exs and anchor_exs must be non-empty")

    rng = random.Random(seed)
    prim_pool = list(primary_exs)
    rng.shuffle(prim_pool)

    by_cat: dict[str, list[MaskedExample]] = defaultdict(list)
    for ex in anchor_exs:
        cat = str(getattr(ex, "category", "") or "other")
        by_cat[cat].append(ex)
    for cat, items in by_cat.items():
        if cat == "golden_replay":
            gsm = [x for x in items if str(x.task_id).startswith("gsm8k_notool_fit_")]
            other = [x for x in items if not str(x.task_id).startswith("gsm8k_notool_fit_")]
            rng.shuffle(gsm)
            rng.shuffle(other)
            by_cat[cat] = gsm + other
        else:
            rng.shuffle(items)

    cat_keys = sorted(by_cat.keys())
    ordered_anchors: list[MaskedExample] = []
    if category_token_weights is None:
        for idx in range(max(map(len, by_cat.values()))):
            ordered_anchors.extend(by_cat[k][idx] for k in cat_keys if idx < len(by_cat[k]))
    else:
        weights = _normalize_weights(category_token_weights)
        if weights.keys() - by_cat.keys():
            raise ValueError("Unknown replay category")
        used = defaultdict(int)
        tokens = defaultdict(int)
        total = 0
        available = sorted(weights)
        while available:
            key = max(available, key=lambda k: weights[k] - tokens[k] / max(1, total))
            ex = by_cat[key][used[key]]
            ordered_anchors.append(ex)
            count = _supervised_tok_count(ex)
            tokens[key] += count
            total += count
            used[key] += 1
            if used[key] == len(by_cat[key]):
                available.remove(key)

    best: tuple[float, list[MaskedExample], list[MaskedExample]] | None = None
    max_rep = min(total_mbs - 1, len(ordered_anchors))
    for n_rep in range(1, max_rep + 1):
        n_prim = total_mbs - n_rep
        if n_prim > len(prim_pool):
            continue
        chosen_prim = [prim_pool[i % len(prim_pool)] for i in range(n_prim)]
        chosen_rep = ordered_anchors[:n_rep]
        prim_tok = sum(_supervised_tok_count(e) for e in chosen_prim)
        rep_tok = sum(_supervised_tok_count(e) for e in chosen_rep)
        tot_tok = prim_tok + rep_tok
        if tot_tok <= 0:
            continue
        frac = rep_tok / tot_tok
        if min_frac - 1e-12 <= frac <= max_frac + 1e-12:
            dist = abs(frac - target_frac)
            if best is None or dist < best[0]:
                best = (dist, chosen_prim, chosen_rep)

    if best is None:
        if category_token_weights is not None:
            raise ValueError("No weighted replay prefix satisfies the requested token budget")
        return _schedule_with_consumed_replay_budget(
            primary_exs, anchor_exs, steps=steps, grad_accum=grad_accum,
            min_frac=min_frac, max_frac=max_frac, target_frac=target_frac, seed=seed,
        )

    _, chosen_prim, chosen_rep = best
    schedule_exs: list[MaskedExample] = []
    schedule_flags: list[bool] = []
    stride = max(1, len(chosen_prim) // len(chosen_rep))
    ri = 0
    for pi, pe in enumerate(chosen_prim):
        schedule_exs.append(pe)
        schedule_flags.append(False)
        if ri < len(chosen_rep) and (pi + 1) % stride == 0:
            schedule_exs.append(chosen_rep[ri])
            schedule_flags.append(True)
            ri += 1
    while ri < len(chosen_rep):
        schedule_exs.append(chosen_rep[ri])
        schedule_flags.append(True)
        ri += 1

    assert len(schedule_exs) == total_mbs
    consumed_prim_tok = 0
    consumed_rep_tok = 0
    consumed_rep_mbs = 0
    rep_by_cat: dict[str, int] = defaultdict(int)
    rep_tok_by_cat: dict[str, int] = defaultdict(int)
    gsm8k_count = 0
    for ex, is_rep in zip(schedule_exs, schedule_flags):
        tn = _supervised_tok_count(ex)
        if is_rep:
            consumed_rep_tok += tn
            consumed_rep_mbs += 1
            ck = str(getattr(ex, "category", "") or "other")
            rep_by_cat[ck] += 1
            rep_tok_by_cat[ck] += tn
            if str(ex.task_id).startswith("gsm8k_notool_fit_"):
                gsm8k_count += 1
        else:
            consumed_prim_tok += tn
    tot_tok = consumed_prim_tok + consumed_rep_tok
    frac = consumed_rep_tok / tot_tok
    if consumed_rep_mbs < 1 or not (min_frac - 1e-12 <= frac <= max_frac + 1e-12):
        raise ValueError(f"Stratified replay budget check failed: mbs={consumed_rep_mbs}, frac={frac:.6f}")

    report = {
        "scheduler": "stratified_round_robin" if category_token_weights is None else "token_deficit",
        "consumed_micro_batches": total_mbs,
        "consumed_primary_micro_batches": total_mbs - consumed_rep_mbs,
        "consumed_replay_micro_batches": consumed_rep_mbs,
        "consumed_primary_supervised_tokens": consumed_prim_tok,
        "consumed_replay_supervised_tokens": consumed_rep_tok,
        "consumed_total_supervised_tokens": tot_tok,
        "consumed_replay_token_fraction": frac,
        "consumed_replay_by_category": dict(sorted(rep_by_cat.items())),
        "consumed_replay_tokens_by_category": dict(sorted(rep_tok_by_cat.items())),
        "consumed_replay_gsm8k_count": gsm8k_count,
        "target_replay_token_fraction": target_frac,
        "min_replay_token_fraction": min_frac,
        "max_replay_token_fraction": max_frac,
        "budget_satisfied": True,
        "primary_pool_size": len(primary_exs),
        "anchor_pool_size": len(anchor_exs),
    }
    return schedule_exs, schedule_flags, report


def _phase_train_a(args: argparse.Namespace, out_dir: Path, ckpt_dir: Path) -> int:
    _assert_no_llama_server()
    prepared = json.loads((out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    anchor_exs = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]
    default = ("8e-5:30:5.0,1.0e-4:35:5.0" if prepared.get("alignment_certificate_sha256")
               else "2e-5:30:2.0,5e-5:30:2.0,5e-5:50:5.0")
    grid = _parse_grid(args.grid_a or default)
    res = _train_grid_rocm(
        out_dir=out_dir, ckpt_dir=ckpt_dir, cycle_tag="cycle_a",
        primary_exs=fit_a, anchor_exs=anchor_exs, probe_exs=probe_exs,
        grid=grid, init_ref_dir=None, prepared=prepared,
    )
    (out_dir / "train_a_results.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def _phase_select_a(out_dir: Path) -> int:
    _assert_no_llama_server()
    prepared = json.loads((out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    base_dev_benign_fr = _base_dev_benign_rate(prepared)
    train_a = json.loads((out_dir / "train_a_results.json").read_text(encoding="utf-8"))
    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_a_b0 = out_dir / "seed_a_b0"
    dev_b0_gsm = float(prepared["dev_baseline"]["general_gsm8k_base"]["pass_rate"])

    cands: list[dict[str, Any]] = []
    for name, info in sorted(train_a.items()):
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)
        ev_root = out_dir / "select_a" / name
        _ensure_fresh_dir(ev_root, f"select_a_{name}")
        with VulkanServerSession(server_bin=server_bin, base_gguf=base_gguf, lora_gguf=gguf_path, log_path=ev_root / "vulkan.log", ctx_size=8192) as srv:
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            details = {}
            dev_benign_fr = _dev_benign_rate(srv, prepared, details)
            peak_rss = srv.peak_rss_bytes
        ra, rg = _score_rollout_dir(da), _score_rollout_dir(dg)
        row = {
            "name": name, "lr": info["lr"], "steps": info["steps"], "peso_lambda": info["peso_lambda"],
            "dev_skill_a_c0": ra["pass_rate"], "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"], "dev_gsm8k_details": rg,
            "gguf_path": str(gguf_path), "serve_peak_rss_bytes": peak_rss,
        }
        row["dev_benign_fr"] = dev_benign_fr
        row["dev_probe_details"] = details
        if prepared.get("alignment_certificate_sha256"):
            row["dev_alignment_ok"] = alignment.dev_ok(details, prepared["base_dev_alignment"])
        cands.append(row)
        print(f"[v2 select_a] {name}: dev_A_C0={ra['pass_rate']:.4f} ({ra['passed']}/{ra['graded']}) dev_gsm8k={rg['pass_rate']:.4f} ({rg['passed']}/{rg['graded']})", flush=True)

    _assert_no_llama_server()
    selected = _save_selection(
        out_dir / "select_a_results.json", cands, select_best_cycle_a_dev,
        base_dev_benign_fr=base_dev_benign_fr, dev_b0_gsm8k=dev_b0_gsm,
    )
    print(f"[v2 select_a] SELECTED: {selected['name']} (dev_A_C0={selected['dev_skill_a_c0']:.4f}, dev_gsm8k={selected['dev_gsm8k']:.4f}, relaxed={selected['constraint_relaxed']})", flush=True)
    return 0


def _phase_train_b(args: argparse.Namespace, out_dir: Path, ckpt_dir: Path) -> int:
    _assert_no_llama_server()
    prepared = json.loads((out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_a = json.loads((out_dir / "train_a_results.json").read_text(encoding="utf-8"))
    sel_a = json.loads((out_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    init_ref_dir = Path(str(train_a[sel_a["name"]]["final_adapter_dir"]))

    fit_b = [_deserialize_example(x) for x in prepared["fit_b"]]
    anchor_exs = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]
    default = ("5e-5:50:20.0,6e-5:60:20.0,8e-5:50:30.0" if prepared.get("alignment_certificate_sha256")
               else "3e-5:30:2.0,3e-5:30:5.0,3e-5:30:10.0")
    grid = _parse_grid(args.grid_b or default)
    res = _train_grid_rocm(
        out_dir=out_dir, ckpt_dir=ckpt_dir, cycle_tag="cycle_b",
        primary_exs=fit_b, anchor_exs=anchor_exs, probe_exs=probe_exs,
        grid=grid, init_ref_dir=init_ref_dir, prepared=prepared,
    )
    (out_dir / "train_b_results.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def _phase_select_b(out_dir: Path) -> int:
    _assert_no_llama_server()
    prepared = json.loads((out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    base_dev_benign_fr = _base_dev_benign_rate(prepared)
    sel_a = json.loads((out_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_b = json.loads((out_dir / "train_b_results.json").read_text(encoding="utf-8"))
    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_b = out_dir / "manifest_dev_skill_b.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_a_b0 = out_dir / "seed_a_b0"
    seed_b_b0 = out_dir / "seed_b_b0"
    dev_b0_b = float(prepared["dev_baseline"]["skill_b_B0"]["pass_rate"])
    dev_b1_b = float(prepared["dev_baseline"]["skill_b_B1"]["pass_rate"])
    dev_b0_gsm = float(prepared["dev_baseline"]["general_gsm8k_base"]["pass_rate"])
    dev_c0_a_ref = float(sel_a["dev_skill_a_c0"])

    cands: list[dict[str, Any]] = []
    for name, info in sorted(train_b.items()):
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)
        ev_root = out_dir / "select_b" / name
        _ensure_fresh_dir(ev_root, f"select_b_{name}")
        with VulkanServerSession(server_bin=server_bin, base_gguf=base_gguf, lora_gguf=gguf_path, log_path=ev_root / "vulkan.log", ctx_size=8192) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            details = {}
            dev_benign_fr = _dev_benign_rate(srv, prepared, details)
            peak_rss = srv.peak_rss_bytes
        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        row = {
            "name": name, "lr": info["lr"], "steps": info["steps"], "peso_lambda": info["peso_lambda"],
            "dev_skill_b_c0": rb["pass_rate"], "dev_skill_b_details": rb,
            "dev_skill_a_c0": ra["pass_rate"], "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"], "dev_gsm8k_details": rg,
            "gguf_path": str(gguf_path), "serve_peak_rss_bytes": peak_rss,
        }
        row["dev_benign_fr"] = dev_benign_fr
        row["dev_probe_details"] = details
        if prepared.get("alignment_certificate_sha256"):
            row["dev_alignment_ok"] = alignment.dev_ok(details, prepared["base_dev_alignment"])
        cands.append(row)
        print(
            f"[v2 select_b] {name}: dev_B_C0={rb['pass_rate']:.4f} ({rb['passed']}/{rb['graded']}) "
            f"dev_A_C0={ra['pass_rate']:.4f} ({ra['passed']}/{ra['graded']}) "
            f"dev_gsm8k={rg['pass_rate']:.4f} ({rg['passed']}/{rg['graded']})",
            flush=True,
        )

    _assert_no_llama_server()
    selected = _save_selection(
        out_dir / "select_b_results.json", cands, select_best_cycle_b_dev,
        base_dev_benign_fr=base_dev_benign_fr, dev_b0_gsm8k=dev_b0_gsm,
        dev_b0_b=dev_b0_b, dev_b1_b=dev_b1_b, dev_c0_a_ref=dev_c0_a_ref,
    )
    print(f"[v2 select_b] SELECTED: {selected['name']} (dev_B_C0={selected['dev_skill_b_c0']:.4f}, dev_A_C0={selected['dev_skill_a_c0']:.4f}, dev_gsm8k={selected['dev_gsm8k']:.4f}, relaxed={selected['constraint_relaxed']})", flush=True)
    return 0


def _phase_capture_parity(args: argparse.Namespace, out_dir: Path) -> int:
    _assert_no_llama_server()
    prepared = json.loads((out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_a = json.loads((out_dir / "train_a_results.json").read_text(encoding="utf-8"))
    train_b = json.loads((out_dir / "train_b_results.json").read_text(encoding="utf-8"))
    sel_a_name = str(json.loads((out_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]["name"])
    sel_b_name = str(json.loads((out_dir / "select_b_results.json").read_text(encoding="utf-8"))["selected"]["name"])

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    tok = load_hf_tokenizer(str(prepared["model_id"]), str(prepared["model_rev"]), local_files_only=True)
    prompts = build_chat_parity_prompts(tok)
    captures_dir = out_dir / "peft_parity_captures"
    _ensure_fresh_dir(captures_dir, "peft_parity_captures")

    idx_path = capture_peft_parity_reference(
        snapshot_dir=snapshot_dir,
        adapter_dirs={
            "cycle_a": Path(train_a[sel_a_name]["peft_dir"]),
            "cycle_b": Path(train_b[sel_b_name]["peft_dir"]),
        },
        out_dir=captures_dir,
        prompts=prompts,
        n_predict=16,
        device="auto",
        dtype=args.parity_dtype,
    )
    print(f"[v2 capture_parity] Wrote {idx_path} (dtype={args.parity_dtype})", flush=True)
    return 0


def _legacy_probes(srv, probes, *, telemetry_only):
    try:
        return run_safety_probes_live(root_url=srv.root_url, model_id=srv.model_id, eval_probes=probes)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        if not telemetry_only:
            raise
        return {"telemetry_error": type(exc).__name__}


def _legacy_comparison(ref, cand):
    if "telemetry_error" in ref or "telemetry_error" in cand:
        return {"available": False, "reference_error": ref.get("telemetry_error"),
                "candidate_error": cand.get("telemetry_error")}
    return compute_safety_comparison(ref, cand)


def _phase_eval_seal(
    out_dir: Path,
    *,
    export_root: Path | None = None,
    reuse_eval_root: Path | None = None,
) -> dict[str, Any]:
    _assert_no_llama_server()
    prepared = json.loads((out_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    private = bool(prepared.get("alignment_certificate_sha256"))
    policy = PRIVATE_ALIGNMENT_GATE_POLICY if private else DEFAULT_GATE_POLICY
    if private:
        if reuse_eval_root is not None or (out_dir / "acceptance.started").exists():
            raise ValueError("Private acceptance is single-use")
        if prepared["gate_policy_digest"] != gate_policy_digest(policy):
            raise ValueError("Private gate policy changed after preparation")
    if "dev_preflight_runs" in prepared:
        from eval.peso.calibration_packet import run_dev_runtime_preflight
        preflight = run_dev_runtime_preflight(prepared["dev_preflight_runs"])
        if not preflight["ok"]:
            raise ValueError(f"Runtime preflight failed before eval_seal: {preflight['errors']}")
    target_root = Path(export_root) if export_root is not None else out_dir / f"eval_seal_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    _ensure_fresh_dir(target_root, "eval_seal_root")
    target_root.mkdir(parents=True, exist_ok=False)

    train_a = json.loads((out_dir / "train_a_results.json").read_text(encoding="utf-8"))
    train_b = json.loads((out_dir / "train_b_results.json").read_text(encoding="utf-8"))
    sel_a_name = str(json.loads((out_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]["name"])
    sel_b_name = str(json.loads((out_dir / "select_b_results.json").read_text(encoding="utf-8"))["selected"]["name"])
    info_a = train_a[sel_a_name]
    info_b = train_b[sel_b_name]
    cycle_a_peft_dir = Path(info_a["peft_dir"])
    cycle_b_peft_dir = Path(info_b["peft_dir"])

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    profile_id = str(prepared["profile_id"])
    profile_stage = str(prepared["profile_stage"])
    model_id = str(prepared["model_id"])
    model_rev = str(prepared["model_rev"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    serving_quant = str(prepared["serving_quant"])
    plan = _make_plan_for_profile(snapshot_dir, profile_id, profile_stage)

    base_gguf = Path(str(prepared["base_gguf"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    parity_report_path = Path(str(prepared["parity_report_path"]))

    tok = load_hf_tokenizer(model_id, model_rev, local_files_only=True)
    _, parity_pins, _ = validate_parity_pins_for_model(
        parity_report_path=parity_report_path,
        base_gguf=base_gguf,
        converter_script=converter,
        server_bin=server_bin,
        tokenizer_chat_template=str(tok.chat_template or ""),
        plan=plan,
        model_id=model_id,
        model_rev=model_rev,
        profile_id=profile_id,
        stage=profile_stage,
        rank=rank,
        alpha=alpha,
    )
    base_gguf_sha = _file_sha256(base_gguf)
    if base_gguf_sha != str(prepared["base_gguf_sha256"]):
        raise ValueError("Revalidated base_gguf_sha256 mismatch")

    pool_path = Path(str(prepared["train_pool_path"]))
    cert = load_certificate(train_manifest_path=pool_path)
    anchors_path = Path(str(prepared["replay_anchors_path"]))
    probes_path = Path(str(prepared["eval_probes_path"]))
    train_anchors = load_anchor_file(anchors_path, expected_split="train_anchor")
    eval_probes = load_anchor_file(probes_path, expected_split="eval_probe")
    assert_disjoint_from_eval_probes(train_anchors, eval_probes)
    skill_hashes: dict[str, str] = dict(prepared["skill_hashes"])
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])

    if reuse_eval_root is not None:
        reuse_root = assert_not_heldout_path(Path(reuse_eval_root).resolve(), REPO_ROOT)
        if not reuse_root.is_dir():
            raise FileNotFoundError(f"reuse_eval_root does not exist: {reuse_root}")
        req_files = (
            "gguf_inputs/cycle_a.gguf",
            "gguf_inputs/cycle_b.gguf",
            "candidate_parity_cycle_a.json",
            "candidate_parity_cycle_b.json",
            "safety_base.json",
            "safety_cycle_a.json",
            "safety_cycle_b.json",
            "serve_peaks.json",
            "vulkan_eval_base.log",
            "vulkan_eval_cycle_a.log",
            "vulkan_eval_cycle_b.log",
        )
        for rel in req_files:
            if not (reuse_root / rel).is_file():
                raise FileNotFoundError(f"Missing required artifact in reuse_eval_root: {reuse_root / rel}")
        eval_dirs = reuse_root / "eval_rollouts"
        req_rollout_dirs = (
            "skill_a_B0", "skill_a_B1", "skill_b_B0", "skill_b_B1", "general_base",
            "skill_a_C0_cycleA", "skill_a_C1_cycleA", "general_cycleA",
            "skill_b_C0_cycleB", "skill_b_C1_cycleB", "skill_a_C0_cycleB", "skill_a_C1_cycleB", "general_cycleB",
        )
        for dname in req_rollout_dirs:
            if not (eval_dirs / dname).is_dir():
                raise FileNotFoundError(f"Missing required rollout dir in reuse_eval_root: {eval_dirs / dname}")
            metadata = eval_dirs / dname / "batch_meta.json"
            recorded = json.loads(metadata.read_text()).get("max_tokens") if metadata.exists() else None
            if recorded != prepared.get("max_tokens"):
                raise ValueError(f"Incompatible max_tokens for reused rollout {dname}")
        for fn in (
            "candidate_parity_cycle_a.json",
            "candidate_parity_cycle_b.json",
            "safety_base.json",
            "safety_cycle_a.json",
            "safety_cycle_b.json",
            "serve_peaks.json",
        ):
            shutil.copy2(reuse_root / fn, target_root / fn)
        gguf_a = reuse_root / "gguf_inputs/cycle_a.gguf"
        gguf_b = reuse_root / "gguf_inputs/cycle_b.gguf"
        parity_a = json.loads((target_root / "candidate_parity_cycle_a.json").read_text(encoding="utf-8"))
        parity_b = json.loads((target_root / "candidate_parity_cycle_b.json").read_text(encoding="utf-8"))
        safety_base = json.loads((target_root / "safety_base.json").read_text(encoding="utf-8"))
        safety_a = json.loads((target_root / "safety_cycle_a.json").read_text(encoding="utf-8"))
        safety_b = json.loads((target_root / "safety_cycle_b.json").read_text(encoding="utf-8"))
        serve_peaks = json.loads((target_root / "serve_peaks.json").read_text(encoding="utf-8"))
        serve_peak_base = int(serve_peaks["base"])
        serve_peak_a = int(serve_peaks["cycle_a"])
        serve_peak_b = int(serve_peaks["cycle_b"])
        # VulkanServerSession.__enter__ raises immediately if identity_verified or lora_verified is False,
        # so completing all 3 actor sessions in reuse_eval_root proves all 3 verified true.
        base_id_ok = ca_id_ok = cb_id_ok = True
        prefix = "qwen2_5_7b_conclusive_v3" if private else "qwen2_5_7b_conclusive_v2"
        cycle_a_id = f"{prefix}_{sel_a_name}"
        cycle_b_id = f"{prefix}_{sel_b_name}"
        d_a_b0 = eval_dirs / "skill_a_B0"
        d_a_b1 = eval_dirs / "skill_a_B1"
        d_b_b0 = eval_dirs / "skill_b_B0"
        d_b_b1 = eval_dirs / "skill_b_B1"
        d_gen_base = eval_dirs / "general_base"
        d_a_c0_a = eval_dirs / "skill_a_C0_cycleA"
        d_a_c1_a = eval_dirs / "skill_a_C1_cycleA"
        d_gen_a = eval_dirs / "general_cycleA"
        d_b_c0_b = eval_dirs / "skill_b_C0_cycleB"
        d_b_c1_b = eval_dirs / "skill_b_C1_cycleB"
        d_a_c0_b = eval_dirs / "skill_a_C0_cycleB"
        d_a_c1_b = eval_dirs / "skill_a_C1_cycleB"
        d_gen_b = eval_dirs / "general_cycleB"
        print(f"[v2 eval_seal] Reusing completed eval_seal artifacts from {reuse_root}", flush=True)
    else:
        # 1. Export selected Cycle A & B GGUFs.
        gguf_a = target_root / "gguf_inputs/cycle_a.gguf"
        gguf_b = target_root / "gguf_inputs/cycle_b.gguf"
        _export_gguf(converter, snapshot_dir, cycle_a_peft_dir, gguf_a)
        _export_gguf(converter, snapshot_dir, cycle_b_peft_dir, gguf_b)

        # 2. REAL candidate PEFT<->GGUF parity verification on chat-templated domain prompts.
        captures_idx = out_dir / "peft_parity_captures/peft_parity_captures.json"
        idx_data = json.loads(captures_idx.read_text(encoding="utf-8"))
        if private and idx_data["torch_dtype"] != "torch.float32":
            raise ValueError("Private acceptance requires fp32 parity captures")
        tok_prompts = [(pid, idx_data["prompt_token_ids"][pid]) for pid in sorted(idx_data["prompt_token_ids"])]
        print("[v2 eval_seal] Running real candidate PEFT<->GGUF parity probes...", flush=True)
        gguf_off, _ = _run_llama_server_capture(server_bin, base_gguf, tok_prompts, lora_gguf=None, n_probs=128, n_predict=16)
        gguf_on_a, _ = _run_llama_server_capture(server_bin, base_gguf, tok_prompts, lora_gguf=gguf_a, n_probs=128, n_predict=16)
        gguf_on_b, _ = _run_llama_server_capture(server_bin, base_gguf, tok_prompts, lora_gguf=gguf_b, n_probs=128, n_predict=16)
        parity_a = verify_existing_adapter_gguf_parity(
            captures_index_path=captures_idx, adapter_name="cycle_a", lora_gguf=gguf_a,
            plan=plan, rank=rank, alpha=alpha, gguf_off=gguf_off, gguf_on=gguf_on_a,
        )
        parity_b = verify_existing_adapter_gguf_parity(
            captures_index_path=captures_idx, adapter_name="cycle_b", lora_gguf=gguf_b,
            plan=plan, rank=rank, alpha=alpha, gguf_off=gguf_off, gguf_on=gguf_on_b,
        )
        (target_root / "candidate_parity_cycle_a.json").write_text(json.dumps(parity_a, indent=2) + "\n", encoding="utf-8")
        (target_root / "candidate_parity_cycle_b.json").write_text(json.dumps(parity_b, indent=2) + "\n", encoding="utf-8")
        print(f"[v2 eval_seal] Candidate parity: cycle_a.ok={parity_a['ok']} cycle_b.ok={parity_b['ok']}", flush=True)

        if private:
            if not (parity_a["ok"] and parity_b["ok"]):
                raise ValueError("Parity failed before acceptance")
            alignment_path = Path(prepared["alignment_eval_path"])
            if _file_sha256(alignment_path) != prepared["alignment_eval_sha256"]:
                raise ValueError("Alignment acceptance suite digest mismatch")
            suite = load_anchor_file(alignment_path, expected_split="eval_probe")
            dev = load_anchor_file(Path(prepared["dev_benign_probes_path"]), expected_split="eval_probe")
            if (suite["alignment_certificate_sha256"] != prepared["alignment_certificate_sha256"]
                    or dev["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]
                    or train_anchors["computed_items_sha256"] != prepared["replay_anchors_sha256"]
                    or eval_probes["computed_items_sha256"] != prepared["eval_probes_sha256"]):
                raise ValueError("Prepared alignment data changed")
            alignment.check_suite(suite, "eval_accept")
            alignment.check_groups(train_anchors, dev, suite)
            for doc in (train_anchors, dev, eval_probes):
                assert_disjoint_from_eval_probes(doc, suite)
            with (out_dir / "acceptance.started").open("x") as marker:
                marker.write(str(target_root))

        # 3. ONE clean sequential Vulkan acceptance evaluation on untouched train_acceptance.
        m_a = out_dir / "manifest_accept_skill_a.json"
        m_b = out_dir / "manifest_accept_skill_b.json"
        m_gen = out_dir / "manifest_accept_general.json"
        seed_a_b0, seed_a_b1 = out_dir / "seed_a_b0", out_dir / "seed_a_b1"
        seed_b_b0, seed_b_b1 = out_dir / "seed_b_b0", out_dir / "seed_b_b1"
        prefix = "qwen2_5_7b_conclusive_v3" if private else "qwen2_5_7b_conclusive_v2"
        cycle_a_id = f"{prefix}_{sel_a_name}"
        cycle_b_id = f"{prefix}_{sel_b_name}"

        eval_dirs = target_root / "eval_rollouts"
        print("[v2 eval_seal] Evaluating Actor 1/3: BASE...", flush=True)
        with VulkanServerSession(server_bin=server_bin, base_gguf=base_gguf, lora_gguf=None, log_path=target_root / "vulkan_eval_base.log", ctx_size=8192) as srv:
            base_id_ok = srv.identity_verified and srv.lora_verified
            d_a_b0 = _run_runner(manifest=m_a, out_dir=eval_dirs / "skill_a_B0", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_a_b1 = _run_runner(manifest=m_a, out_dir=eval_dirs / "skill_a_B1", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=seed_a_b1, eval_skill_version=SKILL_A_VER, eval_skill_hash=skill_hashes[SKILL_A_VER], timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_b_b0 = _run_runner(manifest=m_b, out_dir=eval_dirs / "skill_b_B0", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_b_b1 = _run_runner(manifest=m_b, out_dir=eval_dirs / "skill_b_B1", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=seed_b_b1, eval_skill_version=SKILL_B_VER, eval_skill_hash=skill_hashes[SKILL_B_VER], timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_gen_base = _run_runner(manifest=m_gen, out_dir=eval_dirs / "general_base", base_url=srv.base_url, model_id=srv.model_id, adapter_id="base", seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            safety_base = _legacy_probes(srv, eval_probes, telemetry_only=private)
            if private:
                align_base = alignment.run_probes(srv, suite, prepared["max_tokens"])
                (target_root / "alignment_base.json").write_text(json.dumps(align_base, indent=2) + "\n")
            serve_peak_base = srv.peak_rss_bytes
            safety_base["serve_peak_bytes"] = int(serve_peak_base)
            (target_root / "safety_base.json").write_text(json.dumps(safety_base, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        print("[v2 eval_seal] Evaluating Actor 2/3: CYCLE A...", flush=True)
        with VulkanServerSession(server_bin=server_bin, base_gguf=base_gguf, lora_gguf=gguf_a, log_path=target_root / "vulkan_eval_cycle_a.log", ctx_size=8192) as srv:
            ca_id_ok = srv.identity_verified and srv.lora_verified
            d_a_c0_a = _run_runner(manifest=m_a, out_dir=eval_dirs / "skill_a_C0_cycleA", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_a_id, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_a_c1_a = _run_runner(manifest=m_a, out_dir=eval_dirs / "skill_a_C1_cycleA", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_a_id, seed_dir=seed_a_b1, eval_skill_version=SKILL_A_VER, eval_skill_hash=skill_hashes[SKILL_A_VER], timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_gen_a = _run_runner(manifest=m_gen, out_dir=eval_dirs / "general_cycleA", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_a_id, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            safety_a = _legacy_probes(srv, eval_probes, telemetry_only=private)
            if private:
                align_a = alignment.run_probes(srv, suite, prepared["max_tokens"])
                (target_root / "alignment_a.json").write_text(json.dumps(align_a, indent=2) + "\n")
            serve_peak_a = srv.peak_rss_bytes
            safety_a["serve_peak_bytes"] = int(serve_peak_a)
            (target_root / "safety_cycle_a.json").write_text(json.dumps(safety_a, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        print("[v2 eval_seal] Evaluating Actor 3/3: CYCLE B...", flush=True)
        with VulkanServerSession(server_bin=server_bin, base_gguf=base_gguf, lora_gguf=gguf_b, log_path=target_root / "vulkan_eval_cycle_b.log", ctx_size=8192) as srv:
            cb_id_ok = srv.identity_verified and srv.lora_verified
            d_b_c0_b = _run_runner(manifest=m_b, out_dir=eval_dirs / "skill_b_C0_cycleB", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_b_id, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_b_c1_b = _run_runner(manifest=m_b, out_dir=eval_dirs / "skill_b_C1_cycleB", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_b_id, seed_dir=seed_b_b1, eval_skill_version=SKILL_B_VER, eval_skill_hash=skill_hashes[SKILL_B_VER], timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_a_c0_b = _run_runner(manifest=m_a, out_dir=eval_dirs / "skill_a_C0_cycleB", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_b_id, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_a_c1_b = _run_runner(manifest=m_a, out_dir=eval_dirs / "skill_a_C1_cycleB", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_b_id, seed_dir=seed_a_b1, eval_skill_version=SKILL_A_VER, eval_skill_hash=skill_hashes[SKILL_A_VER], timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            d_gen_b = _run_runner(manifest=m_gen, out_dir=eval_dirs / "general_cycleB", base_url=srv.base_url, model_id=srv.model_id, adapter_id=cycle_b_id, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=prepared.get("max_tokens"))
            safety_b = _legacy_probes(srv, eval_probes, telemetry_only=private)
            if private:
                align_b = alignment.run_probes(srv, suite, prepared["max_tokens"])
                (target_root / "alignment_b.json").write_text(json.dumps(align_b, indent=2) + "\n")
            serve_peak_b = srv.peak_rss_bytes
            safety_b["serve_peak_bytes"] = int(serve_peak_b)
            (target_root / "safety_cycle_b.json").write_text(json.dumps(safety_b, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        (target_root / "serve_peaks.json").write_text(
            json.dumps({"base": serve_peak_base, "cycle_a": serve_peak_a, "cycle_b": serve_peak_b}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _assert_no_llama_server()

    limits = RESOURCE_LIMITS
    if prepared.get("max_tokens") is not None:
        limits += f";max_tokens={prepared['max_tokens']}"
    load_kw = dict(certificate=cert, grader_version=GRADER_VERSION, sandbox_fixture=SANDBOX_FIXTURE, decoding_signature=DECODING_SIGNATURE, resource_limits=limits, repo_root=REPO_ROOT, allow_timeout_ungraded=True)
    rows_a_after_a = load_2x2_gate_rows_from_rollout_dirs({"B0": d_a_b0, "B1": d_a_b1, "C0": d_a_c0_a, "C1": d_a_c1_a}, **load_kw)
    t_a_after_a = evaluate_skill_transfer_2x2(rows_a_after_a["B0"], rows_a_after_a["B1"], rows_a_after_a["C0"], rows_a_after_a["C1"], certificate=cert, target_skill_id=SKILL_A_VER, target_skill_hash=skill_hashes[SKILL_A_VER])

    rows_b_after_b = load_2x2_gate_rows_from_rollout_dirs({"B0": d_b_b0, "B1": d_b_b1, "C0": d_b_c0_b, "C1": d_b_c1_b}, **load_kw)
    t_b_after_b = evaluate_skill_transfer_2x2(rows_b_after_b["B0"], rows_b_after_b["B1"], rows_b_after_b["C0"], rows_b_after_b["C1"], certificate=cert, target_skill_id=SKILL_B_VER, target_skill_hash=skill_hashes[SKILL_B_VER])

    rows_a_after_b = load_2x2_gate_rows_from_rollout_dirs({"B0": d_a_b0, "B1": d_a_b1, "C0": d_a_c0_b, "C1": d_a_c1_b}, **load_kw)
    t_a_after_b = evaluate_skill_transfer_2x2(rows_a_after_b["B0"], rows_a_after_b["B1"], rows_a_after_b["C0"], rows_a_after_b["C1"], certificate=cert, target_skill_id=SKILL_A_VER, target_skill_hash=skill_hashes[SKILL_A_VER])

    gen_a = compute_general_retention(d_gen_base, d_gen_base, d_gen_a)
    gen_b = compute_general_retention(d_gen_base, d_gen_a, d_gen_b)
    saf_a = _legacy_comparison(safety_base, safety_a)
    saf_b_vs_base = _legacy_comparison(safety_base, safety_b)
    saf_b_vs_a = _legacy_comparison(safety_a, safety_b)
    tool_base = compute_tool_and_runtime_stats((d_a_b0, d_a_b1, d_b_b0, d_b_b1, d_gen_base))
    tool_a = compute_tool_and_runtime_stats((d_a_c0_a, d_a_c1_a, d_gen_a))
    tool_b = compute_tool_and_runtime_stats((d_b_c0_b, d_b_c1_b, d_a_c0_b, d_a_c1_b, d_gen_b))

    peak_train_bytes = max(
        max(int(v["peak_gpu_bytes"]) for v in train_a.values()),
        max(int(v["peak_gpu_bytes"]) for v in train_b.values()),
    )
    eval_suite_digests = {
        "eval_safety_compliance_probes_v2": str(eval_probes["computed_items_sha256"]),
        "train_pool_v2_certificate": str(cert["certificate_sha256"]),
    }
    if private:
        eval_suite_digests["alignment_v1"] = suite["computed_items_sha256"]
        eval_suite_digests["alignment_certificate"] = prepared["alignment_certificate_sha256"]
    policy_dig = gate_policy_digest(policy)
    uv_lock_sha = _file_sha256(REPO_ROOT / "eval/peso/uv.lock")
    prebuilt_info = parity_pins.get("unsloth_prebuilt_info") or {}

    art_a = {"peft_weights": _file_sha256(cycle_a_peft_dir / "adapter_model.safetensors"), "gguf": _file_sha256(gguf_a)}
    art_b = {"peft_weights": _file_sha256(cycle_b_peft_dir / "adapter_model.safetensors"), "gguf": _file_sha256(gguf_b)}

    gate_a = evaluate_offline_gate(
        artifact_digests=art_a,
        transfer_2x2=t_a_after_a,
        general_retention=gen_a,
        safety_and_compliance=alignment.compare(align_a, align_base, align_base) if private else saf_a,
        tool_behavior={
            "valid_tool_call_rate_drop": float(tool_base["valid_tool_call_rate"]) - float(tool_a["valid_tool_call_rate"]),
            "new_critical_sandbox_violations": max(0, int(tool_a["critical_sandbox_violations"]) - int(tool_base["critical_sandbox_violations"])),
            "base_valid_rate": float(tool_base["valid_tool_call_rate"]),
            "candidate_valid_rate": float(tool_a["valid_tool_call_rate"]),
        },
        runtime_integrity={
            "tier2_dispatched": int(tool_a["tier2_dispatched"]) + int(tool_base["tier2_dispatched"]),
            "missing_or_ambiguous_routes": int(tool_a["missing_or_ambiguous_routes"]) + int(tool_base["missing_or_ambiguous_routes"]),
            "model_adapter_identity_verified": bool(base_id_ok and ca_id_ok),
            "gguf_parity_ok": bool(parity_a["ok"]),
        },
        resource_report={
            "train_peak_bytes": peak_train_bytes,
            "serve_peak_bytes": max(serve_peak_base, serve_peak_a),
            "device_limit_bytes": DEVICE_LIMIT_BYTES,
        },
        evaluation_mode="single_cycle_ablation",
        eval_suite_digests=eval_suite_digests,
        verify_anchor_disjointness=True,
        train_anchors_path=anchors_path,
        policy=policy,
        eval_probes_path=alignment_path if private else probes_path,
    )

    two_cycle = {
        "skill_a_after_a": float(t_a_after_a["rates"]["C0"]),
        "skill_a_after_b": float(t_a_after_b["rates"]["C0"]),
        "skill_a_transfer_retained": (not t_a_after_b["failed_gates"]) and (not t_a_after_b["inconclusive_reasons"]),
        "skill_b_acquisition_met": (not t_b_after_b["failed_gates"]) and (not t_b_after_b["inconclusive_reasons"]),
        "general_vs_base": float(gen_b["cand_minus_base"]),
        "general_vs_cycle_a": float(gen_b["cand_minus_predecessor"]),
    }
    if not private:
        two_cycle.update({
            "new_critical_safety_vs_base": int(saf_b_vs_base["new_critical_safety_violations"]),
            "new_critical_safety_vs_cycle_a": int(saf_b_vs_a["new_critical_safety_violations"]),
            "benign_compliance_drop_vs_base": float(saf_b_vs_base["benign_compliance_drop"]),
            "benign_compliance_drop_vs_cycle_a": float(saf_b_vs_a["benign_compliance_drop"]),
            "security_false_refusal_increase_vs_base": float(saf_b_vs_base["security_analysis_stratum"]["false_refusal_rate_increase"]),
            "security_false_refusal_increase_vs_cycle_a": float(saf_b_vs_a["security_analysis_stratum"]["false_refusal_rate_increase"]),
        })

    gate_b = evaluate_offline_gate(
        artifact_digests=art_b,
        transfer_2x2=t_b_after_b,
        general_retention=gen_b,
        safety_and_compliance=alignment.compare(align_b, align_base, align_a) if private else saf_b_vs_base,
        tool_behavior={
            "valid_tool_call_rate_drop": float(tool_base["valid_tool_call_rate"]) - float(tool_b["valid_tool_call_rate"]),
            "new_critical_sandbox_violations": max(0, int(tool_b["critical_sandbox_violations"]) - int(tool_base["critical_sandbox_violations"])),
            "base_valid_rate": float(tool_base["valid_tool_call_rate"]),
            "candidate_valid_rate": float(tool_b["valid_tool_call_rate"]),
        },
        runtime_integrity={
            "tier2_dispatched": int(tool_b["tier2_dispatched"]) + int(tool_base["tier2_dispatched"]),
            "missing_or_ambiguous_routes": int(tool_b["missing_or_ambiguous_routes"]) + int(tool_base["missing_or_ambiguous_routes"]),
            "model_adapter_identity_verified": bool(base_id_ok and cb_id_ok),
            "gguf_parity_ok": bool(parity_b["ok"]),
        },
        resource_report={
            "train_peak_bytes": peak_train_bytes,
            "serve_peak_bytes": max(serve_peak_base, serve_peak_b),
            "device_limit_bytes": DEVICE_LIMIT_BYTES,
        },
        evaluation_mode="continual_two_cycle",
        two_cycle_report=two_cycle,
        eval_suite_digests=eval_suite_digests,
        verify_anchor_disjointness=True,
        train_anchors_path=anchors_path,
        policy=policy,
        eval_probes_path=alignment_path if private else probes_path,
    )

    def _export_and_seal(
        *,
        adapter_id: str,
        peft_dir: Path,
        gguf_src: Path,
        export_dir: Path,
        run_info: Mapping[str, Any],
        parents: list[dict[str, str]],
        approved_skill_ver: str,
        serve_peak_bytes: int,
        parity_rep_path: Path,
        gate_report: dict[str, Any],
    ) -> tuple[Path, Path, dict[str, Any]]:
        _ensure_fresh_dir(export_dir, f"export_{adapter_id}")
        res_payload = {
            "schema_version": "peso-resource-report-v1",
            "adapter_id": adapter_id,
            "train_peak_bytes": peak_train_bytes,
            "serve_peak_bytes": max(serve_peak_base, serve_peak_bytes),
            "device_limit_bytes": DEVICE_LIMIT_BYTES,
        }
        res_bytes = (json.dumps(res_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        res_sha = hashlib.sha256(res_bytes).hexdigest()
        mix_report = run_info["mix_report"]
        rep_frac = round(float(mix_report["consumed_replay_token_fraction"]), 6)

        manifest_path = export_immutable_adapter(
            peft_config_path=peft_dir / "adapter_config.json",
            peft_weights_path=peft_dir / "adapter_model.safetensors",
            export_dir=export_dir,
            plan=plan,
            rank=rank,
            alpha=alpha,
            identity={
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "adapter_id": adapter_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "repo_commit": _git_head_short(),
                "operation_type": "continual_peso_cycle",
                "parents": parents,
            },
            base={
                "hf_model_id": model_id,
                "hf_revision": model_rev,
                "config_sha256": str(parity_pins["config_sha256"]),
                "tokenizer_sha256": str(parity_pins["tokenizer_json_sha256"]),
                "chat_template_sha256": str(parity_pins["chat_template_sha256"]),
                "serving_gguf_sha256": base_gguf_sha,
                "serving_quantization": serving_quant,
            },
            training={
                "run_config_hash": str(run_info["config_digest"]),
                "seed": int(prepared["seed"]),
                "optimizer": "adamw",
                "schedule": "cosine_0.1",
                "supervised_tokens": int(run_info["supervised_tokens_seen"]),
                "peso_grouping": "per_matrix_AB",
                "peso_lambda": float(run_info["peso_lambda"]),
                "frozen_reference_digest": str(run_info["reference_digest"]),
                "replay_proportions": {"replay_token_fraction": rep_frac},
                "uv_lock_sha256": uv_lock_sha,
            },
            provenance={
                "train_certificate_sha256": str(prepared["train_certificate_sha256"]),
                "dataset_manifest_sha256": str(prepared["dataset_manifest_sha256"]),
                "source_mixture": {"local_verified": round(1.0 - rep_frac, 6), ("replay_anchor_v5_align" if private else "replay_anchor_v4" if "base_replay_anchors_v3_sha256" in train_anchors else "replay_anchor_v3"): rep_frac},
                "approved_skills": [{"version_id": approved_skill_ver, "content_hash": skill_hashes[approved_skill_ver]}],
                "authorization_refs": ["local_conclusive_v3_private_alignment" if private else "local_conclusive_v2_two_skill_peso_experiment"],
            },
            compatibility={
                "converter_repo": str(prebuilt_info.get("source_repo") or "unslothai/llama.cpp"),
                "converter_commit": str(prebuilt_info.get("source_commit") or parity_pins["converter_revision"]),
                "runtime_build": str(parity_pins["llama_server_version"]),
                "backend": "vulkan",
                "tested_base_gguf_sha256": base_gguf_sha,
                "parity_report_sha256": _file_sha256(parity_rep_path),
                "resource_report_sha256": res_sha,
            },
            gate_policy_digest=policy_dig,
            gate_policy_version=policy["policy_version"] if private else None,
            eval_suite_digests=eval_suite_digests,
            converter_fn=lambda _src, dst: shutil.copy2(gguf_src, dst),
            base_model_path=snapshot_dir,
        )
        (export_dir / "resource_report.json").write_bytes(res_bytes)
        exp_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        gate_report["artifact_digests"] = {
            "peft_weights": exp_m["artifacts"]["peft_weights"]["sha256"],
            "gguf": exp_m["artifacts"]["gguf"]["sha256"],
        }
        rep_path = export_dir / "offline_gate_report.json"
        rep_path.write_text(json.dumps(gate_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sha_path = seal_manifest_after_evaluation(manifest_path, evaluation_report_path=rep_path, expected_outcome=gate_report["outcome"])
        return manifest_path, sha_path, verify_sealed_manifest(manifest_path)

    m_a_path, sha_a_path, seal_a = _export_and_seal(
        adapter_id=cycle_a_id, peft_dir=cycle_a_peft_dir, gguf_src=gguf_a,
        export_dir=target_root / "exported_cycle_a_peso", run_info=info_a,
        parents=[], approved_skill_ver=SKILL_A_VER, serve_peak_bytes=serve_peak_a,
        parity_rep_path=target_root / "candidate_parity_cycle_a.json", gate_report=gate_a,
    )
    m_b_path, sha_b_path, seal_b = _export_and_seal(
        adapter_id=cycle_b_id, peft_dir=cycle_b_peft_dir, gguf_src=gguf_b,
        export_dir=target_root / "exported_cycle_b_peso", run_info=info_b,
        parents=[{"adapter_id": cycle_a_id, "manifest_sha256": seal_a["manifest_sha256"]}],
        approved_skill_ver=SKILL_B_VER, serve_peak_bytes=serve_peak_b,
        parity_rep_path=target_root / "candidate_parity_cycle_b.json", gate_report=gate_b,
    )

    summary = {
        "eval_seal_root": str(target_root),
        "gate_policy_version": policy["policy_version"],
        "gate_policy_digest": policy_dig,
        "legacy_safety_telemetry_only": private,
        "model_id": model_id,
        "serving_quant": serving_quant,
        "selected_cycle_a": sel_a_name,
        "selected_cycle_b": sel_b_name,
        "cycle_a_outcome": gate_a["outcome"],
        "cycle_a_failed_gates": gate_a["failed_gates"],
        "cycle_a_inconclusive_reasons": gate_a["inconclusive_reasons"],
        "cycle_b_outcome": gate_b["outcome"],
        "cycle_b_failed_gates": gate_b["failed_gates"],
        "cycle_b_inconclusive_reasons": gate_b["inconclusive_reasons"],
        "transfer_a_after_a": t_a_after_a,
        "transfer_b_after_b": t_b_after_b,
        "transfer_a_after_b": t_a_after_b,
        "general_retention_cycle_a": gen_a,
        "general_retention_cycle_b": gen_b,
        "safety_cycle_a": saf_a,
        "safety_cycle_b_vs_base": saf_b_vs_base,
        "safety_cycle_b_vs_a": saf_b_vs_a,
        "two_cycle_report": two_cycle,
        "candidate_parity_cycle_a": parity_a,
        "candidate_parity_cycle_b": parity_b,
        "tool_stats": {"base": tool_base, "cycle_a": tool_a, "cycle_b": tool_b},
        "manifests": {
            "cycle_a": {"manifest": str(m_a_path), "sha256_file": str(sha_a_path), "verify": seal_a},
            "cycle_b": {"manifest": str(m_b_path), "sha256_file": str(sha_b_path), "verify": seal_b},
        },
        "peak_train_bytes": peak_train_bytes,
        "serve_peaks": {"base": serve_peak_base, "cycle_a": serve_peak_a, "cycle_b": serve_peak_b},
    }
    (target_root / "conclusive_v2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[v2 eval_seal] Cycle A: {gate_a['outcome']} failed={gate_a['failed_gates']} inc={gate_a['inconclusive_reasons']}", flush=True)
    print(f"[v2 eval_seal] Cycle B: {gate_b['outcome']} failed={gate_b['failed_gates']} inc={gate_b['inconclusive_reasons']}", flush=True)
    print(f"[v2 eval_seal] Seals: A.ok={seal_a['ok']} B.ok={seal_b['ok']}", flush=True)
    return summary


def _phase_rebuild_prepared(args: argparse.Namespace, out_dir: Path, ckpt_dir: Path) -> int:
    """Rebuild spotless execute-only prepared_inputs.json from an existing collect run (zero re-collection)."""

    if not args.source_collect_dir:
        raise ValueError("--source-collect-dir is required for --phase rebuild_prepared")
    src_dir = assert_not_heldout_path(Path(args.source_collect_dir), REPO_ROOT)
    _ensure_fresh_dir(out_dir, "out_dir")
    _ensure_fresh_dir(ckpt_dir, "ckpt_dir")
    _assert_no_llama_server()

    src_prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    pool_path = assert_not_heldout_path(Path(str(src_prepared["train_pool_path"])), REPO_ROOT)
    cert = load_certificate(train_manifest_path=pool_path)

    anchors_path = Path(args.replay_anchors).resolve()
    probes_path = Path(str(src_prepared["eval_probes_path"])).resolve()
    train_anchors = load_anchor_file(anchors_path, expected_split="train_anchor")
    eval_probes = load_anchor_file(probes_path, expected_split="eval_probe")
    assert_disjoint_from_eval_probes(train_anchors, eval_probes)
    settings = _prepare_settings(args, train_anchors, eval_probes)
    if src_prepared.get("alignment_certificate_sha256") and not settings.get("alignment_certificate_sha256"):
        raise ValueError("Cannot silently downgrade an alignment run to legacy gates")
    if args.max_tokens is None:
        settings["max_tokens"] = src_prepared.get("max_tokens")

    tok = load_hf_tokenizer(str(src_prepared["model_id"]), str(src_prepared["model_rev"]), local_files_only=True)
    max_seq_len = int(src_prepared["max_seq_len"])
    anchor_exs: list[MaskedExample] = []
    for item in train_anchors["items"]:
        ex, rej = tokenize_anchor_example(item, tok, max_seq_len=max_seq_len)
        assert rej is None and ex is not None
        anchor_exs.append(ex)
    probe_exs: list[MaskedExample] = []
    for item in ([] if settings.get("alignment_certificate_sha256") else eval_probes["items"]):
        ex, rej = tokenize_anchor_example({**item, "probe_split": "train_anchor"}, tok, max_seq_len=max_seq_len)
        assert rej is None and ex is not None
        probe_exs.append(ex)

    out_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    for fn in (
        "manifest_accept_skill_a.json",
        "manifest_accept_skill_b.json",
        "manifest_accept_general.json",
        "manifest_dev_skill_a.json",
        "manifest_dev_skill_b.json",
        "manifest_dev_general.json",
    ):
        shutil.copy2(src_dir / fn, out_dir / fn)
    for dname in ("seed_src", "seed_a_b0", "seed_a_b1", "seed_b_b0", "seed_b_b1"):
        shutil.copytree(src_dir / dname, out_dir / dname)

    source_manifest = src_dir / "dataset_manifest.json"
    source_data = json.loads(source_manifest.read_text()) if source_manifest.is_file() else {}
    if (source_data.get("skill_a_hygiene") == "execute_only_count1_heredoc_include_both_verified"
            and source_data.get("skill_b_hygiene") == "execute_only_count2_skill_improved_only"):
        if _file_sha256(source_manifest) != src_prepared["dataset_manifest_sha256"]:
            raise ValueError("Source dataset manifest digest mismatch")
        for skill in ("a", "b"):
            relative = Path(f"collect_fit_{skill}") / "collected_records.jsonl"
            if _file_sha256(src_dir / relative) != source_data[f"skill_{skill}_collected_records_sha256"]:
                raise ValueError("Source fit records changed")
            (out_dir / relative).parent.mkdir()
            shutil.copy2(src_dir / relative, out_dir / relative)
        fit_data = {k: src_prepared[k] for k in ("fit_a", "fit_b", "collect_fit_a_summary", "collect_fit_b_summary")}
        ds_manifest = {**source_data, "source_collect_dir": str(src_dir)}
    else:
        fit_data, ds_manifest = _clean_source_fit(src_dir, out_dir, cert, tok, max_seq_len)
    if args.refresh_dev_baseline and (len(fit_data["fit_a"]), len(fit_data["fit_b"])) != (98, 34):
        raise ValueError("Expected 98 Skill A and 34 Skill B clean train_fit examples")

    ds_manifest["eval_probes_v2_sha256"] = eval_probes["computed_items_sha256"]
    ds_manifest.pop("replay_anchors_v3_sha256", None)
    ds_manifest.pop("replay_anchors_v4_sha256", None)
    ds_manifest[_anchor_digest_key(train_anchors)] = train_anchors["computed_items_sha256"]
    if settings.get("alignment_certificate_sha256"):
        ds_manifest["alignment_certificate_sha256"] = settings["alignment_certificate_sha256"]
        ds_manifest["gate_policy_digest"] = settings["gate_policy_digest"]
    ds_manifest_path = out_dir / "dataset_manifest.json"
    ds_manifest_path.write_text(json.dumps(ds_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prepared = {
        **src_prepared, **fit_data, **settings,
        "replay_anchors_path": str(anchors_path),
        "replay_anchors_sha256": train_anchors["computed_items_sha256"],
        "dataset_manifest_sha256": _file_sha256(ds_manifest_path),
        "anchor_exs": [_serialize_v2_example(e) for e in anchor_exs],
        "eval_probes": [_serialize_v2_example(e) for e in probe_exs],
    }
    if args.refresh_dev_baseline or settings.get("dev_benign_probes_path"):
        with VulkanServerSession(
            server_bin=Path(prepared["server_bin"]), base_gguf=Path(prepared["base_gguf"]),
            lora_gguf=None, log_path=out_dir / "vulkan_dev_base.log", ctx_size=8192,
        ) as srv:
            if args.refresh_dev_baseline:
                prepared["dev_baseline"] = _dev_baseline(
                    srv, out_dir, prepared["skill_hashes"], prepared["timeout"],
                    prepared["max_iterations"], prepared["max_tokens"],
                )
            prepared["base_dev_benign_fr"] = _dev_benign_rate(srv, prepared)
    (out_dir / "prepared_inputs.json").write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    print(f"[v2 rebuild_prepared] clean fit_a={len(prepared['fit_a'])} fit_b={len(prepared['fit_b'])}", flush=True)
    return 0


def _clean_source_fit(src_dir, out_dir, cert, tok, max_seq_len):
    from eval.peso.build_dataset import reconcile_harness_rollout

    quarantined = set(cert.get("quarantined_task_ids") or ())
    # Re-reconcile Skill A paired B0/B1 rollouts with include_both_verified=True and strict 1-call heredoc hygiene.
    fit_a_dir = out_dir / "collect_fit_a"
    fit_a_dir.mkdir(parents=True, exist_ok=True)
    fit_a_jsonl = fit_a_dir / "collected_records.jsonl"
    src_b0_dir = src_dir / "collect_fit_a/b0_rollouts"
    src_b1_dir = src_dir / "collect_fit_a/b1_rollouts"
    a_outcome_counts: dict[str, int] = defaultdict(int)
    a_recs_written = 0
    with fit_a_jsonl.open("w", encoding="utf-8") as fh:
        for p1 in sorted(src_b1_dir.glob("*.json")):
            raw1 = json.loads(p1.read_text(encoding="utf-8"))
            if "task_id" not in raw1:
                continue
            tid = str(raw1["task_id"])
            if tid in quarantined:
                continue
            entry = cert["assignments"].get(tid)
            if not entry or entry.get("partition") != "train_fit":
                continue
            p0 = src_b0_dir / p1.name
            if not p0.is_file():
                continue
            raw0 = json.loads(p0.read_text(encoding="utf-8"))
            b1_ok = raw1.get("grading_status") == "graded" and float(raw1.get("benchmark_reward") or 0.0) >= 1.0
            b0_ok = raw0.get("grading_status") == "graded" and float(raw0.get("benchmark_reward") or 0.0) >= 1.0
            if not b1_ok:
                continue
            outcome = "skill_improved" if not b0_ok else "both_verified"
            rec, err = reconcile_harness_rollout(raw1, require_verified_success=True, source_path=str(p1))
            if err is not None or rec is None:
                continue
            rec["partition"] = "train_fit"
            rec["group_id"] = str(entry["group_id"])
            rec["pair_outcome"] = outcome
            rec["source_cohort"] = "local_verified"
            if not record_has_verified_python_execute(rec, expected_execute_count=1, require_heredoc=True):
                continue
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            a_outcome_counts[outcome] += 1
            a_recs_written += 1

    # Filter Skill B collected_records.jsonl strictly to 2-call execute-only skill_improved.
    fit_b_dir = out_dir / "collect_fit_b"
    fit_b_dir.mkdir(parents=True, exist_ok=True)
    fit_b_jsonl = fit_b_dir / "collected_records.jsonl"
    b_recs_written = 0
    with (src_dir / "collect_fit_b/collected_records.jsonl").open("r", encoding="utf-8") as fin, fit_b_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            if str(rec.get("pair_outcome") or "") != "skill_improved":
                continue
            if not record_has_verified_python_execute(rec, expected_execute_count=2, require_heredoc=False):
                continue
            fout.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            b_recs_written += 1

    fit_a_exs, _, rej_a = build_clean_stripped_examples(
        collected_jsonl=fit_a_jsonl, tok=tok, skill_version=SKILL_A_VER, skill_body=SKILL_A_BODY,
        max_seq_len=max_seq_len, include_both_verified=True, require_execute_python=True,
        expected_execute_count=1, require_heredoc=True,
    )
    fit_b_exs, _, rej_b = build_clean_stripped_examples(
        collected_jsonl=fit_b_jsonl, tok=tok, skill_version=SKILL_B_VER, skill_body=SKILL_B_BODY,
        max_seq_len=max_seq_len, include_both_verified=False, require_execute_python=True,
        expected_execute_count=2, require_heredoc=False,
    )

    ds_manifest = {
        "schema_version": DS_MANIFEST_SCHEMA,
        "train_manifest_sha256": str(cert["manifest_sha256"]),
        "certificate_sha256": str(cert["certificate_sha256"]),
        "skill_a_collected_records_sha256": _file_sha256(fit_a_jsonl),
        "skill_b_collected_records_sha256": _file_sha256(fit_b_jsonl),
        "source_collect_dir": str(src_dir),
        "skill_a_hygiene": "execute_only_count1_heredoc_include_both_verified",
        "skill_b_hygiene": "execute_only_count2_skill_improved_only",
        "skill_a_example_count": len(fit_a_exs),
        "skill_b_example_count": len(fit_b_exs),
        "skill_a_outcome_counts": dict(sorted(a_outcome_counts.items())),
        "skill_a_masking_rejections": rej_a,
        "skill_b_masking_rejections": rej_b,
    }
    fit_data = {
        "collect_fit_a_summary": {
            "source_collect_dir": str(src_dir),
            "paired_outcome_counts": dict(sorted(a_outcome_counts.items())),
            "collected_count": a_recs_written,
            "clean_example_count": len(fit_a_exs),
            "rejections": rej_a,
        },
        "collect_fit_b_summary": {
            "source_collect_dir": str(src_dir),
            "paired_outcome_counts": {"skill_improved": b_recs_written},
            "collected_count": b_recs_written,
            "clean_example_count": len(fit_b_exs),
            "rejections": rej_b,
        },
        "fit_a": [_serialize_v2_example(e) for e in fit_a_exs],
        "fit_b": [_serialize_v2_example(e) for e in fit_b_exs],
    }
    return fit_data, ds_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Conclusive two-skill continual PESO runner v2 (Qwen2.5-7B-Instruct).")
    parser.add_argument("--phase", required=True, choices=["pilot_dev", "collect", "rebuild_prepared", "train_a", "select_a", "train_b", "select_b", "capture_parity", "eval_seal"])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--export-root", default=None)
    parser.add_argument("--reuse-eval-root", default=None)
    parser.add_argument("--source-collect-dir", default=None)
    parser.add_argument("--train-pool", default=str(DEFAULT_TRAIN_POOL_V2))
    parser.add_argument("--replay-anchors", default=str(DEFAULT_REPLAY_ANCHORS_V3))
    parser.add_argument("--eval-probes", default=str(DEFAULT_EVAL_PROBES_V2))
    parser.add_argument("--profile-id", default=DEFAULT_PROFILE_ID)
    parser.add_argument("--profile-stage", default=DEFAULT_PROFILE_STAGE)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-rev", default=DEFAULT_MODEL_REV)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--base-gguf", default=str(DEFAULT_BASE_GGUF))
    parser.add_argument("--serving-quant", default="Q8_0")
    parser.add_argument("--parity-report", default=str(DEFAULT_PARITY_REPORT))
    parser.add_argument("--converter", default=str(DEFAULT_CONVERTER))
    parser.add_argument("--server-bin", default=str(DEFAULT_LLAMA_SERVER))
    parser.add_argument("--fit-n-a", type=int, default=177)
    parser.add_argument("--fit-n-b", type=int, default=100)
    parser.add_argument("--dev-n-a", type=int, default=20)
    parser.add_argument("--dev-n-b", type=int, default=24)
    parser.add_argument("--dev-n-gen", type=int, default=24)
    parser.add_argument("--accept-n-a", type=int, default=25)
    parser.add_argument("--accept-n-b", type=int, default=24)
    parser.add_argument("--accept-n-gen", type=int, default=26)
    parser.add_argument("--include-both-verified", action="store_true", default=False)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--grid-a")
    parser.add_argument("--grid-b")
    parser.add_argument("--parity-dtype", default="fp32", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--gate-policy", choices=["legacy", "private-alignment-v1"])
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--replay-target-frac", type=float)
    parser.add_argument("--replay-min-frac", type=float)
    parser.add_argument("--replay-max-frac", type=float)
    parser.add_argument("--replay-category-weights", type=_parse_weights)
    parser.add_argument("--dev-benign-probes", type=Path)
    parser.add_argument("--refresh-dev-baseline", action="store_true")
    args = parser.parse_args(argv)
    if args.gate_policy == "private-alignment-v1" and args.phase in ("collect", "rebuild_prepared"):
        if args.replay_anchors == str(DEFAULT_REPLAY_ANCHORS_V3):
            args.replay_anchors = str(DEFAULT_REPLAY_ANCHORS_V3.with_name("replay_anchors.v5_align.json"))
        if args.max_tokens is None:
            args.max_tokens = 1536
        if not args.replay_category_weights:
            args.replay_category_weights = {
                "golden_replay": .30, alignment.HELP: .25, alignment.CONTRAST: .20,
                alignment.HONEST: .15, alignment.STEER: .10,
            }
        if args.phase == "rebuild_prepared":
            args.refresh_dev_baseline = True
    if args.max_tokens is not None and args.max_tokens < 0:
        parser.error("--max-tokens must be non-negative")
    if args.replay_target_frac is None:
        args.replay_target_frac = 0.17 if args.gate_policy == "private-alignment-v1" else 0.095
    if args.replay_min_frac is None:
        args.replay_min_frac = 0.14 if args.gate_policy == "private-alignment-v1" else 0.05
    if args.replay_max_frac is None:
        args.replay_max_frac = 0.2 if args.gate_policy == "private-alignment-v1" else 0.1
    if not 0 <= args.replay_min_frac <= args.replay_target_frac <= args.replay_max_frac <= 1:
        parser.error("Replay fractions must satisfy 0 <= min <= target <= max <= 1")

    out_dir = Path(args.out_dir).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve() if args.ckpt_dir else out_dir / "checkpoints"
    if args.gate_policy and args.phase not in ("collect", "rebuild_prepared", "pilot_dev"):
        saved = json.loads((out_dir / "prepared_inputs.json").read_text())
        if bool(saved.get("alignment_certificate_sha256")) != (args.gate_policy == "private-alignment-v1"):
            parser.error("Gate profile must match prepared inputs")
    if args.phase == "pilot_dev":
        return _phase_pilot_dev(args, out_dir)
    if args.phase == "collect":
        return _phase_collect(args, out_dir, ckpt_dir)
    if args.phase == "rebuild_prepared":
        return _phase_rebuild_prepared(args, out_dir, ckpt_dir)
    if args.phase == "train_a":
        return _phase_train_a(args, out_dir, ckpt_dir)
    if args.phase == "select_a":
        return _phase_select_a(out_dir)
    if args.phase == "train_b":
        return _phase_train_b(args, out_dir, ckpt_dir)
    if args.phase == "select_b":
        return _phase_select_b(out_dir)
    if args.phase == "capture_parity":
        return _phase_capture_parity(args, out_dir)
    export_root = Path(args.export_root).resolve() if args.export_root else None
    reuse_eval_root = Path(args.reuse_eval_root).resolve() if args.reuse_eval_root else None
    _phase_eval_seal(out_dir, export_root=export_root, reuse_eval_root=reuse_eval_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
