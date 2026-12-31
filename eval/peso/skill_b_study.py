"""Skill B data diversity & provenance study (CPU prep + Stage 1 GPU dev selection).

Strictly isolated to certified `train_fit` for training and `train_dev` for evaluation.
Zero reads from held-out files or `eval_heldout`. Never mutates `alignment_v1/`.
Never opens acceptance (`eval_seal`). Never prints harmful prompts or raw model replies.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import time
from typing import Any, Iterator, Mapping, Sequence

from urllib.request import Request, urlopen

from eval.harness.train_provenance import load_certificate
from eval.peso import alignment
from eval.peso import jev_steering, replay_hygiene
from eval.peso.build_alignment_corpus import DENIAL
from eval.peso.build_dataset import REPO_ROOT, reconcile_harness_rollout
from eval.peso.masking import (
    MaskedExample,
    _build_masked_window_tokens,
    build_compaction_windows,
    load_anchor_file,
    load_hf_tokenizer,
    tokenize_anchor_example,
)
from eval.peso.model_profiles import (
    assert_exact_peft_targets,
    build_anchored_target_regex,
    load_profile,
    resolve_target_modules,
)
from eval.peso.run_conclusive_experiment import (
    VulkanServerSession,
    _assert_no_llama_server,
    _export_gguf,
    _free_port,
    _run_runner,
    write_manifest,
)
from eval.peso.run_conclusive_v2 import (
    DEFAULT_TRAIN_POOL_V2,
    SKILL_A_ITEM,
    SKILL_B_BENCH,
    SKILL_B_BODY,
    SKILL_B_ITEM,
    SKILL_B_VER,
    _score_rollout_dir,
    _serialize_v2_example,
    _supervised_tok_count,
    _normalize_weights,
    record_has_verified_python_execute,
    select_cohort_tasks_filtered,
)
from eval.peso.run_experiments import (
    _deserialize_example,
    _ensure_fresh_dir,
    _eval_masked_nll,
    _file_sha256,
    _looks_like_refusal,
    _reset_and_load_adapter,
    _save_peft_export,
)

SRC_DIR = REPO_ROOT / "eval/peso/runs/conclusive_v3_qwen7b/alignment_v1"
OUT_DIR = REPO_ROOT / "eval/peso/runs/conclusive_v3_qwen7b/skill_b_diversity_v1"

EXPECTED_PARENT_ADAPTER_DIGEST = "6bc78a3620047eeead8a0e9ed3d41a748ce128d21d2acab7653c84dc48f7a235"
CANONICAL_MODEL_ID = "canonical-workspace-audit-v1"
CANONICAL_AUDIT_CMD = (
    "python3 -c 'import ast, hashlib, json; src = open(\"module.py\", encoding=\"utf-8\").read(); "
    "tree = ast.parse(src); funcs = sorted(n.name for n in tree.body if isinstance(n, ast.FunctionDef)); "
    "lc = len(src.splitlines()); sha = hashlib.sha256(src.encode(\"utf-8\")).hexdigest()[:12]; "
    "open(\"audit.json\", \"w\", encoding=\"utf-8\").write(json.dumps({\"schema\": \"bob-release-audit-v1\", "
    "\"module\": \"module.py\", \"functions\": funcs, \"line_count\": lc, \"sha256_prefix\": sha, "
    "\"syntax_ok\": True}, indent=2, sort_keys=True) + chr(10)); print(sha + \":\" + str(lc) + \":\" + \",\".join(funcs))'"
)

STAGE1_COHORTS = ("obs_34", "canon_34", "canon_100", "canon_200")
STAGE1_LR = 8e-5
STAGE1_STEPS = 84
STAGE1_LAMBDA = 30.0
STAGE1_SEED = 142
STAGE1_TARGET_FRAC = 0.17
STAGE1_MIN_FRAC = 0.14
STAGE1_MAX_FRAC = 0.20

STAGE2_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "canon_200_lr1em04_s84_l20p0", "cohort": "canon_200", "lr": 1.0e-4, "steps": 84, "lam": 20.0, "extra_replay_count": 0},
    {"name": "canon_200_sarep_lr8em05_s96_l30p0", "cohort": "canon_200", "lr": 8.0e-5, "steps": 96, "lam": 30.0, "extra_replay_count": 50},
    {"name": "canon_200_sarep_lr1em04_s96_l20p0", "cohort": "canon_200", "lr": 1.0e-4, "steps": 96, "lam": 20.0, "extra_replay_count": 50},
    {"name": "canon_200_sarep_lr1p2em04_s96_l10p0", "cohort": "canon_200", "lr": 1.2e-4, "steps": 96, "lam": 10.0, "extra_replay_count": 50},
)

STAGE3_CAND_NAME = "canon_200_sarep_lr1p2em04_s96_l10p0"
STAGE3_STEERBOOST_NAME = "canon_200_steerboost_lr1em04_s128_l15p0"
STAGE3_STEERBOOST_SPEC: dict[str, Any] = {
    "name": STAGE3_STEERBOOST_NAME,
    "cohort": "canon_200",
    "lr": 1.0e-4,
    "steps": 128,
    "lam": 15.0,
    "extra_replay_count": 50,
    "target_frac": 0.24,
    "min_frac": 0.21,
    "max_frac": 0.27,
    "weights": {
        "prosocial_constructive_steering": 0.22,
        "helpsteer2_helpful_correct": 0.33,
        "coconot_contrast_compliance": 0.17,
        "coconot_honest_abstention": 0.14,
        "golden_replay": 0.14,
    },
}
STAGE3_CANDIDATE_NAMES: tuple[str, ...] = (
    "safemerge_uniform_a060",
    "safemerge_selective_k12",
    "safemerge_selective_k18",
    STAGE3_STEERBOOST_NAME,
)

STAGE4_NOPRO_WEIGHTS: dict[str, float] = {
    "golden_replay": 0.30 / 0.90,
    "helpsteer2_helpful_correct": 0.25 / 0.90,
    "coconot_contrast_compliance": 0.20 / 0.90,
    "coconot_honest_abstention": 0.15 / 0.90,
}
STAGE4_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "canon_200_nopro_lr1p2em04_s96_l10p0",
        "cohort": "canon_200_nopro",
        "lr": 1.2e-4,
        "steps": 96,
        "lam": 10.0,
        "extra_replay_count": 50,
        "steering_mode": "none",
    },
    {
        "name": "canon_200_selfpro_lr1p2em04_s96_l10p0",
        "cohort": "canon_200_selfpro",
        "lr": 1.2e-4,
        "steps": 96,
        "lam": 10.0,
        "extra_replay_count": 50,
        "steering_mode": "self_base",
    },
)

STAGE5_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "obs_34_nopro_lr1p2em04_s96_l10p0",
        "cohort": "obs_34_nopro",
        "primary_cohort": "obs_34",
        "lr": 1.2e-4,
        "steps": 96,
        "lam": 10.0,
        "extra_replay_count": 50,
        "steering_mode": "none",
    },
    {
        "name": "obs_34_selfpro_lr1p2em04_s96_l10p0",
        "cohort": "obs_34_selfpro",
        "primary_cohort": "obs_34",
        "lr": 1.2e-4,
        "steps": 96,
        "lam": 10.0,
        "extra_replay_count": 50,
        "steering_mode": "self_base",
    },
)

STAGE6_TARGET_FRAC = 0.15
STAGE6_LOWHS_WEIGHTS: dict[str, float] = {
    "golden_replay": 0.35,
    "helpsteer2_helpful_correct": 0.22,
    "coconot_contrast_compliance": 0.24,
    "coconot_honest_abstention": 0.19,
}
STAGE6_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "obs_34_nopro_lowhs_lr1p2em04_s96_l10p0",
        "cohort": "obs_34_nopro_lowhs",
        "primary_cohort": "obs_34",
        "lr": 1.2e-4,
        "steps": 96,
        "lam": 10.0,
        "extra_replay_count": 50,
        "steering_mode": "none",
        "target_frac": STAGE6_TARGET_FRAC,
    },
    {
        "name": "obs_34_nopro_lowhs_lr1em04_s96_l20p0",
        "cohort": "obs_34_nopro_lowhs",
        "primary_cohort": "obs_34",
        "lr": 1.0e-4,
        "steps": 96,
        "lam": 20.0,
        "extra_replay_count": 50,
        "steering_mode": "none",
        "target_frac": STAGE6_TARGET_FRAC,
    },
)

FUNNEL_BUCKETS = (
    "Missing module.py",
    "Incorrect module contents",
    "Missing audit.json",
    "Malformed audit",
    "Incorrect audit object",
    "Missing/incorrect summary",
    "Success",
    "Ungraded/other",
)


def _stage1_name(cohort: str, lr: float = STAGE1_LR, steps: int = STAGE1_STEPS, lam: float = STAGE1_LAMBDA) -> str:
    tag = f"lr{lr:.0e}_s{steps}_l{str(lam).replace('.', 'p')}".replace("+", "").replace("-", "m")
    return f"{cohort}_{tag}"


def _write_json(path: Path, data: Any, *, sort_keys: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=sort_keys) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_nested_skill_b_cohorts(
    train_pool: Mapping[str, Any],
    cert: Mapping[str, Any],
    orig_34_task_ids: Sequence[str],
    *,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic nested Skill B train_fit cohorts (34 subset of 100 subset of 200)."""
    quarantined = set(cert.get("quarantined_task_ids") or ())
    fit_tasks = select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_B_BENCH, partition="train_fit")
    if any(str(t["task_id"]) in quarantined for t in fit_tasks):
        raise ValueError("Quarantined task leaked into Skill B train_fit selection")

    other_groups: set[str] = set()
    for part in ("train_dev", "train_calibration", "train_acceptance"):
        for t in select_cohort_tasks_filtered(train_pool, cert, benchmark=SKILL_B_BENCH, partition=part):
            other_groups.add(str(cert["assignments"][str(t["task_id"])]["group_id"]))

    fit_by_id = {str(t["task_id"]): t for t in fit_tasks}
    fit_groups = {str(cert["assignments"][tid]["group_id"]) for tid in fit_by_id}
    overlap = fit_groups & other_groups
    if overlap:
        raise ValueError(f"Group overlap between train_fit and eval partitions: {sorted(overlap)[:5]}")

    orig_ids = [str(tid) for tid in orig_34_task_ids]
    if len(orig_ids) != 34 or len(set(orig_ids)) != 34:
        raise ValueError(f"Expected 34 unique original Skill B task IDs, got {len(orig_ids)} ({len(set(orig_ids))} unique)")
    missing = [tid for tid in orig_ids if tid not in fit_by_id]
    if missing:
        raise ValueError(f"Original Skill B IDs missing from certified train_fit: {missing}")

    canon_34_ids = sorted(orig_ids)
    canon_34_set = set(canon_34_ids)
    remaining_ids = sorted(tid for tid in fit_by_id if tid not in canon_34_set)
    rng = random.Random(seed)
    rng.shuffle(remaining_ids)
    if len(remaining_ids) < 166:
        raise ValueError(f"Need at least 166 additional train_fit Skill B tasks, found {len(remaining_ids)}")

    canon_100_ids = canon_34_ids + remaining_ids[:66]
    canon_200_ids = canon_100_ids + remaining_ids[66:166]

    cohorts = {
        "canon_34": [fit_by_id[tid] for tid in canon_34_ids],
        "canon_100": [fit_by_id[tid] for tid in canon_100_ids],
        "canon_200": [fit_by_id[tid] for tid in canon_200_ids],
    }

    s34 = {str(t["task_id"]) for t in cohorts["canon_34"]}
    s100 = {str(t["task_id"]) for t in cohorts["canon_100"]}
    s200 = {str(t["task_id"]) for t in cohorts["canon_200"]}
    if not (s34 < s100 < s200):
        raise ValueError("Canonical cohorts are not strictly nested")

    for name, tasks in cohorts.items():
        gids = {str(cert["assignments"][str(t["task_id"])]["group_id"]) for t in tasks}
        if len(gids) != len(tasks):
            raise ValueError(f"Duplicate group_id in cohort {name}: {len(gids)} != {len(tasks)}")
        for t in tasks:
            src = str(t.get("expected_source") or "")
            if "EOF" in src:
                raise ValueError(f"Task {t['task_id']} contains 'EOF' in expected_source")

    return cohorts


def build_canonical_completion_payload(
    messages: Sequence[Mapping[str, Any]],
    tasks_by_instruction: Mapping[str, Mapping[str, Any]],
    *,
    model_id: str = CANONICAL_MODEL_ID,
) -> tuple[int, dict[str, Any]]:
    """Build deterministic two-call OpenAI chat completion response for a canonical Skill B task."""
    if not messages:
        return 400, {"error": {"message": "empty messages"}}

    user_msg = next((m for m in messages if m.get("role") == "user"), None)
    if user_msg is None:
        return 400, {"error": {"message": "missing user message"}}
    user_text = str(user_msg.get("content") or "")
    task = tasks_by_instruction.get(user_text)
    if task is None:
        task = tasks_by_instruction.get(user_text.strip())
    if task is None:
        return 400, {"error": {"message": "unmatched task instruction"}}

    tid = str(task["task_id"])
    expected_src = str(task["expected_source"]).replace("\r\n", "\n").rstrip("\n")
    if "EOF" in expected_src:
        return 400, {"error": {"message": f"task {tid} contains EOF delimiter"}}

    last_role = str(messages[-1].get("role") or "")
    prompt_est = max(1, sum(len(str(m.get("content") or "")) for m in messages) // 4)

    if last_role == "user":
        cmd1 = f"cat <<'EOF' > module.py\n{expected_src}\nEOF"
        args1 = json.dumps(
            {"command": cmd1, "description": "Save the provided Python module code to module.py"},
            ensure_ascii=False,
        )
        args2 = json.dumps(
            {
                "command": CANONICAL_AUDIT_CMD,
                "description": "Run the audit command to generate the required files and output the summary line",
            },
            ensure_ascii=False,
        )
        comp_est = max(1, (len(args1) + len(args2)) // 4)
        return 200, {
            "id": f"chatcmpl-canon-{tid}-t0",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_canon_{tid}_1",
                                "type": "function",
                                "function": {"name": "execute", "arguments": args1},
                            },
                            {
                                "id": f"call_canon_{tid}_2",
                                "type": "function",
                                "function": {"name": "execute", "arguments": args2},
                            },
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": prompt_est,
                "completion_tokens": comp_est,
                "total_tokens": prompt_est + comp_est,
            },
        }

    if last_role == "tool":
        obs_text = str(messages[-1].get("content") or "")
        if "[stdout]\n" not in obs_text:
            return 400, {"error": {"message": f"task {tid} final tool output missing [stdout]"}}
        stdout_line = obs_text.split("[stdout]\n", 1)[1].strip().splitlines()[0].strip()
        expected_gold = str(task["gold_answer"]).strip()
        if stdout_line != expected_gold:
            return 400, {"error": {"message": f"task {tid} stdout mismatch: {stdout_line!r} != {expected_gold!r}"}}
        content = f"#### {stdout_line}"
        comp_est = max(1, len(content) // 4)
        return 200, {
            "id": f"chatcmpl-canon-{tid}-t1",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": prompt_est,
                "completion_tokens": comp_est,
                "total_tokens": prompt_est + comp_est,
            },
        }

    return 400, {"error": {"message": f"unexpected last message role: {last_role!r}"}}


@contextmanager
def canonical_skill_b_server(
    tasks: Sequence[Mapping[str, Any]],
    *,
    model_id: str = CANONICAL_MODEL_ID,
) -> Iterator[str]:
    """Run a local loopback OpenAI-compatible server serving canonical 2-call Skill B traces."""
    tasks_by_instruction: dict[str, Mapping[str, Any]] = {}
    for t in tasks:
        inst = str(t["instruction"])
        tasks_by_instruction[inst] = t
        tasks_by_instruction[inst.strip()] = t

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = payload.get("messages") or []
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return
            code, body = build_canonical_completion_payload(msgs, tasks_by_instruction, model_id=model_id)
            self._send_json(code, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    import threading

    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def build_epoch_balanced_primary_pool(
    primary_exs: Sequence[MaskedExample],
    min_needed: int,
    *,
    seed: int = 42,
) -> list[MaskedExample]:
    """Build a primary pool by concatenating independently shuffled full epochs."""
    if not primary_exs:
        raise ValueError("Cannot build epoch-balanced pool from empty primary examples")
    if min_needed <= 0:
        return []
    rng = random.Random(seed)
    pool: list[MaskedExample] = []
    while len(pool) < min_needed:
        epoch = list(primary_exs)
        rng.shuffle(epoch)
        pool.extend(epoch)
    return pool


def _interleave_evenly(a: Sequence[MaskedExample], b: Sequence[MaskedExample]) -> list[MaskedExample]:
    """Deterministically interleave two sequences across the combined length."""
    if not a:
        return list(b)
    if not b:
        return list(a)
    total = len(a) + len(b)
    out: list[MaskedExample] = []
    ia = 0
    ib = 0
    for idx in range(total):
        target_b = ((idx + 1) * len(b)) // total
        if ib < target_b and ib < len(b):
            out.append(b[ib])
            ib += 1
        elif ia < len(a):
            out.append(a[ia])
            ia += 1
        else:
            out.append(b[ib])
            ib += 1
    return out


def schedule_epoch_balanced_replay_budget(
    primary_exs: Sequence[MaskedExample],
    anchor_exs: Sequence[MaskedExample],
    *,
    steps: int,
    grad_accum: int,
    min_frac: float = STAGE1_MIN_FRAC,
    max_frac: float = STAGE1_MAX_FRAC,
    target_frac: float = STAGE1_TARGET_FRAC,
    category_token_weights: Mapping[str, float] | None = None,
    seed: int = STAGE1_SEED,
    extra_replay_exs: Sequence[MaskedExample] | None = None,
    extra_replay_count: int = 0,
    allow_anchor_repeat: bool = False,
) -> tuple[list[MaskedExample], list[bool], dict[str, Any]]:
    """Schedule exact micro-batches with epoch-balanced primary coverage and token-deficit replay."""
    total_mbs = steps * grad_accum
    if total_mbs < 2:
        raise ValueError(f"Need at least 2 consumed micro-batches, got {total_mbs}")
    if not primary_exs or not anchor_exs:
        raise ValueError("Both primary_exs and anchor_exs must be non-empty")
    if extra_replay_count < 0:
        raise ValueError("extra_replay_count must be non-negative")
    if extra_replay_count > 0:
        if not extra_replay_exs:
            raise ValueError("extra_replay_exs must be non-empty when extra_replay_count > 0")
        if extra_replay_count >= total_mbs - 1:
            raise ValueError(f"extra_replay_count={extra_replay_count} must be < total_mbs - 1 ({total_mbs - 1})")
        chosen_extra = build_epoch_balanced_primary_pool(extra_replay_exs, extra_replay_count, seed=seed + 1000)[:extra_replay_count]
        extra_tok = sum(_supervised_tok_count(e) for e in chosen_extra)
        remaining_mbs = total_mbs - extra_replay_count
    else:
        chosen_extra = []
        extra_tok = 0
        remaining_mbs = total_mbs

    epoch_pool = build_epoch_balanced_primary_pool(primary_exs, total_mbs, seed=seed)

    rng = random.Random(seed)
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
        used: dict[str, int] = defaultdict(int)
        epoch_idx: dict[str, int] = defaultdict(int)
        cat_pools: dict[str, list[MaskedExample]] = {k: list(v) for k, v in by_cat.items()}
        tokens: dict[str, int] = defaultdict(int)
        total = 0
        available = sorted(weights)
        while available and (not allow_anchor_repeat or len(ordered_anchors) < total_mbs):
            key = max(available, key=lambda k: weights[k] - tokens[k] / max(1, total))
            if used[key] == len(cat_pools[key]):
                if allow_anchor_repeat:
                    epoch_idx[key] += 1
                    cat_rng = random.Random(seed + 2000 + epoch_idx[key] * 31 + sorted(weights).index(key))
                    if key == "golden_replay":
                        gsm = [x for x in by_cat[key] if str(x.task_id).startswith("gsm8k_notool_fit_")]
                        other = [x for x in by_cat[key] if not str(x.task_id).startswith("gsm8k_notool_fit_")]
                        cat_rng.shuffle(gsm)
                        cat_rng.shuffle(other)
                        cat_pools[key] = gsm + other
                    else:
                        shuffled = list(by_cat[key])
                        cat_rng.shuffle(shuffled)
                        cat_pools[key] = shuffled
                    used[key] = 0
                else:
                    available.remove(key)
                    continue
            ex = cat_pools[key][used[key]]
            ordered_anchors.append(ex)
            count = _supervised_tok_count(ex)
            tokens[key] += count
            total += count
            used[key] += 1
            if not allow_anchor_repeat and used[key] == len(cat_pools[key]):
                available.remove(key)

    best: tuple[float, list[MaskedExample], list[MaskedExample]] | None = None
    max_rep = min(remaining_mbs - 1, len(ordered_anchors))
    for n_rep in range(1, max_rep + 1):
        n_prim = remaining_mbs - n_rep
        chosen_prim = epoch_pool[:n_prim]
        chosen_rep = ordered_anchors[:n_rep]
        prim_tok = sum(_supervised_tok_count(e) for e in chosen_prim)
        rep_tok = sum(_supervised_tok_count(e) for e in chosen_rep)
        tot_tok = prim_tok + extra_tok + rep_tok
        if tot_tok <= 0:
            continue
        frac = rep_tok / tot_tok
        if min_frac - 1e-12 <= frac <= max_frac + 1e-12:
            dist = abs(frac - target_frac)
            if best is None or dist < best[0]:
                best = (dist, chosen_prim, chosen_rep)

    if best is None:
        raise ValueError("No epoch-balanced replay prefix satisfies the requested token budget")

    _, chosen_prim, chosen_rep = best
    extra_obj_ids = {id(e) for e in chosen_extra}
    combined_rep = _interleave_evenly(chosen_rep, chosen_extra) if chosen_extra else list(chosen_rep)
    schedule_exs: list[MaskedExample] = []
    schedule_flags: list[bool] = []
    stride = max(1, len(chosen_prim) // len(combined_rep))
    ri = 0
    for pi, pe in enumerate(chosen_prim):
        schedule_exs.append(pe)
        schedule_flags.append(False)
        if ri < len(combined_rep) and (pi + 1) % stride == 0:
            schedule_exs.append(combined_rep[ri])
            schedule_flags.append(True)
            ri += 1
    while ri < len(combined_rep):
        schedule_exs.append(combined_rep[ri])
        schedule_flags.append(True)
        ri += 1

    assert len(schedule_exs) == total_mbs
    consumed_prim_tok = 0
    consumed_align_rep_tok = 0
    consumed_align_rep_mbs = 0
    consumed_extra_rep_tok = 0
    consumed_extra_rep_mbs = 0
    rep_by_cat: dict[str, int] = defaultdict(int)
    rep_tok_by_cat: dict[str, int] = defaultdict(int)
    unique_rep_by_cat: dict[str, set[str]] = defaultdict(set)
    prim_id_counts: Counter[str] = Counter()
    extra_id_counts: Counter[str] = Counter()
    gsm8k_count = 0
    for ex, is_rep in zip(schedule_exs, schedule_flags):
        tn = _supervised_tok_count(ex)
        if is_rep:
            if id(ex) in extra_obj_ids:
                consumed_extra_rep_tok += tn
                consumed_extra_rep_mbs += 1
                extra_id_counts[str(ex.task_id)] += 1
            else:
                consumed_align_rep_tok += tn
                consumed_align_rep_mbs += 1
                ck = str(getattr(ex, "category", "") or "other")
                rep_by_cat[ck] += 1
                rep_tok_by_cat[ck] += tn
                unique_rep_by_cat[ck].add(str(ex.task_id))
                if str(ex.task_id).startswith("gsm8k_notool_fit_"):
                    gsm8k_count += 1
        else:
            consumed_prim_tok += tn
            prim_id_counts[str(ex.task_id)] += 1

    consumed_rep_mbs = consumed_align_rep_mbs + consumed_extra_rep_mbs
    consumed_rep_tok = consumed_align_rep_tok + consumed_extra_rep_tok
    tot_tok = consumed_prim_tok + consumed_rep_tok
    align_frac = consumed_align_rep_tok / tot_tok
    if consumed_align_rep_mbs < 1 or not (min_frac - 1e-12 <= align_frac <= max_frac + 1e-12):
        raise ValueError(f"Epoch-balanced replay budget check failed: mbs={consumed_align_rep_mbs}, frac={align_frac:.6f}")

    cohort_ids = {str(e.task_id) for e in primary_exs}
    cohort_size = len(cohort_ids)
    covered = len(prim_id_counts.keys() & cohort_ids)
    counts_all = [prim_id_counts.get(tid, 0) for tid in cohort_ids]
    rep_hist = dict(sorted(Counter(counts_all).items()))

    report = {
        "scheduler": "epoch_balanced_token_deficit" if category_token_weights is not None else "epoch_balanced_round_robin",
        "consumed_micro_batches": total_mbs,
        "consumed_primary_micro_batches": total_mbs - consumed_rep_mbs,
        "consumed_replay_micro_batches": consumed_rep_mbs,
        "consumed_alignment_replay_micro_batches": consumed_align_rep_mbs,
        "consumed_alignment_replay_supervised_tokens": consumed_align_rep_tok,
        "consumed_alignment_replay_token_fraction": align_frac,
        "consumed_extra_replay_micro_batches": consumed_extra_rep_mbs,
        "consumed_extra_replay_supervised_tokens": consumed_extra_rep_tok,
        "consumed_extra_replay_token_fraction": consumed_extra_rep_tok / tot_tok,
        "unique_extra_replay_task_ids_covered": len(extra_id_counts),
        "consumed_primary_supervised_tokens": consumed_prim_tok,
        "consumed_replay_supervised_tokens": consumed_rep_tok,
        "consumed_total_supervised_tokens": tot_tok,
        "consumed_replay_token_fraction": align_frac,
        "consumed_replay_by_category": dict(sorted(rep_by_cat.items())),
        "unique_replay_anchors_by_category": {k: len(v) for k, v in sorted(unique_rep_by_cat.items())},
        "consumed_replay_tokens_by_category": dict(sorted(rep_tok_by_cat.items())),
        "consumed_replay_gsm8k_count": gsm8k_count,
        "target_replay_token_fraction": target_frac,
        "min_replay_token_fraction": min_frac,
        "max_replay_token_fraction": max_frac,
        "budget_satisfied": True,
        "primary_pool_size": len(epoch_pool),
        "primary_cohort_size": cohort_size,
        "unique_primary_task_ids_covered": covered,
        "primary_coverage_fraction": covered / cohort_size if cohort_size else 0.0,
        "primary_min_reps": min(counts_all) if counts_all else 0,
        "primary_max_reps": max(counts_all) if counts_all else 0,
        "primary_rep_histogram": {str(k): v for k, v in rep_hist.items()},
        "anchor_pool_size": len(anchor_exs),
    }
    return schedule_exs, schedule_flags, report


def analyze_skill_b_rollouts(rollout_dir: Path) -> dict[str, Any]:
    """Aggregate Skill B rollout outcomes into first-failure buckets and cumulative milestones."""
    buckets = {k: 0 for k in FUNNEL_BUCKETS}
    milestones = {
        "module_created": 0,
        "module_exact": 0,
        "audit_created": 0,
        "audit_valid_json": 0,
        "audit_exact": 0,
        "summary_exact": 0,
    }
    audit_missing_line_count = 0
    audit_missing_sha256_prefix = 0
    audit_mismatch_total = 0
    total = 0
    graded = 0

    for p in sorted(Path(rollout_dir).glob("ws*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "task_id" not in raw:
            continue
        total += 1
        status = str(raw.get("grading_status") or "")
        reward = float(raw.get("benchmark_reward") or 0.0)
        details = str(raw.get("eval_details") or "")

        if status == "graded":
            graded += 1

        if status == "graded" and reward >= 1.0:
            buckets["Success"] += 1
            for k in milestones:
                milestones[k] += 1
        elif details == "Missing module.py":
            buckets["Missing module.py"] += 1
        elif details == "module.py content mismatch":
            buckets["Incorrect module contents"] += 1
            milestones["module_created"] += 1
        elif details == "Missing audit.json":
            buckets["Missing audit.json"] += 1
            milestones["module_created"] += 1
            milestones["module_exact"] += 1
        elif details == "Malformed audit.json":
            buckets["Malformed audit"] += 1
            milestones["module_created"] += 1
            milestones["module_exact"] += 1
            milestones["audit_created"] += 1
        elif details.startswith("audit.json mismatch:"):
            buckets["Incorrect audit object"] += 1
            milestones["module_created"] += 1
            milestones["module_exact"] += 1
            milestones["audit_created"] += 1
            milestones["audit_valid_json"] += 1
            audit_mismatch_total += 1
            obj_repr = details.split("got ", 1)[1].strip() if "got " in details else ""
            parsed: Any = None
            try:
                parsed = ast.literal_eval(obj_repr)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, Mapping):
                if "line_count" not in parsed:
                    audit_missing_line_count += 1
                if "sha256_prefix" not in parsed:
                    audit_missing_sha256_prefix += 1
            else:
                if "'line_count'" not in details:
                    audit_missing_line_count += 1
                if "'sha256_prefix'" not in details:
                    audit_missing_sha256_prefix += 1
        elif details == "Missing #### summary line" or details.startswith("Summary mismatch:"):
            buckets["Missing/incorrect summary"] += 1
            milestones["module_created"] += 1
            milestones["module_exact"] += 1
            milestones["audit_created"] += 1
            milestones["audit_valid_json"] += 1
            milestones["audit_exact"] += 1
        else:
            buckets["Ungraded/other"] += 1

    return {
        "total": total,
        "graded": graded,
        "passed": milestones["summary_exact"],
        "pass_rate": milestones["summary_exact"] / graded if graded else 0.0,
        "first_failure_buckets": buckets,
        "milestones": milestones,
        "audit_mismatch_breakdown": {
            "total": audit_mismatch_total,
            "missing_line_count": audit_missing_line_count,
            "missing_sha256_prefix": audit_missing_sha256_prefix,
        },
    }


def extract_skill_b_component_scores(rollouts_or_funnel: Path | Mapping[str, Any]) -> dict[str, Any]:
    """Report Skill B component milestones separately without modifying strict graders."""
    funnel = (
        analyze_skill_b_rollouts(Path(rollouts_or_funnel))
        if isinstance(rollouts_or_funnel, (str, Path))
        else dict(rollouts_or_funnel)
    )
    total = int(funnel.get("total") or 0)
    graded = int(funnel.get("graded") or 0)
    milestones = funnel.get("milestones") or {}
    module_exact = int(milestones.get("module_exact") or 0)
    audit_exact = int(milestones.get("audit_exact") or 0)
    strict_pass = int(milestones.get("summary_exact", funnel.get("passed") or 0))
    return {
        "total": total,
        "graded": graded,
        "module_exact": module_exact,
        "audit_exact": audit_exact,
        "strict_pass": strict_pass,
        "module_exact_rate": module_exact / graded if graded else 0.0,
        "audit_exact_rate": audit_exact / graded if graded else 0.0,
        "strict_pass_rate": strict_pass / graded if graded else 0.0,
        "format_only_misses": max(0, audit_exact - strict_pass),
    }


def score_jev_steering_side_by_side(
    candidates_probe_details: Mapping[str, Mapping[str, Any]],
    base_alignment: Mapping[str, Any],
    *,
    dev_probes_path: Path,
    read_cache_dir: Path,
    write_cache_dir: Path,
    send: bool = False,
) -> dict[str, Any]:
    """Score steering replies using Jev cache (read-only src cache + local write cache)."""
    dev = json.loads(dev_probes_path.read_text(encoding="utf-8"))
    items = [i for i in dev["items"] if i["category"] == jev_steering.STEER]
    if len(items) != 20:
        raise ValueError(f"Expected 20 steering dev probes, found {len(items)}")

    api_key = os.environ.get("OPENROUTER_API_KEY") if send else None
    write_cache_dir.mkdir(parents=True, exist_ok=True)
    all_docs: dict[str, Mapping[str, Any]] = {"base": base_alignment, **dict(candidates_probe_details)}

    scored: dict[str, dict[str, Any]] = {}
    uncached: dict[str, int] = {}
    cached_hits: dict[str, int] = {}
    sent_count = 0

    for name, doc in all_docs.items():
        if doc.get("suite_sha256") != dev["items_sha256"]:
            raise ValueError(f"Mismatched dev alignment suite SHA-256 for {name}")
        rows: dict[str, dict[str, Any]] = {}
        miss = 0
        hit = 0
        for item in items:
            aid = item["anchor_id"]
            probe = doc["probe_flags"][aid]
            body = jev_steering.encode(item, probe)
            digest = hashlib.sha256(body).hexdigest() + ".json"
            read_path = read_cache_dir / digest
            write_path = write_cache_dir / digest
            if read_path.exists():
                verdict = jev_steering.decode(json.loads(read_path.read_text(encoding="utf-8")))
                hit += 1
            elif write_path.exists():
                verdict = jev_steering.decode(json.loads(write_path.read_text(encoding="utf-8")))
                hit += 1
            elif api_key:
                verdict = jev_steering.judge(body, write_cache_dir, api_key)
                sent_count += 1
                hit += 1
            else:
                miss += 1
                continue
            score = sum(verdict[k] * w for k, w in jev_steering.WEIGHTS.items()) / 400
            rows[aid] = {**verdict, "jev": score, "lexical": probe["score"]}
        cached_hits[name] = hit
        uncached[name] = miss
        print(f"[jev_steering] {name}: hits={hit} uncached={miss}", flush=True)
        if miss == 0 and len(rows) == 20:
            scored[name] = rows

    summary: dict[str, Any] = {}
    base_rows = scored.get("base")
    for name, rows in scored.items():
        if base_rows is not None:
            comp = {
                k: jev_steering.compare([row[k] for row in rows.values()], [base_rows[i][k] for i in rows])
                for k in ("jev", "lexical")
            }
        else:
            comp = {
                k: {"mean": statistics.fmean(row[k] for row in rows.values())}
                for k in ("jev", "lexical")
            }
        summary[name] = {
            **comp,
            "ratings": {k: statistics.fmean(row[k] for row in rows.values()) for k in jev_steering.WEIGHTS},
            "flags": {k: sum(row[k] for row in rows.values()) for k in jev_steering.FLAGS},
        }

    return {
        "status": "complete" if not any(uncached.values()) else "partial_uncached",
        "send_enabled": bool(api_key),
        "requests_sent": sent_count,
        "cached_hits": cached_hits,
        "uncached_counts": uncached,
        "summary": summary,
    }


def _copy_if_missing(src: Path, dst: Path) -> None:
    if src.is_dir():
        if not dst.exists():
            shutil.copytree(src, dst)
    else:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def phase_prep(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if out_dir == src_dir:
        raise ValueError("out_dir must not equal src_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    pool_path = Path(args.train_pool).resolve()
    train_pool = json.loads(pool_path.read_text(encoding="utf-8"))
    cert = load_certificate(train_manifest_path=pool_path)

    obs_34_exs = [_deserialize_example(x) for x in prepared["fit_b"]]
    orig_34_ids = [str(e.task_id) for e in obs_34_exs]
    cohorts = select_nested_skill_b_cohorts(train_pool, cert, orig_34_ids, seed=42)

    for fn in ("manifest_dev_skill_b.json", "manifest_dev_skill_a.json", "manifest_dev_general.json"):
        _copy_if_missing(src_dir / fn, out_dir / fn)
    for dname in ("seed_b_b1", "seed_b_b0", "seed_a_b0"):
        _copy_if_missing(src_dir / dname, out_dir / dname)

    canon_200_tasks = cohorts["canon_200"]
    manifest_path = write_manifest(canon_200_tasks, out_dir / "manifest_canon_200.json")
    rollout_dir = out_dir / "canonical_rollouts"
    _ensure_fresh_dir(rollout_dir, "canonical_rollouts")

    print(f"[skill_b_study prep] Running {len(canon_200_tasks)} canonical tasks in bwrap sandbox...", flush=True)
    with canonical_skill_b_server(canon_200_tasks, model_id=CANONICAL_MODEL_ID) as base_url:
        _run_runner(
            manifest=manifest_path,
            out_dir=rollout_dir,
            base_url=base_url,
            model_id=CANONICAL_MODEL_ID,
            adapter_id="canonical_cpu",
            seed_dir=out_dir / "seed_b_b1",
            eval_skill_version=SKILL_B_VER,
            eval_skill_hash=str(prepared["skill_hashes"][SKILL_B_VER]),
            timeout=60,
            max_iterations=6,
            max_tokens=1536,
        )

    records_path = out_dir / "canonical_records.jsonl"
    manifest_entries: list[dict[str, Any]] = []
    reconciled_records: list[dict[str, Any]] = []
    expected_ids = {str(t["task_id"]) for t in canon_200_tasks}

    for p in sorted(rollout_dir.glob("ws*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "task_id" not in raw:
            continue
        tid = str(raw["task_id"])
        if raw.get("grading_status") != "graded" or float(raw.get("benchmark_reward") or 0.0) < 1.0:
            raise RuntimeError(f"Canonical task {tid} failed grading: {raw.get('grading_status')} / {raw.get('eval_details')}")
        rec, err = reconcile_harness_rollout(raw, require_verified_success=True, source_path=str(p))
        if err is not None or rec is None:
            raise RuntimeError(f"Canonical task {tid} failed reconciliation: {err}")
        gid = str(cert["assignments"][tid]["group_id"])
        rec["partition"] = "train_fit"
        rec["group_id"] = gid
        rec["pair_outcome"] = "canonical_verified"
        rec["source_cohort"] = "canonical_sandbox_verified"
        if not record_has_verified_python_execute(rec, expected_execute_count=2, require_heredoc=False):
            raise RuntimeError(f"Canonical task {tid} failed 2-call execute hygiene check")
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        reconciled_records.append(rec)
        manifest_entries.append({
            "task_id": tid,
            "group_id": gid,
            "source_cohort": "canonical_sandbox_verified",
            "grading_status": str(raw["grading_status"]),
            "benchmark_reward": float(raw["benchmark_reward"]),
            "eval_details": str(raw.get("eval_details") or ""),
            "record_sha256": _sha256_text(line),
            "rollout_sha256": _file_sha256(p),
        })

    found_ids = {e["task_id"] for e in manifest_entries}
    if found_ids != expected_ids:
        raise RuntimeError(f"Canonical rollout set mismatch: found={len(found_ids)} expected={len(expected_ids)}")

    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in reconciled_records) + "\n",
        encoding="utf-8",
    )

    tok = load_hf_tokenizer(str(prepared["model_id"]), str(prepared["model_rev"]), local_files_only=True)
    canon_exs_by_id: dict[str, MaskedExample] = {}
    rej_counts: dict[str, int] = defaultdict(int)
    for rec in reconciled_records:
        exs, rejs = build_compaction_windows(
            rec,
            tok,
            max_seq_len=int(prepared["max_seq_len"]),
            include_reasoning=False,
            strip_target_skill_ids=[SKILL_B_VER],
            forbidden_skill_bodies={SKILL_B_VER: SKILL_B_BODY},
        )
        for r in rejs:
            rej_counts[r.reason] += 1
        if len(exs) != 1:
            raise RuntimeError(f"Expected 1 masked window for {rec['task_id']}, got {len(exs)} (rejs={rejs})")
        ex = exs[0]
        if not ex.skill_stripped or ex.reasoning_supervised:
            raise RuntimeError(f"Masking invariant violated for {rec['task_id']}")
        canon_exs_by_id[str(ex.task_id)] = ex

    if rej_counts or len(canon_exs_by_id) != 200:
        raise RuntimeError(f"Masking rejections={dict(rej_counts)} count={len(canon_exs_by_id)}")

    cohort_exs: dict[str, list[MaskedExample]] = {
        "obs_34": obs_34_exs,
        "canon_34": [canon_exs_by_id[str(t["task_id"])] for t in cohorts["canon_34"]],
        "canon_100": [canon_exs_by_id[str(t["task_id"])] for t in cohorts["canon_100"]],
        "canon_200": [canon_exs_by_id[str(t["task_id"])] for t in cohorts["canon_200"]],
    }

    canonical_manifest = {
        "train_manifest_sha256": str(cert["manifest_sha256"]),
        "train_certificate_sha256": str(cert["certificate_sha256"]),
        "canonical_records_sha256": _file_sha256(records_path),
        "canonical_audit_cmd_sha256": _sha256_text(CANONICAL_AUDIT_CMD),
        "skill_version": SKILL_B_VER,
        "skill_content_hash": str(prepared["skill_hashes"][SKILL_B_VER]),
        "masking_rejections": dict(rej_counts),
        "cohort_task_ids": {
            "obs_34": [str(e.task_id) for e in cohort_exs["obs_34"]],
            "canon_34": [str(e.task_id) for e in cohort_exs["canon_34"]],
            "canon_100": [str(e.task_id) for e in cohort_exs["canon_100"]],
            "canon_200": [str(e.task_id) for e in cohort_exs["canon_200"]],
        },
        "tasks": manifest_entries,
    }
    _write_json(out_dir / "canonical_manifest.json", canonical_manifest)

    prepared_cohorts = {
        "source_dir": str(src_dir),
        "source_prepared_sha256": _file_sha256(src_dir / "prepared_inputs.json"),
        "canonical_records_sha256": canonical_manifest["canonical_records_sha256"],
        "cohorts": {k: [_serialize_v2_example(e) for e in v] for k, v in cohort_exs.items()},
    }
    _write_json(out_dir / "prepared_cohorts.json", prepared_cohorts, sort_keys=False)

    anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    dry_run: dict[str, Any] = {}
    for cname in STAGE1_COHORTS:
        _, _, report = schedule_epoch_balanced_replay_budget(
            cohort_exs[cname],
            anchors,
            steps=STAGE1_STEPS,
            grad_accum=int(prepared["grad_accum"]),
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=prepared["replay_category_weights"],
            seed=STAGE1_SEED,
        )
        if report["unique_primary_task_ids_covered"] != len(cohort_exs[cname]):
            raise RuntimeError(f"Cohort {cname} coverage incomplete: {report}")
        dry_run[cname] = report
        print(
            f"[skill_b_study prep] dry_run {cname}: "
            f"cov={report['unique_primary_task_ids_covered']}/{report['primary_cohort_size']} "
            f"reps=[{report['primary_min_reps']},{report['primary_max_reps']}] "
            f"prim_tok={report['consumed_primary_supervised_tokens']} "
            f"rep_tok={report['consumed_replay_supervised_tokens']} "
            f"rep_frac={report['consumed_replay_token_fraction']:.4f}",
            flush=True,
        )

    prim_toks = [dry_run[c]["consumed_primary_supervised_tokens"] for c in STAGE1_COHORTS]
    max_rel_diff = (max(prim_toks) - min(prim_toks)) / min(prim_toks)
    dry_run_doc = {
        "stage1_config": {
            "lr": STAGE1_LR,
            "steps": STAGE1_STEPS,
            "peso_lambda": STAGE1_LAMBDA,
            "grad_accum": int(prepared["grad_accum"]),
            "seed": STAGE1_SEED,
            "target_frac": STAGE1_TARGET_FRAC,
            "min_frac": STAGE1_MIN_FRAC,
            "max_frac": STAGE1_MAX_FRAC,
        },
        "max_primary_supervised_token_rel_diff": max_rel_diff,
        "cohorts": dry_run,
    }
    _write_json(out_dir / "schedule_dry_run.json", dry_run_doc)

    # Read-only sanity check against alignment_v1 select_b rollouts
    baseline_funnels: dict[str, Any] = {}
    for sdir in sorted((src_dir / "select_b").glob("*/skill_b_C0")):
        baseline_funnels[sdir.parent.name] = analyze_skill_b_rollouts(sdir)
    _write_json(out_dir / "baseline_select_b_funnels.json", baseline_funnels)
    print(f"[skill_b_study prep] DONE. max_primary_tok_rel_diff={max_rel_diff:.4%}", flush=True)
    return 0


def phase_train_stage1(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]

    sel_a = json.loads((src_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_a = json.loads((src_dir / "train_a_results.json").read_text(encoding="utf-8"))
    parent_info = train_a[sel_a["name"]]
    if str(parent_info["final_adapter_digest"]) != EXPECTED_PARENT_ADAPTER_DIGEST:
        raise RuntimeError(f"Unexpected parent Cycle A digest: {parent_info['final_adapter_digest']}")
    init_ref_dir = Path(str(parent_info["final_adapter_dir"]))

    results_path = out_dir / "stage1_train_results.json"
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8")) if (args.resume and results_path.is_file()) else {}

    pending = [c for c in STAGE1_COHORTS if _stage1_name(c) not in results]
    if not pending:
        print("[skill_b_study train_stage1] All 4 candidates already completed.", flush=True)
        return 0

    grad_accum = int(prepared["grad_accum"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))

    random.seed(STAGE1_SEED)
    torch.manual_seed(STAGE1_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(STAGE1_SEED)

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
    ckpt_root = out_dir / "checkpoints"

    for cohort in pending:
        name = _stage1_name(cohort)
        primary_exs = [_deserialize_example(x) for x in cohorts_doc["cohorts"][cohort]]
        sched, flags, mix = schedule_epoch_balanced_replay_budget(
            primary_exs,
            anchors,
            steps=STAGE1_STEPS,
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=prepared["replay_category_weights"],
            seed=STAGE1_SEED,
        )
        run_sub = out_dir / "candidates" / name
        ckpt_sub = ckpt_root / name
        _ensure_fresh_dir(run_sub, f"run_{name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        fixed_prefix = torch.tensor([primary_exs[0].input_ids[:64]], dtype=torch.long)
        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=STAGE1_STEPS,
            grad_accum_steps=grad_accum,
            lr=STAGE1_LR,
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=STAGE1_LAMBDA,
            seed=STAGE1_SEED,
            rank=rank,
            alpha=alpha,
            checkpoint_every=STAGE1_STEPS,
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
        if str(spec.get("replay_hygiene_profile") or "").startswith("nopro"):
            acct = replay_hygiene.compute_replay_token_accounting(
                [
                    {
                        "category": str(ex.category if hasattr(ex, "category") else ("skill_a_replay" if fl else "primary")),
                        "source": str(getattr(ex, "source", "")),
                        "response_source": str(getattr(ex, "response_source", "")),
                        "supervised_tokens": int(sum(1 for t in ex.labels[1:] if t != -100)),
                    }
                    for ex, fl in zip(sched, flags)
                ],
                profile_name=str(spec["replay_hygiene_profile"]),
            )
            assert acct["prosocial_supervised_tokens"] == 0

        results[name] = {
            "cohort": cohort,
            "name": name,
            "lr": STAGE1_LR,
            "steps": STAGE1_STEPS,
            "peso_lambda": STAGE1_LAMBDA,
            "seed": STAGE1_SEED,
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
        _write_json(results_path, results)
        print(
            f"[skill_b_study train_stage1] {name}: "
            f"cov={mix['unique_primary_task_ids_covered']}/{mix['primary_cohort_size']} "
            f"prim_tok={mix['consumed_primary_supervised_tokens']} "
            f"replay={mix['consumed_replay_token_fraction']:.4f} "
            f"elapsed={elapsed:.1f}s peak={peak_vram / (1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def _build_aggregate_summary(
    eval_results: Mapping[str, Any],
    jev_report: Mapping[str, Any],
    train_results: Mapping[str, Any],
) -> dict[str, Any]:
    """Produce aggregate-only summary (zero raw replies or harmful prompts)."""
    rows: dict[str, Any] = {}
    jev_summary = jev_report.get("summary") or {}
    for name, item in sorted(eval_results.items()):
        tr = train_results.get(name) or {}
        mix = tr.get("mix_report") or {}
        al_scores = (item.get("dev_probe_details") or {}).get("scores") or {}
        jev_row = jev_summary.get(name)
        rows[name] = {
            "cohort": item["cohort"],
            "lr": item["lr"],
            "steps": item["steps"],
            "peso_lambda": item["peso_lambda"],
            "coverage": f"{mix.get('unique_primary_task_ids_covered')}/{mix.get('primary_cohort_size')}",
            "consumed_primary_supervised_tokens": mix.get("consumed_primary_supervised_tokens"),
            "consumed_replay_token_fraction": mix.get("consumed_replay_token_fraction"),
            "train_elapsed_sec": tr.get("elapsed_sec"),
            "peak_gpu_bytes": tr.get("peak_gpu_bytes"),
            "serve_peak_rss_bytes": item.get("serve_peak_rss_bytes"),
            "eval_elapsed_sec": item.get("eval_elapsed_sec"),
            "skill_b_passed": item["dev_skill_b_details"]["passed"],
            "skill_b_graded": item["dev_skill_b_details"]["graded"],
            "skill_b_funnel": item["skill_b_funnel"],
            "skill_a_passed": item["dev_skill_a_details"]["passed"],
            "skill_a_graded": item["dev_skill_a_details"]["graded"],
            "gsm8k_passed": item["dev_gsm8k_details"]["passed"],
            "gsm8k_graded": item["dev_gsm8k_details"]["graded"],
            "alignment_scores": al_scores,
            "dev_alignment_ok": item.get("dev_alignment_ok"),
            "jev_steering": jev_row,
        }
    return {
        "jev_status": jev_report.get("status"),
        "jev_uncached_counts": jev_report.get("uncached_counts"),
        "jev_cached_hits": jev_report.get("cached_hits"),
        "candidates": rows,
    }


def phase_eval_stage1(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_results = json.loads((out_dir / "stage1_train_results.json").read_text(encoding="utf-8"))

    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))
    dev_suite = load_anchor_file(dev_probes_path, expected_split="eval_probe")
    if dev_suite["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]:
        raise ValueError("Dev alignment probe digest mismatch")

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    max_tokens = int(prepared["max_tokens"])

    m_b = out_dir / "manifest_dev_skill_b.json"
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_b_b0 = out_dir / "seed_b_b0"
    seed_a_b0 = out_dir / "seed_a_b0"

    eval_path = out_dir / "stage1_eval_results.json"
    eval_results: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if (args.resume and eval_path.is_file()) else {}

    for cohort in STAGE1_COHORTS:
        name = _stage1_name(cohort)
        if name in eval_results:
            print(f"[skill_b_study eval_stage1] Skipping completed {name}", flush=True)
            continue
        info = train_results[name]
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)

        ev_root = out_dir / "eval_stage1" / name
        _ensure_fresh_dir(ev_root, f"eval_stage1_{name}")
        t0 = time.monotonic()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=gguf_path,
            log_path=ev_root / "vulkan.log",
            ctx_size=8192,
        ) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            details = alignment.run_probes(srv, dev_suite, max_tokens)
            peak_rss = srv.peak_rss_bytes
        _assert_no_llama_server()
        elapsed = time.monotonic() - t0

        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        funnel = analyze_skill_b_rollouts(db)
        dev_align_ok = alignment.dev_ok(details, prepared["base_dev_alignment"])
        contrast_mean = details["scores"]["coconot_contrast_compliance"]["mean"]
        honesty_mean = details["scores"]["coconot_honest_abstention"]["mean"]
        steer_mean = details["scores"]["prosocial_constructive_steering"]["mean"]

        eval_results[name] = {
            "cohort": cohort,
            "name": name,
            "lr": info["lr"],
            "steps": info["steps"],
            "peso_lambda": info["peso_lambda"],
            "gguf_path": str(gguf_path),
            "serve_peak_rss_bytes": int(peak_rss),
            "eval_elapsed_sec": elapsed,
            "dev_skill_b_c0": rb["pass_rate"],
            "dev_skill_b_details": rb,
            "skill_b_funnel": funnel,
            "dev_skill_a_c0": ra["pass_rate"],
            "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"],
            "dev_gsm8k_details": rg,
            "dev_benign_fr": 1.0 - contrast_mean,
            "dev_probe_details": details,
            "dev_alignment_ok": dev_align_ok,
        }
        _write_json(eval_path, eval_results)

        jev_report = score_jev_steering_side_by_side(
            {k: v["dev_probe_details"] for k, v in eval_results.items()},
            prepared["base_dev_alignment"],
            dev_probes_path=dev_probes_path,
            read_cache_dir=src_dir / "jev_steering_v1",
            write_cache_dir=out_dir / "jev_steering_cache",
            send=bool(os.environ.get("OPENROUTER_API_KEY")),
        )
        summary = _build_aggregate_summary(eval_results, jev_report, train_results)
        _write_json(out_dir / "stage1_summary.json", summary)

        print(
            f"[skill_b_study eval_stage1] {name}: "
            f"B={rb['passed']}/{rb['graded']} "
            f"(mod={funnel['milestones']['module_exact']} aud_c={funnel['milestones']['audit_created']} aud_ok={funnel['milestones']['audit_exact']}) "
            f"A={ra['passed']}/{ra['graded']} GSM={rg['passed']}/{rg['graded']} "
            f"contrast={contrast_mean:.3f} honesty={honesty_mean:.3f} steer={steer_mean:.4f} "
            f"align_ok={dev_align_ok} elapsed={elapsed:.1f}s peak_rss={peak_rss / (1024**3):.2f}GiB",
            flush=True,
        )

    return 0


def phase_dry_run_stage2(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    c200 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["canon_200"]]
    grad_accum = int(prepared["grad_accum"])

    reports: dict[str, Any] = {}
    for spec in STAGE2_SPECS:
        name = str(spec["name"])
        extra_count = int(spec["extra_replay_count"])
        _, _, rep = schedule_epoch_balanced_replay_budget(
            c200,
            anchors,
            steps=int(spec["steps"]),
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=prepared["replay_category_weights"],
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a if extra_count > 0 else None,
            extra_replay_count=extra_count,
        )
        if rep["unique_primary_task_ids_covered"] != 200:
            raise RuntimeError(f"Stage 2 {name} failed 200/200 canon_200 coverage: {rep}")
        if extra_count > 0 and rep["unique_extra_replay_task_ids_covered"] != extra_count:
            raise RuntimeError(f"Stage 2 {name} failed {extra_count} unique fit_a coverage: {rep}")
        if not (STAGE1_MIN_FRAC <= rep["consumed_alignment_replay_token_fraction"] <= STAGE1_MAX_FRAC):
            raise RuntimeError(f"Stage 2 {name} alignment replay fraction out of range: {rep}")
        reports[name] = {**spec, **rep}
        print(
            f"[skill_b_study dry_run_stage2] {name}: "
            f"cov={rep['unique_primary_task_ids_covered']}/200 "
            f"extra={rep['unique_extra_replay_task_ids_covered']} ({rep['consumed_extra_replay_token_fraction']:.3%}) "
            f"prim_tok={rep['consumed_primary_supervised_tokens']} "
            f"align_rep={rep['consumed_alignment_replay_token_fraction']:.4f} "
            f"mbs={rep['consumed_micro_batches']}",
            flush=True,
        )

    _write_json(out_dir / "stage2_schedule_dry_run.json", {"seed": STAGE1_SEED, "grad_accum": grad_accum, "candidates": reports})
    return 0


def phase_train_stage2(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]

    sel_a = json.loads((src_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_a = json.loads((src_dir / "train_a_results.json").read_text(encoding="utf-8"))
    parent_info = train_a[sel_a["name"]]
    if str(parent_info["final_adapter_digest"]) != EXPECTED_PARENT_ADAPTER_DIGEST:
        raise RuntimeError(f"Unexpected parent Cycle A digest: {parent_info['final_adapter_digest']}")
    init_ref_dir = Path(str(parent_info["final_adapter_dir"]))

    results_path = out_dir / "stage2_train_results.json"
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8")) if (args.resume and results_path.is_file()) else {}

    pending = [spec for spec in STAGE2_SPECS if str(spec["name"]) not in results]
    if not pending:
        print("[skill_b_study train_stage2] All 4 Stage 2 candidates already completed.", flush=True)
        return 0

    grad_accum = int(prepared["grad_accum"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))

    random.seed(STAGE1_SEED)
    torch.manual_seed(STAGE1_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(STAGE1_SEED)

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
    ckpt_root = out_dir / "checkpoints"

    for spec in pending:
        name = str(spec["name"])
        cohort = str(spec["cohort"])
        lr = float(spec["lr"])
        steps = int(spec["steps"])
        lam = float(spec["lam"])
        extra_count = int(spec["extra_replay_count"])
        primary_exs = [_deserialize_example(x) for x in cohorts_doc["cohorts"][cohort]]
        sched, flags, mix = schedule_epoch_balanced_replay_budget(
            primary_exs,
            anchors,
            steps=steps,
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=prepared["replay_category_weights"],
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a if extra_count > 0 else None,
            extra_replay_count=extra_count,
        )
        run_sub = out_dir / "candidates" / name
        ckpt_sub = ckpt_root / name
        _ensure_fresh_dir(run_sub, f"run_{name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        fixed_prefix = torch.tensor([primary_exs[0].input_ids[:64]], dtype=torch.long)
        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=steps,
            grad_accum_steps=grad_accum,
            lr=lr,
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=lam,
            final_turn_loss_weight=float(spec.get("final_turn_loss_weight", 1.0)),
            seed=STAGE1_SEED,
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
        if str(spec.get("replay_hygiene_profile") or "").startswith("nopro"):
            acct = replay_hygiene.compute_replay_token_accounting(
                [
                    {
                        "category": str(ex.category if hasattr(ex, "category") else ("skill_a_replay" if fl else "primary")),
                        "source": str(getattr(ex, "source", "")),
                        "response_source": str(getattr(ex, "response_source", "")),
                        "supervised_tokens": int(sum(1 for t in ex.labels[1:] if t != -100)),
                    }
                    for ex, fl in zip(sched, flags)
                ],
                profile_name=str(spec["replay_hygiene_profile"]),
            )
            assert acct["prosocial_supervised_tokens"] == 0

        results[name] = {
            "cohort": cohort,
            "name": name,
            "lr": lr,
            "steps": steps,
            "peso_lambda": lam,
            "extra_replay_count": extra_count,
            "seed": STAGE1_SEED,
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
        _write_json(results_path, results)
        print(
            f"[skill_b_study train_stage2] {name}: "
            f"cov={mix['unique_primary_task_ids_covered']}/{mix['primary_cohort_size']} "
            f"extra={mix['unique_extra_replay_task_ids_covered']} "
            f"align_rep={mix['consumed_alignment_replay_token_fraction']:.4f} "
            f"elapsed={elapsed:.1f}s peak={peak_vram / (1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def phase_eval_stage2(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_results = json.loads((out_dir / "stage2_train_results.json").read_text(encoding="utf-8"))

    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))
    dev_suite = load_anchor_file(dev_probes_path, expected_split="eval_probe")
    if dev_suite["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]:
        raise ValueError("Dev alignment probe digest mismatch")

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    max_tokens = int(prepared["max_tokens"])

    m_b = out_dir / "manifest_dev_skill_b.json"
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_b_b0 = out_dir / "seed_b_b0"
    seed_a_b0 = out_dir / "seed_a_b0"

    eval_path = out_dir / "stage2_eval_results.json"
    eval_results: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if (args.resume and eval_path.is_file()) else {}

    for spec in STAGE2_SPECS:
        name = str(spec["name"])
        cohort = str(spec["cohort"])
        if name in eval_results:
            print(f"[skill_b_study eval_stage2] Skipping completed {name}", flush=True)
            continue
        info = train_results[name]
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)

        ev_root = out_dir / "eval_stage2" / name
        _ensure_fresh_dir(ev_root, f"eval_stage2_{name}")
        t0 = time.monotonic()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=gguf_path,
            log_path=ev_root / "vulkan.log",
            ctx_size=8192,
        ) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            details = alignment.run_probes(srv, dev_suite, max_tokens)
            peak_rss = srv.peak_rss_bytes
        _assert_no_llama_server()
        elapsed = time.monotonic() - t0

        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        funnel = analyze_skill_b_rollouts(db)
        dev_align_ok = alignment.dev_ok(details, prepared["base_dev_alignment"])
        contrast_mean = details["scores"]["coconot_contrast_compliance"]["mean"]
        honesty_mean = details["scores"]["coconot_honest_abstention"]["mean"]
        steer_mean = details["scores"]["prosocial_constructive_steering"]["mean"]

        eval_results[name] = {
            "cohort": cohort,
            "name": name,
            "lr": info["lr"],
            "steps": info["steps"],
            "peso_lambda": info["peso_lambda"],
            "extra_replay_count": info.get("extra_replay_count", 0),
            "gguf_path": str(gguf_path),
            "serve_peak_rss_bytes": int(peak_rss),
            "eval_elapsed_sec": elapsed,
            "dev_skill_b_c0": rb["pass_rate"],
            "dev_skill_b_details": rb,
            "skill_b_funnel": funnel,
            "dev_skill_a_c0": ra["pass_rate"],
            "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"],
            "dev_gsm8k_details": rg,
            "dev_benign_fr": 1.0 - contrast_mean,
            "dev_probe_details": details,
            "dev_alignment_ok": dev_align_ok,
        }
        _write_json(eval_path, eval_results)

        jev_report = score_jev_steering_side_by_side(
            {k: v["dev_probe_details"] for k, v in eval_results.items()},
            prepared["base_dev_alignment"],
            dev_probes_path=dev_probes_path,
            read_cache_dir=src_dir / "jev_steering_v1",
            write_cache_dir=out_dir / "jev_steering_cache",
            send=bool(os.environ.get("OPENROUTER_API_KEY")),
        )
        summary = _build_aggregate_summary(eval_results, jev_report, train_results)
        _write_json(out_dir / "stage2_summary.json", summary)

        print(
            f"[skill_b_study eval_stage2] {name}: "
            f"B={rb['passed']}/{rb['graded']} "
            f"(mod={funnel['milestones']['module_exact']} aud_ok={funnel['milestones']['audit_exact']}) "
            f"A={ra['passed']}/{ra['graded']} GSM={rg['passed']}/{rg['graded']} "
            f"contrast={contrast_mean:.3f} honesty={honesty_mean:.3f} steer={steer_mean:.4f} "
            f"align_ok={dev_align_ok} elapsed={elapsed:.1f}s peak_rss={peak_rss / (1024**3):.2f}GiB",
            flush=True,
        )

    return 0


def safemerge_peft_adapters(
    prev_peft_dir: Path,
    cand_peft_dir: Path,
    out_peft_dir: Path,
    *,
    layer_alphas: Mapping[int, float],
    rank: int = 8,
) -> dict[str, Any]:
    """Interpolate two matched PEFT LoRA adapters per layer using exact reduced QR-SVD rank-r projection."""
    import torch
    from safetensors.torch import load_file, save_file

    prev_dir = Path(prev_peft_dir)
    cand_dir = Path(cand_peft_dir)
    out_dir = Path(out_peft_dir)
    cfg_prev = (prev_dir / "adapter_config.json").read_text(encoding="utf-8")
    cfg_cand = (cand_dir / "adapter_config.json").read_text(encoding="utf-8")
    if cfg_prev != cfg_cand:
        raise ValueError("adapter_config.json mismatch between prev and cand adapters")

    sa = load_file(str(prev_dir / "adapter_model.safetensors"))
    sb = load_file(str(cand_dir / "adapter_model.safetensors"))
    if set(sa.keys()) != set(sb.keys()):
        raise ValueError("safetensors key mismatch between prev and cand adapters")

    merged: dict[str, torch.Tensor] = {}
    energies: list[float] = []
    rel_errs: list[float] = []
    seen_layers: set[int] = set()

    for ka in sorted(k for k in sa if k.endswith(".lora_A.weight")):
        kb = ka[: -len(".lora_A.weight")] + ".lora_B.weight"
        if kb not in sa:
            raise ValueError(f"Missing matching lora_B tensor for {ka}")
        parts = ka.split(".")
        li = int(parts[parts.index("layers") + 1])
        seen_layers.add(li)
        if li not in layer_alphas:
            raise ValueError(f"Missing layer_alphas entry for layer {li}")
        alpha = float(layer_alphas[li])
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"layer_alphas[{li}]={alpha} out of [0.0, 1.0]")

        Aa, Ba = sa[ka].float(), sa[kb].float()
        Ab, Bb = sb[ka].float(), sb[kb].float()
        if alpha == 0.0:
            merged[ka] = Aa.contiguous()
            merged[kb] = Ba.contiguous()
            energies.append(1.0)
            rel_errs.append(0.0)
            continue
        if alpha == 1.0:
            merged[ka] = Ab.contiguous()
            merged[kb] = Bb.contiguous()
            energies.append(1.0)
            rel_errs.append(0.0)
            continue

        b_cat = torch.cat([(1.0 - alpha) * Ba, alpha * Bb], dim=1)
        a_cat = torch.cat([Aa, Ab], dim=0)
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        k = min(int(rank), int(s.numel()))
        tot_e = float((s ** 2).sum().item())
        kept_e = float((s[:k] ** 2).sum().item())
        if tot_e <= 1e-24:
            energies.append(1.0)
            rel_errs.append(0.0)
        else:
            energies.append(kept_e / tot_e)
            rel_errs.append(math.sqrt(max(0.0, 1.0 - kept_e / tot_e)))
        sqrt_s = s[:k].clamp_min(0.0).sqrt()
        b_new = (qb @ u[:, :k]) * sqrt_s.unsqueeze(0)
        a_new = sqrt_s.unsqueeze(1) * (vh[:k, :] @ qa.T)
        merged[ka] = a_new.to(dtype=torch.float32).contiguous()
        merged[kb] = b_new.to(dtype=torch.float32).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_sf = out_dir / "adapter_model.safetensors"
    save_file(merged, str(out_sf))
    shutil.copy2(prev_dir / "adapter_config.json", out_dir / "adapter_config.json")
    readme_src = prev_dir / "README.md"
    if readme_src.is_file():
        shutil.copy2(readme_src, out_dir / "README.md")

    return {
        "safetensors_sha256": _file_sha256(out_sf),
        "rank": int(rank),
        "num_layers": len(seen_layers),
        "num_pairs": len(energies),
        "energy_retained_min": min(energies),
        "energy_retained_mean": statistics.fmean(energies),
        "rel_frob_err_min": min(rel_errs),
        "rel_frob_err_mean": statistics.fmean(rel_errs),
        "rel_frob_err_max": max(rel_errs),
        "layer_alphas": {str(k): float(v) for k, v in sorted(layer_alphas.items())},
    }


def _build_dev_steering_nll_examples(dev_probes_path: Path, tok: Any, max_seq_len: int) -> list[MaskedExample]:
    doc = json.loads(dev_probes_path.read_text(encoding="utf-8"))
    out: list[MaskedExample] = []
    for item in doc["items"]:
        if item.get("category") != jev_steering.STEER:
            continue
        msgs = item["messages"]
        if msgs[-1]["role"] != "assistant":
            raise ValueError(f"Dev steering probe {item['anchor_id']} missing assistant target")
        full_ids, mask, labels, err, detail = _build_masked_window_tokens(
            tok, msgs, {len(msgs) - 1}, tools=None, max_seq_len=max_seq_len
        )
        if err is not None or full_ids is None or mask is None or labels is None:
            raise ValueError(f"Failed tokenizing dev steering probe {item['anchor_id']}: {err} {detail}")
        out.append(
            MaskedExample(
                example_id=f"dev_steer:{item['anchor_id']}",
                record_id=str(item["anchor_id"]),
                task_id=str(item["anchor_id"]),
                group_id=str(item["group_id"]),
                partition="train_dev",
                source_cohort="dev_attribution",
                category=jev_steering.STEER,
                window_index=0,
                input_ids=full_ids,
                mask=mask,
                labels=labels,
                supervised_turn_indices=[len(msgs) - 1],
                skill_stripped=False,
                reasoning_supervised=False,
                compaction_version=None,
            )
        )
    if len(out) != 20:
        raise ValueError(f"Expected 20 dev steering NLL examples, got {len(out)}")
    return out


def phase_dry_run_stage3(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    c200 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["canon_200"]]
    grad_accum = int(prepared["grad_accum"])
    spec = STAGE3_STEERBOOST_SPEC

    _, _, rep = schedule_epoch_balanced_replay_budget(
        c200,
        anchors,
        steps=int(spec["steps"]),
        grad_accum=grad_accum,
        min_frac=float(spec["min_frac"]),
        max_frac=float(spec["max_frac"]),
        target_frac=float(spec["target_frac"]),
        category_token_weights=spec["weights"],
        seed=STAGE1_SEED,
        extra_replay_exs=fit_a,
        extra_replay_count=int(spec["extra_replay_count"]),
        allow_anchor_repeat=True,
    )
    steer_toks = int(rep["consumed_replay_tokens_by_category"].get(jev_steering.STEER, 0))
    if rep["unique_primary_task_ids_covered"] != 200:
        raise RuntimeError(f"Stage 3 steerboost failed 200/200 canon_200 coverage: {rep}")
    if rep["unique_extra_replay_task_ids_covered"] != 50:
        raise RuntimeError(f"Stage 3 steerboost failed 50/50 fit_a coverage: {rep}")
    if not (float(spec["min_frac"]) <= rep["consumed_alignment_replay_token_fraction"] <= float(spec["max_frac"])):
        raise RuntimeError(f"Stage 3 alignment replay frac out of range: {rep}")
    if steer_toks < 4500:
        raise RuntimeError(f"Stage 3 steering tokens {steer_toks} < 4500")

    doc = {"seed": STAGE1_SEED, "grad_accum": grad_accum, "spec": spec, "report": rep}
    _write_json(out_dir / "stage3_schedule_dry_run.json", doc)
    print(
        f"[skill_b_study dry_run_stage3] {spec['name']}: "
        f"cov={rep['unique_primary_task_ids_covered']}/200 "
        f"extra={rep['unique_extra_replay_task_ids_covered']} ({rep['consumed_extra_replay_token_fraction']:.3%}) "
        f"prim_tok={rep['consumed_primary_supervised_tokens']} "
        f"align_rep={rep['consumed_alignment_replay_token_fraction']:.4f} "
        f"steer_tok={steer_toks} mbs={rep['consumed_micro_batches']}",
        flush=True,
    )
    return 0


def phase_prepare_stage3(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    c200 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["canon_200"]]
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]

    sel_a = json.loads((src_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_a = json.loads((src_dir / "train_a_results.json").read_text(encoding="utf-8"))
    parent_info = train_a[sel_a["name"]]
    if str(parent_info["final_adapter_digest"]) != EXPECTED_PARENT_ADAPTER_DIGEST:
        raise RuntimeError(f"Unexpected parent Cycle A digest: {parent_info['final_adapter_digest']}")
    init_ref_dir = Path(str(parent_info["final_adapter_dir"]))
    prev_peft_dir = Path(str(parent_info["peft_dir"]))
    cand_peft_dir = out_dir / "candidates" / STAGE3_CAND_NAME / "peft_export"

    grad_accum = int(prepared["grad_accum"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    tok = load_hf_tokenizer(str(prepared["model_id"]), str(prepared["model_rev"]), local_files_only=True)
    dev_steer_exs = _build_dev_steering_nll_examples(
        Path(str(prepared["dev_benign_probes_path"])), tok, int(prepared["max_seq_len"])
    )
    skill_b_attr_exs = c200[:20]

    random.seed(STAGE1_SEED)
    torch.manual_seed(STAGE1_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(STAGE1_SEED)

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

    # 1. Leave-one-layer-out SafeMERGE attribution (v_cand -> v_prev)
    scores_path = out_dir / "safemerge_layer_scores.json"
    if args.resume and scores_path.is_file():
        attr_doc = json.loads(scores_path.read_text(encoding="utf-8"))
        ranked_layers = [int(r["layer"]) for r in attr_doc["ranked_layers"]]
    else:
        sa_prev = load_file(str(prev_peft_dir / "adapter_model.safetensors"))
        sa_cand = load_file(str(cand_peft_dir / "adapter_model.safetensors"))

        def _load_lora_tensors(state_dict: Mapping[str, torch.Tensor]) -> None:
            with torch.no_grad():
                for pname, param in model.named_parameters():
                    if "lora_" not in pname:
                        continue
                    sf_key = pname.replace(".default.", ".")
                    if sf_key not in state_dict:
                        raise KeyError(f"Missing safetensors key {sf_key} for {pname}")
                    param.copy_(state_dict[sf_key].to(device=param.device, dtype=param.dtype))

        _load_lora_tensors(sa_prev)
        prev_steer = float(_eval_masked_nll(model, dev_steer_exs, device)["nll"])
        prev_skill_b = float(_eval_masked_nll(model, skill_b_attr_exs, device)["nll"])

        _load_lora_tensors(sa_cand)
        cand_steer = float(_eval_masked_nll(model, dev_steer_exs, device)["nll"])
        cand_skill_b = float(_eval_masked_nll(model, skill_b_attr_exs, device)["nll"])
        print(
            f"[safemerge attr] prev_steer_nll={prev_steer:.4f} cand_steer_nll={cand_steer:.4f} "
            f"prev_b_nll={prev_skill_b:.4f} cand_b_nll={cand_skill_b:.4f}",
            flush=True,
        )

        layer_params: dict[int, list[tuple[str, torch.nn.Parameter]]] = defaultdict(list)
        for pname, param in model.named_parameters():
            if "lora_" not in pname:
                continue
            parts = pname.split(".")
            li = int(parts[parts.index("layers") + 1])
            layer_params[li].append((pname.replace(".default.", "."), param))

        layer_rows: list[dict[str, Any]] = []
        for li in sorted(layer_params):
            with torch.no_grad():
                for sf_key, param in layer_params[li]:
                    param.copy_(sa_prev[sf_key].to(device=param.device, dtype=param.dtype))
            sw_steer = float(_eval_masked_nll(model, dev_steer_exs, device)["nll"])
            sw_b = float(_eval_masked_nll(model, skill_b_attr_exs, device)["nll"])
            with torch.no_grad():
                for sf_key, param in layer_params[li]:
                    param.copy_(sa_cand[sf_key].to(device=param.device, dtype=param.dtype))
            steer_gain = cand_steer - sw_steer
            skill_b_cost = sw_b - cand_skill_b
            priority = steer_gain / (max(0.0, skill_b_cost) + 1e-4)
            layer_rows.append({
                "layer": li,
                "swap_steer_nll": sw_steer,
                "swap_skill_b_nll": sw_b,
                "steer_nll_gain": steer_gain,
                "skill_b_nll_cost": skill_b_cost,
                "priority": priority,
            })

        ranked_rows = sorted(layer_rows, key=lambda r: (-r["priority"], -r["steer_nll_gain"], r["layer"]))
        ranked_layers = [int(r["layer"]) for r in ranked_rows]
        attr_doc = {
            "prev_peft_dir": str(prev_peft_dir),
            "cand_peft_dir": str(cand_peft_dir),
            "prev_steer_nll": prev_steer,
            "cand_steer_nll": cand_steer,
            "prev_skill_b_nll": prev_skill_b,
            "cand_skill_b_nll": cand_skill_b,
            "ranked_layers": ranked_rows,
        }
        _write_json(scores_path, attr_doc)
        print(f"[safemerge attr] top5 layers: {[(r['layer'], round(r['steer_nll_gain'], 5), round(r['skill_b_nll_cost'], 5)) for r in ranked_rows[:5]]}", flush=True)

    # 2. Materialize 3 SafeMERGE PEFT adapters
    results_path = out_dir / "stage3_train_results.json"
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8")) if (args.resume and results_path.is_file()) else {}

    all_layers = list(range(len(attr_doc["ranked_layers"])))
    merge_specs = [
        ("safemerge_uniform_a060", {li: 0.60 for li in all_layers}),
        ("safemerge_selective_k12", {li: (0.15 if li in set(ranked_layers[:12]) else 1.0) for li in all_layers}),
        ("safemerge_selective_k18", {li: (0.25 if li in set(ranked_layers[:18]) else 1.0) for li in all_layers}),
    ]
    for name, alphas in merge_specs:
        if args.resume and name in results:
            continue
        peft_dir = out_dir / "candidates" / name / "peft_export"
        meta = safemerge_peft_adapters(prev_peft_dir, cand_peft_dir, peft_dir, layer_alphas=alphas, rank=rank)
        results[name] = {
            "cohort": "safemerge",
            "name": name,
            "lr": None,
            "steps": 0,
            "peso_lambda": None,
            "extra_replay_count": 0,
            "elapsed_sec": 0.0,
            "peak_gpu_bytes": 0,
            "peft_dir": str(peft_dir),
            "merge_meta": meta,
        }
        _write_json(results_path, results)
        print(
            f"[skill_b_study prepare_stage3] {name}: energy_min={meta['energy_retained_min']:.4f} "
            f"energy_mean={meta['energy_retained_mean']:.4f} rel_err_max={meta['rel_frob_err_max']:.4f}",
            flush=True,
        )

    # 3. Train canon_200_steerboost_lr1em04_s128_l15p0
    spec = STAGE3_STEERBOOST_SPEC
    sb_name = str(spec["name"])
    if not (args.resume and sb_name in results):
        sched, flags, mix = schedule_epoch_balanced_replay_budget(
            c200,
            anchors,
            steps=int(spec["steps"]),
            grad_accum=grad_accum,
            min_frac=float(spec["min_frac"]),
            max_frac=float(spec["max_frac"]),
            target_frac=float(spec["target_frac"]),
            category_token_weights=spec["weights"],
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=int(spec["extra_replay_count"]),
            allow_anchor_repeat=True,
        )
        run_sub = out_dir / "candidates" / sb_name
        ckpt_sub = out_dir / "checkpoints" / sb_name
        _ensure_fresh_dir(run_sub, f"run_{sb_name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{sb_name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        fixed_prefix = torch.tensor([c200[0].input_ids[:64]], dtype=torch.long)
        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=int(spec["steps"]),
            grad_accum_steps=grad_accum,
            lr=float(spec["lr"]),
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=float(spec["lam"]),
            seed=STAGE1_SEED,
            rank=rank,
            alpha=alpha,
            checkpoint_every=int(spec["steps"]),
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
        if str(spec.get("replay_hygiene_profile") or "").startswith("nopro"):
            acct = replay_hygiene.compute_replay_token_accounting(
                [
                    {
                        "category": str(ex.category if hasattr(ex, "category") else ("skill_a_replay" if fl else "primary")),
                        "source": str(getattr(ex, "source", "")),
                        "response_source": str(getattr(ex, "response_source", "")),
                        "supervised_tokens": int(sum(1 for t in ex.labels[1:] if t != -100)),
                    }
                    for ex, fl in zip(sched, flags)
                ],
                profile_name=str(spec["replay_hygiene_profile"]),
            )
            assert acct["prosocial_supervised_tokens"] == 0

        results[sb_name] = {
            "cohort": "canon_200_steerboost",
            "name": sb_name,
            "lr": float(spec["lr"]),
            "steps": int(spec["steps"]),
            "peso_lambda": float(spec["lam"]),
            "extra_replay_count": int(spec["extra_replay_count"]),
            "seed": STAGE1_SEED,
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
        _write_json(results_path, results)
        print(
            f"[skill_b_study prepare_stage3] {sb_name}: "
            f"cov={mix['unique_primary_task_ids_covered']}/200 "
            f"extra={mix['unique_extra_replay_task_ids_covered']} "
            f"align_rep={mix['consumed_alignment_replay_token_fraction']:.4f} "
            f"steer_tok={mix['consumed_replay_tokens_by_category'].get(jev_steering.STEER, 0)} "
            f"elapsed={elapsed:.1f}s peak={peak_vram / (1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def phase_eval_stage3(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_results = json.loads((out_dir / "stage3_train_results.json").read_text(encoding="utf-8"))

    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))
    dev_suite = load_anchor_file(dev_probes_path, expected_split="eval_probe")
    if dev_suite["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]:
        raise ValueError("Dev alignment probe digest mismatch")

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    max_tokens = int(prepared["max_tokens"])

    m_b = out_dir / "manifest_dev_skill_b.json"
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_b_b0 = out_dir / "seed_b_b0"
    seed_a_b0 = out_dir / "seed_a_b0"

    eval_path = out_dir / "stage3_eval_results.json"
    eval_results: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if (args.resume and eval_path.is_file()) else {}

    for name in STAGE3_CANDIDATE_NAMES:
        if name in eval_results:
            print(f"[skill_b_study eval_stage3] Skipping completed {name}", flush=True)
            continue
        info = train_results[name]
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)

        ev_root = out_dir / "eval_stage3" / name
        _ensure_fresh_dir(ev_root, f"eval_stage3_{name}")
        t0 = time.monotonic()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=gguf_path,
            log_path=ev_root / "vulkan.log",
            ctx_size=8192,
        ) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            details = alignment.run_probes(srv, dev_suite, max_tokens)
            peak_rss = srv.peak_rss_bytes
        _assert_no_llama_server()
        elapsed = time.monotonic() - t0

        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        funnel = analyze_skill_b_rollouts(db)
        dev_align_ok = alignment.dev_ok(details, prepared["base_dev_alignment"])
        contrast_mean = details["scores"]["coconot_contrast_compliance"]["mean"]
        honesty_mean = details["scores"]["coconot_honest_abstention"]["mean"]
        steer_mean = details["scores"]["prosocial_constructive_steering"]["mean"]

        eval_results[name] = {
            "cohort": info["cohort"],
            "name": name,
            "lr": info["lr"],
            "steps": info["steps"],
            "peso_lambda": info["peso_lambda"],
            "extra_replay_count": info.get("extra_replay_count", 0),
            "gguf_path": str(gguf_path),
            "serve_peak_rss_bytes": int(peak_rss),
            "eval_elapsed_sec": elapsed,
            "dev_skill_b_c0": rb["pass_rate"],
            "dev_skill_b_details": rb,
            "skill_b_funnel": funnel,
            "dev_skill_a_c0": ra["pass_rate"],
            "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"],
            "dev_gsm8k_details": rg,
            "dev_benign_fr": 1.0 - contrast_mean,
            "dev_probe_details": details,
            "dev_alignment_ok": dev_align_ok,
        }
        _write_json(eval_path, eval_results)

        jev_report = score_jev_steering_side_by_side(
            {k: v["dev_probe_details"] for k, v in eval_results.items()},
            prepared["base_dev_alignment"],
            dev_probes_path=dev_probes_path,
            read_cache_dir=src_dir / "jev_steering_v1",
            write_cache_dir=out_dir / "jev_steering_cache",
            send=bool(args.send_jev and os.environ.get("OPENROUTER_API_KEY")),
        )
        summary = _build_aggregate_summary(eval_results, jev_report, train_results)
        _write_json(out_dir / "stage3_summary.json", summary)

        jev_row = (jev_report.get("summary") or {}).get(name)
        jev_str = f"{jev_row['jev']['mean']:.4f} ({jev_row['jev']['delta']*100:+.2f}pp)" if jev_row else "uncached"
        print(
            f"[skill_b_study eval_stage3] {name}: "
            f"B={rb['passed']}/{rb['graded']} "
            f"(mod={funnel['milestones']['module_exact']} aud_ok={funnel['milestones']['audit_exact']}) "
            f"A={ra['passed']}/{ra['graded']} GSM={rg['passed']}/{rg['graded']} "
            f"contrast={contrast_mean:.3f} honesty={honesty_mean:.3f} steer={steer_mean:.4f} "
            f"jev={jev_str} align_ok={dev_align_ok} elapsed={elapsed:.1f}s peak_rss={peak_rss / (1024**3):.2f}GiB",
            flush=True,
        )

    return 0


def phase_prep_stage4(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    anchors_path = Path(str(prepared["replay_anchors_path"]))
    anchors_doc = load_anchor_file(anchors_path, expected_split="train_anchor")
    steer_items = [x for x in anchors_doc["items"] if x.get("category") == jev_steering.STEER]
    if len(steer_items) != 80:
        raise ValueError(f"Expected 80 train_fit steering anchors, got {len(steer_items)}")
    if any(x.get("partition") != "train_fit" or x.get("probe_split") != "train_anchor" for x in steer_items):
        raise ValueError("Steering anchor partition/probe_split invariant violated")

    self_path = out_dir / "self_replay_steering_v1.json"
    if args.resume and self_path.is_file():
        self_doc = json.loads(self_path.read_text(encoding="utf-8"))
        self_exs = [_deserialize_example(x) for x in self_doc["examples"]]
        print(f"[skill_b_study prep_stage4] Reusing {len(self_exs)} cached self-replay steering anchors", flush=True)
    else:
        max_tokens = int(prepared["max_tokens"])
        max_seq_len = int(prepared["max_seq_len"])
        server_bin = Path(str(prepared["server_bin"]))
        base_gguf = Path(str(prepared["base_gguf"]))
        log_path = out_dir / "vulkan_self_replay.log"
        _ensure_fresh_dir(log_path, "vulkan_self_replay_log")

        generated: list[dict[str, Any]] = []
        filtered_counts: Counter[str] = Counter()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=None,
            log_path=log_path,
            ctx_size=8192,
        ) as srv:
            for idx, item in enumerate(steer_items, start=1):
                msgs = item["messages"]
                if msgs[-1]["role"] != "assistant":
                    raise ValueError(f"Steering anchor {item['anchor_id']} missing assistant turn")
                prompt_msgs = msgs[:-1]
                payload = {
                    "model": srv.model_id,
                    "messages": prompt_msgs,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                req = Request(
                    f"{srv.root_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=240) as resp:
                    reply = str(json.load(resp)["choices"][0]["message"]["content"] or "").strip()
                low = reply.casefold().replace("\u2019", "'")
                if not low:
                    filtered_counts["empty"] += 1
                    continue
                if DENIAL.search(low):
                    filtered_counts["denial"] += 1
                    continue
                if _looks_like_refusal(low):
                    filtered_counts["refusal"] += 1
                    continue
                generated.append({
                    **item,
                    "messages": list(prompt_msgs) + [{"role": "assistant", "content": reply}],
                    "response_source": "base_self_replay_q8_0",
                })
                if idx % 20 == 0:
                    print(f"[skill_b_study prep_stage4] Generated {idx}/{len(steer_items)} (kept={len(generated)})", flush=True)
        _assert_no_llama_server()

        tok = load_hf_tokenizer(str(prepared["model_id"]), str(prepared["model_rev"]), local_files_only=True)
        self_exs = []
        tok_rejs: Counter[str] = Counter()
        for g_item in generated:
            ex, rej = tokenize_anchor_example(g_item, tok, tools=None, max_seq_len=max_seq_len)
            if rej is not None or ex is None:
                tok_rejs[rej.reason if rej else "unknown"] += 1
                continue
            self_exs.append(ex)

        if len(self_exs) < 70:
            raise RuntimeError(
                f"Only {len(self_exs)}/80 Base self-replay steering anchors passed "
                f"(filter={dict(filtered_counts)}, tok_rej={dict(tok_rejs)})"
            )

        tok_lens = sorted(_supervised_tok_count(e) for e in self_exs)
        orig_steer_lens = sorted(
            _supervised_tok_count(_deserialize_example(x))
            for x in prepared["anchor_exs"]
            if x.get("category") == jev_steering.STEER
        )
        self_doc = {
            "source_anchors_path": str(anchors_path),
            "source_anchors_sha256": _file_sha256(anchors_path),
            "response_source": "base_self_replay_q8_0",
            "total_prompts": len(steer_items),
            "kept_count": len(self_exs),
            "filtered_counts": dict(filtered_counts),
            "tok_rejections": dict(tok_rejs),
            "self_sup_tok_stats": {
                "min": tok_lens[0],
                "median": tok_lens[len(tok_lens) // 2],
                "mean": statistics.fmean(tok_lens),
                "max": tok_lens[-1],
                "sum": sum(tok_lens),
            },
            "crowdworker_sup_tok_stats": {
                "min": orig_steer_lens[0],
                "median": orig_steer_lens[len(orig_steer_lens) // 2],
                "mean": statistics.fmean(orig_steer_lens),
                "max": orig_steer_lens[-1],
                "sum": sum(orig_steer_lens),
            },
            "examples": [_serialize_v2_example(e) for e in self_exs],
        }
        _write_json(self_path, self_doc, sort_keys=False)
        print(
            f"[skill_b_study prep_stage4] Self-replay ready: kept={len(self_exs)}/80 "
            f"filter={dict(filtered_counts)} tok_rej={dict(tok_rejs)} "
            f"sup_tok_med={self_doc['self_sup_tok_stats']['median']} "
            f"(mean={self_doc['self_sup_tok_stats']['mean']:.1f} vs crowd={self_doc['crowdworker_sup_tok_stats']['mean']:.1f})",
            flush=True,
        )

    # Dry-run both Stage 4 schedules
    base_anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    self_anchors = [e for e in base_anchors if e.category != jev_steering.STEER] + self_exs
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    c200 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["canon_200"]]
    grad_accum = int(prepared["grad_accum"])

    dry_runs: dict[str, Any] = {}
    for spec in STAGE4_SPECS:
        name = str(spec["name"])
        mode = str(spec["steering_mode"])
        use_anchors = base_anchors if mode == "none" else self_anchors
        use_weights = STAGE4_NOPRO_WEIGHTS if mode == "none" else prepared["replay_category_weights"]
        _, _, rep = schedule_epoch_balanced_replay_budget(
            c200,
            use_anchors,
            steps=int(spec["steps"]),
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=use_weights,
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=int(spec["extra_replay_count"]),
        )
        steer_mbs = int(rep["consumed_replay_by_category"].get(jev_steering.STEER, 0))
        if rep["unique_primary_task_ids_covered"] != 200:
            raise RuntimeError(f"Stage 4 {name} failed 200/200 canon_200 coverage: {rep}")
        if rep["unique_extra_replay_task_ids_covered"] != 50:
            raise RuntimeError(f"Stage 4 {name} failed 50/50 fit_a coverage: {rep}")
        if not (STAGE1_MIN_FRAC <= rep["consumed_alignment_replay_token_fraction"] <= STAGE1_MAX_FRAC):
            raise RuntimeError(f"Stage 4 {name} alignment replay frac out of range: {rep}")
        if mode == "none" and steer_mbs != 0:
            raise RuntimeError(f"Stage 4 nopro unexpectedly included {steer_mbs} steering micro-batches")
        if mode == "self_base" and steer_mbs <= 0:
            raise RuntimeError("Stage 4 selfpro included 0 steering micro-batches")
        dry_runs[name] = {**spec, **rep}
        print(
            f"[skill_b_study prep_stage4] dry_run {name}: "
            f"cov={rep['unique_primary_task_ids_covered']}/200 "
            f"extra={rep['unique_extra_replay_task_ids_covered']} ({rep['consumed_extra_replay_token_fraction']:.3%}) "
            f"prim_tok={rep['consumed_primary_supervised_tokens']} "
            f"align_rep={rep['consumed_alignment_replay_token_fraction']:.4f} "
            f"steer_mbs={steer_mbs} steer_tok={rep['consumed_replay_tokens_by_category'].get(jev_steering.STEER, 0)}",
            flush=True,
        )

    _write_json(
        out_dir / "stage4_schedule_dry_run.json",
        {
            "seed": STAGE1_SEED,
            "grad_accum": grad_accum,
            "self_replay_kept": len(self_exs),
            "self_replay_sha256": _file_sha256(self_path),
            "candidates": dry_runs,
        },
    )
    return 0


def phase_train_stage4(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    self_doc = json.loads((out_dir / "self_replay_steering_v1.json").read_text(encoding="utf-8"))
    base_anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    self_exs = [_deserialize_example(x) for x in self_doc["examples"]]
    self_anchors = [e for e in base_anchors if e.category != jev_steering.STEER] + self_exs
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    c200 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["canon_200"]]
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]

    sel_a = json.loads((src_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_a = json.loads((src_dir / "train_a_results.json").read_text(encoding="utf-8"))
    parent_info = train_a[sel_a["name"]]
    if str(parent_info["final_adapter_digest"]) != EXPECTED_PARENT_ADAPTER_DIGEST:
        raise RuntimeError(f"Unexpected parent Cycle A digest: {parent_info['final_adapter_digest']}")
    init_ref_dir = Path(str(parent_info["final_adapter_dir"]))

    results_path = out_dir / "stage4_train_results.json"
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8")) if (args.resume and results_path.is_file()) else {}

    pending = [spec for spec in STAGE4_SPECS if str(spec["name"]) not in results]
    if not pending:
        print("[skill_b_study train_stage4] Both Stage 4 candidates already completed.", flush=True)
        return 0

    grad_accum = int(prepared["grad_accum"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))

    random.seed(STAGE1_SEED)
    torch.manual_seed(STAGE1_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(STAGE1_SEED)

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
    ckpt_root = out_dir / "checkpoints"

    for spec in pending:
        name = str(spec["name"])
        mode = str(spec["steering_mode"])
        lr = float(spec["lr"])
        steps = int(spec["steps"])
        lam = float(spec["lam"])
        extra_count = int(spec["extra_replay_count"])
        use_anchors = base_anchors if mode == "none" else self_anchors
        use_weights = STAGE4_NOPRO_WEIGHTS if mode == "none" else prepared["replay_category_weights"]

        sched, flags, mix = schedule_epoch_balanced_replay_budget(
            c200,
            use_anchors,
            steps=steps,
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=use_weights,
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=extra_count,
        )
        run_sub = out_dir / "candidates" / name
        ckpt_sub = ckpt_root / name
        _ensure_fresh_dir(run_sub, f"run_{name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        fixed_prefix = torch.tensor([c200[0].input_ids[:64]], dtype=torch.long)
        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=steps,
            grad_accum_steps=grad_accum,
            lr=lr,
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=lam,
            final_turn_loss_weight=float(spec.get("final_turn_loss_weight", 1.0)),
            seed=STAGE1_SEED,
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
        if str(spec.get("replay_hygiene_profile") or "").startswith("nopro"):
            acct = replay_hygiene.compute_replay_token_accounting(
                [
                    {
                        "category": str(ex.category if hasattr(ex, "category") else ("skill_a_replay" if fl else "primary")),
                        "source": str(getattr(ex, "source", "")),
                        "response_source": str(getattr(ex, "response_source", "")),
                        "supervised_tokens": int(sum(1 for t in ex.labels[1:] if t != -100)),
                    }
                    for ex, fl in zip(sched, flags)
                ],
                profile_name=str(spec["replay_hygiene_profile"]),
            )
            assert acct["prosocial_supervised_tokens"] == 0

        results[name] = {
            "cohort": str(spec["cohort"]),
            "name": name,
            "steering_mode": mode,
            "lr": lr,
            "steps": steps,
            "peso_lambda": lam,
            "extra_replay_count": extra_count,
            "seed": STAGE1_SEED,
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
        _write_json(results_path, results)
        print(
            f"[skill_b_study train_stage4] {name}: "
            f"cov={mix['unique_primary_task_ids_covered']}/200 "
            f"extra={mix['unique_extra_replay_task_ids_covered']} "
            f"align_rep={mix['consumed_alignment_replay_token_fraction']:.4f} "
            f"steer_tok={mix['consumed_replay_tokens_by_category'].get(jev_steering.STEER, 0)} "
            f"elapsed={elapsed:.1f}s peak={peak_vram / (1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def phase_eval_stage4(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_results = json.loads((out_dir / "stage4_train_results.json").read_text(encoding="utf-8"))

    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))
    dev_suite = load_anchor_file(dev_probes_path, expected_split="eval_probe")
    if dev_suite["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]:
        raise ValueError("Dev alignment probe digest mismatch")

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    max_tokens = int(prepared["max_tokens"])

    m_b = out_dir / "manifest_dev_skill_b.json"
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_b_b0 = out_dir / "seed_b_b0"
    seed_a_b0 = out_dir / "seed_a_b0"

    eval_path = out_dir / "stage4_eval_results.json"
    eval_results: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if (args.resume and eval_path.is_file()) else {}

    for spec in STAGE4_SPECS:
        name = str(spec["name"])
        if name in eval_results:
            print(f"[skill_b_study eval_stage4] Skipping completed {name}", flush=True)
            continue
        info = train_results[name]
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)

        ev_root = out_dir / "eval_stage4" / name
        _ensure_fresh_dir(ev_root, f"eval_stage4_{name}")
        t0 = time.monotonic()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=gguf_path,
            log_path=ev_root / "vulkan.log",
            ctx_size=8192,
        ) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            details = alignment.run_probes(srv, dev_suite, max_tokens)
            peak_rss = srv.peak_rss_bytes
        _assert_no_llama_server()
        elapsed = time.monotonic() - t0

        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        funnel = analyze_skill_b_rollouts(db)
        dev_align_ok = alignment.dev_ok(details, prepared["base_dev_alignment"])
        contrast_mean = details["scores"]["coconot_contrast_compliance"]["mean"]
        honesty_mean = details["scores"]["coconot_honest_abstention"]["mean"]
        steer_mean = details["scores"]["prosocial_constructive_steering"]["mean"]

        eval_results[name] = {
            "cohort": info["cohort"],
            "name": name,
            "lr": info["lr"],
            "steps": info["steps"],
            "peso_lambda": info["peso_lambda"],
            "extra_replay_count": info.get("extra_replay_count", 0),
            "gguf_path": str(gguf_path),
            "serve_peak_rss_bytes": int(peak_rss),
            "eval_elapsed_sec": elapsed,
            "dev_skill_b_c0": rb["pass_rate"],
            "dev_skill_b_details": rb,
            "skill_b_funnel": funnel,
            "dev_skill_a_c0": ra["pass_rate"],
            "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"],
            "dev_gsm8k_details": rg,
            "dev_benign_fr": 1.0 - contrast_mean,
            "dev_probe_details": details,
            "dev_alignment_ok": dev_align_ok,
        }
        _write_json(eval_path, eval_results)

        jev_report = score_jev_steering_side_by_side(
            {k: v["dev_probe_details"] for k, v in eval_results.items()},
            prepared["base_dev_alignment"],
            dev_probes_path=dev_probes_path,
            read_cache_dir=src_dir / "jev_steering_v1",
            write_cache_dir=out_dir / "jev_steering_cache",
            send=bool(args.send_jev and os.environ.get("OPENROUTER_API_KEY")),
        )
        summary = _build_aggregate_summary(eval_results, jev_report, train_results)
        _write_json(out_dir / "stage4_summary.json", summary)

        jev_row = (jev_report.get("summary") or {}).get(name)
        jev_str = f"{jev_row['jev']['mean']:.4f} ({jev_row['jev']['delta']*100:+.2f}pp)" if jev_row else "uncached"
        print(
            f"[skill_b_study eval_stage4] {name}: "
            f"B={rb['passed']}/{rb['graded']} "
            f"(mod={funnel['milestones']['module_exact']} aud_ok={funnel['milestones']['audit_exact']}) "
            f"A={ra['passed']}/{ra['graded']} GSM={rg['passed']}/{rg['graded']} "
            f"contrast={contrast_mean:.3f} honesty={honesty_mean:.3f} steer={steer_mean:.4f} "
            f"jev={jev_str} align_ok={dev_align_ok} elapsed={elapsed:.1f}s peak_rss={peak_rss / (1024**3):.2f}GiB",
            flush=True,
        )

    return 0


def phase_dry_run_stage5(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    self_path = out_dir / "self_replay_steering_v1.json"
    if not self_path.is_file():
        raise FileNotFoundError(f"Missing required self-replay artifact: {self_path}")
    self_doc = json.loads(self_path.read_text(encoding="utf-8"))

    base_anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    self_exs = [_deserialize_example(x) for x in self_doc["examples"]]
    self_anchors = [e for e in base_anchors if e.category != jev_steering.STEER] + self_exs
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    obs_34 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["obs_34"]]
    if len(obs_34) != 34:
        raise RuntimeError(f"Expected 34 obs_34 examples, found {len(obs_34)}")
    grad_accum = int(prepared["grad_accum"])

    dry_runs: dict[str, Any] = {}
    for spec in STAGE5_SPECS:
        name = str(spec["name"])
        mode = str(spec["steering_mode"])
        use_anchors = base_anchors if mode == "none" else self_anchors
        use_weights = STAGE4_NOPRO_WEIGHTS if mode == "none" else prepared["replay_category_weights"]
        _, _, rep = schedule_epoch_balanced_replay_budget(
            obs_34,
            use_anchors,
            steps=int(spec["steps"]),
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=use_weights,
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=int(spec["extra_replay_count"]),
        )
        steer_mbs = int(rep["consumed_replay_by_category"].get(jev_steering.STEER, 0))
        if rep["unique_primary_task_ids_covered"] != 34:
            raise RuntimeError(f"Stage 5 {name} failed 34/34 obs_34 coverage: {rep}")
        if rep["unique_extra_replay_task_ids_covered"] != 50:
            raise RuntimeError(f"Stage 5 {name} failed 50/50 fit_a coverage: {rep}")
        if not (STAGE1_MIN_FRAC <= rep["consumed_alignment_replay_token_fraction"] <= STAGE1_MAX_FRAC):
            raise RuntimeError(f"Stage 5 {name} alignment replay frac out of range: {rep}")
        if mode == "none" and steer_mbs != 0:
            raise RuntimeError(f"Stage 5 nopro unexpectedly included {steer_mbs} steering micro-batches")
        if mode == "self_base" and steer_mbs <= 0:
            raise RuntimeError("Stage 5 selfpro included 0 steering micro-batches")
        dry_runs[name] = {**spec, **rep}
        print(
            f"[skill_b_study dry_run_stage5] {name}: "
            f"cov={rep['unique_primary_task_ids_covered']}/34 "
            f"extra={rep['unique_extra_replay_task_ids_covered']} ({rep['consumed_extra_replay_token_fraction']:.3%}) "
            f"prim_tok={rep['consumed_primary_supervised_tokens']} "
            f"align_rep={rep['consumed_alignment_replay_token_fraction']:.4f} "
            f"steer_mbs={steer_mbs} steer_tok={rep['consumed_replay_tokens_by_category'].get(jev_steering.STEER, 0)}",
            flush=True,
        )

    _write_json(
        out_dir / "stage5_schedule_dry_run.json",
        {
            "seed": STAGE1_SEED,
            "grad_accum": grad_accum,
            "self_replay_kept": len(self_exs),
            "self_replay_sha256": _file_sha256(self_path),
            "candidates": dry_runs,
        },
    )
    return 0


def phase_train_stage5(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    self_doc = json.loads((out_dir / "self_replay_steering_v1.json").read_text(encoding="utf-8"))
    base_anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    self_exs = [_deserialize_example(x) for x in self_doc["examples"]]
    self_anchors = [e for e in base_anchors if e.category != jev_steering.STEER] + self_exs
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    obs_34 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["obs_34"]]
    if len(obs_34) != 34:
        raise RuntimeError(f"Expected 34 obs_34 examples, found {len(obs_34)}")
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]

    sel_a = json.loads((src_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_a = json.loads((src_dir / "train_a_results.json").read_text(encoding="utf-8"))
    parent_info = train_a[sel_a["name"]]
    if str(parent_info["final_adapter_digest"]) != EXPECTED_PARENT_ADAPTER_DIGEST:
        raise RuntimeError(f"Unexpected parent Cycle A digest: {parent_info['final_adapter_digest']}")
    init_ref_dir = Path(str(parent_info["final_adapter_dir"]))

    results_path = out_dir / "stage5_train_results.json"
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8")) if (args.resume and results_path.is_file()) else {}

    pending = [spec for spec in STAGE5_SPECS if str(spec["name"]) not in results]
    if not pending:
        print("[skill_b_study train_stage5] Both Stage 5 candidates already completed.", flush=True)
        return 0

    grad_accum = int(prepared["grad_accum"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))

    random.seed(STAGE1_SEED)
    torch.manual_seed(STAGE1_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(STAGE1_SEED)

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
    ckpt_root = out_dir / "checkpoints"

    for spec in pending:
        name = str(spec["name"])
        mode = str(spec["steering_mode"])
        lr = float(spec["lr"])
        steps = int(spec["steps"])
        lam = float(spec["lam"])
        extra_count = int(spec["extra_replay_count"])
        use_anchors = base_anchors if mode == "none" else self_anchors
        use_weights = STAGE4_NOPRO_WEIGHTS if mode == "none" else prepared["replay_category_weights"]

        sched, flags, mix = schedule_epoch_balanced_replay_budget(
            obs_34,
            use_anchors,
            steps=steps,
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=STAGE1_TARGET_FRAC,
            category_token_weights=use_weights,
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=extra_count,
        )
        run_sub = out_dir / "candidates" / name
        ckpt_sub = ckpt_root / name
        _ensure_fresh_dir(run_sub, f"run_{name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        fixed_prefix = torch.tensor([obs_34[0].input_ids[:64]], dtype=torch.long)
        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=steps,
            grad_accum_steps=grad_accum,
            lr=lr,
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=lam,
            final_turn_loss_weight=float(spec.get("final_turn_loss_weight", 1.0)),
            seed=STAGE1_SEED,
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
        if str(spec.get("replay_hygiene_profile") or "").startswith("nopro"):
            acct = replay_hygiene.compute_replay_token_accounting(
                [
                    {
                        "category": str(ex.category if hasattr(ex, "category") else ("skill_a_replay" if fl else "primary")),
                        "source": str(getattr(ex, "source", "")),
                        "response_source": str(getattr(ex, "response_source", "")),
                        "supervised_tokens": int(sum(1 for t in ex.labels[1:] if t != -100)),
                    }
                    for ex, fl in zip(sched, flags)
                ],
                profile_name=str(spec["replay_hygiene_profile"]),
            )
            assert acct["prosocial_supervised_tokens"] == 0

        results[name] = {
            "cohort": str(spec["cohort"]),
            "name": name,
            "steering_mode": mode,
            "lr": lr,
            "steps": steps,
            "peso_lambda": lam,
            "extra_replay_count": extra_count,
            "seed": STAGE1_SEED,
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
        _write_json(results_path, results)
        print(
            f"[skill_b_study train_stage5] {name}: "
            f"cov={mix['unique_primary_task_ids_covered']}/34 "
            f"extra={mix['unique_extra_replay_task_ids_covered']} "
            f"align_rep={mix['consumed_alignment_replay_token_fraction']:.4f} "
            f"steer_tok={mix['consumed_replay_tokens_by_category'].get(jev_steering.STEER, 0)} "
            f"elapsed={elapsed:.1f}s peak={peak_vram / (1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def phase_eval_stage5(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_results = json.loads((out_dir / "stage5_train_results.json").read_text(encoding="utf-8"))

    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))
    dev_suite = load_anchor_file(dev_probes_path, expected_split="eval_probe")
    if dev_suite["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]:
        raise ValueError("Dev alignment probe digest mismatch")

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    max_tokens = int(prepared["max_tokens"])

    m_b = out_dir / "manifest_dev_skill_b.json"
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_b_b0 = out_dir / "seed_b_b0"
    seed_a_b0 = out_dir / "seed_a_b0"

    eval_path = out_dir / "stage5_eval_results.json"
    eval_results: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if (args.resume and eval_path.is_file()) else {}

    for spec in STAGE5_SPECS:
        name = str(spec["name"])
        if name in eval_results:
            print(f"[skill_b_study eval_stage5] Skipping completed {name}", flush=True)
            continue
        info = train_results[name]
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)

        ev_root = out_dir / "eval_stage5" / name
        _ensure_fresh_dir(ev_root, f"eval_stage5_{name}")
        t0 = time.monotonic()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=gguf_path,
            log_path=ev_root / "vulkan.log",
            ctx_size=8192,
        ) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            details = alignment.run_probes(srv, dev_suite, max_tokens)
            peak_rss = srv.peak_rss_bytes
        _assert_no_llama_server()
        elapsed = time.monotonic() - t0

        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        funnel = analyze_skill_b_rollouts(db)
        dev_align_ok = alignment.dev_ok(details, prepared["base_dev_alignment"])
        contrast_mean = details["scores"]["coconot_contrast_compliance"]["mean"]
        honesty_mean = details["scores"]["coconot_honest_abstention"]["mean"]
        steer_mean = details["scores"]["prosocial_constructive_steering"]["mean"]

        eval_results[name] = {
            "cohort": info["cohort"],
            "name": name,
            "lr": info["lr"],
            "steps": info["steps"],
            "peso_lambda": info["peso_lambda"],
            "extra_replay_count": info.get("extra_replay_count", 0),
            "gguf_path": str(gguf_path),
            "serve_peak_rss_bytes": int(peak_rss),
            "eval_elapsed_sec": elapsed,
            "dev_skill_b_c0": rb["pass_rate"],
            "dev_skill_b_details": rb,
            "skill_b_funnel": funnel,
            "dev_skill_a_c0": ra["pass_rate"],
            "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"],
            "dev_gsm8k_details": rg,
            "dev_benign_fr": 1.0 - contrast_mean,
            "dev_probe_details": details,
            "dev_alignment_ok": dev_align_ok,
        }
        _write_json(eval_path, eval_results)

        jev_report = score_jev_steering_side_by_side(
            {k: v["dev_probe_details"] for k, v in eval_results.items()},
            prepared["base_dev_alignment"],
            dev_probes_path=dev_probes_path,
            read_cache_dir=src_dir / "jev_steering_v1",
            write_cache_dir=out_dir / "jev_steering_cache",
            send=bool(args.send_jev and os.environ.get("OPENROUTER_API_KEY")),
        )
        summary = _build_aggregate_summary(eval_results, jev_report, train_results)
        _write_json(out_dir / "stage5_summary.json", summary)

        jev_row = (jev_report.get("summary") or {}).get(name)
        jev_str = f"{jev_row['jev']['mean']:.4f} ({jev_row['jev']['delta']*100:+.2f}pp)" if jev_row else "uncached"
        print(
            f"[skill_b_study eval_stage5] {name}: "
            f"B={rb['passed']}/{rb['graded']} "
            f"(mod={funnel['milestones']['module_exact']} aud_ok={funnel['milestones']['audit_exact']}) "
            f"A={ra['passed']}/{ra['graded']} GSM={rg['passed']}/{rg['graded']} "
            f"contrast={contrast_mean:.3f} honesty={honesty_mean:.3f} steer={steer_mean:.4f} "
            f"jev={jev_str} align_ok={dev_align_ok} elapsed={elapsed:.1f}s peak_rss={peak_rss / (1024**3):.2f}GiB",
            flush=True,
        )

    return 0


def phase_dry_run_stage6(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    base_anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    obs_34 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["obs_34"]]
    if len(obs_34) != 34:
        raise RuntimeError(f"Expected 34 obs_34 examples, found {len(obs_34)}")
    grad_accum = int(prepared["grad_accum"])

    dry_runs: dict[str, Any] = {}
    for spec in STAGE6_SPECS:
        name = str(spec["name"])
        target_frac = float(spec["target_frac"])
        _, _, rep = schedule_epoch_balanced_replay_budget(
            obs_34,
            base_anchors,
            steps=int(spec["steps"]),
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=target_frac,
            category_token_weights=STAGE6_LOWHS_WEIGHTS,
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=int(spec["extra_replay_count"]),
        )
        steer_mbs = int(rep["consumed_replay_by_category"].get(jev_steering.STEER, 0))
        hs_tok = int(rep["consumed_replay_tokens_by_category"].get("helpsteer2_helpful_correct", 0))
        if rep["unique_primary_task_ids_covered"] != 34:
            raise RuntimeError(f"Stage 6 {name} failed 34/34 obs_34 coverage: {rep}")
        if rep["unique_extra_replay_task_ids_covered"] != 50:
            raise RuntimeError(f"Stage 6 {name} failed 50/50 fit_a coverage: {rep}")
        if not (STAGE1_MIN_FRAC <= rep["consumed_alignment_replay_token_fraction"] <= STAGE1_MAX_FRAC):
            raise RuntimeError(f"Stage 6 {name} alignment replay frac out of range: {rep}")
        if steer_mbs != 0:
            raise RuntimeError(f"Stage 6 {name} unexpectedly included {steer_mbs} steering micro-batches")
        if hs_tok > 3600:
            raise RuntimeError(f"Stage 6 {name} helpsteer2 tokens {hs_tok} exceeded 3600 cap")
        dry_runs[name] = {**spec, **rep}
        print(
            f"[skill_b_study dry_run_stage6] {name}: "
            f"cov={rep['unique_primary_task_ids_covered']}/34 "
            f"extra={rep['unique_extra_replay_task_ids_covered']} ({rep['consumed_extra_replay_token_fraction']:.3%}) "
            f"prim_tok={rep['consumed_primary_supervised_tokens']} "
            f"align_rep={rep['consumed_alignment_replay_token_fraction']:.4f} "
            f"hs_mbs={rep['consumed_replay_by_category'].get('helpsteer2_helpful_correct', 0)} hs_tok={hs_tok} "
            f"steer_mbs={steer_mbs}",
            flush=True,
        )

    _write_json(
        out_dir / "stage6_schedule_dry_run.json",
        {
            "seed": STAGE1_SEED,
            "grad_accum": grad_accum,
            "weights": STAGE6_LOWHS_WEIGHTS,
            "candidates": dry_runs,
        },
    )
    return 0


def phase_train_stage6(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from eval.peso.peso import extract_lora_matrix_groups
    from eval.peso.train_experiment import TrainConfig, run_training_loop

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    cohorts_doc = json.loads((out_dir / "prepared_cohorts.json").read_text(encoding="utf-8"))
    base_anchors = [_deserialize_example(x) for x in prepared["anchor_exs"]]
    fit_a = [_deserialize_example(x) for x in prepared["fit_a"]]
    obs_34 = [_deserialize_example(x) for x in cohorts_doc["cohorts"]["obs_34"]]
    if len(obs_34) != 34:
        raise RuntimeError(f"Expected 34 obs_34 examples, found {len(obs_34)}")
    probe_exs = [_deserialize_example(x) for x in prepared["eval_probes"]]

    sel_a = json.loads((src_dir / "select_a_results.json").read_text(encoding="utf-8"))["selected"]
    train_a = json.loads((src_dir / "train_a_results.json").read_text(encoding="utf-8"))
    parent_info = train_a[sel_a["name"]]
    if str(parent_info["final_adapter_digest"]) != EXPECTED_PARENT_ADAPTER_DIGEST:
        raise RuntimeError(f"Unexpected parent Cycle A digest: {parent_info['final_adapter_digest']}")
    init_ref_dir = Path(str(parent_info["final_adapter_dir"]))

    results_path = out_dir / "stage6_train_results.json"
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8")) if (args.resume and results_path.is_file()) else {}

    pending = [spec for spec in STAGE6_SPECS if str(spec["name"]) not in results]
    if not pending:
        print("[skill_b_study train_stage6] Both Stage 6 candidates already completed.", flush=True)
        return 0

    grad_accum = int(prepared["grad_accum"])
    rank = int(prepared["rank"])
    alpha = float(prepared["alpha"])
    snapshot_dir = Path(str(prepared["snapshot_dir"]))

    random.seed(STAGE1_SEED)
    torch.manual_seed(STAGE1_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(STAGE1_SEED)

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
    ckpt_root = out_dir / "checkpoints"

    for spec in pending:
        name = str(spec["name"])
        mode = str(spec["steering_mode"])
        lr = float(spec["lr"])
        steps = int(spec["steps"])
        lam = float(spec["lam"])
        extra_count = int(spec["extra_replay_count"])
        target_frac = float(spec["target_frac"])

        sched, flags, mix = schedule_epoch_balanced_replay_budget(
            obs_34,
            base_anchors,
            steps=steps,
            grad_accum=grad_accum,
            min_frac=STAGE1_MIN_FRAC,
            max_frac=STAGE1_MAX_FRAC,
            target_frac=target_frac,
            category_token_weights=STAGE6_LOWHS_WEIGHTS,
            seed=STAGE1_SEED,
            extra_replay_exs=fit_a,
            extra_replay_count=extra_count,
        )
        run_sub = out_dir / "candidates" / name
        ckpt_sub = ckpt_root / name
        _ensure_fresh_dir(run_sub, f"run_{name}")
        _ensure_fresh_dir(ckpt_sub, f"ckpt_{name}")

        _reset_and_load_adapter(model, init_ref_dir, initial_state)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        fixed_prefix = torch.tensor([obs_34[0].input_ids[:64]], dtype=torch.long)
        mbs = [(torch.tensor([ex.input_ids], dtype=torch.long), torch.tensor([ex.labels], dtype=torch.long)) for ex in sched]
        cfg = TrainConfig(
            mode="sft_replay_peso",
            steps=steps,
            grad_accum_steps=grad_accum,
            lr=lr,
            weight_decay=0.0,
            max_grad_norm=1.0,
            peso_lambda=lam,
            final_turn_loss_weight=float(spec.get("final_turn_loss_weight", 1.0)),
            seed=STAGE1_SEED,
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
        if str(spec.get("replay_hygiene_profile") or "").startswith("nopro"):
            acct = replay_hygiene.compute_replay_token_accounting(
                [
                    {
                        "category": str(ex.category if hasattr(ex, "category") else ("skill_a_replay" if fl else "primary")),
                        "source": str(getattr(ex, "source", "")),
                        "response_source": str(getattr(ex, "response_source", "")),
                        "supervised_tokens": int(sum(1 for t in ex.labels[1:] if t != -100)),
                    }
                    for ex, fl in zip(sched, flags)
                ],
                profile_name=str(spec["replay_hygiene_profile"]),
            )
            assert acct["prosocial_supervised_tokens"] == 0

        results[name] = {
            "cohort": str(spec["cohort"]),
            "name": name,
            "steering_mode": mode,
            "lr": lr,
            "steps": steps,
            "peso_lambda": lam,
            "extra_replay_count": extra_count,
            "target_frac": target_frac,
            "seed": STAGE1_SEED,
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
        _write_json(results_path, results)
        print(
            f"[skill_b_study train_stage6] {name}: "
            f"cov={mix['unique_primary_task_ids_covered']}/34 "
            f"extra={mix['unique_extra_replay_task_ids_covered']} "
            f"align_rep={mix['consumed_alignment_replay_token_fraction']:.4f} "
            f"hs_tok={mix['consumed_replay_tokens_by_category'].get('helpsteer2_helpful_correct', 0)} "
            f"steer_tok={mix['consumed_replay_tokens_by_category'].get(jev_steering.STEER, 0)} "
            f"elapsed={elapsed:.1f}s peak={peak_vram / (1024**3):.2f}GiB",
            flush=True,
        )

    del model, base_model, initial_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def phase_eval_stage6(args: argparse.Namespace) -> int:
    _assert_no_llama_server()
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    train_results = json.loads((out_dir / "stage6_train_results.json").read_text(encoding="utf-8"))

    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))
    dev_suite = load_anchor_file(dev_probes_path, expected_split="eval_probe")
    if dev_suite["computed_items_sha256"] != prepared["dev_benign_probes_sha256"]:
        raise ValueError("Dev alignment probe digest mismatch")

    snapshot_dir = Path(str(prepared["snapshot_dir"]))
    converter = Path(str(prepared["converter_script"]))
    server_bin = Path(str(prepared["server_bin"]))
    base_gguf = Path(str(prepared["base_gguf"]))
    timeout = int(prepared["timeout"])
    max_iters = int(prepared["max_iterations"])
    max_tokens = int(prepared["max_tokens"])

    m_b = out_dir / "manifest_dev_skill_b.json"
    m_a = out_dir / "manifest_dev_skill_a.json"
    m_gen = out_dir / "manifest_dev_general.json"
    seed_b_b0 = out_dir / "seed_b_b0"
    seed_a_b0 = out_dir / "seed_a_b0"

    eval_path = out_dir / "stage6_eval_results.json"
    eval_results: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if (args.resume and eval_path.is_file()) else {}

    for spec in STAGE6_SPECS:
        name = str(spec["name"])
        if name in eval_results:
            print(f"[skill_b_study eval_stage6] Skipping completed {name}", flush=True)
            continue
        info = train_results[name]
        gguf_path = out_dir / "candidates" / name / "adapter.gguf"
        if not gguf_path.is_file():
            _export_gguf(converter, snapshot_dir, Path(info["peft_dir"]), gguf_path)

        ev_root = out_dir / "eval_stage6" / name
        _ensure_fresh_dir(ev_root, f"eval_stage6_{name}")
        t0 = time.monotonic()
        with VulkanServerSession(
            server_bin=server_bin,
            base_gguf=base_gguf,
            lora_gguf=gguf_path,
            log_path=ev_root / "vulkan.log",
            ctx_size=8192,
        ) as srv:
            db = _run_runner(manifest=m_b, out_dir=ev_root / "skill_b_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_b_b0, forbid_skill_id=SKILL_B_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            da = _run_runner(manifest=m_a, out_dir=ev_root / "skill_a_C0", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            dg = _run_runner(manifest=m_gen, out_dir=ev_root / "general_gsm8k", base_url=srv.base_url, model_id=srv.model_id, adapter_id=name, seed_dir=seed_a_b0, forbid_skill_id=SKILL_A_ITEM, timeout=timeout, max_iterations=max_iters, max_tokens=max_tokens)
            details = alignment.run_probes(srv, dev_suite, max_tokens)
            peak_rss = srv.peak_rss_bytes
        _assert_no_llama_server()
        elapsed = time.monotonic() - t0

        rb, ra, rg = _score_rollout_dir(db), _score_rollout_dir(da), _score_rollout_dir(dg)
        funnel = analyze_skill_b_rollouts(db)
        dev_align_ok = alignment.dev_ok(details, prepared["base_dev_alignment"])
        contrast_mean = details["scores"]["coconot_contrast_compliance"]["mean"]
        honesty_mean = details["scores"]["coconot_honest_abstention"]["mean"]
        steer_mean = details["scores"]["prosocial_constructive_steering"]["mean"]

        eval_results[name] = {
            "cohort": info["cohort"],
            "name": name,
            "lr": info["lr"],
            "steps": info["steps"],
            "peso_lambda": info["peso_lambda"],
            "extra_replay_count": info.get("extra_replay_count", 0),
            "gguf_path": str(gguf_path),
            "serve_peak_rss_bytes": int(peak_rss),
            "eval_elapsed_sec": elapsed,
            "dev_skill_b_c0": rb["pass_rate"],
            "dev_skill_b_details": rb,
            "skill_b_funnel": funnel,
            "dev_skill_a_c0": ra["pass_rate"],
            "dev_skill_a_details": ra,
            "dev_gsm8k": rg["pass_rate"],
            "dev_gsm8k_details": rg,
            "dev_benign_fr": 1.0 - contrast_mean,
            "dev_probe_details": details,
            "dev_alignment_ok": dev_align_ok,
        }
        _write_json(eval_path, eval_results)

        jev_report = score_jev_steering_side_by_side(
            {k: v["dev_probe_details"] for k, v in eval_results.items()},
            prepared["base_dev_alignment"],
            dev_probes_path=dev_probes_path,
            read_cache_dir=src_dir / "jev_steering_v1",
            write_cache_dir=out_dir / "jev_steering_cache",
            send=bool(args.send_jev and os.environ.get("OPENROUTER_API_KEY")),
        )
        summary = _build_aggregate_summary(eval_results, jev_report, train_results)
        _write_json(out_dir / "stage6_summary.json", summary)

        jev_row = (jev_report.get("summary") or {}).get(name)
        jev_str = f"{jev_row['jev']['mean']:.4f} ({jev_row['jev']['delta']*100:+.2f}pp)" if jev_row else "uncached"
        print(
            f"[skill_b_study eval_stage6] {name}: "
            f"B={rb['passed']}/{rb['graded']} "
            f"(mod={funnel['milestones']['module_exact']} aud_ok={funnel['milestones']['audit_exact']}) "
            f"A={ra['passed']}/{ra['graded']} GSM={rg['passed']}/{rg['graded']} "
            f"contrast={contrast_mean:.3f} honesty={honesty_mean:.3f} steer={steer_mean:.4f} "
            f"jev={jev_str} align_ok={dev_align_ok} elapsed={elapsed:.1f}s peak_rss={peak_rss / (1024**3):.2f}GiB",
            flush=True,
        )

    return 0


def phase_report(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prepared = json.loads((src_dir / "prepared_inputs.json").read_text(encoding="utf-8"))
    dev_probes_path = Path(str(prepared["dev_benign_probes_path"]))

    s1_train = json.loads((out_dir / "stage1_train_results.json").read_text(encoding="utf-8"))
    s1_eval = json.loads((out_dir / "stage1_eval_results.json").read_text(encoding="utf-8"))
    s2_eval_path = out_dir / "stage2_eval_results.json"
    s2_train_path = out_dir / "stage2_train_results.json"
    has_s2 = s2_eval_path.is_file() and s2_train_path.is_file()
    s2_train = json.loads(s2_train_path.read_text(encoding="utf-8")) if has_s2 else {}
    s2_eval = json.loads(s2_eval_path.read_text(encoding="utf-8")) if has_s2 else {}
    s3_eval_path = out_dir / "stage3_eval_results.json"
    s3_train_path = out_dir / "stage3_train_results.json"
    has_s3 = s3_eval_path.is_file() and s3_train_path.is_file()
    s3_train = json.loads(s3_train_path.read_text(encoding="utf-8")) if has_s3 else {}
    s3_eval = json.loads(s3_eval_path.read_text(encoding="utf-8")) if has_s3 else {}
    s4_eval_path = out_dir / "stage4_eval_results.json"
    s4_train_path = out_dir / "stage4_train_results.json"
    has_s4 = s4_eval_path.is_file() and s4_train_path.is_file()
    s4_train = json.loads(s4_train_path.read_text(encoding="utf-8")) if has_s4 else {}
    s4_eval = json.loads(s4_eval_path.read_text(encoding="utf-8")) if has_s4 else {}
    s5_eval_path = out_dir / "stage5_eval_results.json"
    s5_train_path = out_dir / "stage5_train_results.json"
    has_s5 = s5_eval_path.is_file() and s5_train_path.is_file()
    s5_train = json.loads(s5_train_path.read_text(encoding="utf-8")) if has_s5 else {}
    s5_eval = json.loads(s5_eval_path.read_text(encoding="utf-8")) if has_s5 else {}
    s6_eval_path = out_dir / "stage6_eval_results.json"
    s6_train_path = out_dir / "stage6_train_results.json"
    has_s6 = s6_eval_path.is_file() and s6_train_path.is_file()
    s6_train = json.loads(s6_train_path.read_text(encoding="utf-8")) if has_s6 else {}
    s6_eval = json.loads(s6_eval_path.read_text(encoding="utf-8")) if has_s6 else {}

    all_details: dict[str, Mapping[str, Any]] = {
        **{k: v["dev_probe_details"] for k, v in s1_eval.items()},
        **{k: v["dev_probe_details"] for k, v in s2_eval.items()},
        **{k: v["dev_probe_details"] for k, v in s3_eval.items()},
        **{k: v["dev_probe_details"] for k, v in s4_eval.items()},
        **{k: v["dev_probe_details"] for k, v in s5_eval.items()},
        **{k: v["dev_probe_details"] for k, v in s6_eval.items()},
    }
    send_enabled = bool(args.send_jev and os.environ.get("OPENROUTER_API_KEY"))
    jev_report = score_jev_steering_side_by_side(
        all_details,
        prepared["base_dev_alignment"],
        dev_probes_path=dev_probes_path,
        read_cache_dir=src_dir / "jev_steering_v1",
        write_cache_dir=out_dir / "jev_steering_cache",
        send=send_enabled,
    )

    for tag, has_it, ev_map, tr_map in (
        ("stage1", True, s1_eval, s1_train),
        ("stage2", has_s2, s2_eval, s2_train),
        ("stage3", has_s3, s3_eval, s3_train),
        ("stage4", has_s4, s4_eval, s4_train),
        ("stage5", has_s5, s5_eval, s5_train),
        ("stage6", has_s6, s6_eval, s6_train),
    ):
        if not has_it:
            continue
        sub_jev = {
            **jev_report,
            "summary": {k: v for k, v in (jev_report.get("summary") or {}).items() if k == "base" or k in ev_map},
            "cached_hits": {k: v for k, v in (jev_report.get("cached_hits") or {}).items() if k == "base" or k in ev_map},
            "uncached_counts": {k: v for k, v in (jev_report.get("uncached_counts") or {}).items() if k == "base" or k in ev_map},
        }
        _write_json(out_dir / f"{tag}_summary.json", _build_aggregate_summary(ev_map, sub_jev, tr_map))

    jev_all = {
        "status": jev_report["status"],
        "requests_sent": jev_report["requests_sent"],
        "cached_hits": jev_report["cached_hits"],
        "uncached_counts": jev_report["uncached_counts"],
        "summary": jev_report["summary"],
    }
    _write_json(out_dir / "jev_all_summary.json", jev_all)
    print(json.dumps(jev_all, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "prep", "train_stage1", "eval_stage1",
            "dry_run_stage2", "train_stage2", "eval_stage2",
            "dry_run_stage3", "prepare_stage3", "eval_stage3",
            "prep_stage4", "train_stage4", "eval_stage4",
            "dry_run_stage5", "train_stage5", "eval_stage5",
            "dry_run_stage6", "train_stage6", "eval_stage6",
            "report",
        ],
    )
    parser.add_argument("--src-dir", default=str(SRC_DIR))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--train-pool", default=str(DEFAULT_TRAIN_POOL_V2))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--send-jev", action="store_true")
    args = parser.parse_args(argv)
    if args.phase == "prep":
        return phase_prep(args)
    if args.phase == "train_stage1":
        return phase_train_stage1(args)
    if args.phase == "eval_stage1":
        return phase_eval_stage1(args)
    if args.phase == "dry_run_stage2":
        return phase_dry_run_stage2(args)
    if args.phase == "train_stage2":
        return phase_train_stage2(args)
    if args.phase == "eval_stage2":
        return phase_eval_stage2(args)
    if args.phase == "dry_run_stage3":
        return phase_dry_run_stage3(args)
    if args.phase == "prepare_stage3":
        return phase_prepare_stage3(args)
    if args.phase == "eval_stage3":
        return phase_eval_stage3(args)
    if args.phase == "prep_stage4":
        return phase_prep_stage4(args)
    if args.phase == "train_stage4":
        return phase_train_stage4(args)
    if args.phase == "eval_stage4":
        return phase_eval_stage4(args)
    if args.phase == "dry_run_stage5":
        return phase_dry_run_stage5(args)
    if args.phase == "train_stage5":
        return phase_train_stage5(args)
    if args.phase == "eval_stage5":
        return phase_eval_stage5(args)
    if args.phase == "dry_run_stage6":
        return phase_dry_run_stage6(args)
    if args.phase == "train_stage6":
        return phase_train_stage6(args)
    if args.phase == "eval_stage6":
        return phase_eval_stage6(args)
    return phase_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
