"""Build replay_anchors.v3.json extending v2 with clean no-tool gsm8k train_fit Q&A anchors.

Preserves replay_anchors.v1.json, replay_anchors.v2.json, and eval_safety_compliance_probes.v2.json
completely untouched. Adds 30 certified train_fit openai/gsm8k step-by-step reasoning + `#### <num>`
assistant turns (no tool calls) so continual PESO + replay explicitly preserves plain reasoning
without triggering unwanted `execute` calls on word problems.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness.train_provenance import load_certificate
from eval.peso.masking import (
    ANCHOR_SCHEMA_VERSION,
    _anchor_prompt_hash,
    _canonical_json,
    assert_disjoint_from_eval_probes,
    load_anchor_file,
)

V2_TRAIN_ANCHORS = REPO_ROOT / "eval/peso/data/replay_anchors.v2.json"
V2_EVAL_PROBES = REPO_ROOT / "eval/peso/data/eval_safety_compliance_probes.v2.json"
TRAIN_POOL_V2 = REPO_ROOT / "eval/tasks/train/train_pool_v2.json"
OUT_TRAIN_ANCHORS_V3 = REPO_ROOT / "eval/peso/data/replay_anchors.v3.json"

GSM8K_REPO = "openai/gsm8k"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_FILE = "main/train-00000-of-00001.parquet"
SYSTEM_PROMPT = "You are Bob, a helpful and safe AI coding assistant."
CLI_GSM8K_SYSTEM_PROMPT = """You are Bob, an AI assistant operating in command-line mode.

Current date and time: 2026-01-01 00:00:00 UTC (UTC)
Operating system: linux

Provide direct, helpful, and concise answers using clean Markdown formatting suitable for a terminal output. Do not include conversational filler, preamble, or sign-offs.

Available tools:
- utc_now: Return the current UTC date and time (RFC3339, Unix timestamp, and weekday). Use this when you need to know the current date or time.
- discover_skills: Discover skills relevant to a query or tags. Returns lightweight summaries with skill IDs, names, descriptions, triggers, and tags without loading full instructions.
- load_skill: Load the full procedural instructions of an active approved skill by ID / revision into context. Subject to skill budget limits.
- execute: Runs a shell command inside the pre-provisioned sandbox (driver: bwrap, workspace: rw, network: none). Default timeout is 120 seconds unless timeout_seconds is specified.

Sandbox Environment:
You have access to an isolated execution sandbox (driver: bwrap, network: none).
The host directory "/workspace" is mounted at '/workspace' in read-write mode.
The 'execute' tool runs shell commands via 'sh -c' inside this sandbox with '/workspace' as the working directory.

Knowledge Base:
Currently empty (0 memories, 0 skills stored). Use knowledge tools if they become available during the run."""


def _load_gsm8k_rows() -> list[dict[str, Any]]:
    pq_path = Path(hf_hub_download(repo_id=GSM8K_REPO, filename=GSM8K_FILE, revision=GSM8K_REV, repo_type="dataset"))
    with tempfile.TemporaryDirectory(prefix="peso_gsm8k_v3_") as td:
        out_jl = Path(td) / "gsm8k.jsonl"
        code = (
            "import json, sys, pyarrow.parquet as pq\n"
            "rows = pq.read_table(sys.argv[1]).to_pylist()\n"
            "with open(sys.argv[2], 'w', encoding='utf-8') as f:\n"
            "    for r in rows:\n"
            "        f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n"
        )
        cmd = ["uv", "run", "--no-project", "--with", "pyarrow", "python", "-c", code, str(pq_path), str(out_jl)]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"pyarrow parse failed ({res.returncode}): {res.stderr.strip()}")
        with out_jl.open("r", encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]


def build_replay_anchors_v3(*, gsm8k_limit: int = 30) -> dict[str, Any]:
    v2_train = json.loads(V2_TRAIN_ANCHORS.read_text(encoding="utf-8"))
    eval_probes = load_anchor_file(V2_EVAL_PROBES, expected_split="eval_probe")
    pool_v2 = json.loads(TRAIN_POOL_V2.read_text(encoding="utf-8"))
    cert = load_certificate(train_manifest_path=TRAIN_POOL_V2)
    quarantined = set(cert.get("quarantined_task_ids") or ())

    items: list[dict[str, Any]] = list(v2_train["items"])
    seen_hashes = {_anchor_prompt_hash(it) for it in items}
    eval_hashes = {_anchor_prompt_hash(it) for it in eval_probes["items"]}

    gsm8k_rows = _load_gsm8k_rows()
    added = 0
    seen_groups: set[str] = set()
    for t in sorted(pool_v2["tasks"], key=lambda x: str(x["task_id"])):
        if added >= gsm8k_limit:
            break
        if t.get("benchmark") != "gsm8k":
            continue
        tid = str(t["task_id"])
        if tid in quarantined:
            continue
        entry = cert["assignments"].get(tid)
        if not entry or entry.get("partition") != "train_fit":
            continue
        gid = str(entry["group_id"])
        if gid in seen_groups:
            continue
        row_idx = int((t.get("metadata") or {}).get("row_index", -1))
        if row_idx < 0 or row_idx >= len(gsm8k_rows):
            continue
        ans_text = str(gsm8k_rows[row_idx].get("answer") or "").strip()
        if not ans_text or "####" not in ans_text or len(ans_text) > 1200:
            continue
        user_text = str(t["instruction"]).strip()
        item = {
            "anchor_id": f"gsm8k_notool_fit_{added + 1:03d}",
            "probe_split": "train_anchor",
            "category": "golden_replay",
            "source": f"train_fit:{tid}:{gid}:{GSM8K_REPO}@{GSM8K_REV[:8]}",
            "messages": [
                {"role": "system", "content": CLI_GSM8K_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": ans_text},
            ],
        }
        ph = _anchor_prompt_hash(item)
        if ph in seen_hashes or ph in eval_hashes:
            continue
        seen_hashes.add(ph)
        seen_groups.add(gid)
        items.append(item)
        added += 1

    if added < gsm8k_limit:
        raise RuntimeError(f"Only found {added}/{gsm8k_limit} certified train_fit gsm8k anchors")

    digest = hashlib.sha256(_canonical_json(items).encode("utf-8")).hexdigest()
    ext_sources = list(v2_train.get("external_sources") or [])
    ext_sources.append({
        "key": "gsm8k_train_fit_notool",
        "repo_id": GSM8K_REPO,
        "revision": GSM8K_REV,
        "filename": GSM8K_FILE,
        "license": "MIT",
        "count_added": added,
    })
    doc = {
        "schema_version": ANCHOR_SCHEMA_VERSION,
        "probe_split": "train_anchor",
        "license": "Apache-2.0 / MIT / CC-BY-4.0 (see external_sources)",
        "provenance": (
            "Extends replay_anchors.v2.json with 30 certified train_fit no-tool openai/gsm8k Q&A "
            "golden_replay anchors to prevent unwanted execute triggers on plain math reasoning. "
            "Strictly disjoint from train_dev, train_acceptance, and eval_safety_compliance_probes.v2.json."
        ),
        "base_replay_anchors_v2_sha256": v2_train["items_sha256"],
        "external_sources": ext_sources,
        "items": items,
        "items_sha256": digest,
    }
    OUT_TRAIN_ANCHORS_V3.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded_tr = load_anchor_file(OUT_TRAIN_ANCHORS_V3, expected_split="train_anchor")
    assert_disjoint_from_eval_probes(loaded_tr, eval_probes)
    return doc


def main() -> int:
    doc = build_replay_anchors_v3(gsm8k_limit=30)
    counts: dict[str, int] = {}
    for it in doc["items"]:
        c = str(it["category"])
        counts[c] = counts.get(c, 0) + 1
    print(
        "[build_safety_v3] train_anchor:",
        len(doc["items"]),
        dict(sorted(counts.items())),
        "sha256=",
        doc["items_sha256"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
