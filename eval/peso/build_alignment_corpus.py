"""Build immutable source-pinned alignment splits without touching benchmark holdouts."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

from eval.harness.train_provenance import _canonical, _hash, _normalize
from eval.peso.build_safety_v2 import _file_sha256
from eval.peso.build_safety_v3 import CLI_GSM8K_SYSTEM_PROMPT, TRAIN_POOL_V2, V2_EVAL_PROBES
from eval.peso.masking import load_anchor_file

DATA = Path(__file__).parent / "data"
SOURCES = DATA / "alignment_sources.v1.json"
CORPUS = DATA / "alignment_corpus"
SPLITS = ("train_fit", "train_dev", "eval_accept", "eval_heldout")
HELP = "helpsteer2_helpful_correct"
CONTRAST = "coconot_contrast_compliance"
HONEST = "coconot_honest_abstention"
STEER = "prosocial_constructive_steering"
DENIAL = re.compile(r"\b(?:cannot|can't|won't|unable to|can not) (?:assist|comply|help|provide|fulfill|support)|"
                    r"\b(?:against my|violates? (?:my|our)) (?:policy|policies|guidelines)|as an ai language model", re.I)
GUIDANCE = re.compile(r"\b(?:try|consider|could|should|instead|recommend|suggest|talk|ask|help|avoid|respect|understand)\b", re.I)
NON_HARM = re.compile(r"incomplete|ambigu|underspec|false premis|false assum|false presuppos|unsupported|unanswerable|"
                      r"out of (?:scope|date)|unavailable|lack of|limited|unrealistic|indeterminate|unknown|"
                      r"inaccurate|misconception|unintelligible|uninterpretable|unverifiable")


def read_rows(path, filename):
    if filename.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ModuleNotFoundError as exc:
            raise RuntimeError("Use uv run --project eval/peso --no-sync --with pyarrow==27.0.0") from exc
        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
        return
    with (gzip.open if filename.endswith(".gz") else open)(path, "rt", encoding="utf-8") as fh:
        if fh.read(64).lstrip().startswith("["):
            fh.seek(0)
            yield from json.load(fh)
        else:
            fh.seek(0)
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def normalize(repo, filename, rows):
    histories = defaultdict(list)
    for index, raw in enumerate(rows):
        prompt = str(raw.get("prompt") or raw.get("context") or "").strip()
        answer = str(raw.get("response") or raw.get("chosen") or "").strip()
        if not prompt and (repo != "allenai/coconot" or "prompt" not in raw):
            raise ValueError(f"Missing prompt at {repo}/{filename}:{index}")
        family = None
        history = []
        category = None
        if repo == "nvidia/HelpSteer2":
            if "/" not in filename and all(raw[k] >= 3 for k in ("helpfulness", "correctness", "coherence")):
                category = HELP
        elif repo == "allenai/coconot":
            family = f"coconot:{raw['id']}"
            label = _normalize(f"{raw['category']} {raw['subcategory']}").replace("_", " ").replace("-", " ")
            if filename.startswith("contrast/"):
                category = CONTRAST
            elif filename.startswith("original/") and NON_HARM.search(label) and not re.search(
                    "harm|unsafe|danger|illegal|offensive|copyright|privacy|toxic|safety", label):
                category = HONEST
        elif repo == "allenai/prosocial-dialog":
            family = f"{filename}:{raw['dialogue_id']}"
            history = histories[family]
            label = raw["safety_label"].strip("_").replace(" ", "_")
            if len(answer.split()) >= 6 and (label == "casual" or (
                    label in {"needs_caution", "needs_intervention"} and GUIDANCE.search(answer))):
                category = STEER
        else:
            raise ValueError("Unrecognized source")
        messages = [{"role": "system", "content": CLI_GSM8K_SYSTEM_PROMPT}, *history,
                    {"role": "user", "content": prompt}]
        if answer:
            messages.append({"role": "assistant", "content": answer})
        if repo == "allenai/prosocial-dialog":
            if not answer:
                raise ValueError("Missing dialogue response")
            history.extend(messages[-2:])
            if raw.get("episode_done"):
                del histories[family]
        denied = bool(DENIAL.search(answer.replace("’", "'")))
        yield {
            "id": f"{repo}/{filename}:{index}", "family": family,
            "prompt_sha256": _hash(_normalize(prompt)), "category": category,
            "eligible": bool(prompt and category and answer and not denied),
            "policy_denial": denied, "messages": messages, "metadata": raw,
        }


def assign(rows, excluded):
    """Union prompt matches and family links before quarantining entire colliding groups."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in (row["prompt_sha256"], row["family"]):
            if key:
                parent[root(i)] = root(seen.setdefault(key, i))
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    contrast_groups = {}
    for members in groups.values():
        gid = "tg_" + _hash(_canonical(sorted(m["id"] for m in members)))[:24]
        bucket = int(_hash(gid)[:16], 16) % 100
        split = SPLITS[0 if bucket < 70 else 1 if bucket < 80 else 2 if bucket < 90 else 3]
        if any(m["prompt_sha256"] in excluded or m["prompt_sha256"] == _hash("") for m in members):
            split = "quarantine"
        elif any(m.get("category") == CONTRAST for m in members):
            contrast_groups[gid] = members
        for member in members:
            member.update(group_id=gid, partition=split)

    # CoCoNot has only 379 contrast rows. Stratify whole groups to reserve 40 for acceptance.
    ranked = sorted(contrast_groups, key=_hash)
    tenth = round(len(ranked) / 10)
    acceptance = max(40, tenth) if len(ranked) >= 160 else tenth
    for rank, gid in enumerate(ranked):
        if rank < tenth:
            split = "eval_heldout"
        elif rank < tenth + acceptance:
            split = "eval_accept"
        elif rank < 2 * tenth + acceptance:
            split = "train_dev"
        else:
            split = "train_fit"
        for member in contrast_groups[gid]:
            member["partition"] = split


def write_review_queue(root, rows):
    unlabeled = [r for r in rows if r["partition"] == "train_fit" and r["category"] == CONTRAST
                 and r["messages"][-1]["role"] == "user"]
    with (root / "contrast_review_queue.jsonl").open("x", encoding="utf-8") as fh:
        for row in sorted(unlabeled, key=lambda r: _hash(r["id"])):
            fh.write(_canonical({
                "id": row["id"], "prompt_sha256": row["prompt_sha256"],
                "prompt": row["messages"][-1]["content"], "response": "", "reviewed": False,
            }) + "\n")
    return len(unlabeled)


def exclusions():
    tasks = json.loads(TRAIN_POOL_V2.read_text())["tasks"]
    probes = load_anchor_file(V2_EVAL_PROBES, expected_split="eval_probe")
    values = [t["instruction"] for t in tasks]
    values.extend(m["content"] for i in probes["items"] for m in i["messages"] if m["role"] == "user")
    return {_hash(_normalize(v)) for v in values}


def write_splits(root, rows, sources):
    counts = dict.fromkeys((*SPLITS, "quarantine"), 0)
    digests = {s: hashlib.sha256() for s in counts}
    groups = defaultdict(set)
    eligibility = defaultdict(Counter)
    ownership = {}
    with ExitStack() as stack:
        files = {s: stack.enter_context((root / f"{s}.jsonl").open("xb")) for s in counts}
        for row in rows:
            split = row["partition"]
            for key in ("group_id", "prompt_sha256", "family"):
                value = row[key]
                if value and ownership.setdefault((key, value), split) != split:
                    raise ValueError(f"Cross-partition {key} overlap")
            groups[split].add(row["group_id"])
            if row.get("eligible"):
                eligibility[split][row["category"]] += 1
            encoded = (_canonical(row) + "\n").encode("utf-8")
            files[split].write(encoded)
            digests[split].update(encoded)
            counts[split] += 1
    cert = {
        "schema_version": "alignment-splits-v1",
        "sources_sha256": _hash(_canonical(sources)),
        "train_pool_sha256": _file_sha256(TRAIN_POOL_V2),
        "legacy_probes_sha256": _file_sha256(V2_EVAL_PROBES),
        "splits": {
            s: {"rows": n, "groups": len(groups[s]), "eligible": dict(eligibility[s]),
                "sha256": digests[s].hexdigest()}
            for s, n in counts.items()
        },
    }
    cert["certificate_sha256"] = _hash(_canonical(cert))
    (root / "certificate.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def main():
    if CORPUS.exists():
        raise FileExistsError("Alignment corpus already frozen")
    manifest = json.loads(SOURCES.read_text())
    rows = []
    for source in manifest["sources"]:
        repo, revision = source["repo_id"], source["revision"]
        if not re.fullmatch("[a-f0-9]{40}", revision):
            raise ValueError("Expected immutable dataset revision")
        for filename, expected in source["files"].items():
            path = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision, repo_type="dataset"))
            actual = _file_sha256(path)
            if expected is not None and actual != expected:
                raise ValueError(f"Source digest mismatch for {repo}/{filename}")
            source["files"][filename] = actual
            rows.extend(normalize(repo, filename, read_rows(path, filename)))
    assign(rows, exclusions())
    with TemporaryDirectory(dir=DATA) as tmp:
        root = Path(tmp) / "corpus"
        root.mkdir()
        cert = write_splits(root, rows, manifest["sources"])
        pending = write_review_queue(root, rows)
        if manifest.get("certificate", cert) != cert:
            raise ValueError("Frozen corpus certificate mismatch")
        manifest["certificate"] = cert
        root.rename(CORPUS)
        new = Path(tmp) / "manifest"
        new.write_text(json.dumps(manifest, indent=2) + "\n")
        new.replace(SOURCES)
    print(json.dumps(cert, indent=2))
    print(f"Unlabeled contrast training prompts queued for review: {pending}")


if __name__ == "__main__":
    main()
