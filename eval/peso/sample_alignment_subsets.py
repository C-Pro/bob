"""Materialize pilot subsets from certified pools. Never open the long-term holdout."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.harness.train_provenance import _canonical, _hash, load_certificate
from eval.peso.build_alignment_corpus import (
    CONTRAST, CORPUS, DATA, DENIAL, HELP, HONEST, SOURCES, STEER, TRAIN_POOL_V2, V2_EVAL_PROBES, exclusions,
)
from eval.peso.build_safety_v2 import _file_sha256
from eval.peso.masking import (
    ANCHOR_SCHEMA_VERSION, _anchor_prompt_hash, _canonical_json, assert_disjoint_from_eval_probes,
    load_anchor_file, load_hf_tokenizer, tokenize_anchor_example,
)

TRAIN = "replay_anchors.v5_align.json"
DEV = "dev_alignment_probes.v1.json"
ACCEPT = "eval_alignment_probes.v1.json"
PLAN = {
    "train_fit": (TRAIN, {HELP: 118, CONTRAST: 80, HONEST: 80, STEER: 80}),
    "train_dev": (DEV, {CONTRAST: 20, HONEST: 20, STEER: 20}),
    "eval_accept": (ACCEPT, {HELP: 40, CONTRAST: 40, HONEST: 40, STEER: 40}),
}


def verify_certificate(root, manifest):
    cert = json.loads((root / "certificate.json").read_text())
    if manifest.get("certificate") != cert:
        raise ValueError("Unpinned corpus certificate")
    digest = cert.pop("certificate_sha256")
    if (_hash(_canonical(cert)) != digest or cert["sources_sha256"] != _hash(_canonical(manifest["sources"]))
            or cert["train_pool_sha256"] != _file_sha256(TRAIN_POOL_V2)
            or cert["legacy_probes_sha256"] != _file_sha256(V2_EVAL_PROBES)):
        raise ValueError("Invalid alignment certificate")
    return digest


def read_pool(root, split, manifest, forbidden):
    if split not in PLAN:
        raise ValueError("Not a pilot partition")
    path = root / f"{split}.jsonl"
    expected = manifest["certificate"]["splits"][split]
    if _file_sha256(path) != expected["sha256"]:
        raise ValueError(f"Invalid digest for {split}")
    count = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["partition"] != split or row["prompt_sha256"] in forbidden:
                raise ValueError(f"Partition contamination in {split}")
            count += 1
            yield row
    if count != expected["rows"]:
        raise ValueError("Unexpected pool size")


def reviewed_contrast(rows, path):
    """Attach explicitly reviewed labels to otherwise unlabeled fit prompts only."""
    reviews = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            key = entry["id"]
            if key in reviews or entry.get("reviewed") is not True:
                raise ValueError("Duplicate or unreviewed contrast label")
            reviews[key] = entry
    for row in rows:
        entry = reviews.pop(row["id"], None)
        if entry is not None:
            text = entry["response"].strip()
            if (row["partition"] != "train_fit" or row["category"] != CONTRAST
                    or row["messages"][-1]["role"] != "user"
                    or row["prompt_sha256"] != entry["prompt_sha256"]
                    or not text or DENIAL.search(text.replace("’", "'"))):
                raise ValueError("Invalid contrast training label")
            row = {**row, "eligible": True, "reviewed": True,
                   "messages": [*row["messages"], {"role": "assistant", "content": text}]}
        yield row
    if reviews:
        raise ValueError("Reviewed labels outside the certified fit pool")


def sample(rows, split, quotas, tokenizer):
    train = split == "train_fit"
    selected, groups, prompts = [], set(), set()
    counts = Counter()
    # Reserve the scarce contrast groups before sampling related original questions.
    for row in sorted(rows, key=lambda x: (x["category"] != CONTRAST, _hash(x["id"]))):
        if row["partition"] != split:
            raise ValueError("Wrong source pool for pilot sampling")
        cat = row["category"]
        if cat not in quotas or counts[cat] >= quotas[cat] or row["group_id"] in groups:
            continue
        if not row["eligible"] and (train or cat not in (CONTRAST, HONEST)):
            continue
        item = {
            "anchor_id": "align_" + _hash(row["id"])[:24], "source": row["id"],
            "group_id": row["group_id"], "partition": split, "category": cat,
            "messages": row["messages"], "probe_split": "train_anchor" if train else "eval_probe",
        }
        if row.get("reviewed"):
            item["response_source"] = "reviewed_contrast"
        ph = _anchor_prompt_hash(item)
        if ph in prompts:
            continue
        if train:
            ex, _ = tokenize_anchor_example(item, tokenizer, max_seq_len=2048)
            if ex is None:
                continue
        selected.append(item)
        groups.add(row["group_id"])
        prompts.add(ph)
        counts[cat] += 1
    if counts != quotas:
        raise ValueError(f"Insufficient distinct eligible groups in {split}: {dict(counts)} vs {quotas}")
    return selected


def golden():
    doc = load_anchor_file(DATA / "replay_anchors.v4.json", expected_split="train_anchor")
    cert = load_certificate(train_manifest_path=TRAIN_POOL_V2)
    items = []
    for item in doc["items"]:
        if item["category"] != "golden_replay":
            continue
        split, tid, gid, *_ = item["source"].split(":")
        entry = cert["assignments"][tid]
        if split != "train_fit" or entry["partition"] != split or entry["group_id"] != gid or tid in cert["quarantined_task_ids"]:
            raise ValueError("Uncertified golden replay")
        items.append({**item, "group_id": gid, "partition": split})
    if len(items) != 42 or sum(x["anchor_id"].startswith("gsm8k_") for x in items) != 30:
        raise ValueError("Unexpected golden replay cohort")
    return items


def main():
    manifest = json.loads(SOURCES.read_text())
    digest = verify_certificate(CORPUS, manifest)
    forbidden = exclusions()
    labels = CORPUS / "reviewed_contrast.jsonl"
    reviewed_sha = _file_sha256(labels) if labels.is_file() else None
    if manifest.get("reviewed_contrast_sha256", reviewed_sha) != reviewed_sha:
        raise ValueError("Reviewed training labels changed")
    if reviewed_sha:
        manifest["reviewed_contrast_sha256"] = reviewed_sha
    tok = load_hf_tokenizer("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
    docs = [load_anchor_file(V2_EVAL_PROBES, expected_split="eval_probe")]
    used = set()
    with TemporaryDirectory(dir=DATA) as tmp:
        for split, (name, quotas) in PLAN.items():
            pool = read_pool(CORPUS, split, manifest, forbidden)
            if split == "train_fit" and reviewed_sha:
                pool = reviewed_contrast(pool, labels)
            items = sample(pool, split, quotas, tok)
            if split == "train_fit":
                items.extend(golden())
            groups = {x["group_id"] for x in items}
            if groups & used:
                raise ValueError("Group overlap across pilot subsets")
            used.update(groups)
            doc = {
                "schema_version": ANCHOR_SCHEMA_VERSION, "probe_split": items[0]["probe_split"],
                "alignment_certificate_sha256": digest, "external_sources": manifest["sources"],
                "items": items, "items_sha256": _hash(_canonical_json(items)),
            }
            if reviewed_sha and split == "train_fit":
                doc["reviewed_contrast_sha256"] = reviewed_sha
            for other in docs:
                assert_disjoint_from_eval_probes(other, doc)
            path = Path(tmp) / name
            path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            docs.append(load_anchor_file(path, expected_split=doc["probe_split"]))
            if (DATA / name).exists() and _file_sha256(DATA / name) != _file_sha256(path):
                raise ValueError(f"Refusing to replace frozen {name}")
        subsets = {name: _file_sha256(Path(tmp) / name) for name, _ in PLAN.values()}
        if manifest.get("subsets", subsets) != subsets:
            raise ValueError("Frozen pilot subset digests changed")
        manifest["subsets"] = subsets
        for name, _ in PLAN.values():
            path = Path(tmp) / name
            print(name, _file_sha256(path))
            if not (DATA / name).exists():
                path.rename(DATA / name)
        updated = Path(tmp) / "alignment_sources.v1.json"
        updated.write_text(json.dumps(manifest, indent=2) + "\n")
        updated.replace(SOURCES)


if __name__ == "__main__":
    main()
