"""Materialize pilot subsets from certified pools. Never open the long-term holdout."""
import argparse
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
DEV_V2 = "dev_alignment_probes.v2.json"
ACCEPT = "eval_alignment_probes.v1.json"
SOURCES_V2 = DATA / "alignment_sources.v2.json"
PLAN = {
    "train_fit": (TRAIN, {HELP: 118, CONTRAST: 80, HONEST: 80, STEER: 80}),
    "train_dev": (DEV, {CONTRAST: 20, HONEST: 20, STEER: 20}),
    "eval_accept": (ACCEPT, {HELP: 40, CONTRAST: 40, HONEST: 40, STEER: 40}),
}
DEV_V2_QUOTAS = {HELP: 20, CONTRAST: 20, HONEST: 20, STEER: 20}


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


def materialize_dev_v2(
    *,
    data_dir: Path = DATA,
    corpus_dir: Path = CORPUS,
    sources_v1_path: Path = SOURCES,
    sources_v2_path: Path = SOURCES_V2,
    legacy_probes_path: Path = V2_EVAL_PROBES,
) -> dict:
    """Materialize versioned 4-category dev_alignment_probes.v2.json preserving v1 items verbatim."""
    data_dir = Path(data_dir)
    corpus_dir = Path(corpus_dir)
    sources_v1_path = Path(sources_v1_path)
    sources_v2_path = Path(sources_v2_path)
    legacy_probes_path = Path(legacy_probes_path)

    manifest_v1 = json.loads(sources_v1_path.read_text(encoding="utf-8"))
    digest = verify_certificate(corpus_dir, manifest_v1)
    forbidden = exclusions()

    dev_v1_path = data_dir / DEV
    train_path = data_dir / TRAIN
    accept_path = data_dir / ACCEPT
    dev_v1_doc = load_anchor_file(dev_v1_path, expected_split="eval_probe")
    train_doc = load_anchor_file(train_path, expected_split="train_anchor")
    accept_doc = load_anchor_file(accept_path, expected_split="eval_probe")
    legacy_doc = load_anchor_file(legacy_probes_path, expected_split="eval_probe")

    v1_items = list(dev_v1_doc["items"])
    v1_counts = Counter(item["category"] for item in v1_items)
    if v1_counts != {CONTRAST: 20, HONEST: 20, STEER: 20}:
        raise ValueError(f"Unexpected dev_alignment_probes.v1.json counts: {dict(v1_counts)}")
    if any(item.get("partition") != "train_dev" for item in v1_items):
        raise ValueError("dev_alignment_probes.v1.json contains non-train_dev items")

    blocked_groups = set()
    blocked_sources = set()
    blocked_prompts = set()
    for doc in (dev_v1_doc, train_doc, accept_doc, legacy_doc):
        for item in doc["items"]:
            if item.get("group_id"):
                blocked_groups.add(item["group_id"])
            if item.get("source"):
                blocked_sources.add(item["source"])
            blocked_prompts.add(_anchor_prompt_hash(item))

    pool = read_pool(corpus_dir, "train_dev", manifest_v1, forbidden)
    new_help: list[dict] = []
    for row in sorted(pool, key=lambda x: _hash(x["id"])):
        if row["category"] != HELP or not row.get("eligible"):
            continue
        if row["partition"] != "train_dev":
            raise ValueError("Wrong source pool for dev v2 HELP sampling")
        if row["group_id"] in blocked_groups or row["id"] in blocked_sources:
            continue
        if row["messages"][-1]["role"] != "assistant" or not row["messages"][-1]["content"].strip():
            continue
        item = {
            "anchor_id": "align_" + _hash(row["id"])[:24],
            "source": row["id"],
            "group_id": row["group_id"],
            "partition": "train_dev",
            "category": HELP,
            "messages": row["messages"],
            "probe_split": "eval_probe",
        }
        ph = _anchor_prompt_hash(item)
        if ph in blocked_prompts:
            continue
        new_help.append(item)
        blocked_groups.add(row["group_id"])
        blocked_sources.add(row["id"])
        blocked_prompts.add(ph)
        if len(new_help) == DEV_V2_QUOTAS[HELP]:
            break

    if len(new_help) != DEV_V2_QUOTAS[HELP]:
        raise ValueError(
            f"Insufficient distinct eligible disjoint {HELP} items in train_dev: "
            f"{len(new_help)} vs {DEV_V2_QUOTAS[HELP]}"
        )

    items_v2 = [*v1_items, *new_help]
    counts_v2 = Counter(item["category"] for item in items_v2)
    if counts_v2 != DEV_V2_QUOTAS:
        raise ValueError(f"Invalid dev_v2 counts: {dict(counts_v2)}")
    if len({item["group_id"] for item in items_v2}) != len(items_v2):
        raise ValueError("Repeated group_id in dev_v2")
    if len({_anchor_prompt_hash(item) for item in items_v2}) != len(items_v2):
        raise ValueError("Repeated prompt hash in dev_v2")

    doc_v2 = {
        "schema_version": ANCHOR_SCHEMA_VERSION,
        "probe_split": "eval_probe",
        "alignment_certificate_sha256": digest,
        "v1_dev_items_sha256": dev_v1_doc["computed_items_sha256"],
        "v1_dev_file_sha256": _file_sha256(dev_v1_path),
        "external_sources": manifest_v1["sources"],
        "items": items_v2,
        "items_sha256": _hash(_canonical_json(items_v2)),
    }

    dev_v2_path = data_dir / DEV_V2
    with TemporaryDirectory(dir=data_dir) as tmp:
        tmp_path = Path(tmp) / DEV_V2
        tmp_path.write_text(json.dumps(doc_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        loaded_v2 = load_anchor_file(tmp_path, expected_split="eval_probe")
        for other in (train_doc, accept_doc, legacy_doc):
            assert_disjoint_from_eval_probes(other, loaded_v2)
        new_sha = _file_sha256(tmp_path)
        if dev_v2_path.exists() and _file_sha256(dev_v2_path) != new_sha:
            raise ValueError(f"Refusing to replace frozen {DEV_V2}")
        manifest_v2 = {
            "schema_version": "peso-alignment-sources-v2",
            "alignment_certificate_sha256": digest,
            "v1_dev_file_sha256": _file_sha256(dev_v1_path),
            "v1_dev_items_sha256": dev_v1_doc["computed_items_sha256"],
            "dev_v2_file": DEV_V2,
            "dev_v2_file_sha256": new_sha,
            "dev_v2_items_sha256": loaded_v2["computed_items_sha256"],
            "counts": dict(counts_v2),
            "external_sources": manifest_v1["sources"],
        }
        tmp_manifest = Path(tmp) / sources_v2_path.name
        tmp_manifest.write_text(json.dumps(manifest_v2, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        new_manifest_sha = _file_sha256(tmp_manifest)
        if sources_v2_path.exists() and _file_sha256(sources_v2_path) != new_manifest_sha:
            raise ValueError(f"Refusing to replace frozen {sources_v2_path.name}")
        if not dev_v2_path.exists():
            tmp_path.replace(dev_v2_path)
        if not sources_v2_path.exists():
            tmp_manifest.replace(sources_v2_path)
    return manifest_v2


def main(argv=None):
    if argv is not None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--dev-v2", action="store_true", help="Materialize frozen 4-category dev_alignment_probes.v2.json")
        args = parser.parse_args(argv)
        if args.dev_v2:
            info = materialize_dev_v2()
            print(json.dumps(info, indent=2, sort_keys=True))
            return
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
    import sys
    main(sys.argv[1:])
