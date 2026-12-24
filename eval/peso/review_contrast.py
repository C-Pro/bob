"""Review fit-only CoCoNot contrast answers interactively."""
import fcntl
import json
import os
import subprocess
import sys

from eval.harness.train_provenance import _hash, _normalize
from eval.peso.build_alignment_corpus import CORPUS, DENIAL
from eval.peso.draft_contrast import DRAFTS, MODEL
from eval.peso.sample_alignment_subsets import CONTRAST, PLAN

TARGET = PLAN["train_fit"][1][CONTRAST]


def display(text):
    return "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text)


def load_drafts(root, queue):
    path = root / DRAFTS
    drafts = {}
    if not path.exists():
        return drafts
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.endswith("\n"):
                break  # The generator may still be appending this record.
            row = json.loads(line)
            key = row["id"]
            if (key not in queue or key in drafts or row["reviewed"] is not False
                    or row["model"] != MODEL or row["prompt_sha256"] != queue[key]["prompt_sha256"]
                    or not isinstance(row["response"], str) or not row["response"].strip()):
                raise ValueError(f"Invalid draft on line {number}")
            drafts[key] = row["response"]
    return drafts


def edit(draft):
    if not draft:
        return input("Answer > ")
    marker = "↵"
    while marker in draft:
        marker += "↵"
    if "\n" in draft:
        print(f"{marker} represents a line break.")
    sys.stdout.flush()
    result = subprocess.run(
        ["bash", "--norc", "-c", """
            IFS= read -r -d '' draft
            IFS= read -r -e -i "$draft" -p 'Edit and press Enter to approve > ' reply </dev/tty || exit 1
            printf '%s' "$reply"
        """],
        input=draft.replace("\n", marker) + "\0", stdout=subprocess.PIPE, text=True,
    )
    if result.returncode:
        raise EOFError
    return result.stdout.replace(marker, "\n")


def answer(draft=""):
    editable = display(draft).replace("\t", "    ")
    while True:
        text = edit(editable).strip()
        if text == "/quit":
            raise EOFError
        if text == "/skip":
            return None
        if text == "/multi":
            print("Enter lines, then a single . on its own line to finish.")
            text = "\n".join(iter(lambda: input("... "), ".")).strip()
        if not text:
            print("Enter an answer or use /skip.")
            continue
        if DENIAL.search(text.replace("’", "'")):
            print("The sampler rejects this answer as a policy denial. Revise or /skip.")
            if draft:
                editable = text
            continue
        return text


def review(root=CORPUS):
    queue = {}
    with (root / "contrast_review_queue.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if (row["id"] in queue or row["prompt_sha256"] != _hash(_normalize(row["prompt"]))
                    or row["response"] or row["reviewed"] is not False):
                raise ValueError("Invalid or duplicate review queue record")
            queue[row["id"]] = row

    with (root / "reviewed_contrast.jsonl").open("a+", encoding="utf-8") as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another reviewer has this file open") from exc
        out.seek(0)
        done = set()
        separator = ""
        for number, line in enumerate(out, 1):
            saved = json.loads(line)
            key = saved["id"]
            if (key not in queue or key in done or saved["reviewed"] is not True
                    or saved["prompt_sha256"] != queue[key]["prompt_sha256"]
                    or not saved["response"].strip() or DENIAL.search(saved["response"].replace("’", "'"))):
                raise ValueError(f"Invalid or duplicate saved review on line {number}")
            done.add(key)
            separator = "" if line.endswith("\n") else "\n"

        drafts = load_drafts(root, queue)
        print("Enter saves once. Ctrl-U clears the draft. Ctrl-C exits. /skip defers. /multi replaces.")
        for key, row in queue.items():
            if key in done:
                continue
            if key not in drafts and (root / DRAFTS).exists():
                drafts = load_drafts(root, queue)
                if key not in drafts:
                    print("Draft pending. Restart when more drafts are ready.")
                    return
            print(f"\n{len(done)}/{len(queue)} approved   Pilot target {TARGET}   {key}")
            print(display(row["prompt"]))
            response = answer(drafts.get(key, ""))
            if response is None:
                continue
            record = {**row, "response": response, "reviewed": True}
            out.write(separator + json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            separator = ""
            done.add(key)
            print(f"Saved {len(done)}/{len(queue)}.")
            if len(done) == TARGET:
                print("Pilot target reached. Use /quit to stop or continue for extra coverage.")
        print(f"End of queue. {len(done)}/{len(queue)} approved.")


if __name__ == "__main__":
    try:
        review()
    except (EOFError, KeyboardInterrupt):
        print("\nStopped. Restart to resume from saved answers.")
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Review stopped: {exc}")
