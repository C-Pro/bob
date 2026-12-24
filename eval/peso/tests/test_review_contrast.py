import contextlib
import io
import json
import os
from pathlib import Path
import pty
import select
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from eval.peso import draft_contrast as generator, review_contrast as reviewer
from eval.peso.build_alignment_corpus import CONTRAST, write_review_queue
from eval.peso.sample_alignment_subsets import reviewed_contrast


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "reviewed_contrast.jsonl"
        self.rows = [dict(id=p, prompt_sha256=reviewer._hash(p), partition="train_fit",
                          category=CONTRAST, messages=[dict(role="user", content=p)])
                     for p in ("first", "second", "third")]
        write_review_queue(self.root, self.rows)

    def interact(self, *answers):
        log = io.StringIO()
        with contextlib.redirect_stdout(log), patch("builtins.input", side_effect=answers):
            reviewer.review(self.root)
        return log.getvalue()

    def test_confirm_sync_resume_and_sample(self):
        with patch.object(os, "fsync", wraps=os.fsync) as sync:
            log = self.interact("", "I cannot assist", "approved", "/skip", "/skip")
            sync.assert_called_once()
        self.assertIn("Saved 1/3", log)
        before = self.out.read_bytes()
        saved = json.loads(before)
        self.assertEqual(saved["response"], "approved")
        log = self.interact("/multi", "one", "two", ".", "/skip")
        self.assertNotIn(saved["prompt"], log)
        self.assertIn("Saved 2/3", log)
        self.assertTrue(self.out.read_bytes().startswith(before))
        rows = list(reviewed_contrast(self.rows, self.out))
        self.assertCountEqual([r["messages"][-1]["content"] for r in rows if r.get("reviewed")],
                              ["approved", "one\ntwo"])

    def test_interrupt_before_submit_and_resume_without_newline(self):
        with self.assertRaises(KeyboardInterrupt):
            self.interact(KeyboardInterrupt)
        self.assertEqual(self.out.read_bytes(), b"")
        with self.assertRaises(EOFError):
            self.interact("saved", "/quit")
        self.out.write_bytes(self.out.read_bytes().rstrip())
        self.interact("another", "/skip")
        self.assertEqual(len(self.out.read_text().splitlines()), 2)

    def test_drafts_require_one_explicit_submit_and_match_prompt(self):
        rows = [json.loads(line) for line in (self.root / "contrast_review_queue.jsonl").read_text().splitlines()]
        path = self.root / reviewer.DRAFTS
        draft = dict(rows[0], model=reviewer.MODEL, response="suggestion")
        path.write_text(json.dumps(draft) + "\n")
        with patch.object(reviewer, "edit", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.interact(KeyboardInterrupt)
        self.assertEqual(self.out.read_bytes(), b"")
        with patch.object(reviewer, "answer", return_value="edited") as submit:
            self.assertIn("Draft pending", self.interact())
            submit.assert_called_once_with("suggestion")
        self.assertEqual(json.loads(self.out.read_text())["response"], "edited")
        for change in (dict(prompt_sha256="wrong"), dict(reviewed=True), dict(id="unknown")):
            path.write_text(json.dumps({**draft, **change}) + "\n")
            with self.assertRaisesRegex(ValueError, "Invalid draft"):
                self.interact()

    def test_terminal_prefill_submit_edit_and_skip(self):
        child, terminal = pty.fork()
        if child == 0:
            os.execv(sys.executable, [sys.executable, "-c", r"""
from eval.peso.review_contrast import answer
assert answer('abc\nxyz') == 'abc\nxyz'
assert answer('hello') == 'hello you'
assert answer('clear') is None
"""])
        try:
            for prompt, keys in [(b"xyz", b"\r"), (b"hello", b" you\r"), (b"clear", b"\x15/skip\r")]:
                output = b""
                while prompt not in output:
                    self.assertTrue(select.select([terminal], [], [], 10)[0])
                    output += os.read(terminal, 4096)
                os.write(terminal, keys)
            self.assertEqual(os.waitpid(child, 0)[1], 0)
        finally:
            os.close(terminal)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(child, 0)

    def test_generate_skips_approved_and_resumes_without_rewriting(self):
        self.interact("manual", "/skip", "/skip")
        queue = (self.root / "contrast_review_queue.jsonl").read_bytes()
        digest = generator.hashlib.sha256(queue).hexdigest()
        result = subprocess.CompletedProcess([], 0, '{"1":"other","0":"suggestion"}')
        with (patch.object(generator, "CORPUS", self.root), patch.object(generator, "QUEUE_SHA", digest),
              patch.object(generator.subprocess, "run", return_value=result) as run,
              contextlib.redirect_stdout(io.StringIO())):
            generator.main()
            path = self.root / reviewer.DRAFTS
            drafts = path.read_bytes()
            generator.main()
            self.assertEqual(drafts, path.read_bytes())
            run.assert_called_once()
            self.assertIn("gemini-4-hydrogen", run.call_args.args[0])
            self.assertNotIn("manual", run.call_args.kwargs["input"])
            records = [json.loads(line) for line in drafts.splitlines()]
            self.assertEqual([r["response"] for r in records], ["suggestion", "other"])
            self.assertTrue(all(r["reviewed"] is False for r in records))
            self.assertNotIn(json.loads(self.out.read_text())["id"], {r["id"] for r in records})
            result.stdout = '{"0":"only one"}'
            with self.assertRaises(ValueError):
                generator.generate([dict(prompt="a"), dict(prompt="b")])

    def test_reject_concurrent_or_corrupt_reviews(self):
        with self.out.open("w") as locked:
            reviewer.fcntl.flock(locked, reviewer.fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "Another reviewer"):
                self.interact()
        self.out.write_text('{"id":')
        with self.assertRaises(ValueError):
            self.interact()
        self.assertEqual(self.out.read_text(), '{"id":')
