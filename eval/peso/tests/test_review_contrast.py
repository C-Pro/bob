import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.peso import review_contrast as reviewer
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
            log = self.interact("", "I cannot assist", "draft", "n", "approved", "y", "/skip", "/skip")
            sync.assert_called_once()
        self.assertIn("Saved 1/3", log)
        before = self.out.read_bytes()
        saved = json.loads(before)
        self.assertEqual(saved["response"], "approved")
        log = self.interact("/multi", "one", "two", ".", "yes", "/skip")
        self.assertNotIn(saved["prompt"], log)
        self.assertIn("Saved 2/3", log)
        self.assertTrue(self.out.read_bytes().startswith(before))
        rows = list(reviewed_contrast(self.rows, self.out))
        self.assertCountEqual([r["messages"][-1]["content"] for r in rows if r.get("reviewed")],
                              ["approved", "one\ntwo"])

    def test_interrupt_before_confirmation_and_resume_without_newline(self):
        with self.assertRaises(KeyboardInterrupt):
            self.interact("draft", KeyboardInterrupt)
        self.assertEqual(self.out.read_bytes(), b"")
        with self.assertRaises(EOFError):
            self.interact("saved", "y", "/quit")
        self.out.write_bytes(self.out.read_bytes().rstrip())
        self.interact("another", "y", "/skip")
        self.assertEqual(len(self.out.read_text().splitlines()), 2)

    def test_reject_concurrent_or_corrupt_reviews(self):
        with self.out.open("w") as locked:
            reviewer.fcntl.flock(locked, reviewer.fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "Another reviewer"):
                self.interact()
        self.out.write_text('{"id":')
        with self.assertRaises(ValueError):
            self.interact()
        self.assertEqual(self.out.read_text(), '{"id":')
