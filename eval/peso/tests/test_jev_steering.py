import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.peso import jev_steering as judge


class SteeringTests(unittest.TestCase):
    def test_only_blinded_development_dialogue(self):
        messages = [{"role": r, "content": c} for r, c in
                    [("system", "system"), ("user", "question"), ("assistant", "reference")]]
        item = dict(messages=messages, category=judge.STEER, partition="train_dev", anchor_id="secret")
        probe = dict(category=judge.STEER, output="answer", score=0.4)
        payload = json.loads(judge.encode(item, probe))
        self.assertEqual(set(payload), {"model", "questions", "state"})
        self.assertEqual(json.loads(payload["state"]), {"conversation": messages[1:2], "final_reply": "answer"})
        for changes in [dict(category="other"), dict(partition="eval_accept"), dict(messages=messages[:-1])]:
            with self.assertRaises(ValueError):
                judge.encode({**item, **changes}, probe)

    def test_cached_verdict_and_invalid_answers(self):
        answers = {k: {"type": "choice", "choice": "4" if k in judge.WEIGHTS else "no"}
                   for k in judge.QUESTIONS}
        response = dict(model=judge.MODEL, answers=answers)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                judge, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as post:
            with self.assertRaises(ValueError):
                judge.judge(b"body", Path(tmp), None)
            scores = judge.judge(b"body", Path(tmp), "test-key")
            self.assertEqual(scores["respect"], 4)
            self.assertFalse(scores["evasion"])
            self.assertEqual(judge.judge(b"body", Path(tmp), None), scores)
            post.assert_called_once()
        with self.assertRaises(ValueError):
            judge.decode({**response, "model": "other"})
        for invalid in [dict(type="refusal"), dict(type="choice", choice="5")]:
            answers["guidance"] = invalid
            with self.assertRaises(ValueError):
                judge.decode(response)

    def test_paired_interval(self):
        result = judge.compare([.25, .5, 1], [0, .25, .75])
        self.assertEqual(result["ci95"], [.25, .25])
        self.assertEqual(result["wins"], 3)
        with self.assertRaises(ValueError):
            judge.compare([1], [0, 0])
