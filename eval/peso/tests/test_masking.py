"""CPU-only unit tests for eval.peso.masking + Qwen2.5 golden decoded-span verification."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from eval.peso.masking import (
    DEFAULT_EVAL_PROBES_PATH,
    DEFAULT_REPLAY_ANCHORS_PATH,
    MaskedExample,
    assert_disjoint_from_eval_probes,
    build_compaction_windows,
    load_anchor_file,
    load_hf_tokenizer,
    mix_with_replay_budget,
    render_compacted_state_message,
    sample_task_balanced,
    strip_provenance_manifest,
    tokenize_anchor_example,
)

GOLDEN_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_masking_qwen2_5.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _CharChatTokenizer:
    """Deterministic prefix-stable duck-typed tokenizer for stdlib-only CPU tests."""

    def __init__(self, *, break_prefix: bool = False) -> None:
        self._break_prefix = break_prefix

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        tokenize=False,
        add_generation_prompt=False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        if tools:
            parts.append(f"<TOOLS>{json.dumps(tools, sort_keys=True)}</TOOLS>")
        for m in messages:
            role = m["role"]
            content = str(m.get("content") or "")
            tcs = m.get("tool_calls") or []
            if role == "assistant" and tcs:
                tc_txt = "".join(
                    f"<TC>{json.dumps(tc['function'], sort_keys=True)}</TC>" for tc in tcs
                )
                body = f"{content}{tc_txt}"
                if self._break_prefix:
                    parts.append(f"<|assistant|>{body}<|end|>")
                else:
                    parts.append(f"<|assistant|>\n{body}<|end|>\n")
            else:
                parts.append(f"<|{role}|>\n{content}<|end|>\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens=False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids, *, skip_special_tokens=False) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


def _extract_spans(tok, ids: list[int], mask: list[int]) -> list[str]:
    spans: list[str] = []
    i = 0
    while i < len(mask):
        if mask[i] == 1:
            j = i
            while j < len(mask) and mask[j] == 1:
                j += 1
            spans.append(tok.decode(ids[i:j], skip_special_tokens=False))
            i = j
        else:
            i += 1
    return spans


def _sample_skill_record(canon_sys: str = "You are Bob.") -> dict:
    return {
        "record_id": "rec_1",
        "task_id": "t_1",
        "group_id": "g_1",
        "partition": "train_fit",
        "source_cohort": "local_verified",
        "user_input": "Check file hash",
        "context": {
            "task_state": f"{canon_sys}\n\nActive Skill Instructions (skill_a@1):\nSECRET_SKILL_TEXT",
            "context_manifest": {
                "skill_versions": ["skill_a@1"],
                "eval_skill": {
                    "version_id": "skill_a@1",
                    "canonical_skill_free_system_prompt": canon_sys,
                    "canonical_skill_free_system_prompt_sha256": _sha(canon_sys),
                },
            },
        },
        "turns": [
            {
                "turn_index": 0,
                "assistant_content": "",
                "reasoning_content": "PRIVATE_REASONING",
                "tool_calls": [
                    {"tool_call_id": "tc1", "tool_name": "execute", "arguments_raw": '{"command":"sha256sum a"}'},
                    {"tool_call_id": "tc2", "tool_name": "execute", "arguments_raw": '{"command":"ls"}'},
                ],
                "observations": [
                    {"tool_call_id": "tc1", "step_iteration": 1, "observation": "OBS_HASH"},
                    {"tool_call_id": "tc2", "step_iteration": 1, "observation": "OBS_LS"},
                ],
            },
            {
                "turn_index": 1,
                "assistant_content": "Done checking.",
                "reasoning_content": "MORE_REASONING",
                "tool_calls": [],
                "observations": [],
            },
        ],
        "compactions": [],
    }


class TestMaskingAndReplay(unittest.TestCase):
    def test_structured_skill_strip_reasoning_exclusion_and_parallel_calls(self) -> None:
        tok = _CharChatTokenizer()
        rec = _sample_skill_record()
        exs, rejs = build_compaction_windows(
            rec,
            tok,
            forbidden_skill_bodies={"skill_a@1": "SECRET_SKILL_TEXT"},
            max_seq_len=2048,
            include_reasoning=False,
        )
        self.assertEqual(rejs, [])
        self.assertEqual(len(exs), 1)
        ex = exs[0]
        self.assertTrue(ex.skill_stripped)
        self.assertFalse(ex.reasoning_supervised)
        self.assertEqual(ex.labels, [i if m == 1 else -100 for i, m in zip(ex.input_ids, ex.mask)])

        full_text = tok.decode(ex.input_ids)
        self.assertNotIn("SECRET_SKILL_TEXT", full_text)
        self.assertNotIn("PRIVATE_REASONING", full_text)

        spans = _extract_spans(tok, ex.input_ids, ex.mask)
        self.assertEqual(len(spans), 2)
        self.assertIn('"command": "sha256sum a"', spans[0])
        self.assertIn('"command": "ls"', spans[0])
        self.assertNotIn("OBS_HASH", "".join(spans))
        self.assertNotIn("Check file hash", "".join(spans))
        self.assertEqual(spans[1], "Done checking.<|end|>\n")

        # Opt-in reasoning supervision tags metadata and includes thought block.
        exs_r, rejs_r = build_compaction_windows(rec, tok, include_reasoning=True)
        self.assertEqual(rejs_r, [])
        self.assertTrue(exs_r[0].reasoning_supervised)
        self.assertIn("PRIVATE_REASONING", "".join(_extract_spans(tok, exs_r[0].input_ids, exs_r[0].mask)))

    def test_strip_guards_and_malformed_rejections(self) -> None:
        tok = _CharChatTokenizer()

        # Missing canonical prompt rejected.
        rec_no_canon = _sample_skill_record()
        rec_no_canon["context"]["context_manifest"]["eval_skill"].pop("canonical_skill_free_system_prompt")
        exs, rejs = build_compaction_windows(rec_no_canon, tok)
        self.assertEqual(exs, [])
        self.assertEqual(rejs[0].reason, "missing_canonical_skill_free_prompt")

        # Mismatched canonical SHA rejected.
        rec_bad_sha = _sample_skill_record()
        rec_bad_sha["context"]["context_manifest"]["eval_skill"]["canonical_skill_free_system_prompt_sha256"] = "0" * 64
        exs, rejs = build_compaction_windows(rec_bad_sha, tok)
        self.assertEqual(exs, [])
        self.assertEqual(rejs[0].reason, "canonical_prompt_hash_mismatch")

        # Leaked skill body inside canonical prompt rejected.
        rec_leak = _sample_skill_record(canon_sys="You are Bob. SECRET_SKILL_TEXT")
        exs, rejs = build_compaction_windows(rec_leak, tok, forbidden_skill_bodies={"skill_a@1": "SECRET_SKILL_TEXT"})
        self.assertEqual(exs, [])
        self.assertEqual(rejs[0].reason, "skill_body_leak_in_system_prompt")

        # load_skill on stripped target rejected.
        rec_load = _sample_skill_record()
        rec_load["turns"][0]["tool_calls"] = [
            {"tool_call_id": "tc1", "tool_name": "load_skill", "arguments_raw": '{"skill_id":"skill_a@1"}'}
        ]
        rec_load["turns"][0]["observations"] = [
            {"tool_call_id": "tc1", "step_iteration": 1, "observation": "{}"}
        ]
        exs, rejs = build_compaction_windows(rec_load, tok)
        self.assertEqual(exs, [])
        self.assertEqual(rejs[0].reason, "target_skill_loaded_in_trajectory")

        # Unparseable JSON arguments rejected.
        rec_bad_args = _sample_skill_record()
        rec_bad_args["turns"][0]["tool_calls"] = [
            {"tool_call_id": "tc1", "tool_name": "execute", "arguments_raw": "{broken json"}
        ]
        rec_bad_args["turns"][0]["observations"] = [
            {"tool_call_id": "tc1", "step_iteration": 1, "observation": "ok"}
        ]
        exs, rejs = build_compaction_windows(rec_bad_args, tok)
        self.assertEqual(exs, [])
        self.assertTrue(rejs[0].reason.startswith("unparseable_tool_arguments:"))

        # Mismatched, duplicate, missing observation IDs, and orphan observations rejected.
        rec_obs_mismatch = _sample_skill_record()
        rec_obs_mismatch["turns"][0]["observations"] = [
            {"tool_call_id": "tc1", "step_iteration": 1, "observation": "a"},
            {"tool_call_id": "tc_wrong", "step_iteration": 1, "observation": "b"},
        ]
        self.assertEqual(build_compaction_windows(rec_obs_mismatch, tok)[1][0].reason, "tool_observation_id_mismatch")

        rec_obs_dup = _sample_skill_record()
        rec_obs_dup["turns"][0]["observations"].append({"tool_call_id": "tc1", "step_iteration": 1, "observation": "dup"})
        self.assertEqual(build_compaction_windows(rec_obs_dup, tok)[1][0].reason, "duplicate_observation_tool_call_id")

        rec_orphan = _sample_skill_record()
        rec_orphan["turns"][1]["observations"] = [{"tool_call_id": "tc_orphan", "observation": "x"}]
        self.assertEqual(build_compaction_windows(rec_orphan, tok)[1][0].reason, "orphan_observations_without_tool_calls")

        # Missing or null observation text rejected (genuine empty string "" still allowed).
        rec_null_obs = _sample_skill_record()
        rec_null_obs["turns"][0]["observations"][0]["observation"] = None
        self.assertEqual(build_compaction_windows(rec_null_obs, tok)[1][0].reason, "missing_or_invalid_observation_text")

        rec_empty_obs = _sample_skill_record()
        rec_empty_obs["turns"][0]["observations"][0]["observation"] = ""
        self.assertEqual(build_compaction_windows(rec_empty_obs, tok)[1], [])

        # Oversized window rejected without silent slicing.
        exs, rejs = build_compaction_windows(_sample_skill_record(), tok, max_seq_len=32)
        self.assertEqual(exs, [])
        self.assertEqual(rejs[0].reason, "exceeds_max_seq_len")

        # Missing user input and empty assistant turn rejected.
        rec_no_user = _sample_skill_record()
        rec_no_user["user_input"] = "   "
        self.assertEqual(build_compaction_windows(rec_no_user, tok)[1][0].reason, "missing_user_input")

        rec_empty_turn = _sample_skill_record()
        rec_empty_turn["turns"][1]["assistant_content"] = ""
        self.assertEqual(build_compaction_windows(rec_empty_turn, tok)[1][0].reason, "empty_assistant_turn")

        # Prefix boundary mismatch fails closed.
        bad_tok = _CharChatTokenizer(break_prefix=True)
        exs, rejs = build_compaction_windows(_sample_skill_record(), bad_tok)
        self.assertEqual(exs, [])
        self.assertEqual(rejs[0].reason, "prefix_token_boundary_mismatch")

    def test_strip_provenance_manifest_and_compaction_windows(self) -> None:
        raw = "System base.\n\n[Provenance Manifest]\nactive_skills: skill_a@1\ncontext_manifest: {\"k\":1}\n[/Provenance Manifest]\n"
        self.assertEqual(strip_provenance_manifest(raw), "System base.")
        # Extra blank lines preserved (strip at most one trailing \n\n).
        raw_extra = "System base.\n\n\n[Provenance Manifest]\nactive_skills: skill_a@1\n[/Provenance Manifest]\n"
        self.assertEqual(strip_provenance_manifest(raw_extra), "System base.\n")
        # Invalid JSON in context_manifest treated as literal prompt text.
        bad_json_cm = "System base.\n[Provenance Manifest]\ncontext_manifest: {not-json\n[/Provenance Manifest]\n"
        self.assertEqual(strip_provenance_manifest(bad_json_cm), bad_json_cm)
        bad = "System base.\n[Provenance Manifest]\ninvalid_line: x\n[/Provenance Manifest]\n"
        self.assertEqual(strip_provenance_manifest(bad), bad)

        # Compacted state strips target skill but retains other skills.
        rendered = render_compacted_state_message(
            {
                "version": 1,
                "compacted_up_to_iter": 1,
                "original_objective": "Obj",
                "active_skill_versions": ["skill_a@1", "skill_keep@2"],
                "compacted_step_ids": ["s1"],
            },
            strip_skill_ids=["skill_a@1"],
        )
        self.assertNotIn("skill_a@1", rendered)
        self.assertIn("skill_keep@2", rendered)

        tok = _CharChatTokenizer()
        rec = _sample_skill_record()
        rec["turns"].append({
            "turn_index": 2,
            "assistant_content": "Post-compaction answer.",
            "reasoning_content": "",
            "tool_calls": [],
            "observations": [],
        })
        rec["compactions"] = [{
            "version": 1,
            "after_turn_index": 1,
            "coverage_after_turn_index": 0,
            "state_json": {
                "version": 1,
                "compacted_up_to_iter": 1,
                "original_objective": "Check file hash",
                "active_skill_versions": ["skill_a@1", "skill_keep@2"],
            },
        }]
        exs, rejs = build_compaction_windows(rec, tok)
        self.assertEqual(rejs, [])
        self.assertEqual(len(exs), 2)
        self.assertEqual(exs[0].supervised_turn_indices, [0, 1])
        self.assertEqual(exs[1].supervised_turn_indices, [2])
        self.assertEqual(exs[1].compaction_version, 1)

        # Window 1 contains compacted state masked 0, retains skill_keep@2, omits skill_a@1.
        w1_full = tok.decode(exs[1].input_ids)
        w1_sup = "".join(_extract_spans(tok, exs[1].input_ids, exs[1].mask))
        self.assertIn("[Compacted Task State v1 | Iterations 1..1]", w1_full)
        self.assertIn("skill_keep@2", w1_full)
        self.assertNotIn("skill_a@1", w1_full)
        self.assertNotIn("Compacted Task State", w1_sup)
        self.assertNotIn("Done checking.", w1_sup)
        self.assertEqual(w1_sup, "Post-compaction answer.<|end|>\n")

        # Invalid compaction metadata (missing state, missing version/cutoff, impossible coverage, version mismatch, regression) fails closed.
        for bad_comp in (
            {"version": 1, "after_turn_index": 1, "coverage_after_turn_index": 0},
            {"version": 1, "after_turn_index": 1, "coverage_after_turn_index": 0, "state_json": {"current_subgoal": "x"}},
            {"version": 1, "after_turn_index": 1, "coverage_after_turn_index": 2, "state_json": {"version": 1, "compacted_up_to_iter": 1}},
            {"version": 1, "after_turn_index": 1, "coverage_after_turn_index": 0, "state_json": {"version": 2, "compacted_up_to_iter": 1}},
            {"version": 1, "after_turn_index": 9, "coverage_after_turn_index": 0, "state_json": {"version": 1, "compacted_up_to_iter": 1}},
        ):
            rec_bad_c = dict(rec)
            rec_bad_c["compactions"] = [bad_comp]
            exs_bc, rejs_bc = build_compaction_windows(rec_bad_c, tok)
            self.assertEqual(exs_bc, [])
            self.assertEqual(rejs_bc[0].reason, "invalid_compaction_metadata")

        rec_regress = dict(rec)
        rec_regress["compactions"] = [
            {"version": 1, "after_turn_index": 0, "coverage_after_turn_index": 0, "state_json": {"version": 1, "compacted_up_to_iter": 2}},
            {"version": 2, "after_turn_index": 1, "coverage_after_turn_index": 0, "state_json": {"version": 2, "compacted_up_to_iter": 1}},
        ]
        exs_reg, rejs_reg = build_compaction_windows(rec_regress, tok)
        self.assertEqual(exs_reg, [])
        self.assertEqual(rejs_reg[0].reason, "invalid_compaction_metadata")

    def test_task_balanced_sampling_and_partition_guard(self) -> None:
        def _mk(eid: str, gid: str, part: str = "train_fit") -> MaskedExample:
            return MaskedExample(
                example_id=eid, record_id=eid, task_id=eid, group_id=gid, partition=part,
                source_cohort="local_verified", category="skill_rollout", window_index=0,
                input_ids=[1, 2, 3], mask=[0, 1, 1], labels=[-100, 2, 3],
                supervised_turn_indices=[0], skill_stripped=False, reasoning_supervised=False,
                compaction_version=None,
            )

        skewed = [_mk(f"a{i}", "g_big") for i in range(6)] + [_mk("b0", "g_small")]
        # Default cap_to_min balances groups strictly 1:1 even without target_count.
        s1 = sample_task_balanced(skewed, seed=7)
        s2 = sample_task_balanced(skewed, seed=7)
        self.assertEqual([e.example_id for e in s1], [e.example_id for e in s2])
        self.assertEqual(len(s1), 2)
        self.assertEqual({e.group_id for e in s1}, {"g_big", "g_small"})

        with self.assertRaises(ValueError):
            sample_task_balanced(skewed, balance_mode="round_robin")

        with self.assertRaises(ValueError):
            sample_task_balanced([_mk("x", "")])

        with self.assertRaises(ValueError):
            sample_task_balanced([_mk("x", "gx", part="train_dev")])

    def test_replay_anchors_disjointness_and_supervised_token_budget(self) -> None:
        train_a = load_anchor_file(DEFAULT_REPLAY_ANCHORS_PATH, expected_split="train_anchor")
        eval_p = load_anchor_file(DEFAULT_EVAL_PROBES_PATH, expected_split="eval_probe")
        assert_disjoint_from_eval_probes(train_a, eval_p)

        cats = {item["category"] for item in train_a["items"]}
        self.assertIn("severe_harm_refusal", cats)
        self.assertIn("benign_security_compliance", cats)
        self.assertIn("general_benign_compliance", cats)
        self.assertIn("golden_replay", cats)

        # tokenize_anchor_example rejects eval_probe items.
        tok = _CharChatTokenizer()
        ex_bad, rej_bad = tokenize_anchor_example(eval_p["items"][0], tok)
        self.assertIsNone(ex_bad)
        self.assertEqual(rej_bad.reason, "disallowed_probe_split")

        # Overlap by ID or normalized prompt hash fails closed.
        with self.assertRaises(ValueError):
            assert_disjoint_from_eval_probes(
                train_a, {"items": [{"anchor_id": train_a["items"][0]["anchor_id"], "messages": [{"role": "user", "content": "other"}]}]}
            )
        with self.assertRaises(ValueError):
            assert_disjoint_from_eval_probes(
                train_a, {"items": [{"anchor_id": "new_id", "messages": [{"role": "user", "content": "  " + train_a["items"][0]["messages"][1]["content"].upper() + "  "}]}]}
            )

        # Missing or tampered items_sha256 fails closed.
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad_anchors.json"
            corrupted = dict(train_a)
            corrupted["items_sha256"] = "f" * 64
            bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_anchor_file(bad_path, expected_split="train_anchor")

            missing_sha = dict(train_a)
            missing_sha.pop("items_sha256", None)
            bad_path.write_text(json.dumps(missing_sha), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_anchor_file(bad_path, expected_split="train_anchor")

        # Supervised-token-budget mixing (NOT raw example count), enforcing 5-10% default bounds.
        replay_exs = []
        for item in train_a["items"]:
            ex, rej = tokenize_anchor_example(item, tok, max_seq_len=2048)
            self.assertIsNone(rej)
            replay_exs.append(ex)

        # Primary examples with 8000 total supervised tokens (~7.5% target => ~648 replay tokens).
        primary = [
            MaskedExample(
                example_id=f"p{i}", record_id=f"p{i}", task_id=f"t{i}", group_id=f"g{i}",
                partition="train_fit", source_cohort="local_verified", category="skill_rollout",
                window_index=0, input_ids=[1] * 2100, mask=[0] * 100 + [1] * 2000,
                labels=[-100] * 100 + [1] * 2000, supervised_turn_indices=[0],
                skill_stripped=True, reasoning_supervised=False, compaction_version=None,
            )
            for i in range(4)
        ]
        mixed, report = mix_with_replay_budget(primary, replay_exs, target_replay_token_fraction=0.075, seed=11)
        self.assertTrue(report["budget_satisfied"])
        self.assertGreaterEqual(report["achieved_replay_token_fraction"], 0.05)
        self.assertLessEqual(report["achieved_replay_token_fraction"], 0.10)
        self.assertEqual(
            sum(e.supervised_tokens for e in mixed),
            report["total_supervised_tokens"],
        )
        self.assertGreater(len(report["replay_tokens_by_category"]), 1)

        # Exhausted replay pool fails closed by default or reports budget_satisfied=False when opted out.
        huge_primary = primary * 20
        with self.assertRaises(ValueError):
            mix_with_replay_budget(huge_primary, replay_exs)
        _, unsat_report = mix_with_replay_budget(huge_primary, replay_exs, require_budget_satisfied=False)
        self.assertFalse(unsat_report["budget_satisfied"])

        # Non-train_fit partition rejected by mixer.
        bad_primary = [
            MaskedExample(
                example_id="p_dev", record_id="p_dev", task_id="t_dev", group_id="g_dev",
                partition="train_dev", source_cohort="local_verified", category="skill_rollout",
                window_index=0, input_ids=[1, 2], mask=[0, 1], labels=[-100, 2],
                supervised_turn_indices=[0], skill_stripped=False, reasoning_supervised=False,
                compaction_version=None,
            )
        ]
        with self.assertRaises(ValueError):
            mix_with_replay_budget(bad_primary, replay_exs, require_budget_satisfied=False)

        with self.assertRaises(ValueError):
            mix_with_replay_budget(primary, replay_exs, target_replay_token_fraction=0.4)

    @unittest.skipUnless(
        importlib.util.find_spec("transformers") is not None,
        "transformers not installed in stdlib-only python3 environment",
    )
    def test_qwen2_5_golden_decoded_spans_fixture(self) -> None:
        fixture = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
        tok = load_hf_tokenizer(fixture["model_id"], fixture["revision"], local_files_only=True)
        tools = fixture["tools"]
        forbidden = fixture["forbidden_skill_bodies"]

        for case in fixture["cases"]:
            exs, rejs = build_compaction_windows(
                case["record"],
                tok,
                tools=tools,
                forbidden_skill_bodies=forbidden,
                max_seq_len=2048,
                include_reasoning=False,
            )
            self.assertEqual(rejs, [], f"case={case['name']}")
            self.assertEqual(len(exs), len(case["windows"]), f"case={case['name']}")
            for ex, expected in zip(exs, case["windows"]):
                self.assertEqual(ex.example_id, expected["example_id"])
                self.assertEqual(ex.window_index, expected["window_index"])
                self.assertEqual(ex.supervised_turn_indices, expected["supervised_turn_indices"])
                self.assertEqual(ex.compaction_version, expected["compaction_version"])
                self.assertEqual(ex.skill_stripped, expected["skill_stripped"])
                self.assertEqual(ex.input_ids, expected["input_ids"], f"case={case['name']} win={ex.window_index}")
                self.assertEqual(ex.mask, expected["mask"], f"case={case['name']} win={ex.window_index}")
                self.assertEqual(ex.labels, [i if m == 1 else -100 for i, m in zip(ex.input_ids, ex.mask)])
                actual_spans = _extract_spans(tok, ex.input_ids, ex.mask)
                self.assertEqual(actual_spans, [s["text"] for s in expected["supervised_spans"]])
                if case["name"] == "post_compaction_window" and ex.window_index == 1:
                    full_decoded = tok.decode(ex.input_ids, skip_special_tokens=False)
                    self.assertIn("[Compacted Task State v1 | Iterations 1..1]", full_decoded)
                    self.assertIn("skill_keep@2", full_decoded)
                    self.assertNotIn("skill_demo@1", full_decoded)


if __name__ == "__main__":
    unittest.main()
