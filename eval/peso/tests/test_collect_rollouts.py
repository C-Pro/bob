"""CPU-only unit tests for eval.peso.collect_rollouts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from eval.harness.train_provenance import generate_certificate
from eval.peso.collect_rollouts import (
    _assert_seed_contains_only,
    collect_paired_rollouts,
    prepare_paired_seed_dirs,
    snapshot_approved_skills,
)
from eval.peso.tests.test_build_dataset import _base_rollout


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _create_seed_db(src_dir: Path) -> tuple[str, str]:
    src_dir.mkdir(parents=True, exist_ok=True)
    db = src_dir / "dm_cli.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE knowledge_items (
            id TEXT PRIMARY KEY, chat_id TEXT, user_id TEXT, kind TEXT, status TEXT, active_version_id TEXT
        );
        CREATE TABLE skill_versions (
            id TEXT PRIMARY KEY, item_id TEXT, revision INTEGER, name TEXT, description TEXT,
            instructions_markdown TEXT, status TEXT, chat_id TEXT, user_id TEXT, content_hash TEXT
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY, session_id TEXT, content TEXT
        );
        CREATE TABLE sleep_proposals (
            id TEXT PRIMARY KEY,
            op_key TEXT NOT NULL UNIQUE,
            sleep_run_id TEXT NOT NULL,
            frontend_id TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            item_id TEXT NOT NULL DEFAULT '',
            version_id TEXT NOT NULL DEFAULT '',
            base_version_id TEXT NOT NULL DEFAULT '',
            action TEXT NOT NULL,
            source_trajectories_json TEXT NOT NULL,
            composite_hash TEXT NOT NULL DEFAULT '',
            rationale TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
    """)
    body_ok = "Step 1: run md5sum carefully."
    hash_ok = _sha(body_ok)
    conn.execute("INSERT INTO knowledge_items VALUES ('skill_ok', 'cli', 'local', 'skill', 'active', 'skill_ok@1')")
    conn.execute(
        "INSERT INTO skill_versions VALUES ('skill_ok@1', 'skill_ok', 1, 'bash_ok', 'desc', ?, 'approved', 'cli', 'local', ?)",
        (body_ok, hash_ok),
    )
    conn.execute("INSERT INTO messages VALUES ('skill_ok@1', 'memory:global:dm_skills', ?)", (body_ok,))
    conn.execute(
        "INSERT INTO sleep_proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "prop_1", "op_1", "run_src_1", "cli", "cli", "local",
            "skill", "skill_ok", "skill_ok@1", "", "create",
            json.dumps(["traj_src_1", "traj_src_2"]), "comp_hash_1", "verified pattern", 100,
        ),
    )

    # Extra approved CLI skill (must be purged unless explicitly allowlisted).
    body_extra = "Extra approved helper."
    conn.execute("INSERT INTO knowledge_items VALUES ('skill_extra', 'cli', 'local', 'skill', 'active', 'skill_extra@1')")
    conn.execute(
        "INSERT INTO skill_versions VALUES ('skill_extra@1', 'skill_extra', 1, 'extra', '', ?, 'approved', 'cli', 'local', ?)",
        (body_extra, _sha(body_extra)),
    )
    conn.execute("INSERT INTO messages VALUES ('skill_extra@1', 'memory:global:dm_skills', ?)", (body_extra,))

    # Draft, disabled, wrong-scope, tampered, and memory items (all must be rejected and purged).
    conn.execute("INSERT INTO knowledge_items VALUES ('skill_draft', 'cli', 'local', 'skill', 'pending', NULL)")
    conn.execute(
        "INSERT INTO skill_versions VALUES ('skill_draft@1', 'skill_draft', 1, 'draft', '', 'draft body', 'proposed', 'cli', 'local', ?)",
        (_sha("draft body"),),
    )
    conn.execute("INSERT INTO knowledge_items VALUES ('skill_dis', 'cli', 'local', 'skill', 'disabled', 'skill_dis@1')")
    conn.execute(
        "INSERT INTO skill_versions VALUES ('skill_dis@1', 'skill_dis', 1, 'dis', '', 'dis body', 'approved', 'cli', 'local', ?)",
        (_sha("dis body"),),
    )
    conn.execute("INSERT INTO knowledge_items VALUES ('skill_dm', 'dm_99', 'user_2', 'skill', 'active', 'skill_dm@1')")
    conn.execute(
        "INSERT INTO skill_versions VALUES ('skill_dm@1', 'skill_dm', 1, 'dm', '', 'dm body', 'approved', 'dm_99', 'user_2', ?)",
        (_sha("dm body"),),
    )
    conn.execute("INSERT INTO knowledge_items VALUES ('skill_badhash', 'cli', 'local', 'skill', 'active', 'skill_badhash@1')")
    conn.execute(
        "INSERT INTO skill_versions VALUES ('skill_badhash@1', 'skill_badhash', 1, 'bad', '', 'real', 'approved', 'cli', 'local', ?)",
        ("0" * 64,),
    )
    conn.execute("INSERT INTO knowledge_items VALUES ('mem_1', 'cli', 'local', 'memory', 'active', 'mem_1@1')")
    conn.commit()
    conn.close()
    return "skill_ok@1", hash_ok


def _make_rollout(
    task_id: str,
    instruction: str,
    *,
    model: str = "qwen2.5-1.5b",
    adapter_id: str | None = None,
    reward: float = 1.0,
    grading_status: str = "graded",
    budget_exhausted: bool = False,
    is_b1: bool = False,
    ver_id: str = "skill_ok@1",
    expected_hash: str = "",
    canonical_prompt: str = "Canonical skill-free system prompt.",
) -> dict:
    roll = _base_rollout(
        task_id,
        instruction,
        reward=reward,
        grading_status=grading_status,
        budget_exhausted=budget_exhausted,
    )
    for ev in roll["trajectory"]["events"]:
        pl = ev["payload"]
        if ev["event_type"] == "turn_start":
            pl["model"] = model
        elif ev["event_type"] == "model_route":
            pl["model"] = model
            if adapter_id:
                pl["adapter_id"] = adapter_id
        elif ev["event_type"] == "llm_response":
            pl["model"] = model
            if adapter_id:
                pl["adapter_id"] = adapter_id
    roll["skill_exposure"] = {
        "exposure_mode": "eval_skill_injected" if is_b1 else "absent",
        "injected_skill_version": ver_id if is_b1 else None,
        "injected_skill_content_hash": expected_hash if is_b1 else None,
        "loaded_skill_versions": [ver_id] if is_b1 else [],
        "attempted_skill_loads": [],
        "forbidden_skill_leaked": False,
    }
    if is_b1:
        roll["trajectory"]["events"][0]["payload"]["context_manifest"] = {
            "skill_versions": [ver_id],
            "eval_skill": {
                "version_id": ver_id,
                "content_hash": expected_hash,
                "exposure_mode": "eval_skill_injected",
                "canonical_skill_free_system_prompt": canonical_prompt,
                "canonical_skill_free_system_prompt_sha256": _sha(canonical_prompt),
            },
        }
    return roll


def _make_manifest_and_cert(root: Path) -> tuple[Path, dict, str, str, str, str]:
    manifest_path = root / "train_pool.json"
    tasks = [{"task_id": f"t_{i}", "benchmark": "intercode-bash", "instruction": f"cmd {i}"} for i in range(40)]
    manifest_path.write_text(json.dumps({"manifest_version": "1.0", "tasks": tasks}), encoding="utf-8")
    cert = generate_certificate(manifest_path)
    fit_tid = next(tid for tid, e in cert["assignments"].items() if e["partition"] == "train_fit")
    fit_instr = next(t["instruction"] for t in tasks if t["task_id"] == fit_tid)
    other_tid = next(tid for tid, e in cert["assignments"].items() if e["partition"] != "train_fit")
    other_instr = next(t["instruction"] for t in tasks if t["task_id"] == other_tid)
    return manifest_path, cert, fit_tid, fit_instr, other_tid, other_instr


class TestCollectRollouts(unittest.TestCase):
    def test_snapshot_preserves_production_lineage_and_purges_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            ver_id, expected_hash = _create_seed_db(src)

            snap = snapshot_approved_skills(src, eligible_skill_versions=[ver_id])
            self.assertEqual(snap["approved_count"], 1)
            skill = snap["approved_skills"][0]
            self.assertEqual(skill["version_id"], ver_id)
            self.assertEqual(skill["content_hash"], expected_hash)
            self.assertEqual(len(skill["sleep_proposal_lineage"]), 1)
            lineage = skill["sleep_proposal_lineage"][0]
            self.assertEqual(lineage["sleep_run_id"], "run_src_1")
            self.assertEqual(lineage["action"], "create")
            self.assertEqual(lineage["source_trajectories"], ["traj_src_1", "traj_src_2"])
            self.assertEqual(lineage["composite_hash"], "comp_hash_1")

            rej = {(r["id"], r["reason"]) for r in snap["rejected_items"]}
            self.assertIn(("skill_draft@1", "item_status_pending"), rej)
            self.assertIn(("skill_dis@1", "item_status_disabled"), rej)
            self.assertIn(("skill_dm@1", "non_cli_item_scope"), rej)
            self.assertIn(("skill_badhash@1", "content_hash_mismatch"), rej)
            self.assertIn(("skill_extra@1", "not_in_eligible_allowlist"), rej)
            self.assertIn(("mem_1", "non_skill_item_excluded"), rej)

            # Default: B1 has ONLY target skill; B0 has ZERO skills (skill_extra purged too).
            prepare_paired_seed_dirs(src, ver_id, root / "b0", root / "b1")
            b1_conn = sqlite3.connect(root / "b1" / "dm_cli.db")
            self.assertEqual(b1_conn.execute("SELECT COUNT(*) FROM sleep_proposals").fetchone()[0], 0)
            self.assertEqual(
                [r[0] for r in b1_conn.execute("SELECT active_version_id FROM knowledge_items").fetchall()],
                [ver_id],
            )
            self.assertEqual(
                [r[0] for r in b1_conn.execute("SELECT id FROM skill_versions").fetchall()],
                [ver_id],
            )
            self.assertEqual(
                [r[0] for r in b1_conn.execute("SELECT id FROM messages WHERE session_id='memory:global:dm_skills'").fetchall()],
                [ver_id],
            )
            b1_conn.close()

            b0_conn = sqlite3.connect(root / "b0" / "dm_cli.db")
            self.assertEqual(b0_conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0], 0)
            self.assertEqual(b0_conn.execute("SELECT COUNT(*) FROM skill_versions").fetchone()[0], 0)
            self.assertEqual(b0_conn.execute("SELECT COUNT(*) FROM messages WHERE session_id='memory:global:dm_skills'").fetchone()[0], 0)
            b0_conn.close()

            # Allowlisted extra skill is retained in both arms.
            prepare_paired_seed_dirs(
                src, ver_id, root / "b0_ex", root / "b1_ex", eligible_extra_skill_versions=["skill_extra@1"]
            )
            _assert_seed_contains_only(root / "b0_ex" / "dm_cli.db", {"skill_extra@1"})
            _assert_seed_contains_only(root / "b1_ex" / "dm_cli.db", {ver_id, "skill_extra@1"})

            # Contaminated seed fails closed.
            bad_db = root / "b0_ex" / "dm_cli.db"
            conn = sqlite3.connect(bad_db)
            conn.execute("INSERT INTO knowledge_items VALUES ('evil', 'dm_1', 'u', 'skill', 'active', 'evil@1')")
            conn.commit()
            conn.close()
            with self.assertRaises(RuntimeError):
                _assert_seed_contains_only(bad_db, {"skill_extra@1"})

    def test_collect_paired_rollouts_happy_path_and_rescue_reverification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            ver_id, expected_hash = _create_seed_db(src)
            manifest_path, cert, fit_tid, fit_instr, other_tid, other_instr = _make_manifest_and_cert(root)

            # Mix of invalid rescue records + 1 valid record (with forged group_id/domain_verification that must be overwritten).
            valid_rescue = {
                "record_id": "res_valid",
                "schema_type": "harness_rollout",
                "task_id": fit_tid,
                "benchmark": "intercode-bash",
                "instruction": fit_instr,
                "group_id": "forged_group",
                "partition": "train_fit",
                "domain_verification": "forged_value",
                "grading_status": "graded",
                "benchmark_reward": 1.0,
                "exit_code": 0,
                "eval_breakdown": {"fsm_failed": False, "budget_exhausted": False, "termination_reason": "completed"},
                "turns": [{"assistant_content": "done", "tool_calls": []}],
            }
            bad_rescues = [
                # Skeletal (empty turns)
                {**valid_rescue, "record_id": "res_skeletal", "turns": []},
                # Wrong partition
                {**valid_rescue, "record_id": "res_wrong_part", "task_id": other_tid, "instruction": other_instr},
                # Quarantined
                {**valid_rescue, "record_id": "res_quar", "task_id": "ic_ctf_005"},
                # Uncertified
                {**valid_rescue, "record_id": "res_uncert", "task_id": "unknown_tid"},
                # Forged domain_verification with failing reward
                {**valid_rescue, "record_id": "res_forged_dv", "benchmark_reward": 0.0, "domain_verification": "reward_verified"},
                # Nonzero exit code
                {**valid_rescue, "record_id": "res_exit1", "exit_code": 1},
                # Missing exit_code (must NOT synthesize exit_code=0 from termination_reason=completed)
                {k: v for k, v in {**valid_rescue, "record_id": "res_no_exit"}.items() if k != "exit_code"},
            ]
            rescue_path = root / "rescue.jsonl"
            rescue_path.write_text(
                "\n".join(json.dumps(r) for r in [*bad_rescues, valid_rescue]) + "\n",
                encoding="utf-8",
            )

            seen_cmds: list[list[str]] = []

            def fake_runner(cmd: list[str]) -> None:
                seen_cmds.append(cmd)
                out_dir = Path(cmd[cmd.index("--output-dir") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                is_b1 = "--eval-skill-version" in cmd
                roll = _make_rollout(
                    fit_tid,
                    fit_instr,
                    model="qwen2.5-1.5b",
                    adapter_id="cand_v1",
                    reward=(1.0 if is_b1 else 0.0),
                    is_b1=is_b1,
                    ver_id=ver_id,
                    expected_hash=expected_hash,
                )
                (out_dir / f"{fit_tid}.json").write_text(json.dumps(roll), encoding="utf-8")

            adapter_sha = "a" * 64
            tool_digest = "b" * 64
            m = collect_paired_rollouts(
                src_data_dir=src,
                target_skill_version=ver_id,
                train_manifest_path=manifest_path,
                out_dir=root / "out",
                base_url="http://127.0.0.1:15432/v1",
                model="qwen2.5-1.5b",
                adapter_id="cand_v1",
                adapter_sha256=adapter_sha,
                swe_sandbox_image="bob/swe:v1",
                reasoning_budget_tokens=1024,
                tool_schema_digest=tool_digest,
                task_ids=[fit_tid],
                rescue_records_jsonl=rescue_path,
                max_rescue_fraction=0.5,
                runner_exec=fake_runner,
                repo_root=root,
            )
            # Flags forwarded to both runner invocations.
            for cmd in seen_cmds:
                self.assertIn("--swe-sandbox-image", cmd)
                self.assertIn("bob/swe:v1", cmd)
                self.assertIn("--reasoning-budget-tokens", cmd)
                self.assertIn("1024", cmd)

            self.assertEqual(m["decoding_config"], {"mode": "server_default"})
            self.assertEqual(m["adapter_sha256"], adapter_sha)
            self.assertEqual(m["sandbox_image"], "bob/swe:v1")
            self.assertEqual(m["reasoning_budget_tokens"], 1024)
            self.assertEqual(m["tool_schema_digest"], tool_digest)
            self.assertEqual(len(m["policy_digest"]), 64)
            self.assertEqual(m["paired_outcome_counts"], {"skill_improved": 1})
            self.assertEqual(m["collected_count"], 2)
            self.assertEqual(m["rescue_count"], 1)

            recs = [json.loads(line) for line in (root / "out" / "collected_records.jsonl").read_text().splitlines()]
            local_rec = next(r for r in recs if r["source_cohort"] == "local_verified")
            self.assertIsNone(local_rec["rl_provenance"]["token_ids"])
            self.assertIsNone(local_rec["rl_provenance"]["behavior_logprobs"])
            self.assertEqual(local_rec["rl_provenance"]["skill_version_id"], ver_id)
            self.assertEqual(local_rec["rl_provenance"]["exposure_mode"], "eval_skill_injected")
            self.assertEqual(local_rec["rl_provenance"]["policy_digest"], m["policy_digest"])
            self.assertEqual(local_rec["rl_provenance"]["tool_schema_digest"], tool_digest)
            self.assertEqual(local_rec["rl_provenance"]["sandbox_image"], "bob/swe:v1")
            self.assertEqual(local_rec["rl_provenance"]["adapter_sha256"], adapter_sha)

            rescue_rec = next(r for r in recs if r["source_cohort"] == "historical_rescue")
            self.assertEqual(rescue_rec["record_id"], "res_valid")
            self.assertEqual(rescue_rec["group_id"], cert["assignments"][fit_tid]["group_id"])
            self.assertEqual(rescue_rec["domain_verification"], "reward_verified")

    def test_negative_guards_partition_adapter_exposure_routing_and_b0_unverifiable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            ver_id, expected_hash = _create_seed_db(src)
            manifest_path, _cert, fit_tid, fit_instr, _other_tid, _other_instr = _make_manifest_and_cert(root)

            def _run(name: str, mutate_b0=None, mutate_b1=None, **kwargs):
                def _exec(cmd: list[str]) -> None:
                    out_dir = Path(cmd[cmd.index("--output-dir") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    is_b1 = "--eval-skill-version" in cmd
                    roll = _make_rollout(
                        fit_tid, fit_instr, reward=(1.0 if is_b1 else 0.0),
                        is_b1=is_b1, ver_id=ver_id, expected_hash=expected_hash,
                    )
                    if not is_b1 and mutate_b0:
                        mutate_b0(roll)
                    if is_b1 and mutate_b1:
                        mutate_b1(roll)
                    (out_dir / f"{fit_tid}.json").write_text(json.dumps(roll), encoding="utf-8")

                kwargs.setdefault("tool_schema_digest", "b" * 64)
                return collect_paired_rollouts(
                    src_data_dir=src,
                    target_skill_version=ver_id,
                    train_manifest_path=manifest_path,
                    out_dir=root / f"out_{name}",
                    base_url="http://127.0.0.1:15432/v1",
                    model="qwen2.5-1.5b",
                    task_ids=[fit_tid],
                    runner_exec=_exec,
                    repo_root=root,
                    **kwargs,
                )

            # Non-train_fit partition rejected by default.
            with self.assertRaises(ValueError):
                _run("nonfit", partition="train_dev")

            # Non-base adapter_id requires 64-char hex adapter_sha256.
            with self.assertRaises(ValueError):
                _run("bad_adapter_sha", adapter_id="cand_v2", adapter_sha256="not-a-sha")

            # Unsupported decoding_config override rejected.
            with self.assertRaises(ValueError):
                _run("bad_decode", decoding_config={"temperature": 0.7})

            # Missing/invalid tool_schema_digest rejected.
            with self.assertRaises(ValueError):
                _run("no_tool_digest", tool_schema_digest=None)

            # Empty B0 skill_exposure fails closed.
            with self.assertRaises(RuntimeError):
                _run("b0_empty_exp", mutate_b0=lambda r: r.__setitem__("skill_exposure", {}))

            # Unknown B0 exposure_mode fails closed.
            with self.assertRaises(RuntimeError):
                _run("b0_unknown_mode", mutate_b0=lambda r: r["skill_exposure"].__setitem__("exposure_mode", "mystery"))

            # B0 context_manifest carrying eval_skill injection fails closed.
            def _inject_b0_cm(r: dict) -> None:
                r["trajectory"]["events"][0]["payload"]["context_manifest"] = {
                    "skill_versions": [],
                    "eval_skill": {"version_id": ver_id},
                }

            with self.assertRaises(RuntimeError):
                _run("b0_cm_eval_skill", mutate_b0=_inject_b0_cm)

            # Missing B0 skill_exposure fails closed.
            with self.assertRaises(RuntimeError):
                _run("b0_missing_exp", mutate_b0=lambda r: r.pop("skill_exposure"))

            # B0 leak via forbidden_skill_leaked fails closed.
            with self.assertRaises(RuntimeError):
                _run("b0_leak", mutate_b0=lambda r: r["skill_exposure"].__setitem__("forbidden_skill_leaked", True))

            # B0 leak via loaded_skill_versions fails closed.
            with self.assertRaises(RuntimeError):
                _run("b0_loaded", mutate_b0=lambda r: r["skill_exposure"].__setitem__("loaded_skill_versions", [ver_id]))

            # B1 missing canonical_skill_free_system_prompt fails closed.
            def _drop_canonical(r: dict) -> None:
                r["trajectory"]["events"][0]["payload"]["context_manifest"]["eval_skill"].pop("canonical_skill_free_system_prompt")

            with self.assertRaises(RuntimeError):
                _run("b1_no_canon", mutate_b1=_drop_canonical)

            # B1 mismatched skill content hash fails closed.
            with self.assertRaises(RuntimeError):
                _run("b1_bad_hash", mutate_b1=lambda r: r["skill_exposure"].__setitem__("injected_skill_content_hash", "f" * 64))

            # Observed model mismatch fails closed.
            def _wrong_model(r: dict) -> None:
                for ev in r["trajectory"]["events"]:
                    if ev["event_type"] == "model_route":
                        ev["payload"]["model"] = "other-model"
                    if ev["event_type"] == "llm_response":
                        ev["payload"]["model"] = "other-model"

            with self.assertRaises(RuntimeError):
                _run("model_mismatch", mutate_b0=_wrong_model)

            # Stale/mismatched rollout task_id rejected into rejections.
            m_tid = _run("stale_tid", mutate_b1=lambda r: r.__setitem__("task_id", "wrong_task"))
            self.assertEqual(m_tid["collected_count"], 0)
            self.assertEqual(m_tid["rejections"][0]["reason"], "task_id_mismatch")

            # Instruction mismatch rejected into rejections.
            m_ins = _run("stale_instr", mutate_b0=lambda r: r.__setitem__("instruction", "tampered instruction"))
            self.assertEqual(m_ins["collected_count"], 0)
            self.assertTrue(m_ins["rejections"][0]["reason"].startswith("certification_failed:"))

            # Ungraded / budget-exhausted B0 -> b1_verified_b0_unverifiable (NOT skill_improved, NOT collected).
            m_unver = _run("b0_unver", mutate_b0=lambda r: r.__setitem__("grading_status", "ungraded"))
            self.assertEqual(m_unver["paired_outcome_counts"], {"b1_verified_b0_unverifiable": 1})
            self.assertEqual(m_unver["collected_count"], 0)

            def _exhaust_b0(r: dict) -> None:
                r["trajectory"]["trajectory"]["payload"]["eval_breakdown"]["budget_exhausted"] = True

            m_exh = _run("b0_exh", mutate_b0=_exhaust_b0)
            self.assertEqual(m_exh["paired_outcome_counts"], {"b1_verified_b0_unverifiable": 1})
            self.assertEqual(m_exh["collected_count"], 0)

            # Nonzero exit_code or nonfinite reward on B0 -> b1_verified_b0_unverifiable.
            m_exit = _run("b0_exit1", mutate_b0=lambda r: r.__setitem__("exit_code", 1))
            self.assertEqual(m_exit["paired_outcome_counts"], {"b1_verified_b0_unverifiable": 1})
            self.assertEqual(m_exit["collected_count"], 0)

            m_nan = _run("b0_nan", mutate_b0=lambda r: r.__setitem__("benchmark_reward", float("nan")))
            self.assertEqual(m_nan["paired_outcome_counts"], {"b1_verified_b0_unverifiable": 1})
            self.assertEqual(m_nan["collected_count"], 0)

            # SWE-bench-lite task requires concrete swe_sandbox_image.
            swe_manifest = root / "swe_pool.json"
            swe_tasks = [{"task_id": f"swe_{i}", "benchmark": "swe-bench-lite", "instruction": f"fix {i}", "repo": "o/r", "base_commit": "abc"} for i in range(40)]
            swe_manifest.write_text(json.dumps({"manifest_version": "1.0", "tasks": swe_tasks}), encoding="utf-8")
            swe_cert = generate_certificate(swe_manifest)
            swe_fit_tid = next(tid for tid, e in swe_cert["assignments"].items() if e["partition"] == "train_fit")
            with self.assertRaises(ValueError):
                collect_paired_rollouts(
                    src_data_dir=src,
                    target_skill_version=ver_id,
                    train_manifest_path=swe_manifest,
                    out_dir=root / "out_swe_nosandbox",
                    base_url="http://127.0.0.1:15432/v1",
                    model="qwen2.5-1.5b",
                    tool_schema_digest="b" * 64,
                    task_ids=[swe_fit_tid],
                    runner_exec=lambda _cmd: None,
                    repo_root=root,
                )


if __name__ == "__main__":
    unittest.main()
