#!/usr/bin/env python3
"""Unit tests for shared-DB mining, grade feedback injection, and seed freezing in eval/harness."""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import freeze_sleep_seed
import runner


def _create_sample_dm_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE fsm_runs (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        );
        CREATE TABLE fsm_steps (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            iteration INTEGER NOT NULL,
            step_index INTEGER NOT NULL,
            tool_name TEXT NOT NULL,
            args_json TEXT,
            result_json TEXT
        );
        CREATE TABLE fsm_compactions (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            state_json TEXT
        );
        CREATE TABLE agent_trajectories (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            frontend_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            payload BLOB NOT NULL,
            r_eval REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'staged',
            revision INTEGER NOT NULL DEFAULT 1,
            consolidation_status TEXT NOT NULL DEFAULT 'pending',
            consolidation_attempts INTEGER NOT NULL DEFAULT 0,
            consolidation_last_error TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE agent_trajectory_events (
            id TEXT PRIMARY KEY,
            trajectory_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            generation INTEGER NOT NULL,
            iteration INTEGER NOT NULL,
            phase TEXT NOT NULL,
            step_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            payload BLOB NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE agent_trajectory_feedback (
            id TEXT PRIMARY KEY,
            message_id TEXT NOT NULL UNIQUE,
            trajectory_id TEXT NOT NULL,
            frontend_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            rating REAL NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE knowledge_items (
            id TEXT PRIMARY KEY,
            chat_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            active_version_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE skill_versions (
            id TEXT PRIMARY KEY,
            item_id TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE memory_versions (
            id TEXT PRIMARY KEY,
            item_id TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE memory_episodes (
            id TEXT PRIMARY KEY
        );
        CREATE TABLE sleep_claims (
            chat_key TEXT PRIMARY KEY
        );
        CREATE TABLE watermark (
            id INTEGER PRIMARY KEY,
            last_indexed_seq INTEGER NOT NULL
        );
        CREATE TABLE agent_trajectory_pruned (
            id TEXT PRIMARY KEY
        );
        CREATE TABLE sleep_runs (
            id TEXT PRIMARY KEY
        );
        CREATE TABLE sleep_proposals (
            id TEXT PRIMARY KEY,
            rationale TEXT
        );
        CREATE TABLE sleep_proposal_sources (
            proposal_id TEXT NOT NULL,
            trajectory_id TEXT NOT NULL,
            revision INTEGER NOT NULL
        );
        CREATE TABLE sleep_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE knowledge_tombstones (
            id TEXT PRIMARY KEY
        );
        CREATE TABLE pending_index_deletions (
            namespace TEXT NOT NULL,
            item_id TEXT NOT NULL
        );
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            content TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


class RunnerSleepSupportTest(unittest.TestCase):
    def test_extract_trajectory_excludes_prior_runs_on_shared_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dm_cli.db"
            _create_sample_dm_db(db_path)

            conn = sqlite3.connect(db_path)
            conn.execute("INSERT INTO fsm_runs (id, created_at) VALUES ('run_1', '2026-12-01T00:00:00Z')")
            conn.execute(
                "INSERT INTO fsm_steps (id, run_id, iteration, step_index, tool_name, args_json) VALUES ('s1', 'run_1', 1, 0, 'execute', '{\"cmd\":\"ls\"}')"
            )
            conn.execute(
                "INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, payload, r_eval, created_at) VALUES ('traj_1', 'run_1', 'cli', 'cli', 'cli', 'local', ?, 0.2, '2026-12-01T00:00:01Z')",
                (json.dumps({"id": "traj_1", "active_skills": ["skill_old@1"]}).encode(),),
            )
            conn.commit()
            conn.close()

            pre_runs, pre_trajs = runner.list_db_run_and_traj_ids(db_path)
            self.assertEqual(pre_runs, {"run_1"})
            self.assertEqual(pre_trajs, {"traj_1"})

            conn = sqlite3.connect(db_path)
            conn.execute("INSERT INTO fsm_runs (id, created_at) VALUES ('run_2', '2026-12-01T00:05:00Z')")
            conn.execute(
                "INSERT INTO fsm_steps (id, run_id, iteration, step_index, tool_name, args_json) VALUES ('s2', 'run_2', 1, 0, 'discover_skills', '{}')"
            )
            conn.execute(
                "INSERT INTO fsm_steps (id, run_id, iteration, step_index, tool_name, args_json) VALUES ('s3', 'run_2', 1, 1, 'load_skill', '{\"skill_id\":\"skill_old\"}')"
            )
            conn.execute(
                "INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, payload, r_eval, created_at) VALUES ('traj_2', 'run_2', 'cli', 'cli', 'cli', 'local', ?, 0.4, '2026-12-01T00:05:01Z')",
                (json.dumps({"id": "traj_2", "active_skills": ["skill_old@1"]}).encode(),),
            )
            conn.commit()
            conn.close()

            traj = runner.extract_trajectory_from_db(db_path, exclude_run_ids=pre_runs)
            self.assertEqual(traj["run"]["id"], "run_2")
            self.assertEqual(traj["trajectory"]["id"], "traj_2")
            self.assertEqual(len(traj["steps"]), 2)

            km = runner.extract_task_knowledge_metrics(traj)
            self.assertEqual(km["discover_skills_calls"], 1)
            self.assertEqual(km["load_skill_calls"], 1)
            self.assertEqual(km["active_skills_count"], 1)

    def test_inject_grade_feedback_updates_revision_and_redacts_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dm_cli.db"
            _create_sample_dm_db(db_path)

            conn = sqlite3.connect(db_path)
            conn.execute("INSERT INTO fsm_runs (id, created_at) VALUES ('run_2', '2026-12-01T00:05:00Z')")
            conn.execute(
                "INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, payload, r_eval, revision, consolidation_status, consolidation_attempts, consolidation_last_error, created_at) "
                "VALUES ('traj_2', 'run_2', 'cli', 'cli', 'cli', 'local', ?, 0.2, 1, 'consolidated', 2, 'old err', '2026-12-01T00:05:01Z')",
                (json.dumps({"id": "traj_2", "r_eval": 0.2, "eval_breakdown": {"total_tool_calls": 1}}).encode(),),
            )
            conn.commit()
            conn.close()

            task = {
                "task_id": "ic_ctf_999",
                "benchmark": "intercode-ctf",
                "gold_flag": "picoCTF{secret_flag_123}",
            }
            grade_res = {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": "Flag missing: expected picoCTF{secret_flag_123} in stdout",
            }

            tid = runner.inject_grade_feedback(db_path, task, grade_res, exclude_traj_ids=set())
            self.assertEqual(tid, "traj_2")

            # Idempotent second call must not increment revision again or duplicate feedback row.
            tid2 = runner.inject_grade_feedback(db_path, task, grade_res, exclude_traj_ids=set())
            self.assertEqual(tid2, "traj_2")

            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM agent_trajectories WHERE id = 'traj_2'").fetchone()
            self.assertEqual(row["revision"], 2)
            self.assertEqual(row["status"], "staged")
            self.assertEqual(row["consolidation_status"], "pending")
            self.assertEqual(row["consolidation_attempts"], 0)
            self.assertEqual(row["consolidation_last_error"], "")
            self.assertLessEqual(row["r_eval"], -1.0)

            payload = json.loads(row["payload"].decode())
            self.assertEqual(payload["revision"], 2)
            self.assertTrue(payload["eval_breakdown"]["has_user_feedback"])
            self.assertEqual(payload["eval_breakdown"]["user_feedback"], -1.0)
            self.assertNotIn("secret_flag_123", payload["eval_breakdown"]["feedback_note"])
            self.assertIn("[REDACTED]", payload["eval_breakdown"]["feedback_note"])

            fb_count = conn.execute("SELECT COUNT(*) FROM agent_trajectory_feedback").fetchone()[0]
            self.assertEqual(fb_count, 1)
            conn.close()

    def test_sanitize_feedback_note_redacts_quoted_oracle_and_target_snippets(self):
        bash_note = runner.sanitize_feedback_note(
            {"task_id": "ic_bash_1", "benchmark": "intercode-bash"},
            {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": "Oracle answer 'ff31e93aa9a1ea5abe5ab23a8b8fe6c1...' missing in stdout",
            },
        )
        self.assertIn("Oracle answer '[REDACTED]'", bash_note)
        self.assertNotIn("ff31e93aa9a1ea5abe5ab23a8b8fe6c1", bash_note)

        frames_note = runner.sanitize_feedback_note(
            {"task_id": "frames_1", "benchmark": "frames", "gold_answer": "4"},
            {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": "Numeric token '4' not found; Target 'jane ballou' missing",
            },
        )
        self.assertIn("Numeric token '[REDACTED]'", frames_note)
        self.assertIn("Target '[REDACTED]'", frames_note)
        self.assertNotIn("jane ballou", frames_note)

        bash_num_note = runner.sanitize_feedback_note(
            {"task_id": "ic_bash_2", "benchmark": "intercode-bash"},
            {
                "benchmark_reward": 0.0,
                "grading_status": "graded",
                "eval_details": "Oracle number '30' missing; Path targets mismatch (missing: ['7.66667'], extra: ['a.txt']); Modified file 'foo.py' content hash mismatch",
            },
        )
        self.assertIn("Oracle number '[REDACTED]'", bash_num_note)
        self.assertIn("missing: [REDACTED]", bash_num_note)
        self.assertIn("extra: [REDACTED]", bash_num_note)
        self.assertIn("Modified file '[REDACTED]'", bash_num_note)
        self.assertNotIn("'30'", bash_num_note)
        self.assertNotIn("7.66667", bash_num_note)
        self.assertNotIn("foo.py", bash_num_note)

    def test_main_mutual_exclusion_and_quarantine_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "train_manifest.json"
            manifest.write_text(json.dumps({
                "tasks": [
                    {"task_id": "ic_ctf_005", "benchmark": "intercode-ctf", "instruction": "q1"},
                    {"task_id": "ic_ctf_068", "benchmark": "intercode-ctf", "instruction": "q2"},
                    {"task_id": "ic_bash_001", "benchmark": "intercode-bash", "instruction": "ok"},
                ]
            }))
            shared_dir = Path(tmp) / "shared"
            seed_dir = Path(tmp) / "seed"
            seed_dir.mkdir()

            # Mutually exclusive shared + seed exits 2.
            argv_conflict = [
                "runner.py", str(manifest),
                "--shared-data-dir", str(shared_dir),
                "--seed-data-dir", str(seed_dir),
            ]
            with mock.patch.object(runner.sys, "argv", argv_conflict), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main()
                self.assertEqual(ctx.exception.code, 2)

            # Shared mode excludes quarantined tasks ic_ctf_005 & ic_ctf_068 and defaults inject_grade_feedback=True.
            argv_shared = [
                "runner.py", str(manifest),
                "--shared-data-dir", str(shared_dir),
                "--output-dir", str(Path(tmp) / "out"),
                "--embedding-model", "none",
            ]
            with (
                mock.patch.object(runner.sys, "argv", argv_shared),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    runner,
                    "run_single_task",
                    return_value={
                        "task_id": "ic_bash_001",
                        "benchmark": "intercode-bash",
                        "grading_status": "graded",
                        "benchmark_reward": 1.0,
                        "knowledge_metrics": {"discover_skills_calls": 1, "load_skill_calls": 1, "active_skills_count": 1},
                    },
                ) as run_task,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.main()

            run_task.assert_called_once()
            self.assertEqual(run_task.call_args.args[0]["task_id"], "ic_bash_001")
            self.assertEqual(run_task.call_args.kwargs["shared_data_dir"], shared_dir.resolve())
            self.assertTrue(run_task.call_args.kwargs["inject_grade_feedback_flag"])
            self.assertEqual(run_task.call_args.kwargs["embedding_model"], "none")

            summary = json.loads((Path(tmp) / "out" / "summary.json").read_text())
            self.assertEqual(summary["total_tasks"], 1)
            self.assertEqual(summary["knowledge_metrics"]["tasks_discovering_skills"], 1)
            self.assertEqual(summary["knowledge_metrics"]["tasks_loading_skills"], 1)

    def test_freeze_sleep_seed_and_snapshot_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            seed_dir = Path(tmp) / "seed"
            eval_dir = Path(tmp) / "eval_data"
            src_dir.mkdir()
            src_db = src_dir / "dm_cli.db"
            _create_sample_dm_db(src_db)

            conn = sqlite3.connect(src_db)
            conn.execute("INSERT INTO fsm_runs (id, created_at) VALUES ('run_1', '2026-12-01T00:00:00Z')")
            conn.execute("INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, payload, r_eval, created_at) VALUES ('t1', 'run_1', 'cli', 'cli', 'cli', 'local', X'7B7D', 0.0, '2026-12-01T00:00:01Z')")
            conn.execute("INSERT INTO agent_trajectory_pruned (id) VALUES ('t_pruned')")
            conn.execute("INSERT INTO sleep_runs (id) VALUES ('sr_1')")
            conn.execute("INSERT INTO sleep_proposals (id, rationale) VALUES ('sp_1', 'train failure rationale')")
            conn.execute("INSERT INTO sleep_proposal_sources (proposal_id, trajectory_id, revision) VALUES ('sp_1', 't1', 1)")
            conn.execute("INSERT INTO sleep_state (key, value) VALUES ('cursor', '42')")
            conn.execute("INSERT INTO knowledge_tombstones (id) VALUES ('kt_1')")
            conn.execute("INSERT INTO pending_index_deletions (namespace, item_id) VALUES ('dm_skills', 'skill_disabled@1')")
            conn.execute("INSERT INTO knowledge_items (id, chat_id, user_id, kind, status, active_version_id, created_at, updated_at) VALUES ('skill_1', 'cli', 'local', 'skill', 'active', 'skill_1@1', 1, 1)")
            conn.execute("INSERT INTO knowledge_items (id, chat_id, user_id, kind, status, active_version_id, created_at, updated_at) VALUES ('skill_disabled', 'cli', 'local', 'skill', 'disabled', 'skill_disabled@1', 1, 1)")
            conn.execute("INSERT INTO skill_versions (id, item_id, status) VALUES ('skill_1@0', 'skill_1', 'approved')")
            conn.execute("INSERT INTO skill_versions (id, item_id, status) VALUES ('skill_1@1', 'skill_1', 'approved')")
            conn.execute("INSERT INTO skill_versions (id, item_id, status) VALUES ('skill_1@2', 'skill_1', 'proposed')")
            conn.execute("INSERT INTO skill_versions (id, item_id, status) VALUES ('skill_disabled@1', 'skill_disabled', 'approved')")
            conn.execute("INSERT INTO knowledge_items (id, chat_id, user_id, kind, status, active_version_id, created_at, updated_at) VALUES ('mem_1', 'cli', 'local', 'memory', 'active', 'mem_1@1', 1, 1)")
            conn.execute("INSERT INTO memory_versions (id, item_id, status) VALUES ('mem_1@0', 'mem_1', 'approved')")
            conn.execute("INSERT INTO memory_versions (id, item_id, status) VALUES ('mem_1@1', 'mem_1', 'approved')")
            conn.execute("INSERT INTO watermark (id, last_indexed_seq) VALUES (1, 42)")
            conn.execute("INSERT INTO sessions (id) VALUES ('memory:global:dm_skills'), ('memory:global:dm_memories'), ('memory:global:episode'), ('memory:session:cli')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('chunk_1', 'cli', 'secret train text')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('msg_raw', 'memory:session:cli', 'raw session note')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('episode:e1', 'memory:global:episode', 'train episode')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('skill_1@0', 'memory:global:dm_skills', 'Skill: superseded')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('skill_1@1', 'memory:global:dm_skills', 'Skill: test')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('skill_disabled@1', 'memory:global:dm_skills', 'Skill: disabled')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('mem_1@0', 'memory:global:dm_memories', 'Memory: stale')")
            conn.execute("INSERT INTO messages (id, session_id, content) VALUES ('mem_1@1', 'memory:global:dm_memories', 'Memory: train fact')")
            conn.commit()
            conn.close()

            summary = freeze_sleep_seed.freeze_seed_dir(src_dir, seed_dir, keep_memories=False)
            self.assertEqual(summary["active_skills"], 1)
            self.assertEqual(summary["indexed_skills"], 1)
            self.assertEqual(summary["active_memories"], 0)
            self.assertEqual(summary["indexed_memories"], 0)

            runner.seed_data_dir_from_snapshot(seed_dir, eval_dir)
            copied_db = eval_dir / "dm_cli.db"
            self.assertTrue(copied_db.exists())

            conn2 = sqlite3.connect(copied_db)
            for empty_tbl in (
                "agent_trajectories",
                "agent_trajectory_pruned",
                "fsm_runs",
                "sleep_runs",
                "sleep_proposals",
                "sleep_proposal_sources",
                "sleep_state",
                "knowledge_tombstones",
                "pending_index_deletions",
            ):
                self.assertEqual(conn2.execute(f"SELECT COUNT(*) FROM {empty_tbl}").fetchone()[0], 0)
            self.assertEqual(conn2.execute("SELECT last_indexed_seq FROM watermark WHERE id = 1").fetchone()[0], 0)
            self.assertEqual(conn2.execute("SELECT COUNT(*) FROM skill_versions").fetchone()[0], 2)
            msgs = [r[0] for r in conn2.execute("SELECT id FROM messages").fetchall()]
            self.assertEqual(msgs, ["skill_1@1"])
            conn2.close()

            # keep_memories=True preserves only active approved skill + active approved memory rows.
            seed_with_mem = Path(tmp) / "seed_mem"
            summary_mem = freeze_sleep_seed.freeze_seed_dir(src_dir, seed_with_mem, keep_memories=True)
            self.assertEqual(summary_mem["active_skills"], 1)
            self.assertEqual(summary_mem["indexed_skills"], 1)
            self.assertEqual(summary_mem["active_memories"], 1)
            self.assertEqual(summary_mem["indexed_memories"], 1)
            conn3 = sqlite3.connect(seed_with_mem / "dm_cli.db")
            msgs_mem = sorted(r[0] for r in conn3.execute("SELECT id FROM messages").fetchall())
            self.assertEqual(msgs_mem, ["mem_1@1", "skill_1@1"])
            conn3.close()


if __name__ == "__main__":
    unittest.main()
