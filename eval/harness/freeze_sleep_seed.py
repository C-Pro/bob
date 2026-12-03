#!/usr/bin/env python3
"""
freeze_sleep_seed.py
Creates a clean held-out seed data_dir from a sleep-mined training data_dir.
Preserves approved procedural skills (and optionally memories) plus their CortexDB
indexes while stripping raw train transcripts, trajectories, FSM runs, episodes,
and pending/unapproved noise so held-out tasks cannot leak training conversations.
"""

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

try:
    from eval.harness.runner import backup_sqlite_db
except ImportError:
    from runner import backup_sqlite_db


def _table_names(cur: sqlite3.Cursor) -> set[str]:
    return {
        row[0]
        for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }


def freeze_seed_dir(
    src_data_dir: Path,
    dst_seed_dir: Path,
    keep_memories: bool = False,
    keep_pending: bool = False,
) -> dict:
    src_db = Path(src_data_dir) / "dm_cli.db"
    if not src_db.exists():
        raise FileNotFoundError(f"Source dm_cli.db not found in {src_data_dir}")

    dst_seed_dir = Path(dst_seed_dir)
    if dst_seed_dir.resolve() == Path(src_data_dir).resolve():
        raise ValueError("dst_seed_dir must differ from src_data_dir")

    if dst_seed_dir.exists():
        shutil.rmtree(dst_seed_dir)
    dst_seed_dir.mkdir(parents=True, exist_ok=True)

    dst_db = dst_seed_dir / "dm_cli.db"
    if not backup_sqlite_db(src_db, dst_db):
        raise RuntimeError(f"Failed to back up {src_db} to {dst_db}")

    conn = sqlite3.connect(dst_db, timeout=30.0)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        tables = _table_names(cur)

        strip_tables = (
            "sleep_proposal_sources",
            "sleep_proposals",
            "sleep_runs",
            "sleep_state",
            "knowledge_tombstones",
            "agent_trajectory_events",
            "agent_trajectory_feedback",
            "agent_trajectory_pruned",
            "agent_trajectories",
            "fsm_steps",
            "fsm_compactions",
            "fsm_runs",
            "memory_episodes",
            "sleep_claims",
            "pending_index_deletions",
        )
        for tbl in strip_tables:
            if tbl in tables:
                cur.execute(f"DELETE FROM {tbl}")  # nosemgrep

        if "watermark" in tables:
            cur.execute("UPDATE watermark SET last_indexed_seq = 0")

        if not keep_memories:
            if "memory_versions" in tables:
                cur.execute("DELETE FROM memory_versions")
            if "knowledge_items" in tables:
                cur.execute("DELETE FROM knowledge_items WHERE kind = 'memory'")

        if not keep_pending and "knowledge_items" in tables:
            cur.execute("DELETE FROM knowledge_items WHERE status != 'active'")
            if "skill_versions" in tables:
                cur.execute(
                    "DELETE FROM skill_versions WHERE status != 'approved' "
                    "OR item_id NOT IN (SELECT id FROM knowledge_items WHERE kind = 'skill')"
                )
            if keep_memories and "memory_versions" in tables:
                cur.execute(
                    "DELETE FROM memory_versions WHERE status != 'approved' "
                    "OR item_id NOT IN (SELECT id FROM knowledge_items WHERE kind = 'memory')"
                )

        if "messages" in tables:
            if "knowledge_items" in tables:
                if keep_pending and "skill_versions" in tables:
                    allowed_skill_ids = "SELECT id FROM skill_versions"
                else:
                    allowed_skill_ids = (
                        "SELECT active_version_id FROM knowledge_items "
                        "WHERE kind = 'skill' AND status = 'active' AND active_version_id IS NOT NULL"
                    )
                if keep_memories:
                    if keep_pending and "memory_versions" in tables:
                        allowed_mem_ids = "SELECT id FROM memory_versions"
                    else:
                        allowed_mem_ids = (
                            "SELECT active_version_id FROM knowledge_items "
                            "WHERE kind = 'memory' AND status = 'active' AND active_version_id IS NOT NULL"
                        )
                    cur.execute(
                        f"DELETE FROM messages WHERE NOT ("  # nosemgrep
                        f"(session_id = 'memory:global:dm_skills' AND id IN ({allowed_skill_ids})) "
                        f"OR (session_id = 'memory:global:dm_memories' AND id IN ({allowed_mem_ids}))"
                        f")"
                    )
                else:
                    cur.execute(
                        f"DELETE FROM messages WHERE NOT ("  # nosemgrep
                        f"session_id = 'memory:global:dm_skills' AND id IN ({allowed_skill_ids})"
                        f")"
                    )
            else:
                cur.execute(
                    "DELETE FROM messages WHERE id LIKE 'chunk_%' OR session_id = 'memory:global:episode'"
                )
                if not keep_memories:
                    cur.execute("DELETE FROM messages WHERE session_id = 'memory:global:dm_memories'")

        if "sessions" in tables and "messages" in tables:
            cur.execute(
                "DELETE FROM sessions WHERE id NOT IN (SELECT DISTINCT session_id FROM messages)"
            )

        active_skills = 0
        active_memories = 0
        indexed_skills = 0
        indexed_memories = 0
        if "knowledge_items" in tables:
            active_skills = cur.execute(
                "SELECT COUNT(*) FROM knowledge_items WHERE kind = 'skill' AND status = 'active'"
            ).fetchone()[0]
            active_memories = cur.execute(
                "SELECT COUNT(*) FROM knowledge_items WHERE kind = 'memory' AND status = 'active'"
            ).fetchone()[0]
        if "messages" in tables:
            indexed_skills = cur.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = 'memory:global:dm_skills'"
            ).fetchone()[0]
            indexed_memories = cur.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = 'memory:global:dm_memories'"
            ).fetchone()[0]

        conn.commit()
        cur.execute("VACUUM")
        return {
            "dst_db": str(dst_db),
            "active_skills": int(active_skills),
            "active_memories": int(active_memories),
            "indexed_skills": int(indexed_skills),
            "indexed_memories": int(indexed_memories),
            "keep_memories": bool(keep_memories),
            "keep_pending": bool(keep_pending),
        }
    finally:
        conn.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze a sleep-mined data_dir into a clean held-out seed snapshot."
    )
    parser.add_argument("src_data_dir", type=Path, help="Source data_dir containing dm_cli.db")
    parser.add_argument("dst_seed_dir", type=Path, help="Output seed data_dir")
    parser.add_argument(
        "--keep-memories",
        action="store_true",
        help="Preserve approved structured memories in addition to approved skills",
    )
    parser.add_argument(
        "--keep-pending",
        action="store_true",
        help="Preserve pending/non-active skill or memory items (default: active only)",
    )
    args = parser.parse_args(argv)

    summary = freeze_seed_dir(
        args.src_data_dir,
        args.dst_seed_dir,
        keep_memories=args.keep_memories,
        keep_pending=args.keep_pending,
    )
    print(
        f"Seed frozen at {summary['dst_db']}: "
        f"skills={summary['active_skills']} (indexed={summary['indexed_skills']}), "
        f"memories={summary['active_memories']} (indexed={summary['indexed_memories']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
