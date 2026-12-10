package sleep

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
)

// SleepSchemaSQL defines the per-chat SQLite tables used by the Phase 2 non-parametric sleep engine.
const SleepSchemaSQL = `
CREATE TABLE IF NOT EXISTS sleep_runs (
	id TEXT PRIMARY KEY,
	frontend_id TEXT NOT NULL,
	chat_id TEXT NOT NULL,
	actor_id TEXT NOT NULL DEFAULT '',
	trigger TEXT NOT NULL,
	dry_run INTEGER NOT NULL DEFAULT 0,
	started_at INTEGER NOT NULL,
	finished_at INTEGER,
	status TEXT NOT NULL,
	trajectories_scanned INTEGER NOT NULL DEFAULT 0,
	trajectories_consolidated INTEGER NOT NULL DEFAULT 0,
	trajectories_skipped INTEGER NOT NULL DEFAULT 0,
	skills_proposed INTEGER NOT NULL DEFAULT 0,
	skill_revisions_proposed INTEGER NOT NULL DEFAULT 0,
	memories_expired INTEGER NOT NULL DEFAULT 0,
	duplicates_flagged INTEGER NOT NULL DEFAULT 0,
	episodes_pruned INTEGER NOT NULL DEFAULT 0,
	summary_json TEXT NOT NULL DEFAULT '{}',
	error TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_sleep_runs_chat_actor
	ON sleep_runs (chat_id, actor_id, started_at DESC);

CREATE TABLE IF NOT EXISTS sleep_proposals (
	id TEXT PRIMARY KEY,
	op_key TEXT NOT NULL UNIQUE,
	sleep_run_id TEXT NOT NULL REFERENCES sleep_runs(id) ON DELETE CASCADE,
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

CREATE INDEX IF NOT EXISTS idx_sleep_proposals_version
	ON sleep_proposals (version_id);

CREATE INDEX IF NOT EXISTS idx_sleep_proposals_run
	ON sleep_proposals (sleep_run_id);

CREATE TABLE IF NOT EXISTS sleep_proposal_sources (
	proposal_id TEXT NOT NULL REFERENCES sleep_proposals(id) ON DELETE CASCADE,
	trajectory_id TEXT NOT NULL,
	revision INTEGER NOT NULL,
	PRIMARY KEY (trajectory_id, revision)
);

CREATE TABLE IF NOT EXISTS sleep_claims (
	chat_key TEXT PRIMARY KEY,
	owner_id TEXT NOT NULL,
	expires_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sleep_state (
	key TEXT PRIMARY KEY,
	value TEXT NOT NULL,
	updated_at INTEGER NOT NULL
);
`

// EnsureSleepSchema initializes sleep_runs, sleep_proposals, sleep_proposal_sources, sleep_claims, and sleep_state.
func EnsureSleepSchema(ctx context.Context, db *sql.DB) error {
	if db == nil {
		return errors.New("database connection is nil")
	}

	var lastErr error
	for attempt := 0; attempt < 5; attempt++ {
		if attempt > 0 {
			timer := time.NewTimer(time.Duration(15*attempt*attempt) * time.Millisecond)
			select {
			case <-ctx.Done():
				timer.Stop()
				return ctx.Err()
			case <-timer.C:
			}
		}

		if _, err := db.ExecContext(ctx, "PRAGMA foreign_keys = ON;"); err != nil {
			lastErr = fmt.Errorf("failed to enable foreign keys: %w", err)
			if isBusyErr(err) {
				continue
			}
			return lastErr
		}
		if _, err := db.ExecContext(ctx, SleepSchemaSQL); err != nil {
			lastErr = fmt.Errorf("failed to apply sleep schema: %w", err)
			if isBusyErr(err) {
				continue
			}
			return lastErr
		}
		return nil
	}
	return lastErr
}

func openReadOnlyDB(dbPath string) (*sql.DB, bool, error) {
	if strings.TrimSpace(dbPath) == "" {
		return nil, false, nil
	}
	fi, err := os.Stat(dbPath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	if fi.Size() == 0 {
		return nil, false, nil
	}
	dsn := fmt.Sprintf("file:%s?mode=ro&_pragma=busy_timeout(5000)", dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, false, err
	}
	return db, true, nil
}

func tableExists(ctx context.Context, db *sql.DB, tableName string) (bool, error) {
	if db == nil {
		return false, nil
	}
	var exists int
	err := db.QueryRowContext(ctx, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", tableName).Scan(&exists)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return exists == 1, nil
}

func tableExistsTx(ctx context.Context, tx *sql.Tx, tableName string) (bool, error) {
	if tx == nil {
		return false, nil
	}
	var exists int
	err := tx.QueryRowContext(ctx, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", tableName).Scan(&exists)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return exists == 1, nil
}

func columnExists(ctx context.Context, db *sql.DB, tableName, colName string) (bool, error) {
	if db == nil {
		return false, nil
	}
	var exists int
	err := db.QueryRowContext(ctx, "SELECT 1 FROM pragma_table_info(?) WHERE name = ? LIMIT 1", tableName, colName).Scan(&exists)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return exists == 1, nil
}

func isBusyErr(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "busy") || strings.Contains(msg, "locked")
}

func withRetryTx(ctx context.Context, db *sql.DB, fn func(tx *sql.Tx) error) error {
	if db == nil {
		return errors.New("database connection is nil")
	}
	var lastErr error
	for attempt := 0; attempt < 5; attempt++ {
		if attempt > 0 {
			timer := time.NewTimer(time.Duration(15*attempt*attempt) * time.Millisecond)
			select {
			case <-ctx.Done():
				timer.Stop()
				return ctx.Err()
			case <-timer.C:
			}
		}

		tx, err := db.BeginTx(ctx, nil)
		if err != nil {
			lastErr = err
			if isBusyErr(err) {
				continue
			}
			return err
		}

		err = fn(tx)
		if err != nil {
			_ = tx.Rollback()
			lastErr = err
			if isBusyErr(err) {
				continue
			}
			return err
		}

		if err := tx.Commit(); err != nil {
			lastErr = err
			if isBusyErr(err) {
				continue
			}
			return err
		}
		return nil
	}
	return lastErr
}
