package trajectory

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
	"time"
)

// SchemaSQL contains DDL statements for trajectory tables and indexes.
const SchemaSQL = `
CREATE TABLE IF NOT EXISTS agent_trajectory_events (
    id TEXT PRIMARY KEY,
    trajectory_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 1,
    iteration INTEGER NOT NULL,
    phase TEXT NOT NULL DEFAULT 'loop',
    step_id TEXT NOT NULL DEFAULT '',
    attempt INTEGER NOT NULL DEFAULT 1,
    event_type TEXT NOT NULL,
    payload BLOB NOT NULL,
    created_at DATETIME NOT NULL,
    CONSTRAINT uq_trajectory_events UNIQUE (run_id, generation, iteration, phase, step_id, attempt, event_type)
);

CREATE INDEX IF NOT EXISTS idx_trajectory_events_traj
    ON agent_trajectory_events (trajectory_id, created_at ASC);

CREATE TABLE IF NOT EXISTS agent_trajectories (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    frontend_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    execution_kind TEXT NOT NULL DEFAULT 'interactive',
    privacy_level TEXT NOT NULL DEFAULT 'private',
    export_approved INTEGER NOT NULL DEFAULT 0,
    generation INTEGER NOT NULL DEFAULT 1,
    payload BLOB NOT NULL,
    r_eval REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'staged',
    revision INTEGER NOT NULL DEFAULT 1,
    exported_revision INTEGER NOT NULL DEFAULT 0,
    created_at DATETIME NOT NULL,
    completed_at DATETIME NOT NULL,
    eligible_at DATETIME NOT NULL,
    exported_at DATETIME
);

CREATE INDEX IF NOT EXISTS idx_trajectories_export 
    ON agent_trajectories (status, eligible_at) 
    WHERE status = 'staged';

CREATE INDEX IF NOT EXISTS idx_trajectories_session 
    ON agent_trajectories (frontend_id, session_id, scope_id, completed_at DESC);

CREATE TABLE IF NOT EXISTS agent_trajectory_feedback (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL UNIQUE,
    trajectory_id TEXT NOT NULL REFERENCES agent_trajectories(id) ON DELETE CASCADE,
    frontend_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    rating REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trajectory_feedback_target 
    ON agent_trajectory_feedback (trajectory_id, created_at ASC);

CREATE TABLE IF NOT EXISTS agent_trajectory_pruned (
    trajectory_id TEXT PRIMARY KEY,
    pruned_at DATETIME NOT NULL
);
`

type trajectoryColumnMigration struct {
	name string
	ddl  string
}

var trajectoryConsolidationMigrations = []trajectoryColumnMigration{
	{
		name: "consolidated_revision",
		ddl:  "ALTER TABLE agent_trajectories ADD COLUMN consolidated_revision INTEGER NOT NULL DEFAULT 0",
	},
	{
		name: "consolidation_status",
		ddl:  "ALTER TABLE agent_trajectories ADD COLUMN consolidation_status TEXT NOT NULL DEFAULT 'pending'",
	},
	{
		name: "consolidated_at",
		ddl:  "ALTER TABLE agent_trajectories ADD COLUMN consolidated_at DATETIME",
	},
	{
		name: "consolidation_attempts",
		ddl:  "ALTER TABLE agent_trajectories ADD COLUMN consolidation_attempts INTEGER NOT NULL DEFAULT 0",
	},
	{
		name: "consolidation_last_error",
		ddl:  "ALTER TABLE agent_trajectories ADD COLUMN consolidation_last_error TEXT NOT NULL DEFAULT ''",
	},
}

// EnsureSchema creates the trajectory tables and indexes if they do not already exist.
func EnsureSchema(ctx context.Context, db *sql.DB) error {
	if db == nil {
		return fmt.Errorf("database connection is nil")
	}

	if _, err := db.ExecContext(ctx, "PRAGMA foreign_keys = ON;"); err != nil {
		return fmt.Errorf("failed to enable foreign keys: %w", err)
	}

	if _, err := db.ExecContext(ctx, SchemaSQL); err != nil {
		return fmt.Errorf("failed to apply trajectory schema: %w", err)
	}

	existingCols, err := inspectTableColumns(ctx, db, "agent_trajectories")
	if err != nil {
		return fmt.Errorf("failed to inspect agent_trajectories columns: %w", err)
	}

	for _, mig := range trajectoryConsolidationMigrations {
		if existingCols[mig.name] {
			continue
		}
		if err := execDDLWithRetry(ctx, db, mig.ddl, true); err != nil {
			return fmt.Errorf("failed to migrate agent_trajectories.%s: %w", mig.name, err)
		}
	}

	const idxSQL = `CREATE INDEX IF NOT EXISTS idx_trajectories_consolidation
		ON agent_trajectories (consolidation_status, completed_at DESC);`
	if err := execDDLWithRetry(ctx, db, idxSQL, false); err != nil {
		return fmt.Errorf("failed to create consolidation index: %w", err)
	}

	return nil
}

func inspectTableColumns(ctx context.Context, db *sql.DB, tableName string) (map[string]bool, error) {
	rows, err := db.QueryContext(ctx, fmt.Sprintf("PRAGMA table_info(%s)", tableName))
	if err != nil {
		return nil, err
	}
	cols := make(map[string]bool)
	for rows.Next() {
		var cid int
		var name, colType string
		var notNull int
		var dfltValue sql.NullString
		var pk int
		if err := rows.Scan(&cid, &name, &colType, &notNull, &dfltValue, &pk); err != nil {
			_ = rows.Close()
			return nil, err
		}
		cols[name] = true
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	return cols, nil
}

func execDDLWithRetry(ctx context.Context, db *sql.DB, ddl string, ignoreDupColumn bool) error {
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
		_, err := db.ExecContext(ctx, ddl)
		if err == nil {
			return nil
		}
		if ignoreDupColumn && strings.Contains(strings.ToLower(err.Error()), "duplicate column name") {
			return nil
		}
		lastErr = err
		if !isBusy(err) {
			return err
		}
	}
	return lastErr
}
