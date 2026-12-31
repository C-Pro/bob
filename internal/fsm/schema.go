package fsm

import (
	"context"
	"database/sql"
	"fmt"

	"bob/internal/trajectory"
)

const (
	// SchemaVersion is the current schema version for FSM tables.
	SchemaVersion = 6
	// SchemaDescription describes the current FSM schema.
	SchemaDescription = "add durable adapter deployment pinning columns to fsm_runs"
)

// EnsureDBSchema ensures that the namespaced FSM tables and version markers
// (fsm_schema_version, fsm_runs, fsm_steps, fsm_compactions) exist and are up to date in the target SQLite database.
func EnsureDBSchema(ctx context.Context, db *sql.DB) error {
	if db == nil {
		return fmt.Errorf("database connection is nil")
	}

	// Apply core runtime pragmas for connections opened without DSN pragmas
	if _, err := db.ExecContext(ctx, "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;"); err != nil {
		return fmt.Errorf("failed to configure sqlite pragmas: %w", err)
	}

	// auto_vacuum only takes effect on empty databases before any tables exist
	var allTables int
	if err := db.QueryRowContext(ctx, "SELECT count(*) FROM sqlite_master WHERE type='table'").Scan(&allTables); err == nil && allTables == 0 {
		_, _ = db.ExecContext(ctx, "PRAGMA auto_vacuum = INCREMENTAL;")
	}

	// Create fsm_schema_version table for decoupled version tracking
	_, err := db.ExecContext(ctx, `
		CREATE TABLE IF NOT EXISTS fsm_schema_version (
			version INTEGER PRIMARY KEY,
			description TEXT NOT NULL,
			applied_at INTEGER NOT NULL
		);
	`)
	if err != nil {
		return fmt.Errorf("failed to create fsm_schema_version table: %w", err)
	}

	// Create fsm_runs and fsm_steps tables
	schemaSQL := `
		CREATE TABLE IF NOT EXISTS fsm_runs (
			id TEXT PRIMARY KEY,
			chat_id TEXT NOT NULL,
			user_id TEXT NOT NULL,
			is_dm INTEGER NOT NULL DEFAULT 0,
			frontend_id TEXT NOT NULL DEFAULT '',
			scope_id TEXT NOT NULL DEFAULT '',
			model TEXT NOT NULL DEFAULT '',
			execution_kind TEXT NOT NULL DEFAULT '',
			fsm_type TEXT NOT NULL,
			status TEXT NOT NULL,
			current_state TEXT NOT NULL,
			iteration INTEGER NOT NULL DEFAULT 0,
			max_iterations INTEGER NOT NULL DEFAULT 20,
			wait_cycles INTEGER NOT NULL DEFAULT 0,
			context_json TEXT NOT NULL,
			promoted_context_json TEXT NOT NULL DEFAULT '',
			result_json TEXT,
			error_text TEXT,
			resume_at INTEGER,
			version INTEGER NOT NULL DEFAULT 0,
			source_message_seq INTEGER,
			requested_tier TEXT NOT NULL DEFAULT '',
			active_tier TEXT NOT NULL DEFAULT '',
			escalation_count INTEGER NOT NULL DEFAULT 0,
			escalation_reason TEXT NOT NULL DEFAULT '',
			privacy_sensitivity TEXT NOT NULL DEFAULT 'unknown',
			authorized_teacher_origin TEXT NOT NULL DEFAULT '',
			deployment_id TEXT NOT NULL DEFAULT '',
			manifest_sha256 TEXT NOT NULL DEFAULT '',
			routing_generation INTEGER NOT NULL DEFAULT 0,
			created_at INTEGER NOT NULL,
			updated_at INTEGER NOT NULL
		);

		CREATE INDEX IF NOT EXISTS idx_fsm_runs_active
			ON fsm_runs(status, resume_at)
			WHERE status IN ('PENDING', 'RUNNING', 'WAITING');

		CREATE INDEX IF NOT EXISTS idx_fsm_runs_chat_status
			ON fsm_runs(chat_id, status, updated_at);

		CREATE TABLE IF NOT EXISTS fsm_steps (
			id TEXT PRIMARY KEY,
			run_id TEXT NOT NULL,
			iteration INTEGER NOT NULL,
			step_index INTEGER NOT NULL,
			tool_name TEXT NOT NULL,
			tool_call_id TEXT NOT NULL,
			args_json TEXT NOT NULL,
			result_json TEXT,
			execution_mode TEXT NOT NULL,
			status TEXT NOT NULL,
			attempt INTEGER NOT NULL DEFAULT 0,
			max_attempts INTEGER NOT NULL DEFAULT 3,
			timeout_seconds INTEGER NOT NULL DEFAULT 30,
			started_at INTEGER,
			completed_at INTEGER,
			error_text TEXT,
			FOREIGN KEY(run_id) REFERENCES fsm_runs(id) ON DELETE CASCADE
		);

		CREATE INDEX IF NOT EXISTS idx_fsm_steps_run_iter
			ON fsm_steps(run_id, iteration, step_index);

		CREATE TABLE IF NOT EXISTS fsm_compactions (
			id TEXT PRIMARY KEY,
			run_id TEXT NOT NULL,
			version INTEGER NOT NULL,
			parent_version INTEGER NOT NULL DEFAULT 0,
			compacted_up_to_iter INTEGER NOT NULL,
			rubric_verdict TEXT NOT NULL,
			state_json TEXT NOT NULL,
			model TEXT NOT NULL DEFAULT '',
			input_bytes INTEGER NOT NULL DEFAULT 0,
			output_bytes INTEGER NOT NULL DEFAULT 0,
			created_at INTEGER NOT NULL,
			FOREIGN KEY(run_id) REFERENCES fsm_runs(id) ON DELETE CASCADE,
			UNIQUE(run_id, version)
		);

		CREATE INDEX IF NOT EXISTS idx_fsm_compactions_run_ver
			ON fsm_compactions(run_id, version DESC);
	`
	if _, err := db.ExecContext(ctx, schemaSQL); err != nil {
		return fmt.Errorf("failed to initialize fsm tables: %w", err)
	}

	// Ensure any newly added columns exist in fsm_runs for databases created with earlier iterations
	if err := ensureFSMColumns(ctx, db); err != nil {
		return fmt.Errorf("failed to ensure fsm columns: %w", err)
	}

	// Record version in fsm_schema_version
	var currentVersion int
	err = db.QueryRowContext(ctx, "SELECT COALESCE(MAX(version), 0) FROM fsm_schema_version").Scan(&currentVersion)
	if err != nil {
		return fmt.Errorf("failed to check fsm schema version: %w", err)
	}
	if currentVersion < SchemaVersion {
		_, err = db.ExecContext(ctx, `
			INSERT OR REPLACE INTO fsm_schema_version (version, description, applied_at)
			VALUES (?, ?, strftime('%s', 'now'));
		`, SchemaVersion, SchemaDescription)
		if err != nil {
			return fmt.Errorf("failed to record fsm schema version: %w", err)
		}
	}

	return nil
}

// GetSchemaVersion returns the latest applied FSM schema version.
func GetSchemaVersion(ctx context.Context, db *sql.DB) (int, error) {
	if db == nil {
		return 0, fmt.Errorf("database connection is nil")
	}
	var v int
	err := db.QueryRowContext(ctx, "SELECT coalesce(max(version), 0) FROM fsm_schema_version").Scan(&v)
	if err != nil {
		return 0, fmt.Errorf("failed to get fsm schema version: %w", err)
	}
	return v, nil
}

func ensureFSMColumns(ctx context.Context, db *sql.DB) error {
	rows, err := db.QueryContext(ctx, "PRAGMA table_info(fsm_runs)")
	if err != nil {
		return fmt.Errorf("failed to query table info for fsm_runs: %w", err)
	}
	defer func() { _ = rows.Close() }()

	hasIsDM := false
	hasWaitCycles := false
	hasVersion := false
	hasSourceMessageSeq := false
	hasFrontendID := false
	hasScopeID := false
	hasModel := false
	hasExecutionKind := false
	hasPromotedContextJSON := false
	hasRequestedTier := false
	hasActiveTier := false
	hasEscalationCount := false
	hasEscalationReason := false
	hasPrivacySensitivity := false
	hasAuthorizedTeacherOrigin := false
	hasDeploymentID := false
	hasManifestSHA256 := false
	hasRoutingGeneration := false
	for rows.Next() {
		var cid int
		var name, colType string
		var notnull, pk int
		var dfltValue sql.NullString
		if err := rows.Scan(&cid, &name, &colType, &notnull, &dfltValue, &pk); err == nil {
			switch name {
			case "is_dm":
				hasIsDM = true
			case "wait_cycles":
				hasWaitCycles = true
			case "version":
				hasVersion = true
			case "source_message_seq":
				hasSourceMessageSeq = true
			case "frontend_id":
				hasFrontendID = true
			case "scope_id":
				hasScopeID = true
			case "model":
				hasModel = true
			case "execution_kind":
				hasExecutionKind = true
			case "promoted_context_json":
				hasPromotedContextJSON = true
			case "requested_tier":
				hasRequestedTier = true
			case "active_tier":
				hasActiveTier = true
			case "escalation_count":
				hasEscalationCount = true
			case "escalation_reason":
				hasEscalationReason = true
			case "privacy_sensitivity":
				hasPrivacySensitivity = true
			case "authorized_teacher_origin":
				hasAuthorizedTeacherOrigin = true
			case "deployment_id":
				hasDeploymentID = true
			case "manifest_sha256":
				hasManifestSHA256 = true
			case "routing_generation":
				hasRoutingGeneration = true
			}
		}
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("failed scanning table info for fsm_runs: %w", err)
	}
	if !hasIsDM {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN is_dm INTEGER NOT NULL DEFAULT 0"); err != nil {
			return fmt.Errorf("failed to add is_dm column to fsm_runs: %w", err)
		}
	}
	if !hasWaitCycles {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN wait_cycles INTEGER NOT NULL DEFAULT 0"); err != nil {
			return fmt.Errorf("failed to add wait_cycles column to fsm_runs: %w", err)
		}
	}
	if !hasVersion {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN version INTEGER NOT NULL DEFAULT 0"); err != nil {
			return fmt.Errorf("failed to add version column to fsm_runs: %w", err)
		}
	}
	if !hasSourceMessageSeq {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN source_message_seq INTEGER"); err != nil {
			return fmt.Errorf("failed to add source_message_seq column to fsm_runs: %w", err)
		}
	}
	if !hasFrontendID {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN frontend_id TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add frontend_id column to fsm_runs: %w", err)
		}
	}
	if !hasScopeID {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add scope_id column to fsm_runs: %w", err)
		}
	}
	if !hasModel {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN model TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add model column to fsm_runs: %w", err)
		}
	}
	if !hasExecutionKind {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN execution_kind TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add execution_kind column to fsm_runs: %w", err)
		}
	}
	if !hasPromotedContextJSON {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN promoted_context_json TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add promoted_context_json column to fsm_runs: %w", err)
		}
	}
	if !hasRequestedTier {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN requested_tier TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add requested_tier column to fsm_runs: %w", err)
		}
	}
	if !hasActiveTier {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN active_tier TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add active_tier column to fsm_runs: %w", err)
		}
	}
	if !hasEscalationCount {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN escalation_count INTEGER NOT NULL DEFAULT 0"); err != nil {
			return fmt.Errorf("failed to add escalation_count column to fsm_runs: %w", err)
		}
	}
	if !hasEscalationReason {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN escalation_reason TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add escalation_reason column to fsm_runs: %w", err)
		}
	}
	if !hasPrivacySensitivity {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN privacy_sensitivity TEXT NOT NULL DEFAULT 'unknown'"); err != nil {
			return fmt.Errorf("failed to add privacy_sensitivity column to fsm_runs: %w", err)
		}
	}
	if !hasAuthorizedTeacherOrigin {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN authorized_teacher_origin TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add authorized_teacher_origin column to fsm_runs: %w", err)
		}
	}
	if !hasDeploymentID {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN deployment_id TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add deployment_id column to fsm_runs: %w", err)
		}
	}
	if !hasManifestSHA256 {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN manifest_sha256 TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("failed to add manifest_sha256 column to fsm_runs: %w", err)
		}
	}
	if !hasRoutingGeneration {
		if _, err := db.ExecContext(ctx, "ALTER TABLE fsm_runs ADD COLUMN routing_generation INTEGER NOT NULL DEFAULT 0"); err != nil {
			return fmt.Errorf("failed to add routing_generation column to fsm_runs: %w", err)
		}
	}
	if err := trajectory.EnsureSchema(ctx, db); err != nil {
		return fmt.Errorf("failed to ensure trajectory schema: %w", err)
	}
	return nil
}
