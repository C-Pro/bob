package adapters

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite" // Pure-Go SQLite driver matching internal/store
)

const (
	// RegistrySchemaVersion tracks the host-local adapter lifecycle SQLite schema.
	RegistrySchemaVersion = 1
	registryDBFilename    = "registry.db"

	// Logical operation states shared by the registry and Milestone 7D journal.
	OpStateRequested    = "requested"
	OpStateVerified     = "verified"
	OpStatePrepared     = "prepared"
	OpStateActivating   = "activating"
	OpStateCommitted    = "committed"
	OpStateCompensating = "compensating"
	OpStateAborted      = "aborted"
	OpStateDegraded     = "degraded"
)

var (
	// ErrGenerationMismatch indicates a compare-and-swap conflict on routing_state.generation.
	ErrGenerationMismatch = errors.New("routing generation mismatch")
	// ErrOperationInProgress indicates another lifecycle operation holds the target slot.
	ErrOperationInProgress = errors.New("another adapter lifecycle operation is already in progress")
	// ErrNotFound indicates the requested record does not exist in the registry.
	ErrNotFound = errors.New("adapter registry record not found")
)

// ArtifactRecord represents immutable verified bundle metadata stored in the registry.
type ArtifactRecord struct {
	ManifestSHA256    string
	AdapterID         string
	Backend           string
	GatePolicyVersion string
	GatePolicyDigest  string
	Outcome           string
	StagedPath        string
	CreatedAt         int64
}

// DeploymentRecord represents a concrete serving deployment binding (including bare base).
type DeploymentRecord struct {
	DeploymentID   string
	ArtifactSHA256 string // empty only when IsBase is true
	IsBase         bool
	BackendKind    string
	ServerIdentity string
	Endpoint       string
	PhysicalSlot   string
	RequestModel   string
	BaseModel      string
	Readiness      string
	Quarantined    bool
	CreatedAt      int64
	UpdatedAt      int64
}

// RoutingState holds logical active/rollback pointers and CAS generation for a target.
type RoutingState struct {
	Target                 string
	Generation             uint64
	ActiveDeploymentID     string
	PrevVerifiedDeployment string
	CommittingOpID         string
	Degraded               bool
	DegradedReason         string
	UpdatedAt              int64
}

// OperationRecord tracks a single journaled promote or rollback operation.
type OperationRecord struct {
	OperationID        string
	Target             string
	OpType             string
	ExpectedGeneration uint64
	OldDeploymentID    string
	NewDeploymentID    string
	State              string
	ErrorText          string
	CreatedAt          int64
	UpdatedAt          int64
}

// AuditEvent is an append-only lifecycle audit entry.
type AuditEvent struct {
	ID           int64
	Target       string
	OperationID  string
	EventType    string
	DeploymentID string
	Details      string
	CreatedAt    int64
}

// Registry manages host-local adapter lifecycle state at <data_dir>/adapters/registry.db.
// Explicitly outside internal/backup S3 chat database backup/restore.
type Registry struct {
	db     *sql.DB
	dbPath string
}

func enforceRegistryFilePerms(dbPath string) error {
	for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
		if _, err := os.Lstat(p); os.IsNotExist(err) {
			continue
		} else if err != nil {
			return err
		}
		if err := ensureSecureFile(p); err != nil {
			return err
		}
	}
	return nil
}

// OpenRegistry opens or creates <data_dir>/adapters/registry.db with strict 0700/0600 checks.
func OpenRegistry(ctx context.Context, dataDir string) (*Registry, error) {
	if strings.TrimSpace(dataDir) == "" {
		return nil, errors.New("dataDir is required")
	}
	adaptersDir := filepath.Join(dataDir, adaptersSubdir)
	if err := ensureSecureDir(adaptersDir); err != nil {
		return nil, err
	}
	dbPath := filepath.Join(adaptersDir, registryDBFilename)
	if err := enforceRegistryFilePerms(dbPath); err != nil {
		return nil, err
	}

	// Ensure newly created DB files start with mode 0600.
	if _, err := os.Lstat(dbPath); os.IsNotExist(err) {
		f, cErr := os.OpenFile(dbPath, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o600)
		if cErr != nil {
			return nil, fmt.Errorf("failed to pre-create registry.db: %w", cErr)
		}
		if err := f.Close(); err != nil {
			return nil, err
		}
	}

	dsn := dbPath + "?_pragma=journal_mode(WAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(5000)&_pragma=synchronous(FULL)&_pragma=recursive_triggers(ON)"
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("failed to open adapter registry %s: %w", dbPath, err)
	}
	db.SetMaxOpenConns(1)

	if err := ensureRegistrySchema(ctx, db); err != nil {
		_ = db.Close()
		return nil, err
	}
	// Tighten WAL/SHM created by SQLite to 0600 and verify ownership/symlinks.
	for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
		if info, statErr := os.Lstat(p); statErr == nil && info.Mode()&os.ModeSymlink == 0 && info.Mode().IsRegular() {
			if err := os.Chmod(p, 0o600); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("failed to chmod %s to 0600: %w", p, err)
			}
		}
	}
	if err := enforceRegistryFilePerms(dbPath); err != nil {
		_ = db.Close()
		return nil, err
	}
	return &Registry{db: db, dbPath: dbPath}, nil
}

// Path returns the registry SQLite file path.
func (r *Registry) Path() string {
	return r.dbPath
}

// Close closes the underlying SQLite connection.
func (r *Registry) Close() error {
	if r == nil || r.db == nil {
		return nil
	}
	return r.db.Close()
}

func ensureRegistrySchema(ctx context.Context, db *sql.DB) error {
	stmts := `
	CREATE TABLE IF NOT EXISTS adapters_schema_version (
		version INTEGER PRIMARY KEY,
		applied_at INTEGER NOT NULL
	);

	CREATE TABLE IF NOT EXISTS artifacts (
		manifest_sha256 TEXT PRIMARY KEY,
		adapter_id TEXT NOT NULL,
		backend TEXT NOT NULL,
		gate_policy_version TEXT NOT NULL,
		gate_policy_digest TEXT NOT NULL,
		outcome TEXT NOT NULL,
		staged_path TEXT NOT NULL,
		created_at INTEGER NOT NULL
	);

	CREATE TABLE IF NOT EXISTS deployments (
		deployment_id TEXT PRIMARY KEY,
		artifact_sha256 TEXT,
		is_base INTEGER NOT NULL DEFAULT 0,
		backend_kind TEXT NOT NULL,
		server_identity TEXT NOT NULL,
		endpoint TEXT NOT NULL DEFAULT '',
		physical_slot TEXT NOT NULL DEFAULT '',
		request_model TEXT NOT NULL,
		base_model TEXT NOT NULL,
		readiness TEXT NOT NULL,
		quarantined INTEGER NOT NULL DEFAULT 0,
		created_at INTEGER NOT NULL,
		updated_at INTEGER NOT NULL,
		FOREIGN KEY(artifact_sha256) REFERENCES artifacts(manifest_sha256)
	);

	CREATE TABLE IF NOT EXISTS routing_state (
		target TEXT PRIMARY KEY,
		generation INTEGER NOT NULL,
		active_deployment_id TEXT NOT NULL,
		prev_verified_deployment_id TEXT,
		committing_op_id TEXT,
		degraded INTEGER NOT NULL DEFAULT 0,
		degraded_reason TEXT NOT NULL DEFAULT '',
		updated_at INTEGER NOT NULL,
		FOREIGN KEY(active_deployment_id) REFERENCES deployments(deployment_id),
		FOREIGN KEY(prev_verified_deployment_id) REFERENCES deployments(deployment_id)
	);

	CREATE TABLE IF NOT EXISTS operations (
		operation_id TEXT PRIMARY KEY,
		target TEXT NOT NULL,
		op_type TEXT NOT NULL,
		expected_generation INTEGER NOT NULL,
		old_deployment_id TEXT NOT NULL,
		new_deployment_id TEXT NOT NULL,
		state TEXT NOT NULL,
		error_text TEXT NOT NULL DEFAULT '',
		created_at INTEGER NOT NULL,
		updated_at INTEGER NOT NULL,
		FOREIGN KEY(old_deployment_id) REFERENCES deployments(deployment_id),
		FOREIGN KEY(new_deployment_id) REFERENCES deployments(deployment_id)
	);

	CREATE TABLE IF NOT EXISTS audit_log (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		target TEXT NOT NULL,
		operation_id TEXT NOT NULL DEFAULT '',
		event_type TEXT NOT NULL,
		deployment_id TEXT NOT NULL DEFAULT '',
		details TEXT NOT NULL DEFAULT '',
		created_at INTEGER NOT NULL
	);

	CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update
	BEFORE UPDATE ON audit_log
	BEGIN
		SELECT RAISE(ABORT, 'audit_log is append-only');
	END;

	CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete
	BEFORE DELETE ON audit_log
	BEGIN
		SELECT RAISE(ABORT, 'audit_log is append-only');
	END;
	`
	if _, err := db.ExecContext(ctx, stmts); err != nil {
		return fmt.Errorf("failed to initialize adapter registry schema: %w", err)
	}
	_, err := db.ExecContext(ctx, `
		INSERT OR IGNORE INTO adapters_schema_version (version, applied_at)
		VALUES (?, ?)
	`, RegistrySchemaVersion, time.Now().Unix())
	if err != nil {
		return err
	}
	// Idempotent column migration for existing v1 registries lacking endpoint.
	rows, err := db.QueryContext(ctx, `PRAGMA table_info(deployments)`)
	if err != nil {
		return err
	}
	hasEndpoint := false
	for rows.Next() {
		var (
			cid        int
			name, ctyp string
			notnull    int
			dflt       sql.NullString
			pk         int
		)
		if scanErr := rows.Scan(&cid, &name, &ctyp, &notnull, &dflt, &pk); scanErr == nil && name == "endpoint" {
			hasEndpoint = true
		}
	}
	_ = rows.Close()
	if !hasEndpoint {
		if _, err := db.ExecContext(ctx, `ALTER TABLE deployments ADD COLUMN endpoint TEXT NOT NULL DEFAULT ''`); err != nil {
			return err
		}
	}
	return nil
}

// UpsertArtifact inserts or validates an immutable artifact record.
func (r *Registry) UpsertArtifact(ctx context.Context, art ArtifactRecord) error {
	if _, err := requireSHA256(art.ManifestSHA256, "manifest_sha256"); err != nil {
		return err
	}
	now := art.CreatedAt
	if now == 0 {
		now = time.Now().Unix()
	}
	_, err := r.db.ExecContext(ctx, `
		INSERT INTO artifacts (
			manifest_sha256, adapter_id, backend, gate_policy_version,
			gate_policy_digest, outcome, staged_path, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(manifest_sha256) DO NOTHING
	`, art.ManifestSHA256, art.AdapterID, art.Backend, art.GatePolicyVersion,
		art.GatePolicyDigest, art.Outcome, art.StagedPath, now)
	return err
}

// UpsertDeployment records a concrete serving deployment binding (or explicit bare base).
func (r *Registry) UpsertDeployment(ctx context.Context, dep DeploymentRecord) error {
	if strings.TrimSpace(dep.DeploymentID) == "" {
		return errors.New("deployment_id is required")
	}
	now := time.Now().Unix()
	created := dep.CreatedAt
	if created == 0 {
		created = now
	}
	updated := dep.UpdatedAt
	if updated == 0 {
		updated = now
	}
	var artSHA any
	if !dep.IsBase {
		if _, err := requireSHA256(dep.ArtifactSHA256, "artifact_sha256"); err != nil {
			return err
		}
		artSHA = dep.ArtifactSHA256
	}
	isBase := 0
	if dep.IsBase {
		isBase = 1
	}
	quar := 0
	if dep.Quarantined {
		quar = 1
	}
	// Verify existing deployment_id matches immutable binding fields so upsert cannot rebind active/rollback pointers.
	var (
		exArt  sql.NullString
		exBase int
		exBack string
		exReq  string
		exBM   string
	)
	err := r.db.QueryRowContext(ctx, `
		SELECT artifact_sha256, is_base, backend_kind, request_model, base_model
		FROM deployments WHERE deployment_id = ?
	`, dep.DeploymentID).Scan(&exArt, &exBase, &exBack, &exReq, &exBM)
	if err == nil {
		if exBase != isBase || exArt.String != dep.ArtifactSHA256 || exBack != dep.BackendKind || exReq != dep.RequestModel || exBM != dep.BaseModel {
			return fmt.Errorf("cannot rebind immutable fields on existing deployment %q", dep.DeploymentID)
		}
	} else if !errors.Is(err, sql.ErrNoRows) {
		return err
	}
	_, err = r.db.ExecContext(ctx, `
		INSERT INTO deployments (
			deployment_id, artifact_sha256, is_base, backend_kind, server_identity,
			endpoint, physical_slot, request_model, base_model, readiness, quarantined, created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(deployment_id) DO UPDATE SET
			readiness = excluded.readiness,
			server_identity = excluded.server_identity,
			endpoint = excluded.endpoint,
			physical_slot = excluded.physical_slot,
			updated_at = excluded.updated_at
	`, dep.DeploymentID, artSHA, isBase, dep.BackendKind, dep.ServerIdentity,
		dep.Endpoint, dep.PhysicalSlot, dep.RequestModel, dep.BaseModel, dep.Readiness, quar, created, updated)
	return err
}

// GetDeployment fetches a deployment record by ID.
func (r *Registry) GetDeployment(ctx context.Context, deploymentID string) (*DeploymentRecord, error) {
	var (
		dep    DeploymentRecord
		artSHA sql.NullString
		isBase int
		quar   int
	)
	err := r.db.QueryRowContext(ctx, `
		SELECT deployment_id, artifact_sha256, is_base, backend_kind, server_identity,
			endpoint, physical_slot, request_model, base_model, readiness, quarantined, created_at, updated_at
		FROM deployments WHERE deployment_id = ?
	`, deploymentID).Scan(
		&dep.DeploymentID, &artSHA, &isBase, &dep.BackendKind, &dep.ServerIdentity,
		&dep.Endpoint, &dep.PhysicalSlot, &dep.RequestModel, &dep.BaseModel, &dep.Readiness, &quar,
		&dep.CreatedAt, &dep.UpdatedAt,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	dep.ArtifactSHA256 = artSHA.String
	dep.IsBase = isBase != 0
	dep.Quarantined = quar != 0
	return &dep, nil
}

// MarkDeploymentQuarantined atomically marks a failed deployment quarantined and records an audit event.
func (r *Registry) MarkDeploymentQuarantined(ctx context.Context, deploymentID string) error {
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	now := time.Now().Unix()
	res, err := tx.ExecContext(ctx, `
		UPDATE deployments SET quarantined = 1, readiness = 'quarantined', updated_at = ?
		WHERE deployment_id = ?
	`, now, deploymentID)
	if err != nil {
		return err
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrNotFound
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO audit_log (target, event_type, deployment_id, details, created_at)
		VALUES ('', 'deployment_quarantined', ?, 'marked quarantined', ?)
	`, deploymentID, now); err != nil {
		return err
	}
	return tx.Commit()
}

// EnsureBaseDeployment registers the verified bare base deployment and initializes routing_state
// at generation 1 if the target has not yet been initialized.
func (r *Registry) EnsureBaseDeployment(ctx context.Context, target string, baseDep DeploymentRecord) error {
	if strings.TrimSpace(target) == "" {
		return errors.New("target is required")
	}
	baseDep.IsBase = true
	if baseDep.Readiness == "" {
		baseDep.Readiness = "ready"
	}
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	now := time.Now().Unix()
	var (
		exBase int
		exQuar int
		exBack string
		exBM   string
	)
	checkErr := tx.QueryRowContext(ctx, `
		SELECT is_base, quarantined, backend_kind, base_model FROM deployments WHERE deployment_id = ?
	`, baseDep.DeploymentID).Scan(&exBase, &exQuar, &exBack, &exBM)
	if checkErr == nil {
		if exBase != 1 || exQuar != 0 || exBack != baseDep.BackendKind || exBM != baseDep.BaseModel {
			return fmt.Errorf("existing deployment %q does not match verified bare base binding", baseDep.DeploymentID)
		}
	} else if errors.Is(checkErr, sql.ErrNoRows) {
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO deployments (
				deployment_id, artifact_sha256, is_base, backend_kind, server_identity,
				physical_slot, request_model, base_model, readiness, quarantined, created_at, updated_at
			) VALUES (?, NULL, 1, ?, ?, ?, ?, ?, ?, 0, ?, ?)
		`, baseDep.DeploymentID, baseDep.BackendKind, baseDep.ServerIdentity,
			baseDep.PhysicalSlot, baseDep.RequestModel, baseDep.BaseModel, baseDep.Readiness, now, now); err != nil {
			return err
		}
	} else {
		return checkErr
	}

	var exists int
	err = tx.QueryRowContext(ctx, `SELECT 1 FROM routing_state WHERE target = ?`, target).Scan(&exists)
	if errors.Is(err, sql.ErrNoRows) {
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO routing_state (
				target, generation, active_deployment_id, prev_verified_deployment_id,
				committing_op_id, degraded, degraded_reason, updated_at
			) VALUES (?, 1, ?, NULL, NULL, 0, '', ?)
		`, target, baseDep.DeploymentID, now); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO audit_log (target, event_type, deployment_id, details, created_at)
			VALUES (?, 'base_initialized', ?, 'generation=1', ?)
		`, target, baseDep.DeploymentID, now); err != nil {
			return err
		}
	} else if err != nil {
		return err
	}
	return tx.Commit()
}

// GetRoutingState reads the current logical pointers and CAS generation for target.
func (r *Registry) GetRoutingState(ctx context.Context, target string) (*RoutingState, error) {
	var (
		st             RoutingState
		prev           sql.NullString
		committingOpID sql.NullString
		degraded       int
	)
	err := r.db.QueryRowContext(ctx, `
		SELECT target, generation, active_deployment_id, prev_verified_deployment_id,
			committing_op_id, degraded, degraded_reason, updated_at
		FROM routing_state WHERE target = ?
	`, target).Scan(
		&st.Target, &st.Generation, &st.ActiveDeploymentID, &prev,
		&committingOpID, &degraded, &st.DegradedReason, &st.UpdatedAt,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	st.PrevVerifiedDeployment = prev.String
	st.CommittingOpID = committingOpID.String
	st.Degraded = degraded != 0
	return &st, nil
}

// BeginOperation atomically validates CAS generation, checks no concurrent operation exists,
// records the operation in 'requested' state, and sets committing_op_id WITHOUT touching prev_verified_deployment_id.
func (r *Registry) BeginOperation(ctx context.Context, op OperationRecord) error {
	if strings.TrimSpace(op.OperationID) == "" || strings.TrimSpace(op.Target) == "" {
		return errors.New("operation_id and target are required")
	}
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	var (
		gen          uint64
		activeID     string
		prevID       sql.NullString
		committingID sql.NullString
	)
	err = tx.QueryRowContext(ctx, `
		SELECT generation, active_deployment_id, prev_verified_deployment_id, committing_op_id
		FROM routing_state WHERE target = ?
	`, op.Target).Scan(&gen, &activeID, &prevID, &committingID)
	if errors.Is(err, sql.ErrNoRows) {
		return ErrNotFound
	}
	if err != nil {
		return err
	}
	if committingID.Valid && committingID.String != "" {
		return fmt.Errorf("%w: %s", ErrOperationInProgress, committingID.String)
	}
	if gen != op.ExpectedGeneration {
		return fmt.Errorf("%w: expected %d actual %d", ErrGenerationMismatch, op.ExpectedGeneration, gen)
	}
	oldDep := op.OldDeploymentID
	if oldDep == "" {
		oldDep = activeID
	} else if oldDep != activeID {
		return fmt.Errorf("old_deployment_id %q does not match active deployment %q", oldDep, activeID)
	}
	if op.OpType == "rollback" {
		if !prevID.Valid || prevID.String == "" || op.NewDeploymentID != prevID.String {
			return fmt.Errorf("rollback target %q does not match prev_verified_deployment_id %q", op.NewDeploymentID, prevID.String)
		}
	}
	now := time.Now().Unix()
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO operations (
			operation_id, target, op_type, expected_generation, old_deployment_id,
			new_deployment_id, state, error_text, created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, ?)
	`, op.OperationID, op.Target, op.OpType, op.ExpectedGeneration, oldDep, op.NewDeploymentID, OpStateRequested, now, now); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `
		UPDATE routing_state SET committing_op_id = ?, updated_at = ? WHERE target = ?
	`, op.OperationID, now, op.Target); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO audit_log (target, operation_id, event_type, deployment_id, details, created_at)
		VALUES (?, ?, 'operation_requested', ?, ?, ?)
	`, op.Target, op.OperationID, op.NewDeploymentID, fmt.Sprintf("type=%s expected_gen=%d", op.OpType, op.ExpectedGeneration), now); err != nil {
		return err
	}
	return tx.Commit()
}

var allowedOpTransitions = map[string]map[string]struct{}{
	OpStateRequested:    {OpStateVerified: {}, OpStateCompensating: {}, OpStateAborted: {}, OpStateDegraded: {}},
	OpStateVerified:     {OpStatePrepared: {}, OpStateCompensating: {}, OpStateAborted: {}, OpStateDegraded: {}},
	OpStatePrepared:     {OpStateActivating: {}, OpStateCompensating: {}, OpStateAborted: {}, OpStateDegraded: {}},
	OpStateActivating:   {OpStateCompensating: {}, OpStateDegraded: {}},
	OpStateCompensating: {OpStateAborted: {}, OpStateDegraded: {}},
}

// TransitionOperation advances an operation strictly along allowed journal transitions.
func (r *Registry) TransitionOperation(ctx context.Context, opID, expectedFrom, toState, errText string) error {
	allowed, ok := allowedOpTransitions[expectedFrom]
	if !ok {
		return fmt.Errorf("cannot transition operation %s out of state %s", opID, expectedFrom)
	}
	if _, ok := allowed[toState]; !ok {
		return fmt.Errorf("disallowed operation transition %s -> %s for %s", expectedFrom, toState, opID)
	}
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	var target, newDep string
	err = tx.QueryRowContext(ctx, `
		SELECT target, new_deployment_id FROM operations WHERE operation_id = ? AND state = ?
	`, opID, expectedFrom).Scan(&target, &newDep)
	if errors.Is(err, sql.ErrNoRows) {
		return fmt.Errorf("operation %s not in expected state %s", opID, expectedFrom)
	}
	if err != nil {
		return err
	}
	now := time.Now().Unix()
	if _, err := tx.ExecContext(ctx, `
		UPDATE operations SET state = ?, error_text = ?, updated_at = ? WHERE operation_id = ?
	`, toState, errText, now, opID); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO audit_log (target, operation_id, event_type, deployment_id, details, created_at)
		VALUES (?, ?, ?, ?, ?, ?)
	`, target, opID, "operation_"+toState, newDep, errText, now); err != nil {
		return err
	}
	return tx.Commit()
}

// CommitOperation atomically flips active pointer, updates prev_verified_deployment_id
// (never setting a quarantined deployment as prev), bumps generation, and clears committing_op_id.
func (r *Registry) CommitOperation(ctx context.Context, opID string) (*RoutingState, error) {
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()

	var (
		target     string
		expectedG  uint64
		oldDepID   string
		newDepID   string
		opState    string
		curGen     uint64
		curPrev    sql.NullString
		curCommit  sql.NullString
		oldQuarant int
	)
	err = tx.QueryRowContext(ctx, `
		SELECT target, expected_generation, old_deployment_id, new_deployment_id, state
		FROM operations WHERE operation_id = ?
	`, opID).Scan(&target, &expectedG, &oldDepID, &newDepID, &opState)
	if err != nil {
		return nil, err
	}
	if opState != OpStateActivating {
		return nil, fmt.Errorf("cannot commit operation %s in state %s (expected %s)", opID, opState, OpStateActivating)
	}
	if err := tx.QueryRowContext(ctx, `
		SELECT generation, prev_verified_deployment_id, committing_op_id
		FROM routing_state WHERE target = ?
	`, target).Scan(&curGen, &curPrev, &curCommit); err != nil {
		return nil, err
	}
	if curCommit.String != opID || curGen != expectedG {
		return nil, fmt.Errorf("%w: commit mismatch gen=%d expected=%d op=%q", ErrGenerationMismatch, curGen, expectedG, curCommit.String)
	}
	if err := tx.QueryRowContext(ctx, `SELECT quarantined FROM deployments WHERE deployment_id = ?`, oldDepID).Scan(&oldQuarant); err != nil {
		return nil, err
	}
	var (
		newIsBase int
		newQuar   int
		newArtSHA sql.NullString
	)
	if err := tx.QueryRowContext(ctx, `
		SELECT is_base, quarantined, artifact_sha256 FROM deployments WHERE deployment_id = ?
	`, newDepID).Scan(&newIsBase, &newQuar, &newArtSHA); err != nil {
		return nil, err
	}
	if newQuar != 0 {
		return nil, fmt.Errorf("cannot activate quarantined deployment %q", newDepID)
	}
	if newIsBase == 0 {
		var outcome, polVer string
		if !newArtSHA.Valid || newArtSHA.String == "" {
			return nil, fmt.Errorf("non-base deployment %q missing artifact_sha256", newDepID)
		}
		if err := tx.QueryRowContext(ctx, `
			SELECT outcome, gate_policy_version FROM artifacts WHERE manifest_sha256 = ?
		`, newArtSHA.String).Scan(&outcome, &polVer); err != nil {
			return nil, err
		}
		if outcome != "PASS" || polVer != RequiredPromotionPolicyVersion {
			return nil, fmt.Errorf("cannot activate ineligible artifact %q (outcome=%q policy=%q)", newArtSHA.String, outcome, polVer)
		}
	}
	newPrev := curPrev.String
	if oldQuarant == 0 && oldDepID != "" && oldDepID != newDepID {
		newPrev = oldDepID
	}
	var newPrevSQL any
	if newPrev != "" {
		newPrevSQL = newPrev
	}
	now := time.Now().Unix()
	newGen := curGen + 1
	if _, err := tx.ExecContext(ctx, `
		UPDATE routing_state
		SET generation = ?, active_deployment_id = ?, prev_verified_deployment_id = ?,
			committing_op_id = NULL, degraded = 0, degraded_reason = '', updated_at = ?
		WHERE target = ?
	`, newGen, newDepID, newPrevSQL, now, target); err != nil {
		return nil, err
	}
	if _, err := tx.ExecContext(ctx, `
		UPDATE operations SET state = ?, updated_at = ? WHERE operation_id = ?
	`, OpStateCommitted, now, opID); err != nil {
		return nil, err
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO audit_log (target, operation_id, event_type, deployment_id, details, created_at)
		VALUES (?, ?, 'operation_committed', ?, ?, ?)
	`, target, opID, newDepID, fmt.Sprintf("gen=%d prev=%s", newGen, newPrev), now); err != nil {
		return nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	return &RoutingState{
		Target:                 target,
		Generation:             newGen,
		ActiveDeploymentID:     newDepID,
		PrevVerifiedDeployment: newPrev,
		Degraded:               false,
		UpdatedAt:              now,
	}, nil
}

// AbortOperation closes an in-progress operation into 'aborted' or 'degraded'.
// On 'degraded', marks routing_state.degraded=1 so primary traffic fails closed.
func (r *Registry) AbortOperation(ctx context.Context, opID, finalState, errText string) error {
	if finalState != OpStateAborted && finalState != OpStateDegraded {
		return fmt.Errorf("finalState must be %q or %q, got %q", OpStateAborted, OpStateDegraded, finalState)
	}
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	var target, newDep, curState string
	err = tx.QueryRowContext(ctx, `
		SELECT target, new_deployment_id, state FROM operations WHERE operation_id = ?
	`, opID).Scan(&target, &newDep, &curState)
	if err != nil {
		return err
	}
	if curState == OpStateCommitted || curState == OpStateAborted || curState == OpStateDegraded {
		return fmt.Errorf("cannot abort terminal operation %s in state %s", opID, curState)
	}
	now := time.Now().Unix()
	if _, err := tx.ExecContext(ctx, `
		UPDATE operations SET state = ?, error_text = ?, updated_at = ? WHERE operation_id = ?
	`, finalState, errText, now, opID); err != nil {
		return err
	}
	if finalState == OpStateDegraded {
		if _, err := tx.ExecContext(ctx, `
			UPDATE routing_state SET degraded = 1, degraded_reason = ?, committing_op_id = NULL, updated_at = ?
			WHERE target = ? AND committing_op_id = ?
		`, errText, now, target, opID); err != nil {
			return err
		}
	} else {
		if _, err := tx.ExecContext(ctx, `
			UPDATE routing_state SET committing_op_id = NULL, updated_at = ?
			WHERE target = ? AND committing_op_id = ?
		`, now, target, opID); err != nil {
			return err
		}
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO audit_log (target, operation_id, event_type, deployment_id, details, created_at)
		VALUES (?, ?, ?, ?, ?, ?)
	`, target, opID, "operation_"+finalState, newDep, errText, now); err != nil {
		return err
	}
	return tx.Commit()
}

// ListOperations returns recent operations ordered newest first.
func (r *Registry) ListOperations(ctx context.Context, target string, limit int) ([]OperationRecord, error) {
	if limit <= 0 {
		limit = 50
	}
	rows, err := r.db.QueryContext(ctx, `
		SELECT operation_id, target, op_type, expected_generation, old_deployment_id,
			new_deployment_id, state, error_text, created_at, updated_at
		FROM operations
		WHERE (? = '' OR target = ?)
		ORDER BY created_at DESC, rowid DESC
		LIMIT ?
	`, target, target, limit)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	var out []OperationRecord
	for rows.Next() {
		var op OperationRecord
		if err := rows.Scan(&op.OperationID, &op.Target, &op.OpType, &op.ExpectedGeneration,
			&op.OldDeploymentID, &op.NewDeploymentID, &op.State, &op.ErrorText, &op.CreatedAt, &op.UpdatedAt); err != nil {
			return nil, err
		}
		out = append(out, op)
	}
	return out, rows.Err()
}

// ListAuditLog returns append-only audit events ordered newest first.
func (r *Registry) ListAuditLog(ctx context.Context, target string, limit int) ([]AuditEvent, error) {
	if limit <= 0 {
		limit = 100
	}
	rows, err := r.db.QueryContext(ctx, `
		SELECT id, target, operation_id, event_type, deployment_id, details, created_at
		FROM audit_log
		WHERE (? = '' OR target = ?)
		ORDER BY id DESC
		LIMIT ?
	`, target, target, limit)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	var out []AuditEvent
	for rows.Next() {
		var ev AuditEvent
		if err := rows.Scan(&ev.ID, &ev.Target, &ev.OperationID, &ev.EventType, &ev.DeploymentID, &ev.Details, &ev.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, ev)
	}
	return out, rows.Err()
}

// GetOperation retrieves a single operation record by ID.
func (r *Registry) GetOperation(ctx context.Context, opID string) (*OperationRecord, error) {
	var op OperationRecord
	err := r.db.QueryRowContext(ctx, `
		SELECT operation_id, target, op_type, expected_generation, old_deployment_id,
			new_deployment_id, state, error_text, created_at, updated_at
		FROM operations WHERE operation_id = ?
	`, opID).Scan(&op.OperationID, &op.Target, &op.OpType, &op.ExpectedGeneration,
		&op.OldDeploymentID, &op.NewDeploymentID, &op.State, &op.ErrorText, &op.CreatedAt, &op.UpdatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	return &op, nil
}

// GetArtifact retrieves an immutable artifact record by manifest SHA-256.
func (r *Registry) GetArtifact(ctx context.Context, manifestSHA string) (*ArtifactRecord, error) {
	var art ArtifactRecord
	err := r.db.QueryRowContext(ctx, `
		SELECT manifest_sha256, adapter_id, backend, gate_policy_version,
			gate_policy_digest, outcome, staged_path, created_at
		FROM artifacts WHERE manifest_sha256 = ?
	`, manifestSHA).Scan(&art.ManifestSHA256, &art.AdapterID, &art.Backend, &art.GatePolicyVersion,
		&art.GatePolicyDigest, &art.Outcome, &art.StagedPath, &art.CreatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	return &art, nil
}

// MarkTargetDegraded sets routing_state.degraded=1 with a sanitized reason and records an audit event.
func (r *Registry) MarkTargetDegraded(ctx context.Context, target, reason string) error {
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	now := time.Now().Unix()
	res, err := tx.ExecContext(ctx, `
		UPDATE routing_state SET degraded = 1, degraded_reason = ?, updated_at = ? WHERE target = ?
	`, reason, now, target)
	if err != nil {
		return err
	}
	if n, err := res.RowsAffected(); err != nil {
		return err
	} else if n == 0 {
		return ErrNotFound
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO audit_log (target, operation_id, event_type, deployment_id, details, created_at)
		VALUES (?, '', 'target_degraded', '', ?, ?)
	`, target, reason, now); err != nil {
		return err
	}
	return tx.Commit()
}

// RecordPreparedBinding persists backend-selected mutable binding metadata on a candidate
// deployment before activation, refusing to mutate active or rollback deployments.
func (r *Registry) RecordPreparedBinding(ctx context.Context, deploymentID, serverIdentity, endpoint, physicalSlot, requestModel, readiness string) error {
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	var activeCount int
	if err := tx.QueryRowContext(ctx, `
		SELECT COUNT(*) FROM routing_state
		WHERE active_deployment_id = ? OR prev_verified_deployment_id = ?
	`, deploymentID, deploymentID).Scan(&activeCount); err != nil {
		return err
	}
	if activeCount > 0 {
		return fmt.Errorf("refusing to mutate prepared binding on active or rollback deployment %q", deploymentID)
	}
	now := time.Now().Unix()
	res, err := tx.ExecContext(ctx, `
		UPDATE deployments
		SET server_identity = ?, endpoint = ?, physical_slot = ?, request_model = ?, readiness = ?, updated_at = ?
		WHERE deployment_id = ?
	`, serverIdentity, endpoint, physicalSlot, requestModel, readiness, now, deploymentID)
	if err != nil {
		return err
	}
	if n, err := res.RowsAffected(); err != nil {
		return err
	} else if n == 0 {
		return ErrNotFound
	}
	return tx.Commit()
}

// GetDeploymentGeneration returns the committed routing generation for deploymentID (1 for initial bare base, 0 if unknown).
func (r *Registry) GetDeploymentGeneration(ctx context.Context, deploymentID string) (uint64, error) {
	var expectedGen uint64
	err := r.db.QueryRowContext(ctx, `
		SELECT expected_generation FROM operations
		WHERE new_deployment_id = ? AND state = 'committed'
		ORDER BY updated_at DESC, rowid DESC LIMIT 1
	`, deploymentID).Scan(&expectedGen)
	if err == nil {
		return expectedGen + 1, nil
	}
	if !errors.Is(err, sql.ErrNoRows) {
		return 0, err
	}
	var isBase int
	if bErr := r.db.QueryRowContext(ctx, `SELECT is_base FROM deployments WHERE deployment_id = ?`, deploymentID).Scan(&isBase); bErr == nil && isBase != 0 {
		return 1, nil
	}
	return 0, nil
}

// UpdateDeploymentReadiness updates mutable readiness metadata on a deployment.
func (r *Registry) UpdateDeploymentReadiness(ctx context.Context, deploymentID, readiness string) error {
	now := time.Now().Unix()
	res, err := r.db.ExecContext(ctx, `
		UPDATE deployments SET readiness = ?, updated_at = ? WHERE deployment_id = ?
	`, readiness, now, deploymentID)
	if err != nil {
		return err
	}
	if n, err := res.RowsAffected(); err != nil {
		return err
	} else if n == 0 {
		return ErrNotFound
	}
	return nil
}

// ProtectedArtifactSHAs returns every manifest SHA-256 protected from garbage collection:
// active deployments, rollback deployments, in-progress operations, and caller-supplied active leases.
func (r *Registry) ProtectedArtifactSHAs(ctx context.Context, leasedDeploymentIDs []string) (map[string]struct{}, error) {
	protected := make(map[string]struct{})
	addFromQuery := func(q string, args ...any) error {
		rows, err := r.db.QueryContext(ctx, q, args...)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var sha sql.NullString
			if err := rows.Scan(&sha); err != nil {
				return err
			}
			if sha.Valid && sha.String != "" {
				protected[sha.String] = struct{}{}
			}
		}
		return rows.Err()
	}

	if err := addFromQuery(`
		SELECT d.artifact_sha256 FROM routing_state rs
		JOIN deployments d ON d.deployment_id = rs.active_deployment_id OR d.deployment_id = rs.prev_verified_deployment_id
	`); err != nil {
		return nil, err
	}
	if err := addFromQuery(`
		SELECT d.artifact_sha256 FROM operations o
		JOIN deployments d ON d.deployment_id = o.new_deployment_id OR d.deployment_id = o.old_deployment_id
		WHERE o.state IN ('requested', 'verified', 'prepared', 'activating', 'compensating')
	`); err != nil {
		return nil, err
	}
	for _, depID := range leasedDeploymentIDs {
		if err := addFromQuery(`SELECT artifact_sha256 FROM deployments WHERE deployment_id = ?`, depID); err != nil {
			return nil, err
		}
	}
	return protected, nil
}
