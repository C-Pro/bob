package sleep

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"bob/internal/knowledge"
	"bob/internal/trajectory"
)

var (
	// ErrLeaseLost indicates another worker acquired or expired the per-chat sleep lease.
	ErrLeaseLost = errors.New("sleep lease lost")
	// ErrCrossOriginPrivacyDenied indicates a non-public prompt cannot be sent to a distinct proposer origin.
	ErrCrossOriginPrivacyDenied = errors.New("cross-origin sleep proposer denied for non-public data")
	// ErrTransientProposer marks a recoverable proposer failure (e.g. 429, 5xx, timeout, network error)
	// that must not count toward permanent trajectory dead-lettering.
	ErrTransientProposer = errors.New("transient sleep proposer error")
	errPendingCapReached = errors.New("pending skill proposal cap reached")
)

const (
	TriggerScheduled = "scheduled"
	TriggerCommand   = "command"
	TriggerCLI       = "cli"

	RunStatusRunning   = "running"
	RunStatusCompleted = "completed"
	RunStatusPartial   = "partial"
	RunStatusFailed    = "failed"

	ActionNone        = "none"
	ActionCreateSkill = "create_skill"
	ActionReviseSkill = "revise_skill"

	stateKeyOrphanSweepCursorPrefix = "orphan_sweep_cursor:"
)

// ChatTarget identifies a single per-chat database targeted for sleep consolidation and maintenance.
type ChatTarget struct {
	FrontendID      string
	ChatID          string
	IsDM            bool
	DBPath          string
	MaintenanceOnly bool
	KnownActors     []string
}

// KnowledgeMaintenanceResult mirrors agentstore's bounded knowledge index maintenance result
// without creating an import dependency on internal/agentstore.
type KnowledgeMaintenanceResult struct {
	EnqueuedOrphans int
	Reconciled      int
	NextCursor      string
	EOF             bool
}

// EpisodePruneOptions configures retention pruning for episodic navigation indexes.
type EpisodePruneOptions struct {
	RetentionDays int
	Now           time.Time
}

// EpisodePruneReport summarizes duplicate and expired episodes removed during maintenance.
type EpisodePruneReport struct {
	DuplicatesPruned int
	ExpiredPruned    int
}

// TargetProvider abstracts per-chat store discovery and database access for internal/sleep.
type TargetProvider interface {
	DiscoverSleepTargets(ctx context.Context) ([]ChatTarget, error)
	GetRawDB(ctx context.Context, chatID string, isDM bool) (*sql.DB, error)
	GetTrajectoryStore(ctx context.Context, chatID string, isDM bool) (*trajectory.SQLiteStore, error)
	GetKnowledgeStore(ctx context.Context, chatID string, isDM bool) (*knowledge.Store, error)
	MaintainKnowledgeChat(ctx context.Context, chatID string, isDM bool, afterID string, limit int) (*KnowledgeMaintenanceResult, error)
	PruneStaleEpisodes(ctx context.Context, chatID string, isDM bool, opts EpisodePruneOptions) (*EpisodePruneReport, error)
}

// DMNotifier delivers optional post-sleep summary notifications to DM chats.
type DMNotifier interface {
	NotifyDM(ctx context.Context, chatID, message string) error
}

// SourceRef identifies a trajectory and revision used to generate a sleep proposal.
type SourceRef struct {
	ID       string `json:"id"`
	Revision int    `json:"revision"`
}

// DuplicateMemoryHint records a pair of active approved memories flagged as potential duplicates.
type DuplicateMemoryHint struct {
	ItemIDA    string  `json:"item_id_a"`
	ItemIDB    string  `json:"item_id_b"`
	Similarity float64 `json:"similarity"`
	Exact      bool    `json:"exact"`
	SnippetA   string  `json:"snippet_a"`
	SnippetB   string  `json:"snippet_b"`
}

// RunSummary captures structured audit details stored in sleep_runs.summary_json.
type RunSummary struct {
	DuplicateMemories []DuplicateMemoryHint `json:"duplicate_memories,omitempty"`
	OrphanCursor      string                `json:"orphan_cursor,omitempty"`
	OrphanSweepEOF    bool                  `json:"orphan_sweep_eof,omitempty"`
	EnqueuedOrphans   int                   `json:"enqueued_orphans,omitempty"`
	ReconciledIndex   int                   `json:"reconciled_index,omitempty"`
	RunsPruned        int                   `json:"runs_pruned,omitempty"`
	ProposalsPruned   int                   `json:"proposals_pruned,omitempty"`
	Notes             []string              `json:"notes,omitempty"`
	Errors            []string              `json:"errors,omitempty"`
}

// RunOptions controls a single RunChat invocation.
type RunOptions struct {
	Trigger     string
	ActorID     string
	DryRun      bool
	RetryFailed bool
}

// RunReport summarizes the outcome of RunChat.
type RunReport struct {
	RunID                  string     `json:"run_id"`
	FrontendID             string     `json:"frontend_id"`
	ChatID                 string     `json:"chat_id"`
	IsDM                   bool       `json:"is_dm"`
	DryRun                 bool       `json:"dry_run"`
	SkippedBusy            bool       `json:"skipped_busy,omitempty"`
	Status                 string     `json:"status"`
	TrajectoriesScanned    int        `json:"trajectories_scanned"`
	TrajectoriesConsol     int        `json:"trajectories_consolidated"`
	TrajectoriesSkipped    int        `json:"trajectories_skipped"`
	SkillsProposed         int        `json:"skills_proposed"`
	SkillRevisionsProposed int        `json:"skill_revisions_proposed"`
	ProposerCalls          int        `json:"proposer_calls"`
	MemoriesExpired        int        `json:"memories_expired"`
	DuplicatesFlagged      int        `json:"duplicates_flagged"`
	EpisodesPruned         int        `json:"episodes_pruned"`
	PendingProposalsAfter  int        `json:"pending_proposals_after"`
	Summary                RunSummary `json:"summary"`
}

// StatusReport summarizes read-only sleep consolidation state for a chat/actor.
type StatusReport struct {
	ChatID                 string   `json:"chat_id"`
	ActorID                string   `json:"actor_id"`
	IsDM                   bool     `json:"is_dm"`
	UnconsolidatedCount    int      `json:"unconsolidated_count"`
	FailedCount            int      `json:"failed_count,omitempty"`
	PendingSkillProposals  int      `json:"pending_skill_proposals"`
	LastRunID              string   `json:"last_run_id,omitempty"`
	LastRunStatus          string   `json:"last_run_status,omitempty"`
	LastRunStartedAt       int64    `json:"last_run_started_at,omitempty"`
	LastRunFinishedAt      int64    `json:"last_run_finished_at,omitempty"`
	LastRunSkillsProposed  int      `json:"last_run_skills_proposed,omitempty"`
	LastRunRevisionsProp   int      `json:"last_run_revisions_proposed,omitempty"`
	LastRunMemoriesExpired int      `json:"last_run_memories_expired,omitempty"`
	LastRunEpisodesPruned  int      `json:"last_run_episodes_pruned,omitempty"`
	LastRunError           string   `json:"last_run_error,omitempty"`
	Warnings               []string `json:"warnings,omitempty"`
}

// ProposalProvenance exposes sleep_proposals metadata for /skill show provenance rendering.
type ProposalProvenance struct {
	ProposalID         string      `json:"proposal_id"`
	SleepRunID         string      `json:"sleep_run_id"`
	Action             string      `json:"action"`
	Rationale          string      `json:"rationale"`
	SourceTrajectories []SourceRef `json:"source_trajectories"`
	CreatedAt          int64       `json:"created_at"`
}

// ChatLeaseKey returns the canonical sleep_claims key for a chat target.
func ChatLeaseKey(frontendID, chatID string, isDM bool) string {
	if !isDM || chatID == "townhall" {
		return "townhall"
	}
	fe := strings.TrimSpace(frontendID)
	if fe == "" {
		fe = "unknown"
	}
	return fmt.Sprintf("dm:%s:%s", fe, chatID)
}

// AcquireClaim attempts to acquire or take over an expired per-chat sleep lease.
func AcquireClaim(ctx context.Context, db *sql.DB, chatKey, ownerID string, ttl time.Duration, nowUnix int64) (bool, error) {
	if db == nil {
		return false, errors.New("database connection is nil")
	}
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	if nowUnix <= 0 {
		nowUnix = time.Now().Unix()
	}
	expiresAt := nowUnix + int64(ttl.Seconds())
	if expiresAt <= nowUnix {
		expiresAt = nowUnix + 1
	}

	var acquired bool
	err := withRetryTx(ctx, db, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(ctx, `
			INSERT INTO sleep_claims (chat_key, owner_id, expires_at)
			VALUES (?, ?, ?)
			ON CONFLICT(chat_key) DO UPDATE SET
				owner_id = excluded.owner_id,
				expires_at = excluded.expires_at
			WHERE sleep_claims.expires_at <= ? OR sleep_claims.owner_id = excluded.owner_id
		`, chatKey, ownerID, expiresAt, nowUnix)
		if err != nil {
			return fmt.Errorf("acquire sleep claim: %w", err)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		acquired = n == 1
		return nil
	})
	return acquired, err
}

// RenewClaim extends an active lease owned by ownerID, returning ErrLeaseLost if ownership was lost or expired.
func RenewClaim(ctx context.Context, db *sql.DB, chatKey, ownerID string, ttl time.Duration, nowUnix int64) error {
	if db == nil {
		return errors.New("database connection is nil")
	}
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	if nowUnix <= 0 {
		nowUnix = time.Now().Unix()
	}
	expiresAt := nowUnix + int64(ttl.Seconds())
	if expiresAt <= nowUnix {
		expiresAt = nowUnix + 1
	}

	return withRetryTx(ctx, db, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(ctx, `
			UPDATE sleep_claims
			SET expires_at = ?
			WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
		`, expiresAt, chatKey, ownerID, nowUnix)
		if err != nil {
			return fmt.Errorf("renew sleep claim: %w", err)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		if n == 0 {
			return ErrLeaseLost
		}
		return nil
	})
}

// VerifyClaimTx checks inside an active SQLite transaction that ownerID still holds an unexpired lease.
func VerifyClaimTx(ctx context.Context, tx *sql.Tx, chatKey, ownerID string, nowUnix int64) error {
	if tx == nil {
		return errors.New("transaction is nil")
	}
	if nowUnix <= 0 {
		nowUnix = time.Now().Unix()
	}
	var ok int
	err := tx.QueryRowContext(ctx, `
		SELECT 1 FROM sleep_claims
		WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
	`, chatKey, ownerID, nowUnix).Scan(&ok)
	if errors.Is(err, sql.ErrNoRows) {
		return ErrLeaseLost
	}
	if err != nil {
		return fmt.Errorf("verify sleep claim: %w", err)
	}
	return nil
}

// ReleaseClaim deletes the sleep lease only if still owned by ownerID.
func ReleaseClaim(ctx context.Context, db *sql.DB, chatKey, ownerID string) error {
	if db == nil {
		return nil
	}
	_, err := db.ExecContext(ctx, "DELETE FROM sleep_claims WHERE chat_key = ? AND owner_id = ?", chatKey, ownerID)
	return err
}

// GetState reads a key from sleep_state, returning ("", false, nil) if the table or key does not exist.
func GetState(ctx context.Context, db *sql.DB, key string) (string, bool, error) {
	exists, err := tableExists(ctx, db, "sleep_state")
	if err != nil || !exists {
		return "", false, err
	}
	var val string
	err = db.QueryRowContext(ctx, "SELECT value FROM sleep_state WHERE key = ?", key).Scan(&val)
	if errors.Is(err, sql.ErrNoRows) {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	return val, true, nil
}

// SetStateTx upserts a sleep_state entry inside tx after verifying lease ownership.
func SetStateTx(ctx context.Context, tx *sql.Tx, chatKey, ownerID, key, value string, nowUnix int64) error {
	if err := VerifyClaimTx(ctx, tx, chatKey, ownerID, nowUnix); err != nil {
		return err
	}
	if nowUnix <= 0 {
		nowUnix = time.Now().Unix()
	}
	_, err := tx.ExecContext(ctx, `
		INSERT INTO sleep_state (key, value, updated_at)
		VALUES (?, ?, ?)
		ON CONFLICT(key) DO UPDATE SET
			value = excluded.value,
			updated_at = excluded.updated_at
	`, key, value, nowUnix)
	return err
}

// LookupProposalProvenance queries sleep_proposals for provenance associated with a skill version_id.
func LookupProposalProvenance(ctx context.Context, db *sql.DB, versionID string) (*ProposalProvenance, bool, error) {
	if db == nil || strings.TrimSpace(versionID) == "" {
		return nil, false, nil
	}
	exists, err := tableExists(ctx, db, "sleep_proposals")
	if err != nil || !exists {
		return nil, false, err
	}

	var prov ProposalProvenance
	var srcJSON string
	err = db.QueryRowContext(ctx, `
		SELECT id, sleep_run_id, action, rationale, source_trajectories_json, created_at
		FROM sleep_proposals
		WHERE version_id = ?
		ORDER BY created_at DESC
		LIMIT 1
	`, versionID).Scan(&prov.ProposalID, &prov.SleepRunID, &prov.Action, &prov.Rationale, &srcJSON, &prov.CreatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, fmt.Errorf("lookup sleep proposal provenance: %w", err)
	}
	if srcJSON != "" {
		if err := json.Unmarshal([]byte(srcJSON), &prov.SourceTrajectories); err != nil {
			return nil, false, fmt.Errorf("decode proposal source trajectories: %w", err)
		}
	}
	return &prov, true, nil
}
