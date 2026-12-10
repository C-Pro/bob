package sleep

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"bob/internal/config"
	"bob/internal/trajectory"

	"github.com/google/uuid"
)

// Engine coordinates Phase 2 non-parametric sleep passes and read-only status/dry-run inspection.
type Engine struct {
	cfg      *config.Config
	provider TargetProvider
	proposer Proposer
	now      func() time.Time
}

// NewEngine creates a sleep Engine.
func NewEngine(cfg *config.Config, provider TargetProvider, proposer Proposer) *Engine {
	return &Engine{
		cfg:      cfg,
		provider: provider,
		proposer: proposer,
		now:      time.Now,
	}
}

// SetNow overrides the engine clock for deterministic testing.
func (e *Engine) SetNow(fn func() time.Time) {
	if e != nil && fn != nil {
		e.now = fn
	}
}

func (e *Engine) leaseTTL() time.Duration {
	ttl := 5 * time.Minute
	if e.cfg != nil && e.cfg.SleepChatTimeout > ttl {
		ttl = e.cfg.SleepChatTimeout
	}
	return ttl
}

func (e *Engine) nowTime() time.Time {
	if e != nil && e.now != nil {
		return e.now()
	}
	return time.Now()
}

func (e *Engine) historyRetentionDays() int {
	if e != nil && e.cfg != nil {
		return e.cfg.SleepHistoryRetentionDays
	}
	return config.DefaultSleepHistoryRetentionDays
}

// RunChat executes (or dry-runs) a sleep consolidation and maintenance pass for a single chat target.
func (e *Engine) RunChat(ctx context.Context, target ChatTarget, opts RunOptions) (*RunReport, error) {
	if e == nil || e.provider == nil {
		return nil, errors.New("sleep engine provider is not initialized")
	}
	if opts.Trigger == "" {
		opts.Trigger = TriggerCLI
	}
	if !target.IsDM || target.ChatID == "townhall" {
		target.ChatID = "townhall"
		target.IsDM = false
	}
	if target.IsDM && !target.MaintenanceOnly && strings.TrimSpace(target.FrontendID) == "" {
		return nil, errors.New("DM sleep target requires non-empty frontend_id")
	}

	if opts.DryRun {
		return e.dryRunChat(ctx, target, opts)
	}

	rawDB, err := e.provider.GetRawDB(ctx, target.ChatID, target.IsDM)
	if err != nil {
		return nil, fmt.Errorf("open raw db for %s: %w", target.ChatID, err)
	}
	if err := EnsureSleepSchema(ctx, rawDB); err != nil {
		return nil, fmt.Errorf("ensure sleep schema for %s: %w", target.ChatID, err)
	}

	chatKey := ChatLeaseKey(target.FrontendID, target.ChatID, target.IsDM)
	ownerID := "sleep_" + uuid.NewString()
	ttl := e.leaseTTL()
	nowUnix := e.now().Unix()

	acquired, err := AcquireClaim(ctx, rawDB, chatKey, ownerID, ttl, nowUnix)
	if err != nil {
		return nil, err
	}
	if !acquired {
		return &RunReport{
			FrontendID:  target.FrontendID,
			ChatID:      target.ChatID,
			IsDM:        target.IsDM,
			SkippedBusy: true,
			Status:      RunStatusCompleted,
		}, nil
	}
	defer func() {
		relCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Second)
		defer cancel()
		_ = ReleaseClaim(relCtx, rawDB, chatKey, ownerID)
	}()

	lease := &leaseContext{
		db:        rawDB,
		chatKey:   chatKey,
		ownerID:   ownerID,
		ttl:       ttl,
		lastAt:    e.nowTime(),
		nowFn:     e.nowTime,
		expiresAt: nowUnix + int64(ttl.Seconds()),
	}

	if err := reapStaleRunningRunsClaimed(ctx, rawDB, lease, target.ChatID); err != nil {
		return nil, err
	}

	if !target.IsDM {
		return e.runTownhallPass(ctx, rawDB, lease, target, opts)
	}
	return e.runDMPass(ctx, rawDB, lease, target, opts)
}

func (e *Engine) runTownhallPass(ctx context.Context, rawDB *sql.DB, lease *leaseContext, target ChatTarget, opts RunOptions) (*RunReport, error) {
	tStore, err := e.provider.GetTrajectoryStore(ctx, "townhall", false)
	if err != nil {
		return nil, fmt.Errorf("get townhall trajectory store: %w", err)
	}

	runID := "sleep_" + uuid.NewString()
	report := &RunReport{
		RunID:      runID,
		FrontendID: target.FrontendID,
		ChatID:     "townhall",
		IsDM:       false,
		Status:     RunStatusRunning,
	}

	if err := insertRunClaimed(ctx, rawDB, lease, runID, target.FrontendID, "townhall", "", opts.Trigger, false); err != nil {
		return nil, err
	}

	retentionDays := 90
	if e.cfg != nil {
		retentionDays = e.cfg.SleepEpisodeRetentionDays
	}

	if err := e.runTownhallMaintenance(ctx, rawDB, lease, target, retentionDays, report); err != nil {
		if errors.Is(err, ErrLeaseLost) {
			_ = failRunBestEffort(ctx, rawDB, lease, runID, report, err)
			return report, err
		}
	}

	// Mark Townhall unconsolidated trajectories 'skipped' at their current revision without calling proposer.
	for {
		if err := lease.maybeRenew(ctx); err != nil {
			_ = failRunBestEffort(ctx, rawDB, lease, runID, report, err)
			return report, err
		}
		trajs, listErr := tStore.ListUnconsolidated(ctx, trajectory.ListUnconsolidatedOptions{
			ScopeID:     "townhall",
			Limit:       100,
			MaxAttempts: 3,
		})
		if listErr != nil {
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("list townhall trajectories: %s", SanitizeError(listErr, 256)))
			break
		}
		if len(trajs) == 0 {
			break
		}
		report.TrajectoriesScanned += len(trajs)
		for _, traj := range trajs {
			changed, markErr := markConsolidatedClaimed(ctx, rawDB, lease, traj.ID, traj.Revision, trajectory.ConsolidationStatusSkipped, e.now().UTC())
			if markErr != nil {
				_ = failRunBestEffort(ctx, rawDB, lease, runID, report, markErr)
				return report, markErr
			}
			if changed {
				report.TrajectoriesSkipped++
			}
		}
		if len(trajs) < 100 {
			break
		}
	}

	report.Status = RunStatusCompleted
	if len(report.Summary.Errors) > 0 {
		report.Status = RunStatusPartial
	}
	if err := completeRunClaimed(ctx, rawDB, lease, runID, report, ""); err != nil {
		return report, err
	}
	return report, nil
}

func (e *Engine) runDMPass(ctx context.Context, rawDB *sql.DB, lease *leaseContext, target ChatTarget, opts RunOptions) (*RunReport, error) {
	tStore, err := e.provider.GetTrajectoryStore(ctx, target.ChatID, true)
	if err != nil {
		return nil, fmt.Errorf("get dm trajectory store: %w", err)
	}

	retentionDays := 90
	maxTraj := 20
	maxCalls := 5
	maxPending := 5
	if e.cfg != nil {
		retentionDays = e.cfg.SleepEpisodeRetentionDays
		if e.cfg.SleepMaxTrajectoriesPerChat > 0 {
			maxTraj = e.cfg.SleepMaxTrajectoriesPerChat
		}
		if e.cfg.SleepMaxProposerCallsPerPass > 0 {
			maxCalls = e.cfg.SleepMaxProposerCallsPerPass
		}
		if e.cfg.SleepMaxPendingProposalsPerChat > 0 {
			maxPending = e.cfg.SleepMaxPendingProposalsPerChat
		}
	}

	if target.MaintenanceOnly {
		runID := "sleep_" + uuid.NewString()
		report := &RunReport{
			RunID:      runID,
			FrontendID: target.FrontendID,
			ChatID:     target.ChatID,
			IsDM:       true,
			Status:     RunStatusRunning,
		}
		if err := insertRunClaimed(ctx, rawDB, lease, runID, target.FrontendID, target.ChatID, "", opts.Trigger, false); err != nil {
			return nil, err
		}
		report.Summary.Notes = append(report.Summary.Notes, "canonical DM identity empty or ambiguous; ran episode maintenance only")
		epReport, epErr := e.provider.PruneStaleEpisodes(ctx, target.ChatID, true, EpisodePruneOptions{
			RetentionDays: retentionDays,
			Now:           e.nowTime(),
		})
		if epErr != nil {
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("prune episodes: %s", SanitizeError(epErr, 256)))
			report.Status = RunStatusPartial
		} else {
			if epReport != nil {
				report.EpisodesPruned = epReport.DuplicatesPruned + epReport.ExpiredPruned
			}
			report.Status = RunStatusCompleted
		}
		if runsPruned, propsPruned, histErr := pruneSleepHistoryClaimed(ctx, rawDB, lease, target.ChatID, e.historyRetentionDays()); histErr != nil {
			if errors.Is(histErr, ErrLeaseLost) {
				_ = failRunBestEffort(ctx, rawDB, lease, runID, report, histErr)
				return report, histErr
			}
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("prune sleep history: %s", SanitizeError(histErr, 256)))
			report.Status = RunStatusPartial
		} else {
			report.Summary.RunsPruned += runsPruned
			report.Summary.ProposalsPruned += propsPruned
		}
		if err := completeRunClaimed(ctx, rawDB, lease, runID, report, ""); err != nil {
			return report, err
		}
		return report, nil
	}

	kStore, err := e.provider.GetKnowledgeStore(ctx, target.ChatID, true)
	if err != nil {
		return nil, fmt.Errorf("get dm knowledge store: %w", err)
	}

	actors := resolveTargetActors(ctx, rawDB, target, opts.ActorID)
	overall := &RunReport{
		FrontendID: target.FrontendID,
		ChatID:     target.ChatID,
		IsDM:       true,
		Status:     RunStatusCompleted,
	}

	// Run shared per-DB Phase 2.3 maintenance once before per-actor reflection passes.
	if err := runDMKnowledgeMaintenance(
		ctx, e.provider, rawDB, kStore, lease,
		target.ChatID, retentionDays, e.historyRetentionDays(), overall,
	); err != nil {
		return overall, err
	}

	if len(actors) == 0 {
		// Record a maintenance-only sleep_runs audit row if no actor has trajectories/knowledge yet.
		runID := "sleep_" + uuid.NewString()
		overall.RunID = runID
		if err := insertRunClaimed(ctx, rawDB, lease, runID, target.FrontendID, target.ChatID, "", opts.Trigger, false); err != nil {
			return overall, err
		}
		if len(overall.Summary.Errors) > 0 {
			overall.Status = RunStatusPartial
		}
		if err := completeRunClaimed(ctx, rawDB, lease, runID, overall, ""); err != nil {
			return overall, err
		}
		return overall, nil
	}

	for i, actorID := range actors {
		remainingTraj := maxTraj - overall.TrajectoriesScanned
		remainingCalls := maxCalls - overall.ProposerCalls
		if remainingTraj <= 0 {
			break
		}
		if err := lease.maybeRenew(ctx); err != nil {
			return overall, err
		}
		runID := "sleep_" + uuid.NewString()
		actorReport := &RunReport{
			RunID:      runID,
			FrontendID: target.FrontendID,
			ChatID:     target.ChatID,
			IsDM:       true,
			Status:     RunStatusRunning,
		}
		if i == 0 {
			actorReport.MemoriesExpired = overall.MemoriesExpired
			actorReport.EpisodesPruned = overall.EpisodesPruned
			actorReport.Summary.EnqueuedOrphans = overall.Summary.EnqueuedOrphans
			actorReport.Summary.ReconciledIndex = overall.Summary.ReconciledIndex
			actorReport.Summary.OrphanCursor = overall.Summary.OrphanCursor
			actorReport.Summary.OrphanSweepEOF = overall.Summary.OrphanSweepEOF
			actorReport.Summary.RunsPruned = overall.Summary.RunsPruned
			actorReport.Summary.ProposalsPruned = overall.Summary.ProposalsPruned
			actorReport.Summary.Errors = append(actorReport.Summary.Errors, overall.Summary.Errors...)
		}

		if err := insertRunClaimed(ctx, rawDB, lease, runID, target.FrontendID, target.ChatID, actorID, opts.Trigger, false); err != nil {
			return overall, err
		}

		reflErr := runDMReflection(
			ctx, rawDB, tStore, kStore, e.proposer, lease,
			runID, target.FrontendID, target.ChatID, actorID,
			remainingTraj, remainingCalls, maxPending, opts.RetryFailed, actorReport,
		)
		if reflErr != nil {
			_ = failRunBestEffort(ctx, rawDB, lease, runID, actorReport, reflErr)
			return overall, reflErr
		}

		hints, dupErr := flagDuplicateMemories(ctx, kStore, target.ChatID, actorID)
		if dupErr != nil {
			actorReport.Summary.Errors = append(actorReport.Summary.Errors, fmt.Sprintf("duplicate memory scan: %s", SanitizeError(dupErr, 256)))
		} else if len(hints) > 0 {
			actorReport.DuplicatesFlagged = len(hints)
			actorReport.Summary.DuplicateMemories = hints
		}

		actorReport.Status = RunStatusCompleted
		if len(actorReport.Summary.Errors) > 0 {
			actorReport.Status = RunStatusPartial
		}
		if err := completeRunClaimed(ctx, rawDB, lease, runID, actorReport, ""); err != nil {
			return overall, err
		}

		if overall.RunID == "" {
			overall.RunID = runID
		}
		overall.TrajectoriesScanned += actorReport.TrajectoriesScanned
		overall.TrajectoriesConsol += actorReport.TrajectoriesConsol
		overall.TrajectoriesSkipped += actorReport.TrajectoriesSkipped
		overall.SkillsProposed += actorReport.SkillsProposed
		overall.SkillRevisionsProposed += actorReport.SkillRevisionsProposed
		overall.ProposerCalls += actorReport.ProposerCalls
		overall.DuplicatesFlagged += actorReport.DuplicatesFlagged
		overall.Summary.DuplicateMemories = append(overall.Summary.DuplicateMemories, actorReport.Summary.DuplicateMemories...)
		overall.Summary.Notes = append(overall.Summary.Notes, actorReport.Summary.Notes...)
		if i == 0 {
			overall.Summary.Errors = append([]string(nil), actorReport.Summary.Errors...)
		} else {
			overall.Summary.Errors = append(overall.Summary.Errors, actorReport.Summary.Errors...)
		}
		if actorReport.Status == RunStatusPartial {
			overall.Status = RunStatusPartial
		}
	}

	if opts.ActorID != "" {
		if cnt, err := countPendingProposalsReadWrite(ctx, rawDB, target.ChatID, opts.ActorID); err == nil {
			overall.PendingProposalsAfter = cnt
		}
	}

	return overall, nil
}

// Status returns read-only consolidation and pending proposal metrics for a chat/actor without mutating DBs.
func (e *Engine) Status(ctx context.Context, target ChatTarget, actorID string) (*StatusReport, error) {
	if !target.IsDM || target.ChatID == "townhall" {
		target.ChatID = "townhall"
		target.IsDM = false
	}
	res := &StatusReport{
		ChatID:  target.ChatID,
		ActorID: actorID,
		IsDM:    target.IsDM,
	}

	if e != nil && e.cfg != nil && e.cfg.SleepCrossOriginPrivateBlocked() {
		res.Warnings = append(res.Warnings, "cross-origin sleep proposer is configured without sleep.proposer_allow_cross_origin_private; DM reflection groups will be denied")
	}

	dbPath := target.DBPath
	if dbPath == "" {
		return res, nil
	}
	roDB, exists, err := openReadOnlyDB(dbPath)
	if err != nil {
		return nil, err
	}
	if !exists {
		return res, nil
	}
	defer func() { _ = roDB.Close() }()

	if hasTraj, err := tableExists(ctx, roDB, "agent_trajectories"); err != nil {
		return nil, err
	} else if hasTraj {
		hasConsCol, colErr := columnExists(ctx, roDB, "agent_trajectories", "consolidated_revision")
		if colErr != nil {
			return nil, colErr
		}
		var q string
		var args []any
		if hasConsCol {
			q = "SELECT COUNT(*) FROM agent_trajectories WHERE consolidated_revision < revision AND consolidation_attempts < 3 AND consolidation_status != 'failed'"
		} else {
			q = "SELECT COUNT(*) FROM agent_trajectories WHERE 1=1"
		}
		if target.FrontendID != "" {
			q += " AND frontend_id = ?"
			args = append(args, target.FrontendID)
		}
		if target.ChatID != "" {
			q += " AND scope_id = ?"
			args = append(args, target.ChatID)
		}
		if actorID != "" {
			q += " AND actor_id = ?"
			args = append(args, actorID)
		}
		if err := roDB.QueryRowContext(ctx, q, args...).Scan(&res.UnconsolidatedCount); err != nil {
			return nil, fmt.Errorf("query unconsolidated trajectory count: %w", err)
		}

		if hasConsCol {
			fq := "SELECT COUNT(*) FROM agent_trajectories WHERE consolidated_revision < revision AND (consolidation_attempts >= 3 OR consolidation_status = 'failed')"
			var fArgs []any
			if target.FrontendID != "" {
				fq += " AND frontend_id = ?"
				fArgs = append(fArgs, target.FrontendID)
			}
			if target.ChatID != "" {
				fq += " AND scope_id = ?"
				fArgs = append(fArgs, target.ChatID)
			}
			if actorID != "" {
				fq += " AND actor_id = ?"
				fArgs = append(fArgs, actorID)
			}
			if err := roDB.QueryRowContext(ctx, fq, fArgs...).Scan(&res.FailedCount); err != nil {
				return nil, fmt.Errorf("query failed trajectory count: %w", err)
			}
		}
	}

	if hasSkills, err := tableExists(ctx, roDB, "skill_versions"); err != nil {
		return nil, err
	} else if hasSkills {
		q := `
			SELECT COUNT(*) FROM skill_versions v
			JOIN knowledge_items i ON v.item_id = i.id
			WHERE v.status = 'proposed' AND i.status NOT IN ('forgotten', 'archived')
		`
		var args []any
		if target.ChatID != "" {
			q += " AND v.chat_id = ?"
			args = append(args, target.ChatID)
		}
		if actorID != "" {
			q += " AND v.user_id = ?"
			args = append(args, actorID)
		}
		if err := roDB.QueryRowContext(ctx, q, args...).Scan(&res.PendingSkillProposals); err != nil {
			return nil, fmt.Errorf("query pending skill proposal count: %w", err)
		}
	}

	if hasRuns, err := tableExists(ctx, roDB, "sleep_runs"); err != nil {
		return nil, err
	} else if hasRuns {
		q := `
			SELECT id, status, started_at, COALESCE(finished_at, 0),
			       skills_proposed, skill_revisions_proposed, memories_expired, episodes_pruned, error
			FROM sleep_runs
			WHERE chat_id = ?
		`
		args := []any{target.ChatID}
		if actorID != "" {
			q += " AND (actor_id = ? OR actor_id = '')"
			args = append(args, actorID)
		}
		q += " ORDER BY started_at DESC, rowid DESC LIMIT 1"
		err := roDB.QueryRowContext(ctx, q, args...).Scan(
			&res.LastRunID, &res.LastRunStatus, &res.LastRunStartedAt, &res.LastRunFinishedAt,
			&res.LastRunSkillsProposed, &res.LastRunRevisionsProp,
			&res.LastRunMemoriesExpired, &res.LastRunEpisodesPruned, &res.LastRunError,
		)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return nil, fmt.Errorf("query last sleep run: %w", err)
		}
		if res.LastRunStatus == RunStatusRunning {
			activeLease := false
			if hasClaims, cErr := tableExists(ctx, roDB, "sleep_claims"); cErr != nil {
				return nil, cErr
			} else if hasClaims {
				var ok int
				claimErr := roDB.QueryRowContext(ctx, `
					SELECT 1 FROM sleep_claims
					WHERE chat_key = ? AND expires_at > ?
				`, ChatLeaseKey(target.FrontendID, target.ChatID, target.IsDM), e.nowTime().Unix()).Scan(&ok)
				if claimErr == nil {
					activeLease = true
				} else if !errors.Is(claimErr, sql.ErrNoRows) {
					return nil, fmt.Errorf("query sleep claim state: %w", claimErr)
				}
			}
			if !activeLease {
				res.LastRunStatus = RunStatusFailed
				if res.LastRunError == "" {
					res.LastRunError = "interrupted or lease lost"
				}
			}
		}
	}

	return res, nil
}

// dryRunChat inspects an existing SQLite DB in strict mode=ro without performing any schema migration or write.
func (e *Engine) dryRunChat(ctx context.Context, target ChatTarget, opts RunOptions) (*RunReport, error) {
	report := &RunReport{
		FrontendID: target.FrontendID,
		ChatID:     target.ChatID,
		IsDM:       target.IsDM,
		DryRun:     true,
		Status:     RunStatusCompleted,
	}

	roDB, exists, err := openReadOnlyDB(target.DBPath)
	if err != nil {
		return nil, err
	}
	if !exists {
		report.Summary.Notes = append(report.Summary.Notes, "database does not exist yet; dry-run is a no-op")
		return report, nil
	}
	defer func() { _ = roDB.Close() }()

	if target.IsDM && target.MaintenanceOnly {
		report.Summary.Notes = append(report.Summary.Notes, "canonical DM identity empty or ambiguous; dry-run covers episode maintenance only")
	} else if hasTraj, err := tableExists(ctx, roDB, "agent_trajectories"); err != nil {
		return nil, err
	} else if hasTraj {
		hasConsCol, colErr := columnExists(ctx, roDB, "agent_trajectories", "consolidated_revision")
		if colErr != nil {
			return nil, colErr
		}
		var q string
		var args []any
		if hasConsCol {
			if opts.RetryFailed {
				q = "SELECT payload FROM agent_trajectories WHERE consolidated_revision < revision"
				report.Summary.Notes = append(report.Summary.Notes, "dry-run includes failed trajectories (--retry-failed)")
			} else {
				q = "SELECT payload FROM agent_trajectories WHERE consolidated_revision < revision AND consolidation_attempts < 3 AND consolidation_status != 'failed'"
			}
		} else {
			q = "SELECT payload FROM agent_trajectories WHERE 1=1"
		}
		if target.FrontendID != "" {
			q += " AND frontend_id = ?"
			args = append(args, target.FrontendID)
		}
		if target.ChatID != "" {
			q += " AND scope_id = ?"
			args = append(args, target.ChatID)
		}
		if opts.ActorID != "" {
			q += " AND actor_id = ?"
			args = append(args, opts.ActorID)
		}

		rows, qErr := roDB.QueryContext(ctx, q, args...)
		if qErr != nil {
			return nil, fmt.Errorf("dry-run query trajectories: %w", qErr)
		}
		var eligible []*trajectory.Trajectory
		for rows.Next() {
			var payloadBytes []byte
			if scanErr := rows.Scan(&payloadBytes); scanErr != nil {
				_ = rows.Close()
				return nil, fmt.Errorf("dry-run scan trajectory: %w", scanErr)
			}
			var traj trajectory.Trajectory
			if uErr := json.Unmarshal(payloadBytes, &traj); uErr != nil {
				_ = rows.Close()
				return nil, fmt.Errorf("dry-run unmarshal trajectory: %w", uErr)
			}
			eligible = append(eligible, &traj)
		}
		if rErr := rows.Err(); rErr != nil {
			_ = rows.Close()
			return nil, rErr
		}
		if cErr := rows.Close(); cErr != nil {
			return nil, cErr
		}

		sort.SliceStable(eligible, func(i, j int) bool {
			ti, tj := trajectory.ConsolidationTier(eligible[i]), trajectory.ConsolidationTier(eligible[j])
			if ti != tj {
				return ti < tj
			}
			return eligible[i].CompletedAt.After(eligible[j].CompletedAt)
		})

		limit := config.DefaultSleepMaxTrajectoriesPerChat
		if e.cfg != nil && e.cfg.SleepMaxTrajectoriesPerChat > 0 {
			limit = e.cfg.SleepMaxTrajectoriesPerChat
		}
		if !target.IsDM {
			report.TrajectoriesScanned += len(eligible)
			report.TrajectoriesSkipped += len(eligible)
		} else if len(eligible) > 0 && limit > 0 {
			var highCount, lowCount int
			for _, traj := range eligible {
				if trajectory.ConsolidationTier(traj) >= 4 {
					lowCount++
				} else {
					highCount++
				}
			}
			lowReserve := lowSignalReserveBudget(limit)
			takeLow := min(lowCount, lowReserve)
			takeHigh := min(highCount, limit-takeLow)
			extraLow := min(lowCount-takeLow, limit-takeLow-takeHigh)
			report.TrajectoriesScanned += takeLow + extraLow + takeHigh
			report.TrajectoriesSkipped += takeLow + extraLow
		}
	}

	if target.IsDM && !target.MaintenanceOnly {
		if hasMem, err := tableExists(ctx, roDB, "memory_versions"); err != nil {
			return nil, err
		} else if hasMem {
			if err := roDB.QueryRowContext(ctx, `
				SELECT COUNT(*) FROM (
					SELECT 1 FROM memory_versions
					WHERE status = 'approved' AND expires_at IS NOT NULL AND expires_at <= ?
					LIMIT ?
				)
			`, e.now().Unix(), defaultMaintenanceLimit).Scan(&report.MemoriesExpired); err != nil {
				return nil, fmt.Errorf("dry-run query expired memories: %w", err)
			}
		}
	}

	if hasEp, err := tableExists(ctx, roDB, "memory_episodes"); err != nil {
		return nil, err
	} else if hasEp {
		retentionDays := config.DefaultSleepEpisodeRetentionDays
		if e.cfg != nil {
			retentionDays = e.cfg.SleepEpisodeRetentionDays
		}
		if retentionDays > 0 {
			cutoff := e.now().AddDate(0, 0, -retentionDays).Unix()
			if err := roDB.QueryRowContext(ctx, `
				SELECT COUNT(*) FROM memory_episodes
				WHERE chat_id = ? AND model_derived = 1 AND task_status != 'ongoing' AND end_time < ?
			`, target.ChatID, cutoff).Scan(&report.EpisodesPruned); err != nil {
				return nil, fmt.Errorf("dry-run query stale episodes: %w", err)
			}
		}
	}

	report.Summary.Notes = append(report.Summary.Notes, "dry-run completed read-only; zero writes, embeddings, or proposer calls executed")
	if e != nil && e.cfg != nil && e.cfg.SleepCrossOriginPrivateBlocked() {
		report.Summary.Notes = append(report.Summary.Notes, "warning: cross-origin sleep proposer is configured without sleep.proposer_allow_cross_origin_private; DM reflection groups will be denied")
	}
	return report, nil
}

func (e *Engine) runTownhallMaintenance(ctx context.Context, rawDB *sql.DB, lease *leaseContext, _ ChatTarget, retentionDays int, report *RunReport) error {
	epReport, epErr := e.provider.PruneStaleEpisodes(ctx, "townhall", false, EpisodePruneOptions{
		RetentionDays: retentionDays,
		Now:           e.nowTime(),
	})
	if epErr != nil {
		report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("prune townhall episodes: %s", SanitizeError(epErr, 256)))
	} else if epReport != nil {
		report.EpisodesPruned += epReport.DuplicatesPruned + epReport.ExpiredPruned
	}

	runsPruned, propsPruned, histErr := pruneSleepHistoryClaimed(ctx, rawDB, lease, "townhall", e.historyRetentionDays())
	if histErr != nil {
		if errors.Is(histErr, ErrLeaseLost) {
			return ErrLeaseLost
		}
		report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("prune townhall sleep history: %s", SanitizeError(histErr, 256)))
	} else {
		report.Summary.RunsPruned += runsPruned
		report.Summary.ProposalsPruned += propsPruned
	}
	return nil
}

func reapStaleRunningRunsClaimed(ctx context.Context, rawDB *sql.DB, lease *leaseContext, chatID string) error {
	if rawDB == nil || lease == nil {
		return nil
	}
	return withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, `
			UPDATE sleep_runs
			SET status = ?,
			    finished_at = ?,
			    error = CASE WHEN error = '' THEN 'interrupted or lease lost' ELSE error END
			WHERE chat_id = ?
			  AND status = ?
			  AND EXISTS (
			      SELECT 1 FROM sleep_claims
			      WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
			  )
		`, RunStatusFailed, nowUnix, chatID, RunStatusRunning, lease.chatKey, lease.ownerID, nowUnix)
		return err
	})
}

func resolveTargetActors(ctx context.Context, rawDB *sql.DB, target ChatTarget, explicitActor string) []string {
	if strings.TrimSpace(explicitActor) != "" {
		return []string{strings.TrimSpace(explicitActor)}
	}
	seen := make(map[string]struct{})
	for _, a := range target.KnownActors {
		if trimmed := strings.TrimSpace(a); trimmed != "" {
			seen[trimmed] = struct{}{}
		}
	}
	if hasTraj, err := tableExists(ctx, rawDB, "agent_trajectories"); err == nil && hasTraj {
		q := "SELECT DISTINCT actor_id FROM agent_trajectories WHERE scope_id = ? AND actor_id != ''"
		args := []any{target.ChatID}
		if target.FrontendID != "" {
			q += " AND frontend_id = ?"
			args = append(args, target.FrontendID)
		}
		rows, err := rawDB.QueryContext(ctx, q, args...)
		if err == nil {
			for rows.Next() {
				var a string
				if scanErr := rows.Scan(&a); scanErr == nil && strings.TrimSpace(a) != "" {
					seen[strings.TrimSpace(a)] = struct{}{}
				}
			}
			_ = rows.Close()
		}
	}
	if hasKnowledge, err := tableExists(ctx, rawDB, "knowledge_items"); err == nil && hasKnowledge {
		rows, err := rawDB.QueryContext(ctx, `
			SELECT DISTINCT user_id FROM knowledge_items
			WHERE chat_id = ? AND user_id != ''
		`, target.ChatID)
		if err == nil {
			for rows.Next() {
				var a string
				if scanErr := rows.Scan(&a); scanErr == nil && strings.TrimSpace(a) != "" {
					seen[strings.TrimSpace(a)] = struct{}{}
				}
			}
			_ = rows.Close()
		}
	}
	out := make([]string, 0, len(seen))
	for a := range seen {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

func insertRunClaimed(
	ctx context.Context,
	rawDB *sql.DB,
	lease *leaseContext,
	runID, frontendID, chatID, actorID, trigger string,
	dryRun bool,
) error {
	dryInt := 0
	if dryRun {
		dryInt = 1
	}
	return withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, `
			INSERT INTO sleep_runs (
				id, frontend_id, chat_id, actor_id, trigger, dry_run, started_at, status
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
		`, runID, frontendID, chatID, actorID, trigger, dryInt, nowUnix, RunStatusRunning)
		return err
	})
}

func completeRunClaimed(ctx context.Context, rawDB *sql.DB, lease *leaseContext, runID string, report *RunReport, errStr string) error {
	summaryBytes, err := json.Marshal(report.Summary)
	if err != nil {
		summaryBytes = []byte("{}")
	}
	writeCtx := ctx
	var cancel context.CancelFunc
	if ctx.Err() != nil {
		writeCtx, cancel = context.WithTimeout(context.WithoutCancel(ctx), 2*time.Second)
		defer cancel()
	}
	return withRetryTx(writeCtx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(writeCtx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}
		res, err := tx.ExecContext(writeCtx, `
			UPDATE sleep_runs
			SET finished_at = ?,
			    status = ?,
			    trajectories_scanned = ?,
			    trajectories_consolidated = ?,
			    trajectories_skipped = ?,
			    skills_proposed = ?,
			    skill_revisions_proposed = ?,
			    memories_expired = ?,
			    duplicates_flagged = ?,
			    episodes_pruned = ?,
			    summary_json = ?,
			    error = ?
			WHERE id = ?
			  AND EXISTS (
			      SELECT 1 FROM sleep_claims
			      WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
			  )
		`,
			nowUnix,
			report.Status,
			report.TrajectoriesScanned,
			report.TrajectoriesConsol,
			report.TrajectoriesSkipped,
			report.SkillsProposed,
			report.SkillRevisionsProposed,
			report.MemoriesExpired,
			report.DuplicatesFlagged,
			report.EpisodesPruned,
			string(summaryBytes),
			truncateUTF8(errStr, defaultMaxErrorBytes),
			runID,
			lease.chatKey,
			lease.ownerID,
			nowUnix,
		)
		if err != nil {
			return err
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

func failRunBestEffort(ctx context.Context, rawDB *sql.DB, lease *leaseContext, runID string, report *RunReport, cause error) error {
	if errors.Is(cause, ErrLeaseLost) {
		return ErrLeaseLost
	}
	report.Status = RunStatusFailed
	errMsg := SanitizeError(cause, defaultMaxErrorBytes)
	cCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Second)
	defer cancel()
	return completeRunClaimed(cCtx, rawDB, lease, runID, report, errMsg)
}

func countPendingProposalsReadWrite(ctx context.Context, db *sql.DB, chatID, actorID string) (int, error) {
	var cnt int
	err := db.QueryRowContext(ctx, `
		SELECT COUNT(*) FROM skill_versions v
		JOIN knowledge_items i ON v.item_id = i.id
		WHERE v.status = 'proposed'
		  AND v.chat_id = ?
		  AND v.user_id = ?
		  AND i.status NOT IN ('forgotten', 'archived')
	`, chatID, actorID).Scan(&cnt)
	return cnt, err
}
