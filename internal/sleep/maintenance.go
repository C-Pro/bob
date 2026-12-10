package sleep

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"unicode"

	"bob/internal/knowledge"
)

const (
	defaultMaintenanceLimit  = 100
	defaultHistoryPruneLimit = 500
	maxDuplicateScanItems    = 100
	nearDuplicateJaccardMin  = 0.90
)

// runDMKnowledgeMaintenance performs Phase 2.3 TTL memory expiration, cursor-based CortexDB orphan sweeping,
// episode pruning, and bounded sleep history retention pruning while renewing and verifying the active lease.
func runDMKnowledgeMaintenance(
	ctx context.Context,
	provider TargetProvider,
	rawDB *sql.DB,
	kStore *knowledge.Store,
	lease *leaseContext,
	chatID string,
	retentionDays int,
	historyRetentionDays int,
	report *RunReport,
) error {
	if lease == nil {
		return ErrLeaseLost
	}

	if kStore != nil {
		if err := lease.maybeRenew(ctx); err != nil {
			return err
		}

		var expired []knowledge.ExpiredMemory
		if err := withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
			nowUnix := lease.nowFn().Unix()
			if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
				return err
			}
			var expErr error
			expired, expErr = kStore.ExpireMemoriesTx(ctx, tx, nowUnix, defaultMaintenanceLimit)
			return expErr
		}); err != nil {
			if errors.Is(err, ErrLeaseLost) {
				return ErrLeaseLost
			}
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("expire memories: %s", SanitizeError(err, 256)))
		} else {
			report.MemoriesExpired += len(expired)
		}

		cursorKey := stateKeyOrphanSweepCursorPrefix + lease.chatKey
		cursor, _, err := GetState(ctx, rawDB, cursorKey)
		if err != nil {
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("read orphan cursor: %s", SanitizeError(err, 256)))
			cursor = ""
		}

		if err := lease.maybeRenew(ctx); err != nil {
			return err
		}
		if err := verifyClaimDirect(ctx, rawDB, lease.chatKey, lease.ownerID, lease.nowFn().Unix()); err != nil {
			return err
		}
		maintRes, maintErr := provider.MaintainKnowledgeChat(ctx, chatID, true, cursor, defaultMaintenanceLimit)
		if maintErr != nil {
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("maintain knowledge index: %s", SanitizeError(maintErr, 256)))
		}
		if maintRes != nil {
			report.Summary.EnqueuedOrphans += maintRes.EnqueuedOrphans
			report.Summary.ReconciledIndex += maintRes.Reconciled
			report.Summary.OrphanCursor = maintRes.NextCursor
			report.Summary.OrphanSweepEOF = maintRes.EOF

			nextVal := maintRes.NextCursor
			if maintRes.EOF {
				nextVal = ""
			}
			if err := lease.maybeRenew(ctx); err != nil {
				return err
			}
			if stateErr := withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
				return SetStateTx(ctx, tx, lease.chatKey, lease.ownerID, cursorKey, nextVal, lease.nowFn().Unix())
			}); stateErr != nil {
				if errors.Is(stateErr, ErrLeaseLost) {
					return ErrLeaseLost
				}
				report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("persist orphan cursor: %s", SanitizeError(stateErr, 256)))
			}
		}
	}

	if err := lease.maybeRenew(ctx); err != nil {
		return err
	}
	if err := verifyClaimDirect(ctx, rawDB, lease.chatKey, lease.ownerID, lease.nowFn().Unix()); err != nil {
		return err
	}
	epReport, epErr := provider.PruneStaleEpisodes(ctx, chatID, true, EpisodePruneOptions{
		RetentionDays: retentionDays,
		Now:           lease.nowFn(),
	})
	if epErr != nil {
		report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("prune stale episodes: %s", SanitizeError(epErr, 256)))
	} else if epReport != nil {
		report.EpisodesPruned += epReport.DuplicatesPruned + epReport.ExpiredPruned
	}

	runsPruned, propsPruned, histErr := pruneSleepHistoryClaimed(ctx, rawDB, lease, chatID, historyRetentionDays)
	if histErr != nil {
		if errors.Is(histErr, ErrLeaseLost) {
			return ErrLeaseLost
		}
		report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("prune sleep history: %s", SanitizeError(histErr, 256)))
	} else {
		report.Summary.RunsPruned += runsPruned
		report.Summary.ProposalsPruned += propsPruned
	}

	return nil
}

func pruneSleepHistoryClaimed(ctx context.Context, rawDB *sql.DB, lease *leaseContext, chatID string, retentionDays int) (runsPruned, proposalsPruned int, err error) {
	if retentionDays <= 0 || rawDB == nil || lease == nil {
		return 0, 0, nil
	}
	cutoffUnix := lease.nowFn().AddDate(0, 0, -retentionDays).Unix()

	err = withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}

		hasSkills, err := tableExistsTx(ctx, tx, "skill_versions")
		if err != nil {
			return err
		}
		hasItems, err := tableExistsTx(ctx, tx, "knowledge_items")
		if err != nil {
			return err
		}
		hasTraj, err := tableExistsTx(ctx, tx, "agent_trajectories")
		if err != nil {
			return err
		}

		var pq strings.Builder
		pq.WriteString(`
			SELECT p.id FROM sleep_proposals p
			WHERE p.chat_id = ?
			  AND p.created_at < ?`)
		pArgs := []any{chatID, cutoffUnix}
		if hasSkills && hasItems {
			pq.WriteString(`
			  AND NOT (
			      p.version_id != '' AND EXISTS (
			          SELECT 1 FROM skill_versions v
			          JOIN knowledge_items i ON v.item_id = i.id
			          WHERE v.id = p.version_id
			            AND v.status IN ('proposed', 'approved')
			            AND i.status NOT IN ('forgotten', 'archived')
			      )
			  )`)
		} else {
			pq.WriteString(`
			  AND p.version_id = ''`)
		}
		if hasTraj {
			pq.WriteString(`
			  AND NOT EXISTS (
			      SELECT 1 FROM sleep_proposal_sources s
			      JOIN agent_trajectories t ON t.id = s.trajectory_id
			      WHERE s.proposal_id = p.id
			        AND t.consolidated_revision < s.revision
			        AND t.revision >= s.revision
			  )`)
		}
		pq.WriteString(`
			ORDER BY p.created_at ASC
			LIMIT ?`)
		pArgs = append(pArgs, defaultHistoryPruneLimit)

		rows, err := tx.QueryContext(ctx, pq.String(), pArgs...)
		if err != nil {
			return fmt.Errorf("query prunable sleep proposals: %w", err)
		}
		var propIDs []string
		for rows.Next() {
			var id string
			if scanErr := rows.Scan(&id); scanErr != nil {
				_ = rows.Close()
				return fmt.Errorf("scan prunable sleep proposal: %w", scanErr)
			}
			propIDs = append(propIDs, id)
		}
		if rErr := rows.Err(); rErr != nil {
			_ = rows.Close()
			return rErr
		}
		if cErr := rows.Close(); cErr != nil {
			return cErr
		}

		if len(propIDs) > 0 {
			placeholders := make([]string, len(propIDs))
			delArgs := make([]any, len(propIDs))
			for i, id := range propIDs {
				placeholders[i] = "?"
				delArgs[i] = id
			}
			inClause := strings.Join(placeholders, ", ")
			if _, err := tx.ExecContext(ctx, "DELETE FROM sleep_proposal_sources WHERE proposal_id IN ("+inClause+")", delArgs...); err != nil {
				return fmt.Errorf("delete expired sleep_proposal_sources: %w", err)
			}
			res, err := tx.ExecContext(ctx, "DELETE FROM sleep_proposals WHERE id IN ("+inClause+")", delArgs...)
			if err != nil {
				return fmt.Errorf("delete expired sleep_proposals: %w", err)
			}
			if n, err := res.RowsAffected(); err == nil {
				proposalsPruned = int(n)
			}
		}

		res, err := tx.ExecContext(ctx, `
			DELETE FROM sleep_runs
			WHERE id IN (
				SELECT r.id FROM sleep_runs r
				WHERE r.chat_id = ?
				  AND r.status != 'running'
				  AND COALESCE(r.finished_at, r.started_at) < ?
				  AND NOT EXISTS (
				      SELECT 1 FROM sleep_proposals p
				      WHERE p.sleep_run_id = r.id
				  )
				ORDER BY COALESCE(r.finished_at, r.started_at) ASC
				LIMIT ?
			)
		`, chatID, cutoffUnix, defaultHistoryPruneLimit)
		if err != nil {
			return fmt.Errorf("delete expired sleep_runs: %w", err)
		}
		if n, err := res.RowsAffected(); err == nil {
			runsPruned = int(n)
		}
		return nil
	})
	return runsPruned, proposalsPruned, err
}

// flagDuplicateMemories scans up to 100 active approved memories belonging strictly to (chatID, actorID)
// and emits advisory cleanup hints for exact or token-Jaccard >= 0.90 pairs without mutating user memories.
func flagDuplicateMemories(ctx context.Context, kStore *knowledge.Store, chatID, actorID string) ([]DuplicateMemoryHint, error) {
	if kStore == nil || strings.TrimSpace(actorID) == "" {
		return nil, nil
	}
	items, err := kStore.ListItems(ctx, chatID, knowledge.KindMemory, "active")
	if err != nil {
		return nil, err
	}

	type memEntry struct {
		itemID  string
		norm    string
		tokens  map[string]struct{}
		snippet string
	}
	entries := make([]memEntry, 0, min(len(items), maxDuplicateScanItems))
	for _, it := range items {
		if it == nil || it.UserID != actorID || it.ActiveVersionID == "" {
			continue
		}
		ver, err := kStore.GetMemoryVersion(ctx, it.ActiveVersionID)
		if err != nil || ver == nil {
			continue
		}
		norm := normalizeMemoryText(ver.Content)
		if norm == "" {
			continue
		}
		entries = append(entries, memEntry{
			itemID:  it.ID,
			norm:    norm,
			tokens:  tokenSet(norm),
			snippet: TruncateHeadTail(RedactSecrets(strings.TrimSpace(ver.Content)), 120),
		})
		if len(entries) >= maxDuplicateScanItems {
			break
		}
	}

	var hints []DuplicateMemoryHint
	for i := 0; i < len(entries); i++ {
		for j := i + 1; j < len(entries); j++ {
			a, b := entries[i], entries[j]
			exact := a.norm == b.norm
			sim := 1.0
			if !exact {
				sim = jaccardSimilarity(a.tokens, b.tokens)
			}
			if exact || sim >= nearDuplicateJaccardMin {
				hints = append(hints, DuplicateMemoryHint{
					ItemIDA:    a.itemID,
					ItemIDB:    b.itemID,
					Similarity: sim,
					Exact:      exact,
					SnippetA:   a.snippet,
					SnippetB:   b.snippet,
				})
			}
		}
	}
	return hints, nil
}

func normalizeMemoryText(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsSpace(r) {
			b.WriteRune(r)
		} else {
			b.WriteByte(' ')
		}
	}
	return strings.Join(strings.Fields(b.String()), " ")
}

func tokenSet(norm string) map[string]struct{} {
	fields := strings.Fields(norm)
	set := make(map[string]struct{}, len(fields))
	for _, f := range fields {
		set[f] = struct{}{}
	}
	return set
}

func jaccardSimilarity(a, b map[string]struct{}) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 1.0
	}
	if len(a) == 0 || len(b) == 0 {
		return 0.0
	}
	inter := 0
	for k := range a {
		if _, ok := b[k]; ok {
			inter++
		}
	}
	union := len(a) + len(b) - inter
	if union == 0 {
		return 0.0
	}
	return float64(inter) / float64(union)
}

func verifyClaimDirect(ctx context.Context, db *sql.DB, chatKey, ownerID string, nowUnix int64) error {
	if db == nil {
		return ErrLeaseLost
	}
	var ok int
	err := db.QueryRowContext(ctx, `
		SELECT 1 FROM sleep_claims
		WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
	`, chatKey, ownerID, nowUnix).Scan(&ok)
	if err == sql.ErrNoRows {
		return ErrLeaseLost
	}
	return err
}
