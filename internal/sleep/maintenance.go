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
	defaultMaintenanceLimit = 100
	maxDuplicateScanItems   = 100
	nearDuplicateJaccardMin = 0.90
)

// runDMKnowledgeMaintenance performs Phase 2.3 TTL memory expiration, cursor-based CortexDB orphan sweeping,
// and episode pruning for a DM chat while renewing and verifying the active sleep lease.
func runDMKnowledgeMaintenance(
	ctx context.Context,
	provider TargetProvider,
	rawDB *sql.DB,
	kStore *knowledge.Store,
	lease *leaseContext,
	chatID string,
	retentionDays int,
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

	return nil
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
