package sleep

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"bob/internal/knowledge"
	"bob/internal/trajectory"

	"github.com/google/uuid"
)

type trajectoryGroup struct {
	key             string
	baseSkillItemID string
	histVersionID   string
	trajectories    []*trajectory.Trajectory
}

type leaseContext struct {
	db        *sql.DB
	chatKey   string
	ownerID   string
	ttl       time.Duration
	lastAt    time.Time
	nowFn     func() time.Time
	expiresAt int64
}

func (l *leaseContext) maybeRenew(ctx context.Context) error {
	now := l.nowFn()
	remaining := time.Unix(l.expiresAt, 0).Sub(now)
	if remaining > l.ttl/2 {
		return nil
	}
	nowUnix := now.Unix()
	if err := RenewClaim(ctx, l.db, l.chatKey, l.ownerID, l.ttl, nowUnix); err != nil {
		return err
	}
	l.lastAt = now
	l.expiresAt = nowUnix + int64(l.ttl.Seconds())
	return nil
}

func runDMReflection(
	ctx context.Context,
	rawDB *sql.DB,
	tStore *trajectory.SQLiteStore,
	kStore *knowledge.Store,
	proposer Proposer,
	lease *leaseContext,
	runID string,
	frontendID, chatID, actorID string,
	maxTrajectories, maxProposerCalls, maxPendingProposals int,
	retryFailed bool,
	report *RunReport,
) error {
	if rawDB == nil || tStore == nil || kStore == nil {
		return nil
	}
	if maxTrajectories <= 0 {
		return nil
	}
	if maxProposerCalls < 0 {
		maxProposerCalls = 0
	}
	if maxPendingProposals <= 0 {
		maxPendingProposals = 5
	}

	if retryFailed {
		resetCnt, resetErr := resetFailedConsolidationsClaimed(ctx, rawDB, lease, frontendID, chatID, actorID)
		if resetErr != nil {
			return resetErr
		}
		if resetCnt > 0 {
			report.Summary.Notes = append(report.Summary.Notes, fmt.Sprintf("reset %d failed trajectory(ies) for retry", resetCnt))
		}
	}

	// 1. Pre-grouping crash recovery for any committed proposal_sources whose trajectories were not yet marked consolidated.
	if err := recoverUnmarkedProposalSources(ctx, rawDB, lease, frontendID, chatID, actorID, report); err != nil {
		return err
	}

	// 2. Reserve a bounded share of the per-pass budget for Tiers 4-5 so active/blocked high-signal work
	// never starves low-signal cleanup, while reclaiming any unused low-signal slots for Tiers 1-3.
	lowReserve := lowSignalReserveBudget(maxTrajectories)
	lowCount, err := skipLowSignalBatchClaimed(ctx, rawDB, tStore, lease, frontendID, chatID, actorID, lowReserve, report)
	if err != nil {
		return err
	}
	scanned := lowCount

	var highSignal []*trajectory.Trajectory
	if highLimit := maxTrajectories - scanned; highLimit > 0 {
		highSignal, err = tStore.ListUnconsolidated(ctx, trajectory.ListUnconsolidatedOptions{
			FrontendID:     frontendID,
			ScopeID:        chatID,
			ActorID:        actorID,
			Limit:          highLimit,
			MaxAttempts:    3,
			OnlyHighSignal: true,
		})
		if err != nil {
			return fmt.Errorf("list high-signal unconsolidated trajectories: %w", err)
		}
		report.TrajectoriesScanned += len(highSignal)
		scanned += len(highSignal)
	}

	// Reclaim unused high-signal capacity within the same maxTrajectories ceiling for any remaining Tiers 4-5 rows.
	if remaining := maxTrajectories - scanned; remaining > 0 && (lowReserve == 0 || lowCount == lowReserve) {
		if _, err := skipLowSignalBatchClaimed(ctx, rawDB, tStore, lease, frontendID, chatID, actorID, remaining, report); err != nil {
			return err
		}
	}

	if len(highSignal) == 0 {
		return nil
	}

	// 3. Group high-signal trajectories strictly within (frontendID, chatID, actorID).
	groups := groupHighSignalTrajectories(ctx, kStore, chatID, actorID, highSignal)

	// Load existing active skill names strictly for (chatID, actorID).
	existingSkillNames := loadOwnerActiveSkillNames(ctx, kStore, chatID, actorID)

	proposerCalls := 0
	for _, grp := range groups {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err := lease.maybeRenew(ctx); err != nil {
			return err
		}

		sources := buildSortedSources(grp.trajectories)
		opKey := computeOpKey(frontendID, chatID, actorID, grp.baseSkillItemID, sources)

		// Skip LLM reflection if deterministic input work identity was already committed.
		exists, err := proposalExistsByOpKey(ctx, rawDB, opKey)
		if err != nil {
			return err
		}
		if exists {
			if err := markGroupConsolidated(ctx, rawDB, lease, sources, report); err != nil {
				return err
			}
			continue
		}

		if proposer == nil {
			report.Summary.Notes = append(report.Summary.Notes, "proposer not configured; high-signal trajectories left pending")
			break
		}
		if proposerCalls >= maxProposerCalls {
			report.Summary.Notes = append(report.Summary.Notes, fmt.Sprintf("reached max_proposer_calls_per_pass (%d); remaining groups left pending", maxProposerCalls))
			break
		}

		pendingCnt, err := countPendingProposalsReadWrite(ctx, rawDB, chatID, actorID)
		if err != nil {
			return fmt.Errorf("count pending skill proposals: %w", err)
		}
		if pendingCnt >= maxPendingProposals {
			report.Summary.Notes = append(report.Summary.Notes, fmt.Sprintf("pending skill cap (%d) reached; remaining proposals deferred", maxPendingProposals))
			break
		}

		var histSkill, curSkill *knowledge.SkillVersion
		if grp.baseSkillItemID != "" {
			histSkill, curSkill = loadSkillHistoryForOwner(ctx, kStore, chatID, actorID, grp.baseSkillItemID, grp.histVersionID)
		}

		out, propErr := proposer.Propose(ctx, ProposerInput{
			FrontendID:         frontendID,
			ChatID:             chatID,
			ActorID:            actorID,
			Trajectories:       grp.trajectories,
			HistoricalSkill:    histSkill,
			CurrentSkill:       curSkill,
			ExistingSkillNames: existingSkillNames,
		})
		if propErr != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			errStr := SanitizeError(propErr, 512)
			report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("group %s proposer error: %s", grp.key, errStr))
			// Local cross-origin privacy policy refusal must leave trajectories pending without burning retry budget or call quota.
			if errors.Is(propErr, ErrCrossOriginPrivacyDenied) {
				continue
			}
			proposerCalls++
			report.ProposerCalls++
			// Transient provider errors (429, 5xx, timeout, network) leave trajectories pending for a later pass.
			if isTransientProposerError(propErr) {
				report.Summary.Notes = append(report.Summary.Notes, "transient proposer error; deferring remaining groups without incrementing failure counters")
				break
			}
			for _, src := range sources {
				if recErr := recordConsolidationFailureClaimed(ctx, rawDB, lease, src.ID, src.Revision, errStr, 3); recErr != nil {
					return recErr
				}
			}
			continue
		}
		proposerCalls++
		report.ProposerCalls++

		if err := lease.maybeRenew(ctx); err != nil {
			return err
		}

		stageOutcome, stageErr := commitGroupProposalTx(
			ctx, rawDB, kStore, lease, runID, frontendID, chatID, actorID,
			grp.baseSkillItemID, grp.histVersionID, opKey, sources, out, maxPendingProposals,
		)
		if stageErr != nil {
			if errors.Is(stageErr, errPendingCapReached) {
				report.Summary.Notes = append(report.Summary.Notes, fmt.Sprintf("pending skill cap (%d) reached; remaining proposals deferred", maxPendingProposals))
				break
			}
			if errors.Is(stageErr, knowledge.ErrNotFound) || errors.Is(stageErr, knowledge.ErrInvalidStatus) || errors.Is(stageErr, knowledge.ErrUnauthorized) {
				errStr := SanitizeError(stageErr, 512)
				report.Summary.Errors = append(report.Summary.Errors, fmt.Sprintf("group %s staging error: %s", grp.key, errStr))
				for _, src := range sources {
					if recErr := recordConsolidationFailureClaimed(ctx, rawDB, lease, src.ID, src.Revision, errStr, 3); recErr != nil {
						return recErr
					}
				}
				continue
			}
			return stageErr
		}

		switch stageOutcome {
		case ActionCreateSkill:
			report.SkillsProposed++
		case ActionReviseSkill:
			report.SkillRevisionsProposed++
		}

		if err := markGroupConsolidated(ctx, rawDB, lease, sources, report); err != nil {
			return err
		}
	}

	return nil
}

func lowSignalReserveBudget(maxTrajectories int) int {
	if maxTrajectories < 2 {
		return 0
	}
	return max(1, maxTrajectories/4)
}

func skipLowSignalBatchClaimed(
	ctx context.Context,
	rawDB *sql.DB,
	tStore *trajectory.SQLiteStore,
	lease *leaseContext,
	frontendID, chatID, actorID string,
	limit int,
	report *RunReport,
) (int, error) {
	if limit <= 0 {
		return 0, nil
	}
	lowTrajs, err := tStore.ListUnconsolidated(ctx, trajectory.ListUnconsolidatedOptions{
		FrontendID:    frontendID,
		ScopeID:       chatID,
		ActorID:       actorID,
		Limit:         limit,
		MaxAttempts:   3,
		OnlyLowSignal: true,
	})
	if err != nil {
		return 0, fmt.Errorf("list low-signal unconsolidated trajectories: %w", err)
	}
	report.TrajectoriesScanned += len(lowTrajs)
	for _, traj := range lowTrajs {
		if err := lease.maybeRenew(ctx); err != nil {
			return 0, err
		}
		changed, markErr := markConsolidatedClaimed(ctx, rawDB, lease, traj.ID, traj.Revision, trajectory.ConsolidationStatusSkipped, lease.nowFn().UTC())
		if markErr != nil {
			return 0, markErr
		}
		if changed {
			report.TrajectoriesSkipped++
		}
	}
	return len(lowTrajs), nil
}

func resetFailedConsolidationsClaimed(
	ctx context.Context,
	rawDB *sql.DB,
	lease *leaseContext,
	frontendID, chatID, actorID string,
) (int64, error) {
	var updated int64
	err := withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}
		var qb strings.Builder
		qb.WriteString(`
			UPDATE agent_trajectories
			SET consolidation_status = 'pending',
			    consolidation_attempts = 0,
			    consolidation_last_error = ''
			WHERE consolidated_revision < revision
			  AND (consolidation_status = 'failed' OR consolidation_attempts >= 3)`)
		var args []any
		if fe := strings.TrimSpace(frontendID); fe != "" {
			qb.WriteString(" AND frontend_id = ?")
			args = append(args, fe)
		}
		if sc := strings.TrimSpace(chatID); sc != "" {
			qb.WriteString(" AND scope_id = ?")
			args = append(args, sc)
		}
		if ac := strings.TrimSpace(actorID); ac != "" {
			qb.WriteString(" AND actor_id = ?")
			args = append(args, ac)
		}
		qb.WriteString(`
			  AND EXISTS (
			      SELECT 1 FROM sleep_claims
			      WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
			  )`)
		args = append(args, lease.chatKey, lease.ownerID, nowUnix)

		res, err := tx.ExecContext(ctx, qb.String(), args...)
		if err != nil {
			return fmt.Errorf("reset failed consolidations: %w", err)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		updated = n
		return nil
	})
	return updated, err
}

func recoverUnmarkedProposalSources(
	ctx context.Context,
	rawDB *sql.DB,
	lease *leaseContext,
	frontendID, chatID, actorID string,
	report *RunReport,
) error {
	var q string
	var args []any
	q = `
		SELECT s.trajectory_id, s.revision
		FROM sleep_proposal_sources s
		JOIN sleep_proposals p ON p.id = s.proposal_id
		JOIN agent_trajectories t ON t.id = s.trajectory_id
		WHERE p.chat_id = ?
		  AND p.actor_id = ?
		  AND t.consolidated_revision < s.revision
		  AND t.revision >= s.revision
	`
	args = []any{chatID, actorID}
	if frontendID != "" {
		q += " AND p.frontend_id = ?"
		args = append(args, frontendID)
	}
	rows, err := rawDB.QueryContext(ctx, q, args...)
	if err != nil {
		return fmt.Errorf("query uncommitted proposal source recoveries: %w", err)
	}
	var toRecover []SourceRef
	for rows.Next() {
		var ref SourceRef
		if err := rows.Scan(&ref.ID, &ref.Revision); err != nil {
			_ = rows.Close()
			return fmt.Errorf("scan recovery source: %w", err)
		}
		toRecover = append(toRecover, ref)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	if err := rows.Close(); err != nil {
		return err
	}

	for _, ref := range toRecover {
		if err := lease.maybeRenew(ctx); err != nil {
			return err
		}
		changed, err := markConsolidatedClaimed(ctx, rawDB, lease, ref.ID, ref.Revision, trajectory.ConsolidationStatusConsolidated, lease.nowFn().UTC())
		if err != nil {
			return err
		}
		if changed {
			report.TrajectoriesConsol++
		}
	}
	return nil
}

func groupHighSignalTrajectories(
	ctx context.Context,
	kStore *knowledge.Store,
	chatID, actorID string,
	trajs []*trajectory.Trajectory,
) []*trajectoryGroup {
	byKey := make(map[string]*trajectoryGroup)
	order := make([]string, 0)

	for _, traj := range trajs {
		if traj == nil {
			continue
		}
		skillItemID, skillVerID := resolvePrimaryOwnedSkill(ctx, kStore, chatID, actorID, traj.ActiveSkills)
		var groupKey string
		if skillItemID != "" {
			groupKey = "skill:" + skillItemID
		} else {
			groupKey = fmt.Sprintf("tool:%s|outcome:%s", dominantToolSignature(traj), outcomeClass(traj))
		}
		grp, ok := byKey[groupKey]
		if !ok || len(grp.trajectories) >= 20 {
			chunkIdx := 0
			baseKey := groupKey
			for {
				candidateKey := baseKey
				if chunkIdx > 0 {
					candidateKey = fmt.Sprintf("%s#%d", baseKey, chunkIdx)
				}
				existing, exists := byKey[candidateKey]
				if !exists {
					grp = &trajectoryGroup{
						key:             candidateKey,
						baseSkillItemID: skillItemID,
						histVersionID:   skillVerID,
					}
					byKey[candidateKey] = grp
					order = append(order, candidateKey)
					break
				}
				if len(existing.trajectories) < 20 {
					grp = existing
					break
				}
				chunkIdx++
			}
		}
		if grp.histVersionID == "" && skillVerID != "" {
			grp.histVersionID = skillVerID
		}
		grp.trajectories = append(grp.trajectories, traj)
	}

	out := make([]*trajectoryGroup, 0, len(order))
	for _, k := range order {
		out = append(out, byKey[k])
	}
	return out
}

func resolvePrimaryOwnedSkill(ctx context.Context, kStore *knowledge.Store, chatID, actorID string, activeSkills []string) (itemID string, versionID string) {
	if len(activeSkills) == 0 || kStore == nil {
		return "", ""
	}
	type candidate struct {
		itemID string
		verID  string
	}
	var cands []candidate
	for _, raw := range activeSkills {
		id, rev, hasRev, err := knowledge.ParseItemOrVersionRef(raw)
		if err != nil || !strings.HasPrefix(id, knowledge.PrefixSkill) {
			continue
		}
		item, err := kStore.GetItem(ctx, id)
		if err != nil || item == nil {
			continue
		}
		if item.Kind != knowledge.KindSkill || item.ChatID != chatID || item.UserID != actorID {
			continue
		}
		if item.Status == knowledge.ItemStatusForgotten || item.Status == knowledge.ItemStatusArchived {
			continue
		}
		verID := ""
		if hasRev {
			verID = knowledge.FormatVersionID(id, rev)
		} else if item.ActiveVersionID != "" {
			verID = item.ActiveVersionID
		}
		cands = append(cands, candidate{itemID: id, verID: verID})
	}
	if len(cands) == 0 {
		return "", ""
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].itemID != cands[j].itemID {
			return cands[i].itemID < cands[j].itemID
		}
		return cands[i].verID < cands[j].verID
	})
	return cands[0].itemID, cands[0].verID
}

func dominantToolSignature(traj *trajectory.Trajectory) string {
	if traj == nil || len(traj.Steps) == 0 {
		return "no_tools"
	}
	counts := make(map[string]int)
	for _, st := range traj.Steps {
		name := strings.TrimSpace(st.Action)
		if name == "" {
			continue
		}
		counts[name]++
	}
	if len(counts) == 0 {
		return "no_tools"
	}
	bestName := ""
	bestCount := -1
	for name, cnt := range counts {
		if cnt > bestCount || (cnt == bestCount && name < bestName) {
			bestName = name
			bestCount = cnt
		}
	}
	return bestName
}

func outcomeClass(traj *trajectory.Trajectory) string {
	switch trajectory.ConsolidationTier(traj) {
	case 1:
		return "negative_feedback"
	case 2:
		return "failure"
	case 3:
		return "recovery"
	default:
		return "clean"
	}
}

func buildSortedSources(trajs []*trajectory.Trajectory) []SourceRef {
	seen := make(map[string]int, len(trajs))
	for _, t := range trajs {
		if t == nil {
			continue
		}
		if prev, ok := seen[t.ID]; !ok || t.Revision > prev {
			seen[t.ID] = t.Revision
		}
	}
	sources := make([]SourceRef, 0, len(seen))
	for id, rev := range seen {
		sources = append(sources, SourceRef{ID: id, Revision: rev})
	}
	sort.Slice(sources, func(i, j int) bool {
		if sources[i].ID != sources[j].ID {
			return sources[i].ID < sources[j].ID
		}
		return sources[i].Revision < sources[j].Revision
	})
	return sources
}

func computeOpKey(frontendID, chatID, actorID, baseSkillItemID string, sources []SourceRef) string {
	payload, _ := json.Marshal(struct {
		FrontendID      string      `json:"frontend_id"`
		ChatID          string      `json:"chat_id"`
		ActorID         string      `json:"actor_id"`
		BaseSkillItemID string      `json:"base_skill_item_id"`
		Sources         []SourceRef `json:"sources"`
	}{
		FrontendID:      frontendID,
		ChatID:          chatID,
		ActorID:         actorID,
		BaseSkillItemID: baseSkillItemID,
		Sources:         sources,
	})
	sum := sha256.Sum256(payload)
	return hex.EncodeToString(sum[:])
}

func proposalExistsByOpKey(ctx context.Context, db *sql.DB, opKey string) (bool, error) {
	var exists int
	err := db.QueryRowContext(ctx, "SELECT 1 FROM sleep_proposals WHERE op_key = ?", opKey).Scan(&exists)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("check sleep_proposals op_key: %w", err)
	}
	return true, nil
}

func loadOwnerActiveSkillNames(ctx context.Context, kStore *knowledge.Store, chatID, actorID string) []string {
	if kStore == nil {
		return nil
	}
	items, err := kStore.ListItems(ctx, chatID, knowledge.KindSkill, "active")
	if err != nil {
		return nil
	}
	var names []string
	for _, it := range items {
		if it == nil || it.UserID != actorID || it.ActiveVersionID == "" {
			continue
		}
		ver, err := kStore.GetSkillVersion(ctx, it.ActiveVersionID)
		if err == nil && ver != nil && ver.Name != "" {
			names = append(names, ver.Name)
		}
	}
	sort.Strings(names)
	return names
}

func loadSkillHistoryForOwner(ctx context.Context, kStore *knowledge.Store, chatID, actorID, itemID, histVersionID string) (hist, cur *knowledge.SkillVersion) {
	if kStore == nil || itemID == "" {
		return nil, nil
	}
	item, err := kStore.GetItem(ctx, itemID)
	if err != nil || item == nil || item.ChatID != chatID || item.UserID != actorID {
		return nil, nil
	}
	if histVersionID != "" {
		if hv, err := kStore.GetSkillVersion(ctx, histVersionID); err == nil && hv != nil && hv.ItemID == itemID && hv.Provenance.UserID == actorID {
			hist = hv
		}
	}
	if item.ActiveVersionID != "" {
		if cv, err := kStore.GetSkillVersion(ctx, item.ActiveVersionID); err == nil && cv != nil && cv.ItemID == itemID && cv.Provenance.UserID == actorID {
			cur = cv
		}
	}
	if hist == nil && cur != nil {
		hist = cur
	}
	return hist, cur
}

func commitGroupProposalTx(
	ctx context.Context,
	rawDB *sql.DB,
	kStore *knowledge.Store,
	lease *leaseContext,
	runID, frontendID, chatID, actorID string,
	baseSkillItemID, baseVersionID, opKey string,
	sources []SourceRef,
	out *ProposerOutput,
	maxPendingProposals int,
) (string, error) {
	if out == nil {
		out = &ProposerOutput{Action: ActionNone, Rationale: "no output"}
	}
	srcJSON, err := json.Marshal(sources)
	if err != nil {
		return "", fmt.Errorf("marshal proposal sources: %w", err)
	}

	var committedAction string
	err = withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}

		// Re-check op_key idempotently inside the write transaction.
		var existingAction string
		err := tx.QueryRowContext(ctx, "SELECT action FROM sleep_proposals WHERE op_key = ?", opKey).Scan(&existingAction)
		if err == nil {
			committedAction = ActionNone
			return nil
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return err
		}

		proposalID := "sprop_" + uuid.NewString()
		action := out.Action
		itemID := ""
		versionID := ""
		compHash := ""
		rationale := SanitizeRationale(out.Rationale, defaultMaxRationaleBytes)

		if action == ActionCreateSkill || action == ActionReviseSkill {
			skillSpec := SanitizeProposedSkillSpec(out.Skill)
			if err := validateProposedSkillSpec(skillSpec); err != nil {
				return fmt.Errorf("invalid proposed skill spec: %w", err)
			}

			pendingCnt, err := kStore.CountPendingVersionsTx(ctx, tx, chatID, actorID, knowledge.KindSkill)
			if err != nil {
				return err
			}
			if pendingCnt >= maxPendingProposals {
				return errPendingCapReached
			}

			compHash = knowledge.ComputeSkillCompositeHash(
				skillSpec.Name,
				skillSpec.Description,
				skillSpec.Triggers,
				skillSpec.Tags,
				skillSpec.InstructionsMarkdown,
			)
			dup, err := kStore.HasMatchingCompositeSkillTx(ctx, tx, chatID, actorID, compHash)
			if err != nil {
				return err
			}
			if dup {
				action = ActionNone
				if rationale == "" {
					rationale = "duplicate of existing active or proposed skill"
				}
			} else {
				targetItemID := ""
				if action == ActionReviseSkill {
					targetItemID = out.RevisesSkillID
					if targetItemID == "" {
						targetItemID = baseSkillItemID
					}
				}
				item := &knowledge.KnowledgeItem{
					ID:     targetItemID,
					ChatID: chatID,
					UserID: actorID,
				}
				ver := &knowledge.SkillVersion{
					ItemID:               targetItemID,
					Name:                 skillSpec.Name,
					Description:          skillSpec.Description,
					Triggers:             skillSpec.Triggers,
					Tags:                 skillSpec.Tags,
					InstructionsMarkdown: skillSpec.InstructionsMarkdown,
					Provenance: knowledge.Provenance{
						ChatID:    chatID,
						UserID:    actorID,
						FSMRunID:  "sleep:" + runID,
						CreatedAt: nowUnix,
					},
				}
				createdItem, createdVer, err := kStore.ProposeSkillTx(ctx, tx, item, ver)
				if err != nil {
					return fmt.Errorf("stage proposed skill: %w", err)
				}
				itemID = createdItem.ID
				versionID = createdVer.ID
			}
		}

		if _, err := tx.ExecContext(ctx, `
			INSERT INTO sleep_proposals (
				id, op_key, sleep_run_id, frontend_id, chat_id, actor_id, kind,
				item_id, version_id, base_version_id, action, source_trajectories_json,
				composite_hash, rationale, created_at
			) VALUES (?, ?, ?, ?, ?, ?, 'skill', ?, ?, ?, ?, ?, ?, ?, ?)
		`,
			proposalID, opKey, runID, frontendID, chatID, actorID,
			itemID, versionID, baseVersionID, action, string(srcJSON),
			compHash, rationale, nowUnix,
		); err != nil {
			return fmt.Errorf("insert sleep_proposals: %w", err)
		}

		for _, src := range sources {
			if _, err := tx.ExecContext(ctx, `
				INSERT INTO sleep_proposal_sources (proposal_id, trajectory_id, revision)
				VALUES (?, ?, ?)
			`, proposalID, src.ID, src.Revision); err != nil {
				return fmt.Errorf("insert sleep_proposal_sources (%s@%d): %w", src.ID, src.Revision, err)
			}
		}

		committedAction = action
		return nil
	})
	if err != nil {
		return "", err
	}
	return committedAction, nil
}

func markGroupConsolidated(ctx context.Context, rawDB *sql.DB, lease *leaseContext, sources []SourceRef, report *RunReport) error {
	now := lease.nowFn().UTC()
	for _, src := range sources {
		changed, err := markConsolidatedClaimed(ctx, rawDB, lease, src.ID, src.Revision, trajectory.ConsolidationStatusConsolidated, now)
		if err != nil {
			return err
		}
		if changed {
			report.TrajectoriesConsol++
		}
	}
	return nil
}

func markConsolidatedClaimed(
	ctx context.Context,
	rawDB *sql.DB,
	lease *leaseContext,
	trajID string,
	processedRevision int,
	status trajectory.ConsolidationStatus,
	consolidatedAt time.Time,
) (bool, error) {
	var changed bool
	err := withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}
		res, err := tx.ExecContext(ctx, `
			UPDATE agent_trajectories
			SET consolidated_revision = ?,
			    consolidated_at = ?,
			    consolidation_status = CASE WHEN revision = ? THEN ? ELSE consolidation_status END,
			    consolidation_attempts = CASE WHEN revision = ? THEN 0 ELSE consolidation_attempts END,
			    consolidation_last_error = CASE WHEN revision = ? THEN '' ELSE consolidation_last_error END
			WHERE id = ?
			  AND consolidated_revision < ?
			  AND revision >= ?
			  AND EXISTS (
			      SELECT 1 FROM sleep_claims
			      WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
			  )
		`,
			processedRevision,
			consolidatedAt.UTC().Format("2006-01-02T15:04:05.000000Z"),
			processedRevision,
			string(status),
			processedRevision,
			processedRevision,
			trajID,
			processedRevision,
			processedRevision,
			lease.chatKey,
			lease.ownerID,
			nowUnix,
		)
		if err != nil {
			return fmt.Errorf("mark trajectory %s consolidated: %w", trajID, err)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		changed = n > 0
		return nil
	})
	return changed, err
}

func recordConsolidationFailureClaimed(
	ctx context.Context,
	rawDB *sql.DB,
	lease *leaseContext,
	trajID string,
	attemptedRevision int,
	errMsg string,
	maxAttempts int,
) error {
	if maxAttempts <= 0 {
		maxAttempts = 3
	}
	truncatedErr := truncateUTF8(errMsg, defaultMaxErrorBytes)
	return withRetryTx(ctx, rawDB, func(tx *sql.Tx) error {
		nowUnix := lease.nowFn().Unix()
		if err := VerifyClaimTx(ctx, tx, lease.chatKey, lease.ownerID, nowUnix); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, `
			UPDATE agent_trajectories
			SET consolidation_attempts = consolidation_attempts + 1,
			    consolidation_last_error = ?,
			    consolidation_status = CASE
			        WHEN consolidation_attempts + 1 >= ? THEN 'failed'
			        ELSE 'pending'
			    END
			WHERE id = ?
			  AND revision = ?
			  AND consolidated_revision < ?
			  AND EXISTS (
			      SELECT 1 FROM sleep_claims
			      WHERE chat_key = ? AND owner_id = ? AND expires_at > ?
			  )
		`,
			truncatedErr,
			maxAttempts,
			trajID,
			attemptedRevision,
			attemptedRevision,
			lease.chatKey,
			lease.ownerID,
			nowUnix,
		); err != nil {
			return fmt.Errorf("record consolidation failure for %s: %w", trajID, err)
		}
		return nil
	})
}
