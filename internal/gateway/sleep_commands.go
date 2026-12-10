package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"bob/internal/agentapi"
	"bob/internal/bootstrap"
	"bob/internal/commands"
	"bob/internal/config"
	"bob/internal/models"
	"bob/internal/sleep"
)

type gatewaySleepRunner struct {
	gw     *Gateway
	engine *sleep.Engine
	cfg    *config.Config
	sp     *MemoryStoreProvider
}

func (r *gatewaySleepRunner) target(chatID, actorID string) sleep.ChatTarget {
	var dbPath string
	if r.sp != nil {
		dbPath = r.sp.DBPath(chatID, true)
	}
	return sleep.ChatTarget{
		FrontendID:  "besedka",
		ChatID:      chatID,
		IsDM:        true,
		DBPath:      dbPath,
		KnownActors: []string{actorID},
	}
}

func (r *gatewaySleepRunner) Status(ctx context.Context, chatID, actorID string) (*commands.SleepStatusReport, error) {
	if r.engine == nil {
		return nil, errors.New("sleep engine is not initialized")
	}
	rep, err := r.engine.Status(ctx, r.target(chatID, actorID), actorID)
	if err != nil {
		return nil, err
	}
	return &commands.SleepStatusReport{
		ChatID:                 rep.ChatID,
		ActorID:                rep.ActorID,
		UnconsolidatedCount:    rep.UnconsolidatedCount,
		FailedCount:            rep.FailedCount,
		PendingSkillProposals:  rep.PendingSkillProposals,
		LastRunID:              rep.LastRunID,
		LastRunStatus:          rep.LastRunStatus,
		LastRunStartedAt:       rep.LastRunStartedAt,
		LastRunFinishedAt:      rep.LastRunFinishedAt,
		LastRunSkillsProposed:  rep.LastRunSkillsProposed,
		LastRunRevisionsProp:   rep.LastRunRevisionsProp,
		LastRunMemoriesExpired: rep.LastRunMemoriesExpired,
		LastRunEpisodesPruned:  rep.LastRunEpisodesPruned,
		LastRunError:           rep.LastRunError,
		Warnings:               rep.Warnings,
	}, nil
}

func (r *gatewaySleepRunner) Run(ctx context.Context, chatID, actorID string, opts commands.SleepRunOptions) (*commands.SleepRunReport, error) {
	if r.engine == nil {
		return nil, errors.New("sleep engine is not initialized")
	}
	var prevCooldown time.Time
	var hadPrevCooldown bool
	var attemptAt time.Time
	if !opts.DryRun {
		if r.cfg == nil || !r.cfg.SleepEnabled {
			return nil, errors.New("live sleep runs are disabled (enable sleep.enabled / SLEEP_ENABLED to run; `/sleep status` and `/sleep run --dry-run` remain available)")
		}
		if r.gw != nil {
			var rem time.Duration
			prevCooldown, hadPrevCooldown, attemptAt, rem = r.gw.tryAcquireSleepCooldown(chatID, actorID)
			if rem > 0 {
				return nil, fmt.Errorf("sleep run is rate-limited; please wait %s before running again", rem.Round(time.Second))
			}
		}
	}

	chatTimeout := 3 * time.Minute
	if r.cfg != nil && r.cfg.SleepChatTimeout > 0 {
		chatTimeout = r.cfg.SleepChatTimeout
	}
	runCtx, cancel := context.WithTimeout(ctx, chatTimeout)
	defer cancel()

	rep, err := r.engine.RunChat(runCtx, r.target(chatID, actorID), sleep.RunOptions{
		Trigger:     sleep.TriggerCommand,
		ActorID:     actorID,
		DryRun:      opts.DryRun,
		RetryFailed: opts.RetryFailed,
	})
	if err != nil {
		return nil, err
	}
	if !opts.DryRun && rep != nil && rep.SkippedBusy && r.gw != nil {
		r.gw.revertSleepCooldown(chatID, actorID, prevCooldown, hadPrevCooldown, attemptAt)
	}
	return &commands.SleepRunReport{
		RunID:                    rep.RunID,
		DryRun:                   rep.DryRun,
		SkippedBusy:              rep.SkippedBusy,
		Status:                   rep.Status,
		TrajectoriesScanned:      rep.TrajectoriesScanned,
		TrajectoriesConsolidated: rep.TrajectoriesConsol,
		TrajectoriesSkipped:      rep.TrajectoriesSkipped,
		SkillsProposed:           rep.SkillsProposed,
		SkillRevisionsProposed:   rep.SkillRevisionsProposed,
		MemoriesExpired:          rep.MemoriesExpired,
		DuplicatesFlagged:        rep.DuplicatesFlagged,
		EpisodesPruned:           rep.EpisodesPruned,
		PendingProposalsAfter:    rep.PendingProposalsAfter,
		Notes:                    rep.Summary.Notes,
		Errors:                   rep.Summary.Errors,
	}, nil
}

func (g *Gateway) currentSleepTime() time.Time {
	if g != nil && g.sleepNow != nil {
		return g.sleepNow()
	}
	return time.Now()
}

func (g *Gateway) sleepCooldownDuration() time.Duration {
	if g != nil && g.sleepRunCooldown > 0 {
		return g.sleepRunCooldown
	}
	return defaultSleepCommandCooldown
}

func sleepCooldownKey(chatID, actorID string) string {
	return chatID + "\x00" + actorID
}

func (g *Gateway) tryAcquireSleepCooldown(chatID, actorID string) (prev time.Time, hadPrev bool, attemptAt time.Time, remaining time.Duration) {
	if g == nil {
		return time.Time{}, false, time.Time{}, 0
	}
	now := g.currentSleepTime()
	cooldown := g.sleepCooldownDuration()
	key := sleepCooldownKey(chatID, actorID)

	g.mu.Lock()
	defer g.mu.Unlock()
	if g.sleepRunLastAt == nil {
		g.sleepRunLastAt = make(map[string]time.Time)
	}
	if last, ok := g.sleepRunLastAt[key]; ok {
		elapsed := now.Sub(last)
		if elapsed < cooldown {
			rem := cooldown - elapsed
			if rem < time.Second {
				rem = time.Second
			}
			return time.Time{}, false, time.Time{}, rem
		}
		prev = last
		hadPrev = true
	}
	if len(g.sleepRunLastAt) > 1000 {
		for k, ts := range g.sleepRunLastAt {
			if now.Sub(ts) >= cooldown {
				delete(g.sleepRunLastAt, k)
			}
		}
	}
	g.sleepRunLastAt[key] = now
	return prev, hadPrev, now, 0
}

func (g *Gateway) revertSleepCooldown(chatID, actorID string, prev time.Time, hadPrev bool, attemptAt time.Time) {
	if g == nil || attemptAt.IsZero() {
		return
	}
	key := sleepCooldownKey(chatID, actorID)
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.sleepRunLastAt == nil {
		return
	}
	cur, ok := g.sleepRunLastAt[key]
	if !ok || !cur.Equal(attemptAt) {
		return
	}
	if hadPrev {
		g.sleepRunLastAt[key] = prev
	} else {
		delete(g.sleepRunLastAt, key)
	}
}

func (g *Gateway) handleSleepCommand(ctx context.Context, msg models.Message, text, senderName string, isDM bool) error {
	if err := g.VerifyDMOwner(ctx, msg.ChatID, msg.UserID); err != nil {
		return g.SendMessage(msg.ChatID, fmt.Sprintf("⚠️ %v", err))
	}

	g.mu.Lock()
	rt := g.runtime
	sp := g.storeProvider
	cfg := g.cfg
	botID := g.botUserID
	botUser := g.botUser
	if botUser.ID == "" && botID != "" {
		if u, ok := g.userCache.Get(botID); ok {
			botUser = u
		}
	}
	g.mu.Unlock()

	var engine *sleep.Engine
	if rt != nil && rt.SleepEngine != nil && rt.StoreProvider == sp {
		engine = rt.SleepEngine
	} else if sp != nil {
		var proposer sleep.Proposer
		if cfg != nil {
			if p, err := sleep.NewLLMProposer(cfg, g.httpClient); err == nil {
				proposer = p
			}
		}
		engine = sleep.NewEngine(cfg, bootstrap.NewSleepTargetAdapter(sp), proposer)
	}

	parts := strings.Fields(strings.TrimSpace(text))
	subcmd := ""
	var args []string
	if len(parts) > 1 {
		subcmd = parts[1]
		args = parts[2:]
	}

	req := commands.Request{
		Session: agentapi.SessionRef{
			FrontendID: "besedka",
			SessionID:  msg.ChatID,
			ScopeID:    msg.ChatID,
			IsDM:       isDM,
		},
		Actor: agentapi.Actor{
			ID: msg.UserID,
		},
		ActorName:  senderName,
		IsDirect:   isDM,
		Command:    "sleep",
		Subcommand: subcmd,
		Args:       args,
		RawText:    text,
	}

	auth := commands.AuthorizerFunc(func(c context.Context, s agentapi.SessionRef, a agentapi.Actor, _, _ string) error {
		return g.VerifyDMOwner(c, s.ScopeID, a.ID)
	})

	runner := &gatewaySleepRunner{
		gw:     g,
		engine: engine,
		cfg:    cfg,
		sp:     sp,
	}
	handler := commands.NewSleepHandler(runner, auth, botID)
	res, err := handler.Handle(ctx, req)
	if err != nil {
		return err
	}
	if res.IsIgnored {
		return nil
	}
	return g.sendCommandReply(msg.ChatID, botID, botUser.GetDisplayName(), res.Reply, res.UI, res.RecordAssistantEntry)
}
