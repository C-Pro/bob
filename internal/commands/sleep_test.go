package commands

import (
	"context"
	"errors"
	"testing"

	"bob/internal/agentapi"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type spySleepRunner struct {
	lastChatID string
	lastActor  string
	lastOpts   SleepRunOptions
	statusRep  *SleepStatusReport
	statusErr  error
	runRep     *SleepRunReport
	runErr     error
}

func (s *spySleepRunner) Status(_ context.Context, chatID, actorID string) (*SleepStatusReport, error) {
	s.lastChatID = chatID
	s.lastActor = actorID
	return s.statusRep, s.statusErr
}

func (s *spySleepRunner) Run(_ context.Context, chatID, actorID string, opts SleepRunOptions) (*SleepRunReport, error) {
	s.lastChatID = chatID
	s.lastActor = actorID
	s.lastOpts = opts
	return s.runRep, s.runErr
}

func TestSleepHandler_AuthAndDMOnly(t *testing.T) {
	ctx := context.Background()
	runner := &spySleepRunner{}

	auth := AuthorizerFunc(func(_ context.Context, s agentapi.SessionRef, a agentapi.Actor, cmd, _ string) error {
		if a.ID != "alice" {
			return errors.New("only DM owner may run sleep")
		}
		return nil
	})
	h := NewSleepHandler(runner, auth, "bot_1")

	// Unauthorized actor rejected
	res, err := h.Handle(ctx, Request{
		Session:    agentapi.SessionRef{FrontendID: "besedka", SessionID: "dm_alice", ScopeID: "dm_alice"},
		Actor:      agentapi.Actor{ID: "eve"},
		IsDirect:   true,
		Command:    "sleep",
		Subcommand: "status",
	})
	require.NoError(t, err)
	assert.Contains(t, res.Reply, "only DM owner may run sleep")

	// Townhall / non-DM rejected even if auth permits
	res, err = h.Handle(ctx, Request{
		Session:    agentapi.SessionRef{FrontendID: "besedka", SessionID: "townhall", ScopeID: "townhall"},
		Actor:      agentapi.Actor{ID: "alice"},
		IsDirect:   false,
		Command:    "sleep",
		Subcommand: "status",
	})
	require.NoError(t, err)
	assert.Contains(t, res.Reply, "only available in private Direct Messages")

	// Self-bot ignored
	res, err = h.Handle(ctx, Request{
		Session:    agentapi.SessionRef{FrontendID: "besedka", SessionID: "dm_bot", ScopeID: "dm_bot"},
		Actor:      agentapi.Actor{ID: "bot_1"},
		IsDirect:   true,
		Command:    "sleep",
		Subcommand: "status",
	})
	require.NoError(t, err)
	assert.True(t, res.IsIgnored)
}

func TestSleepHandler_StatusAndRun(t *testing.T) {
	ctx := context.Background()
	runner := &spySleepRunner{
		statusRep: &SleepStatusReport{
			ChatID:                "dm_alice",
			ActorID:               "alice",
			UnconsolidatedCount:   4,
			FailedCount:           2,
			PendingSkillProposals: 2,
			LastRunID:             "sleep_1",
			LastRunStatus:         "completed",
			LastRunFinishedAt:     1700000000,
			LastRunSkillsProposed: 1,
			Warnings:              []string{"cross-origin sleep proposer blocked"},
		},
		runRep: &SleepRunReport{
			RunID:                    "sleep_2",
			DryRun:                   true,
			Status:                   "completed",
			TrajectoriesScanned:      4,
			TrajectoriesConsolidated: 0,
			PendingProposalsAfter:    2,
			Notes:                    []string{"dry-run preview"},
		},
	}

	allowAll := AuthorizerFunc(func(context.Context, agentapi.SessionRef, agentapi.Actor, string, string) error {
		return nil
	})
	h := NewSleepHandler(runner, allowAll, "bot_1")

	baseReq := Request{
		Session:  agentapi.SessionRef{FrontendID: "besedka", SessionID: "dm_alice", ScopeID: "dm_alice"},
		Actor:    agentapi.Actor{ID: "alice"},
		IsDirect: true,
		Command:  "sleep",
	}

	// Help
	res, err := h.Handle(ctx, baseReq)
	require.NoError(t, err)
	assert.Contains(t, res.Reply, "/sleep status")
	assert.Contains(t, res.Reply, "/sleep run [--dry-run]")
	assert.Contains(t, res.Reply, "--retry-failed")

	// Status
	reqStatus := baseReq
	reqStatus.Subcommand = "status"
	res, err = h.Handle(ctx, reqStatus)
	require.NoError(t, err)
	assert.Equal(t, "dm_alice", runner.lastChatID)
	assert.Equal(t, "alice", runner.lastActor)
	assert.Contains(t, res.Reply, "Unconsolidated Trajectories:** 4")
	assert.Contains(t, res.Reply, "Failed Trajectories:** 2")
	assert.Contains(t, res.Reply, "--retry-failed")
	assert.Contains(t, res.Reply, "Pending Skill Proposals:** 2")
	assert.Contains(t, res.Reply, "cross-origin sleep proposer blocked")

	// Run --dry-run
	reqDry := baseReq
	reqDry.Subcommand = "run"
	reqDry.Args = []string{"--dry-run"}
	res, err = h.Handle(ctx, reqDry)
	require.NoError(t, err)
	assert.True(t, runner.lastOpts.DryRun)
	assert.False(t, runner.lastOpts.RetryFailed)
	assert.Contains(t, res.Reply, "Sleep Dry-Run Summary")
	assert.Contains(t, res.Reply, "dry-run preview")

	// Run actionable with --retry-failed
	runner.runRep.DryRun = false
	runner.runRep.SkillsProposed = 1
	reqRun := baseReq
	reqRun.Subcommand = "run"
	reqRun.Args = []string{"--retry-failed"}
	res, err = h.Handle(ctx, reqRun)
	require.NoError(t, err)
	assert.False(t, runner.lastOpts.DryRun)
	assert.True(t, runner.lastOpts.RetryFailed)
	assert.Contains(t, res.Reply, "Sleep Run Summary")
	assert.Contains(t, res.Reply, "/skill list pending")

	// Unknown option rejected cleanly
	reqBad := baseReq
	reqBad.Subcommand = "run"
	reqBad.Args = []string{"--bogus"}
	res, err = h.Handle(ctx, reqBad)
	require.NoError(t, err)
	assert.Contains(t, res.Reply, "Unknown option")
}
