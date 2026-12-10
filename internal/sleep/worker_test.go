package sleep

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/agent"
	"bob/internal/agentapi"
	"bob/internal/config"
	"bob/internal/trajectory"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type spyDMNotifier struct {
	mu   sync.Mutex
	sent map[string][]string
}

func (s *spyDMNotifier) NotifyDM(_ context.Context, chatID, message string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.sent == nil {
		s.sent = make(map[string][]string)
	}
	s.sent[chatID] = append(s.sent[chatID], message)
	return nil
}

func TestWorker_CronNextTickAndLifecycle(t *testing.T) {
	cfg := config.Defaults()
	cfg.SleepCron = "0 3 * * *"
	cfg.SleepChatTimeout = time.Minute

	prov := newTestTargetProvider(t)
	eng := NewEngine(cfg, prov, nil)

	w, err := NewWorker(cfg, eng, prov, nil, nil)
	require.NoError(t, err)

	base := time.Date(2026, 12, 2, 10, 15, 0, 0, time.Local)
	w.SetNow(func() time.Time { return base })

	next := w.NextTick()
	assert.Equal(t, time.Date(2026, 12, 3, 3, 0, 0, 0, time.Local), next)

	// Start/Stop idempotently and verify clean exit without blocking
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	w.Start(ctx)
	w.Start(ctx)

	done := make(chan struct{})
	go func() {
		w.Stop()
		w.Stop()
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Worker.Stop timed out")
	}

	// Impossible schedule like Feb 31 has no future occurrence and must be rejected cleanly.
	badCfg := config.Defaults()
	badCfg.SleepCron = "0 0 31 2 *"
	badCfg.SleepChatTimeout = time.Minute
	_, err = NewWorker(badCfg, eng, prov, nil, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no future occurrences")
}

func TestWorker_RunOnce_LockCourtesyClaimsNotificationAndIsolation(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)

	cfg := config.Defaults()
	cfg.SleepCron = "0 3 * * *"
	cfg.SleepChatTimeout = time.Minute
	cfg.SleepMaxTrajectoriesPerChat = 20
	cfg.SleepMaxProposerCallsPerPass = 5
	cfg.SleepMaxPendingProposalsPerChat = 5
	cfg.SleepNotifyDM = true

	exitOne := 1
	seedFailureTraj := func(frontendID, chatID, actorID, trajID string) {
		tStore, err := prov.GetTrajectoryStore(ctx, chatID, true)
		require.NoError(t, err)
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID:            trajID,
			RunID:         "run_" + trajID,
			FrontendID:    frontendID,
			SessionID:     chatID,
			ScopeID:       chatID,
			ActorID:       actorID,
			ExecutionKind: "interactive",
			PrivacyLevel:  "private",
			Generation:    1,
			Reward:        -1.0,
			Breakdown:     trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 2, FailedToolCalls: 1},
			Steps: []trajectory.Step{{
				Index:       0,
				Iteration:   1,
				Thought:     "Run command",
				Action:      "bash",
				ActionArgs:  json.RawMessage(`{"cmd":"false"}`),
				Observation: "exit status 1",
				ExitCode:    &exitOne,
			}},
			CreatedAt:   time.Now().UTC(),
			CompletedAt: time.Now().UTC(),
		}, 0))
	}

	seedFailureTraj("besedka", "dm_alice", "alice", "traj_alice_1")
	seedFailureTraj("cli", "cli", "local", "traj_cli_1")
	seedFailureTraj("besedka", "dm_busy", "bob", "traj_busy_1")
	_, err := prov.GetRawDB(ctx, "townhall", false)
	require.NoError(t, err)

	// Acquire sleep claim manually on dm_busy to verify sleep_claims mutual exclusion
	busyRaw, err := prov.GetRawDB(ctx, "dm_busy", true)
	require.NoError(t, err)
	require.NoError(t, EnsureSleepSchema(ctx, busyRaw))
	claimed, err := AcquireClaim(ctx, busyRaw, ChatLeaseKey("besedka", "dm_busy", true), "external_cli_worker", 5*time.Minute, time.Now().Unix())
	require.NoError(t, err)
	require.True(t, claimed)

	prov.targets = []ChatTarget{
		{FrontendID: "besedka", ChatID: "dm_alice", IsDM: true, KnownActors: []string{"alice"}},
		{FrontendID: "cli", ChatID: "cli", IsDM: true, KnownActors: []string{"local"}},
		{FrontendID: "besedka", ChatID: "dm_busy", IsDM: true, KnownActors: []string{"bob"}},
		{FrontendID: "besedka", ChatID: "townhall", IsDM: false},
	}

	locker := agent.NewSessionLocker()
	aliceKey := agent.NormalizeSessionKey(agentapi.SessionRef{FrontendID: "besedka", SessionID: "dm_alice"})

	// Verify inside proposer hook that SessionLocker is NOT held when proposer runs
	var lockWasHeldDuringPropose atomic.Bool
	proposer := &mockProposer{
		fn: func(ctx context.Context, input ProposerInput) (*ProposerOutput, error) {
			key := agent.NormalizeSessionKey(agentapi.SessionRef{FrontendID: input.FrontendID, SessionID: input.ChatID})
			if rel, lerr := locker.TryAcquire(ctx, key, 0); lerr != nil {
				lockWasHeldDuringPropose.Store(true)
			} else {
				rel()
			}
			skillName := "recover_" + input.ChatID
			return &ProposerOutput{
				Action:    ActionCreateSkill,
				Rationale: "Repeated bash failure should check exit codes before retrying.",
				Skill: &ProposedSkillSpec{
					Name:                 skillName,
					Description:          "Recover cleanly from command failures.",
					Triggers:             []string{"command failed"},
					Tags:                 []string{"shell"},
					InstructionsMarkdown: "## Recovery\nInspect exit status and stderr before retrying.",
				},
			}, nil
		},
	}

	notifier := &spyDMNotifier{}
	eng := NewEngine(cfg, prov, proposer)
	worker, err := NewWorker(cfg, eng, prov, notifier, locker)
	require.NoError(t, err)

	// Hold interactive lock for dm_alice during first pass
	releaseAlice, err := locker.TryAcquire(ctx, aliceKey, 0)
	require.NoError(t, err)

	pass1, err := worker.RunOnce(ctx)
	require.NoError(t, err)
	assert.Equal(t, 4, pass1.Targets)
	assert.Equal(t, 1, pass1.SkippedInteractive)
	assert.Equal(t, 0, pass1.Errors)
	assert.False(t, lockWasHeldDuringPropose.Load(), "worker must release session lock before proposer call")

	// dm_busy should have reported SkippedBusy
	var busySkipped int
	for _, rep := range pass1.Reports {
		if rep.ChatID == "dm_busy" && rep.SkippedBusy {
			busySkipped++
		}
	}
	assert.Equal(t, 1, busySkipped)

	// Notifications: cli must NEVER receive DM notification; dm_alice was skipped interactively
	notifier.mu.Lock()
	assert.Empty(t, notifier.sent)
	notifier.mu.Unlock()

	// Release interactive lock for dm_alice and run pass 2
	releaseAlice()
	pass2, err := worker.RunOnce(ctx)
	require.NoError(t, err)
	assert.Equal(t, 0, pass2.SkippedInteractive)
	assert.False(t, lockWasHeldDuringPropose.Load())

	notifier.mu.Lock()
	defer notifier.mu.Unlock()
	assert.Len(t, notifier.sent["dm_alice"], 1)
	assert.Empty(t, notifier.sent["cli"])
}

func TestWorker_CrossOriginStartupWarningStripsURLCredentials(t *testing.T) {
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()
	cfg.OpenAIBaseURL = "https://primary.example.com/v1/"
	cfg.OpenAIAPIKey = "primary-key"
	cfg.SleepProposerBaseURL = "https://svcuser:supersecretpass@proposer.example.com:8443/v1?token=querysecret"
	cfg.SleepProposerAPIKey = "prop-key"
	cfg.SleepProposerAllowCrossOriginPrivate = false

	var buf bytes.Buffer
	origLogger := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelWarn})))
	t.Cleanup(func() {
		slog.SetDefault(origLogger)
	})

	_, err := NewWorker(cfg, NewEngine(cfg, prov, nil), prov, nil, nil)
	require.NoError(t, err)

	logged := buf.String()
	assert.Contains(t, logged, "https://proposer.example.com:8443")
	assert.NotContains(t, logged, "svcuser")
	assert.NotContains(t, logged, "supersecretpass")
	assert.NotContains(t, logged, "querysecret")
}
