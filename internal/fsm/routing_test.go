package fsm

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/agentapi"
	"bob/internal/config"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func openTestFSMDB(t *testing.T) (*sql.DB, *Store) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "fsm_routing.db")
	db, err := sql.Open("sqlite", "file:"+dbPath+"?_pragma=journal_mode(WAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(5000)")
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	require.NoError(t, EnsureDBSchema(context.Background(), db))
	return db, NewStore(db)
}

func newFSMTestRouter(t *testing.T, primaryHandler, teacherHandler http.HandlerFunc, mode string, allowPrivate bool, escalateOnStall bool) (*llm.Router, func()) {
	t.Helper()
	primarySrv := httptest.NewServer(primaryHandler)
	teacherSrv := httptest.NewServer(teacherHandler)
	cfg := config.Defaults()
	cfg.OpenAIBaseURL = primarySrv.URL
	cfg.OpenAIModel = "qwen4-local"
	cfg.LLMAdapterID = "lora-r1"
	cfg.TeacherBaseURL = teacherSrv.URL
	cfg.TeacherModel = "qwen4-teacher"
	cfg.RouterMode = mode
	cfg.RouterAllowPrivate = allowPrivate
	cfg.RouterEscalateOnStall = escalateOnStall
	primary := llm.NewClient(cfg, nil)
	teacher, _, err := llm.NewTeacherClient(cfg, nil)
	require.NoError(t, err)
	// Keep retry loops instant in unit tests.
	router, err := llm.NewRouter(cfg, primary, teacher)
	require.NoError(t, err)
	return router, func() {
		primarySrv.Close()
		teacherSrv.Close()
	}
}

func encodeChatContent(w http.ResponseWriter, content string) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
		Choices: []openai.ChatCompletionChoice{{
			Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: content},
		}},
	})
}

func encodeChatToolCall(w http.ResponseWriter, id, name, args string) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
		Choices: []openai.ChatCompletionChoice{{
			Message: openai.ChatCompletionMessage{
				Role: openai.ChatMessageRoleAssistant,
				ToolCalls: []openai.ToolCall{{
					ID:       id,
					Type:     openai.ToolTypeFunction,
					Function: openai.FunctionCall{Name: name, Arguments: args},
				}},
			},
		}},
	})
}

type simpleTestToolset struct {
	schemas []openai.Tool
	execFn  func(ctx context.Context, call agentapi.ToolCall) (agentapi.ToolResult, error)
}

func (s *simpleTestToolset) Definitions(_ context.Context) ([]agentapi.ToolDefinition, error) {
	defs := make([]agentapi.ToolDefinition, 0, len(s.schemas))
	for _, sc := range s.schemas {
		defs = append(defs, agentapi.ToolDefinition{Schema: sc})
	}
	return defs, nil
}

func (s *simpleTestToolset) Execute(ctx context.Context, call agentapi.ToolCall) (agentapi.ToolResult, error) {
	return s.execFn(ctx, call)
}

func TestSchemaV5_PartialMigrationAndMonotonicPrivacy(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy_v4.db")
	db, err := sql.Open("sqlite", "file:"+dbPath+"?_pragma=journal_mode(WAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(5000)")
	require.NoError(t, err)
	defer func() { _ = db.Close() }()

	// Simulate a partially upgraded v4 DB missing the 6 routing columns (and containing a legacy run).
	_, err = db.ExecContext(ctx, `
		CREATE TABLE fsm_schema_version (version INTEGER PRIMARY KEY, description TEXT NOT NULL, applied_at INTEGER NOT NULL);
		INSERT INTO fsm_schema_version (version, description, applied_at) VALUES (4, 'v4', 1700000000);
		CREATE TABLE fsm_runs (
			id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, user_id TEXT NOT NULL, is_dm INTEGER NOT NULL DEFAULT 0,
			frontend_id TEXT NOT NULL DEFAULT 'besedka', scope_id TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT 'm',
			execution_kind TEXT NOT NULL DEFAULT 'interactive', fsm_type TEXT NOT NULL, status TEXT NOT NULL,
			current_state TEXT NOT NULL, iteration INTEGER NOT NULL DEFAULT 0, max_iterations INTEGER NOT NULL DEFAULT 20,
			wait_cycles INTEGER NOT NULL DEFAULT 0, context_json TEXT NOT NULL, promoted_context_json TEXT NOT NULL DEFAULT '',
			result_json TEXT, error_text TEXT, resume_at INTEGER, version INTEGER NOT NULL DEFAULT 0,
			source_message_seq INTEGER, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
		);
		INSERT INTO fsm_runs (id, chat_id, user_id, fsm_type, status, current_state, context_json, created_at, updated_at)
		VALUES ('legacy_run_1', 'townhall', 'alice', 'tool_loop', 'RUNNING', 'LLM_REQUEST', '[]', 1700000000, 1700000000);
	`)
	require.NoError(t, err)

	require.NoError(t, EnsureDBSchema(ctx, db))
	v, err := GetSchemaVersion(ctx, db)
	require.NoError(t, err)
	assert.Equal(t, SchemaVersion, v)

	store := NewStore(db)
	legacy, err := store.GetRun(ctx, "legacy_run_1")
	require.NoError(t, err)
	assert.Equal(t, "unknown", legacy.PrivacySensitivity)
	assert.True(t, isLegacyUnroutedRun(legacy))

	// Both clean and dirty UpdateRunState must NOT downgrade 'unknown' -> 'public'.
	legacy.PrivacySensitivity = "public"
	require.NoError(t, store.UpdateRunState(ctx, legacy))
	reloaded, err := store.GetRun(ctx, "legacy_run_1")
	require.NoError(t, err)
	assert.Equal(t, "unknown", reloaded.PrivacySensitivity)

	// Dirty update promotes 'unknown' -> 'private', and subsequent clean update cannot downgrade 'private'.
	reloaded.ContextJSON = `[{"role":"user","content":"secret"}]`
	reloaded.PrivacySensitivity = "private"
	reloaded.ActiveTier = "tier1"
	reloaded.RequestedTier = "auto"
	reloaded.EscalationCount = 1
	reloaded.EscalationReason = "escalate_provider_error"
	reloaded.AuthorizedTeacherOrigin = "https://teacher.example:443"
	require.NoError(t, store.UpdateRunState(ctx, reloaded))

	reloaded.PrivacySensitivity = "public"
	require.NoError(t, store.UpdateRunState(ctx, reloaded))
	final, err := store.GetRun(ctx, "legacy_run_1")
	require.NoError(t, err)
	assert.Equal(t, "private", final.PrivacySensitivity)
	assert.Equal(t, "auto", final.RequestedTier)
	assert.Equal(t, "tier1", final.ActiveTier)
	assert.Equal(t, 1, final.EscalationCount)
	assert.Equal(t, "escalate_provider_error", final.EscalationReason)
	assert.Equal(t, "https://teacher.example:443", final.AuthorizedTeacherOrigin)
}

func TestToolLoopRunner_LegacyAndChangedOriginFailClosed(t *testing.T) {
	ctx := context.Background()
	db, store := openTestFSMDB(t)

	var primaryCalls, teacherCalls int32
	router, cleanup := newFSMTestRouter(t,
		func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&primaryCalls, 1)
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"rate limited"}}`))
		},
		func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&teacherCalls, 1)
			encodeChatContent(w, "teacher-reply")
		},
		config.RouterModeAuto, true, false,
	)
	defer cleanup()

	runner := NewToolLoopRunner(router, nil, "qwen4-local")

	// 1. Legacy run (empty RequestedTier & ActiveTier) must stay strictly primary-only even under auto mode.
	legacyMsgs, err := EncodeMessages([]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}})
	require.NoError(t, err)
	legacyRun := &FSMRun{
		ID: "legacy_recover_run", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		MaxIterations: 5, ContextJSON: legacyMsgs, PrivacySensitivity: "unknown",
	}
	require.NoError(t, store.CreateRun(ctx, legacyRun))
	err = runner.Execute(ctx, legacyRun, store, nil, "qwen4-local")
	require.Error(t, err)
	assert.Equal(t, int32(0), atomic.LoadInt32(&teacherCalls), "legacy run must never escalate to teacher")

	// 2. CLI explicit Tier 2 run whose authorized_teacher_origin changed OR is empty fails closed with ErrRouteDenied
	// even when allow_private=true.
	for _, tc := range []struct {
		id     string
		origin string
	}{
		{"cli_changed_origin_run", "https://old-teacher.example:443"},
		{"cli_empty_origin_run", ""},
	} {
		cliRun := &FSMRun{
			ID: tc.id, ChatID: "cli", UserID: "local", IsDM: true, FrontendID: "cli",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 5, ContextJSON: legacyMsgs, RequestedTier: llm.TierTeacher, ActiveTier: llm.TierTeacher,
			PrivacySensitivity: llm.SensitivityPrivate, AuthorizedTeacherOrigin: tc.origin,
		}
		require.NoError(t, store.CreateRun(ctx, cliRun))
		err = runner.Execute(ctx, cliRun, store, nil, "qwen4-local")
		require.ErrorIs(t, err, llm.ErrRouteDenied, "case=%s", tc.id)
		assert.Equal(t, int32(0), atomic.LoadInt32(&teacherCalls))
	}
	_ = db
}

func TestToolLoopRunner_SingleEscalationStickinessAndMidTurnPrivacyDemotion(t *testing.T) {
	ctx := context.Background()
	db, store := openTestFSMDB(t)

	t.Run("429 escalates once and stays sticky across synthesis without duplicate tool execution", func(t *testing.T) {
		var primaryHits, teacherHits, toolRuns int32
		router, cleanup := newFSMTestRouter(t,
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&primaryHits, 1)
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"error":{"message":"429"}}`))
			},
			func(w http.ResponseWriter, r *http.Request) {
				n := atomic.AddInt32(&teacherHits, 1)
				if n == 1 {
					encodeChatToolCall(w, "tc_web_1", "web_search", `{"q":"go"}`)
					return
				}
				encodeChatContent(w, "synthesized-on-teacher")
			},
			config.RouterModeAuto, false, false,
		)
		defer cleanup()

		runner := NewToolLoopRunner(router, nil, "qwen4-local")
		msgs, _ := EncodeMessages([]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "search"}})
		run := &FSMRun{
			ID: "esc_sticky_run", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 1, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, run))

		ts := &simpleTestToolset{
			schemas: []openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "web_search"}}},
			execFn: func(_ context.Context, _ agentapi.ToolCall) (agentapi.ToolResult, error) {
				atomic.AddInt32(&toolRuns, 1)
				return agentapi.ToolResult{Content: "public search result"}, nil
			},
		}
		require.NoError(t, runner.Execute(ctx, run, store, ts, "qwen4-local"))
		assert.Equal(t, RunStatusCompleted, run.Status)
		assert.Equal(t, "synthesized-on-teacher", run.ResultJSON)
		assert.Equal(t, int32(1), atomic.LoadInt32(&toolRuns))
		assert.Equal(t, 1, run.EscalationCount)
		assert.Equal(t, llm.TierTeacher, run.ActiveTier)
		assert.Equal(t, int32(2), atomic.LoadInt32(&teacherHits))

		// Reconcile trajectory and confirm escalation_count == 1 and final_tier == tier2.
		trajStore, err := trajectory.NewSQLiteStore(db, false)
		require.NoError(t, err)
		startEv, _ := trajectory.MakeTurnStartEvent(run.ID, run.ID, 1, trajectory.TurnStartPayload{
			RunID: run.ID, Model: "qwen4-local", PrivacyLevel: "public", Generation: 1, Input: "search",
		})
		termEv, _ := trajectory.MakeTurnTerminalEvent(run.ID, run.ID, 1, trajectory.TurnTerminalPayload{
			Generation: 1, Reason: "completed", FinalReply: run.ResultJSON,
		})
		require.NoError(t, trajStore.RecordEvent(ctx, startEv))
		require.NoError(t, trajStore.RecordEvent(ctx, termEv))
		require.NoError(t, trajStore.ReconcileTerminalRuns(ctx))

		traj, err := trajStore.Get(ctx, run.ID)
		require.NoError(t, err)
		require.NotNil(t, traj)
		assert.Equal(t, 1, traj.EscalationCount)
		assert.Equal(t, "tier2", traj.FinalTier)
		assert.Equal(t, "qwen4-teacher", traj.FinalModel)
		assert.Equal(t, "qwen4-local", traj.Model)
	})

	t.Run("mid-turn private tool promotion (including error) blocks next tier2 call and resumes on tier1", func(t *testing.T) {
		for _, failTool := range []bool{false, true} {
			name := "success"
			if failTool {
				name = "error"
			}
			t.Run(name, func(t *testing.T) {
				var primaryHits, teacherHits int32
				router, cleanup := newFSMTestRouter(t,
					func(w http.ResponseWriter, r *http.Request) {
						atomic.AddInt32(&primaryHits, 1)
						encodeChatContent(w, "resumed-locally")
					},
					func(w http.ResponseWriter, r *http.Request) {
						n := atomic.AddInt32(&teacherHits, 1)
						if n == 1 {
							encodeChatToolCall(w, "tc_priv_1", "load_memory", `{"id":"m1"}`)
							return
						}
						encodeChatContent(w, "leaked-to-teacher")
					},
					config.RouterModeAuto, false, false,
				)
				defer cleanup()

				runner := NewToolLoopRunner(router, nil, "qwen4-local")
				msgs, _ := EncodeMessages([]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "check memory"}})
				runID := "priv_promote_" + name
				run := &FSMRun{
					ID: runID, ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
					FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
					MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierTeacher,
					PrivacySensitivity: llm.SensitivityPublic,
				}
				require.NoError(t, store.CreateRun(ctx, run))

				ts := &simpleTestToolset{
					schemas: []openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "load_memory"}}},
					execFn: func(_ context.Context, _ agentapi.ToolCall) (agentapi.ToolResult, error) {
						if failTool {
							return agentapi.ToolResult{}, errors.New("private memory access error")
						}
						return agentapi.ToolResult{Content: "secret user note"}, nil
					},
				}
				require.NoError(t, runner.Execute(ctx, run, store, ts, "qwen4-local"))
				assert.Equal(t, RunStatusCompleted, run.Status)
				assert.Equal(t, "resumed-locally", run.ResultJSON)
				assert.Equal(t, llm.SensitivityPrivate, run.PrivacySensitivity)
				assert.Equal(t, llm.TierPrimary, run.ActiveTier)
				assert.Equal(t, int32(1), atomic.LoadInt32(&teacherHits))
				assert.Equal(t, int32(1), atomic.LoadInt32(&primaryHits))
			})
		}
	})
}

func TestToolLoopRunner_EscalationTriggersAndNonTriggers(t *testing.T) {
	ctx := context.Background()
	_, store := openTestFSMDB(t)

	t.Run("ErrNoChoices enters repair then escalates once", func(t *testing.T) {
		var primaryHits, teacherHits int32
		router, cleanup := newFSMTestRouter(t,
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&primaryHits, 1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"choices":[]}`))
			},
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&teacherHits, 1)
				encodeChatContent(w, "recovered-by-teacher")
			},
			config.RouterModeAuto, false, false,
		)
		defer cleanup()

		runner := NewToolLoopRunner(router, nil, "qwen4-local")
		msgs, _ := EncodeMessages([]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}})
		run := &FSMRun{
			ID: "no_choices_run", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, run))
		require.NoError(t, runner.Execute(ctx, run, store, nil, "qwen4-local"))
		assert.Equal(t, "recovered-by-teacher", run.ResultJSON)
		assert.Equal(t, int32(2), atomic.LoadInt32(&primaryHits))
		assert.Equal(t, int32(1), atomic.LoadInt32(&teacherHits))
		assert.Equal(t, escalationReasonMalformedOutput, run.EscalationReason)
	})

	t.Run("401 and explicit refusal never escalate", func(t *testing.T) {
		var teacherHits int32
		router401, cleanup401 := newFSMTestRouter(t,
			func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"error":{"message":"bad key"}}`))
			},
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&teacherHits, 1)
				encodeChatContent(w, "nope")
			},
			config.RouterModeAuto, false, false,
		)
		defer cleanup401()
		runner := NewToolLoopRunner(router401, nil, "qwen4-local")
		msgs, _ := EncodeMessages([]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}})
		run401 := &FSMRun{
			ID: "no_esc_401", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, run401))
		require.Error(t, runner.Execute(ctx, run401, store, nil, "qwen4-local"))
		assert.Equal(t, int32(0), atomic.LoadInt32(&teacherHits))

		routerRefusal, cleanupRef := newFSMTestRouter(t,
			func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{{
						Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Refusal: "I cannot do that."},
					}},
				})
			},
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&teacherHits, 1)
				encodeChatContent(w, "nope")
			},
			config.RouterModeAuto, false, false,
		)
		defer cleanupRef()
		runnerRef := NewToolLoopRunner(routerRefusal, nil, "qwen4-local")
		runRef := &FSMRun{
			ID: "no_esc_refusal", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, runRef))
		require.NoError(t, runnerRef.Execute(ctx, runRef, store, nil, "qwen4-local"))
		assert.Equal(t, "I cannot do that.", runRef.ResultJSON)
		assert.Equal(t, int32(0), atomic.LoadInt32(&teacherHits))
	})

	t.Run("escalate_on_stall escalates on confirmed loop guard stall without unblocking prohibited calls", func(t *testing.T) {
		var primaryHits, teacherHits, toolExecs int32
		router, cleanup := newFSMTestRouter(t,
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&primaryHits, 1)
				encodeChatToolCall(w, "tc_stall", "web_search", `{"q":"same"}`)
			},
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&teacherHits, 1)
				encodeChatContent(w, "unstuck-by-teacher")
			},
			config.RouterModeAuto, false, true,
		)
		defer cleanup()

		runner := NewToolLoopRunner(router, nil, "qwen4-local")
		msgs, _ := EncodeMessages([]openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleUser, Content: "find answer"},
			{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{
				{ID: "tc_stall", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"q":"same"}`}},
			}},
		})
		run := &FSMRun{
			ID: "stall_esc_run", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StatePrepareSteps,
			Iteration: 4, MaxIterations: 10, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, run))
		// Seed 3 identical completed steps + loop-guard blocked strike so EvaluateLoopGuard returns LoopActionForceSynthesis.
		for i := 1; i <= 3; i++ {
			step := NewStepFromToolCall(run.ID, i, 0, openai.ToolCall{
				ID:       "prev_" + string(rune('0'+i)),
				Type:     openai.ToolTypeFunction,
				Function: openai.FunctionCall{Name: "web_search", Arguments: `{"q":"same"}`},
			}, ExecutionModeParallel)
			step.Status = StepStatusCompleted
			step.ResultJSON = `{"bob_tool_result_version":1,"result":{"content":"same output"}}`
			require.NoError(t, store.CreateSteps(ctx, []FSMStep{step}))
		}
		strikeStep := NewStepFromToolCall(run.ID, 3, 1, openai.ToolCall{
			ID: "strike_1", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"q":"same"}`},
		}, ExecutionModeParallel)
		strikeStep.Status = StepStatusSkipped
		strikeStep.ErrorText = LoopGuardBlockedErrorText
		require.NoError(t, store.CreateSteps(ctx, []FSMStep{strikeStep}))

		ts := &simpleTestToolset{
			schemas: []openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "web_search"}}},
			execFn: func(_ context.Context, _ agentapi.ToolCall) (agentapi.ToolResult, error) {
				atomic.AddInt32(&toolExecs, 1)
				return agentapi.ToolResult{Content: "should not execute"}, nil
			},
		}
		require.NoError(t, runner.Execute(ctx, run, store, ts, "qwen4-local"))
		assert.Equal(t, "unstuck-by-teacher", run.ResultJSON)
		assert.Equal(t, int32(0), atomic.LoadInt32(&toolExecs), "prohibited stalled tool calls must not execute")
		assert.Equal(t, int32(1), atomic.LoadInt32(&teacherHits))
		assert.Equal(t, 4, run.Iteration, "iteration counter must not reset on stall escalation")
		assert.Equal(t, 10, run.MaxIterations)
		assert.Equal(t, 1, run.EscalationCount)
		assert.Equal(t, escalationReasonStall, run.EscalationReason)
	})

	t.Run("HTTP 400, context.Canceled, refusal+malformed tool call, and exhausted-budget stall never escalate", func(t *testing.T) {
		var teacherHits int32
		primaryMode := "400"
		router, cleanup := newFSMTestRouter(t,
			func(w http.ResponseWriter, r *http.Request) {
				switch primaryMode {
				case "400":
					w.WriteHeader(http.StatusBadRequest)
					_, _ = w.Write([]byte(`{"error":{"message":"bad request"}}`))
				case "refusal_tool":
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
						Choices: []openai.ChatCompletionChoice{{
							Message: openai.ChatCompletionMessage{
								Role:    openai.ChatMessageRoleAssistant,
								Refusal: "Refused for safety.",
								ToolCalls: []openai.ToolCall{{
									ID:       "bad_tc",
									Type:     openai.ToolTypeFunction,
									Function: openai.FunctionCall{Name: "web_search", Arguments: "{not-json"},
								}},
							},
						}},
					})
				default:
					encodeChatContent(w, "synth-primary")
				}
			},
			func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&teacherHits, 1)
				encodeChatContent(w, "should-not-escalate")
			},
			config.RouterModeAuto, true, true,
		)
		defer cleanup()

		runner := NewToolLoopRunner(router, nil, "qwen4-local")
		msgs, _ := EncodeMessages([]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}})

		// HTTP 400
		run400 := &FSMRun{
			ID: "no_esc_400", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, run400))
		require.Error(t, runner.Execute(ctx, run400, store, nil, "qwen4-local"))

		// context.Canceled
		cancelCtx, cancel := context.WithCancel(ctx)
		cancel()
		runCancel := &FSMRun{
			ID: "no_esc_cancel", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, runCancel))
		require.ErrorIs(t, runner.Execute(cancelCtx, runCancel, store, nil, "qwen4-local"), context.Canceled)

		// Structured refusal paired with malformed tool call
		primaryMode = "refusal_tool"
		runRefTool := &FSMRun{
			ID: "no_esc_refusal_tool", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
			MaxIterations: 3, ContextJSON: msgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, runRefTool))
		ts := &simpleTestToolset{
			schemas: []openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "web_search"}}},
			execFn: func(_ context.Context, _ agentapi.ToolCall) (agentapi.ToolResult, error) {
				return agentapi.ToolResult{}, errors.New("must not run")
			},
		}
		res, err := runner.requestRoutedAssistantTurn(ctx, runRefTool, store, openai.ChatCompletionRequest{
			Model:    "qwen4-local",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
			Tools:    ts.schemas,
		}, "loop")
		require.NoError(t, err)
		assert.Equal(t, "Refused for safety.", res.resp.Choices[0].Message.Refusal)
		assert.Equal(t, 1, res.attempt, "refusal+malformed tool call must not retry or escalate")

		// Exhausted-budget stall (Iteration == MaxIterations) must NOT escalate.
		primaryMode = "synth"
		stallMsgs, _ := EncodeMessages([]openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleUser, Content: "find"},
			{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{
				{ID: "tc_stall_max", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"q":"same"}`}},
			}},
		})
		runStallMax := &FSMRun{
			ID: "no_esc_stall_max", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StatePrepareSteps,
			Iteration: 5, MaxIterations: 5, ContextJSON: stallMsgs, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
			PrivacySensitivity: llm.SensitivityPublic,
		}
		require.NoError(t, store.CreateRun(ctx, runStallMax))
		for i := 1; i <= 3; i++ {
			step := NewStepFromToolCall(runStallMax.ID, i, 0, openai.ToolCall{
				ID:       "pmax_" + string(rune('0'+i)),
				Type:     openai.ToolTypeFunction,
				Function: openai.FunctionCall{Name: "web_search", Arguments: `{"q":"same"}`},
			}, ExecutionModeParallel)
			step.Status = StepStatusCompleted
			step.ResultJSON = `{"bob_tool_result_version":1,"result":{"content":"same output"}}`
			require.NoError(t, store.CreateSteps(ctx, []FSMStep{step}))
		}
		strikeMax := NewStepFromToolCall(runStallMax.ID, 3, 1, openai.ToolCall{
			ID: "smax_1", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"q":"same"}`},
		}, ExecutionModeParallel)
		strikeMax.Status = StepStatusSkipped
		strikeMax.ErrorText = LoopGuardBlockedErrorText
		require.NoError(t, store.CreateSteps(ctx, []FSMStep{strikeMax}))

		require.NoError(t, runner.Execute(ctx, runStallMax, store, ts, "qwen4-local"))
		assert.Equal(t, "synth-primary", runStallMax.ResultJSON)
		assert.Equal(t, 0, runStallMax.EscalationCount)
		assert.Equal(t, llm.TierPrimary, runStallMax.ActiveTier)
		assert.Equal(t, int32(0), atomic.LoadInt32(&teacherHits))
	})
}

func TestPhase5_ProtectedContextBlocksEscalationAndTeacherReplyValidated(t *testing.T) {
	ctx := context.Background()

	// 1. Typed HasProtectedContext marks public Townhall runs private (replacing dead string sniffing).
	assert.Equal(t, llm.SensitivityPublic, initialPrivacySensitivity(ToolLoopRequest{
		FrontendID: "besedka",
		IsDM:       false,
		Messages:   []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hello"}},
	}, "besedka"))
	assert.Equal(t, llm.SensitivityPrivate, initialPrivacySensitivity(ToolLoopRequest{
		FrontendID:          "besedka",
		IsDM:                false,
		HasProtectedContext: true,
		Messages:            []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hello"}},
	}, "besedka"))
	assert.Equal(t, llm.SensitivityPrivate, initialPrivacySensitivity(ToolLoopRequest{
		FrontendID: "unknown",
		IsDM:       false,
	}, "unknown"))
	assert.Equal(t, llm.SensitivityPrivate, initialPrivacySensitivity(ToolLoopRequest{
		FrontendID: "besedka",
		IsDM:       false,
		Messages:   []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Look:\n\n[Attachment: notes.txt (id: f1, type: text/plain)]:\n```\nsecret\n```"}},
	}, "besedka"))

	// 2. Teacher empty reply after escalation gets one repair attempt; still-empty fails loudly.
	var teacherCalls int32
	primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"rate limited"}}`))
	}))
	defer primarySrv.Close()

	teacherMode := "empty_then_ok"
	teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&teacherCalls, 1)
		w.Header().Set("Content-Type", "application/json")
		if teacherMode == "empty_then_ok" && n == 2 {
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"repaired-teacher"},"finish_reason":"stop"}]}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"stop"}]}`))
	}))
	defer teacherSrv.Close()

	cfg := config.Defaults()
	cfg.OpenAIBaseURL = primarySrv.URL + "/v1"
	cfg.OpenAIModel = "qwen4-local"
	cfg.TeacherBaseURL = teacherSrv.URL + "/v1"
	cfg.TeacherModel = "qwen4-teacher"
	cfg.RouterMode = config.RouterModeAuto
	cfg.RouterAllowPrivate = false
	primary := llm.NewClient(cfg, primarySrv.Client())
	teacher, _, err := llm.NewTeacherClient(cfg, teacherSrv.Client())
	require.NoError(t, err)
	router, err := llm.NewRouter(cfg, primary, teacher)
	require.NoError(t, err)

	db, store := openTestFSMDB(t)
	runner := NewToolLoopRunner(router, nil, "qwen4-local")

	runRepairOK := &FSMRun{
		ID: "run_teacher_repair_ok", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		Iteration: 0, MaxIterations: 5, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
		PrivacySensitivity: llm.SensitivityPublic,
	}
	require.NoError(t, store.CreateRun(ctx, runRepairOK))
	res, err := runner.requestRoutedAssistantTurn(ctx, runRepairOK, store, openai.ChatCompletionRequest{
		Model:    "qwen4-local",
		Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
	}, "loop")
	require.NoError(t, err)
	assert.Equal(t, "repaired-teacher", res.resp.Choices[0].Message.Content)
	assert.Equal(t, int32(2), atomic.LoadInt32(&teacherCalls))

	// Verify immutable pre-dispatch pending intent event was persisted before the teacher outcome.
	rows, err := db.QueryContext(ctx, `SELECT payload FROM agent_trajectory_events WHERE run_id = ? AND event_type = ?`, runRepairOK.ID, trajectory.EventTypeModelRoute)
	require.NoError(t, err)
	defer func() { _ = rows.Close() }()
	sawPending := false
	sawSucceeded := false
	for rows.Next() {
		var raw []byte
		require.NoError(t, rows.Scan(&raw))
		var rp trajectory.ModelRoutePayload
		require.NoError(t, json.Unmarshal(raw, &rp))
		if rp.SelectedTier == llm.TierTeacher && rp.Outcome == "pending" {
			sawPending = true
		}
		if rp.SelectedTier == llm.TierTeacher && rp.Outcome == llm.RouteOutcomeSucceeded {
			sawSucceeded = true
		}
	}
	require.NoError(t, rows.Err())
	assert.True(t, sawPending, "expected pre-dispatch pending intent model_route event")
	assert.True(t, sawSucceeded, "expected post-dispatch succeeded model_route event")

	// Always-empty teacher reply must fail loudly instead of completing with empty content.
	atomic.StoreInt32(&teacherCalls, 0)
	teacherMode = "always_empty"
	runAlwaysEmpty := &FSMRun{
		ID: "run_teacher_always_empty", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		Iteration: 0, MaxIterations: 5, RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary,
		PrivacySensitivity: llm.SensitivityPublic,
	}
	require.NoError(t, store.CreateRun(ctx, runAlwaysEmpty))
	_, err = runner.requestRoutedAssistantTurn(ctx, runAlwaysEmpty, store, openai.ChatCompletionRequest{
		Model:    "qwen4-local",
		Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
	}, "loop")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "empty or malformed response after retry")
	assert.Equal(t, int32(2), atomic.LoadInt32(&teacherCalls))
}

func TestPhase5_Tier1TelemetryWriteFailureDoesNotDiscardReply(t *testing.T) {
	ctx := context.Background()
	primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"tier1-ok"},"finish_reason":"stop"}]}`))
	}))
	defer primarySrv.Close()

	cfg := config.Defaults()
	cfg.OpenAIBaseURL = primarySrv.URL + "/v1"
	cfg.OpenAIModel = "qwen4-local"
	cfg.RouterMode = config.RouterModeOff
	primary := llm.NewClient(cfg, primarySrv.Client())
	router, err := llm.NewRouter(cfg, primary, nil)
	require.NoError(t, err)

	db, store := openTestFSMDB(t)
	runner := NewToolLoopRunner(router, nil, "qwen4-local")

	run := &FSMRun{
		ID: "run_tier1_telemetry_fail", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		Iteration: 0, MaxIterations: 5, RequestedTier: llm.TierPrimary, ActiveTier: llm.TierPrimary,
		PrivacySensitivity: llm.SensitivityPublic,
	}
	require.NoError(t, store.CreateRun(ctx, run))

	// Make agent_trajectory_events reject writes after NextDispatchSeq succeeds.
	_, err = db.Exec(`CREATE TRIGGER deny_route_insert BEFORE INSERT ON agent_trajectory_events WHEN NEW.event_type = 'model_route' BEGIN SELECT RAISE(ABORT, 'simulated telemetry write failure'); END;`)
	require.NoError(t, err)

	res, err := runner.dispatchSingle(ctx, run, store, openai.ChatCompletionRequest{
		Model:    "qwen4-local",
		Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
	}, "loop", 1, llm.TierPrimary, llm.TierPrimary, "default")
	require.NoError(t, err)
	require.NotNil(t, res.resp)
	assert.Equal(t, "tier1-ok", res.resp.Choices[0].Message.Content)
}

func TestRecordLLMResponseEvent_PersistsUsageOnlyWhenReported(t *testing.T) {
	ctx := context.Background()
	db, store := openTestFSMDB(t)
	run := &FSMRun{
		ID: "run_usage_test", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		Iteration: 1, MaxIterations: 5,
	}
	require.NoError(t, store.CreateRun(ctx, run))

	// With reported usage.
	recordLLMResponseEvent(ctx, store, run, "loop",
		openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "hello"},
		nil,
		dispatchResult{
			dispatchSeq: 1,
			attempt:     1,
			decision:    llm.RouteDecision{SelectedTier: llm.TierPrimary, Model: "local-m"},
			resp: &openai.ChatCompletionResponse{
				Usage: openai.Usage{PromptTokens: 210, CompletionTokens: 17, TotalTokens: 227},
			},
		},
	)
	// Without reported usage.
	recordLLMResponseEvent(ctx, store, run, "loop",
		openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "world"},
		nil,
		dispatchResult{
			dispatchSeq: 2,
			attempt:     1,
			decision:    llm.RouteDecision{SelectedTier: llm.TierPrimary, Model: "local-m"},
			resp:        &openai.ChatCompletionResponse{},
		},
	)

	rows, err := db.QueryContext(ctx, `SELECT step_id, payload FROM agent_trajectory_events WHERE trajectory_id = ? AND event_type = 'llm_response' ORDER BY step_id`, run.ID)
	require.NoError(t, err)
	defer func() { _ = rows.Close() }()

	got := map[string]string{}
	for rows.Next() {
		var stepID, payload string
		require.NoError(t, rows.Scan(&stepID, &payload))
		got[stepID] = payload
	}
	require.NoError(t, rows.Err())
	require.Len(t, got, 2)

	var p1 trajectory.LLMResponsePayload
	require.NoError(t, json.Unmarshal([]byte(got["resp_loop_seq1"]), &p1))
	require.NotNil(t, p1.PromptTokens)
	require.NotNil(t, p1.CompletionTokens)
	require.NotNil(t, p1.TotalTokens)
	assert.Equal(t, 210, *p1.PromptTokens)
	assert.Equal(t, 17, *p1.CompletionTokens)
	assert.Equal(t, 227, *p1.TotalTokens)

	assert.NotContains(t, got["resp_loop_seq2"], "prompt_tokens")
	assert.NotContains(t, got["resp_loop_seq2"], "completion_tokens")
	assert.NotContains(t, got["resp_loop_seq2"], "total_tokens")
}

type stubToolInvoker struct {
	fn func(ctx context.Context, name, args string) (string, error)
}

func (s *stubToolInvoker) Execute(ctx context.Context, name, args string) (string, error) {
	return s.fn(ctx, name, args)
}

func TestEngine_DeploymentPinningAndMissingPostRestoreFailure(t *testing.T) {
	ctx := context.Background()
	db, store := openTestFSMDB(t)

	var srvAModels, srvBModels []string
	var mu sync.Mutex
	swapDone := make(chan struct{})
	firstCallSeen := make(chan struct{}, 1)

	srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		m, _ := body["model"].(string)
		mu.Lock()
		srvAModels = append(srvAModels, m)
		callCount := len(srvAModels)
		mu.Unlock()
		if callCount == 1 {
			firstCallSeen <- struct{}{}
			<-swapDone
		}
		w.Header().Set("Content-Type", "application/json")
		if callCount == 1 {
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{
					Role: "assistant",
					ToolCalls: []openai.ToolCall{{
						ID: "call_1", Type: openai.ToolTypeFunction,
						Function: openai.FunctionCall{Name: "web_search", Arguments: `{"query":"test"}`},
					}},
				}}},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{
				Role: "assistant", Content: "done-on-A",
			}}},
		})
	}))
	defer srvA.Close()

	srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		m, _ := body["model"].(string)
		mu.Lock()
		srvBModels = append(srvBModels, m)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{
				Role: "assistant", Content: "done-on-B",
			}}},
		})
	}))
	defer srvB.Close()

	clientA := llm.NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srvA.URL + "/v1", OpenAIModel: "base"}, srvA.Client())
	clientB := llm.NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srvB.URL + "/v1", OpenAIModel: "base"}, srvB.Client())
	router, err := llm.NewRouter(&config.Config{OpenAIModel: "base", RouterMode: config.RouterModeOff}, clientA, nil)
	require.NoError(t, err)
	router.SwapPrimaryBinding(&llm.PrimaryBinding{
		Client: clientA, BaseModel: "base", RequestModel: "lora_a", AdapterID: "ad-a", ManifestSHA256: "sha-a", DeploymentID: "dep-a", Generation: 1,
	})

	inv := &stubToolInvoker{fn: func(ctx context.Context, name, args string) (string, error) { return "search-ok", nil }}
	eng := NewEngine(NewStaticStoreProvider(store), router, inv, WithDefaultModel("base"))

	runResCh := make(chan *ToolLoopResult, 1)
	runErrCh := make(chan error, 1)
	go func() {
		res, rErr := eng.RunToolLoop(ctx, ToolLoopRequest{
			RunID: "run_pinned_1", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "hi"}},
			Tools: []openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "web_search"}}},
			MaxIterations: 3,
		})
		runResCh <- res
		runErrCh <- rErr
	}()

	<-firstCallSeen
	// Swap active binding to dep-b mid-run.
	router.SwapPrimaryBinding(&llm.PrimaryBinding{
		Client: clientB, BaseModel: "base", RequestModel: "lora_b", AdapterID: "ad-b", ManifestSHA256: "sha-b", DeploymentID: "dep-b", Generation: 2,
	})
	close(swapDone)

	require.NoError(t, <-runErrCh)
	res1 := <-runResCh
	assert.Equal(t, "done-on-A", res1.Content)

	stored1, err := store.GetRun(ctx, "run_pinned_1")
	require.NoError(t, err)
	assert.Equal(t, "dep-a", stored1.DeploymentID)
	assert.Equal(t, "sha-a", stored1.ManifestSHA256)
	assert.Equal(t, uint64(1), stored1.RoutingGeneration)

	// New run must use dep-b.
	res2, err := eng.RunToolLoop(ctx, ToolLoopRequest{
		RunID: "run_pinned_2", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "hi2"}},
		MaxIterations: 2,
	})
	require.NoError(t, err)
	assert.Equal(t, "done-on-B", res2.Content)

	mu.Lock()
	assert.Equal(t, []string{"lora_a", "lora_a"}, srvAModels)
	assert.Equal(t, []string{"lora_b"}, srvBModels)
	mu.Unlock()

	// Verify model_route provenance emitted for run_pinned_1.
	var payloadRaw string
	err = db.QueryRowContext(ctx, `SELECT payload FROM agent_trajectory_events WHERE trajectory_id = 'run_pinned_1' AND event_type = 'model_route' LIMIT 1`).Scan(&payloadRaw)
	require.NoError(t, err)
	var mr trajectory.ModelRoutePayload
	require.NoError(t, json.Unmarshal([]byte(payloadRaw), &mr))
	assert.Equal(t, "dep-a", mr.DeploymentID)
	assert.Equal(t, "sha-a", mr.ManifestSHA256)
	assert.Equal(t, uint64(1), mr.Generation)
	assert.Equal(t, "lora_a", mr.Model)

	// Post-S3-restore run referencing a missing deployment must fail explicitly instead of silently reassigning.
	restoredRun := &FSMRun{
		ID: "run_missing_dep", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		Model: "lora_gone", FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		MaxIterations: 3, ContextJSON: `[{"role":"user","content":"resume"}]`,
		RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary, PrivacySensitivity: llm.SensitivityPrivate,
		DeploymentID: "dep-absent-from-host", ManifestSHA256: "sha-gone", RoutingGeneration: 9,
	}
	require.NoError(t, store.CreateRun(ctx, restoredRun))
	pinned, err := eng.ActivePinnedDeploymentIDs(ctx)
	require.NoError(t, err)
	assert.Contains(t, pinned, "dep-absent-from-host")

	require.NoError(t, eng.Recover(ctx))
	require.Eventually(t, func() bool {
		got, gErr := store.GetRun(ctx, "run_missing_dep")
		return gErr == nil && got.Status == RunStatusFailed
	}, 2*time.Second, 20*time.Millisecond)
	failedRun, err := store.GetRun(ctx, "run_missing_dep")
	require.NoError(t, err)
	assert.Contains(t, failedRun.ErrorText, "unavailable on this host")
	mu.Lock()
	assert.Len(t, srvBModels, 1, "must never silently reassign missing deployment to active dep-b")
	mu.Unlock()

	// Matching DeploymentID with mismatched ManifestSHA256 must fail explicitly (tuple validation).
	mismatchRun := &FSMRun{
		ID: "run_mismatch_sha", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		Model: "lora_b", FSMType: FSMTypeToolLoop, Status: RunStatusRunning, CurrentState: StateLLMRequest,
		MaxIterations: 3, ContextJSON: `[{"role":"user","content":"resume"}]`,
		RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary, PrivacySensitivity: llm.SensitivityPrivate,
		DeploymentID: "dep-b", ManifestSHA256: "wrong-sha", RoutingGeneration: 2,
	}
	require.NoError(t, store.CreateRun(ctx, mismatchRun))
	require.NoError(t, eng.Recover(ctx))
	require.Eventually(t, func() bool {
		got, gErr := store.GetRun(ctx, "run_mismatch_sha")
		return gErr == nil && got.Status == RunStatusFailed
	}, 2*time.Second, 20*time.Millisecond)

	// Reactivated deployment after rollback (same deployment_id & manifest_sha256, newer generation)
	// must remain valid for durable lease acquisition.
	router.SwapPrimaryBinding(&llm.PrimaryBinding{
		Client: clientB, BaseModel: "base", RequestModel: "lora_b", AdapterID: "ad-b", ManifestSHA256: "sha-b", DeploymentID: "dep-b", Generation: 4,
	})
	lease, wModel, err := eng.acquireDurableLease(ctx, &FSMRun{
		ID: "run_pre_rollback", DeploymentID: "dep-b", ManifestSHA256: "sha-b", RoutingGeneration: 2,
	})
	require.NoError(t, err)
	require.NotNil(t, lease)
	assert.Equal(t, "lora_b", wModel)
	lease.Release()

	// PollDueWaitingRuns under degraded primary must leave WAITING run undisturbed with ResumeAt intact.
	past := time.Now().Unix() - 10
	waitingRun := &FSMRun{
		ID: "run_waiting_degraded", ChatID: "townhall", UserID: "alice", FrontendID: "besedka",
		Model: "lora_b", FSMType: FSMTypeToolLoop, Status: RunStatusWaiting, CurrentState: StateWaiting,
		ResumeAt: &past, MaxIterations: 3, ContextJSON: `[{"role":"user","content":"wait"}]`,
		RequestedTier: llm.TierAuto, ActiveTier: llm.TierPrimary, PrivacySensitivity: llm.SensitivityPrivate,
		DeploymentID: "dep-b", ManifestSHA256: "sha-b", RoutingGeneration: 2,
	}
	require.NoError(t, store.CreateRun(ctx, waitingRun))
	router.SetPrimaryDegraded("degraded for test")
	require.NoError(t, eng.PollDueWaitingRuns(ctx))
	time.Sleep(100 * time.Millisecond)
	stillWaiting, err := store.GetRun(ctx, "run_waiting_degraded")
	require.NoError(t, err)
	assert.Equal(t, RunStatusWaiting, stillWaiting.Status)
	require.NotNil(t, stillWaiting.ResumeAt)
	assert.Equal(t, past, *stillWaiting.ResumeAt)
}
