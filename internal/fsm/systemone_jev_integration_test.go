package fsm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newMockJevClient(t *testing.T, handler func(w http.ResponseWriter, r *http.Request, body map[string]any)) (*llm.SystemOneClient, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		assert.Equal(t, "/v1/systemone", r.URL.Path)
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
		assert.Equal(t, "Bearer jev-int-secret", r.Header.Get("Authorization"))

		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); !assert.NoError(t, err) {
			http.Error(w, "invalid json", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		handler(w, r, body)
	}))
	t.Cleanup(srv.Close)

	cfg := &config.Config{
		SystemOneBaseURL:           srv.URL,
		SystemOneAPIKey:            "jev-int-secret",
		SystemOneProtocol:          config.SystemOneProtocolJev,
		SystemOneModel:             "clef-flash",
		SystemOneTimeout:           5 * time.Second,
		SystemOneEmbeddingsEnabled: false,
	}
	client, err := llm.NewSystemOneClient(cfg, srv.Client())
	require.NoError(t, err)
	return client, &calls
}

func TestJevSystemOneCompactionGate_Integration(t *testing.T) {
	ctx := context.Background()
	compCfg := CompactionConfig{
		Enabled:            true,
		MinIterations:      1,
		IntervalIterations: 1,
		TailIterations:     1,
		SoftThresholdBytes: 1,
		HardThresholdBytes: 1024 * 1024,
	}

	makeSummarizerResponse := func(goal string) *openai.ChatCompletionResponse {
		stateJSON, err := json.Marshal(map[string]any{
			"should_compact": true,
			"reason":         "verified checkpoint",
			"state": map[string]any{
				"goal":              goal,
				"verified_facts":    []string{"tests passed"},
				"progress_summary":  "checkpointed",
				"open_issues":       []string{},
				"next_action":       "report summary",
				"artifact_pointers": []string{},
			},
		})
		require.NoError(t, err)
		return &openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{
				Message: openai.ChatCompletionMessage{
					Role:    openai.ChatMessageRoleAssistant,
					Content: string(stateJSON),
				},
			}},
		}
	}

	t.Run("skip with unset defer threshold bypasses System-2 and persists telemetry", func(t *testing.T) {
		db, store, run := newCompactionTestStoreAndRun(t, "run_jev_comp_skip", 4, 3)
		s1, calls := newMockJevClient(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
			qs, ok := body["questions"].(map[string]any)
			if !assert.True(t, ok) || !assert.Contains(t, qs, "compaction") {
				http.Error(w, "missing compaction question", http.StatusBadRequest)
				return
			}
			_, _ = w.Write([]byte(`{
				"model":"clef-flash",
				"answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":0.62,"compact":0.38}}},
				"usage":{"input_tokens":312,"output_tokens":14}
			}`))
		})
		llmStub := &stubFSMLLMClient{
			fn: func(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
				t.Fatal("System-2 must not be invoked on provider_calibrated skip")
				return nil, nil
			},
		}

		runner := NewToolLoopRunner(llmStub, nil, "qwen4")
		runner.SetCompactionConfig(compCfg)
		runner.SetSystemOneClient(s1)
		runner.SetSystemOneConfig(SystemOneControlConfig{
			CompactionEnabled:        true,
			CompactionDeferThreshold: 0,
			FallbackOnError:          false,
		})

		require.NoError(t, runner.maybeCompact(ctx, run, store, "qwen4"))
		assert.Equal(t, int32(1), calls.Load())
		assert.Equal(t, int32(0), llmStub.calls.Load())

		events := listRecordedEvents(t, db, run.ID)
		var sawS1, sawComp bool
		for _, ev := range events {
			if ev.EventType == "system1_decision" {
				sawS1 = true
				var p trajectory.SystemOneDecisionPayload
				require.NoError(t, json.Unmarshal(ev.Payload, &p))
				assert.Equal(t, "compaction", p.Task)
				assert.Equal(t, "skip", p.Choice)
				assert.Equal(t, llm.SystemOneProbabilityKindProviderCalibrated, p.ChoiceBasis)
				assert.True(t, p.CalibrationApplied)
				assert.Equal(t, "jev:clef-flash", p.CalibrationProfile)
				assert.Equal(t, "skip", p.AppliedAction)
				assert.Equal(t, 312, p.PrefixTokens)
				assert.Equal(t, 14, p.SuffixTokens)
				assert.GreaterOrEqual(t, p.LatencyMs, int64(0))
				require.Len(t, p.Scores, 2)
				assert.Equal(t, "skip", p.Scores[0].ID)
				assert.InDelta(t, 0.62, p.Scores[0].Probability, 1e-9)
				assert.Equal(t, "compact", p.Scores[1].ID)
				assert.InDelta(t, 0.38, p.Scores[1].Probability, 1e-9)
			}
			if ev.EventType == "compaction" {
				sawComp = true
				var p trajectory.CompactionEventPayload
				require.NoError(t, json.Unmarshal(ev.Payload, &p))
				assert.False(t, p.ShouldCompact)
				assert.Equal(t, "system1_skip", p.DecisionSource)
			}
		}
		assert.True(t, sawS1)
		assert.True(t, sawComp)
	})

	t.Run("compact with unset defer threshold invokes Stage-2 summarizer", func(t *testing.T) {
		db, store, run := newCompactionTestStoreAndRun(t, "run_jev_comp_compact", 4, 3)
		s1, _ := newMockJevClient(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
			_, _ = w.Write([]byte(`{
				"model":"clef-flash",
				"answers":{"compaction":{"type":"choice","choice":"compact","probabilities":{"skip":0.35,"compact":0.65}}},
				"usage":{"input_tokens":280,"output_tokens":0}
			}`))
		})
		llmStub := &stubFSMLLMClient{
			fn: func(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
				return makeSummarizerResponse("jev compact goal"), nil
			},
		}

		runner := NewToolLoopRunner(llmStub, nil, "qwen4")
		runner.SetCompactionConfig(compCfg)
		runner.SetSystemOneClient(s1)
		runner.SetSystemOneConfig(SystemOneControlConfig{
			CompactionEnabled:        true,
			CompactionDeferThreshold: 0,
			FallbackOnError:          false,
		})

		require.NoError(t, runner.maybeCompact(ctx, run, store, "qwen4"))
		assert.Equal(t, int32(1), llmStub.calls.Load())

		events := listRecordedEvents(t, db, run.ID)
		var sawCompact bool
		for _, ev := range events {
			if ev.EventType == "system1_decision" {
				var p trajectory.SystemOneDecisionPayload
				require.NoError(t, json.Unmarshal(ev.Payload, &p))
				assert.Equal(t, "compact", p.AppliedAction)
				assert.Equal(t, "compact", p.Choice)
				assert.Equal(t, 280, p.PrefixTokens)
				sawCompact = true
			}
		}
		assert.True(t, sawCompact)
	})

	t.Run("explicit positive and negative defer thresholds on provider_calibrated", func(t *testing.T) {
		var mu sync.Mutex
		pSkip, pCompact, choice := 0.60, 0.40, "skip"
		s1, _ := newMockJevClient(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
			mu.Lock()
			s, c, ch := pSkip, pCompact, choice
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model": "clef-flash",
				"answers": map[string]any{
					"compaction": map[string]any{
						"type":          "choice",
						"choice":        ch,
						"probabilities": map[string]any{"skip": s, "compact": c},
					},
				},
				"usage": map[string]any{"input_tokens": 100, "output_tokens": 0},
			})
		})
		llmStub := &stubFSMLLMClient{
			fn: func(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
				return makeSummarizerResponse("deferred"), nil
			},
		}

		dec := &systemOneCompactionDecider{
			s1Client:  s1,
			llmClient: llmStub,
			cfg: SystemOneControlConfig{
				CompactionEnabled:        true,
				CompactionDeferThreshold: 0.75,
				FallbackOnError:          false,
			},
			probeTimeout: 5 * time.Second,
		}
		input := CompactionProbeInput{
			Run:              &FSMRun{ID: "run_jev_defer"},
			Model:            "qwen4",
			OriginalUserGoal: "test",
		}

		// Low confidence (maxProb 0.60 < 0.75) defers to System-2.
		resLow, err := dec.DecideCompaction(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "system2_defer", resLow.DecisionSource)
		require.NotNil(t, resLow.DecisionTelemetry)
		assert.Equal(t, "defer_to_system2", resLow.DecisionTelemetry.AppliedAction)
		assert.NotEmpty(t, resLow.DecisionTelemetry.DeferReason)

		// High confidence (maxProb 0.85 >= 0.75) does not defer.
		mu.Lock()
		pSkip, pCompact, choice = 0.85, 0.15, "skip"
		mu.Unlock()
		resHigh, err := dec.DecideCompaction(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "system1_skip", resHigh.DecisionSource)
		assert.False(t, resHigh.ShouldCompact)

		// Negative threshold disables deferral even at low confidence (0.55 / 0.45).
		dec.cfg.CompactionDeferThreshold = -1
		mu.Lock()
		pSkip, pCompact, choice = 0.55, 0.45, "skip"
		mu.Unlock()
		resNoDefer, err := dec.DecideCompaction(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "system1_skip", resNoDefer.DecisionSource)
		assert.False(t, resNoDefer.ShouldCompact)
	})

	t.Run("cross-protocol and unapplied calibration rejected", func(t *testing.T) {
		profile := "cal_v2_4k"
		err := validateCompactionCalibrationForProtocol(llm.SystemOneProtocolV1, &llm.DecisionResultEntry{
			ID:              "compaction",
			Choice:          "skip",
			ProbabilityKind: llm.SystemOneProbabilityKindProviderCalibrated,
			Calibration: llm.DecisionCalibrationMeta{
				Profile: &profile,
				Applied: true,
			},
		}, 0)
		require.ErrorContains(t, err, "calibrated_affine")

		err = validateCompactionCalibrationForProtocol(config.SystemOneProtocolJev, &llm.DecisionResultEntry{
			ID:              "compaction",
			Choice:          "skip",
			ProbabilityKind: "calibrated_affine",
			Calibration: llm.DecisionCalibrationMeta{
				Profile: &profile,
				Applied: true,
			},
		}, 0)
		require.ErrorContains(t, err, "provider_calibrated")

		err = validateCompactionCalibrationForProtocol(config.SystemOneProtocolJev, &llm.DecisionResultEntry{
			ID:              "compaction",
			Choice:          "skip",
			ProbabilityKind: llm.SystemOneProbabilityKindProviderCalibrated,
			Calibration: llm.DecisionCalibrationMeta{
				Profile: &profile,
				Applied: false,
			},
		}, 0)
		require.ErrorContains(t, err, "calibration was not applied")
	})

	t.Run("contradictory choice and 0.5 boundary use compact probability", func(t *testing.T) {
		var mu sync.Mutex
		var pSkip, pCompact float64
		var choice string
		s1, _ := newMockJevClient(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
			mu.Lock()
			s, c, ch := pSkip, pCompact, choice
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model": "clef-flash",
				"answers": map[string]any{
					"compaction": map[string]any{
						"type":          "choice",
						"choice":        ch,
						"probabilities": map[string]any{"skip": s, "compact": c},
					},
				},
				"usage": map[string]any{"input_tokens": 50, "output_tokens": 0},
			})
		})
		llmStub := &stubFSMLLMClient{
			fn: func(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
				return makeSummarizerResponse("boundary"), nil
			},
		}
		dec := &systemOneCompactionDecider{
			s1Client:     s1,
			llmClient:    llmStub,
			cfg:          SystemOneControlConfig{CompactionEnabled: true, CompactionDeferThreshold: 0},
			probeTimeout: 5 * time.Second,
		}
		input := CompactionProbeInput{Run: &FSMRun{ID: "run_jev_bound"}, Model: "qwen4", OriginalUserGoal: "test"}

		// Contradictory choice="compact" with P(compact)=0.10 must skip.
		mu.Lock()
		pSkip, pCompact, choice = 0.90, 0.10, "compact"
		mu.Unlock()
		resContra, err := dec.DecideCompaction(ctx, input)
		require.NoError(t, err)
		assert.False(t, resContra.ShouldCompact)
		assert.Equal(t, "system1_skip", resContra.DecisionSource)

		// Boundary 0.49 skips; 0.50 compacts.
		mu.Lock()
		pSkip, pCompact, choice = 0.51, 0.49, "skip"
		mu.Unlock()
		resBelow, err := dec.DecideCompaction(ctx, input)
		require.NoError(t, err)
		assert.False(t, resBelow.ShouldCompact)

		mu.Lock()
		pSkip, pCompact, choice = 0.50, 0.50, "compact"
		mu.Unlock()
		resAt, err := dec.DecideCompaction(ctx, input)
		require.NoError(t, err)
		assert.True(t, resAt.ShouldCompact)
		assert.Equal(t, "system1_gate_system2_summarizer", resAt.DecisionSource)
	})

	t.Run("bob-s1 calibrated_affine still requires RiskThreshold5Pct when threshold is 0", func(t *testing.T) {
		profile := "cal_v2_4k"
		err := validateCompactionCalibration(&llm.DecisionResultEntry{
			ID:              "compaction",
			Choice:          "skip",
			ProbabilityKind: "calibrated_affine",
			Calibration: llm.DecisionCalibrationMeta{
				Profile:           &profile,
				Applied:           true,
				RiskThreshold5Pct: nil,
			},
		}, 0)
		require.ErrorContains(t, err, "risk_threshold_5pct")
	})
}

func TestJevSystemOneLoopGuard_Integration(t *testing.T) {
	ctx := context.Background()
	cfg := DefaultLoopGuardConfig()
	run := &FSMRun{ID: "run_jev_lg", Iteration: 6}

	// History with repeated unchanged read-only calls for hybrid mode.
	repeatHistory := []FSMStep{
		{ID: "h1", RunID: run.ID, Iteration: 1, ToolName: "read_file", ArgsJSON: `{"path":"a.go"}`, Status: StepStatusCompleted, ResultJSON: "same"},
		{ID: "h2", RunID: run.ID, Iteration: 2, ToolName: "read_file", ArgsJSON: `{"path":"a.go"}`, Status: StepStatusCompleted, ResultJSON: "same"},
	}
	repeatCall := []openai.ToolCall{{ID: "tc_rep", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "read_file", Arguments: `{"path":"a.go"}`}}}

	// History with 3 consecutive failures (no identical repeated call) for semantic warn/enforce modes.
	semanticHistory := []FSMStep{
		{ID: "s1", RunID: run.ID, Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"grep foo a.go"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 1\nno match 1"},
		{ID: "s2", RunID: run.ID, Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"grep bar b.go"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 1\nno match 2"},
		{ID: "s3", RunID: run.ID, Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"grep baz c.go"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 1\nno match 3"},
	}
	candidateRead := []openai.ToolCall{{ID: "tc_rd", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"grep qux d.go"}`}}}

	var mu sync.Mutex
	var lgChoice string
	var pNone, pIntercept, pForce float64
	s1, calls := newMockJevClient(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
		mu.Lock()
		ch, pn, pi, pf := lgChoice, pNone, pIntercept, pForce
		mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": "clef-flash",
			"answers": map[string]any{
				"loop_guard": map[string]any{
					"type":   "choice",
					"choice": ch,
					"probabilities": map[string]any{
						"none":            pn,
						"intercept":       pi,
						"force_synthesis": pf,
					},
				},
			},
			"usage": map[string]any{"input_tokens": 210, "output_tokens": 0},
		})
	})

	setResp := func(ch string, pn, pi, pf float64) {
		mu.Lock()
		defer mu.Unlock()
		lgChoice, pNone, pIntercept, pForce = ch, pn, pi, pf
	}

	t.Run("shadow disagrees with provider and preserves heuristic action", func(t *testing.T) {
		setResp("none", 0.95, 0.03, 0.02)
		v, tel, err := EvaluateLoopGuard(ctx, run, "goal-shadow", repeatHistory, repeatCall, cfg, s1, SystemOneControlConfig{
			LoopGuardMode: "shadow",
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, v.Action)
		require.NotNil(t, tel)
		assert.True(t, tel.ShadowMode)
		assert.Equal(t, "none", tel.Choice)
		assert.Equal(t, "intercept", tel.AppliedAction)
		assert.Equal(t, "jev:clef-flash", tel.CalibrationProfile)
		assert.Equal(t, 210, tel.PrefixTokens)
		assert.Equal(t, llm.SystemOneProbabilityKindProviderCalibrated, tel.ChoiceBasis)
	})

	t.Run("hybrid intercepts on intercept and allows on none", func(t *testing.T) {
		setResp("intercept", 0.05, 0.85, 0.10)
		vInt, telInt, err := EvaluateLoopGuard(ctx, run, "goal-hybrid-int", repeatHistory, repeatCall, cfg, s1, SystemOneControlConfig{
			LoopGuardMode: "hybrid",
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, vInt.Action)
		require.NotNil(t, telInt)
		assert.Equal(t, "intercept", telInt.AppliedAction)

		setResp("none", 0.90, 0.05, 0.05)
		vAllow, telAllow, err := EvaluateLoopGuard(ctx, run, "goal-hybrid-none", repeatHistory, repeatCall, cfg, s1, SystemOneControlConfig{
			LoopGuardMode: "hybrid",
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vAllow.Action)
		require.NotNil(t, telAllow)
		assert.Equal(t, "none", telAllow.AppliedAction)
	})

	t.Run("warn fails safe when threshold is 0 and warns with explicit threshold", func(t *testing.T) {
		setResp("intercept", 0.15, 0.75, 0.10)
		vSafe, telSafe, err := EvaluateLoopGuard(ctx, run, "goal-warn-safe", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "warn",
			LoopGuardStallThreshold: 0,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vSafe.Action)
		require.NotNil(t, telSafe)
		assert.Equal(t, "none", telSafe.AppliedAction)

		vWarn, telWarn, err := EvaluateLoopGuard(ctx, run, "goal-warn-high", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "warn",
			LoopGuardStallThreshold: 0.50,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionWarn, vWarn.Action)
		assert.NotEmpty(t, vWarn.AdvisoryNotice)
		require.NotNil(t, telWarn)
		assert.Equal(t, "warn", telWarn.AppliedAction)

		setResp("none", 0.80, 0.15, 0.05)
		vOK, telOK, err := EvaluateLoopGuard(ctx, run, "goal-warn-low", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "warn",
			LoopGuardStallThreshold: 0.50,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vOK.Action)
		require.NotNil(t, telOK)
		assert.Equal(t, "none", telOK.AppliedAction)
	})

	t.Run("enforce fails safe at 0, intercepts at explicit 0.50, suppresses at 0.95, and disables on negative", func(t *testing.T) {
		setResp("intercept", 0.15, 0.75, 0.10)
		vSafe, telSafe, err := EvaluateLoopGuard(ctx, run, "goal-enforce-safe", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "enforce",
			LoopGuardStallThreshold: 0,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vSafe.Action)
		require.NotNil(t, telSafe)
		assert.Equal(t, "none", telSafe.AppliedAction)

		vEnf, telEnf, err := EvaluateLoopGuard(ctx, run, "goal-enforce-exp", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "enforce",
			LoopGuardStallThreshold: 0.50,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, vEnf.Action)
		require.NotNil(t, telEnf)
		assert.Equal(t, "intercept", telEnf.AppliedAction)

		vSup, telSup, err := EvaluateLoopGuard(ctx, run, "goal-enforce-ovr", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "enforce",
			LoopGuardStallThreshold: 0.95,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vSup.Action)
		require.NotNil(t, telSup)
		assert.Equal(t, "none", telSup.AppliedAction)

		before := calls.Load()
		vOff, telOff, err := EvaluateLoopGuard(ctx, run, "goal-enforce-neg", semanticHistory, candidateRead, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:           "enforce",
			LoopGuardStallThreshold: -1,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vOff.Action)
		assert.Nil(t, telOff)
		assert.Equal(t, before, calls.Load())
	})
}
