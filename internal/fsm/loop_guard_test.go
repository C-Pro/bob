package fsm

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"bob/internal/llm"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDetectLoop_ConsecutiveIdenticalCalls(t *testing.T) {
	cfg := DefaultLoopGuardConfig()

	callA := openai.ToolCall{
		ID:   "call_1",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "sandbox_exec",
			Arguments: `{"command": "ls -la"}`,
		},
	}

	history := []FSMStep{
		{
			ID:         "step_1",
			Iteration:  1,
			ToolName:   "sandbox_exec",
			ArgsJSON:   `{"command":"ls -la"}`,
			ResultJSON: "file1\nfile2",
			Status:     StepStatusCompleted,
		},
		{
			ID:         "step_2",
			Iteration:  2,
			ToolName:   "sandbox_exec",
			ArgsJSON:   `{"command":"ls -la"}`,
			ResultJSON: "file1\nfile2",
			Status:     StepStatusCompleted,
		},
	}

	// 1. Strike 1: 3rd identical call with unchanged output triggers Intercept
	verdict := DetectLoop(history, []openai.ToolCall{callA}, cfg)
	assert.Equal(t, LoopActionIntercept, verdict.Action)
	assert.Contains(t, verdict.Reason, "consecutive times")
	assert.Contains(t, verdict.NoticeByCall[0], LoopGuardNoticePrefix)

	// 2. Strike 2: If strike 1 already occurred, repeating it triggers ForceSynthesis
	historyWithStrike1 := append(history, FSMStep{
		ID:         "step_3",
		Iteration:  3,
		ToolName:   "sandbox_exec",
		ArgsJSON:   `{"command":"ls -la"}`,
		ResultJSON: FormatLoopGuardNotice("sandbox_exec", `{"command":"ls -la"}`),
		ErrorText:  LoopGuardBlockedErrorText,
		Status:     StepStatusCompleted,
	})

	verdict2 := DetectLoop(historyWithStrike1, []openai.ToolCall{callA}, cfg)
	assert.Equal(t, LoopActionForceSynthesis, verdict2.Action)
	assert.Contains(t, verdict2.Reason, "repeated after being blocked")
}

func TestDetectLoop_CyclicSequence(t *testing.T) {
	cfg := DefaultLoopGuardConfig()

	callA := openai.ToolCall{
		ID:   "call_a",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "sandbox_exec",
			Arguments: `{"command": "ls -la extracted_images"}`,
		},
	}
	callB := openai.ToolCall{
		ID:   "call_b",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "sandbox_exec",
			Arguments: `{"command": "ls -la dejavu_pkg"}`,
		},
	}
	callC := openai.ToolCall{
		ID:   "call_c",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "sandbox_exec",
			Arguments: `{"command": "python3 -c import reportlab"}`,
		},
	}

	// Cycle of length 3: [A, B, C] run twice in history
	history := []FSMStep{
		{ID: "s1", Iteration: 1, ToolName: "sandbox_exec", ArgsJSON: `{"command":"ls -la extracted_images"}`, ResultJSON: "img1", Status: StepStatusCompleted},
		{ID: "s2", Iteration: 2, ToolName: "sandbox_exec", ArgsJSON: `{"command":"ls -la dejavu_pkg"}`, ResultJSON: "font1", Status: StepStatusCompleted},
		{ID: "s3", Iteration: 3, ToolName: "sandbox_exec", ArgsJSON: `{"command":"python3 -c import reportlab"}`, ResultJSON: "5.1.0", Status: StepStatusCompleted},
		{ID: "s4", Iteration: 4, ToolName: "sandbox_exec", ArgsJSON: `{"command":"ls -la extracted_images"}`, ResultJSON: "img1", Status: StepStatusCompleted},
		{ID: "s5", Iteration: 5, ToolName: "sandbox_exec", ArgsJSON: `{"command":"ls -la dejavu_pkg"}`, ResultJSON: "font1", Status: StepStatusCompleted},
		{ID: "s6", Iteration: 6, ToolName: "sandbox_exec", ArgsJSON: `{"command":"python3 -c import reportlab"}`, ResultJSON: "5.1.0", Status: StepStatusCompleted},
	}

	// Strike 1: candidate call proposing next cycle block [A, B, C]
	verdict := DetectLoop(history, []openai.ToolCall{callA, callB, callC}, cfg)
	assert.Equal(t, LoopActionIntercept, verdict.Action)
	assert.Contains(t, verdict.Reason, "cyclic sequence of 3 tool calls repeated 2 times")
	assert.Contains(t, verdict.NoticeByCall[0], LoopGuardNoticePrefix)
	assert.Contains(t, verdict.NoticeByCall[1], LoopGuardNoticePrefix)
	assert.Contains(t, verdict.NoticeByCall[2], LoopGuardNoticePrefix)

	// Strike 2: Repeating after prior strike forces synthesis
	historyWithStrike := append(history, FSMStep{
		ID:         "s7",
		Iteration:  7,
		ToolName:   "sandbox_exec",
		ArgsJSON:   `{"command":"ls -la extracted_images"}`,
		ResultJSON: FormatLoopGuardNotice("sandbox_exec", `{"command":"ls -la extracted_images"}`),
		ErrorText:  LoopGuardBlockedErrorText,
		Status:     StepStatusCompleted,
	})

	verdictStrike2 := DetectLoop(historyWithStrike, []openai.ToolCall{callA, callB, callC}, cfg)
	assert.Equal(t, LoopActionForceSynthesis, verdictStrike2.Action)
}

func TestDetectLoop_NonLoopingOperationsAllowed(t *testing.T) {
	cfg := DefaultLoopGuardConfig()

	// Calling different commands
	history := []FSMStep{
		{ID: "s1", Iteration: 1, ToolName: "sandbox_exec", ArgsJSON: `{"command":"ls -la"}`, ResultJSON: "out", Status: StepStatusCompleted},
		{ID: "s2", Iteration: 2, ToolName: "sandbox_exec", ArgsJSON: `{"command":"python build.py"}`, ResultJSON: "ok", Status: StepStatusCompleted},
	}

	newCall := openai.ToolCall{
		ID:   "call_3",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "sandbox_exec",
			Arguments: `{"command": "python test.py"}`,
		},
	}

	verdict := DetectLoop(history, []openai.ToolCall{newCall}, cfg)
	assert.Equal(t, LoopActionNone, verdict.Action)
}

func TestDetectLoop_DisabledConfig(t *testing.T) {
	cfg := DefaultLoopGuardConfig()
	cfg.Enabled = false

	call := openai.ToolCall{
		ID:   "call_1",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "tool",
			Arguments: `{}`,
		},
	}
	history := []FSMStep{
		{ID: "s1", ToolName: "tool", ArgsJSON: `{}`},
		{ID: "s2", ToolName: "tool", ArgsJSON: `{}`},
		{ID: "s3", ToolName: "tool", ArgsJSON: `{}`},
	}

	verdict := DetectLoop(history, []openai.ToolCall{call}, cfg)
	assert.Equal(t, LoopActionNone, verdict.Action)
}

func TestToolLoopRunner_LoopGuardEndToEnd_InterceptThenForceSynthesis(t *testing.T) {
	db := setupTestDB(t)
	store := NewStore(db)
	ctx := context.Background()

	var llmCalls int
	var executedTools []string

	llm := &mockLLMClient{
		handler: func(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
			llmCalls++
			// If in synthesis state, tools are nil:
			if len(req.Tools) == 0 {
				return &openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{
						{
							Message: openai.ChatCompletionMessage{
								Role:    openai.ChatMessageRoleAssistant,
								Content: "Final synthesized answer after loop detection.",
							},
						},
					},
				}, nil
			}

			// Propose the exact same tool call every iteration
			return &openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   fmt.Sprintf("call_%d", llmCalls),
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "test_cmd",
										Arguments: `{"arg":"same"}`,
									},
								},
							},
						},
					},
				},
			}, nil
		},
	}

	invoker := ToolInvokerFunc(func(ctx context.Context, name, argsJSON string) (string, error) {
		executedTools = append(executedTools, fmt.Sprintf("%s:%s", name, argsJSON))
		return "tool output unchanged", nil
	})

	runner := NewToolLoopRunner(llm, NewStepExecutor(invoker), "test-model")
	runner.SetCompactionConfig(CompactionConfig{Enabled: false})
	runner.SetLoopGuardConfig(LoopGuardConfig{
		Enabled:             true,
		MaxConsecutiveCalls: 3,
		MaxCycleRepetitions: 2,
		MaxCycleLength:      3,
	})

	ctxJSON, err := EncodeMessages([]openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleUser, Content: "Do something"},
	})
	require.NoError(t, err)

	run := &FSMRun{
		ID:            "run_loop_guard_e2e",
		ChatID:        "chat_lg",
		UserID:        "user_lg",
		FSMType:       FSMTypeToolLoop,
		Status:        RunStatusPending,
		CurrentState:  StateInit,
		MaxIterations: 20, // would run 20 times if not guarded
		ContextJSON:   ctxJSON,
	}
	require.NoError(t, store.CreateRun(ctx, run))

	tools := []openai.Tool{
		{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "test_cmd"}},
	}
	toolset := NewLegacyToolset(tools, invoker)

	err = runner.Execute(ctx, run, store, toolset, "test-model")
	require.NoError(t, err)

	// Verify run reached StateCompleted
	assert.Equal(t, StateCompleted, run.CurrentState)
	assert.Equal(t, RunStatusCompleted, run.Status)
	assert.Equal(t, "Final synthesized answer after loop detection.", run.ResultJSON)

	// The run stopped well before MaxIterations=20!
	assert.True(t, run.Iteration < 6, "run should have halted early due to loop guard, got iteration %d", run.Iteration)

	// Tool should only have been actually executed 2 times (strike 1 intercepted the 3rd, strike 2 forced synthesis on 4th)
	assert.Equal(t, 2, len(executedTools), "tool should not be invoked after strike 1 intercept")

	// Verify that history contains the intercepted step with LoopGuardNoticePrefix
	steps, err := store.ListStepsByRun(ctx, run.ID)
	require.NoError(t, err)

	var hasBlockedStep bool
	for _, s := range steps {
		if s.ErrorText == LoopGuardBlockedErrorText {
			hasBlockedStep = true
			assert.Equal(t, StepStatusSkipped, s.Status)
			assert.Nil(t, s.StartedAt)
			assert.True(t, isBlockedLoopStep(s))
			assert.Contains(t, s.ResultJSON, `"loop_guard_blocked":true`)
			res, _ := DecodeStoredToolResult(s.ResultJSON)
			assert.Contains(t, res.Content, LoopGuardNoticePrefix)
		}
	}
	assert.True(t, hasBlockedStep, "store must contain at least one step intercepted by loop guard")
}

func TestToolLoopRunner_LoopGuardRecoversIfModelBreaksLoop(t *testing.T) {
	db := setupTestDB(t)
	store := NewStore(db)
	ctx := context.Background()

	var llmCalls int
	var executedTools []string

	llm := &mockLLMClient{
		handler: func(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
			llmCalls++
			// Iterations 1, 2, 3 call same command
			// Iteration 4 sees the LoopGuardNoticePrefix in context, breaks out and calls action_cmd!
			// Iteration 5 finishes with final message
			if llmCalls <= 3 {
				return &openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{
						{
							Message: openai.ChatCompletionMessage{
								Role: openai.ChatMessageRoleAssistant,
								ToolCalls: []openai.ToolCall{
									{
										ID:   fmt.Sprintf("call_%d", llmCalls),
										Type: openai.ToolTypeFunction,
										Function: openai.FunctionCall{
											Name:      "inspect_cmd",
											Arguments: `{"cmd":"ls"}`,
										},
									},
								},
							},
						},
					},
				}, nil
			}

			if llmCalls == 4 {
				// Verify the LLM context actually received the loop guard notice!
				hasNoticeInPrompt := false
				for _, m := range req.Messages {
					if strings.Contains(m.Content, LoopGuardNoticePrefix) {
						hasNoticeInPrompt = true
						break
					}
				}
				assert.True(t, hasNoticeInPrompt, "model prompt should receive loop guard notice")

				return &openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{
						{
							Message: openai.ChatCompletionMessage{
								Role: openai.ChatMessageRoleAssistant,
								ToolCalls: []openai.ToolCall{
									{
										ID:   "call_breakout",
										Type: openai.ToolTypeFunction,
										Function: openai.FunctionCall{
											Name:      "action_cmd",
											Arguments: `{"action":"write_file"}`,
										},
									},
								},
							},
						},
					},
				}, nil
			}

			// Iteration 5: Complete
			return &openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role:    openai.ChatMessageRoleAssistant,
							Content: "Task completed successfully after taking action.",
						},
					},
				},
			}, nil
		},
	}

	invoker := ToolInvokerFunc(func(ctx context.Context, name, argsJSON string) (string, error) {
		executedTools = append(executedTools, name)
		return "ok", nil
	})

	runner := NewToolLoopRunner(llm, NewStepExecutor(invoker), "test-model")
	runner.SetCompactionConfig(CompactionConfig{Enabled: false})
	runner.SetLoopGuardConfig(LoopGuardConfig{
		Enabled:             true,
		MaxConsecutiveCalls: 3,
		MaxCycleRepetitions: 2,
		MaxCycleLength:      3,
	})

	ctxJSON, err := EncodeMessages([]openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleUser, Content: "Build the report"},
	})
	require.NoError(t, err)

	run := &FSMRun{
		ID:            "run_loop_recover",
		ChatID:        "chat_recover",
		UserID:        "user_recover",
		FSMType:       FSMTypeToolLoop,
		Status:        RunStatusPending,
		CurrentState:  StateInit,
		MaxIterations: 10,
		ContextJSON:   ctxJSON,
	}
	require.NoError(t, store.CreateRun(ctx, run))

	tools := []openai.Tool{
		{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "inspect_cmd"}},
		{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "action_cmd"}},
	}
	toolset := NewLegacyToolset(tools, invoker)

	err = runner.Execute(ctx, run, store, toolset, "test-model")
	require.NoError(t, err)

	assert.Equal(t, StateCompleted, run.CurrentState)
	assert.Equal(t, "Task completed successfully after taking action.", run.ResultJSON)

	// action_cmd should have run!
	assert.Contains(t, executedTools, "action_cmd")
}

func TestDetectLoop_IgnoresDurationAndExecuteDescription(t *testing.T) {
	cfg := DefaultLoopGuardConfig()

	history := []FSMStep{
		{
			ID:         "s1",
			Iteration:  1,
			ToolName:   "execute",
			ArgsJSON:   `{"command":"git status","description":"Check git status"}`,
			ResultJSON: "Exit Code: 0\nDuration: 12ms\nStdout:\nnothing to commit",
			Status:     StepStatusCompleted,
		},
		{
			ID:         "s2",
			Iteration:  2,
			ToolName:   "execute",
			ArgsJSON:   `{"command":"git status","description":"Re-check git status"}`,
			ResultJSON: "Exit Code: 0\nDuration: 45ms\nStdout:\nnothing to commit",
			Status:     StepStatusCompleted,
		},
	}

	candidate := openai.ToolCall{
		ID:   "call_3",
		Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{
			Name:      "execute",
			Arguments: `{"command":"git status","description":"Verify clean repo"}`,
		},
	}

	verdict := DetectLoop(history, []openai.ToolCall{candidate}, cfg)
	assert.Equal(t, LoopActionIntercept, verdict.Action)
	assert.Contains(t, verdict.Reason, "consecutive times")
	assert.Contains(t, verdict.NoticeByCall[0], LoopGuardNoticePrefix)

	// Changing Duration inside Stdout (benchmark output) must NOT be treated as unchanged.
	stdoutChangingHistory := []FSMStep{
		{
			ID: "b1", Iteration: 1, ToolName: "execute",
			ArgsJSON:   `{"command":"python3 bench.py","description":"run 1"}`,
			ResultJSON: "Exit Code: 0\nDuration: 100ms\nStdout:\nDuration: 12ms",
			Status:     StepStatusCompleted,
		},
		{
			ID: "b2", Iteration: 2, ToolName: "execute",
			ArgsJSON:   `{"command":"python3 bench.py","description":"run 2"}`,
			ResultJSON: "Exit Code: 0\nDuration: 105ms\nStdout:\nDuration: 45ms",
			Status:     StepStatusCompleted,
		},
	}
	benchCand := openai.ToolCall{
		ID: "call_b3", Type: openai.ToolTypeFunction,
		Function: openai.FunctionCall{Name: "execute", Arguments: `{"command":"python3 bench.py","description":"run 3"}`},
	}
	assert.Equal(t, LoopActionNone, DetectLoop(stdoutChangingHistory, []openai.ToolCall{benchCand}, cfg).Action)

	// Non-execute tools (e.g. read_file) must preserve lines starting with "Duration:".
	readHistory := []FSMStep{
		{ID: "r1", Iteration: 1, ToolName: "read_file", ArgsJSON: `{"path":"report.txt"}`, ResultJSON: "Duration: 12ms", Status: StepStatusCompleted},
		{ID: "r2", Iteration: 2, ToolName: "read_file", ArgsJSON: `{"path":"report.txt"}`, ResultJSON: "Duration: 45ms", Status: StepStatusCompleted},
	}
	readCand := openai.ToolCall{ID: "call_r3", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "read_file", Arguments: `{"path":"report.txt"}`}}
	assert.Equal(t, LoopActionNone, DetectLoop(readHistory, []openai.ToolCall{readCand}, cfg).Action)
}

func TestLoopTargetKeys_DoesNotCollideGenericCommandStems(t *testing.T) {
	cdGitKeys := loopTargetKeys("execute", `{"command":"cd /workspace && git diff","description":"a"}`)
	cdPytestKeys := loopTargetKeys("execute", `{"command":"cd /workspace && pytest tests/a.py","description":"b"}`)
	for _, k := range cdGitKeys {
		assert.NotContains(t, cdPytestKeys, k, "unexpected shared target key: %s", k)
	}

	// Distinct repo dirs with identical commands must NOT share any target key.
	repoA := loopTargetKeys("execute", `{"command":"cd /repo-a && cat README"}`)
	repoB := loopTargetKeys("execute", `{"command":"cd /repo-b && cat README"}`)
	for _, k := range repoA {
		assert.NotContains(t, repoB, k, "distinct repo cd targets collided: %s", k)
	}

	// Absolute paths and env wrappers over generic commands must not emit generic stems.
	for _, cmd := range []string{
		`{"command":"/usr/bin/grep -n foo a.py"}`,
		`{"command":"env FOO=1 grep -n foo a.py"}`,
		`{"command":"cd -- /workspace && grep -n foo a.py"}`,
	} {
		for _, k := range loopTargetKeys("execute", cmd) {
			assert.False(t, strings.Contains(k, "|command_stem:"), "generic command %s emitted stem key %s", cmd, k)
		}
	}

	grepFooKeys := loopTargetKeys("execute", `{"command":"grep -n foo a.py"}`)
	grepBarKeys := loopTargetKeys("execute", `{"command":"grep -n bar b.py"}`)
	for _, k := range grepFooKeys {
		assert.NotContains(t, grepBarKeys, k, "unexpected shared grep key: %s", k)
	}

	custom1 := loopTargetKeys("execute", `{"command":"custom_tool --flag a --x 1"}`)
	assert.Contains(t, custom1, "execute|command_stem:custom_tool --flag")
}

func TestEvaluateLoopGuard_SemanticScopingAndWebAdvisory(t *testing.T) {
	ctx := context.Background()
	cfg := DefaultLoopGuardConfig()
	run := &FSMRun{ID: "run_scope", Iteration: 5}
	profile := "bob-s1-0.8b/loop_guard/cal_v3_jev114_4k"
	riskThr := 0.66
	highStall := func(pNone float64) *llm.DecisionResultEntry {
		thr := riskThr
		return &llm.DecisionResultEntry{
			ID:              "loop_guard",
			Choice:          "intercept",
			ChoiceBasis:     "calibrated_argmax",
			ProbabilityKind: "calibrated_temperature",
			Scores: []llm.DecisionScoreEntry{
				{ID: "none", Logit: 0, Probability: pNone},
				{ID: "intercept", Logit: 0.8, Probability: 1.0 - pNone},
				{ID: "force_synthesis", Logit: -1.0, Probability: 0},
			},
			Calibration: llm.DecisionCalibrationMeta{
				Profile:           &profile,
				Applied:           true,
				RiskThreshold5Pct: &thr,
			},
		}
	}
	stallClient := func() *mockSystemOneDecisionClient {
		return &mockSystemOneDecisionClient{
			model: "m_scope",
			loopGuardFn: func(ctx context.Context, state string, images []string) (*llm.DecisionResultEntry, *llm.DecisionResponse, error) {
				return highStall(0.10), &llm.DecisionResponse{}, nil
			},
		}
	}

	t.Run("cross-tool identical repeated observations do not trigger unrelated web_search or read_file", func(t *testing.T) {
		hist := []FSMStep{
			{ID: "s1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"grep foo a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nno results"},
			{ID: "s2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"grep bar a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nno results"},
			{ID: "s3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
		}
		s1 := stallClient()
		for _, tc := range []openai.ToolCall{
			{ID: "ws", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"query":"fresh topic"}`}},
			{ID: "rf", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "read_file", Arguments: `{"path":"README.md"}`}},
		} {
			v, tel, err := EvaluateLoopGuard(ctx, run, "research", hist, []openai.ToolCall{tc}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
			require.NoError(t, err)
			assert.Equal(t, LoopActionNone, v.Action, "must not block %s", tc.Function.Name)
			assert.Nil(t, tel)
		}
		assert.Equal(t, int32(0), s1.lgCalls.Load())
	})

	t.Run("unrelated fresh call within same tool is not implicated by repeated observations", func(t *testing.T) {
		wsHist := []FSMStep{
			{ID: "w1", Iteration: 1, ToolName: "web_search", ArgsJSON: `{"query":"query alpha"}`, Status: StepStatusCompleted, ResultJSON: "no results"},
			{ID: "w2", Iteration: 2, ToolName: "web_search", ArgsJSON: `{"query":"query beta"}`, Status: StepStatusCompleted, ResultJSON: "no results"},
			{ID: "w3", Iteration: 3, ToolName: "web_fetch", ArgsJSON: `{"url":"https://example.com/a"}`, Status: StepStatusCompleted, ResultJSON: "summary"},
		}
		s1 := stallClient()
		vWS, telWS, err := EvaluateLoopGuard(ctx, run, "research", wsHist, []openai.ToolCall{
			{ID: "ws_fresh", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"query":"query gamma"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vWS.Action)
		assert.Nil(t, telWS)

		shHist := []FSMStep{
			{ID: "c1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"grep foo a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n"},
			{ID: "c2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"grep bar a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n"},
			{ID: "c3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\ncontent"},
		}
		vFreshSh, telFreshSh, err := EvaluateLoopGuard(ctx, run, "debug", shHist, []openai.ToolCall{
			{ID: "sh_fresh", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"grep baz b.py"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vFreshSh.Action)
		assert.Nil(t, telFreshSh)
		assert.Equal(t, int32(0), s1.lgCalls.Load())

		// Same target file (a.py) IS implicated by repeated_observation on a.py.
		vSameTarget, telSameTarget, err := EvaluateLoopGuard(ctx, run, "debug", shHist, []openai.ToolCall{
			{ID: "sh_same", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"grep baz a.py"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, vSameTarget.Action)
		assert.Contains(t, vSameTarget.NoticeByCall, 0)
		require.NotNil(t, telSameTarget)
		assert.Equal(t, "repeated_observation", telSameTarget.ProbeTrigger)
	})

	t.Run("mixed batch intercepts only implicated shell call and leaves unrelated web_search untouched", func(t *testing.T) {
		shHist := []FSMStep{
			{ID: "c1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"grep foo a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n"},
			{ID: "c2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"grep bar a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n"},
			{ID: "c3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nbody"},
		}
		s1 := stallClient()
		batch := []openai.ToolCall{
			{ID: "sh_same", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"grep baz a.py"}`}},
			{ID: "ws_unrel", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"query":"unrelated docs"}`}},
		}
		v, tel, err := EvaluateLoopGuard(ctx, run, "debug", shHist, batch, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, v.Action)
		assert.Contains(t, v.NoticeByCall, 0)
		assert.NotContains(t, v.NoticeByCall, 1)
		require.NotNil(t, tel)
		assert.Equal(t, "intercept", tel.AppliedAction)
	})

	t.Run("genuine web_search repeat emits advisory warn under enforce while forced probe cannot block web_search", func(t *testing.T) {
		wsHist := []FSMStep{
			{ID: "w1", Iteration: 1, ToolName: "web_search", ArgsJSON: `{"query":"django 123"}`, Status: StepStatusCompleted, ResultJSON: "hit 1"},
			{ID: "w2", Iteration: 2, ToolName: "web_fetch", ArgsJSON: `{"url":"https://docs.example.com/1"}`, Status: StepStatusCompleted, ResultJSON: "doc 1"},
			{ID: "w3", Iteration: 3, ToolName: "web_fetch", ArgsJSON: `{"url":"https://docs.example.com/2"}`, Status: StepStatusCompleted, ResultJSON: "doc 2"},
		}
		s1 := stallClient()
		repeatCall := []openai.ToolCall{
			{ID: "ws_rep", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"query":"django 123"}`}},
		}
		v, tel, err := EvaluateLoopGuard(ctx, run, "research", wsHist, repeatCall, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionWarn, v.Action)
		assert.Empty(t, v.NoticeByCall)
		assert.True(t, strings.HasPrefix(v.AdvisoryNotice, LoopGuardAdvisoryPrefix))
		require.NotNil(t, tel)
		assert.Equal(t, "warn", tel.AppliedAction)
		assert.Equal(t, "target_revisit", tel.ProbeTrigger)

		// LoopGuardProbeAlways must not bypass web_search exemption in enforce mode.
		vForced, telForced, err := EvaluateLoopGuard(ctx, run, "research", wsHist, repeatCall, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:        "enforce",
			LoopGuardProbeAlways: true,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionWarn, vForced.Action)
		assert.Empty(t, vForced.NoticeByCall)
		require.NotNil(t, telForced)
		assert.Equal(t, "forced", telForced.ProbeTrigger)

		// Deterministic 3x identical web_search still intercepts via DetectLoop.
		exactHist := []FSMStep{
			{ID: "e1", Iteration: 1, ToolName: "web_search", ArgsJSON: `{"query":"django 123"}`, Status: StepStatusCompleted, ResultJSON: "same"},
			{ID: "e2", Iteration: 2, ToolName: "web_search", ArgsJSON: `{"query":"django 123"}`, Status: StepStatusCompleted, ResultJSON: "same"},
		}
		detVerdict := DetectLoop(exactHist, repeatCall, cfg)
		assert.Equal(t, LoopActionIntercept, detVerdict.Action)
		assert.Contains(t, detVerdict.NoticeByCall, 0)
	})

	t.Run("trailing failures scoped by tool family and reset on mutation or success", func(t *testing.T) {
		wsFailHist := []FSMStep{
			{ID: "f1", Iteration: 1, ToolName: "web_fetch", ArgsJSON: `{"url":"https://a.example"}`, Status: StepStatusFailed, ErrorText: "timeout"},
			{ID: "f2", Iteration: 2, ToolName: "web_fetch", ArgsJSON: `{"url":"https://b.example"}`, Status: StepStatusFailed, ErrorText: "timeout"},
			{ID: "f3", Iteration: 3, ToolName: "web_fetch", ArgsJSON: `{"url":"https://c.example"}`, Status: StepStatusFailed, ErrorText: "timeout"},
		}
		s1 := stallClient()
		// Different tool family (read_file) must not trigger recent_failure from web_fetch failures.
		vOther, telOther, err := EvaluateLoopGuard(ctx, run, "research", wsFailHist, []openai.ToolCall{
			{ID: "rf", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "read_file", Arguments: `{"path":"notes.md"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vOther.Action)
		assert.Nil(t, telOther)
		assert.Equal(t, int32(0), s1.lgCalls.Load())

		// Mutation resets the ledger completely.
		afterEdit := append(append([]FSMStep(nil), wsFailHist...), FSMStep{
			ID: "e1", Iteration: 4, ToolName: "write_file", ArgsJSON: `{"path":"notes.md","content":"ok"}`, Status: StepStatusCompleted,
		})
		vEdit, telEdit, err := EvaluateLoopGuard(ctx, run, "research", afterEdit, []openai.ToolCall{
			{ID: "wf", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_fetch", Arguments: `{"url":"https://d.example"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionNone, vEdit.Action)
		assert.Nil(t, telEdit)
	})

	t.Run("same-family failures warn on unrelated shell candidate and block only overlapping target in mixed batch", func(t *testing.T) {
		failHist := []FSMStep{
			{ID: "sf1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"grep foo a.py"}`, Status: StepStatusFailed, ErrorText: "exit 1"},
			{ID: "sf2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"grep bar a.py"}`, Status: StepStatusFailed, ErrorText: "exit 1"},
			{ID: "sf3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"grep baz a.py"}`, Status: StepStatusFailed, ErrorText: "exit 1"},
		}
		s1 := stallClient()

		vUnrel, telUnrel, err := EvaluateLoopGuard(ctx, run, "debug", failHist, []openai.ToolCall{
			{ID: "sh_unrel", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cat unrelated.txt"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionWarn, vUnrel.Action)
		assert.Empty(t, vUnrel.NoticeByCall)
		require.NotNil(t, telUnrel)
		assert.Equal(t, "warn", telUnrel.AppliedAction)
		assert.Equal(t, "recent_failure", telUnrel.ProbeTrigger)

		vMix, telMix, err := EvaluateLoopGuard(ctx, run, "debug", failHist, []openai.ToolCall{
			{ID: "sh_imp", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"grep qux a.py"}`}},
			{ID: "sh_unrel", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cat unrelated.txt"}`}},
		}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, vMix.Action)
		assert.Contains(t, vMix.NoticeByCall, 0)
		assert.NotContains(t, vMix.NoticeByCall, 1)
		require.NotNil(t, telMix)
		assert.Equal(t, "intercept", telMix.AppliedAction)
	})

	t.Run("shell operation keys avoid regex, git -C, cd, and case-sensitivity collisions", func(t *testing.T) {
		s1 := stallClient()
		cases := []struct {
			name string
			hist []FSMStep
			cand openai.ToolCall
		}{
			{
				name: "grep regex with dot not treated as file target",
				hist: []FSMStep{
					{ID: "g1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"grep 'foo.bar' a.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n"},
					{ID: "g2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"grep 'foo.bar' b.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n"},
					{ID: "g3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "gc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"grep 'foo.bar' c.py"}`}},
			},
			{
				name: "git -C repoA status does not collide with repoB",
				hist: []FSMStep{
					{ID: "gc1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"git -C repoA status"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nclean"},
					{ID: "gc2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"git -C repoA status"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nclean"},
					{ID: "gc3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "gcc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"git -C repoB status"}`}},
			},
			{
				name: "cd repoA && cat config.json does not collide with repoB",
				hist: []FSMStep{
					{ID: "cd1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"cd repoA && cat config.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n{}"},
					{ID: "cd2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"cd repoA && cat config.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n{}"},
					{ID: "cd3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "cdc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cd repoB && cat config.json"}`}},
			},
			{
				name: "case-sensitive paths A.py and a.py do not collide",
				hist: []FSMStep{
					{ID: "cs1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"cat A.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nsame"},
					{ID: "cs2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"cat A.py"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nsame"},
					{ID: "cs3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "csc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cat a.py"}`}},
			},
			{
				name: "stat --format=%s a.txt does not collide via command_stem with b.txt",
				hist: []FSMStep{
					{ID: "st1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"stat --format=%s a.txt"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n42"},
					{ID: "st2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"stat --format=%s a.txt"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n42"},
					{ID: "st3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "stc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"stat --format=%s b.txt"}`}},
			},
			{
				name: "git --git-dir=repoA/.git status does not collide with repoB",
				hist: []FSMStep{
					{ID: "gd1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"git --git-dir=repoA/.git status"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nclean"},
					{ID: "gd2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"git --git-dir=repoA/.git status"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nclean"},
					{ID: "gd3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "gdc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"git --git-dir=repoB/.git status"}`}},
			},
			{
				name: "env GIT_DIR override does not collide across repos",
				hist: []FSMStep{
					{ID: "ge1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"GIT_DIR=repoA/.git git status"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nclean"},
					{ID: "ge2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"GIT_DIR=repoA/.git git status"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nclean"},
					{ID: "ge3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "gec", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"GIT_DIR=repoB/.git git status"}`}},
			},
			{
				name: "quoted whitespace in filenames is preserved",
				hist: []FSMStep{
					{ID: "ws1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"cat \"a  b\""}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nsame"},
					{ID: "ws2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"cat \"a  b\""}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nsame"},
					{ID: "ws3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "wsc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cat \"a b\""}`}},
			},
			{
				name: "bare cd ($HOME) and cd - ($OLDPWD) do not collide with current dir",
				hist: []FSMStep{
					{ID: "bcd1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"cd && cat config.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n{}"},
					{ID: "bcd2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"cd && cat config.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n{}"},
					{ID: "bcd3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "bcdc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cat config.json"}`}},
			},
			{
				name: "cd - ($OLDPWD) does not collide with current dir",
				hist: []FSMStep{
					{ID: "cdm1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"cd - && cat config.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n{}"},
					{ID: "cdm2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"cd - && cat config.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n{}"},
					{ID: "cdm3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "cdmc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"cat config.json"}`}},
			},
			{
				name: "jq filter is not treated as a file operand",
				hist: []FSMStep{
					{ID: "jq1", Iteration: 1, ToolName: "run_command", ArgsJSON: `{"command":"jq '.items' a.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n[]"},
					{ID: "jq2", Iteration: 2, ToolName: "run_command", ArgsJSON: `{"command":"jq '.items' b.json"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\n[]"},
					{ID: "jq3", Iteration: 3, ToolName: "run_command", ArgsJSON: `{"command":"cat README.md"}`, Status: StepStatusCompleted, ResultJSON: "Exit Code: 0\nok"},
				},
				cand: openai.ToolCall{ID: "jqc", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "run_command", Arguments: `{"command":"jq '.items' c.json"}`}},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				v, tel, err := EvaluateLoopGuard(ctx, run, "debug", tc.hist, []openai.ToolCall{tc.cand}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
				require.NoError(t, err)
				assert.Equal(t, LoopActionNone, v.Action)
				assert.Nil(t, tel)
			})
		}
		assert.Equal(t, int32(0), s1.lgCalls.Load())
	})

	t.Run("web_fetch advisory warn and forced probe exemption under enforce", func(t *testing.T) {
		wfHist := []FSMStep{
			{ID: "wf1", Iteration: 1, ToolName: "web_fetch", ArgsJSON: `{"url":"https://docs.example.com/page"}`, Status: StepStatusCompleted, ResultJSON: "page body"},
			{ID: "wf2", Iteration: 2, ToolName: "web_search", ArgsJSON: `{"query":"other query"}`, Status: StepStatusCompleted, ResultJSON: "results"},
			{ID: "wf3", Iteration: 3, ToolName: "web_search", ArgsJSON: `{"query":"another query"}`, Status: StepStatusCompleted, ResultJSON: "results 2"},
		}
		s1 := stallClient()
		wfCall := []openai.ToolCall{
			{ID: "wf_rep", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_fetch", Arguments: `{"url":"https://docs.example.com/page"}`}},
		}
		v, tel, err := EvaluateLoopGuard(ctx, run, "research", wfHist, wfCall, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"})
		require.NoError(t, err)
		assert.Equal(t, LoopActionWarn, v.Action)
		assert.Empty(t, v.NoticeByCall)
		require.NotNil(t, tel)
		assert.Equal(t, "warn", tel.AppliedAction)
		assert.Equal(t, "target_revisit", tel.ProbeTrigger)

		vForced, telForced, err := EvaluateLoopGuard(ctx, run, "research", wfHist, wfCall, cfg, s1, SystemOneControlConfig{
			LoopGuardMode:        "enforce",
			LoopGuardProbeAlways: true,
		})
		require.NoError(t, err)
		assert.Equal(t, LoopActionWarn, vForced.Action)
		assert.Empty(t, vForced.NoticeByCall)
		require.NotNil(t, telForced)
		assert.Equal(t, "forced", telForced.ProbeTrigger)
	})

	t.Run("deterministic exact-repeat web calls still intercept via EvaluateLoopGuardWithBinding including mixed batch", func(t *testing.T) {
		exactHist := []FSMStep{
			{ID: "dw1", Iteration: 1, ToolName: "web_search", ArgsJSON: `{"query":"django 123"}`, Status: StepStatusCompleted, ResultJSON: "same"},
			{ID: "dw2", Iteration: 2, ToolName: "web_search", ArgsJSON: `{"query":"django 123"}`, Status: StepStatusCompleted, ResultJSON: "same"},
		}
		s1 := stallClient()
		repCall := openai.ToolCall{ID: "ws_exact", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_search", Arguments: `{"query":"django 123"}`}}
		freshFetch := openai.ToolCall{ID: "wf_fresh", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "web_fetch", Arguments: `{"url":"https://fresh.example.com"}`}}

		vSolo, telSolo, err := EvaluateLoopGuardWithBinding(ctx, run, "research", exactHist, []openai.ToolCall{repCall}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"}, nil)
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, vSolo.Action)
		assert.Contains(t, vSolo.NoticeByCall, 0)
		require.NotNil(t, telSolo)
		assert.Equal(t, "executed_stall", telSolo.ProbeTrigger)

		vMix, telMix, err := EvaluateLoopGuardWithBinding(ctx, run, "research", exactHist, []openai.ToolCall{repCall, freshFetch}, cfg, s1, SystemOneControlConfig{LoopGuardMode: "enforce"}, nil)
		require.NoError(t, err)
		assert.Equal(t, LoopActionIntercept, vMix.Action)
		assert.Contains(t, vMix.NoticeByCall, 0)
		assert.NotContains(t, vMix.NoticeByCall, 1)
		require.NotNil(t, telMix)
		assert.Equal(t, "intercept", telMix.AppliedAction)
	})
}
