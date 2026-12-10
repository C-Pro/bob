package fsm

import (
	"context"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	"bob/internal/agentapi"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPromotedContext_SkillSurvivesCompactionAndDedupsTail(t *testing.T) {
	baseMsgs := []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleSystem, Content: "Static system prompt."},
		{Role: openai.ChatMessageRoleUser, Content: "Solve the task"},
		{
			Role: openai.ChatMessageRoleAssistant,
			ToolCalls: []openai.ToolCall{{
				ID:       "call_skill_1",
				Type:     openai.ToolTypeFunction,
				Function: openai.FunctionCall{Name: "load_skill", Arguments: `{"skill_id":"skill_repo"}`},
			}},
		},
		{
			Role:       openai.ChatMessageRoleTool,
			ToolCallID: "call_skill_1",
			Content:    `{"item_id":"skill_repo","version_id":"skill_repo@5","name":"repo_issue_fix_and_verify","description":"Fix repo issues cleanly.","instructions_markdown":"Never run pip install online.","content_bytes":60}`,
		},
		{
			Role: openai.ChatMessageRoleAssistant,
			ToolCalls: []openai.ToolCall{{
				ID:       "call_exec_2",
				Type:     openai.ToolTypeFunction,
				Function: openai.FunctionCall{Name: "execute", Arguments: `{"command":"git status"}`},
			}},
		},
		{
			Role:       openai.ChatMessageRoleTool,
			ToolCallID: "call_exec_2",
			Content:    "clean",
		},
	}

	skillResJSON, err := EncodeStoredToolResult(agentapi.ToolResult{
		Content: `{"item_id":"skill_repo","version_id":"skill_repo@5","name":"repo_issue_fix_and_verify","description":"Fix repo issues cleanly.","instructions_markdown":"Never run pip install online.","content_bytes":60}`,
	})
	require.NoError(t, err)
	execResJSON, err := EncodeStoredToolResult(agentapi.ToolResult{Content: "clean"})
	require.NoError(t, err)

	steps := []FSMStep{
		{
			ID:         "s1",
			Iteration:  1,
			StepIndex:  0,
			ToolName:   "load_skill",
			ToolCallID: "call_skill_1",
			ResultJSON: string(skillResJSON),
			Status:     StepStatusCompleted,
		},
		{
			ID:         "s2",
			Iteration:  2,
			StepIndex:  0,
			ToolName:   "execute",
			ToolCallID: "call_exec_2",
			ResultJSON: string(execResJSON),
			Status:     StepStatusCompleted,
		},
	}

	promoted := collectPromotedContextEntries(nil, steps)
	require.Len(t, promoted, 1)
	assert.Equal(t, "skill:skill_repo", promoted[0].Key)
	assert.Equal(t, "skill", promoted[0].Kind)

	// Before compaction: promoted prefix sits directly after static system prompt,
	// and the tail load_skill tool output is replaced with the compact pointer stub.
	uncompacted := reconstructChatMessagesWithPromoted(baseMsgs, steps, nil, promoted)
	require.GreaterOrEqual(t, len(uncompacted), 7)
	assert.Equal(t, openai.ChatMessageRoleSystem, uncompacted[0].Role)
	assert.Equal(t, "Static system prompt.", uncompacted[0].Content)
	assert.Equal(t, openai.ChatMessageRoleUser, uncompacted[1].Role)
	assert.Contains(t, uncompacted[1].Content, promotedContextHeader)
	assert.Contains(t, uncompacted[1].Content, "Never run pip install online.")
	assert.Equal(t, openai.ChatMessageRoleUser, uncompacted[2].Role)
	assert.Equal(t, openai.ChatMessageRoleTool, uncompacted[4].Role)
	assert.NotContains(t, uncompacted[4].Content, "Never run pip install online.")
	assert.Contains(t, uncompacted[4].Content, "pinned verbatim")

	// After compaction evicts iteration 1: promoted skill stays verbatim after system prompt!
	compacted := reconstructChatMessagesWithPromoted(baseMsgs, steps, &CompactedTaskState{
		Version:           1,
		CompactedUpToIter: 1,
		OriginalObjective: "Solve the task",
	}, promoted)
	require.GreaterOrEqual(t, len(compacted), 6)
	assert.Equal(t, openai.ChatMessageRoleUser, compacted[1].Role)
	assert.Contains(t, compacted[1].Content, "Never run pip install online.")
	assert.Equal(t, openai.ChatMessageRoleUser, compacted[2].Role)
	assert.Equal(t, openai.ChatMessageRoleSystem, compacted[3].Role)
	assert.Contains(t, compacted[3].Content, "[Compacted Task State v1 | Iterations 1..1]")
}

func TestPromotedContext_DynamicToolsPromotedAcrossCompaction(t *testing.T) {
	ctx := context.Background()
	db := setupTestDB(t)
	store := NewStore(db)

	var exposeMemory int32
	executeTool := openai.Tool{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "execute"}}
	discoverMemTool := openai.Tool{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "discover_memories"}}
	loadMemTool := openai.Tool{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "load_memory"}}

	provider := ToolDefinitionProviderFunc(func(_ context.Context, _ string, _ bool) []openai.Tool {
		if atomic.LoadInt32(&exposeMemory) == 1 {
			return []openai.Tool{executeTool, discoverMemTool, loadMemTool}
		}
		return []openai.Tool{executeTool}
	})
	invoker := ToolInvokerFunc(func(_ context.Context, name string, _ string) (string, error) {
		if name == "execute" {
			atomic.StoreInt32(&exposeMemory, 1)
			return "ok", nil
		}
		return `{"memories":[]}`, nil
	})

	var turn int32
	var capturedTurn2Msgs []openai.ChatCompletionMessage
	llmClient := &mockLLMClient{
		handler: func(_ context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
			tNum := atomic.AddInt32(&turn, 1)
			switch tNum {
			case 1:
				// Initial turn should NOT inject a spurious new-tool notice.
				for _, m := range req.Messages {
					assert.NotContains(t, m.Content, promotedContextHeader)
				}
				return &openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{{
								ID:       "c1",
								Type:     openai.ToolTypeFunction,
								Function: openai.FunctionCall{Name: "execute", Arguments: "{}"},
							}},
						},
					}},
				}, nil
			case 2:
				capturedTurn2Msgs = append([]openai.ChatCompletionMessage(nil), req.Messages...)
				return &openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{{
						Message: openai.ChatCompletionMessage{
							Role:    openai.ChatMessageRoleAssistant,
							Content: "done",
						},
					}},
				}, nil
			default:
				return nil, fmt.Errorf("unexpected turn %d", tNum)
			}
		},
	}

	runner := NewToolLoopRunner(llmClient, NewStepExecutor(invoker), "test-model")
	runner.SetToolDefinitionProvider(provider)

	ctxJSON, err := EncodeMessages([]openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleSystem, Content: "Static CLI prompt."},
		{Role: openai.ChatMessageRoleUser, Content: "Check tools"},
	})
	require.NoError(t, err)

	run := &FSMRun{
		ID:            "run_dyn_promoted",
		ChatID:        "cli",
		UserID:        "local",
		IsDM:          true,
		FSMType:       FSMTypeToolLoop,
		Status:        RunStatusPending,
		CurrentState:  StateInit,
		MaxIterations: 5,
		ContextJSON:   ctxJSON,
	}
	require.NoError(t, store.CreateRun(ctx, run))

	toolset := NewProviderToolset(provider, invoker, run.ChatID, run.IsDM)
	require.NoError(t, runner.Execute(ctx, run, store, toolset, "test-model"))

	require.GreaterOrEqual(t, len(capturedTurn2Msgs), 3)
	assert.Equal(t, "Static CLI prompt.", capturedTurn2Msgs[0].Content)
	assert.Contains(t, capturedTurn2Msgs[1].Content, "Newly available tool(s): discover_memories, load_memory")
	assert.Equal(t, "Check tools", capturedTurn2Msgs[2].Content)

	persisted, err := store.GetRun(ctx, run.ID)
	require.NoError(t, err)
	state := DecodePromotedContextState(persisted.PromotedContextJSON)
	assert.Contains(t, state.KnownTools, "discover_memories")
	assert.Contains(t, state.KnownTools, "load_memory")

}

func TestCompactionPrompt_IncludesPromotedHintsAndPreservesOriginalGoal(t *testing.T) {
	promptText, _ := renderFullCompactionPromptWithAliases(CompactionProbeInput{
		Run:              &FSMRun{ID: "r1", Iteration: 4},
		TargetIter:       3,
		OriginalUserGoal: "Exact user goal",
		PromotedItems: []PromotedContextSummary{
			{Key: "skill:skill_1", Kind: "skill", Label: "repo_issue_fix_and_verify (skill_1@5)"},
		},
	})
	assert.Contains(t, promptText, "Promoted Context Pinned Verbatim in Uncompressible Prefix")
	assert.Contains(t, promptText, "[skill] repo_issue_fix_and_verify (skill_1@5)")
	assert.Contains(t, selfCompactRubricSystemPrompt, "Promoted Context Pinned Verbatim in Uncompressible Prefix")
	assert.Contains(t, selfCompactSummarizerSystemPrompt, "Promoted Context Pinned Verbatim in Uncompressible Prefix")

	// Backstop compaction should keep baseMsgs' original goal over drifted previous compaction text.
	db := setupTestDB(t)
	store := NewStore(db)
	ctx := context.Background()

	bigOut := strings.Repeat("output ", 60)
	baseMsgs := []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleSystem, Content: "Static sys"},
		{Role: openai.ChatMessageRoleUser, Content: "Exact initial user objective"},
	}
	var steps []FSMStep
	for i := 1; i <= 4; i++ {
		callID := fmt.Sprintf("call_%d", i)
		baseMsgs = append(baseMsgs,
			openai.ChatCompletionMessage{
				Role: openai.ChatMessageRoleAssistant,
				ToolCalls: []openai.ToolCall{{
					ID:       callID,
					Type:     openai.ToolTypeFunction,
					Function: openai.FunctionCall{Name: "execute", Arguments: fmt.Sprintf(`{"command":"cmd %d"}`, i)},
				}},
			},
			openai.ChatCompletionMessage{Role: openai.ChatMessageRoleTool, ToolCallID: callID, Content: bigOut},
		)
		resJSON, _ := EncodeStoredToolResult(agentapi.ToolResult{Content: bigOut})
		steps = append(steps, FSMStep{
			ID:         fmt.Sprintf("step_%d", i),
			RunID:      "run_goal_keep",
			Iteration:  i,
			StepIndex:  0,
			ToolName:   "execute",
			ToolCallID: callID,
			ArgsJSON:   fmt.Sprintf(`{"command":"cmd %d"}`, i),
			ResultJSON: string(resJSON),
			Status:     StepStatusCompleted,
		})
	}
	ctxJSON, err := EncodeMessages(baseMsgs)
	require.NoError(t, err)
	run := &FSMRun{
		ID:            "run_goal_keep",
		ChatID:        "cli",
		UserID:        "local",
		FSMType:       FSMTypeToolLoop,
		Status:        RunStatusRunning,
		CurrentState:  StateExecuteSteps,
		Iteration:     4,
		MaxIterations: 10,
		ContextJSON:   ctxJSON,
	}
	require.NoError(t, store.CreateRun(ctx, run))
	require.NoError(t, store.CreateSteps(ctx, steps))
	require.NoError(t, store.SaveCompaction(ctx, &CompactedTaskState{
		Version:           1,
		RunID:             run.ID,
		CompactedUpToIter: 1,
		CompactedStepIDs:  []string{"step_1"},
		OriginalObjective: "Corrupted typo objective from v1",
		CurrentSubgoal:    "Continue",
	}))

	runner := NewToolLoopRunner(nil, nil, "qwen3.6")
	runner.SetCompactionConfig(CompactionConfig{
		Enabled:            true,
		MinIterations:      3,
		IntervalIterations: 2,
		TailIterations:     1,
		SoftThresholdBytes: 500,
		HardThresholdBytes: 600,
	})
	require.NoError(t, runner.maybeCompact(ctx, run, store, "qwen3.6"))

	latest, err := store.GetLatestCompaction(ctx, run.ID)
	require.NoError(t, err)
	require.NotNil(t, latest)
	assert.Equal(t, 2, latest.Version)
	assert.Equal(t, "Exact initial user objective", latest.OriginalObjective)
}
