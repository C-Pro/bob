package fsm

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"bob/internal/agentapi"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func skillStep(t *testing.T, id string, iter int, callID, itemID, verID, instr string) FSMStep {
	t.Helper()
	content := fmt.Sprintf(`{"item_id":%q,"version_id":%q,"name":"skill_x_name","description":"d","instructions_markdown":%q,"content_bytes":1}`, itemID, verID, instr)
	res, err := EncodeStoredToolResult(agentapi.ToolResult{Content: content})
	require.NoError(t, err)
	return FSMStep{ID: id, Iteration: iter, ToolName: "load_skill", ToolCallID: callID,
		ArgsJSON: fmt.Sprintf(`{"skill_id":%q}`, itemID), ResultJSON: res, Status: StepStatusCompleted}
}

func callMsgs(callID, toolName, content string) []openai.ChatCompletionMessage {
	return []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{{ID: callID, Type: openai.ToolTypeFunction,
			Function: openai.FunctionCall{Name: toolName, Arguments: "{}"}}}},
		{Role: openai.ChatMessageRoleTool, ToolCallID: callID, Content: content},
	}
}

func TestPromotedContext_VersionReplacementStubsOnlyPinnedVersion(t *testing.T) {
	s1 := skillStep(t, "s1", 1, "c1", "skill_x", "skill_x@1", "OLD v1 instructions")
	s2 := skillStep(t, "s2", 2, "c2", "skill_x", "skill_x@2", "NEW v2 instructions")
	msgs := []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleSystem, Content: "sys"}, {Role: openai.ChatMessageRoleUser, Content: "go"}}
	msgs = append(msgs, callMsgs("c1", "load_skill", "raw v1 OLD v1 instructions")...)
	msgs = append(msgs, callMsgs("c2", "load_skill", "raw v2 NEW v2 instructions")...)

	promoted := collectPromotedContextEntries(nil, []FSMStep{s1, s2})
	require.Len(t, promoted, 1)
	assert.Equal(t, "skill_x@2", promoted[0].Version)

	out := reconstructChatMessagesWithPromoted(msgs, []FSMStep{s1, s2}, nil, promoted)
	assert.Contains(t, out[1].Content, "NEW v2 instructions")
	assert.NotContains(t, out[1].Content, "OLD v1 instructions")
	var v1Tool, v2Tool string
	for _, m := range out {
		if m.Role == openai.ChatMessageRoleTool && m.ToolCallID == "c1" {
			v1Tool = m.Content
		}
		if m.Role == openai.ChatMessageRoleTool && m.ToolCallID == "c2" {
			v2Tool = m.Content
		}
	}
	assert.NotContains(t, v1Tool, "pinned verbatim", "superseded v1 must not claim to be pinned")
	assert.Contains(t, v2Tool, "pinned verbatim")
}

func TestPromotedContext_FailedReloadEvictsSkill(t *testing.T) {
	a := skillStep(t, "s1", 1, "c1", "skill_a", "skill_a@1", "A instructions")
	failed := FSMStep{ID: "s2", Iteration: 2, ToolName: "load_skill", ToolCallID: "c2",
		ArgsJSON: `{"skill_id":"skill_a"}`, Status: StepStatusFailed, ErrorText: "skill skill_a is not active"}
	b := skillStep(t, "s3", 3, "c3", "skill_b", "skill_b@1", "B instructions")

	promoted := collectPromotedContextEntries(nil, []FSMStep{a, failed, b})
	require.Len(t, promoted, 1)
	assert.Equal(t, "skill:skill_b", promoted[0].Key)
	assert.NotContains(t, RenderPromotedContextMessage(promoted).Content, "A instructions")
}

func TestPromotedContext_ToolLifecycleAndSkillOrdering(t *testing.T) {
	mk := func(names ...string) *ToolBinding {
		var defs []agentapi.ToolDefinition
		for _, n := range names {
			defs = append(defs, agentapi.ToolDefinition{Schema: openai.Tool{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: n}}})
		}
		b, err := NewToolBinding(context.Background(), &mockCustomToolset{defs: defs})
		require.NoError(t, err)
		return b
	}
	run := &FSMRun{ID: "r"}
	notices := func() []string {
		var out []string
		for _, e := range DecodePromotedContextState(run.PromotedContextJSON).Entries {
			if e.Kind == "tool_available" {
				out = append(out, e.Label)
			}
		}
		return out
	}

	_, err := syncRunToolAvailability(run, mk("execute"))
	require.NoError(t, err)
	assert.Empty(t, notices(), "initial turn must not announce tools")

	_, err = syncRunToolAvailability(run, mk("execute", "load_memory"))
	require.NoError(t, err)
	assert.Equal(t, []string{"New tools available: load_memory"}, notices())

	// Skill entries must render before notices so notices never shift earlier skill text.
	sk := skillStep(t, "s1", 1, "c1", "skill_a", "skill_a@1", "A instructions")
	rendered := RenderPromotedContextMessage(collectPromotedContextEntries(run, []FSMStep{sk})).Content
	assert.Less(t, strings.Index(rendered, "A instructions"), strings.Index(rendered, "Newly available tool(s)"))

	_, err = syncRunToolAvailability(run, mk())
	require.NoError(t, err)
	assert.Empty(t, notices(), "notice must be pruned when the tool disappears")

	_, err = syncRunToolAvailability(run, mk("load_memory"))
	require.NoError(t, err)
	assert.Equal(t, []string{"New tools available: load_memory"}, notices(), "reappearance must re-announce")

	changed, err := syncRunToolAvailability(run, mk("load_memory"))
	require.NoError(t, err)
	assert.False(t, changed, "unchanged turn must not rewrite state")
}

func TestPromotedContext_PrefixStableAcrossTurnsAndCompaction(t *testing.T) {
	sk := skillStep(t, "s1", 1, "c1", "skill_a", "skill_a@1", "A instructions")
	ex, err := EncodeStoredToolResult(agentapi.ToolResult{Content: "ok"})
	require.NoError(t, err)
	exec := FSMStep{ID: "s2", Iteration: 2, ToolName: "execute", ToolCallID: "c2", ResultJSON: ex, Status: StepStatusCompleted}
	msgs := []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleSystem, Content: "sys"}, {Role: openai.ChatMessageRoleUser, Content: "go"}}
	msgs = append(msgs, callMsgs("c1", "load_skill", "raw")...)
	msgs = append(msgs, callMsgs("c2", "execute", "ok")...)
	steps := []FSMStep{sk, exec}

	p1 := collectPromotedContextEntries(nil, steps)
	first := reconstructChatMessagesWithPromoted(msgs, steps, nil, p1)
	second := reconstructChatMessagesWithPromoted(msgs, steps, nil, collectPromotedContextEntries(nil, steps))
	compacted := reconstructChatMessagesWithPromoted(msgs, steps, &CompactedTaskState{Version: 1, CompactedUpToIter: 1}, p1)
	assert.Equal(t, first[:3], second[:3])
	assert.Equal(t, first[:3], compacted[:3], "system + promoted + user prefix must be byte-identical after compaction")
}

func TestMaybeCompact_ModelObjectiveOverwrittenByAuthoritativeGoal(t *testing.T) {
	_, store, run := newCompactionTestStoreAndRun(t, "run_obj_override", 4, 3)
	ctx := context.Background()

	runner := NewToolLoopRunner(nil, nil, "m")
	runner.SetCompactionConfig(CompactionConfig{Enabled: true, MinIterations: 3, IntervalIterations: 1, TailIterations: 1, SoftThresholdBytes: 100, HardThresholdBytes: 10 << 20})
	runner.SetCompactionDecider(CompactionDeciderFunc(func(_ context.Context, in CompactionProbeInput) (*CompactionProbeResult, error) {
		return &CompactionProbeResult{ShouldCompact: true, Reason: "r", State: &CompactedTaskState{
			OriginalObjective: "Paraphrased WRONG objectve", CurrentSubgoal: "next"}}, nil
	}))
	require.NoError(t, runner.maybeCompact(ctx, run, store, "m"))
	latest, err := store.GetLatestCompaction(ctx, run.ID)
	require.NoError(t, err)
	require.NotNil(t, latest)
	assert.Equal(t, "Investigate test suite and summarize findings", latest.OriginalObjective)
}
