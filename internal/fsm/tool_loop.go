package fsm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"time"

	"bob/internal/agentapi"
	"bob/internal/llm"
	"bob/internal/tools"

	openai "github.com/sashabaranov/go-openai"
)

// SynthesisPrompt is appended when the maximum tool execution iterations are exhausted.
const SynthesisPrompt = "You have reached the tool execution limit. Please synthesize and provide the best possible response based on all information gathered so far, including original markdown links to sources found in the search results, without calling any more tools. If any requested actions, scripts, or files could not be completed or executed due to the tool limit, state clearly what was accomplished and what remains to be run; do not claim files were created if they were not."

const (
	// MaxToolResultSizeInContext is the maximum bytes of tool output stored directly inside conversation context.
	MaxToolResultSizeInContext = 16 * 1024
	// MaxContextJSONBytes is the maximum total size in bytes for context_json in a single run.
	MaxContextJSONBytes = 1024 * 1024
)

// ToolLoopRunner executes the simple tool loop finite state machine.
type ToolLoopRunner struct {
	mu                sync.RWMutex
	llmClient         LLMClient
	stepExecutor      *StepExecutor
	defaultModel      string
	toolDefProvider   ToolDefinitionProvider
	compactionCfg     CompactionConfig
	compactionCfgSet  bool
	compactionDecider CompactionDecider
	loopGuardCfg      LoopGuardConfig
	systemOneClient   SystemOneDecisionClient
	systemOneCfg      SystemOneControlConfig
}

// NewToolLoopRunner creates a new ToolLoopRunner.
func NewToolLoopRunner(llmClient LLMClient, stepExecutor *StepExecutor, defaultModel string) *ToolLoopRunner {
	if stepExecutor == nil {
		stepExecutor = NewStepExecutor(nil)
	}
	return &ToolLoopRunner{
		llmClient:     llmClient,
		stepExecutor:  stepExecutor,
		defaultModel:  defaultModel,
		compactionCfg: DefaultCompactionConfig(),
		loopGuardCfg:  DefaultLoopGuardConfig(),
	}
}

// SetLoopGuardConfig configures loop guard settings for the runner.
func (r *ToolLoopRunner) SetLoopGuardConfig(cfg LoopGuardConfig) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.loopGuardCfg = cfg
}

// SetSystemOneClient configures the optional System-1 sidecar client for compaction and loop guard.
func (r *ToolLoopRunner) SetSystemOneClient(c SystemOneDecisionClient) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.systemOneClient = c
}

// SetSystemOneConfig configures System-1 control-plane policies for the runner.
func (r *ToolLoopRunner) SetSystemOneConfig(cfg SystemOneControlConfig) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.systemOneCfg = cfg
}

// SetCompactionConfig configures adaptive task trajectory compaction for the runner.
func (r *ToolLoopRunner) SetCompactionConfig(cfg CompactionConfig) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.compactionCfg = cfg
	r.compactionCfgSet = true
}

// SetCompactionDecider configures a custom CompactionDecider for evaluating the SelfCompact rubric.
func (r *ToolLoopRunner) SetCompactionDecider(d CompactionDecider) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.compactionDecider = d
}

// SetToolDefinitionProvider configures dynamic tool definition provider for the runner.
func (r *ToolLoopRunner) SetToolDefinitionProvider(p ToolDefinitionProvider) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.toolDefProvider = p
}

// HasToolDefinitionProvider returns true if a dynamic tool definition provider is set.
func (r *ToolLoopRunner) HasToolDefinitionProvider() bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.toolDefProvider != nil
}

func (r *ToolLoopRunner) resolveBinding(ctx context.Context, run *FSMRun, store *Store, toolset agentapi.Toolset) (*ToolBinding, error) {
	if toolset != nil {
		r.mu.RLock()
		cfg := r.compactionCfg
		cfgSet := r.compactionCfgSet
		r.mu.RUnlock()

		if store != nil && run != nil && cfg.Enabled {
			includeDef := cfgSet
			if !includeDef {
				if latest, err := store.GetLatestCompaction(ctx, run.ID); err == nil && latest != nil {
					includeDef = true
				}
			}
			toolset = &taskHistoryBoundToolset{
				base:       toolset,
				store:      store,
				run:        run,
				includeDef: includeDef,
			}
		}
		return NewToolBinding(ctx, toolset)
	}
	return NewToolBinding(ctx, nil)
}

type taskHistoryBoundToolset struct {
	base       agentapi.Toolset
	store      *Store
	run        *FSMRun
	includeDef bool
}

func (t *taskHistoryBoundToolset) Definitions(ctx context.Context) ([]agentapi.ToolDefinition, error) {
	if t.base == nil {
		return nil, nil
	}
	defs, err := t.base.Definitions(ctx)
	if err != nil || len(defs) == 0 {
		return defs, err
	}
	for _, d := range defs {
		if d.Schema.Function != nil && d.Schema.Function.Name == tools.RecallTaskHistoryToolName {
			return defs, nil
		}
	}
	if !t.includeDef {
		return defs, nil
	}
	out := make([]agentapi.ToolDefinition, 0, len(defs)+1)
	out = append(out, defs...)
	out = append(out, agentapi.ToolDefinition{
		Schema:   tools.RecallTaskHistoryToolDefinition(),
		ReadOnly: true,
	})
	return out, nil
}

func (t *taskHistoryBoundToolset) Execute(ctx context.Context, call agentapi.ToolCall) (agentapi.ToolResult, error) {
	if call.Name == tools.RecallTaskHistoryToolName {
		if t.store == nil || t.run == nil {
			return agentapi.ToolResult{}, errors.New("task history store is unavailable")
		}
		chatID := t.run.ChatID
		userID := t.run.UserID
		isDM := t.run.IsDM
		if sess, ok := tools.ChatSessionFromContext(ctx); ok {
			if sess.ChatID != "" && sess.ChatID != chatID {
				return agentapi.ToolResult{}, fmt.Errorf("chat session mismatch for recall_task_history: %q vs %q", sess.ChatID, chatID)
			}
			if sess.FSMRunID != "" && sess.FSMRunID != t.run.ID {
				return agentapi.ToolResult{}, fmt.Errorf("fsm run mismatch for recall_task_history: %q vs %q", sess.FSMRunID, t.run.ID)
			}
			if sess.IsDM != isDM {
				return agentapi.ToolResult{}, fmt.Errorf("channel scope mismatch for recall_task_history: %t vs %t", sess.IsDM, isDM)
			}
			if sess.UserID != userID {
				return agentapi.ToolResult{}, fmt.Errorf("user session mismatch for recall_task_history: %q vs %q", sess.UserID, userID)
			}
			userID = sess.UserID
			isDM = sess.IsDM
		}
		content, err := tools.ExecuteRecallTaskHistoryWithStore(ctx, t.store, chatID, userID, isDM, t.run.ID, call.Arguments)
		return agentapi.ToolResult{Content: content}, err
	}
	if t.base == nil {
		return agentapi.ToolResult{}, errors.New("base toolset is not configured")
	}
	return t.base.Execute(ctx, call)
}

// Execute drives the state machine for the given FSMRun until it reaches a terminal or suspended state.
func (r *ToolLoopRunner) Execute(ctx context.Context, run *FSMRun, store *Store, toolset agentapi.Toolset, model string) error {
	if run == nil {
		return errors.New("run cannot be nil")
	}
	if store == nil {
		return errors.New("store cannot be nil")
	}
	if model == "" {
		model = r.defaultModel
	}
	if model == "" {
		return errors.New("model cannot be empty")
	}
	defer func() {
		if cb := GetTransitionCallback(ctx); cb != nil {
			cb(run.CurrentState, run)
		}
	}()

	for !run.Status.IsTerminal() {
		if ctx.Err() != nil {
			return ctx.Err()
		}

		if cb := GetTransitionCallback(ctx); cb != nil {
			cb(run.CurrentState, run)
		}

		switch run.CurrentState {
		case StateInit:
			if err := r.handleInit(ctx, run, store); err != nil {
				return err
			}

		case StateLLMRequest:
			if err := r.handleLLMRequest(ctx, run, store, toolset, model); err != nil {
				return err
			}

		case StatePrepareSteps:
			if err := r.handlePrepareSteps(ctx, run, store, toolset); err != nil {
				return err
			}

		case StateExecuteSteps:
			waiting, err := r.handleExecuteSteps(ctx, run, store, toolset, model)
			if err != nil {
				return err
			}
			if waiting {
				return nil
			}

		case StateWaiting:
			now := time.Now().Unix()
			if run.ResumeAt != nil && *run.ResumeAt > now {
				return nil
			}
			run.WaitCycles++
			if run.WaitCycles >= 10 {
				run.Status = RunStatusFailed
				run.CurrentState = StateFailed
				run.ErrorText = "run exceeded maximum wait cycles (10)"
				if err := store.UpdateRun(ctx, run); err != nil {
					return errors.Join(fmt.Errorf("run %s exceeded maximum wait cycles (10)", run.ID), err)
				}
				return fmt.Errorf("run %s exceeded maximum wait cycles (10)", run.ID)
			}
			run.Status = RunStatusRunning
			run.ResumeAt = nil
			run.CurrentState = StateExecuteSteps
			if err := store.UpdateRun(ctx, run); err != nil {
				return err
			}

		case StateSynthesis:
			if err := r.handleSynthesis(ctx, run, store, model); err != nil {
				return err
			}

		case StateCompleted, StateFailed, StateTerminated:
			return nil

		default:
			run.Status = RunStatusFailed
			run.ErrorText = fmt.Sprintf("unknown state: %s", run.CurrentState)
			if err := store.UpdateRun(ctx, run); err != nil {
				return errors.Join(fmt.Errorf("unknown fsm state: %s", run.CurrentState), err)
			}
			return fmt.Errorf("unknown fsm state: %s", run.CurrentState)
		}
	}

	return nil
}

func (r *ToolLoopRunner) handleInit(ctx context.Context, run *FSMRun, store *Store) error {
	if run.MaxIterations <= 0 {
		run.MaxIterations = 10
	}
	run.Status = RunStatusRunning
	run.CurrentState = StateLLMRequest
	return store.UpdateRun(ctx, run)
}

func (r *ToolLoopRunner) handleLLMRequest(ctx context.Context, run *FSMRun, store *Store, toolset agentapi.Toolset, model string) error {
	binding, err := r.resolveBinding(ctx, run, store, toolset)
	if err != nil {
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("failed to get tool definitions: %v", err)
		_ = store.UpdateRun(ctx, run)
		return err
	}
	if store != nil {
		changed, syncErr := syncRunToolAvailability(run, binding)
		if syncErr != nil {
			slog.Warn("failed to sync promoted tool availability", "run_id", run.ID, "error", syncErr)
		} else if changed {
			if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
				return updateErr
			}
		}
	}

	messages, err := r.buildChatMessages(ctx, run, store)
	if err != nil {
		run.Status = RunStatusFailed
		run.ErrorText = fmt.Sprintf("failed to decode messages: %v", err)
		_ = store.UpdateRun(ctx, run)
		return err
	}

	var tools []openai.Tool
	if binding != nil && len(binding.Schemas()) > 0 {
		tools = binding.Schemas()
	}

	req := openai.ChatCompletionRequest{
		Model:    model,
		Messages: messages,
		Tools:    tools,
	}

	dispatchRes, err := r.requestRoutedAssistantTurn(ctx, run, store, req, "loop")
	resp := dispatchRes.resp
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("llm request failed: %v", err)
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return errors.Join(err, updateErr)
		}
		return err
	}

	if len(resp.Choices) == 0 {
		run.Status = RunStatusFailed
		run.ErrorText = "llm returned empty choices"
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return updateErr
		}
		return errors.New("llm returned empty choices")
	}

	assistantMsg := resp.Choices[0].Message
	if strings.TrimSpace(assistantMsg.Content) == "" && len(assistantMsg.ToolCalls) == 0 {
		assistantMsg.Content = assistantMsg.Refusal
	}

	recordLLMResponseEvent(ctx, store, run, "loop", assistantMsg, assistantMsg.ToolCalls, dispatchRes)

	// If model requested tool calls, enforce strict tool authority
	if len(assistantMsg.ToolCalls) > 0 {
		if binding == nil || len(binding.Schemas()) == 0 {
			run.Status = RunStatusFailed
			run.CurrentState = StateFailed
			run.ErrorText = fmt.Sprintf("unauthorized tool call: model called %q when no tools were authorized", assistantMsg.ToolCalls[0].Function.Name)
			if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
				return errors.Join(errors.New(run.ErrorText), updateErr)
			}
			return errors.New(run.ErrorText)
		}
		for _, tc := range assistantMsg.ToolCalls {
			if !binding.HasTool(tc.Function.Name) {
				run.Status = RunStatusFailed
				run.CurrentState = StateFailed
				run.ErrorText = fmt.Sprintf("unauthorized tool call: %q is not in the allowed toolset", tc.Function.Name)
				if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
					return errors.Join(errors.New(run.ErrorText), updateErr)
				}
				return errors.New(run.ErrorText)
			}
		}
	}

	baseMessages, err := DecodeMessages(run.ContextJSON)
	if err != nil {
		run.Status = RunStatusFailed
		run.ErrorText = fmt.Sprintf("failed to decode context messages: %v", err)
		_ = store.UpdateRun(ctx, run)
		return err
	}
	baseMessages = append(baseMessages, assistantMsg)
	encoded, err := EncodeMessages(baseMessages)
	if err != nil {
		return err
	}
	if len(encoded) > MaxContextJSONBytes {
		return r.failRunWithContextLimit(ctx, run, store, len(encoded))
	}
	run.ContextJSON = encoded

	// If no tool calls were requested, return the assistant text directly
	if len(assistantMsg.ToolCalls) == 0 {
		run.ResultJSON = assistantMsg.Content
		run.Status = RunStatusCompleted
		run.CurrentState = StateCompleted
		return store.UpdateRun(ctx, run)
	}

	// Tool calls requested: evaluate iteration limit
	if run.Iteration >= run.MaxIterations {
		run.CurrentState = StateSynthesis
		return store.UpdateRun(ctx, run)
	}

	run.Iteration++
	run.CurrentState = StatePrepareSteps
	return store.UpdateRun(ctx, run)
}

func assistantTurnRetryHint(msg openai.ChatCompletionMessage, schemas []openai.Tool) string {
	if len(msg.ToolCalls) == 0 && strings.TrimSpace(msg.Content) == "" && strings.TrimSpace(msg.Refusal) == "" {
		if len(schemas) == 0 {
			return "The previous response was empty. Provide a concise visible final answer."
		}
		return "The previous response was empty. Provide a visible answer or use the structured tool-call interface."
	}
	if len(msg.ToolCalls) == 0 {
		return ""
	}

	advertised := make(map[string]bool, len(schemas))
	for _, schema := range schemas {
		if schema.Function != nil {
			advertised[schema.Function.Name] = true
		}
	}
	instruction := ""
	for _, call := range msg.ToolCalls {
		name := call.Function.Name
		if !advertised[name] {
			prefix := strings.TrimSpace(name)
			if index := strings.IndexAny(prefix, "=<> \t\r\n"); index >= 0 {
				prefix = prefix[:index]
			}
			if prefix == name || !advertised[prefix] {
				return "" // Leave authorization failures to the tool binding.
			}
			instruction = "a malformed function name"
			continue
		}

		args := strings.TrimSpace(call.Function.Arguments)
		if args != "" && (args[0] != '{' || !json.Valid([]byte(args))) {
			instruction = "malformed function arguments"
		}
	}
	if instruction == "" {
		return ""
	}
	return "Tool-call error: the previous response contained " + instruction +
		". None of its calls ran. If tools are needed, send a fresh structured tool call with the exact advertised function name and a valid JSON object for arguments. Otherwise, provide a visible answer."
}

func (r *ToolLoopRunner) handlePrepareSteps(ctx context.Context, run *FSMRun, store *Store, toolset agentapi.Toolset) error {
	binding, err := r.resolveBinding(ctx, run, store, toolset)
	if err != nil {
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("failed to get tool definitions: %v", err)
		_ = store.UpdateRun(ctx, run)
		return err
	}

	messages, err := DecodeMessages(run.ContextJSON)
	if err != nil {
		return err
	}
	if len(messages) == 0 {
		return errors.New("cannot prepare steps: no messages in context")
	}

	lastMsg := messages[len(messages)-1]
	if len(lastMsg.ToolCalls) == 0 {
		run.CurrentState = StateLLMRequest
		return store.UpdateRun(ctx, run)
	}

	// If steps for this (run.ID, run.Iteration) already exist (e.g. recovered after CreateSteps crashed before UpdateRun),
	// skip re-creating and advance directly to StateExecuteSteps.
	existingSteps, err := store.ListStepsByIteration(ctx, run.ID, run.Iteration)
	if err != nil {
		return fmt.Errorf("failed to check existing fsm steps: %w", err)
	}
	if len(existingSteps) > 0 {
		run.CurrentState = StateExecuteSteps
		if obs := GetProgressObserver(ctx); obs != nil {
			obs.OnStepsPrepared(ctx, existingSteps)
		}
		return store.UpdateRun(ctx, run)
	}

	for _, tc := range lastMsg.ToolCalls {
		if binding == nil || !binding.HasTool(tc.Function.Name) {
			run.Status = RunStatusFailed
			run.CurrentState = StateFailed
			run.ErrorText = fmt.Sprintf("unauthorized tool call: %q", tc.Function.Name)
			_ = store.UpdateRun(ctx, run)
			return errors.New(run.ErrorText)
		}
	}

	r.mu.RLock()
	lgCfg := r.loopGuardCfg
	s1Client := r.systemOneClient
	s1Cfg := r.systemOneCfg
	r.mu.RUnlock()

	historySteps, err := store.ListStepsByRun(ctx, run.ID)
	if err != nil {
		return fmt.Errorf("failed to list steps for loop guard: %w", err)
	}

	goal := ""
	if s1Client != nil && len(historySteps) >= 2 && strings.ToLower(strings.TrimSpace(s1Cfg.LoopGuardMode)) != "off" {
		if baseMsgs, decErr := DecodeMessages(run.ContextJSON); decErr == nil {
			goal = extractOriginalObjective(baseMsgs)
		}
	}

	verdict, lgTelemetry, err := EvaluateLoopGuardWithBinding(ctx, run, goal, historySteps, lastMsg.ToolCalls, lgCfg, s1Client, s1Cfg, binding)
	if lgTelemetry != nil {
		if telErr := store.RecordSystemOneDecision(ctx, run.ID, run.Iteration, "loop", "", *lgTelemetry); telErr != nil {
			slog.Warn("failed to record system1 loop_guard decision telemetry", "run_id", run.ID, "iteration", run.Iteration, "error", telErr)
		}
	}
	if err != nil {
		return err
	}
	if verdict.Action == LoopActionForceSynthesis {
		if router := r.routerClient(); router != nil && router.EscalateOnStall() && run.Iteration < run.MaxIterations {
			escalated, escErr := r.tryEscalateToTeacher(ctx, run, store, "loop", 1, escalationReasonStall)
			if escErr != nil {
				return escErr
			}
			if escalated {
				slog.Warn("loop guard detected stuck loop; escalating next turn to tier2 with blocked calls", "run_id", run.ID, "reason", verdict.Reason)
				verdict.Action = LoopActionIntercept
				if verdict.NoticeByCall == nil {
					verdict.NoticeByCall = make(map[int]string, len(lastMsg.ToolCalls))
				}
				notice := "Loop guard intercepted these repeated tool calls and escalated to the Tier 2 model. Do not repeat the same calls; choose a different approach or conclude."
				for i := range lastMsg.ToolCalls {
					verdict.NoticeByCall[i] = notice
				}
			}
		}
	}
	if verdict.Action == LoopActionForceSynthesis {
		slog.Warn("loop guard detected stuck loop; forcing synthesis", "run_id", run.ID, "reason", verdict.Reason)
		run.CurrentState = StateSynthesis
		run.ErrorText = fmt.Sprintf("stuck loop detected: %s", verdict.Reason)
		return store.UpdateRun(ctx, run)
	}
	if verdict.Action == LoopActionWarn && strings.TrimSpace(verdict.AdvisoryNotice) != "" {
		updatedMessages := append(append([]openai.ChatCompletionMessage(nil), messages...), openai.ChatCompletionMessage{
			Role:    openai.ChatMessageRoleUser,
			Content: formatLoopGuardAdvisoryForIteration(run.Iteration, verdict.AdvisoryNotice),
		})
		if encoded, encErr := EncodeMessages(updatedMessages); encErr != nil {
			slog.Warn("failed to encode loop guard advisory message", "run_id", run.ID, "error", encErr)
		} else if len(encoded) <= MaxContextJSONBytes {
			run.ContextJSON = encoded
		}
	}

	steps := make([]FSMStep, len(lastMsg.ToolCalls))
	stepPtrs := make([]*FSMStep, len(lastMsg.ToolCalls))
	for i, tc := range lastMsg.ToolCalls {
		steps[i] = NewStepFromToolCall(run.ID, run.Iteration, i, tc, ExecutionModeSequential)
		if verdict.Action == LoopActionIntercept {
			if notice, ok := verdict.NoticeByCall[i]; ok {
				now := time.Now().Unix()
				resEnv, encErr := json.Marshal(struct {
					Version int                 `json:"bob_tool_result_version"`
					Result  agentapi.ToolResult `json:"result"`
					Blocked bool                `json:"loop_guard_blocked"`
				}{Version: StoredToolResultVersion, Result: agentapi.ToolResult{Content: notice}, Blocked: true})
				if encErr != nil {
					return fmt.Errorf("failed to encode loop guard blocked result: %w", encErr)
				}
				steps[i].Status = StepStatusSkipped
				steps[i].ResultJSON = string(resEnv)
				steps[i].ErrorText = LoopGuardBlockedErrorText
				steps[i].CompletedAt = &now
			}
		}
		stepPtrs[i] = &steps[i]
	}

	mode := ExecutionModeSequential
	if binding != nil {
		mode = binding.ClassifyStepExecutionMode(stepPtrs)
	}
	for i := range steps {
		steps[i].ExecutionMode = mode
	}

	if err := store.CreateSteps(ctx, steps); err != nil {
		return fmt.Errorf("failed to create fsm steps: %w", err)
	}

	if obs := GetProgressObserver(ctx); obs != nil {
		obs.OnStepsPrepared(ctx, steps)
	}

	run.CurrentState = StateExecuteSteps
	return store.UpdateRun(ctx, run)
}

func (r *ToolLoopRunner) handleExecuteSteps(ctx context.Context, run *FSMRun, store *Store, toolset agentapi.Toolset, model string) (bool, error) {
	steps, err := store.ListStepsByIteration(ctx, run.ID, run.Iteration)
	if err != nil {
		return false, err
	}

	if len(steps) == 0 {
		run.CurrentState = StateLLMRequest
		return false, store.UpdateRun(ctx, run)
	}

	binding, err := r.resolveBinding(ctx, run, store, toolset)
	if err != nil {
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("failed to get tool definitions: %v", err)
		_ = store.UpdateRun(ctx, run)
		return false, err
	}

	stepPtrs := make([]*FSMStep, len(steps))
	for i := range steps {
		stepPtrs[i] = &steps[i]
	}

	for _, s := range stepPtrs {
		if !s.Status.IsTerminal() && (binding == nil || !binding.HasTool(s.ToolName)) {
			run.Status = RunStatusFailed
			run.CurrentState = StateFailed
			run.ErrorText = fmt.Sprintf("step %s uses unauthorized tool %q", s.ID, s.ToolName)
			_ = store.UpdateRun(ctx, run)
			return false, errors.New(run.ErrorText)
		}
	}

	executor := r.stepExecutor
	if executor == nil {
		err := errors.New("step executor is not configured")
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = err.Error()
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return false, errors.Join(err, updateErr)
		}
		return false, err
	}

	execErr := executor.Execute(ctx, store, stepPtrs, binding)
	if ctx.Err() != nil {
		return false, ctx.Err()
	}

	// If a persistence error occurred during step execution, fail the run immediately.
	var storeErr *StoreError
	if errors.As(execErr, &storeErr) {
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("persistence failure during step execution: %v", storeErr)
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return false, errors.Join(storeErr, updateErr)
		}
		return false, fmt.Errorf("step persistence failed: %w", storeErr)
	}

	// Any step left in a non-terminal status (such as PENDING or RUNNING) after executor.Execute
	// is an invariant violation. We must fail the run rather than reinterpreting it as WAITING.
	for _, s := range stepPtrs {
		if !s.Status.IsTerminal() {
			run.Status = RunStatusFailed
			run.CurrentState = StateFailed
			if execErr != nil {
				run.ErrorText = fmt.Sprintf("step %s unexpectedly left in %s status: %v", s.ID, s.Status, execErr)
			} else {
				run.ErrorText = fmt.Sprintf("step %s unexpectedly left in %s status", s.ID, s.Status)
			}
			if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
				if execErr != nil {
					return false, errors.Join(fmt.Errorf("step %s unexpectedly left in %s: %w", s.ID, s.Status, execErr), updateErr)
				}
				return false, errors.Join(fmt.Errorf("step %s unexpectedly left in %s", s.ID, s.Status), updateErr)
			}
			if execErr != nil {
				return false, fmt.Errorf("step execution failed: %w", execErr)
			}
			return false, fmt.Errorf("step %s unexpectedly left in %s status", s.ID, s.Status)
		}
	}

	if execErr != nil {
		slog.Warn("fsm step execution completed with step failures", "run_id", run.ID, "error", execErr)
	}

	for _, s := range stepPtrs {
		slog.Info("fsm step finished", "tool", s.ToolName, "status", s.Status, "run_id", run.ID)
		if s.Status == StepStatusCompleted || s.Status == StepStatusFailed || s.Status == StepStatusTimedOut {
			var resPtr *agentapi.ToolResult
			if s.Status == StepStatusCompleted {
				if decoded, decErr := DecodeStoredToolResult(s.ResultJSON); decErr == nil {
					resPtr = &decoded
				}
			}
			if ToolResultMayIntroducePrivateData(s.ToolName, resPtr) {
				run.PrivacySensitivity = llm.SensitivityPrivate
			}
		}
	}
	if run.PrivacySensitivity != llm.SensitivityPrivate {
		if fresh, getErr := store.GetRun(ctx, run.ID); getErr == nil && fresh.PrivacySensitivity == llm.SensitivityPrivate {
			run.PrivacySensitivity = llm.SensitivityPrivate
		}
	}

	for _, s := range stepPtrs {
		if s.Status != StepStatusCompleted {
			continue
		}
		decoded, decErr := DecodeStoredToolResult(s.ResultJSON)
		if decErr != nil {
			continue
		}
		if promptMsg, ok := agentapi.ExtractInteractivePromptMessage(decoded.Actions); ok {
			run.ResultJSON = promptMsg
			run.Status = RunStatusCompleted
			run.CurrentState = StateCompleted
			return false, store.UpdateRun(ctx, run)
		}
	}

	if err := r.maybeCompact(ctx, run, store, model); err != nil {
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("compaction persistence failure: %v", err)
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return false, errors.Join(err, updateErr)
		}
		return false, fmt.Errorf("compaction persistence failed: %w", err)
	}

	if run.Iteration >= run.MaxIterations {
		run.CurrentState = StateSynthesis
	} else {
		run.CurrentState = StateLLMRequest
	}
	return false, store.UpdateRun(ctx, run)
}

func (r *ToolLoopRunner) handleSynthesis(ctx context.Context, run *FSMRun, store *Store, model string) error {
	messages, err := r.buildChatMessages(ctx, run, store)
	if err != nil {
		return err
	}

	synthPrompt := SynthesisPrompt
	if strings.Contains(run.ErrorText, "stuck loop detected") {
		synthPrompt = "A repetitive tool execution loop was detected. " + SynthesisPrompt
	}

	messages = append(messages, openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleUser,
		Content: synthPrompt,
	})

	req := openai.ChatCompletionRequest{
		Model:    model,
		Messages: messages,
		Tools:    nil,
	}

	dispatchRes, err := r.requestRoutedAssistantTurn(ctx, run, store, req, "synthesis")
	resp := dispatchRes.resp
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = fmt.Sprintf("failed to generate final synthesis response: %v", err)
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return errors.Join(err, updateErr)
		}
		return fmt.Errorf("failed to generate final synthesis response: %w", err)
	}

	if len(resp.Choices) == 0 {
		run.Status = RunStatusFailed
		run.CurrentState = StateFailed
		run.ErrorText = "llm returned empty choices during synthesis"
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return updateErr
		}
		return errors.New("llm returned empty choices during synthesis")
	}

	finalMsg := resp.Choices[0].Message
	if strings.TrimSpace(finalMsg.Content) == "" {
		finalMsg.Content = finalMsg.Refusal
	}

	recordLLMResponseEvent(ctx, store, run, "synthesis", finalMsg, nil, dispatchRes)

	baseMessages, err := DecodeMessages(run.ContextJSON)
	if err != nil {
		return err
	}
	baseMessages = append(baseMessages, openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleUser,
		Content: synthPrompt,
	}, finalMsg)

	encoded, err := EncodeMessages(baseMessages)
	if err != nil {
		return err
	}
	if len(encoded) > MaxContextJSONBytes {
		return r.failRunWithContextLimit(ctx, run, store, len(encoded))
	}

	run.ContextJSON = encoded
	run.ResultJSON = finalMsg.Content
	run.Status = RunStatusCompleted
	run.CurrentState = StateCompleted
	return store.UpdateRun(ctx, run)
}

func formatToolStepResult(s FSMStep) string {
	decoded, _ := DecodeStoredToolResult(s.ResultJSON)
	content := decoded.Content
	switch {
	case content != "":
		// use as-is
	case s.ErrorText != "":
		content = fmt.Sprintf(`{"error": %q}`, s.ErrorText)
	default:
		content = fmt.Sprintf(`{"status": %q, "result": ""}`, s.Status)
	}
	if len(content) > MaxToolResultSizeInContext {
		const suffix = "\n[tool output truncated in context]"
		content = truncateUTF8Bytes(content, MaxToolResultSizeInContext-len(suffix)) + suffix
	}
	return content
}

func (r *ToolLoopRunner) buildChatMessages(ctx context.Context, run *FSMRun, store *Store) ([]openai.ChatCompletionMessage, error) {
	messages, err := DecodeMessages(run.ContextJSON)
	if err != nil {
		return nil, err
	}
	if store == nil {
		return messages, nil
	}

	steps, err := store.ListStepsByRun(ctx, run.ID)
	if err != nil {
		return nil, fmt.Errorf("failed to list steps for run %s: %w", run.ID, err)
	}
	latestCompaction, err := store.GetLatestCompaction(ctx, run.ID)
	if err != nil {
		return nil, fmt.Errorf("failed to get latest compaction for run %s: %w", run.ID, err)
	}
	promoted := collectPromotedContextEntries(run, steps)
	return reconstructChatMessagesWithPromoted(messages, steps, latestCompaction, promoted), nil
}

func reconstructChatMessages(messages []openai.ChatCompletionMessage, steps []FSMStep, latestCompaction *CompactedTaskState) []openai.ChatCompletionMessage {
	return reconstructChatMessagesWithPromoted(messages, steps, latestCompaction, nil)
}

func formatPromotedSkillToolStub(payload loadedSkillPayload) string {
	stub, err := json.Marshal(map[string]string{
		"status":     "loaded",
		"item_id":    payload.ItemID,
		"version_id": payload.VersionID,
		"name":       payload.Name,
		"note":       "Skill instructions are pinned verbatim in the [Promoted Active Context] prefix above.",
	})
	if err != nil {
		return fmt.Sprintf(`{"status":"loaded","item_id":%q}`, payload.ItemID)
	}
	return string(stub)
}

func formatLoopGuardAdvisoryForIteration(iteration int, notice string) string {
	trimmed := strings.TrimSpace(notice)
	if iteration <= 0 || trimmed == "" || !strings.HasPrefix(trimmed, LoopGuardAdvisoryPrefix) {
		return trimmed
	}
	if _, ok := parseLoopGuardAdvisoryIteration(trimmed); ok {
		return trimmed
	}
	rest := strings.TrimSpace(strings.TrimPrefix(trimmed, LoopGuardAdvisoryPrefix))
	if rest == "" {
		return fmt.Sprintf("%s [iter %d]", LoopGuardAdvisoryPrefix, iteration)
	}
	return fmt.Sprintf("%s [iter %d] %s", LoopGuardAdvisoryPrefix, iteration, rest)
}

func parseLoopGuardAdvisoryIteration(content string) (int, bool) {
	trimmed := strings.TrimSpace(content)
	if !strings.HasPrefix(trimmed, LoopGuardAdvisoryPrefix) {
		return 0, false
	}
	rest := strings.TrimSpace(strings.TrimPrefix(trimmed, LoopGuardAdvisoryPrefix))
	if !strings.HasPrefix(rest, "[iter ") {
		return 0, false
	}
	afterPrefix := rest[len("[iter "):]
	endIdx := strings.IndexByte(afterPrefix, ']')
	if endIdx <= 0 {
		return 0, false
	}
	iter, err := strconv.Atoi(strings.TrimSpace(afterPrefix[:endIdx]))
	if err != nil || iter <= 0 {
		return 0, false
	}
	return iter, true
}

func reconstructChatMessagesWithPromoted(
	messages []openai.ChatCompletionMessage,
	steps []FSMStep,
	latestCompaction *CompactedTaskState,
	promoted []PromotedContextEntry,
) []openai.ChatCompletionMessage {
	stepsByCallID := make(map[string]FSMStep, len(steps))
	for _, s := range steps {
		if s.ToolCallID != "" {
			stepsByCallID[s.ToolCallID] = s
		}
	}

	promotedSkillVersions := make(map[string]string, len(promoted))
	for _, entry := range promoted {
		if entry.Kind == "skill" && strings.HasPrefix(entry.Key, "skill:") {
			promotedSkillVersions[strings.TrimPrefix(entry.Key, "skill:")] = entry.Version
		}
	}

	toolResponses := make(map[string]openai.ChatCompletionMessage)
	for _, m := range messages {
		if m.Role == openai.ChatMessageRoleTool && m.ToolCallID != "" {
			if _, exists := toolResponses[m.ToolCallID]; !exists {
				toolResponses[m.ToolCallID] = m
			}
		}
	}

	compactedUpTo := 0
	if latestCompaction != nil && latestCompaction.CompactedUpToIter > 0 {
		compactedUpTo = latestCompaction.CompactedUpToIter
	}

	leadingSystemCount := 0
	for leadingSystemCount < len(messages) && messages[leadingSystemCount].Role == openai.ChatMessageRoleSystem {
		leadingSystemCount++
	}

	reconstructed := make([]openai.ChatCompletionMessage, 0, len(messages)+len(steps)+2)
	compactedInserted := false
	promotedInserted := len(promoted) == 0
	prevGroupCompacted := false

	for idx, m := range messages {
		if !promotedInserted && idx == leadingSystemCount {
			reconstructed = append(reconstructed, RenderPromotedContextMessage(promoted))
			promotedInserted = true
		}

		// Tool responses are emitted only with their parent assistant message.
		if m.Role == openai.ChatMessageRoleTool {
			continue
		}
		if m.Role == openai.ChatMessageRoleUser && strings.HasPrefix(strings.TrimSpace(m.Content), LoopGuardAdvisoryPrefix) {
			if compactedUpTo > 0 {
				if iter, ok := parseLoopGuardAdvisoryIteration(m.Content); ok {
					if iter <= compactedUpTo {
						continue
					}
				} else if prevGroupCompacted {
					continue
				}
			}
			reconstructed = append(reconstructed, m)
			continue
		}
		if m.Role != openai.ChatMessageRoleAssistant || len(m.ToolCalls) == 0 {
			prevGroupCompacted = false
			reconstructed = append(reconstructed, m)
			continue
		}

		belongsToRun := false
		allCompacted := compactedUpTo > 0
		for _, tc := range m.ToolCalls {
			s, ok := stepsByCallID[tc.ID]
			if ok && s.Iteration > 0 {
				belongsToRun = true
			} else {
				// Unknown iterations keep the whole group, including prior-turn exchanges.
				allCompacted = false
			}
			if s.Iteration > compactedUpTo {
				allCompacted = false
			}
		}

		if belongsToRun && compactedUpTo > 0 && !compactedInserted {
			reconstructed = append(reconstructed, RenderCompactedStateMessage(latestCompaction))
			compactedInserted = true
		}
		prevGroupCompacted = allCompacted
		if allCompacted {
			continue
		}

		reconstructed = append(reconstructed, m)
		for _, tc := range m.ToolCalls {
			response, ok := toolResponses[tc.ID]
			if !ok {
				response = openai.ChatCompletionMessage{
					Role:       openai.ChatMessageRoleTool,
					ToolCallID: tc.ID,
					Content:    `{"error":"Tool response unavailable in recovered history; execution outcome is unknown."}`,
				}
				if s, exists := stepsByCallID[tc.ID]; exists {
					response.Content = formatToolStepResult(s)
				}
			}
			if s, exists := stepsByCallID[tc.ID]; exists {
				if payload, isSkill := decodeLoadedSkillStep(s); isSkill {
					if pinnedVer, ok := promotedSkillVersions[payload.ItemID]; ok && (pinnedVer == "" || pinnedVer == payload.VersionID) {
						response.Content = formatPromotedSkillToolStub(payload)
					}
				}
			}
			reconstructed = append(reconstructed, response)
			delete(toolResponses, tc.ID)
		}
	}

	if !promotedInserted {
		reconstructed = append(reconstructed, RenderPromotedContextMessage(promoted))
	}
	if compactedUpTo > 0 && !compactedInserted {
		reconstructed = append(reconstructed, RenderCompactedStateMessage(latestCompaction))
	}

	return reconstructed
}

func (r *ToolLoopRunner) failRunWithContextLimit(ctx context.Context, run *FSMRun, store *Store, size int) error {
	run.Status = RunStatusFailed
	run.CurrentState = StateFailed
	run.ErrorText = fmt.Sprintf("context size (%d bytes) exceeds maximum allowable limit (%d bytes)", size, MaxContextJSONBytes)
	if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
		return fmt.Errorf("context size (%d bytes) exceeds maximum allowable limit (%d bytes); failed to persist failure state: %w", size, MaxContextJSONBytes, updateErr)
	}
	return fmt.Errorf("context size (%d bytes) exceeds maximum allowable limit (%d bytes)", size, MaxContextJSONBytes)
}
