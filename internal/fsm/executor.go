package fsm

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"math/big"
	"net"
	"strings"
	"sync"
	"time"

	"bob/internal/agentapi"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
)

// ToolInvoker defines an interface for executing a single tool call.
type ToolInvoker interface {
	Execute(ctx context.Context, name string, argsJSON string) (string, error)
}

const (
	// MaxStepResultBytes is the maximum bytes stored in fsm_steps.result_json (256KB)
	// to prevent unbounded growth of SQLite storage and backup archives.
	MaxStepResultBytes = 256 * 1024
	// StepTruncationNotice is appended to result_json when step output exceeds MaxStepResultBytes.
	StepTruncationNotice = "\n[step output truncated: exceeded maximum step result size]"
)

// ToolInvokerFunc is an adapter to allow the use of ordinary functions as ToolInvoker.
type ToolInvokerFunc func(ctx context.Context, name string, argsJSON string) (string, error)

// Execute calls f(ctx, name, argsJSON).
func (f ToolInvokerFunc) Execute(ctx context.Context, name string, argsJSON string) (string, error) {
	return f(ctx, name, argsJSON)
}

// IsReadOnlyTool reports whether a tool is pure read-only and side-effect free.
func IsReadOnlyTool(name string) bool {
	switch strings.TrimSpace(name) {
	case "web_search", "web_fetch", "recall_memory", "discover_memories", "discover_skills", "recall_task_history", "utc_now":
		return true
	default:
		return false
	}
}

// ClassifyExecutionMode determines whether a slice of OpenAI tool calls can be executed in parallel.
// If all tools are read-only, it returns ExecutionModeParallel.
// If any tool performs mutations or side-effects, it returns ExecutionModeSequential.
func ClassifyExecutionMode(tools []openai.ToolCall) ExecutionMode {
	if len(tools) <= 1 {
		return ExecutionModeSequential
	}
	for _, tc := range tools {
		if !IsReadOnlyTool(tc.Function.Name) {
			return ExecutionModeSequential
		}
	}
	return ExecutionModeParallel
}

// ClassifyStepExecutionMode inspects a slice of FSMSteps and determines the batch execution mode.
func ClassifyStepExecutionMode(steps []*FSMStep) ExecutionMode {
	if len(steps) <= 1 {
		return ExecutionModeSequential
	}
	for _, s := range steps {
		if !IsReadOnlyTool(s.ToolName) {
			return ExecutionModeSequential
		}
	}
	return ExecutionModeParallel
}

// RetryableError is an interface implemented by errors that report whether the operation can be retried.
type RetryableError interface {
	error
	IsRetryable() bool
}

// IsTransientError reports whether an error from a tool invocation is transient and eligible for retry.
func IsTransientError(err error) bool {
	if err == nil {
		return false
	}
	var retryable RetryableError
	if errors.As(err, &retryable) {
		return retryable.IsRetryable()
	}

	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}

	return false
}

// RetryConfig defines the exponential backoff parameters for retrying transient step errors.
type RetryConfig struct {
	InitialBackoff time.Duration
	MaxBackoff     time.Duration
	Multiplier     float64
	Jitter         float64 // Jitter factor (0.0 for deterministic, 1.0 for equal jitter)
}

// DefaultRetryConfig provides standard retry backoff parameters with equal jitter.
var DefaultRetryConfig = RetryConfig{
	InitialBackoff: 100 * time.Millisecond,
	MaxBackoff:     2 * time.Second,
	Multiplier:     2.0,
	Jitter:         1.0,
}

// CalculateBackoff computes the exponential backoff duration for a given attempt number.
func CalculateBackoff(attempt int, cfg RetryConfig) time.Duration {
	if cfg.InitialBackoff <= 0 {
		return 0
	}
	delay := cfg.InitialBackoff
	if attempt > 1 {
		mult := cfg.Multiplier
		if mult <= 0 {
			mult = 2.0
		}
		multiplier := math.Pow(mult, float64(attempt-1))
		delay = time.Duration(float64(cfg.InitialBackoff) * multiplier)
	}
	if cfg.MaxBackoff > 0 && delay > cfg.MaxBackoff {
		delay = cfg.MaxBackoff
	}
	if cfg.Jitter > 0 {
		jitterFraction := cfg.Jitter
		if jitterFraction > 1.0 {
			jitterFraction = 1.0
		}
		// Equal jitter: half fixed, half random
		randomPart := time.Duration(float64(delay) * jitterFraction / 2)
		fixedPart := delay - randomPart
		if randomPart > 0 {
			if n, err := rand.Int(rand.Reader, big.NewInt(int64(randomPart)+1)); err == nil {
				delay = fixedPart + time.Duration(n.Int64())
			}
		}
	}
	return delay
}

// StepExecutorOption configures a StepExecutor.
type StepExecutorOption func(*StepExecutor)

// WithMaxWorkers sets the maximum concurrent workers for parallel step execution.
func WithMaxWorkers(n int) StepExecutorOption {
	return func(e *StepExecutor) {
		if n > 0 {
			e.maxWorkers = n
		}
	}
}

// WithRetryConfig overrides the retry backoff configuration.
func WithRetryConfig(cfg RetryConfig) StepExecutorOption {
	return func(e *StepExecutor) {
		e.retryConfig = cfg
	}
}

// StepStore defines the persistence operations required by StepExecutor.
type StepStore interface {
	UpdateStep(ctx context.Context, step *FSMStep) error
}

// StepEventStore optionally extends StepStore to atomically record trajectory outbox events with step updates.
type StepEventStore interface {
	StepStore
	UpdateStepWithEvent(ctx context.Context, step *FSMStep, event *trajectory.Event) error
}

// StepExecutor executes FSM steps sequentially or concurrently with per-step timeouts and transient retries.
type StepExecutor struct {
	invoker     ToolInvoker
	maxWorkers  int
	retryConfig RetryConfig
}

// NewStepExecutor creates a new StepExecutor.
func NewStepExecutor(invoker ToolInvoker, opts ...StepExecutorOption) *StepExecutor {
	e := &StepExecutor{
		invoker:     invoker,
		maxWorkers:  4,
		retryConfig: DefaultRetryConfig,
	}
	for _, opt := range opts {
		opt(e)
	}
	return e
}

// StoreError indicates a failure when persisting step state to the SQLite store.
type StoreError struct {
	StepID string
	Err    error
}

func (e *StoreError) Error() string {
	return fmt.Sprintf("fsm store update step %s: %v", e.StepID, e.Err)
}

func (e *StoreError) Unwrap() error {
	return e.Err
}

// updateStep persists the given step to the store if configured, returning any storage error.
func (e *StepExecutor) updateStep(ctx context.Context, store StepStore, step *FSMStep, event ...*trajectory.Event) error {
	var ev *trajectory.Event
	if len(event) > 0 && event[0] != nil {
		ev = event[0]
	}
	return e.updateStepWithPrivacy(ctx, store, step, ev, false)
}

func (e *StepExecutor) updateStepWithPrivacy(ctx context.Context, store StepStore, step *FSMStep, ev *trajectory.Event, promotePrivate bool) error {
	if store != nil {
		var persisted bool
		if promotePrivate {
			if ps, ok := store.(interface {
				UpdateStepWithEventAndPrivacy(context.Context, *FSMStep, *trajectory.Event, bool) error
			}); ok {
				if err := ps.UpdateStepWithEventAndPrivacy(ctx, step, ev, true); err != nil {
					return &StoreError{StepID: step.ID, Err: err}
				}
				persisted = true
			}
		}
		if !persisted {
			if es, ok := store.(StepEventStore); ok && ev != nil {
				if err := es.UpdateStepWithEvent(ctx, step, ev); err != nil {
					return &StoreError{StepID: step.ID, Err: err}
				}
			} else {
				if err := store.UpdateStep(ctx, step); err != nil {
					return &StoreError{StepID: step.ID, Err: err}
				}
			}
		}
	}
	if obs := GetProgressObserver(ctx); obs != nil && step != nil {
		stepCopy := *step
		obs.OnStepUpdate(ctx, &stepCopy)
	}
	return nil
}

// Execute executes a slice of FSM steps according to their execution mode (parallel or sequential).
// Status and execution metrics are updated in-place and persisted to the store if configured.
func (e *StepExecutor) Execute(ctx context.Context, store StepStore, steps []*FSMStep, binding ...*ToolBinding) error {
	if len(steps) == 0 {
		return nil
	}

	var b *ToolBinding
	if len(binding) > 0 && binding[0] != nil {
		b = binding[0]
	} else if e.invoker != nil {
		// Build fallback legacy binding from e.invoker for callers that do not provide an explicit binding
		defs := make([]agentapi.ToolDefinition, 0, len(steps))
		seen := make(map[string]bool)
		for _, s := range steps {
			if !seen[s.ToolName] {
				seen[s.ToolName] = true
				defs = append(defs, agentapi.ToolDefinition{
					Schema: openai.Tool{
						Type: openai.ToolTypeFunction,
						Function: &openai.FunctionDefinition{
							Name: s.ToolName,
						},
					},
					ReadOnly: IsReadOnlyTool(s.ToolName),
				})
			}
		}
		toolsList := make([]openai.Tool, len(defs))
		for i, d := range defs {
			toolsList[i] = d.Schema
		}
		var err error
		b, err = NewToolBinding(ctx, NewLegacyToolset(toolsList, e.invoker))
		if err != nil {
			return err
		}
	} else {
		return fmt.Errorf("tool invoker is not configured")
	}

	mode := b.ClassifyStepExecutionMode(steps)
	if mode == ExecutionModeParallel {
		return e.executeParallel(ctx, store, steps, b)
	}
	return e.executeSequential(ctx, store, steps, b)
}

// ExecuteBatch is a convenience wrapper that accepts and returns a slice of value FSMSteps.
func (e *StepExecutor) ExecuteBatch(ctx context.Context, store StepStore, steps []FSMStep, binding ...*ToolBinding) ([]FSMStep, error) {
	if len(steps) == 0 {
		return nil, nil
	}
	ptrs := make([]*FSMStep, len(steps))
	for i := range steps {
		ptrs[i] = &steps[i]
	}
	if err := e.Execute(ctx, store, ptrs, binding...); err != nil {
		return nil, err
	}
	result := make([]FSMStep, len(ptrs))
	for i, p := range ptrs {
		result[i] = *p
	}
	return result, nil
}

func (e *StepExecutor) executeParallel(ctx context.Context, store StepStore, steps []*FSMStep, binding *ToolBinding) error {
	workers := e.maxWorkers
	if workers <= 0 {
		workers = 4
	}
	if len(steps) < workers {
		workers = len(steps)
	}

	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	var errMu sync.Mutex
	var execErr error

	recordErr := func(err error) {
		if err != nil {
			errMu.Lock()
			execErr = errors.Join(execErr, err)
			errMu.Unlock()
		}
	}

	for _, step := range steps {
		step.ExecutionMode = ExecutionModeParallel
		wg.Add(1)
		go func(s *FSMStep) {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
				if err := e.executeSingleStep(ctx, store, s, binding); err != nil {
					recordErr(err)
				}
			case <-ctx.Done():
				now := time.Now().Unix()
				s.Status = StepStatusFailed
				s.ErrorText = ctx.Err().Error()
				s.CompletedAt = &now
				failCode := 1
				trajStep := trajectory.Step{
					Index:       s.StepIndex,
					Iteration:   s.Iteration,
					Attempt:     s.Attempt,
					Action:      s.ToolName,
					ActionArgs:  json.RawMessage(s.ArgsJSON),
					Observation: s.ErrorText,
					ExitCode:    &failCode,
				}
				ev, _ := trajectory.MakeToolAttemptEvent(s.RunID, s.RunID, 1, s.Iteration, "loop", s.ID, s.Attempt, trajStep)
				cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 5*time.Second)
				if err := e.updateStep(cleanupCtx, store, s, ev); err != nil {
					recordErr(err)
				}
				cleanupCancel()
				recordErr(ctx.Err())
			}
		}(step)
	}

	wg.Wait()
	if execErr != nil {
		return execErr
	}
	return ctx.Err()
}

func (e *StepExecutor) executeSequential(ctx context.Context, store StepStore, steps []*FSMStep, binding *ToolBinding) error {
	for i, step := range steps {
		step.ExecutionMode = ExecutionModeSequential

		if ctx.Err() != nil {
			now := time.Now().Unix()
			step.Status = StepStatusFailed
			step.ErrorText = ctx.Err().Error()
			step.CompletedAt = &now
			failCode := 1
			trajStep := trajectory.Step{
				Index:       step.StepIndex,
				Iteration:   step.Iteration,
				Attempt:     step.Attempt,
				Action:      step.ToolName,
				ActionArgs:  json.RawMessage(step.ArgsJSON),
				Observation: step.ErrorText,
				ExitCode:    &failCode,
			}
			ev, _ := trajectory.MakeToolAttemptEvent(step.RunID, step.RunID, 1, step.Iteration, "loop", step.ID, step.Attempt, trajStep)
			cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 5*time.Second)
			updateErr := e.updateStep(cleanupCtx, store, step, ev)
			cleanupCancel()
			if updateErr != nil {
				return errors.Join(ctx.Err(), updateErr)
			}
			return ctx.Err()
		}

		err := e.executeSingleStep(ctx, store, step, binding)
		// If a sequential step failed or timed out, abort remaining dependent steps
		if step.Status == StepStatusFailed || step.Status == StepStatusTimedOut {
			skipErr := e.skipRemainingSteps(ctx, store, steps[i+1:], step.ID)
			if skipErr != nil {
				return errors.Join(err, skipErr)
			}
			return err
		}
		if err != nil {
			return err
		}
	}

	return ctx.Err()
}

func (e *StepExecutor) skipRemainingSteps(ctx context.Context, store StepStore, steps []*FSMStep, failedStepID string) error {
	now := time.Now().Unix()
	var errs error
	for _, s := range steps {
		if s.Status == StepStatusCompleted || s.Status == StepStatusSkipped {
			continue
		}
		s.Status = StepStatusSkipped
		s.ErrorText = fmt.Sprintf("skipped due to failure in step %s", failedStepID)
		s.CompletedAt = &now
		cleanupCtx := ctx
		if ctx.Err() != nil {
			var cancel context.CancelFunc
			cleanupCtx, cancel = context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
		}
		if err := e.updateStep(cleanupCtx, store, s); err != nil {
			errs = errors.Join(errs, err)
		}
	}
	return errs
}

func (e *StepExecutor) executeSingleStep(ctx context.Context, store StepStore, step *FSMStep, binding *ToolBinding) error {
	if step.Status.IsTerminal() {
		return nil
	}

	if binding == nil || !binding.HasTool(step.ToolName) {
		step.Status = StepStatusFailed
		step.ErrorText = fmt.Sprintf("unauthorized tool: %q is not in the allowed toolset", step.ToolName)
		now := time.Now().Unix()
		step.CompletedAt = &now
		failCode := 1
		trajStep := trajectory.Step{
			Index:       step.StepIndex,
			Iteration:   step.Iteration,
			Attempt:     step.Attempt,
			Action:      step.ToolName,
			ActionArgs:  json.RawMessage(step.ArgsJSON),
			Observation: step.ErrorText,
			ExitCode:    &failCode,
		}
		ev, _ := trajectory.MakeToolAttemptEvent(step.RunID, step.RunID, 1, step.Iteration, "loop", step.ID, step.Attempt, trajStep)
		return e.updateStep(ctx, store, step, ev)
	}

	def, _ := binding.Definition(step.ToolName)
	if step.Status == StepStatusRunning && !def.ReadOnly {
		step.Status = StepStatusFailed
		step.ErrorText = "interrupted mid-execution; not retried (non-idempotent tool)"
		now := time.Now().Unix()
		step.CompletedAt = &now
		failCode := 1
		trajStep := trajectory.Step{
			Index:       step.StepIndex,
			Iteration:   step.Iteration,
			Attempt:     step.Attempt,
			Action:      step.ToolName,
			ActionArgs:  json.RawMessage(step.ArgsJSON),
			Observation: step.ErrorText,
			ExitCode:    &failCode,
		}
		ev, _ := trajectory.MakeToolAttemptEvent(step.RunID, step.RunID, 1, step.Iteration, "loop", step.ID, step.Attempt, trajStep)
		return e.updateStep(ctx, store, step, ev)
	}

	timeoutSec := step.TimeoutSeconds
	if timeoutSec <= 0 {
		timeoutSec = 30
		step.TimeoutSeconds = timeoutSec
	}
	envelopeSec := timeoutSec
	if step.ToolName == "execute" || step.ToolName == "sandbox_exec" {
		envelopeSec = timeoutSec + 5
	}
	timeout := time.Duration(envelopeSec) * time.Second

	maxAttempts := step.MaxAttempts
	if maxAttempts <= 0 {
		maxAttempts = 3
		step.MaxAttempts = maxAttempts
	}

	now := time.Now().Unix()
	if step.StartedAt == nil {
		step.StartedAt = &now
	}
	step.Status = StepStatusRunning
	if err := e.updateStep(ctx, store, step); err != nil {
		return err
	}

	for {
		step.Attempt++
		startTime := time.Now()
		stepCtx, cancel := context.WithTimeout(ctx, timeout)
		call := agentapi.ToolCall{
			ID:        step.ToolCallID,
			Name:      step.ToolName,
			Arguments: step.ArgsJSON,
		}
		res, err := binding.Execute(stepCtx, call)
		cancel()
		durationMs := time.Since(startTime).Milliseconds()

		completedTime := time.Now().Unix()
		if err == nil {
			rawObs := res.Content
			exitCode := trajectory.ParseExitCode(rawObs)
			if exitCode == nil {
				zero := 0
				exitCode = &zero
			}
			trajStep := trajectory.Step{
				Index:       step.StepIndex,
				Iteration:   step.Iteration,
				Attempt:     step.Attempt,
				Action:      step.ToolName,
				ActionArgs:  json.RawMessage(step.ArgsJSON),
				Observation: rawObs,
				ExitCode:    exitCode,
				DurationMs:  durationMs,
			}
			ev, _ := trajectory.MakeToolAttemptEvent(step.RunID, step.RunID, 1, step.Iteration, "loop", step.ID, step.Attempt, trajStep)

			step.Status = StepStatusCompleted
			encoded, encErr := EncodeStoredToolResult(res)
			if encErr != nil {
				step.Status = StepStatusFailed
				step.ErrorText = fmt.Sprintf("failed to encode step result: %v", encErr)
				step.CompletedAt = &completedTime
				return e.updateStep(ctx, store, step, ev)
			}
			step.ResultJSON = encoded
			step.ErrorText = ""
			step.CompletedAt = &completedTime
			if updateErr := e.updateStepWithPrivacy(ctx, store, step, ev, ToolResultMayIntroducePrivateData(step.ToolName, &res)); updateErr != nil {
				return updateErr
			}
			return nil
		}

		// Parent context canceled or timed out - must remain terminal immediately
		if ctx.Err() != nil {
			status := StepStatusFailed
			errText := ctx.Err().Error()
			if errors.Is(ctx.Err(), context.DeadlineExceeded) {
				status = StepStatusTimedOut
				errText = "run execution timed out: parent deadline exceeded"
			}
			step.Status = status
			step.ErrorText = errText
			step.CompletedAt = &completedTime

			failCode := 1
			trajStep := trajectory.Step{
				Index:       step.StepIndex,
				Iteration:   step.Iteration,
				Attempt:     step.Attempt,
				Action:      step.ToolName,
				ActionArgs:  json.RawMessage(step.ArgsJSON),
				Observation: errText,
				ExitCode:    &failCode,
				DurationMs:  durationMs,
			}
			ev, _ := trajectory.MakeToolAttemptEvent(step.RunID, step.RunID, 1, step.Iteration, "loop", step.ID, step.Attempt, trajStep)

			cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 5*time.Second)
			updateErr := e.updateStepWithPrivacy(cleanupCtx, store, step, ev, ToolResultMayIntroducePrivateData(step.ToolName, &res))
			cleanupCancel()
			return errors.Join(ctx.Err(), updateErr)
		}

		// Check if step timed out or encountered a transient error
		isTimeout := errors.Is(stepCtx.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded)
		isRetryable := isTimeout || IsTransientError(err)

		failCode := 1
		obs := err.Error()
		if res.Content != "" {
			obs = res.Content + "\n" + obs
		}
		if code := trajectory.ParseExitCode(res.Content); code != nil {
			failCode = *code
		}
		trajStep := trajectory.Step{
			Index:       step.StepIndex,
			Iteration:   step.Iteration,
			Attempt:     step.Attempt,
			Action:      step.ToolName,
			ActionArgs:  json.RawMessage(step.ArgsJSON),
			Observation: obs,
			ExitCode:    &failCode,
			DurationMs:  durationMs,
		}
		ev, _ := trajectory.MakeToolAttemptEvent(step.RunID, step.RunID, 1, step.Iteration, "loop", step.ID, step.Attempt, trajStep)

		if isRetryable && step.Attempt < maxAttempts {
			step.Status = StepStatusRunning
			backoff := CalculateBackoff(step.Attempt, e.retryConfig)
			slog.Warn("retrying transient tool execution failure",
				"tool", step.ToolName,
				"step_id", step.ID,
				"attempt", step.Attempt,
				"max_attempts", maxAttempts,
				"backoff", backoff,
				"timeout", isTimeout,
				"error", err,
			)
			if updateErr := e.updateStepWithPrivacy(ctx, store, step, ev, ToolResultMayIntroducePrivateData(step.ToolName, &res)); updateErr != nil {
				return updateErr
			}
			select {
			case <-ctx.Done():
				cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 5*time.Second)
				step.Status = StepStatusFailed
				step.ErrorText = ctx.Err().Error()
				step.CompletedAt = &completedTime
				updateErr := e.updateStepWithPrivacy(cleanupCtx, store, step, nil, ToolResultMayIntroducePrivateData(step.ToolName, &res))
				cleanupCancel()
				return errors.Join(ctx.Err(), updateErr)
			case <-time.After(backoff):
				continue
			}
		}

		// Step timed out and attempts exhausted
		if isTimeout {
			step.Status = StepStatusTimedOut
			step.ErrorText = fmt.Sprintf("tool execution timed out after %ds; specify a higher timeout_seconds in tool arguments if needed", step.TimeoutSeconds)
			step.CompletedAt = &completedTime
			updateErr := e.updateStepWithPrivacy(ctx, store, step, ev, ToolResultMayIntroducePrivateData(step.ToolName, &res))
			return errors.Join(err, updateErr)
		}

		// Non-transient error or attempts exhausted
		step.Status = StepStatusFailed
		step.ErrorText = err.Error()
		step.CompletedAt = &completedTime
		updateErr := e.updateStepWithPrivacy(ctx, store, step, ev, ToolResultMayIntroducePrivateData(step.ToolName, &res))
		return errors.Join(err, updateErr)
	}
}

// HasFailedStep reports whether any step in the slice has status FAILED or TIMED_OUT.
func HasFailedStep(steps []*FSMStep) bool {
	for _, s := range steps {
		if s.Status == StepStatusFailed || s.Status == StepStatusTimedOut {
			return true
		}
	}
	return false
}
