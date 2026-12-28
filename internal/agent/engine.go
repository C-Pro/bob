package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/uuid"
	openai "github.com/sashabaranov/go-openai"

	"bob/internal/agentapi"
	"bob/internal/chatcontext"
	"bob/internal/fsm"
	"bob/internal/llm"
	"bob/internal/tools"
	"bob/internal/trajectory"
)

// LLMClient abstracts language model completions and interactive tool execution.
type LLMClient interface {
	GenerateChatResponse(ctx context.Context, messages []openai.ChatCompletionMessage) (string, error)
	GenerateChatResponseWithToolLoop(
		ctx context.Context,
		messages []openai.ChatCompletionMessage,
		tools []openai.Tool,
		executor llm.ToolExecutor,
		maxIterations int,
	) (string, error)
}

// FSMEngine coordinates durable workflow execution.
type FSMEngine interface {
	RunToolLoop(ctx context.Context, req fsm.ToolLoopRequest) (*fsm.ToolLoopResult, error)
}

// TrajectoryStoreProvider resolves isolated trajectory stores for chat sessions.
type TrajectoryStoreProvider interface {
	GetTrajectoryStore(ctx context.Context, chatID string, isDM bool) (*trajectory.SQLiteStore, error)
}

// Config configures the core Agent Engine.
type Config struct {
	DefaultModel  string
	MaxIterations int
	LockTimeout   time.Duration
}

// Dependencies contains the required and optional subsystems needed by the Engine.
type Dependencies struct {
	Config             Config
	LLMClient          LLMClient
	FSMEngine          FSMEngine
	SessionLocker      *SessionLocker
	Frontends          map[string]agentapi.Frontend
	TrajectoryStore    trajectory.Store
	TrajectoryProvider TrajectoryStoreProvider
	TrajectoryDelay    time.Duration
}

// Engine coordinates conversational turns, session concurrency, frontend binding, and tool execution.
type Engine struct {
	cfg           Config
	llmClient     LLMClient
	fsmMu         sync.RWMutex
	fsmEngine     FSMEngine
	sessionLocker *SessionLocker

	frontendsMu sync.RWMutex
	frontends   map[string]agentapi.Frontend

	trajectoryStore    trajectory.Store
	trajectoryProvider TrajectoryStoreProvider
	trajectoryDelay    time.Duration

	closed atomic.Bool
}

// NewEngine constructs an initialized Engine.
func NewEngine(deps Dependencies) (*Engine, error) {
	locker := deps.SessionLocker
	if locker == nil {
		locker = NewSessionLocker()
	}

	frontends := make(map[string]agentapi.Frontend)
	for id, fe := range deps.Frontends {
		if strings.TrimSpace(id) == "" || fe == nil {
			continue
		}
		frontends[strings.ToLower(strings.TrimSpace(id))] = fe
	}

	delay := deps.TrajectoryDelay
	if delay <= 0 {
		delay = 15 * time.Minute
	}

	return &Engine{
		cfg:                deps.Config,
		llmClient:          deps.LLMClient,
		fsmEngine:          deps.FSMEngine,
		sessionLocker:      locker,
		frontends:          frontends,
		trajectoryStore:    deps.TrajectoryStore,
		trajectoryProvider: deps.TrajectoryProvider,
		trajectoryDelay:    delay,
	}, nil
}

func (e *Engine) resolveTrajectoryStore(ctx context.Context, chatID string, isDM bool) trajectory.Store {
	if e == nil {
		return nil
	}
	if e.trajectoryStore != nil {
		return e.trajectoryStore
	}
	if e.trajectoryProvider != nil {
		tStore, err := e.trajectoryProvider.GetTrajectoryStore(ctx, chatID, isDM)
		if err == nil && tStore != nil {
			return tStore
		}
	}
	return nil
}

// RegisterFrontend registers or updates a frontend binding.
func (e *Engine) RegisterFrontend(id string, fe agentapi.Frontend) error {
	normID := strings.ToLower(strings.TrimSpace(id))
	if normID == "" {
		return errors.New("frontend ID cannot be empty")
	}
	if fe == nil {
		return errors.New("frontend implementation cannot be nil")
	}

	e.frontendsMu.Lock()
	defer e.frontendsMu.Unlock()
	e.frontends[normID] = fe
	return nil
}

// SetFSMEngine sets the durable FSM engine instance.
// It is protected by a mutex for thread-safety, but callers should typically invoke it
// during bootstrap before the engine begins accepting turns.
func (e *Engine) SetFSMEngine(fe FSMEngine) {
	e.fsmMu.Lock()
	defer e.fsmMu.Unlock()
	e.fsmEngine = fe
}

// DeliveryError indicates that turn execution succeeded, but delivery to the frontend failed.
type DeliveryError struct {
	Result agentapi.Result
	Err    error
}

func (e *DeliveryError) Error() string {
	return fmt.Sprintf("turn executed successfully, but delivery failed: %v", e.Err)
}

func (e *DeliveryError) Unwrap() error {
	return e.Err
}

// Run executes a single turn, implementing agentapi.TurnRunner.
func (e *Engine) Run(ctx context.Context, turn agentapi.Turn) (agentapi.Result, error) {
	if e == nil {
		return agentapi.Result{}, errors.New("engine is nil")
	}
	if e.closed.Load() {
		return agentapi.Result{}, errors.New("engine is closed")
	}

	if turn.Run.RunID == "" {
		turn.Run.RunID = uuid.NewString()
	}
	trajID := turn.Run.RunID

	// Preserve raw frontend provenance independently of legacy defaulting for routing/privacy gating.
	rawFeID := strings.ToLower(strings.TrimSpace(turn.Run.Session.FrontendID))
	feID := rawFeID
	if feID == "" {
		feID = "besedka"
		turn.Run.Session.FrontendID = feID
	}
	if turn.Run.Session.ScopeID == "" {
		turn.Run.Session.ScopeID = turn.Run.Session.SessionID
	}

	// Acquire per-session concurrency lock
	if e.sessionLocker != nil {
		timeout := e.cfg.LockTimeout
		if timeout <= 0 {
			timeout = 30 * time.Second
		}
		key := NormalizeSessionKey(turn.Run.Session)
		release, err := e.sessionLocker.TryAcquire(ctx, key, timeout)
		if err != nil {
			return agentapi.Result{}, fmt.Errorf("failed to acquire session lock: %w", err)
		}
		defer release()
	}

	// Lookup frontend
	e.frontendsMu.RLock()
	fe, ok := e.frontends[feID]
	e.frontendsMu.RUnlock()
	if !ok {
		return agentapi.Result{}, fmt.Errorf("unregistered frontend %q", feID)
	}

	// Bind frontend dependencies for this run
	bindings, err := fe.Bind(ctx, turn.Run)
	if err != nil {
		return agentapi.Result{}, fmt.Errorf("frontend %q bind failed: %w", feID, err)
	}

	// Extract user input and active knowledge provenance for trajectory recording
	var userInput string
	for i := len(turn.Messages) - 1; i >= 0; i-- {
		if turn.Messages[i].Role == openai.ChatMessageRoleUser {
			userInput = turn.Messages[i].Content
			break
		}
	}
	activeSkills, activeMemories, manifestJSON := extractTurnKnowledgeProvenance(ctx, turn.Run.Metadata, bindings.Tools)
	missingBesedkaManifest := strings.EqualFold(feID, "besedka") && !turn.Run.Session.IsDM && strings.TrimSpace(turn.Run.Metadata["context_manifest"]) == ""
	hasProtectedContext := len(activeSkills) > 0 || len(activeMemories) > 0 || metadataHasProtectedContext(turn.Run.Metadata) || missingBesedkaManifest

	trajStore := e.resolveTrajectoryStore(ctx, turn.Run.Session.SessionID, turn.Run.Session.IsDM)
	privacy, exportApproved := trajectory.DerivePrivacyLevel(turn.Run.Session.IsDM, userInput, turn.SystemPrompt, activeSkills)

	// Prepare messages without mutating input slice
	llmMsgs := make([]openai.ChatCompletionMessage, 0, len(turn.Messages)+2)
	if strings.TrimSpace(turn.SystemPrompt) != "" {
		llmMsgs = append(llmMsgs, openai.ChatCompletionMessage{
			Role:    openai.ChatMessageRoleSystem,
			Content: turn.SystemPrompt,
		})
	}
	llmMsgs = append(llmMsgs, turn.Messages...)

	// Defense-in-depth: Ensure message sequence never terminates with an assistant turn
	if len(llmMsgs) > 0 && llmMsgs[len(llmMsgs)-1].Role == openai.ChatMessageRoleAssistant {
		llmMsgs = append(llmMsgs, openai.ChatCompletionMessage{
			Role:    openai.ChatMessageRoleUser,
			Content: "Please continue.",
		})
	}

	model := turn.Run.Model
	if model == "" {
		model = e.cfg.DefaultModel
	}
	maxIterations := turn.Run.MaxIterations
	if maxIterations <= 0 {
		maxIterations = e.cfg.MaxIterations
		if maxIterations <= 0 {
			maxIterations = 10
		}
	}

	taskState := trajectory.FormatTaskStateWithProvenance(turn.SystemPrompt, manifestJSON, activeMemories, activeSkills)
	startPayload := trajectory.TurnStartPayload{
		RunID:           turn.Run.RunID,
		FrontendID:      feID,
		SessionID:       turn.Run.Session.SessionID,
		ScopeID:         turn.Run.Session.ScopeID,
		ActorID:         turn.Run.Actor.ID,
		Model:           model,
		ExecutionKind:   string(turn.Run.Kind),
		PrivacyLevel:    privacy,
		ExportApproved:  exportApproved,
		Generation:      1,
		Input:           userInput,
		TaskState:       taskState,
		ActiveSkills:    activeSkills,
		ActiveMemories:  activeMemories,
		ContextManifest: manifestJSON,
	}

	buildTerminalPayload := func(gen int, reason string, failed bool, finalReply string) trajectory.TurnTerminalPayload {
		curSkills, curMemories, _ := extractTurnKnowledgeProvenance(ctx, turn.Run.Metadata, bindings.Tools)
		return trajectory.TurnTerminalPayload{
			Generation:     gen,
			Reason:         reason,
			Failed:         failed,
			FinalReply:     finalReply,
			ActiveSkills:   trajectory.MergeVersionIDs(activeSkills, curSkills),
			ActiveMemories: trajectory.MergeVersionIDs(activeMemories, curMemories),
		}
	}

	if trajStore != nil {
		if startEv, evErr := trajectory.MakeTurnStartEvent(trajID, turn.Run.RunID, 1, startPayload); evErr == nil {
			_ = trajStore.RecordEvent(ctx, startEv)
		}
	}

	var result agentapi.Result
	var executed bool
	var runErr error

	disableFallback := turn.Run.Metadata != nil && turn.Run.Metadata["disable_volatile_fallback"] == "true"

	e.fsmMu.RLock()
	fsmEngine := e.fsmEngine
	e.fsmMu.RUnlock()

	// Acquire the run-level PrimaryLease once at the outer agent boundary so FSM execution
	// and any FSM-to-volatile fallback share the exact same immutable binding.
	turnCtx := ctx
	if routerClient, ok := e.llmClient.(*llm.Router); ok && routerClient != nil &&
		llm.PrimaryLeaseFromContext(turnCtx) == nil &&
		!strings.EqualFold(strings.TrimSpace(turn.Run.RequestedTier), llm.TierTeacher) {
		outerLease, leaseErr := routerClient.AcquirePrimaryLease(turnCtx, "")
		if leaseErr != nil {
			if trajStore != nil {
				termPayload := buildTerminalPayload(1, "primary_degraded", true, "")
				if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, 1, termPayload); evErr == nil {
					_ = trajStore.RecordEvent(ctx, termEv)
				}
				_ = trajStore.ReconcileTerminalRuns(ctx)
			}
			return agentapi.Result{}, leaseErr
		}
		defer outerLease.Release()
		turnCtx = llm.WithPrimaryLease(turnCtx, outerLease)
	}

	// 1. Primary execution via FSM Engine (durable tool loop)
	if fsmEngine != nil {
		var fsmProgObs fsm.ProgressObserver
		if bindings.Progress != nil {
			if po, ok := bindings.Progress.(fsm.ProgressObserver); ok {
				fsmProgObs = po
			}
		}

		var sourceMsgSeq *int64
		if turn.Run.Metadata != nil {
			if s, ok := turn.Run.Metadata["source_message_seq"]; ok && s != "" {
				if seq, err := strconv.ParseInt(s, 10, 64); err == nil && seq > 0 {
					sourceMsgSeq = &seq
				}
			}
		}

		fsmReq := fsm.ToolLoopRequest{
			RunID:                     turn.Run.RunID,
			ChatID:                    turn.Run.Session.SessionID,
			UserID:                    turn.Run.Actor.ID,
			IsDM:                      turn.Run.Session.IsDM,
			FrontendID:                feID,
			ScopeID:                   turn.Run.Session.ScopeID,
			ExecutionKind:             turn.Run.Kind,
			Model:                     model,
			Messages:                  llmMsgs,
			Toolset:                   bindings.Tools,
			MaxIterations:             maxIterations,
			SourceMessageSeq:          sourceMsgSeq,
			RequestedTier:             turn.Run.RequestedTier,
			CLIExplicitTier2:          turn.Run.CLIExplicitTier2,
			FrontendProvenanceMissing: rawFeID == "",
			HasProtectedContext:       hasProtectedContext,
			ProgressObserver:          fsmProgObs,
		}

		fsmRes, err := fsmEngine.RunToolLoop(turnCtx, fsmReq)
		if err == nil && fsmRes != nil {
			result = agentapi.Result{
				RunID:       fsmRes.RunID,
				Content:     fsmRes.Content,
				Iterations:  fsmRes.TotalIterations,
				Attachments: fsmRes.AgentAttachments,
				Actions:     fsmRes.Actions,
			}
			executed = true
			if trajStore != nil {
				termPayload := buildTerminalPayload(1, "completed", false, fsmRes.Content)
				if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, 1, termPayload); evErr == nil {
					_ = trajStore.RecordEvent(ctx, termEv)
				}
				_ = trajStore.ReconcileTerminalRuns(ctx)
			}
		} else {
			if ctx.Err() != nil {
				if trajStore != nil {
					cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 5*time.Second)
					termPayload := buildTerminalPayload(1, "cancelled", true, "")
					if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, 1, termPayload); evErr == nil {
						_ = trajStore.RecordEvent(cleanupCtx, termEv)
					}
					_ = trajStore.ReconcileTerminalRuns(cleanupCtx)
					cleanupCancel()
				}
				return agentapi.Result{}, ctx.Err()
			}
			runErr = err
			// Check if failure was a database persistence error (StoreError)
			var storeErr *fsm.StoreError
			if errors.As(err, &storeErr) {
				slog.Error("fsm tool loop persistence failure, blocking volatile fallback", "session", turn.Run.Session.SessionID, "error", err)
				if trajStore != nil {
					termPayload := buildTerminalPayload(1, "fsm_failed", true, "")
					if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, 1, termPayload); evErr == nil {
						_ = trajStore.RecordEvent(ctx, termEv)
					}
					_ = trajStore.ReconcileTerminalRuns(ctx)
				}
				return agentapi.Result{}, runErr
			}
			if errors.Is(err, llm.ErrRouteDenied) || errors.Is(err, llm.ErrTeacherUnavailable) || errors.Is(err, llm.ErrPrimaryDegraded) || errors.Is(err, llm.ErrDeploymentUnavailable) {
				slog.Warn("fsm tool loop blocked by routing policy or primary availability, blocking volatile fallback", "session", turn.Run.Session.SessionID, "error", err)
				if trajStore != nil {
					reason := "route_denied"
					if errors.Is(err, llm.ErrPrimaryDegraded) {
						reason = "primary_degraded"
					} else if errors.Is(err, llm.ErrDeploymentUnavailable) {
						reason = "deployment_unavailable"
					}
					termPayload := buildTerminalPayload(1, reason, true, "")
					if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, 1, termPayload); evErr == nil {
						_ = trajStore.RecordEvent(ctx, termEv)
					}
					_ = trajStore.ReconcileTerminalRuns(ctx)
				}
				return agentapi.Result{}, runErr
			}
			var timeoutErr *llm.TimeoutError
			isTimeout := errors.As(err, &timeoutErr)
			if disableFallback || isTimeout {
				slog.Warn("fsm tool loop execution failed", "session", turn.Run.Session.SessionID, "error", err)
				if trajStore != nil {
					reason := "fsm_failed"
					if isTimeout {
						reason = "timeout"
					}
					termPayload := buildTerminalPayload(1, reason, true, "")
					if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, 1, termPayload); evErr == nil {
						_ = trajStore.RecordEvent(ctx, termEv)
					}
					_ = trajStore.ReconcileTerminalRuns(ctx)
				}
				return agentapi.Result{}, runErr
			}
			slog.Warn("fsm tool loop execution failed, evaluating volatile fallback", "session", turn.Run.Session.SessionID, "error", err)
		}
	}

	fallbackGen := 2
	if fsmEngine == nil {
		fallbackGen = 1
	}

	// 2. Volatile execution fallback (or standalone when FSM is absent or failed)
	if !executed {
		if disableFallback && runErr != nil {
			return agentapi.Result{}, runErr
		}

		if e.llmClient == nil {
			if runErr != nil {
				return agentapi.Result{}, runErr
			}
			return agentapi.Result{}, errors.New("no execution engine or llm client available")
		}

		var reply string
		var rawExec *toolsetExecutor
		routerClient, _ := e.llmClient.(*llm.Router)
		volDispatchSeq := 0
		if trajStore != nil && routerClient != nil {
			if seqProvider, ok := trajStore.(interface {
				NextDispatchSeq(ctx context.Context, runID string) (int, error)
			}); ok {
				nextSeq, seqErr := seqProvider.NextDispatchSeq(ctx, turn.Run.RunID)
				if seqErr != nil {
					return agentapi.Result{}, fmt.Errorf("failed to allocate volatile route dispatch_seq: %w", seqErr)
				}
				if nextSeq > 0 {
					volDispatchSeq = nextSeq - 1
				}
			}
		}
		recordVolDecision := func(dCtx context.Context, phase string, attempt int, d llm.RouteDecision, resp *openai.ChatCompletionResponse, _ error) {
			if trajStore == nil {
				return
			}
			volDispatchSeq++
			recCtx := dCtx
			var cancel context.CancelFunc
			if dCtx.Err() != nil {
				recCtx, cancel = context.WithTimeout(context.Background(), 2*time.Second)
				defer cancel()
			}
			if ev, evErr := trajectory.MakeModelRouteEvent(trajID, turn.Run.RunID, fallbackGen, attempt, trajectory.ModelRoutePayload{
				DispatchSeq:    volDispatchSeq,
				Phase:          phase,
				Attempt:        attempt,
				FromTier:       d.FromTier,
				TargetTier:     d.TargetTier,
				SelectedTier:   d.SelectedTier,
				Model:          d.Model,
				AdapterID:      d.AdapterID,
				DeploymentID:   d.DeploymentID,
				ManifestSHA256: d.ManifestSHA256,
				Generation:     d.Generation,
				Reason:         d.Reason,
				Outcome:        d.Outcome,
				ErrorClass:     d.ErrorClass,
				LatencyMS:      d.LatencyMS,
			}); evErr == nil {
				_ = trajStore.RecordEvent(recCtx, ev)
			}
			if resp != nil && len(resp.Choices) > 0 {
				msg := resp.Choices[0].Message
				stepID := fmt.Sprintf("resp_vol_%s_seq%d", phase, volDispatchSeq)
				payload := trajectory.LLMResponsePayload{
					Content:          msg.Content,
					ReasoningContent: msg.ReasoningContent,
					ToolCalls:        msg.ToolCalls,
					DispatchSeq:      volDispatchSeq,
					Tier:             d.SelectedTier,
					Model:            d.Model,
					AdapterID:        d.AdapterID,
				}
				payload.ApplyUsage(resp.Usage)
				if ev, evErr := trajectory.MakeLLMResponseEventWithMeta(trajID, turn.Run.RunID, fallbackGen, attempt, phase, stepID, attempt, payload); evErr == nil {
					_ = trajStore.RecordEvent(recCtx, ev)
				}
			}
		}
		buildVolRoute := func() llm.RouteRequest {
			// On volatile fallback after FSM failure (fallbackGen == 2), conservatively pin to primary
			// instead of recomputing Teacher authorization or resetting durable privacy/escalation state.
			if fallbackGen >= 2 {
				return llm.RouteRequest{
					RequestedTier:      llm.TierPrimary,
					ActiveTier:         llm.TierPrimary,
					TargetTier:         llm.TierPrimary,
					FrontendID:         rawFeID,
					IsDM:               turn.Run.Session.IsDM,
					PrivacySensitivity: llm.SensitivityUnknown,
					Reason:             "volatile_fallback_primary_only",
				}
			}
			sens := llm.SensitivityUnknown
			if turn.Run.Session.IsDM || rawFeID == "" || !strings.EqualFold(rawFeID, "besedka") {
				sens = llm.SensitivityPrivate
			}
			reqTier := strings.ToLower(strings.TrimSpace(turn.Run.RequestedTier))
			if rawFeID == "" {
				reqTier = llm.TierPrimary
				sens = llm.SensitivityUnknown
			} else if reqTier == "" {
				reqTier = llm.TierAuto
			}
			authOrigin := ""
			if turn.Run.CLIExplicitTier2 && strings.EqualFold(rawFeID, "cli") && reqTier == llm.TierTeacher && routerClient != nil {
				authOrigin = routerClient.TeacherOrigin()
			}
			return llm.RouteRequest{
				RequestedTier:           reqTier,
				ActiveTier:              llm.TierPrimary,
				FrontendID:              rawFeID,
				IsDM:                    turn.Run.Session.IsDM,
				PrivacySensitivity:      sens,
				CLIExplicitTier2:        turn.Run.CLIExplicitTier2 && strings.EqualFold(rawFeID, "cli") && reqTier == llm.TierTeacher,
				AuthorizedTeacherOrigin: authOrigin,
			}
		}
		recordToollessFailure := func(reason string) {
			if trajStore != nil {
				termPayload := buildTerminalPayload(fallbackGen, reason, true, "")
				if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, fallbackGen, termPayload); evErr == nil {
					_ = trajStore.RecordEvent(ctx, termEv)
				}
				_ = trajStore.ReconcileTerminalRuns(ctx)
			}
		}

		volRoute := buildVolRoute()
		volCtx := turnCtx
		if routerClient != nil && llm.PrimaryLeaseFromContext(volCtx) == nil &&
			!strings.EqualFold(volRoute.RequestedTier, llm.TierTeacher) &&
			!strings.EqualFold(volRoute.TargetTier, llm.TierTeacher) {
			lease, leaseErr := routerClient.AcquirePrimaryLease(volCtx, "")
			if leaseErr != nil {
				recordToollessFailure("primary_degraded")
				return agentapi.Result{}, leaseErr
			}
			defer lease.Release()
			volCtx = llm.WithPrimaryLease(volCtx, lease)
			if b := lease.Binding(); b != nil && b.DeploymentID != "" {
				volRoute.PinnedDeploymentID = b.DeploymentID
			}
		} else if outer := llm.PrimaryLeaseFromContext(volCtx); outer != nil {
			if b := outer.Binding(); b != nil && b.DeploymentID != "" {
				volRoute.PinnedDeploymentID = b.DeploymentID
			}
		}

		if bindings.Tools != nil {
			defs, defErr := bindings.Tools.Definitions(ctx)
			if defErr != nil {
				return agentapi.Result{}, fmt.Errorf("failed to retrieve tool definitions: %w", defErr)
			}

			if len(defs) > 0 {
				openaiTools := make([]openai.Tool, 0, len(defs))
				for _, d := range defs {
					openaiTools = append(openaiTools, d.Schema)
				}
				rawExec = &toolsetExecutor{toolset: bindings.Tools}
				recExecutor := &recordingExecutor{
					inner:     rawExec,
					trajStore: trajStore,
					trajID:    trajID,
					runID:     turn.Run.RunID,
					gen:       fallbackGen,
				}
				if routerClient != nil {
					prevAttachCount := 0
					reply, err = routerClient.GenerateRoutedChatResponseWithToolLoop(volCtx, llmMsgs, openaiTools, recExecutor, maxIterations, volRoute, llm.VolatileRouteHooks{
						OnDecision: recordVolDecision,
						OnToolExecuted: func(_ context.Context, toolName string, _ string, _ error) bool {
							newCount := len(rawExec.Attachments())
							hasNewAttachment := newCount > prevAttachCount
							prevAttachCount = newCount
							return hasNewAttachment || fsm.ToolResultMayIntroducePrivateData(toolName, nil)
						},
					})
				} else {
					reply, err = e.llmClient.GenerateChatResponseWithToolLoop(ctx, llmMsgs, openaiTools, recExecutor, maxIterations)
				}
				if err != nil {
					recordToollessFailure("volatile_failed")
					return agentapi.Result{}, fmt.Errorf("volatile tool loop failed: %w", err)
				}
			} else {
				if routerClient != nil {
					resp, dec, callErr := routerClient.CreateRoutedChatCompletion(volCtx, openai.ChatCompletionRequest{
						Model:    model,
						Messages: llmMsgs,
					}, volRoute)
					recordVolDecision(volCtx, "loop", 1, dec, resp, callErr)
					if callErr != nil {
						err = callErr
					} else if resp != nil && len(resp.Choices) > 0 {
						reply = resp.Choices[0].Message.Content
					}
				} else {
					reply, err = e.llmClient.GenerateChatResponse(ctx, llmMsgs)
				}
				if err != nil {
					recordToollessFailure("volatile_failed")
					return agentapi.Result{}, fmt.Errorf("llm completion failed: %w", err)
				}
			}
		} else {
			if routerClient != nil {
				resp, dec, callErr := routerClient.CreateRoutedChatCompletion(volCtx, openai.ChatCompletionRequest{
					Model:    model,
					Messages: llmMsgs,
				}, volRoute)
				recordVolDecision(volCtx, "loop", 1, dec, resp, callErr)
				if callErr != nil {
					err = callErr
				} else if resp != nil && len(resp.Choices) > 0 {
					reply = resp.Choices[0].Message.Content
				}
			} else {
				reply, err = e.llmClient.GenerateChatResponse(ctx, llmMsgs)
			}
			if err != nil {
				recordToollessFailure("volatile_failed")
				return agentapi.Result{}, fmt.Errorf("llm completion failed: %w", err)
			}
		}

		result = agentapi.Result{
			RunID:      turn.Run.RunID,
			Content:    reply,
			Iterations: 1,
		}
		if rawExec != nil {
			result.Attachments = rawExec.Attachments()
			result.Actions = rawExec.Actions()
		}

		if trajStore != nil {
			termPayload := buildTerminalPayload(fallbackGen, "completed", false, reply)
			if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, fallbackGen, termPayload); evErr == nil {
				_ = trajStore.RecordEvent(ctx, termEv)
			}
			_ = trajStore.ReconcileTerminalRuns(ctx)
		}
	}

	finalGen := 1
	if !executed {
		finalGen = 2
	}
	if fsmEngine == nil {
		finalGen = 1
	}

	// 3. Frontend delivery under session lock
	if turn.Deliver && fe != nil {
		deliverCtx := ctx
		if _, hasDeadline := ctx.Deadline(); !hasDeadline {
			var cancel context.CancelFunc
			deliverCtx, cancel = context.WithTimeout(ctx, 30*time.Second)
			defer cancel()
		}

		comp := agentapi.Completion{
			Run:    turn.Run,
			Result: result,
			Status: agentapi.RunCompleted,
		}
		if deliverErr := fe.Deliver(deliverCtx, comp); deliverErr != nil {
			if trajStore != nil {
				termPayload := buildTerminalPayload(finalGen, "delivery_failed", true, result.Content)
				if termEv, evErr := trajectory.MakeTurnTerminalEvent(trajID, turn.Run.RunID, finalGen, termPayload, "delivery"); evErr == nil {
					_ = trajStore.RecordEvent(deliverCtx, termEv)
				}
				_ = trajStore.ReconcileTerminalRuns(deliverCtx)
			}
			return result, &DeliveryError{
				Result: result,
				Err:    deliverErr,
			}
		}
	}

	return result, nil
}

func extractTurnKnowledgeProvenance(
	ctx context.Context,
	metadata map[string]string,
	toolset agentapi.Toolset,
) (skills []string, memories []string, manifestJSON json.RawMessage) {
	var metaSkills, metaMemories []string
	var manifestSkills, manifestMemories []string

	if metadata != nil {
		if s := strings.TrimSpace(metadata["active_skills"]); s != "" {
			metaSkills = strings.Split(s, ",")
		}
		if m := strings.TrimSpace(metadata["active_memories"]); m != "" {
			metaMemories = strings.Split(m, ",")
		}
		if rawManifest := strings.TrimSpace(metadata["context_manifest"]); rawManifest != "" && json.Valid([]byte(rawManifest)) {
			manifestJSON = json.RawMessage(rawManifest)
			var parsed chatcontext.AssemblyManifest
			if err := json.Unmarshal(manifestJSON, &parsed); err == nil {
				manifestSkills = parsed.SkillVersions
				manifestMemories = parsed.MemoryVersions
			}
		}
	}

	var ctxSkills, ctxMemories []string
	if sess, ok := tools.ChatSessionFromContext(ctx); ok && sess.KnowledgeBudget != nil {
		ctxSkills = sess.KnowledgeBudget.LoadedSkillVersions()
		ctxMemories = sess.KnowledgeBudget.LoadedMemoryVersions()
	}

	var boundSkills, boundMemories []string
	if budget := tools.ExtractKnowledgeBudget(toolset); budget != nil {
		boundSkills = budget.LoadedSkillVersions()
		boundMemories = budget.LoadedMemoryVersions()
	}

	skills = trajectory.MergeVersionIDs(metaSkills, manifestSkills, ctxSkills, boundSkills)
	memories = trajectory.MergeVersionIDs(metaMemories, manifestMemories, ctxMemories, boundMemories)
	return skills, memories, manifestJSON
}

func metadataHasProtectedContext(metadata map[string]string) bool {
	if metadata == nil {
		return false
	}
	if strings.EqualFold(strings.TrimSpace(metadata["has_attachments"]), "true") {
		return true
	}
	rawManifest := strings.TrimSpace(metadata["context_manifest"])
	if rawManifest == "" {
		return false
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(rawManifest), &obj); err != nil || len(obj) == 0 {
		return true
	}
	var parsed chatcontext.AssemblyManifest
	if err := json.Unmarshal([]byte(rawManifest), &parsed); err != nil {
		return true
	}
	if parsed.HasProtectedContext() {
		return true
	}
	// Require all three non-null structural object fields emitted by Assembler.Assemble; otherwise fail closed.
	for _, key := range []string{"ring_buffer", "budgets", "usage"} {
		raw, ok := obj[key]
		if !ok {
			return true
		}
		trimmed := strings.TrimSpace(string(raw))
		if len(trimmed) < 2 || trimmed[0] != '{' || trimmed[len(trimmed)-1] != '}' {
			return true
		}
	}
	return false
}

type recordingExecutor struct {
	inner     llm.ToolExecutor
	trajStore trajectory.Store
	trajID    string
	runID     string
	gen       int
	mu        sync.Mutex
	stepIndex int
}

func (r *recordingExecutor) Execute(ctx context.Context, name string, argsJSON string) (string, error) {
	startTime := time.Now()
	res, err := r.inner.Execute(ctx, name, argsJSON)
	durationMs := time.Since(startTime).Milliseconds()

	if r.trajStore != nil {
		r.mu.Lock()
		idx := r.stepIndex
		r.stepIndex++
		r.mu.Unlock()

		exitCode := 0
		obs := res
		if err != nil {
			exitCode = 1
			obs = err.Error()
		} else if parsed := trajectory.ParseExitCode(res); parsed != nil {
			exitCode = *parsed
		}

		step := trajectory.Step{
			Index:       idx,
			Iteration:   1,
			Attempt:     1,
			Action:      name,
			ActionArgs:  json.RawMessage(argsJSON),
			Observation: obs,
			ExitCode:    &exitCode,
			DurationMs:  durationMs,
		}
		stepID := fmt.Sprintf("step_vol_%d", idx)
		if ev, evErr := trajectory.MakeToolAttemptEvent(r.trajID, r.runID, r.gen, 1, "loop", stepID, 1, step); evErr == nil {
			_ = r.trajStore.RecordEvent(ctx, ev)
		}
	}
	return res, err
}

func (r *recordingExecutor) ShouldStopLoop() (string, bool) {
	if stopper, ok := r.inner.(interface{ ShouldStopLoop() (string, bool) }); ok {
		return stopper.ShouldStopLoop()
	}
	return "", false
}

// Close gracefully closes the engine.
func (e *Engine) Close() error {
	e.closed.Store(true)
	return nil
}

type toolsetExecutor struct {
	toolset     agentapi.Toolset
	mu          sync.Mutex
	attachments []agentapi.Attachment
	seenAtts    map[string]bool
	actions     []agentapi.Action
	stopReply   string
	shouldStop  bool
}

func (e *toolsetExecutor) Execute(ctx context.Context, name string, argsJSON string) (string, error) {
	res, err := e.toolset.Execute(ctx, agentapi.ToolCall{
		Name:      name,
		Arguments: argsJSON,
	})
	if len(res.Attachments) > 0 || len(res.Actions) > 0 {
		e.mu.Lock()
		if len(res.Attachments) > 0 {
			if e.seenAtts == nil {
				e.seenAtts = make(map[string]bool)
			}
			for _, att := range res.Attachments {
				if !e.seenAtts[att.ID] {
					e.seenAtts[att.ID] = true
					e.attachments = append(e.attachments, att)
				}
			}
		}
		if len(res.Actions) > 0 {
			e.actions = append(e.actions, res.Actions...)
			if err == nil && !e.shouldStop {
				if promptMsg, ok := agentapi.ExtractInteractivePromptMessage(res.Actions); ok {
					e.stopReply = promptMsg
					e.shouldStop = true
				}
			}
		}
		e.mu.Unlock()
	}
	if err != nil {
		return "", err
	}
	return res.Content, nil
}

func (e *toolsetExecutor) ShouldStopLoop() (string, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.stopReply, e.shouldStop
}

func (e *toolsetExecutor) Attachments() []agentapi.Attachment {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.attachments) == 0 {
		return nil
	}
	out := make([]agentapi.Attachment, len(e.attachments))
	copy(out, e.attachments)
	return out
}

func (e *toolsetExecutor) Actions() []agentapi.Action {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.actions) == 0 {
		return nil
	}
	out := make([]agentapi.Action, len(e.actions))
	copy(out, e.actions)
	return out
}
