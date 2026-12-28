package fsm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"bob/internal/agentapi"
	"bob/internal/config"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
)

const (
	escalationReasonProviderError   = "escalate_provider_error"
	escalationReasonMalformedOutput = "escalate_malformed_output"
	escalationReasonStall           = "escalate_stall"
)

// ToolResultMayIntroducePrivateData returns true unless toolName is on the explicit verified-public
// allowlist and produced no attachments. Unclassified tools fail closed as private.
func ToolResultMayIntroducePrivateData(toolName string, res *agentapi.ToolResult) bool {
	if res != nil && len(res.Attachments) > 0 {
		return true
	}
	switch strings.ToLower(strings.TrimSpace(toolName)) {
	case "web_search", "web_fetch":
		return false
	default:
		return true
	}
}

func isLegacyUnroutedRun(run *FSMRun) bool {
	return run != nil && strings.TrimSpace(run.RequestedTier) == "" && strings.TrimSpace(run.ActiveTier) == ""
}

func initialPrivacySensitivity(req ToolLoopRequest, frontendID string) string {
	normFE := strings.ToLower(strings.TrimSpace(frontendID))
	if req.IsDM || normFE != "besedka" || req.HasProtectedContext {
		return llm.SensitivityPrivate
	}
	for _, msg := range req.Messages {
		if len(msg.MultiContent) > 0 {
			return llm.SensitivityPrivate
		}
		if strings.Contains(strings.ToLower(msg.Content), "[attachment:") {
			return llm.SensitivityPrivate
		}
	}
	return llm.SensitivityPublic
}

func (r *ToolLoopRunner) routerClient() *llm.Router {
	if r == nil {
		return nil
	}
	router, _ := r.llmClient.(*llm.Router)
	return router
}

func (r *ToolLoopRunner) buildRouteRequest(run *FSMRun, phase, targetTier, reason string) llm.RouteRequest {
	requested := strings.ToLower(strings.TrimSpace(run.RequestedTier))
	active := strings.ToLower(strings.TrimSpace(run.ActiveTier))
	if isLegacyUnroutedRun(run) {
		requested = llm.TierPrimary
		active = llm.TierPrimary
		targetTier = llm.TierPrimary
	}
	if active == "" {
		active = llm.TierPrimary
	}
	if targetTier == "" {
		targetTier = active
	}
	privacy := strings.ToLower(strings.TrimSpace(run.PrivacySensitivity))
	if privacy == "" {
		privacy = llm.SensitivityUnknown
	}
	cliExplicit := strings.EqualFold(run.FrontendID, "cli") && requested == llm.TierTeacher

	return llm.RouteRequest{
		RequestedTier:           requested,
		ActiveTier:              active,
		TargetTier:              targetTier,
		Phase:                   phase,
		Reason:                  reason,
		FrontendID:              run.FrontendID,
		IsDM:                    run.IsDM,
		PrivacySensitivity:      privacy,
		CLIExplicitTier2:        cliExplicit,
		AuthorizedTeacherOrigin: run.AuthorizedTeacherOrigin,
		PinnedDeploymentID:      run.DeploymentID,
	}
}

func recordModelRoute(ctx context.Context, store *Store, run *FSMRun, phase string, attempt int, seq int, dec llm.RouteDecision) error {
	if store == nil || run == nil || seq <= 0 {
		return nil
	}
	fromTier := dec.FromTier
	if fromTier == "" {
		fromTier = run.ActiveTier
	}
	targetTier := dec.TargetTier
	if targetTier == "" {
		targetTier = dec.SelectedTier
	}
	ev, err := trajectory.MakeModelRouteEvent(run.ID, run.ID, 1, run.Iteration, trajectory.ModelRoutePayload{
		DispatchSeq:    seq,
		Phase:          phase,
		Attempt:        attempt,
		FromTier:       fromTier,
		TargetTier:     targetTier,
		SelectedTier:   dec.SelectedTier,
		Model:          dec.Model,
		AdapterID:      dec.AdapterID,
		DeploymentID:   dec.DeploymentID,
		ManifestSHA256: dec.ManifestSHA256,
		Generation:     dec.Generation,
		Reason:         dec.Reason,
		Outcome:        dec.Outcome,
		ErrorClass:     dec.ErrorClass,
		LatencyMS:      dec.LatencyMS,
	})
	if err != nil {
		return fmt.Errorf("failed to build model_route event: %w", err)
	}
	recCtx := ctx
	var cancel context.CancelFunc
	if ctx.Err() != nil {
		recCtx, cancel = context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
	}
	if recErr := store.RecordEvent(recCtx, ev); recErr != nil {
		return fmt.Errorf("failed to persist model_route event: %w", recErr)
	}
	return nil
}

type dispatchResult struct {
	resp        *openai.ChatCompletionResponse
	decision    llm.RouteDecision
	dispatchSeq int
	attempt     int
}

func (r *ToolLoopRunner) dispatchSingle(
	ctx context.Context,
	run *FSMRun,
	store *Store,
	req openai.ChatCompletionRequest,
	phase string,
	attempt int,
	fromTier string,
	targetTier string,
	reason string,
) (dispatchResult, error) {
	router := r.routerClient()
	if router == nil {
		resp, err := r.llmClient.CreateChatCompletion(ctx, req)
		return dispatchResult{resp: resp, attempt: attempt}, err
	}

	seq := 0
	if store != nil {
		nextSeq, seqErr := store.NextDispatchSeq(ctx, run.ID)
		if seqErr != nil {
			return dispatchResult{attempt: attempt}, fmt.Errorf("failed to allocate route dispatch_seq: %w", seqErr)
		}
		seq = nextSeq
	}

	routeReq := r.buildRouteRequest(run, phase, targetTier, reason)

	// Fail-closed auditability for Tier 2: require an audit store and persist an immutable
	// pending intent record BEFORE issuing any remote teacher transmission so a crash or DB
	// error never hides egress.
	if evalDec, evalErr := router.EvaluateRoute(routeReq); evalErr == nil && evalDec.SelectedTier == llm.TierTeacher {
		if fromTier != "" {
			evalDec.FromTier = fromTier
		}
		evalDec.Outcome = "pending"
		evalDec.Reason = reason
		if store == nil {
			return dispatchResult{decision: evalDec, dispatchSeq: seq, attempt: attempt}, errors.New("refusing tier2 dispatch without audit store")
		}
		if recErr := recordModelRoute(ctx, store, run, phase, attempt, seq, evalDec); recErr != nil {
			return dispatchResult{decision: evalDec, dispatchSeq: seq, attempt: attempt}, fmt.Errorf("refusing tier2 dispatch without audit record: %w", recErr)
		}
		nextSeq, seqErr := store.NextDispatchSeq(ctx, run.ID)
		if seqErr != nil {
			return dispatchResult{decision: evalDec, dispatchSeq: seq, attempt: attempt}, fmt.Errorf("failed to allocate outcome route dispatch_seq: %w", seqErr)
		}
		seq = nextSeq
	}

	resp, dec, err := router.CreateRoutedChatCompletion(ctx, req, routeReq)
	if fromTier != "" {
		dec.FromTier = fromTier
	}
	if recErr := recordModelRoute(ctx, store, run, phase, attempt, seq, dec); recErr != nil {
		if dec.SelectedTier == llm.TierTeacher || strings.EqualFold(routeReq.TargetTier, llm.TierTeacher) {
			return dispatchResult{resp: resp, decision: dec, dispatchSeq: seq, attempt: attempt}, errors.Join(err, recErr)
		}
		slog.Warn("failed to persist tier1 model_route event", "run_id", run.ID, "phase", phase, "error", recErr)
	}

	// Mid-turn privacy demotion: if an auto-escalated run is now denied Tier 2,
	// persist demotion to primary and resume locally on Tier 1.
	if err != nil && errors.Is(err, llm.ErrRouteDenied) &&
		strings.EqualFold(routeReq.TargetTier, llm.TierTeacher) &&
		!strings.EqualFold(strings.TrimSpace(run.RequestedTier), llm.TierTeacher) &&
		!isLegacyUnroutedRun(run) {
		run.ActiveTier = llm.TierPrimary
		if store != nil {
			if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
				return dispatchResult{decision: dec, dispatchSeq: seq, attempt: attempt}, errors.Join(err, updateErr)
			}
		}
		fallbackSeq := 0
		if store != nil {
			nextSeq, seqErr := store.NextDispatchSeq(ctx, run.ID)
			if seqErr != nil {
				return dispatchResult{decision: dec, dispatchSeq: seq, attempt: attempt}, fmt.Errorf("failed to allocate fallback route dispatch_seq: %w", seqErr)
			}
			fallbackSeq = nextSeq
		}
		fallbackReq := r.buildRouteRequest(run, phase, llm.TierPrimary, "privacy_fallback_primary")
		resp, dec, err = router.CreateRoutedChatCompletion(ctx, req, fallbackReq)
		dec.FromTier = llm.TierPrimary
		if recErr := recordModelRoute(ctx, store, run, phase, attempt, fallbackSeq, dec); recErr != nil {
			slog.Warn("failed to persist tier1 fallback model_route event", "run_id", run.ID, "phase", phase, "error", recErr)
		}
		return dispatchResult{resp: resp, decision: dec, dispatchSeq: fallbackSeq, attempt: attempt}, err
	}

	return dispatchResult{resp: resp, decision: dec, dispatchSeq: seq, attempt: attempt}, err
}

func (r *ToolLoopRunner) tryEscalateToTeacher(ctx context.Context, run *FSMRun, store *Store, phase string, attempt int, reason string) (bool, error) {
	router := r.routerClient()
	if router == nil || ctx.Err() != nil {
		return false, nil
	}
	if router.Mode() != config.RouterModeAuto || isLegacyUnroutedRun(run) {
		return false, nil
	}
	reqTier := strings.ToLower(strings.TrimSpace(run.RequestedTier))
	if reqTier == llm.TierPrimary || reqTier == llm.TierTeacher {
		return false, nil
	}
	if strings.EqualFold(strings.TrimSpace(run.ActiveTier), llm.TierTeacher) {
		return false, nil
	}
	if run.EscalationCount >= 1 {
		return false, nil
	}
	if run.MaxIterations > 0 && run.Iteration >= run.MaxIterations {
		return false, nil
	}

	routeReq := r.buildRouteRequest(run, phase, llm.TierTeacher, reason)
	dec, err := router.EvaluateRoute(routeReq)
	if err != nil {
		if store != nil {
			nextSeq, seqErr := store.NextDispatchSeq(ctx, run.ID)
			if seqErr != nil {
				return false, fmt.Errorf("failed to allocate denied route dispatch_seq: %w", seqErr)
			}
			if recErr := recordModelRoute(ctx, store, run, phase, attempt, nextSeq, dec); recErr != nil {
				return false, recErr
			}
		}
		return false, nil
	}

	// Persist escalation BEFORE issuing the teacher dispatch.
	run.ActiveTier = llm.TierTeacher
	run.EscalationCount++
	run.EscalationReason = reason
	if store != nil {
		if updateErr := store.UpdateRun(ctx, run); updateErr != nil {
			return false, updateErr
		}
	}
	return true, nil
}

func (r *ToolLoopRunner) requestRoutedAssistantTurn(
	ctx context.Context,
	run *FSMRun,
	store *Store,
	req openai.ChatCompletionRequest,
	phase string,
) (dispatchResult, error) {
	baseReq := req
	attempt := 1
	targetTier := strings.ToLower(strings.TrimSpace(run.ActiveTier))
	if targetTier == "" || isLegacyUnroutedRun(run) {
		targetTier = llm.TierPrimary
	}
	initialFromTier := targetTier
	initialReason := "default"
	if targetTier == llm.TierTeacher && run.EscalationCount > 0 && store != nil {
		dispatchedTier2, checkErr := store.HasDispatchedTier(ctx, run.ID, llm.TierTeacher)
		if checkErr == nil && !dispatchedTier2 {
			initialFromTier = llm.TierPrimary
			if run.EscalationReason != "" {
				initialReason = run.EscalationReason
			}
		} else {
			initialReason = "sticky_escalated"
		}
	}

	res, err := r.dispatchSingle(ctx, run, store, baseReq, phase, attempt, initialFromTier, targetTier, initialReason)
	if err != nil {
		if ctx.Err() != nil {
			return res, err
		}
		// Trigger 1: exhausted retryable Tier 1 provider error while run context still has deadline.
		if targetTier == llm.TierPrimary && errors.Is(err, llm.ErrExhaustedRetryableProvider) {
			escalated, escErr := r.tryEscalateToTeacher(ctx, run, store, phase, attempt+1, escalationReasonProviderError)
			if escErr != nil {
				return res, escErr
			}
			if escalated {
				attempt++
				return r.dispatchTeacherWithRepair(ctx, run, store, baseReq, phase, attempt, escalationReasonProviderError)
			}
			return res, err
		}
		// Trigger 2a: zero-choice response enters repair path rather than failing immediately.
		if !errors.Is(err, llm.ErrNoChoices) {
			return res, err
		}
	}

	if err == nil && res.resp == nil {
		return res, errors.New("llm returned no response")
	}

	retryHint := ""
	if errors.Is(err, llm.ErrNoChoices) {
		retryHint = "The previous response was empty. Provide a concise visible answer or valid structured tool call."
	} else if res.resp != nil && len(res.resp.Choices) > 0 {
		msg := res.resp.Choices[0].Message
		// Explicit structured refusal is never retried or escalated, even if paired with malformed tool calls.
		if strings.TrimSpace(msg.Refusal) != "" {
			return res, nil
		}
		retryHint = assistantTurnRetryHint(msg, baseReq.Tools)
	} else {
		return res, nil
	}

	if retryHint == "" {
		return res, nil
	}

	// Single existing repair attempt on the current tier.
	attempt++
	repairReq := baseReq
	retryMessages := append([]openai.ChatCompletionMessage(nil), baseReq.Messages...)
	repairReq.Messages = append(retryMessages, openai.ChatCompletionMessage{
		Role: openai.ChatMessageRoleUser, Content: retryHint,
	})
	repairTier := targetTier
	if res.decision.SelectedTier != "" {
		repairTier = res.decision.SelectedTier
	}
	res, err = r.dispatchSingle(ctx, run, store, repairReq, "repair", attempt, repairTier, repairTier, "repair_retry")
	if err != nil {
		if ctx.Err() != nil {
			return res, err
		}
		if repairTier == llm.TierPrimary && errors.Is(err, llm.ErrExhaustedRetryableProvider) {
			escalated, escErr := r.tryEscalateToTeacher(ctx, run, store, phase, attempt+1, escalationReasonProviderError)
			if escErr != nil {
				return res, escErr
			}
			if escalated {
				attempt++
				return r.dispatchTeacherWithRepair(ctx, run, store, baseReq, phase, attempt, escalationReasonProviderError)
			}
			return res, err
		}
		if !errors.Is(err, llm.ErrNoChoices) {
			return res, err
		}
	}
	if err == nil && res.resp == nil {
		return res, errors.New("llm returned no response")
	}

	stillBad := errors.Is(err, llm.ErrNoChoices)
	if !stillBad && res.resp != nil && len(res.resp.Choices) > 0 {
		msg := res.resp.Choices[0].Message
		if strings.TrimSpace(msg.Refusal) != "" {
			return res, nil
		}
		stillBad = assistantTurnRetryHint(msg, baseReq.Tools) != ""
	}
	if !stillBad {
		return res, nil
	}

	// Trigger 2b: repeated empty/zero-choice/malformed output after repair attempt.
	if repairTier == llm.TierPrimary {
		escalated, escErr := r.tryEscalateToTeacher(ctx, run, store, phase, attempt+1, escalationReasonMalformedOutput)
		if escErr != nil {
			return res, escErr
		}
		if escalated {
			attempt++
			return r.dispatchTeacherWithRepair(ctx, run, store, baseReq, phase, attempt, escalationReasonMalformedOutput)
		}
	}

	if errors.Is(err, llm.ErrNoChoices) {
		return res, fmt.Errorf("llm returned empty choices after retry: %w", llm.ErrNoChoices)
	}
	return res, errors.New("llm returned another empty or malformed response after retry")
}

func (r *ToolLoopRunner) dispatchTeacherWithRepair(
	ctx context.Context,
	run *FSMRun,
	store *Store,
	baseReq openai.ChatCompletionRequest,
	phase string,
	attempt int,
	reason string,
) (dispatchResult, error) {
	res, err := r.dispatchSingle(ctx, run, store, baseReq, phase, attempt, llm.TierPrimary, llm.TierTeacher, reason)
	if err != nil {
		if ctx.Err() != nil || !errors.Is(err, llm.ErrNoChoices) {
			return res, err
		}
	}
	if err == nil && res.resp == nil {
		return res, errors.New("llm returned no response")
	}

	retryHint := ""
	if errors.Is(err, llm.ErrNoChoices) {
		retryHint = "The previous response was empty. Provide a concise visible answer or valid structured tool call."
	} else if res.resp != nil && len(res.resp.Choices) > 0 {
		msg := res.resp.Choices[0].Message
		if strings.TrimSpace(msg.Refusal) != "" {
			return res, nil
		}
		retryHint = assistantTurnRetryHint(msg, baseReq.Tools)
	} else {
		return res, fmt.Errorf("llm returned empty choices: %w", llm.ErrNoChoices)
	}
	if retryHint == "" {
		return res, nil
	}

	attempt++
	repairReq := baseReq
	retryMessages := append([]openai.ChatCompletionMessage(nil), baseReq.Messages...)
	repairReq.Messages = append(retryMessages, openai.ChatCompletionMessage{
		Role: openai.ChatMessageRoleUser, Content: retryHint,
	})
	repairTier := llm.TierTeacher
	if res.decision.SelectedTier != "" {
		repairTier = res.decision.SelectedTier
	}
	res, err = r.dispatchSingle(ctx, run, store, repairReq, "repair", attempt, repairTier, repairTier, "repair_retry")
	if err != nil {
		if ctx.Err() != nil || !errors.Is(err, llm.ErrNoChoices) {
			return res, err
		}
	}
	if err == nil && res.resp == nil {
		return res, errors.New("llm returned no response")
	}

	stillBad := errors.Is(err, llm.ErrNoChoices)
	if !stillBad && res.resp != nil && len(res.resp.Choices) > 0 {
		msg := res.resp.Choices[0].Message
		if strings.TrimSpace(msg.Refusal) != "" {
			return res, nil
		}
		stillBad = assistantTurnRetryHint(msg, baseReq.Tools) != ""
	}
	if !stillBad {
		return res, nil
	}
	if errors.Is(err, llm.ErrNoChoices) {
		return res, fmt.Errorf("llm returned empty choices after retry: %w", llm.ErrNoChoices)
	}
	return res, errors.New("llm returned another empty or malformed response after retry")
}

func recordLLMResponseEvent(ctx context.Context, store *Store, run *FSMRun, phase string, msg openai.ChatCompletionMessage, toolCalls []openai.ToolCall, res dispatchResult) {
	if store == nil || run == nil {
		return
	}
	stepID := ""
	if res.dispatchSeq > 0 {
		stepID = fmt.Sprintf("resp_%s_seq%d", phase, res.dispatchSeq)
	}
	attempt := res.attempt
	if attempt <= 0 {
		attempt = 1
	}
	payload := trajectory.LLMResponsePayload{
		Content:          msg.Content,
		ReasoningContent: msg.ReasoningContent,
		ToolCalls:        toolCalls,
		DispatchSeq:      res.dispatchSeq,
		Tier:             res.decision.SelectedTier,
		Model:            res.decision.Model,
		AdapterID:        res.decision.AdapterID,
	}
	if res.resp != nil {
		payload.ApplyUsage(res.resp.Usage)
	}
	if ev, evErr := trajectory.MakeLLMResponseEventWithMeta(run.ID, run.ID, 1, run.Iteration, phase, stepID, attempt, payload); evErr == nil {
		_ = store.RecordEvent(ctx, ev)
	}
}
