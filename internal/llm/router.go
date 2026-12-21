package llm

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
)

const (
	TierPrimary = config.Tier1
	TierTeacher = config.Tier2
	TierAuto    = config.TierAuto

	SensitivityPublic   = "public"
	SensitivityPrivate  = "private"
	SensitivityInternal = "internal"
	SensitivityUnknown  = "unknown"

	RouteOutcomeSucceeded   = "succeeded"
	RouteOutcomeFailed      = "failed"
	RouteOutcomeDenied      = "denied"
	RouteOutcomeUnavailable = "unavailable"
)

var (
	// ErrRouteDenied indicates routing policy or privacy gating rejected the requested tier.
	ErrRouteDenied = errors.New("model route denied by policy or privacy gate")
	// ErrTeacherUnavailable indicates the requested Tier 2 teacher backend is not configured.
	ErrTeacherUnavailable = errors.New("tier2 teacher backend is unavailable")
	// ErrExhaustedRetryableProvider indicates a provider failed after exhausting retryable transport/provider retries.
	ErrExhaustedRetryableProvider = errors.New("provider exhausted retryable errors")
)

// RouteRequest captures typed routing intent, runtime state, and privacy context for one dispatch.
type RouteRequest struct {
	RequestedTier           string
	ActiveTier              string
	TargetTier              string
	Phase                   string
	Reason                  string
	FrontendID              string
	IsDM                    bool
	PrivacySensitivity      string
	CLIExplicitTier2        bool
	AuthorizedTeacherOrigin string
	IsCompaction            bool
}

// RouteDecision captures the auditable outcome of a single routing evaluation and dispatch.
type RouteDecision struct {
	FromTier        string
	TargetTier      string
	SelectedTier    string
	Model           string
	AdapterID       string
	TeacherOrigin   string
	Reason          string
	Outcome         string
	ErrorClass      string
	AttemptedRemote bool
	Blocked         bool
	LatencyMS       int64
}

// RoutedClient executes one logical provider dispatch with explicit tier routing and privacy enforcement.
type RoutedClient interface {
	CreateRoutedChatCompletion(
		ctx context.Context,
		req openai.ChatCompletionRequest,
		route RouteRequest,
	) (*openai.ChatCompletionResponse, RouteDecision, error)
}

// RouteObserverFunc receives the RouteDecision produced by each logical dispatch attempt.
type RouteObserverFunc func(ctx context.Context, phase string, attempt int, decision RouteDecision, resp *openai.ChatCompletionResponse, err error)

// VolatileRouteHooks carries optional callbacks for routed volatile tool loops.
type VolatileRouteHooks struct {
	OnDecision     RouteObserverFunc
	OnToolExecuted func(ctx context.Context, toolName string, result string, execErr error) (promotePrivate bool)
}

// Router wraps primary (Tier 1) and optional teacher (Tier 2) LLM clients without embedding *Client,
// enforcing override precedence and strict privacy gating on every logical dispatch.
type Router struct {
	primary          *Client
	teacher          *Client
	primaryModel     string
	primaryAdapterID string
	primaryOrigin    string
	teacherModel     string
	teacherOrigin    string
	mode             string
	allowPrivate     bool
	escalateOnStall  bool
}

// NewRouter builds a Router from explicit primary and optional teacher clients.
func NewRouter(cfg *config.Config, primary *Client, teacher *Client) (*Router, error) {
	if primary == nil {
		return nil, errors.New("primary LLM client is required")
	}
	mode := config.DefaultRouterMode
	var (
		primaryModel     string
		primaryAdapterID string
		primaryOrigin    string
		teacherModel     string
		teacherOrigin    string
		allowPrivate     bool
		escalateOnStall  bool
	)
	if cfg != nil {
		rawMode := strings.ToLower(strings.TrimSpace(cfg.RouterMode))
		if rawMode != "" {
			if err := config.ValidateRouterMode(rawMode); err != nil {
				return nil, err
			}
			mode = rawMode
		}
		allowPrivate = cfg.RouterAllowPrivate
		escalateOnStall = cfg.RouterEscalateOnStall
		primaryModel = strings.TrimSpace(cfg.OpenAIModel)
		if primaryModel == "" {
			primaryModel = strings.TrimSpace(cfg.GeminiModel)
		}
		primaryAdapterID = strings.TrimSpace(cfg.LLMAdapterID)
		primaryBase := strings.TrimSpace(cfg.OpenAIBaseURL)
		if primaryBase == "" {
			primaryBase = strings.TrimSpace(cfg.GeminiBaseURL)
		}
		if primaryBase != "" {
			if orig, err := config.NormalizeOrigin(primaryBase); err == nil {
				primaryOrigin = orig
			}
		}
		if teacher != nil {
			teacherModel = strings.TrimSpace(cfg.TeacherModel)
			if teacher.baseURL != "" {
				orig, err := config.NormalizeOrigin(teacher.baseURL)
				if err != nil {
					return nil, fmt.Errorf("invalid teacher client base URL origin: %w", err)
				}
				teacherOrigin = orig
			}
			cfgTeacherBase := strings.TrimSpace(cfg.TeacherBaseURL)
			if cfgTeacherBase == "" {
				cfgTeacherBase = primaryBase
			}
			if cfgTeacherBase != "" && teacherOrigin != "" {
				same, err := config.SameOrigin(cfgTeacherBase, teacher.baseURL)
				if err != nil || !same {
					return nil, errors.New("injected teacher client origin does not match configured teacher base URL")
				}
			} else if cfgTeacherBase != "" && teacherOrigin == "" {
				if orig, err := config.NormalizeOrigin(cfgTeacherBase); err == nil {
					teacherOrigin = orig
				}
			}
		}
	}
	if primaryModel == "" && primary.cfg != nil {
		primaryModel = strings.TrimSpace(primary.cfg.OpenAIModel)
	}
	if primaryOrigin == "" && primary.baseURL != "" {
		if orig, err := config.NormalizeOrigin(primary.baseURL); err == nil {
			primaryOrigin = orig
		}
	}
	if teacher != nil {
		if teacherModel == "" && teacher.cfg != nil {
			teacherModel = strings.TrimSpace(teacher.cfg.OpenAIModel)
		}
		if teacherOrigin == "" && teacher.baseURL != "" {
			if orig, err := config.NormalizeOrigin(teacher.baseURL); err == nil {
				teacherOrigin = orig
			}
		}
	}

	return &Router{
		primary:          primary,
		teacher:          teacher,
		primaryModel:     primaryModel,
		primaryAdapterID: primaryAdapterID,
		primaryOrigin:    primaryOrigin,
		teacherModel:     teacherModel,
		teacherOrigin:    teacherOrigin,
		mode:             mode,
		allowPrivate:     allowPrivate,
		escalateOnStall:  escalateOnStall,
	}, nil
}

// NewRouterFromConfig builds a Router using cfg and constructs an isolated teacher client when configured.
func NewRouterFromConfig(cfg *config.Config, primary *Client, httpClient *http.Client) (*Router, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}
	var teacher *Client
	if cfg.TeacherConfigured() {
		var err error
		teacher, _, err = NewTeacherClient(cfg, httpClient)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize teacher client: %w", err)
		}
	}
	return NewRouter(cfg, primary, teacher)
}

func (r *Router) Mode() string {
	if r == nil {
		return config.DefaultRouterMode
	}
	return r.mode
}

func (r *Router) AllowPrivate() bool {
	return r != nil && r.allowPrivate
}

func (r *Router) EscalateOnStall() bool {
	return r != nil && r.escalateOnStall
}

func (r *Router) PrimaryModel() string {
	if r == nil {
		return ""
	}
	return r.primaryModel
}

func (r *Router) PrimaryAdapterID() string {
	if r == nil {
		return ""
	}
	return r.primaryAdapterID
}

func (r *Router) TeacherModel() string {
	if r == nil {
		return ""
	}
	return r.teacherModel
}

func (r *Router) TeacherOrigin() string {
	if r == nil {
		return ""
	}
	return r.teacherOrigin
}

func (r *Router) TeacherConfigured() bool {
	return r != nil && r.teacher != nil && r.teacherModel != ""
}

func normalizeTierToken(raw string) string {
	return strings.ToLower(strings.TrimSpace(raw))
}

func isKnownFrontend(frontendID string) bool {
	switch frontendID {
	case "besedka", "cli":
		return true
	default:
		return false
	}
}

func normalizeSensitivity(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case SensitivityPublic:
		return SensitivityPublic
	case SensitivityPrivate:
		return SensitivityPrivate
	case SensitivityInternal:
		return SensitivityInternal
	default:
		return SensitivityUnknown
	}
}

// EvaluateRoute evaluates override precedence, teacher availability, and privacy gating
// without issuing any network call.
func (r *Router) EvaluateRoute(route RouteRequest) (RouteDecision, error) {
	requested := normalizeTierToken(route.RequestedTier)
	active := normalizeTierToken(route.ActiveTier)
	target := normalizeTierToken(route.TargetTier)
	reason := strings.TrimSpace(route.Reason)
	if reason == "" {
		reason = "default"
	}

	// Determine effective target tier from override precedence matrix.
	switch requested {
	case "", TierAuto:
		if target == "" {
			if active == TierTeacher {
				target = TierTeacher
			} else {
				target = TierPrimary
			}
		}
	case TierPrimary:
		if target == TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "pinned_tier1",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: run is pinned to tier1", ErrRouteDenied)
		}
		target = TierPrimary
	case TierTeacher:
		if target == "" {
			target = TierTeacher
		} else if target == TierPrimary && !route.IsCompaction {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierPrimary,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "conflicting_target_tier",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: explicit tier2 request conflicts with target tier1", ErrRouteDenied)
		}
	default:
		return RouteDecision{
			FromTier:   active,
			TargetTier: target,
			Reason:     "invalid_tier",
			Outcome:    RouteOutcomeDenied,
			ErrorClass: "route_denied",
			Blocked:    true,
		}, fmt.Errorf("%w: unknown requested tier %q", ErrRouteDenied, route.RequestedTier)
	}

	// Compaction stays pinned to primary by default, even after an actor escalation.
	if route.IsCompaction {
		if normalizeTierToken(route.TargetTier) == TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "compaction_pinned_tier1",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: compaction is pinned to tier1", ErrRouteDenied)
		}
		return RouteDecision{
			FromTier:     active,
			TargetTier:   TierPrimary,
			SelectedTier: TierPrimary,
			Model:        r.primaryModel,
			AdapterID:    r.primaryAdapterID,
			Reason:       "compaction_pinned_tier1",
		}, nil
	}

	if target == TierPrimary {
		return RouteDecision{
			FromTier:     active,
			TargetTier:   TierPrimary,
			SelectedTier: TierPrimary,
			Model:        r.primaryModel,
			AdapterID:    r.primaryAdapterID,
			Reason:       reason,
		}, nil
	}

	if target != TierTeacher {
		return RouteDecision{
			FromTier:   active,
			TargetTier: target,
			Reason:     "invalid_target_tier",
			Outcome:    RouteOutcomeDenied,
			ErrorClass: "route_denied",
			Blocked:    true,
		}, fmt.Errorf("%w: unknown target tier %q", ErrRouteDenied, route.TargetTier)
	}

	// Mode gate for any Tier 2 dispatch.
	switch r.mode {
	case config.RouterModeOff:
		return RouteDecision{
			FromTier:      active,
			TargetTier:    TierTeacher,
			TeacherOrigin: r.teacherOrigin,
			Reason:        "mode_off",
			Outcome:       RouteOutcomeDenied,
			ErrorClass:    "route_denied",
			Blocked:       true,
		}, fmt.Errorf("%w: router.mode is off", ErrRouteDenied)
	case config.RouterModeExplicit:
		if requested != TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "mode_explicit_requires_override",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: router.mode is explicit; automatic tier2 escalation is disabled", ErrRouteDenied)
		}
	case config.RouterModeAuto:
		// Eligible unless pinned to tier1 (handled above).
	default:
		return RouteDecision{
			FromTier:      active,
			TargetTier:    TierTeacher,
			TeacherOrigin: r.teacherOrigin,
			Reason:        "invalid_mode",
			Outcome:       RouteOutcomeDenied,
			ErrorClass:    "route_denied",
			Blocked:       true,
		}, fmt.Errorf("%w: invalid router mode %q", ErrRouteDenied, r.mode)
	}

	// Availability gate.
	if !r.TeacherConfigured() {
		return RouteDecision{
			FromTier:      active,
			TargetTier:    TierTeacher,
			TeacherOrigin: r.teacherOrigin,
			Reason:        "teacher_unavailable",
			Outcome:       RouteOutcomeUnavailable,
			ErrorClass:    "teacher_unavailable",
			Blocked:       true,
		}, ErrTeacherUnavailable
	}

	// Privacy gate.
	frontendID := strings.ToLower(strings.TrimSpace(route.FrontendID))
	if route.CLIExplicitTier2 {
		if requested != TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "untrusted_explicit_override",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: CLIExplicitTier2 requires explicit requested tier2", ErrRouteDenied)
		}
		if frontendID != "cli" {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "untrusted_explicit_override",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: explicit CLI tier2 override is only valid for frontend 'cli'", ErrRouteDenied)
		}
		if r.teacherOrigin == "" {
			return RouteDecision{
				FromTier:   active,
				TargetTier: TierTeacher,
				Reason:     "teacher_origin_unknown",
				Outcome:    RouteOutcomeDenied,
				ErrorClass: "route_denied",
				Blocked:    true,
			}, fmt.Errorf("%w: teacher origin is unknown", ErrRouteDenied)
		}
		authOrigin := strings.TrimSpace(route.AuthorizedTeacherOrigin)
		if authOrigin == "" || authOrigin != r.teacherOrigin {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "authorized_origin_mismatch",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: authorized teacher origin missing or changed", ErrRouteDenied)
		}
	} else {
		if frontendID == "" || !isKnownFrontend(frontendID) {
			denyReason := "missing_frontend_provenance"
			if frontendID != "" {
				denyReason = "unknown_frontend_provenance"
			}
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        denyReason,
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: untrusted or missing frontend provenance for tier2 dispatch", ErrRouteDenied)
		}
		sensitivity := normalizeSensitivity(route.PrivacySensitivity)
		if route.IsDM || sensitivity != SensitivityPublic {
			if !r.allowPrivate {
				denyReason := "privacy_denied"
				if sensitivity == SensitivityUnknown {
					denyReason = "privacy_unknown"
				}
				return RouteDecision{
					FromTier:      active,
					TargetTier:    TierTeacher,
					TeacherOrigin: r.teacherOrigin,
					Reason:        denyReason,
					Outcome:       RouteOutcomeDenied,
					ErrorClass:    "route_denied",
					Blocked:       true,
				}, fmt.Errorf("%w: tier2 blocked for %s context without router.allow_private", ErrRouteDenied, sensitivity)
			}
		}
	}

	return RouteDecision{
		FromTier:      active,
		TargetTier:    TierTeacher,
		SelectedTier:  TierTeacher,
		Model:         r.teacherModel,
		TeacherOrigin: r.teacherOrigin,
		Reason:        reason,
	}, nil
}

func classifyProviderError(ctx context.Context, err error) (errorClass string, exhaustedRetryable bool) {
	if err == nil {
		return "", false
	}
	if ctx != nil && ctx.Err() != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return "context_deadline", false
		}
		return "context_canceled", false
	}
	if errors.Is(err, context.Canceled) {
		return "context_canceled", false
	}
	if errors.Is(err, ErrNoChoices) {
		return "empty_choices", false
	}
	var te *TimeoutError
	if errors.As(err, &te) {
		return "timeout", true
	}
	var apiErr *openai.APIError
	if errors.As(err, &apiErr) {
		if apiErr.HTTPStatusCode == http.StatusTooManyRequests {
			return "http_429", true
		}
		if apiErr.HTTPStatusCode >= 500 {
			return "http_5xx", true
		}
		if apiErr.HTTPStatusCode >= 400 {
			return "http_4xx", false
		}
	}
	var reqErr *openai.RequestError
	if errors.As(err, &reqErr) {
		if reqErr.HTTPStatusCode == http.StatusTooManyRequests {
			return "http_429", true
		}
		if reqErr.HTTPStatusCode >= 500 {
			return "http_5xx", true
		}
		if reqErr.HTTPStatusCode >= 400 {
			return "http_4xx", false
		}
	}
	if errors.Is(err, ErrCrossOriginRedirect) {
		return "redirect_refused", false
	}
	var unknownAuthErr x509.UnknownAuthorityError
	var certInvalidErr x509.CertificateInvalidError
	var hostnameErr x509.HostnameError
	var sysRootsErr x509.SystemRootsError
	var tlsRecordErr tls.RecordHeaderError
	if errors.As(err, &unknownAuthErr) ||
		errors.As(err, &certInvalidErr) ||
		errors.As(err, &hostnameErr) ||
		errors.As(err, &sysRootsErr) ||
		errors.As(err, &tlsRecordErr) {
		return "tls_error", false
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		if urlErr.Timeout() {
			return "timeout", true
		}
		if errors.Is(urlErr.Err, io.EOF) || errors.Is(urlErr.Err, io.ErrUnexpectedEOF) {
			return "transport_error", true
		}
		var opErr *net.OpError
		if errors.As(urlErr.Err, &opErr) {
			return "transport_error", true
		}
		return "provider_error", false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return "transport_error", true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return "timeout", true
	}
	return "provider_error", false
}

// CreateRoutedChatCompletion executes one logical provider dispatch and always returns a populated RouteDecision.
func (r *Router) CreateRoutedChatCompletion(
	ctx context.Context,
	req openai.ChatCompletionRequest,
	route RouteRequest,
) (*openai.ChatCompletionResponse, RouteDecision, error) {
	if r == nil || r.primary == nil {
		return nil, RouteDecision{
			TargetTier: normalizeTierToken(route.TargetTier),
			Reason:     "router_uninitialized",
			Outcome:    RouteOutcomeUnavailable,
			ErrorClass: "router_uninitialized",
			Blocked:    true,
		}, errors.New("router primary client is nil")
	}

	decision, err := r.EvaluateRoute(route)
	if err != nil {
		return nil, decision, err
	}

	targetClient := r.primary
	if decision.SelectedTier == TierTeacher {
		targetClient = r.teacher
		decision.AttemptedRemote = true
		req.Model = r.teacherModel
		decision.Model = r.teacherModel
		decision.AdapterID = ""
	} else {
		if req.Model == "" {
			req.Model = r.primaryModel
		}
		decision.Model = req.Model
	}

	start := time.Now()
	resp, callErr := targetClient.CreateChatCompletion(ctx, req)
	decision.LatencyMS = time.Since(start).Milliseconds()
	if callErr != nil {
		decision.Outcome = RouteOutcomeFailed
		errClass, retryable := classifyProviderError(ctx, callErr)
		decision.ErrorClass = errClass
		if retryable && ctx.Err() == nil {
			return nil, decision, fmt.Errorf("%w: %w", ErrExhaustedRetryableProvider, callErr)
		}
		return nil, decision, callErr
	}

	decision.Outcome = RouteOutcomeSucceeded
	return resp, decision, nil
}

// CreateChatCompletion implements fsm.LLMClient, defaulting unrouted calls strictly to primary-only.
func (r *Router) CreateChatCompletion(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
	resp, _, err := r.CreateRoutedChatCompletion(ctx, req, RouteRequest{
		RequestedTier: TierPrimary,
		ActiveTier:    TierPrimary,
		TargetTier:    TierPrimary,
		Phase:         "legacy",
		Reason:        "unrouted_primary_only",
	})
	return resp, err
}

// GenerateChatResponse implements agent.LLMClient, defaulting unrouted calls strictly to primary-only.
func (r *Router) GenerateChatResponse(ctx context.Context, messages []openai.ChatCompletionMessage) (string, error) {
	req := openai.ChatCompletionRequest{
		Model:    r.PrimaryModel(),
		Messages: messages,
	}
	resp, err := r.CreateChatCompletion(ctx, req)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Message.Content, nil
}

// GenerateChatResponseWithToolLoop implements agent.LLMClient, defaulting unrouted calls strictly to primary-only.
func (r *Router) GenerateChatResponseWithToolLoop(
	ctx context.Context,
	messages []openai.ChatCompletionMessage,
	tools []openai.Tool,
	executor ToolExecutor,
	maxIterations int,
) (string, error) {
	return r.GenerateRoutedChatResponseWithToolLoop(ctx, messages, tools, executor, maxIterations, RouteRequest{
		RequestedTier: TierPrimary,
		ActiveTier:    TierPrimary,
		TargetTier:    TierPrimary,
		Phase:         "loop",
		Reason:        "unrouted_primary_only",
	}, VolatileRouteHooks{})
}

// GenerateRoutedChatResponseWithToolLoop executes a volatile tool loop while routing every
// iteration and final synthesis step explicitly through CreateRoutedChatCompletion.
func (r *Router) GenerateRoutedChatResponseWithToolLoop(
	ctx context.Context,
	messages []openai.ChatCompletionMessage,
	tools []openai.Tool,
	executor ToolExecutor,
	maxIterations int,
	route RouteRequest,
	hooks VolatileRouteHooks,
) (string, error) {
	if maxIterations <= 0 {
		maxIterations = 5
	}

	currentMessages := make([]openai.ChatCompletionMessage, len(messages))
	copy(currentMessages, messages)

	runRoute := route
	for iter := 0; iter < maxIterations; iter++ {
		iterRoute := runRoute
		iterRoute.Phase = "loop"
		req := openai.ChatCompletionRequest{
			Model:    r.PrimaryModel(),
			Messages: currentMessages,
			Tools:    tools,
		}

		resp, decision, err := r.CreateRoutedChatCompletion(ctx, req, iterRoute)
		if hooks.OnDecision != nil {
			hooks.OnDecision(ctx, "loop", iter+1, decision, resp, err)
		}
		if err != nil && errors.Is(err, ErrRouteDenied) &&
			normalizeTierToken(runRoute.ActiveTier) == TierTeacher &&
			normalizeTierToken(runRoute.RequestedTier) != TierTeacher {
			runRoute.ActiveTier = TierPrimary
			runRoute.TargetTier = TierPrimary
			runRoute.Reason = "privacy_fallback_primary"
			fallbackRoute := runRoute
			fallbackRoute.Phase = "loop"
			resp, decision, err = r.CreateRoutedChatCompletion(ctx, req, fallbackRoute)
			if hooks.OnDecision != nil {
				hooks.OnDecision(ctx, "loop", iter+1, decision, resp, err)
			}
		}
		if err != nil {
			return "", err
		}
		runRoute.ActiveTier = decision.SelectedTier
		runRoute.TargetTier = ""

		assistantMsg := resp.Choices[0].Message
		if len(assistantMsg.ToolCalls) == 0 {
			return assistantMsg.Content, nil
		}

		currentMessages = append(currentMessages, assistantMsg)
		for _, toolCall := range assistantMsg.ToolCalls {
			var toolResult string
			var execErr error
			if executor == nil {
				toolResult = `{"error": "tool execution is not configured"}`
			} else {
				res, callErr := executor.Execute(ctx, toolCall.Function.Name, toolCall.Function.Arguments)
				execErr = callErr
				if callErr != nil {
					toolResult = fmt.Sprintf(`{"error": %q}`, callErr.Error())
				} else {
					toolResult = res
				}
			}
			if hooks.OnToolExecuted != nil {
				if hooks.OnToolExecuted(ctx, toolCall.Function.Name, toolResult, execErr) {
					runRoute.PrivacySensitivity = SensitivityPrivate
				}
			} else {
				// Fail closed: unclassified tool outputs (including errors) promote sensitivity to private.
				runRoute.PrivacySensitivity = SensitivityPrivate
			}

			currentMessages = append(currentMessages, openai.ChatCompletionMessage{
				Role:       openai.ChatMessageRoleTool,
				Content:    toolResult,
				ToolCallID: toolCall.ID,
			})
		}

		if stopper, ok := executor.(loopStopper); ok {
			if finalReply, stop := stopper.ShouldStopLoop(); stop {
				return finalReply, nil
			}
		}
	}

	currentMessages = append(currentMessages, openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleUser,
		Content: "You have reached the tool execution limit. Please synthesize and provide the best possible response based on all information gathered so far, including original markdown links to sources found in the search results, without calling any more tools. If any requested actions, scripts, or files could not be completed or executed due to the tool limit, state clearly what was accomplished and what remains to be run; do not claim files were created if they were not.",
	})

	synthRoute := runRoute
	synthRoute.Phase = "synthesis"
	finalReq := openai.ChatCompletionRequest{
		Model:    r.PrimaryModel(),
		Messages: currentMessages,
		Tools:    nil,
	}

	finalResp, decision, err := r.CreateRoutedChatCompletion(ctx, finalReq, synthRoute)
	if hooks.OnDecision != nil {
		hooks.OnDecision(ctx, "synthesis", 1, decision, finalResp, err)
	}
	if err != nil && errors.Is(err, ErrRouteDenied) &&
		normalizeTierToken(runRoute.ActiveTier) == TierTeacher &&
		normalizeTierToken(runRoute.RequestedTier) != TierTeacher {
		runRoute.ActiveTier = TierPrimary
		runRoute.TargetTier = TierPrimary
		runRoute.Reason = "privacy_fallback_primary"
		fallbackRoute := runRoute
		fallbackRoute.Phase = "synthesis"
		finalResp, decision, err = r.CreateRoutedChatCompletion(ctx, finalReq, fallbackRoute)
		if hooks.OnDecision != nil {
			hooks.OnDecision(ctx, "synthesis", 1, decision, finalResp, err)
		}
	}
	if err != nil {
		return "", fmt.Errorf("failed to generate final synthesis response after tool iterations: %w", err)
	}
	return finalResp.Choices[0].Message.Content, nil
}
