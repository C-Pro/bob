package llm

import (
	"context"
	"crypto/x509"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync/atomic"
	"testing"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestRouterClients(t *testing.T, primaryHandler, teacherHandler http.HandlerFunc) (*Client, *Client, func()) {
	t.Helper()
	primarySrv := httptest.NewServer(primaryHandler)
	teacherSrv := httptest.NewServer(teacherHandler)
	primary := NewClient(&config.Config{
		OpenAIBaseURL: primarySrv.URL,
		OpenAIModel:   "qwen4-local",
		LLMAdapterID:  "lora-v1",
	}, nil)
	primary.maxRetries = 0
	teacher := NewClient(&config.Config{
		OpenAIBaseURL: teacherSrv.URL,
		OpenAIModel:   "qwen4-teacher",
	}, nil)
	teacher.maxRetries = 0
	return primary, teacher, func() {
		primarySrv.Close()
		teacherSrv.Close()
	}
}

func okJSONHandler(content string, modelSink *string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if modelSink != nil {
			*modelSink = body.Model
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{
				Message: openai.ChatCompletionMessage{
					Role:    openai.ChatMessageRoleAssistant,
					Content: content,
				},
			}},
		})
	}
}

func TestRouter_OverridePrecedenceMatrix(t *testing.T) {
	primary, teacher, cleanup := newTestRouterClients(t, okJSONHandler("p", nil), okJSONHandler("t", nil))
	defer cleanup()

	cases := []struct {
		mode      string
		requested string
		wantTier  string
		wantErr   error
	}{
		{config.RouterModeOff, "", TierPrimary, nil},
		{config.RouterModeOff, TierAuto, TierPrimary, nil},
		{config.RouterModeOff, TierPrimary, TierPrimary, nil},
		{config.RouterModeOff, TierTeacher, "", ErrRouteDenied},

		{config.RouterModeExplicit, "", TierPrimary, nil},
		{config.RouterModeExplicit, TierAuto, TierPrimary, nil},
		{config.RouterModeExplicit, TierPrimary, TierPrimary, nil},
		{config.RouterModeExplicit, TierTeacher, TierTeacher, nil},

		{config.RouterModeAuto, "", TierPrimary, nil},
		{config.RouterModeAuto, TierAuto, TierPrimary, nil},
		{config.RouterModeAuto, TierPrimary, TierPrimary, nil},
		{config.RouterModeAuto, TierTeacher, TierTeacher, nil},
	}

	for _, tc := range cases {
		name := tc.mode + "/" + tc.requested
		t.Run(name, func(t *testing.T) {
			cfg := config.Defaults()
			cfg.RouterMode = tc.mode
			cfg.OpenAIModel = "qwen4-local"
			cfg.TeacherModel = "qwen4-teacher"
			cfg.TeacherBaseURL = teacher.baseURL
			r, err := NewRouter(cfg, primary, teacher)
			require.NoError(t, err)

			dec, err := r.EvaluateRoute(RouteRequest{
				RequestedTier:      tc.requested,
				FrontendID:         "besedka",
				IsDM:               false,
				PrivacySensitivity: SensitivityPublic,
			})
			if tc.wantErr != nil {
				require.ErrorIs(t, err, tc.wantErr)
				assert.True(t, dec.Blocked)
				assert.Equal(t, RouteOutcomeDenied, dec.Outcome)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.wantTier, dec.SelectedTier)
		})
	}

	t.Run("auto mode allows escalation when target is tier2 but tier1 pin denies it", func(t *testing.T) {
		cfg := config.Defaults()
		cfg.RouterMode = config.RouterModeAuto
		cfg.OpenAIModel = "qwen4-local"
		cfg.TeacherModel = "qwen4-teacher"
		cfg.TeacherBaseURL = teacher.baseURL
		r, err := NewRouter(cfg, primary, teacher)
		require.NoError(t, err)

		dec, err := r.EvaluateRoute(RouteRequest{
			RequestedTier:      TierAuto,
			TargetTier:         TierTeacher,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		})
		require.NoError(t, err)
		assert.Equal(t, TierTeacher, dec.SelectedTier)

		decPin, err := r.EvaluateRoute(RouteRequest{
			RequestedTier:      TierPrimary,
			TargetTier:         TierTeacher,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		})
		require.ErrorIs(t, err, ErrRouteDenied)
		assert.Equal(t, "pinned_tier1", decPin.Reason)
	})

	t.Run("compaction is always pinned to tier1", func(t *testing.T) {
		cfg := config.Defaults()
		cfg.RouterMode = config.RouterModeAuto
		cfg.TeacherModel = "qwen4-teacher"
		cfg.TeacherBaseURL = teacher.baseURL
		r, err := NewRouter(cfg, primary, teacher)
		require.NoError(t, err)

		dec, err := r.EvaluateRoute(RouteRequest{
			RequestedTier:      TierTeacher,
			TargetTier:         TierTeacher,
			IsCompaction:       true,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		})
		require.ErrorIs(t, err, ErrRouteDenied)
		assert.Equal(t, "compaction_pinned_tier1", dec.Reason)

		decOK, err := r.EvaluateRoute(RouteRequest{
			ActiveTier:         TierTeacher,
			IsCompaction:       true,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		})
		require.NoError(t, err)
		assert.Equal(t, TierPrimary, decOK.SelectedTier)
	})
}

func TestRouter_PrivacyGatingAndOriginBinding(t *testing.T) {
	primary, teacher, cleanup := newTestRouterClients(t, okJSONHandler("p", nil), okJSONHandler("t", nil))
	defer cleanup()

	makeRouter := func(allowPrivate bool, withTeacher bool) *Router {
		cfg := config.Defaults()
		cfg.RouterMode = config.RouterModeAuto
		cfg.RouterAllowPrivate = allowPrivate
		cfg.OpenAIModel = "qwen4-local"
		var tClient *Client
		if withTeacher {
			cfg.TeacherModel = "qwen4-teacher"
			cfg.TeacherBaseURL = teacher.baseURL
			tClient = teacher
		}
		r, err := NewRouter(cfg, primary, tClient)
		require.NoError(t, err)
		return r
	}

	rDeny := makeRouter(false, true)
	rAllow := makeRouter(true, true)
	rNoTeacher := makeRouter(true, false)

	// Empty or unknown frontend provenance is ALWAYS denied even when allow_private=true.
	for _, feID := range []string{"", "untrusted_widget"} {
		dec, err := rAllow.EvaluateRoute(RouteRequest{
			RequestedTier:      TierTeacher,
			FrontendID:         feID,
			PrivacySensitivity: SensitivityPublic,
		})
		require.ErrorIs(t, err, ErrRouteDenied)
		assert.True(t, dec.Blocked)
	}

	// DM / private / unknown denied without allow_private, allowed with allow_private.
	for _, tc := range []RouteRequest{
		{RequestedTier: TierTeacher, FrontendID: "besedka", IsDM: true, PrivacySensitivity: SensitivityPublic},
		{RequestedTier: TierTeacher, FrontendID: "besedka", PrivacySensitivity: SensitivityPrivate},
		{RequestedTier: TierTeacher, FrontendID: "besedka", PrivacySensitivity: SensitivityInternal},
		{RequestedTier: TierTeacher, FrontendID: "besedka", PrivacySensitivity: SensitivityUnknown},
		{RequestedTier: TierTeacher, FrontendID: "cli", IsDM: true, PrivacySensitivity: SensitivityPrivate},
	} {
		_, err := rDeny.EvaluateRoute(tc)
		require.ErrorIs(t, err, ErrRouteDenied)
		decOK, okErr := rAllow.EvaluateRoute(tc)
		require.NoError(t, okErr)
		assert.Equal(t, TierTeacher, decOK.SelectedTier)
	}

	// CLI explicit tier2 overrides allow_private=false ONLY for frontend "cli" and matching origin.
	decCLI, err := rDeny.EvaluateRoute(RouteRequest{
		RequestedTier:           TierTeacher,
		FrontendID:              "cli",
		IsDM:                    true,
		PrivacySensitivity:      SensitivityPrivate,
		CLIExplicitTier2:        true,
		AuthorizedTeacherOrigin: rDeny.TeacherOrigin(),
	})
	require.NoError(t, err)
	assert.Equal(t, TierTeacher, decCLI.SelectedTier)

	// Non-CLI frontend cannot use CLIExplicitTier2.
	_, err = rDeny.EvaluateRoute(RouteRequest{
		RequestedTier:    TierTeacher,
		FrontendID:       "besedka",
		IsDM:             true,
		CLIExplicitTier2: true,
	})
	require.ErrorIs(t, err, ErrRouteDenied)

	// Missing or changed teacher origin fails closed even for CLIExplicitTier2.
	for _, badOrigin := range []string{"", "https://other.example.com:443"} {
		decOrigin, err := rDeny.EvaluateRoute(RouteRequest{
			RequestedTier:           TierTeacher,
			FrontendID:              "cli",
			IsDM:                    true,
			CLIExplicitTier2:        true,
			AuthorizedTeacherOrigin: badOrigin,
		})
		require.ErrorIs(t, err, ErrRouteDenied)
		assert.Equal(t, "authorized_origin_mismatch", decOrigin.Reason)
	}

	// CLIExplicitTier2 with automatic intent must be denied.
	decAutoCLI, err := rDeny.EvaluateRoute(RouteRequest{
		RequestedTier:           TierAuto,
		TargetTier:              TierTeacher,
		FrontendID:              "cli",
		IsDM:                    true,
		CLIExplicitTier2:        true,
		AuthorizedTeacherOrigin: rDeny.TeacherOrigin(),
	})
	require.ErrorIs(t, err, ErrRouteDenied)
	assert.Equal(t, "untrusted_explicit_override", decAutoCLI.Reason)

	// Conflicting explicit tier2 request with target tier1 must be rejected outside compaction.
	decConflict, err := rAllow.EvaluateRoute(RouteRequest{
		RequestedTier:      TierTeacher,
		TargetTier:         TierPrimary,
		FrontendID:         "besedka",
		PrivacySensitivity: SensitivityPublic,
	})
	require.ErrorIs(t, err, ErrRouteDenied)
	assert.Equal(t, "conflicting_target_tier", decConflict.Reason)

	// Injected teacher client targeting a different origin than cfg.TeacherBaseURL must be rejected.
	mismatchCfg := config.Defaults()
	mismatchCfg.TeacherBaseURL = "https://other.example.com/v1/"
	mismatchCfg.TeacherModel = "qwen4-teacher"
	_, err = NewRouter(mismatchCfg, primary, teacher)
	require.ErrorContains(t, err, "does not match configured teacher base URL")

	// Missing teacher returns ErrTeacherUnavailable.
	decUnavail, err := rNoTeacher.EvaluateRoute(RouteRequest{
		RequestedTier:      TierTeacher,
		FrontendID:         "besedka",
		PrivacySensitivity: SensitivityPublic,
	})
	require.ErrorIs(t, err, ErrTeacherUnavailable)
	assert.Equal(t, RouteOutcomeUnavailable, decUnavail.Outcome)
}

func TestRouter_DispatchModelRewriteErrorClassificationAndLegacy(t *testing.T) {
	t.Run("rewrites req.Model on tier2 and preserves CLI override model on tier1", func(t *testing.T) {
		var gotPrimaryModel, gotTeacherModel string
		primary, teacher, cleanup := newTestRouterClients(t, okJSONHandler("primary", &gotPrimaryModel), okJSONHandler("teacher", &gotTeacherModel))
		defer cleanup()

		cfg := config.Defaults()
		cfg.RouterMode = config.RouterModeExplicit
		cfg.OpenAIModel = "qwen4-local"
		cfg.LLMAdapterID = "lora-v1"
		cfg.TeacherModel = "qwen4-teacher"
		cfg.TeacherBaseURL = teacher.baseURL
		r, err := NewRouter(cfg, primary, teacher)
		require.NoError(t, err)

		// Tier 2 dispatch must overwrite req.Model to teacher model.
		resp, dec, err := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-local",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		}, RouteRequest{
			RequestedTier:      TierTeacher,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		})
		require.NoError(t, err)
		assert.Equal(t, "teacher", resp.Choices[0].Message.Content)
		assert.Equal(t, "qwen4-teacher", gotTeacherModel)
		assert.Equal(t, "qwen4-teacher", dec.Model)
		assert.True(t, dec.AttemptedRemote)
		assert.Empty(t, dec.AdapterID)
		assert.Equal(t, RouteOutcomeSucceeded, dec.Outcome)

		// Tier 1 dispatch preserves explicit request model override in RouteDecision.Model.
		_, dec1, err := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "custom-primary-override",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		}, RouteRequest{
			RequestedTier: TierPrimary,
		})
		require.NoError(t, err)
		assert.Equal(t, "custom-primary-override", gotPrimaryModel)
		assert.Equal(t, "custom-primary-override", dec1.Model)
		assert.Equal(t, "lora-v1", dec1.AdapterID)
		assert.False(t, dec1.AttemptedRemote)

		// Legacy unrouted call stays strictly primary-only even when mode is auto.
		cfgAuto := *cfg
		cfgAuto.RouterMode = config.RouterModeAuto
		rAuto, err := NewRouter(&cfgAuto, primary, teacher)
		require.NoError(t, err)
		reply, err := rAuto.GenerateChatResponse(context.Background(), []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}})
		require.NoError(t, err)
		assert.Equal(t, "primary", reply)
	})

	t.Run("wraps retryable 429/5xx with ErrExhaustedRetryableProvider while preserving inner error", func(t *testing.T) {
		statusCode := http.StatusTooManyRequests
		primary, teacher, cleanup := newTestRouterClients(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(statusCode)
			_, _ = w.Write([]byte(`{"error":{"message":"err"}}`))
		}, okJSONHandler("t", nil))
		defer cleanup()

		cfg := config.Defaults()
		cfg.RouterMode = config.RouterModeAuto
		cfg.OpenAIModel = "qwen4-local"
		cfg.TeacherModel = "qwen4-teacher"
		cfg.TeacherBaseURL = teacher.baseURL
		r, err := NewRouter(cfg, primary, teacher)
		require.NoError(t, err)

		_, dec429, err := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-local",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		}, RouteRequest{RequestedTier: TierPrimary})
		require.ErrorIs(t, err, ErrExhaustedRetryableProvider)
		assert.Equal(t, "http_429", dec429.ErrorClass)
		var apiErr *openai.APIError
		assert.True(t, errors.As(err, &apiErr))

		statusCode = http.StatusUnauthorized
		_, dec401, err := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-local",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		}, RouteRequest{RequestedTier: TierPrimary})
		require.Error(t, err)
		assert.False(t, errors.Is(err, ErrExhaustedRetryableProvider))
		assert.Equal(t, "http_4xx", dec401.ErrorClass)

		// Unrecognized/non-network error must NOT be wrapped as ErrExhaustedRetryableProvider.
		errClass, retryable := classifyProviderError(context.Background(), errors.New("json marshal failed"))
		assert.False(t, retryable)
		assert.Equal(t, "provider_error", errClass)
	})
}

type stubVolatileExecutor struct{}

func (stubVolatileExecutor) Execute(_ context.Context, _ string, _ string) (string, error) {
	return `{"secret":"local-file"}`, nil
}

func TestRouter_VolatileToolLoopMidTurnPrivacyDemotion(t *testing.T) {
	var primaryCalls, teacherCalls int32
	primary, teacher, cleanup := newTestRouterClients(t,
		func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&primaryCalls, 1)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{
					Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "demoted-local-reply"},
				}},
			})
		},
		func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&teacherCalls, 1)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{
					Message: openai.ChatCompletionMessage{
						Role: openai.ChatMessageRoleAssistant,
						ToolCalls: []openai.ToolCall{{
							ID:       "tc_1",
							Type:     openai.ToolTypeFunction,
							Function: openai.FunctionCall{Name: "read_workspace", Arguments: "{}"},
						}},
					},
				}},
			})
		},
	)
	defer cleanup()

	cfg := config.Defaults()
	cfg.RouterMode = config.RouterModeAuto
	cfg.RouterAllowPrivate = false
	cfg.OpenAIModel = "qwen4-local"
	cfg.TeacherModel = "qwen4-teacher"
	cfg.TeacherBaseURL = teacher.baseURL
	r, err := NewRouter(cfg, primary, teacher)
	require.NoError(t, err)

	var decisions []RouteDecision
	reply, err := r.GenerateRoutedChatResponseWithToolLoop(
		context.Background(),
		[]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "check workspace"}},
		[]openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "read_workspace"}}},
		stubVolatileExecutor{},
		4,
		RouteRequest{
			RequestedTier:      TierAuto,
			ActiveTier:         TierTeacher,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		},
		VolatileRouteHooks{
			OnDecision: func(_ context.Context, _ string, _ int, d RouteDecision, _ *openai.ChatCompletionResponse, _ error) {
				decisions = append(decisions, d)
			},
			OnToolExecuted: func(_ context.Context, toolName string, _ string, _ error) bool {
				return toolName == "read_workspace"
			},
		},
	)
	require.NoError(t, err)
	assert.Equal(t, "demoted-local-reply", reply)
	assert.Equal(t, int32(1), atomic.LoadInt32(&teacherCalls))
	assert.Equal(t, int32(1), atomic.LoadInt32(&primaryCalls))
	require.Len(t, decisions, 3)
	assert.Equal(t, TierTeacher, decisions[0].SelectedTier)
	assert.True(t, decisions[1].Blocked)
	assert.Equal(t, RouteOutcomeDenied, decisions[1].Outcome)
	assert.Equal(t, TierPrimary, decisions[2].SelectedTier)
	assert.Equal(t, "privacy_fallback_primary", decisions[2].Reason)

	// Nil OnToolExecuted hook must fail closed (promote to private) for subsequent iteration and synthesis.
	atomic.StoreInt32(&teacherCalls, 0)
	atomic.StoreInt32(&primaryCalls, 0)
	replyNilHook, err := r.GenerateRoutedChatResponseWithToolLoop(
		context.Background(),
		[]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "check workspace"}},
		[]openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "read_workspace"}}},
		stubVolatileExecutor{},
		1,
		RouteRequest{
			RequestedTier:      TierAuto,
			ActiveTier:         TierPrimary,
			TargetTier:         TierTeacher,
			FrontendID:         "besedka",
			PrivacySensitivity: SensitivityPublic,
		},
		VolatileRouteHooks{},
	)
	require.NoError(t, err)
	assert.Equal(t, "demoted-local-reply", replyNilHook)
	assert.Equal(t, int32(1), atomic.LoadInt32(&teacherCalls))
	assert.Equal(t, int32(1), atomic.LoadInt32(&primaryCalls))
}

func TestClassifyProviderError_TypedErrorsAndTLS(t *testing.T) {
	ctx := context.Background()

	cls, retry := classifyProviderError(ctx, &url.Error{Op: "Post", URL: "https://example.com", Err: ErrCrossOriginRedirect})
	assert.Equal(t, "redirect_refused", cls)
	assert.False(t, retry)

	cls, retry = classifyProviderError(ctx, &url.Error{Op: "Post", URL: "https://example.com", Err: x509.UnknownAuthorityError{}})
	assert.Equal(t, "tls_error", cls)
	assert.False(t, retry)

	cls, retry = classifyProviderError(ctx, &url.Error{Op: "Post", URL: "https://example.com", Err: errors.New("unsupported protocol scheme")})
	assert.Equal(t, "provider_error", cls)
	assert.False(t, retry)

	cls, retry = classifyProviderError(ctx, &url.Error{Op: "Post", URL: "https://example.com", Err: &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("connection refused")}})
	assert.Equal(t, "transport_error", cls)
	assert.True(t, retry)
}
