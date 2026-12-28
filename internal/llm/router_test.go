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
	"sync"
	"sync/atomic"
	"testing"
	"time"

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

func TestRouter_AtomicPrimaryBindingAndLeaseRefcounting(t *testing.T) {
	t.Run("concurrent swaps produce zero mixed-binding dispatches under race detector", func(t *testing.T) {
		var clientAModels, clientBModels sync.Map
		srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			m, _ := body["model"].(string)
			clientAModels.Store(m, true)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "A:" + m}}},
			})
		}))
		defer srvA.Close()
		srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			m, _ := body["model"].(string)
			clientBModels.Store(m, true)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "B:" + m}}},
			})
		}))
		defer srvB.Close()

		clientA := NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srvA.URL + "/v1", OpenAIModel: "Qwen4-35B-A3B"}, srvA.Client())
		clientB := NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srvB.URL + "/v1", OpenAIModel: "Qwen4-35B-A3B"}, srvB.Client())

		r, err := NewRouter(&config.Config{OpenAIModel: "Qwen4-35B-A3B", RouterMode: config.RouterModeOff}, clientA, nil)
		require.NoError(t, err)

		bA := &PrimaryBinding{Client: clientA, BaseModel: "Qwen4-35B-A3B", RequestModel: "lora_a", AdapterID: "ad-a", ManifestSHA256: "aaaa", DeploymentID: "dep-a", Generation: 1}
		bB := &PrimaryBinding{Client: clientB, BaseModel: "Qwen4-35B-A3B", RequestModel: "lora_b", AdapterID: "ad-b", ManifestSHA256: "bbbb", DeploymentID: "dep-b", Generation: 2}
		r.SwapPrimaryBinding(bA)

		var wg sync.WaitGroup
		stop := make(chan struct{})
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
					if i%2 == 0 {
						r.SwapPrimaryBinding(bB)
					} else {
						r.SwapPrimaryBinding(bA)
					}
				}
			}
		}()

		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := 0; i < 20; i++ {
					resp, dec, callErr := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
						Model:    "stale-static-model",
						Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "ping"}},
					}, RouteRequest{RequestedTier: TierPrimary})
					if callErr != nil {
						t.Errorf("unexpected error: %v", callErr)
						return
					}
					content := resp.Choices[0].Message.Content
					switch dec.DeploymentID {
					case "dep-a":
						assert.Equal(t, "lora_a", dec.Model)
						assert.Equal(t, "ad-a", dec.AdapterID)
						assert.Equal(t, "aaaa", dec.ManifestSHA256)
						assert.Equal(t, uint64(1), dec.Generation)
						assert.Equal(t, "A:lora_a", content)
					case "dep-b":
						assert.Equal(t, "lora_b", dec.Model)
						assert.Equal(t, "ad-b", dec.AdapterID)
						assert.Equal(t, "bbbb", dec.ManifestSHA256)
						assert.Equal(t, uint64(2), dec.Generation)
						assert.Equal(t, "B:lora_b", content)
					default:
						t.Errorf("unexpected deployment id: %q", dec.DeploymentID)
					}
				}
			}()
		}
		time.Sleep(15 * time.Millisecond)
		close(stop)
		wg.Wait()

		_, wrongA := clientAModels.Load("lora_b")
		_, wrongB := clientBModels.Load("lora_a")
		assert.False(t, wrongA)
		assert.False(t, wrongB)
	})

	t.Run("logical Qwen4 base model preserves reasoning_budget_tokens when wire model is opaque adapter name", func(t *testing.T) {
		var gotModel string
		var gotBudget float64
		var hasBudget bool
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			gotModel, _ = body["model"].(string)
			gotBudget, hasBudget = body["reasoning_budget_tokens"].(float64)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "ok"}}},
			})
		}))
		defer srv.Close()

		client := NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srv.URL + "/v1", OpenAIModel: "generic-alias"}, srv.Client())
		r, err := NewRouter(&config.Config{OpenAIModel: "generic-alias", RouterMode: config.RouterModeOff}, client, nil)
		require.NoError(t, err)
		r.SwapPrimaryBinding(&PrimaryBinding{
			Client:       client,
			BaseModel:    "Qwen4-35B-A3B",
			RequestModel: "peso_lora_deadbeef",
			AdapterID:    "peso-v2",
			DeploymentID: "dep-qwen4",
			Generation:   1,
		})

		_, dec, err := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "generic-alias",
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "hi"}},
		}, RouteRequest{RequestedTier: TierPrimary})
		require.NoError(t, err)
		assert.Equal(t, "peso_lora_deadbeef", gotModel)
		assert.Equal(t, "peso_lora_deadbeef", dec.Model)
		assert.True(t, hasBudget, "reasoning_budget_tokens must be injected for logical Qwen4 base model")
		assert.Equal(t, float64(config.DefaultQwen4ReasoningBudgetTokens), gotBudget)
	})

	t.Run("degraded primary fails closed and PauseAdmission blocks new unpinned leases until resumed", func(t *testing.T) {
		primary, teacher, cleanup := newTestRouterClients(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "ok"}}},
			})
		}, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "teacher"}}},
			})
		})
		defer cleanup()

		r, err := NewRouter(&config.Config{
			OpenAIModel: "qwen4-local",
			TeacherModel: "qwen4-teacher",
			RouterMode: config.RouterModeAuto,
		}, primary, teacher)
		require.NoError(t, err)
		r.SwapPrimaryBinding(&PrimaryBinding{
			Client: primary, BaseModel: "qwen4-local", RequestModel: "lora_v1", DeploymentID: "dep-1", Generation: 1,
		})

		lease, err := r.AcquirePrimaryLease(context.Background(), "")
		require.NoError(t, err)
		assert.Equal(t, []string{"dep-1"}, r.ActiveLeasedDeployments())

		resume := r.PauseAdmission()
		waitCtx, waitCancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
		defer waitCancel()
		_, err = r.AcquirePrimaryLease(waitCtx, "")
		require.ErrorIs(t, err, context.DeadlineExceeded)

		drainCtx, drainCancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
		defer drainCancel()
		require.ErrorIs(t, r.WaitDrained(drainCtx, "dep-1"), context.DeadlineExceeded)

		lease.Release()
		lease.Release()
		require.NoError(t, r.WaitDrained(context.Background(), "dep-1"))
		resume()

		_, err = r.AcquirePrimaryLease(context.Background(), "dep-missing")
		require.ErrorIs(t, err, ErrDeploymentUnavailable)

		r.SetPrimaryDegraded("server identity mismatch")
		_, dec, err := r.CreateRoutedChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "hi"}},
		}, RouteRequest{RequestedTier: TierAuto, FrontendID: "besedka", PrivacySensitivity: SensitivityPublic})
		require.ErrorIs(t, err, ErrPrimaryDegraded)
		assert.False(t, errors.Is(err, ErrExhaustedRetryableProvider))
		assert.Equal(t, "primary_degraded", dec.ErrorClass)
		assert.True(t, dec.Blocked)
	})

	t.Run("PauseAdmission blocks pinned acquisitions and degraded latch blocks retained and already-leased bindings", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "ok"}}},
			})
		}))
		defer srv.Close()
		cli := NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srv.URL + "/v1", OpenAIModel: "base"}, srv.Client())
		r, err := NewRouter(&config.Config{OpenAIModel: "base", RouterMode: config.RouterModeOff}, cli, nil)
		require.NoError(t, err)

		r.SwapPrimaryBinding(&PrimaryBinding{Client: cli, BaseModel: "base", RequestModel: "m1", DeploymentID: "dep-1", Generation: 1})
		r.SwapPrimaryBinding(&PrimaryBinding{Client: cli, BaseModel: "base", RequestModel: "m2", DeploymentID: "dep-2", Generation: 2})

		// Acquire lease on dep-1 before degradation.
		heldLease, err := r.AcquirePrimaryLease(context.Background(), "dep-1")
		require.NoError(t, err)
		defer heldLease.Release()

		// PauseAdmission must block pinned acquisitions too.
		resume := r.PauseAdmission()
		waitCtx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
		defer cancel()
		_, err = r.AcquirePrimaryLease(waitCtx, "dep-1")
		require.ErrorIs(t, err, context.DeadlineExceeded)
		resume()

		// Degraded latch must block retained dep-1 AND already-held lease dispatch.
		r.SetPrimaryDegraded("compensation failed")
		assert.True(t, r.IsPrimaryDegraded())
		_, err = r.AcquirePrimaryLease(context.Background(), "dep-1")
		require.ErrorIs(t, err, ErrPrimaryDegraded)

		leasedCtx := WithPrimaryLease(context.Background(), heldLease)
		_, dec, err := r.CreateRoutedChatCompletion(leasedCtx, openai.ChatCompletionRequest{
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "hi"}},
		}, RouteRequest{RequestedTier: TierPrimary, PinnedDeploymentID: "dep-1"})
		require.ErrorIs(t, err, ErrPrimaryDegraded)
		assert.Equal(t, "primary_degraded", dec.ErrorClass)
	})
}
