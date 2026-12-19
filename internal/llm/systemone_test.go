package llm

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"bob/internal/config"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testSystemOneConfig(baseURL string) *config.Config {
	return &config.Config{
		SystemOneBaseURL:       baseURL,
		SystemOneAPIKey:        "s1-secret",
		SystemOneModel:         "bob-s1-0.8b",
		SystemOneTimeout:       5 * time.Second,
		SystemOneEmbeddingDims: 384,
	}
}

func assertNoExplicitNullsInMap(t *testing.T, obj map[string]any, contextPath string) {
	t.Helper()
	for k, v := range obj {
		keyPath := contextPath + "." + k
		assert.NotNilf(t, v, "explicit null at %s violates bob-s1 _StrictModel", keyPath)
		switch typed := v.(type) {
		case map[string]any:
			assertNoExplicitNullsInMap(t, typed, keyPath)
		case []any:
			for i, item := range typed {
				if sub, ok := item.(map[string]any); ok {
					assertNoExplicitNullsInMap(t, sub, keyPath)
				} else {
					assert.NotNilf(t, item, "explicit null array element at %s[%d]", keyPath, i)
				}
			}
		}
	}
}

func assertValidOuterChatEnvelope(t *testing.T, rawBody []byte) (map[string]any, map[string]any, []any) {
	t.Helper()
	var outer map[string]any
	require.NoError(t, json.Unmarshal(rawBody, &outer))
	assertNoExplicitNullsInMap(t, outer, "outer")

	allowedOuter := map[string]bool{
		"model": true, "messages": true, "response_format": true, "stream": true, "logprobs": true, "user": true,
	}
	for k := range outer {
		assert.Truef(t, allowedOuter[k], "unexpected/forbidden outer chat completion param %q", k)
	}

	msgs, ok := outer["messages"].([]any)
	require.True(t, ok)
	require.Len(t, msgs, 1)
	msg, ok := msgs[0].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "user", msg["role"])

	var protoText string
	var parts []any
	switch content := msg["content"].(type) {
	case string:
		protoText = content
	case []any:
		parts = content
		seenText := false
		for i, rawPart := range parts {
			part, ok := rawPart.(map[string]any)
			require.True(t, ok)
			switch part["type"] {
			case "image_url":
				assert.False(t, seenText, "image_url at index %d appeared after text", i)
				imgObj, ok := part["image_url"].(map[string]any)
				require.True(t, ok)
				assert.Len(t, imgObj, 1, "image_url must contain only url (no detail)")
				_, hasURL := imgObj["url"].(string)
				assert.True(t, hasURL)
			case "text":
				assert.False(t, seenText, "duplicate text part")
				var txtOK bool
				protoText, txtOK = part["text"].(string)
				require.True(t, txtOK)
				seenText = true
			default:
				t.Fatalf("unexpected content part type %v", part["type"])
			}
		}
		require.True(t, seenText, "multimodal message must end with a text part")
	default:
		t.Fatalf("unexpected messages[0].content type %T", msg["content"])
	}

	var proto map[string]any
	require.NoError(t, json.Unmarshal([]byte(protoText), &proto))
	assertNoExplicitNullsInMap(t, proto, "decision_proto")
	assert.Equal(t, SystemOneProtocolV1, proto["protocol"])
	return outer, proto, parts
}

func TestNewSystemOneClient_URLAndValidation(t *testing.T) {
	_, err := NewSystemOneClient(nil)
	require.Error(t, err)

	_, err = NewSystemOneClient(&config.Config{})
	require.Error(t, err)

	_, err = NewSystemOneClient(&config.Config{SystemOneBaseURL: "ftp://bad:8090"})
	require.Error(t, err)

	c1, err := NewSystemOneClient(testSystemOneConfig("http://127.0.0.1:8090"))
	require.NoError(t, err)
	assert.Equal(t, "http://127.0.0.1:8090/v1", c1.OpenAIBaseURL())
	assert.Equal(t, "http://127.0.0.1:8090/healthz", c1.HealthURL())
	assert.Equal(t, "bob-s1-0.8b", c1.Model())
	assert.Equal(t, 384, c1.EmbeddingDims())

	c2, err := NewSystemOneClient(testSystemOneConfig("http://127.0.0.1:8090/proxy/bob-s1/v1/"))
	require.NoError(t, err)
	assert.Equal(t, "http://127.0.0.1:8090/proxy/bob-s1/v1", c2.OpenAIBaseURL())
	assert.Equal(t, "http://127.0.0.1:8090/proxy/bob-s1/healthz", c2.HealthURL())
}

func TestSystemOneClient_Health(t *testing.T) {
	var ready atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/healthz", r.URL.Path)
		assert.Equal(t, http.MethodGet, r.Method)
		w.Header().Set("Content-Type", "application/json")
		if !ready.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"message":"Model is not ready","type":"service_unavailable_error","code":"model_not_ready"}}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"status":"ok",
			"model_id":"bob-s1-0.8b",
			"checkpoint_id":"ckpt-1",
			"device":"cuda:0",
			"dtype":"bfloat16",
			"attn_implementation":"sdpa",
			"max_seq_len":8192
		}`))
	}))
	defer srv.Close()

	client, err := NewSystemOneClient(testSystemOneConfig(srv.URL+"/v1"), srv.Client())
	require.NoError(t, err)

	_, err = client.Health(context.Background())
	require.Error(t, err)
	var apiErr *SystemOneAPIError
	require.ErrorAs(t, err, &apiErr)
	assert.Equal(t, 503, apiErr.StatusCode)
	assert.Equal(t, "model_not_ready", apiErr.Code)

	ready.Store(true)
	h, err := client.Health(context.Background())
	require.NoError(t, err)
	assert.Equal(t, "ok", h.Status)
	assert.Equal(t, "bob-s1-0.8b", h.ModelID)
	assert.Equal(t, "ckpt-1", h.CheckpointID)
	assert.Equal(t, 8192, h.MaxSeqLen)
}

func TestSystemOneClient_DecideCompaction_SchemaAndCalibration(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/v1/chat/completions", r.URL.Path)
		assert.Equal(t, "Bearer s1-secret", r.Header.Get("Authorization"))

		rawBody := make([]byte, r.ContentLength)
		_, _ = r.Body.Read(rawBody)
		outer, proto, parts := assertValidOuterChatEnvelope(t, rawBody)
		assert.Nil(t, parts)
		assert.Equal(t, "bob-s1-0.8b", outer["model"])
		assert.Equal(t, float64(4096), proto["max_seq_len"])
		assert.Equal(t, "per_question", proto["prefix_mode"])
		assert.Equal(t, "head_tail", proto["truncation"])

		decisions, ok := proto["decisions"].([]any)
		require.True(t, ok)
		require.Len(t, decisions, 1)
		dec := decisions[0].(map[string]any)
		assert.Equal(t, "compaction", dec["task"])
		assert.Equal(t, "joint", dec["scoring_mode"])
		assert.Equal(t, true, dec["apply_calibration"])
		assert.Equal(t, true, dec["require_calibrated"])

		innerResp := `{
			"protocol":"bob-s1.decision.v1",
			"decisions":[{
				"id":"compaction",
				"task":"compaction",
				"scoring_mode":"joint",
				"choice":"skip",
				"choice_basis":"calibrated_argmax",
				"scores":[
					{"id":"skip","logit":-1.2,"probability":0.87},
					{"id":"compact","logit":0.3,"probability":0.13}
				],
				"probability_kind":"calibrated_affine",
				"expected_score":null,
				"calibration":{
					"profile":"cal_v2_4k",
					"applied":true,
					"mismatch_reason":null,
					"temperature":1.895898683669047,
					"bias":4.25,
					"balanced_threshold":0.8964872561924658,
					"risk_threshold_5pct":0.8393841862136965
				},
				"prefix_tokens":412,
				"suffix_tokens":28,
				"truncated":false
			}],
			"embedding":null,
			"preparation":{
				"prefix_mode":"per_question",
				"truncation_policy":"head_tail",
				"effective_max_seq_len":4096,
				"suffix_reserve":28,
				"prefix_tokens":412,
				"truncated":false
			}
		}`
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-1",
			"object":  "chat.completion",
			"created": 123,
			"model":   "bob-s1-0.8b",
			"choices": []map[string]any{
				{"index": 0, "message": map[string]any{"role": "assistant", "content": innerResp}, "finish_reason": "stop"},
			},
			"usage": map[string]any{"prompt_tokens": 440, "completion_tokens": 0, "total_tokens": 440},
		})
	}))
	defer srv.Close()

	cfg := testSystemOneConfig(srv.URL)
	cfg.SystemOneMaxSeqLen = 8192 // DecideCompaction must still clamp/override to 4096 when 0 passed
	client, err := NewSystemOneClient(cfg, srv.Client())
	require.NoError(t, err)

	entry, resp, err := client.DecideCompaction(context.Background(), "Goal: fix bug", 0)
	require.NoError(t, err)
	require.NotNil(t, entry)
	require.NotNil(t, resp)

	assert.Equal(t, "skip", entry.Choice)
	assert.Equal(t, "calibrated_affine", entry.ProbabilityKind)
	assert.True(t, entry.Calibration.Applied)
	require.NotNil(t, entry.Calibration.Profile)
	assert.Equal(t, "cal_v2_4k", *entry.Calibration.Profile)
	require.NotNil(t, entry.Calibration.RiskThreshold5Pct)
	assert.InDelta(t, 0.8393841862136965, *entry.Calibration.RiskThreshold5Pct, 1e-12)
	pSkip, ok := entry.Probability("skip")
	require.True(t, ok)
	assert.InDelta(t, 0.87, pSkip, 1e-9)
	assert.InDelta(t, 0.87, entry.MaxProbability(), 1e-9)
	assert.Equal(t, 440, resp.PromptTokens)
}

func TestSystemOneClient_MultimodalImagesAndHelpers(t *testing.T) {
	img1 := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("png-1"))
	img2 := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString([]byte("jpg-2"))

	// Prepare 128-dim base64 joint embedding
	vecBytes := make([]byte, 128*4)
	binary.LittleEndian.PutUint32(vecBytes[0:4], math.Float32bits(0.5))
	vecB64 := base64.StdEncoding.EncodeToString(vecBytes)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rawBody := make([]byte, r.ContentLength)
		_, _ = r.Body.Read(rawBody)
		_, proto, parts := assertValidOuterChatEnvelope(t, rawBody)

		if len(parts) > 0 {
			require.Len(t, parts, 3)
			assert.Equal(t, "image_url", parts[0].(map[string]any)["type"])
			assert.Equal(t, "image_url", parts[1].(map[string]any)["type"])
			assert.Equal(t, "text", parts[2].(map[string]any)["type"])
		}

		decs := proto["decisions"].([]any)
		dec := decs[0].(map[string]any)
		id := dec["id"].(string)
		choice := "completed"
		switch id {
		case "loop_guard":
			choice = "none"
		case "outcome_prefix":
			choice = "passed"
		}

		innerObj := map[string]any{
			"protocol": SystemOneProtocolV1,
			"decisions": []map[string]any{
				{
					"id":               id,
					"task":             dec["task"],
					"scoring_mode":     "joint",
					"choice":           choice,
					"choice_basis":     "uncalibrated_argmax",
					"scores":           []map[string]any{{"id": choice, "logit": 1.1, "probability": 0.9}},
					"probability_kind": "uncalibrated_softmax",
					"expected_score":   nil,
					"calibration": map[string]any{
						"profile": nil, "applied": false, "mismatch_reason": "no_profile",
					},
					"prefix_tokens": 50,
					"suffix_tokens": 12,
					"truncated":     false,
				},
			},
			"embedding": nil,
			"preparation": map[string]any{
				"prefix_mode": "per_question", "truncation_policy": "head_tail",
				"effective_max_seq_len": 8192, "suffix_reserve": 12, "prefix_tokens": 50, "truncated": false,
			},
		}
		if proto["embedding"] != nil {
			innerObj["embedding"] = map[string]any{
				"dimensions":      128,
				"encoding_format": "base64",
				"vector":          vecB64,
			}
		}
		innerBytes, _ := json.Marshal(innerObj)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"index": 0, "message": map[string]any{"role": "assistant", "content": string(innerBytes)}},
			},
		})
	}))
	defer srv.Close()

	client, err := NewSystemOneClient(testSystemOneConfig(srv.URL), srv.Client())
	require.NoError(t, err)

	lg, _, err := client.DecideLoopGuard(context.Background(), "state", []string{img1, img2})
	require.NoError(t, err)
	assert.Equal(t, "none", lg.Choice)

	op, _, err := client.DecideOutcomePrefix(context.Background(), "state", false)
	require.NoError(t, err)
	assert.Equal(t, "passed", op.Choice)

	custom, _, err := client.DecideCustom(context.Background(), "episode_status", "Classify status", []DecisionOptionSpec{
		{ID: "completed", Description: "done"},
		{ID: "ongoing", Description: "wip"},
	}, "ru text", []string{img1, img2})
	require.NoError(t, err)
	assert.Equal(t, "completed", custom.Choice)

	resp, err := client.Decide(context.Background(), DecisionRequest{
		State: "state",
		Decisions: []DecisionSpec{
			{ID: "custom_joint", Question: "Q", Options: []DecisionOptionSpec{{ID: "completed", Description: "y"}, {ID: "no", Description: "n"}}},
		},
		Embedding: &JointEmbeddingSpec{Dimensions: 128, EncodingFormat: "base64"},
	})
	require.NoError(t, err)
	require.NotNil(t, resp.Embedding)
	require.Len(t, resp.Embedding.Vector, 128)
	assert.InDelta(t, 0.5, resp.Embedding.Vector[0], 1e-6)
}

func TestSystemOneClient_RetryAndNonRetryErrors(t *testing.T) {
	t.Run("retries 429 and 503 up to success", func(t *testing.T) {
		var attempts atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := attempts.Add(1)
			w.Header().Set("Content-Type", "application/json")
			if n == 1 {
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"error":{"message":"Queue full","type":"rate_limit_error","code":"queue_full"}}`))
				return
			}
			if n == 2 {
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"message":"Warming up","type":"service_unavailable_error","code":"model_not_ready"}}`))
				return
			}
			_, _ = w.Write([]byte(`{
				"choices":[{"index":0,"message":{"role":"assistant","content":"{\"protocol\":\"bob-s1.decision.v1\",\"decisions\":[{\"id\":\"loop_guard\",\"scoring_mode\":\"joint\",\"choice\":\"none\",\"choice_basis\":\"uncalibrated_argmax\",\"scores\":[],\"probability_kind\":\"uncalibrated_softmax\",\"calibration\":{\"applied\":false},\"prefix_tokens\":10,\"suffix_tokens\":5,\"truncated\":false}],\"preparation\":{\"prefix_mode\":\"per_question\",\"truncation_policy\":\"head_tail\",\"effective_max_seq_len\":8192,\"truncated\":false}}"}}]
			}`))
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		client.retryBaseDelay = time.Millisecond

		entry, _, err := client.DecideLoopGuard(context.Background(), "s", nil)
		require.NoError(t, err)
		assert.Equal(t, "none", entry.Choice)
		assert.Equal(t, int32(3), attempts.Load())
	})

	for _, tc := range []struct {
		name   string
		status int
		code   string
	}{
		{name: "400 invalid_request", status: http.StatusBadRequest, code: "calibration_unavailable"},
		{name: "401 auth_error", status: http.StatusUnauthorized, code: "invalid_api_key"},
		{name: "413 payload_too_large", status: http.StatusRequestEntityTooLarge, code: "payload_too_large"},
	} {
		t.Run("never retries "+tc.name, func(t *testing.T) {
			var attempts atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"error": map[string]any{"message": "bad", "type": "error", "code": tc.code},
				})
			}))
			defer srv.Close()

			client, err := NewSystemOneClient(testSystemOneConfig(srv.URL), srv.Client())
			require.NoError(t, err)
			client.retryBaseDelay = time.Millisecond

			_, _, err = client.DecideCompaction(context.Background(), "s", 4096)
			require.Error(t, err)
			var apiErr *SystemOneAPIError
			require.ErrorAs(t, err, &apiErr)
			assert.Equal(t, tc.status, apiErr.StatusCode)
			assert.Equal(t, tc.code, apiErr.Code)
			assert.Equal(t, int32(1), attempts.Load())
		})
	}

	t.Run("invalid image data URI rejected client-side", func(t *testing.T) {
		client, err := NewSystemOneClient(testSystemOneConfig("http://127.0.0.1:8090"))
		require.NoError(t, err)
		_, _, err = client.DecideLoopGuard(context.Background(), "s", []string{"https://example.com/a.png"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "data:image")
	})

	t.Run("respects context cancellation during backoff", func(t *testing.T) {
		var attempts atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempts.Add(1)
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		client.retryBaseDelay = 200 * time.Millisecond

		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		_, _, err = client.DecideLoopGuard(ctx, "s", nil)
		require.Error(t, err)
		assert.True(t, errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled))
	})

	t.Run("recovers across ECONNREFUSED/ECONNRESET transport errors and concurrent retry policy updates", func(t *testing.T) {
		var attempts atomic.Int32
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			n := attempts.Add(1)
			switch n {
			case 1:
				return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
			case 2:
				return nil, &net.OpError{Op: "read", Net: "tcp", Err: syscall.ECONNRESET}
			case 3:
				return nil, io.EOF
			default:
				body := `{"choices":[{"index":0,"message":{"role":"assistant","content":"{\"protocol\":\"bob-s1.decision.v1\",\"decisions\":[{\"id\":\"loop_guard\",\"scoring_mode\":\"joint\",\"choice\":\"none\",\"choice_basis\":\"uncalibrated_argmax\",\"scores\":[],\"probability_kind\":\"uncalibrated_softmax\",\"calibration\":{\"applied\":false},\"prefix_tokens\":10,\"suffix_tokens\":5,\"truncated\":false}],\"preparation\":{\"prefix_mode\":\"per_question\",\"truncation_policy\":\"head_tail\",\"effective_max_seq_len\":8192,\"truncated\":false}}"}}]}`
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(body)),
				}, nil
			}
		})

		client, err := NewSystemOneClient(testSystemOneConfig("http://127.0.0.1:8090"), &http.Client{Transport: rt})
		require.NoError(t, err)
		client.SetRetryPolicy(6, time.Millisecond, 5*time.Millisecond)

		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 10; i++ {
				client.SetRetryPolicy(6, time.Millisecond, 5*time.Millisecond)
			}
		}()

		entry, _, err := client.DecideLoopGuard(context.Background(), "s", nil)
		wg.Wait()
		require.NoError(t, err)
		assert.Equal(t, "none", entry.Choice)
		assert.GreaterOrEqual(t, attempts.Load(), int32(4))
	})

	t.Run("DecideLoopGuard omits max_seq_len when client unset to preserve sub-4K sidecars", func(t *testing.T) {
		var capturedReq DecisionRequest
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var outer struct {
				Messages []struct {
					Content string `json:"content"`
				} `json:"messages"`
			}
			require.NoError(t, json.NewDecoder(r.Body).Decode(&outer))
			require.Len(t, outer.Messages, 1)
			require.NoError(t, json.Unmarshal([]byte(outer.Messages[0].Content), &capturedReq))
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"choices":[{"index":0,"message":{"role":"assistant","content":"{\"protocol\":\"bob-s1.decision.v1\",\"decisions\":[{\"id\":\"loop_guard\",\"task\":\"loop_guard\",\"scoring_mode\":\"joint\",\"choice\":\"intercept\",\"choice_basis\":\"calibrated_argmax\",\"scores\":[{\"id\":\"none\",\"logit\":-0.5,\"probability\":0.28},{\"id\":\"intercept\",\"logit\":0.4,\"probability\":0.58},{\"id\":\"force_synthesis\",\"logit\":-0.8,\"probability\":0.14}],\"probability_kind\":\"calibrated_temperature\",\"expected_score\":null,\"calibration\":{\"profile\":\"bob-s1-0.8b/loop_guard/cal_v3_jev114_4k\",\"applied\":true,\"mismatch_reason\":null,\"temperature\":1.0,\"bias\":0.0,\"balanced_threshold\":null,\"risk_threshold_5pct\":0.66},\"prefix_tokens\":42,\"suffix_tokens\":25,\"truncated\":false}],\"embedding\":null,\"preparation\":{\"prefix_mode\":\"per_question\",\"truncation_policy\":\"head_tail\",\"effective_max_seq_len\":4096,\"suffix_reserve\":25,\"prefix_tokens\":42,\"truncated\":false}}"}}]
			}`))
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)

		entry, _, err := client.DecideLoopGuard(context.Background(), "state", nil)
		require.NoError(t, err)
		assert.Nil(t, capturedReq.MaxSeqLen, "unset SystemOneMaxSeqLen must omit max_seq_len so sub-4K sidecars keep working")
		require.Len(t, capturedReq.Decisions, 1)
		require.NotNil(t, capturedReq.Decisions[0].ApplyCalibration)
		assert.True(t, *capturedReq.Decisions[0].ApplyCalibration)
		require.NotNil(t, capturedReq.Decisions[0].RequireCalibrated)
		assert.False(t, *capturedReq.Decisions[0].RequireCalibrated)

		assert.True(t, entry.Calibration.Applied)
		require.NotNil(t, entry.Calibration.RiskThreshold5Pct)
		assert.InDelta(t, 0.66, *entry.Calibration.RiskThreshold5Pct, 1e-9)
		pStall, ok := entry.StallProbability()
		require.True(t, ok)
		assert.InDelta(t, 0.72, pStall, 1e-9)

		// Configured max_seq_len (e.g. 2048 or 4096) is forwarded on DecideLoopGuard.
		cfgSub4K := testSystemOneConfig(srv.URL)
		cfgSub4K.SystemOneMaxSeqLen = 2048
		sub4KClient, err := NewSystemOneClient(cfgSub4K, srv.Client())
		require.NoError(t, err)
		_, _, err = sub4KClient.DecideLoopGuard(context.Background(), "state", nil)
		require.NoError(t, err)
		require.NotNil(t, capturedReq.MaxSeqLen)
		assert.Equal(t, 2048, *capturedReq.MaxSeqLen)
	})
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestSystemOneLiveSmoke(t *testing.T) {
	liveURL := os.Getenv("BOB_S1_TEST_URL")
	if liveURL == "" {
		t.Skip("set BOB_S1_TEST_URL to run live bob-s1 smoke test")
	}

	cfg := testSystemOneConfig(liveURL)
	cfg.SystemOneAPIKey = os.Getenv("BOB_S1_TEST_API_KEY")
	client, err := NewSystemOneClient(cfg)
	require.NoError(t, err)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	h, err := client.Health(ctx)
	require.NoError(t, err)
	assert.Equal(t, "ok", h.Status)

	entry, _, err := client.DecideCompaction(ctx, "Goal: verify live bob-s1 sidecar", 4096)
	require.NoError(t, err)
	assert.True(t, entry.Calibration.Applied)

	emb, err := NewSystemOneEmbedder(client, 384, 0)
	require.NoError(t, err)
	vec, err := emb.Embed(ctx, "live smoke test embedding")
	require.NoError(t, err)
	assert.Len(t, vec, 384)
}

func testJevSystemOneConfig(baseURL string) *config.Config {
	return &config.Config{
		OpenAIAPIKey:               "openai-must-not-leak",
		EmbeddingAPIKey:            "embedding-must-not-leak",
		SystemOneBaseURL:           baseURL,
		SystemOneAPIKey:            "jev-secret-key",
		SystemOneProtocol:          config.SystemOneProtocolJev,
		SystemOneModel:             "clef-flash",
		SystemOneTimeout:           5 * time.Second,
		SystemOneEmbeddingsEnabled: false,
	}
}

func TestSystemOneClient_JevValidationAndHealth(t *testing.T) {
	t.Run("requires non-empty model and rejects invalid protocol", func(t *testing.T) {
		cfgNoModel := testJevSystemOneConfig("https://api.example.com")
		cfgNoModel.SystemOneModel = ""
		_, err := NewSystemOneClient(cfgNoModel)
		require.ErrorContains(t, err, "SYSTEM1_MODEL is required")

		cfgBadProto := testJevSystemOneConfig("https://api.example.com")
		cfgBadProto.SystemOneProtocol = "unknown"
		_, err = NewSystemOneClient(cfgBadProto)
		require.ErrorContains(t, err, "invalid SYSTEM1_PROTOCOL")
	})

	t.Run("URL normalization, secret isolation, and embedder guard", func(t *testing.T) {
		cfg := testJevSystemOneConfig("https://openrouter.ai/api/v1")
		cfg.SystemOneAPIKey = ""
		client, err := NewSystemOneClient(cfg)
		require.NoError(t, err)
		assert.Equal(t, config.SystemOneProtocolJev, client.Protocol())
		assert.Equal(t, "https://openrouter.ai/api/v1/systemone", client.DecisionURL())
		assert.Empty(t, client.OpenAIBaseURL())
		assert.Empty(t, client.HealthURL())
		assert.Empty(t, client.apiKey)

		_, err = NewSystemOneEmbedder(client, 384, 0)
		require.ErrorContains(t, err, "EMBEDDING_*")
	})

	t.Run("Health returns unsupported without calling server", func(t *testing.T) {
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)

		_, err = client.Health(context.Background())
		require.ErrorContains(t, err, "not supported")
		assert.Equal(t, int32(0), hits.Load())
	})
}

func TestSystemOneClient_JevBuiltinAndCustomDecisions(t *testing.T) {
	t.Run("DecideCompaction, DecideLoopGuard, DecideOutcomePrefix canonical rubrics", func(t *testing.T) {
		var gotAuth string
		var gotPath string
		var gotBody map[string]any

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			gotPath = r.URL.Path
			assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
			raw, readErr := io.ReadAll(r.Body)
			require.NoError(t, readErr)
			require.NoError(t, json.Unmarshal(raw, &gotBody))

			qs := gotBody["questions"].(map[string]any)
			w.Header().Set("Content-Type", "application/json")
			switch {
			case qs["compaction"] != nil:
				_, _ = w.Write([]byte(`{
					"model":"clef-flash-2026",
					"answers":{
						"compaction":{
							"type":"choice",
							"choice":"compact",
							"confidence":0.91,
							"probabilities":{"skip":0.18,"compact":0.82}
						}
					},
					"usage":{"input_tokens":312,"output_tokens":0}
				}`))
			case qs["loop_guard"] != nil:
				_, _ = w.Write([]byte(`{
					"model":"clef-flash-2026",
					"answers":{
						"loop_guard":{
							"choice":"intercept",
							"probabilities":{"none":0.12,"intercept":0.75,"force_synthesis":0.13}
						}
					},
					"usage":{"input_tokens":210,"output_tokens":0}
				}`))
			case qs["outcome_prefix"] != nil:
				_, _ = w.Write([]byte(`{
					"model":"clef-flash-2026",
					"answers":{
						"outcome_prefix":{
							"type":"choice",
							"choice":"passed",
							"probabilities":{"failed":0.05,"passed":1.0005}
						}
					},
					"usage":{"input_tokens":140,"output_tokens":0}
				}`))
			default:
				http.Error(w, "unexpected question", http.StatusBadRequest)
			}
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)

		compEntry, compResp, err := client.DecideCompaction(context.Background(), "goal state", 4096)
		require.NoError(t, err)
		assert.Equal(t, "/v1/systemone", gotPath)
		assert.Equal(t, "Bearer jev-secret-key", gotAuth)
		assert.Equal(t, "clef-flash", gotBody["model"])
		assert.Equal(t, "goal state", gotBody["state"])
		compQ := gotBody["questions"].(map[string]any)["compaction"].(map[string]any)
		assert.Equal(t, "choice", compQ["type"])
		assert.Equal(t, "Should the observed task state be compacted now?", compQ["instructions"])
		compCriteria := compQ["criteria"].(map[string]any)
		assert.Equal(t, "Keep raw context; no coherent verified checkpoint yet.", compCriteria["skip"])
		assert.Equal(t, "Summarize a coherent verified checkpoint into task state.", compCriteria["compact"])

		assert.Equal(t, "compact", compEntry.Choice)
		assert.Equal(t, SystemOneProbabilityKindProviderCalibrated, compEntry.ProbabilityKind)
		assert.True(t, compEntry.Calibration.Applied)
		require.NotNil(t, compEntry.Calibration.Profile)
		assert.Equal(t, "jev:clef-flash-2026", *compEntry.Calibration.Profile)
		assert.Equal(t, 312, compResp.PromptTokens)
		assert.GreaterOrEqual(t, compResp.Latency, time.Duration(0))
		require.Len(t, compEntry.Scores, 2)
		assert.Equal(t, "skip", compEntry.Scores[0].ID)
		assert.InDelta(t, 0.18, compEntry.Scores[0].Probability, 1e-9)
		assert.Equal(t, "compact", compEntry.Scores[1].ID)
		assert.InDelta(t, 0.82, compEntry.Scores[1].Probability, 1e-9)

		loopEntry, loopResp, err := client.DecideLoopGuard(context.Background(), "loop state", nil)
		require.NoError(t, err)
		assert.Equal(t, "intercept", loopEntry.Choice)
		assert.Equal(t, 210, loopResp.PromptTokens)
		loopQ := gotBody["questions"].(map[string]any)["loop_guard"].(map[string]any)
		assert.Equal(t, "Is this proposed tool execution stuck in a repeating loop?", loopQ["instructions"])
		stallP, ok := loopEntry.StallProbability()
		require.True(t, ok)
		assert.InDelta(t, 0.88, stallP, 1e-9)

		outEntry, _, err := client.DecideOutcomePrefix(context.Background(), "progress", true)
		require.NoError(t, err)
		assert.Equal(t, "passed", outEntry.Choice)
		outQ := gotBody["questions"].(map[string]any)["outcome_prefix"].(map[string]any)
		assert.Equal(t, "Does the observed progress suggest eventual task success?", outQ["instructions"])
		pPassed, ok := outEntry.Probability("passed")
		require.True(t, ok)
		assert.Equal(t, 1.0, pPassed)
	})

	t.Run("DecideCustom supports text, multimodal images, and empty auth header", func(t *testing.T) {
		var gotAuth string
		var gotState any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			var body map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			gotState = body["state"]
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"model":"kev-1",
				"answers":{
					"episode_task_status":{
						"type":"choice",
						"choice":"completed",
						"probabilities":{"completed":0.9,"ongoing":0.1}
					}
				},
				"usage":{"input_tokens":50,"output_tokens":0}
			}`))
		}))
		defer srv.Close()

		cfg := testJevSystemOneConfig(srv.URL)
		cfg.SystemOneAPIKey = ""
		client, err := NewSystemOneClient(cfg, srv.Client())
		require.NoError(t, err)

		img := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("pngdata"))
		entry, _, err := client.DecideCustom(context.Background(), "episode_task_status", "Classify status", []DecisionOptionSpec{
			{ID: "completed", Description: "done"},
			{ID: "ongoing", Description: "wip"},
		}, "transcript", []string{img})
		require.NoError(t, err)
		assert.Empty(t, gotAuth)
		assert.Equal(t, "completed", entry.Choice)
		parts, ok := gotState.([]any)
		require.True(t, ok)
		require.Len(t, parts, 2)
		assert.Equal(t, "image_url", parts[0].(map[string]any)["type"])
		assert.Equal(t, "text", parts[1].(map[string]any)["type"])

		_, _, err = client.DecideCustom(context.Background(), "episode_task_status", "Classify status", []DecisionOptionSpec{
			{ID: "completed", Description: "done"},
			{ID: "ongoing", Description: "wip"},
		}, "transcript", []string{"https://example.com/remote.png"})
		require.ErrorContains(t, err, "data:image")
	})

	t.Run("rejects joint embedding requests on jev", func(t *testing.T) {
		client, err := NewSystemOneClient(testJevSystemOneConfig("https://api.example.com"))
		require.NoError(t, err)
		_, err = client.Decide(context.Background(), DecisionRequest{
			State: "s",
			Decisions: []DecisionSpec{
				{ID: "compaction", Task: SystemOneTaskCompaction},
			},
			Embedding: &JointEmbeddingSpec{Dimensions: 128},
		})
		require.ErrorContains(t, err, "joint embedding")
	})
}

func TestSystemOneClient_JevResponseValidation(t *testing.T) {
	cases := []struct {
		name    string
		body    string
		wantErr string
	}{
		{
			name:    "missing answer for decision id",
			body:    `{"model":"clef","answers":{}}`,
			wantErr: "missing answer",
		},
		{
			name:    "mismatched type rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"score","choice":"skip","probabilities":{"skip":0.5,"compact":0.5}}}}`,
			wantErr: "unsupported type",
		},
		{
			name:    "null type rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":null,"choice":"skip","probabilities":{"skip":0.5,"compact":0.5}}}}`,
			wantErr: "unsupported null type",
		},
		{
			name:    "whitespace-only type rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"   ","choice":"skip","probabilities":{"skip":0.5,"compact":0.5}}}}`,
			wantErr: "unsupported type",
		},
		{
			name:    "empty choice rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"","probabilities":{"skip":0.5,"compact":0.5}}}}`,
			wantErr: "empty choice",
		},
		{
			name:    "unexpected choice rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"defer","probabilities":{"skip":0.5,"compact":0.5}}}}`,
			wantErr: "unexpected choice",
		},
		{
			name:    "missing option probability rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":0.9}}}}`,
			wantErr: "missing probability",
		},
		{
			name:    "null option probability rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":null,"compact":0.1}}}}`,
			wantErr: "missing probability",
		},
		{
			name:    "negative probability rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":-0.1,"compact":0.5}}}}`,
			wantErr: "invalid probability",
		},
		{
			name:    "probability above tolerance rejected",
			body:    `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":1.05,"compact":0.0}}}}`,
			wantErr: "invalid probability",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()

			client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
			require.NoError(t, err)
			_, _, err = client.DecideCompaction(context.Background(), "s", 4096)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestSystemOneClient_JevRetrySecurityAndProtocolIsolation(t *testing.T) {
	t.Run("retries 429, 500, and 503 up to success", func(t *testing.T) {
		var attempts atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := attempts.Add(1)
			w.Header().Set("Content-Type", "application/json")
			switch n {
			case 1:
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"error":{"message":"rate limited"}}`))
			case 2:
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte(`{"error":{"message":"server error"}}`))
			case 3:
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"message":"unavailable"}}`))
			default:
				_, _ = w.Write([]byte(`{"model":"clef","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":0.8,"compact":0.2}}}}`))
			}
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		client.SetRetryPolicy(5, time.Millisecond, 5*time.Millisecond)

		entry, _, err := client.DecideCompaction(context.Background(), "s", 4096)
		require.NoError(t, err)
		assert.Equal(t, "skip", entry.Choice)
		assert.Equal(t, int32(4), attempts.Load())
	})

	t.Run("never retries 400 or 401 and redacts api key from bounded error", func(t *testing.T) {
		var attempts atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempts.Add(1)
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte("bad key jev-secret-key " + strings.Repeat("z", maxSystemOneErrorBodyBytes*2)))
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		client.SetRetryPolicy(3, time.Millisecond, 5*time.Millisecond)

		_, _, err = client.DecideCompaction(context.Background(), "s", 4096)
		require.Error(t, err)
		assert.Equal(t, int32(1), attempts.Load())
		assert.NotContains(t, err.Error(), "jev-secret-key")
		assert.Contains(t, err.Error(), "[REDACTED]")
		assert.Less(t, len(err.Error()), 1024)
	})

	t.Run("redacts api key echoed in HTTP 200 model, type, and choice fields", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			body string
			ok   bool
		}{
			{
				name: "model field",
				body: `{"model":"echo-jev-secret-key","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":0.8,"compact":0.2}}}}`,
				ok:   true,
			},
			{
				name: "type field",
				body: `{"model":"clef","answers":{"compaction":{"type":"jev-secret-key","choice":"skip","probabilities":{"skip":0.8,"compact":0.2}}}}`,
				ok:   false,
			},
			{
				name: "choice field",
				body: `{"model":"clef","answers":{"compaction":{"type":"choice","choice":"jev-secret-key","probabilities":{"skip":0.8,"compact":0.2}}}}`,
				ok:   false,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(tc.body))
				}))
				defer srv.Close()

				client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
				require.NoError(t, err)
				entry, _, err := client.DecideCompaction(context.Background(), "s", 4096)
				if tc.ok {
					require.NoError(t, err)
					require.NotNil(t, entry.Calibration.Profile)
					assert.NotContains(t, *entry.Calibration.Profile, "jev-secret-key")
					assert.Contains(t, *entry.Calibration.Profile, "[REDACTED]")
				} else {
					require.Error(t, err)
					assert.NotContains(t, err.Error(), "jev-secret-key")
					assert.Contains(t, err.Error(), "[REDACTED]")
				}
			})
		}
	})

	t.Run("redacts api key straddling 512-byte truncation boundary", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(strings.Repeat("a", 500) + "jev-secret-key" + strings.Repeat("b", 100)))
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		client.SetRetryPolicy(1, time.Millisecond, time.Millisecond)

		_, _, err = client.DecideCompaction(context.Background(), "s", 4096)
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "jev-secret-key")
		assert.NotContains(t, err.Error(), "jev-sec")
		assert.Contains(t, err.Error(), "[REDACTED]")
	})

	t.Run("omits empty text part for image-only jev request", func(t *testing.T) {
		var gotState any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			gotState = body["state"]
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"model":"clef","answers":{"loop_guard":{"type":"choice","choice":"none","probabilities":{"none":0.9,"intercept":0.05,"force_synthesis":0.05}}}}`))
		}))
		defer srv.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		img := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("img"))
		_, _, err = client.DecideLoopGuard(context.Background(), "", []string{img})
		require.NoError(t, err)
		parts, ok := gotState.([]any)
		require.True(t, ok)
		require.Len(t, parts, 1)
		assert.Equal(t, "image_url", parts[0].(map[string]any)["type"])
	})

	t.Run("refuses cross-origin redirect without retrying", func(t *testing.T) {
		var sourceHits, targetHits atomic.Int32
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			targetHits.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		defer target.Close()

		redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			sourceHits.Add(1)
			http.Redirect(w, r, target.URL+"/v1/systemone", http.StatusTemporaryRedirect)
		}))
		defer redir.Close()

		client, err := NewSystemOneClient(testJevSystemOneConfig(redir.URL), redir.Client())
		require.NoError(t, err)
		client.SetRetryPolicy(4, time.Millisecond, 5*time.Millisecond)

		_, _, err = client.DecideCompaction(context.Background(), "s", 4096)
		require.ErrorContains(t, err, "cross-origin redirect")
		assert.Equal(t, int32(1), sourceHits.Load())
		assert.Equal(t, int32(0), targetHits.Load())
	})

	t.Run("bob-s1 and jev hit separate endpoints", func(t *testing.T) {
		var paths []string
		var mu sync.Mutex
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			paths = append(paths, r.URL.Path)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			if r.URL.Path == "/v1/systemone" {
				_, _ = w.Write([]byte(`{"model":"clef","answers":{"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":0.7,"compact":0.3}}}}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":"{\"protocol\":\"bob-s1.decision.v1\",\"decisions\":[{\"id\":\"compaction\",\"task\":\"compaction\",\"scoring_mode\":\"joint\",\"choice\":\"skip\",\"choice_basis\":\"calibrated_argmax\",\"scores\":[],\"probability_kind\":\"calibrated_affine\",\"calibration\":{\"applied\":true},\"prefix_tokens\":1,\"suffix_tokens\":1,\"truncated\":false}],\"preparation\":{\"prefix_mode\":\"per_question\",\"truncation_policy\":\"head_tail\",\"effective_max_seq_len\":4096,\"truncated\":false}}"}}]}`))
		}))
		defer srv.Close()

		bobs1, err := NewSystemOneClient(testSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		_, _, err = bobs1.DecideCompaction(context.Background(), "s", 4096)
		require.NoError(t, err)

		jev, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		_, _, err = jev.DecideCompaction(context.Background(), "s", 4096)
		require.NoError(t, err)

		assert.Equal(t, []string{"/v1/chat/completions", "/v1/systemone"}, paths)
	})

	t.Run("multi-question jev response keeps usage at request level without duplicating per entry", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"model":"clef",
				"answers":{
					"compaction":{"type":"choice","choice":"skip","probabilities":{"skip":0.7,"compact":0.3}},
					"outcome_prefix":{"type":"choice","choice":"passed","probabilities":{"failed":0.2,"passed":0.8}}
				},
				"usage":{"input_tokens":500,"output_tokens":20}
			}`))
		}))
		defer srv.Close()

		jev, err := NewSystemOneClient(testJevSystemOneConfig(srv.URL), srv.Client())
		require.NoError(t, err)
		resp, err := jev.Decide(context.Background(), DecisionRequest{
			State: "s",
			Decisions: []DecisionSpec{
				{ID: "compaction", Task: SystemOneTaskCompaction},
				{ID: "outcome_prefix", Task: SystemOneTaskOutcomePrefix},
			},
		})
		require.NoError(t, err)
		assert.Equal(t, 500, resp.PromptTokens)
		require.Len(t, resp.Decisions, 2)
		assert.Equal(t, 0, resp.Decisions[0].PrefixTokens)
		assert.Equal(t, 0, resp.Decisions[0].SuffixTokens)
		assert.Equal(t, 0, resp.Decisions[1].PrefixTokens)
		assert.Equal(t, 0, resp.Decisions[1].SuffixTokens)
	})
}
