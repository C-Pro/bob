package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"bob/internal/config"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProbeBackend_DiscoveryAndVersionedBasePaths(t *testing.T) {
	t.Run("appends /models to versioned base path without hardcoding /v1/models", func(t *testing.T) {
		var gotPath, gotAuth string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotPath = r.URL.Path
			gotAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4-35B-A3B"},{"id":"other-model"}]}`))
		}))
		defer srv.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:      "tier1",
			BaseURL:   srv.URL + "/api/v1/",
			Model:     "qwen4-35B-A3B",
			AdapterID: "lora-r1",
		})
		assert.Equal(t, "/api/v1/models", gotPath)
		assert.Empty(t, gotAuth, "keyless loopback probe must not send Authorization header")
		assert.True(t, res.Reachable)
		assert.Equal(t, http.StatusOK, res.HTTPStatus)
		assert.Equal(t, ModelListedTrue, res.ModelListed)
		assert.Equal(t, AdapterVerifiedOperatorAsserted, res.AdapterVerified)
		assert.Nil(t, res.ToolCallVerified)
		assert.Empty(t, res.Error)
	})

	t.Run("reports model_listed=false and server-reported adapter verified", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"other-model","adapters":["lora-v2"]}]}`))
		}))
		defer srv.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:      "tier1",
			BaseURL:   srv.URL + "/v1beta/openai/",
			APIKey:    "sk-test-123",
			Model:     "missing-model",
			AdapterID: "lora-v2",
		})
		assert.True(t, res.Reachable)
		assert.Equal(t, ModelListedFalse, res.ModelListed)
		assert.Equal(t, AdapterVerifiedServerReported, res.AdapterVerified)
	})

	t.Run("treats 404, 405, and 501 discovery responses as unknown", func(t *testing.T) {
		for _, status := range []int{http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented} {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(status)
			}))
			res := ProbeBackend(context.Background(), ProbeOptions{
				Role:      "tier1",
				BaseURL:   srv.URL + "/v1",
				Model:     "qwen4",
				AdapterID: "lora-r1",
			})
			srv.Close()
			assert.True(t, res.Reachable)
			assert.Equal(t, status, res.HTTPStatus)
			assert.Equal(t, ModelListedUnknown, res.ModelListed)
			assert.Equal(t, AdapterVerifiedOperatorAsserted, res.AdapterVerified)
			assert.Empty(t, res.Error)
		}
	})

	t.Run("refuses cross-origin redirects", func(t *testing.T) {
		targetHits := 0
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			targetHits++
			_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
		}))
		defer target.Close()

		origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, target.URL+"/models", http.StatusFound)
		}))
		defer origin.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier2",
			BaseURL: origin.URL,
			APIKey:  "secret-redirect-key",
			Model:   "m",
		})
		assert.False(t, res.Reachable)
		assert.Equal(t, ModelListedUnknown, res.ModelListed)
		assert.Contains(t, res.Error, "cross-origin redirect")
		assert.NotContains(t, res.Error, "secret-redirect-key")
		assert.Equal(t, 0, targetHits)
	})

	t.Run("bounds error body reads and redacts API keys", func(t *testing.T) {
		hugeErr := "bad key super-secret-probe-key " + strings.Repeat("x", 32*1024)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(hugeErr))
		}))
		defer srv.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier2",
			BaseURL: srv.URL,
			APIKey:  "super-secret-probe-key",
			Model:   "m",
		})
		assert.True(t, res.Reachable)
		assert.Equal(t, http.StatusUnauthorized, res.HTTPStatus)
		assert.Equal(t, ModelListedUnknown, res.ModelListed)
		assert.NotContains(t, res.Error, "super-secret-probe-key")
		assert.NotContains(t, res.Error, "xxxx")
		assert.Equal(t, "HTTP 401", res.Error)
	})

	t.Run("rejects query-bearing base URL and does not leak secret path on transport error", func(t *testing.T) {
		resQuery := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: "http://127.0.0.1:8080/v1?api_key=leak-me",
			Model:   "m",
		})
		assert.False(t, resQuery.Reachable)
		assert.NotContains(t, resQuery.Error, "leak-me")
		assert.Contains(t, resQuery.Error, "query")

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
		closedURL := srv.URL
		srv.Close()
		resClosed := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: closedURL + "/secret-gw-token/v1",
			Model:   "m",
		})
		assert.False(t, resClosed.Reachable)
		assert.NotContains(t, resClosed.Error, "secret-gw-token")
		assert.Equal(t, "transport request failed", resClosed.Error)
	})

	t.Run("malformed 200 discovery stays unknown and model ID equal to adapter ID stays operator_asserted", func(t *testing.T) {
		for _, body := range []string{`{}`, `{"data":null}`, `{"error":{"message":"oops"}}`} {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(body))
			}))
			res := ProbeBackend(context.Background(), ProbeOptions{
				Role:    "tier1",
				BaseURL: srv.URL + "/v1",
				Model:   "qwen4",
			})
			srv.Close()
			assert.True(t, res.Reachable)
			assert.Equal(t, ModelListedUnknown, res.ModelListed, "body=%s", body)
		}

		// Explicit empty data array yields model_listed=false.
		emptySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[]}`))
		}))
		resEmpty := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: emptySrv.URL + "/v1",
			Model:   "qwen4",
		})
		emptySrv.Close()
		assert.Equal(t, ModelListedFalse, resEmpty.ModelListed)

		// Model ID == adapter_id without explicit adapters metadata must remain operator_asserted.
		matchSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"my-lora-v1"}]}`))
		}))
		resMatch := ProbeBackend(context.Background(), ProbeOptions{
			Role:      "tier1",
			BaseURL:   matchSrv.URL + "/v1",
			Model:     "my-lora-v1",
			AdapterID: "my-lora-v1",
		})
		matchSrv.Close()
		assert.Equal(t, ModelListedTrue, resMatch.ModelListed)
		assert.Equal(t, AdapterVerifiedOperatorAsserted, resMatch.AdapterVerified)
	})

	t.Run("enforces explicit probe timeout", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(150 * time.Millisecond)
			_, _ = w.Write([]byte(`{"data":[]}`))
		}))
		defer srv.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: srv.URL + "/v1",
			Model:   "qwen4",
			Timeout: 30 * time.Millisecond,
		})
		assert.False(t, res.Reachable)
		assert.Equal(t, "request timed out", res.Error)
	})
}

func TestProbeBackend_SyntheticSmoke(t *testing.T) {
	t.Run("smoke succeeds on minimal completion and valid echo_ping tool call", func(t *testing.T) {
		callCount := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.URL.Path == "/v1/models" {
				_, _ = w.Write([]byte(`{"data":[{"id":"qwen4"}]}`))
				return
			}
			callCount++
			if callCount == 1 {
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"OK"}}]}`))
				return
			}
			resp := map[string]any{
				"choices": []map[string]any{{
					"message": map[string]any{
						"role": "assistant",
						"tool_calls": []map[string]any{{
							"id":   "call_1",
							"type": "function",
							"function": map[string]any{
								"name":      "echo_ping",
								"arguments": `{"ping":"pong"}`,
							},
						}},
					},
				}},
			}
			_ = json.NewEncoder(w).Encode(resp)
		}))
		defer srv.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: srv.URL + "/v1",
			Model:   "qwen4",
			Smoke:   true,
		})
		assert.True(t, res.Reachable)
		assert.Equal(t, ModelListedTrue, res.ModelListed)
		require.NotNil(t, res.ToolCallVerified)
		assert.True(t, *res.ToolCallVerified)
		assert.Empty(t, res.Error)
		assert.Equal(t, 2, callCount)
	})

	t.Run("smoke fails when tool call is missing", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.URL.Path == "/v1/models" {
				_, _ = w.Write([]byte(`{"data":[{"id":"qwen4"}]}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"no tools"}}]}`))
		}))
		defer srv.Close()

		res := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: srv.URL + "/v1",
			Model:   "qwen4",
			Smoke:   true,
		})
		assert.True(t, res.Reachable)
		require.NotNil(t, res.ToolCallVerified)
		assert.False(t, *res.ToolCallVerified)
		assert.Contains(t, res.Error, "no tool_calls")
	})

	t.Run("smoke enforces body limits and refuses cross-origin redirects", func(t *testing.T) {
		bigSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.URL.Path == "/v1/models" {
				_, _ = w.Write([]byte(`{"data":[{"id":"qwen4"}]}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"` + strings.Repeat("a", maxProbeResponseBodyBytes+1024) + `"}}]}`))
		}))
		defer bigSrv.Close()

		resBig := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier1",
			BaseURL: bigSrv.URL + "/v1",
			Model:   "qwen4",
			Smoke:   true,
		})
		assert.True(t, resBig.Reachable)
		require.NotNil(t, resBig.ToolCallVerified)
		assert.False(t, *resBig.ToolCallVerified)
		assert.Contains(t, resBig.Error, "exceeded limit")

		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"OK"}}]}`))
		}))
		defer target.Close()
		origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				_, _ = w.Write([]byte(`{"data":[{"id":"qwen4"}]}`))
				return
			}
			http.Redirect(w, r, target.URL+"/v1/chat/completions", http.StatusTemporaryRedirect)
		}))
		defer origin.Close()

		resRedir := ProbeBackend(context.Background(), ProbeOptions{
			Role:    "tier2",
			BaseURL: origin.URL + "/v1",
			APIKey:  "smoke-secret-key",
			Model:   "qwen4",
			Smoke:   true,
		})
		require.NotNil(t, resRedir.ToolCallVerified)
		assert.False(t, *resRedir.ToolCallVerified)
		assert.Contains(t, resRedir.Error, "cross-origin redirect")
		assert.NotContains(t, resRedir.Error, "smoke-secret-key")
	})
}

func TestProbeSystemOne(t *testing.T) {
	t.Run("bob-s1 healthz reports reachable and matching model", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			assert.Equal(t, "/healthz", r.URL.Path)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_id":"bob-s1-0.8b"}`))
		}))
		defer srv.Close()

		cfg := config.Defaults()
		cfg.SystemOneBaseURL = srv.URL
		cfg.SystemOneProtocol = config.SystemOneProtocolBobS1
		cfg.SystemOneModel = "bob-s1-0.8b"

		res := ProbeSystemOne(context.Background(), cfg, srv.Client())
		assert.True(t, res.Reachable)
		assert.Equal(t, ModelListedTrue, res.ModelListed)
		assert.Empty(t, res.Error)
	})

	t.Run("jev protocol skips healthz cleanly", func(t *testing.T) {
		cfg := config.Defaults()
		cfg.SystemOneBaseURL = "https://api.example.com/v1"
		cfg.SystemOneProtocol = config.SystemOneProtocolJev
		cfg.SystemOneModel = "clef-flash"

		res := ProbeSystemOne(context.Background(), cfg, nil)
		assert.True(t, res.Skipped)
		assert.Equal(t, ModelListedUnknown, res.ModelListed)
		assert.Empty(t, res.Error)
	})

	t.Run("bob-s1 separates HTTP reachability from unhealthy/error status", func(t *testing.T) {
		srv503 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte("emb-secret-leak"))
		}))
		defer srv503.Close()

		cfg := config.Defaults()
		cfg.SystemOneBaseURL = srv503.URL
		cfg.SystemOneProtocol = config.SystemOneProtocolBobS1
		cfg.SystemOneModel = "bob-s1-0.8b"
		cfg.EmbeddingAPIKey = "emb-secret-leak"

		res := ProbeSystemOne(context.Background(), cfg, srv503.Client())
		assert.True(t, res.Reachable)
		assert.Equal(t, http.StatusServiceUnavailable, res.HTTPStatus)
		assert.Equal(t, "HTTP 503", res.Error)
		assert.NotContains(t, res.Error, "emb-secret-leak")
	})
}

func TestProbeBackend_TrustedInventoryBinding(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/models") {
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4"}]}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"OK"}}]}`))
	}))
	defer srv.Close()

	baseSHA := strings.Repeat("a", 64)
	adapterSHA := strings.Repeat("b", 64)

	// /models HTTP 200 alone NEVER proves resident weights.
	noInv := ProbeBackend(context.Background(), ProbeOptions{
		Role:      "tier1",
		BaseURL:   srv.URL + "/v1",
		Model:     "qwen4",
		AdapterID: "peso-v2",
	})
	assert.True(t, noInv.Reachable)
	assert.Equal(t, ModelListedTrue, noInv.ModelListed)
	assert.False(t, noInv.WeightsVerified)
	assert.False(t, noInv.InventoryBound)
	assert.Equal(t, AdapterVerifiedOperatorAsserted, noInv.AdapterVerified)

	// Matching trusted inventory certifies weights_verified.
	okRes := ProbeBackend(context.Background(), ProbeOptions{
		Role:      "tier1",
		BaseURL:   srv.URL + "/v1",
		Model:     "qwen4",
		AdapterID: "peso-v2",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
			Quantization:             "Q8_0",
			ExpectedQuantization:     "Q8_0",
			ActiveAdapterSHA256:      adapterSHA,
			ExpectedAdapterSHA256:    adapterSHA,
			StartupArgs:              []string{"-c", "4096"},
			ExpectedStartupArgs:      []string{"-c", "4096"},
		},
	})
	assert.True(t, okRes.WeightsVerified)
	assert.True(t, okRes.InventoryBound)
	assert.Equal(t, AdapterVerifiedInventoryBound, okRes.AdapterVerified)
	assert.Empty(t, okRes.Error)

	// Base digest mismatch fails closed.
	badBase := ProbeBackend(context.Background(), ProbeOptions{
		Role:    "tier1",
		BaseURL: srv.URL + "/v1",
		Model:   "qwen4",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         strings.Repeat("c", 64),
			ExpectedBaseDigestSHA256: baseSHA,
		},
	})
	assert.False(t, badBase.WeightsVerified)
	assert.False(t, badBase.InventoryBound)
	assert.Contains(t, badBase.Error, "base_digest_sha256 mismatch")

	// Missing expected_base_digest_sha256 fails closed.
	missingExpBase := ProbeBackend(context.Background(), ProbeOptions{
		Role:    "tier1",
		BaseURL: srv.URL + "/v1",
		Model:   "qwen4",
		TrustedInventory: &ProbeInventory{
			Endpoint:         srv.URL,
			InstanceID:       "inst-1",
			ExecutableBuild:  "llama-b13146",
			BaseDigestSHA256: baseSHA,
		},
	})
	assert.False(t, missingExpBase.WeightsVerified)
	assert.Contains(t, missingExpBase.Error, "expected_base_digest_sha256 is missing or invalid")

	// Wrong endpoint origin fails closed.
	badOrigin := ProbeBackend(context.Background(), ProbeOptions{
		Role:    "tier1",
		BaseURL: srv.URL + "/v1",
		Model:   "qwen4",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 "http://127.0.0.1:1",
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
		},
	})
	assert.False(t, badOrigin.WeightsVerified)
	assert.Contains(t, badOrigin.Error, "endpoint origin mismatch")

	// Model not listed fails closed even with HTTP 200.
	unlisted := ProbeBackend(context.Background(), ProbeOptions{
		Role:    "tier1",
		BaseURL: srv.URL + "/v1",
		Model:   "missing-model",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
		},
	})
	assert.False(t, unlisted.WeightsVerified)
	assert.Contains(t, unlisted.Error, "successful model discovery")

	// Adapter digest mismatch fails closed.
	badAdapter := ProbeBackend(context.Background(), ProbeOptions{
		Role:      "tier1",
		BaseURL:   srv.URL + "/v1",
		Model:     "qwen4",
		AdapterID: "peso-v2",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
			ActiveAdapterSHA256:      strings.Repeat("d", 64),
			ExpectedAdapterSHA256:    adapterSHA,
		},
	})
	assert.False(t, badAdapter.WeightsVerified)
	assert.Contains(t, badAdapter.Error, "active_adapter_sha256 mismatch")

	// Malformed/missing expected adapter digest fails closed when adapter is set.
	malformedAdapter := ProbeBackend(context.Background(), ProbeOptions{
		Role:      "tier1",
		BaseURL:   srv.URL + "/v1",
		Model:     "qwen4",
		AdapterID: "peso-v2",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
			ActiveAdapterSHA256:      "not-a-sha",
			ExpectedAdapterSHA256:    "not-a-sha",
		},
	})
	assert.False(t, malformedAdapter.WeightsVerified)
	assert.Contains(t, malformedAdapter.Error, "active_adapter_sha256 is missing or invalid")

	// Missing expected_adapter_sha256 fails closed when active adapter digest is provided.
	missingExpAdapter := ProbeBackend(context.Background(), ProbeOptions{
		Role:      "tier1",
		BaseURL:   srv.URL + "/v1",
		Model:     "qwen4",
		AdapterID: "peso-v2",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
			ActiveAdapterSHA256:      adapterSHA,
		},
	})
	assert.False(t, missingExpAdapter.WeightsVerified)
	assert.Contains(t, missingExpAdapter.Error, "expected_adapter_sha256 is missing or invalid")

	// Quantization and startup_args mismatches fail closed.
	badQuant := ProbeBackend(context.Background(), ProbeOptions{
		Role:    "tier1",
		BaseURL: srv.URL + "/v1",
		Model:   "qwen4",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
			Quantization:             "Q4_K_M",
			ExpectedQuantization:     "Q8_0",
		},
	})
	assert.False(t, badQuant.WeightsVerified)
	assert.Contains(t, badQuant.Error, "quantization mismatch")

	badArgs := ProbeBackend(context.Background(), ProbeOptions{
		Role:    "tier1",
		BaseURL: srv.URL + "/v1",
		Model:   "qwen4",
		TrustedInventory: &ProbeInventory{
			Endpoint:                 srv.URL,
			InstanceID:               "inst-1",
			ExecutableBuild:          "llama-b13146",
			BaseDigestSHA256:         baseSHA,
			ExpectedBaseDigestSHA256: baseSHA,
			StartupArgs:              []string{"-c", "2048"},
			ExpectedStartupArgs:      []string{"-c", "4096"},
		},
	})
	assert.False(t, badArgs.WeightsVerified)
	assert.Contains(t, badArgs.Error, "startup_args mismatch")
}
