package websearch

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"bob/internal/tools/tavily"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWikipediaProviderSuccessAndSnippetCleanup(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, http.MethodGet, r.Method)
		assert.Equal(t, DefaultWikipediaUserAgent, r.Header.Get("User-Agent"))
		q := r.URL.Query()
		assert.Equal(t, "query", q.Get("action"))
		assert.Equal(t, "search", q.Get("list"))
		assert.Equal(t, "golang", q.Get("srsearch"))
		assert.Equal(t, "0", q.Get("srnamespace"))
		assert.Equal(t, "3", q.Get("srlimit"))
		assert.Equal(t, "json", q.Get("format"))
		assert.Equal(t, "2", q.Get("formatversion"))

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"query": {
				"search": [
					{
						"pageid": 25039021,
						"title": "Go (programming language)",
						"snippet": "<span class=\"searchmatch\">Go</span> is a statically typed, compiled &amp; garbage-collected language with &amp;lt;generics&amp;gt;."
					},
					{
						"pageid": 0,
						"title": "Invalid Page",
						"snippet": "Should be skipped"
					}
				]
			}
		}`))
	}))
	defer ts.Close()

	p := NewWikipediaProvider(WikipediaConfig{
		Endpoint:    ts.URL,
		HTTPClient:  ts.Client(),
		MinInterval: -1,
	})

	resp, err := p.Search(context.Background(), SearchRequest{Query: "golang", MaxResults: 3})
	require.NoError(t, err)
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, CoverageWikipediaOnly, resp.Coverage)
	assert.Empty(t, resp.Answer)
	require.Len(t, resp.Results, 1)
	assert.Equal(t, "Go (programming language)", resp.Results[0].Title)
	assert.Equal(t, "https://en.wikipedia.org/?curid=25039021", resp.Results[0].URL)
	assert.Equal(t, "Go is a statically typed, compiled & garbage-collected language with &lt;generics&gt;.", resp.Results[0].Content)
}

func TestWikipediaProviderSerializesConcurrentRequests(t *testing.T) {
	var inFlight atomic.Int32
	var maxInFlight atomic.Int32

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		cur := inFlight.Add(1)
		for {
			prev := maxInFlight.Load()
			if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
				break
			}
		}
		time.Sleep(15 * time.Millisecond)
		inFlight.Add(-1)
		_, _ = w.Write([]byte(`{"query":{"search":[]}}`))
	}))
	defer ts.Close()

	p := NewWikipediaProvider(WikipediaConfig{
		Endpoint:    ts.URL,
		HTTPClient:  ts.Client(),
		MinInterval: -1,
	})

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := p.Search(context.Background(), SearchRequest{Query: "concurrent"})
			assert.NoError(t, err)
		}()
	}
	wg.Wait()
	assert.Equal(t, int32(1), maxInFlight.Load(), "wikipedia requests must be serialized")
}

func TestSearXNGProviderPrefixParsingAndErrors(t *testing.T) {
	t.Run("preserves_path_prefix_and_parses_json", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			assert.Equal(t, "/subpath/search", r.URL.Path)
			q := r.URL.Query()
			assert.Equal(t, "rust lang", q.Get("q"))
			assert.Equal(t, "json", q.Get("format"))
			assert.Equal(t, "general", q.Get("categories"))
			assert.Equal(t, "en", q.Get("language"))

			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"query": "rust lang",
				"results": []map[string]interface{}{
					{"title": "Rust", "url": "https://www.rust-lang.org/", "content": "Systems language", "score": 1.5},
					{"title": "Duplicate", "url": "https://www.rust-lang.org/", "content": "Dup"},
					{"title": "Invalid", "url": "ftp://invalid.example", "content": "Skip"},
				},
			})
		}))
		defer ts.Close()

		p := NewSearXNGProvider(SearXNGConfig{
			BaseURL:    ts.URL + "/subpath/",
			HTTPClient: ts.Client(),
		})

		resp, err := p.Search(context.Background(), SearchRequest{Query: "rust lang", MaxResults: 5})
		require.NoError(t, err)
		assert.Equal(t, ProviderSearXNG, resp.Provider)
		assert.Equal(t, CoverageWeb, resp.Coverage)
		require.Len(t, resp.Results, 1)
		assert.Equal(t, "https://www.rust-lang.org/", resp.Results[0].URL)
	})

	t.Run("handles_403_json_disabled", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte("JSON format disabled"))
		}))
		defer ts.Close()

		p := NewSearXNGProvider(SearXNGConfig{BaseURL: ts.URL, HTTPClient: ts.Client()})
		_, err := p.Search(context.Background(), SearchRequest{Query: "test"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "forbidden", pErr.Reason)
		assert.Equal(t, http.StatusForbidden, pErr.StatusCode)
		assert.False(t, pErr.Retryable)
	})

	t.Run("preserves_encoded_path_prefix", func(t *testing.T) {
		var gotRequestURI string
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotRequestURI = r.RequestURI
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"query":   "q",
				"results": []interface{}{},
			})
		}))
		defer ts.Close()

		p := NewSearXNGProvider(SearXNGConfig{
			BaseURL:    ts.URL + "/tenant%2Fname/",
			HTTPClient: ts.Client(),
		})

		resp, err := p.Search(context.Background(), SearchRequest{Query: "q"})
		require.NoError(t, err)
		assert.Empty(t, resp.Results)
		assert.True(t, strings.HasPrefix(gotRequestURI, "/tenant%2Fname/search?"), "got RequestURI=%q", gotRequestURI)
	})

	t.Run("rejects_missing_results_shape_and_advances_chain", func(t *testing.T) {
		searxSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{}`))
		}))
		defer searxSrv.Close()

		wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":{"search":[{"pageid":9,"title":"Fallback OK","snippet":"Worked"}]}}`))
		}))
		defer wikiSrv.Close()

		svc := NewService([]SearchProvider{
			NewSearXNGProvider(SearXNGConfig{BaseURL: searxSrv.URL, HTTPClient: searxSrv.Client()}),
			NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
		}, ServiceConfig{})

		resp, err := svc.Search(context.Background(), SearchRequest{Query: "shape test"})
		require.NoError(t, err)
		assert.Equal(t, ProviderWikipedia, resp.Provider)
		assert.Equal(t, "searxng:invalid_response", resp.FallbackReason)
		require.Len(t, resp.Results, 1)
	})

	t.Run("oversized_response_rejected", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write(bytes.Repeat([]byte("a"), maxAdapterResponseBytes+10))
		}))
		defer ts.Close()

		p := NewSearXNGProvider(SearXNGConfig{BaseURL: ts.URL, HTTPClient: ts.Client()})
		_, err := p.Search(context.Background(), SearchRequest{Query: "huge"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "response_too_large", pErr.Reason)
	})

	t.Run("empty_results_with_unresponsive_engines_advances_fallback", func(t *testing.T) {
		searxSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":"golang","results":[],"unresponsive_engines":[["duckduckgo","CAPTCHA"],["google cse","timeout"]]}`))
		}))
		defer searxSrv.Close()

		wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":{"search":[{"pageid":11,"title":"Go","snippet":"Fallback succeeded"}]}}`))
		}))
		defer wikiSrv.Close()

		svc := NewService([]SearchProvider{
			NewSearXNGProvider(SearXNGConfig{BaseURL: searxSrv.URL, HTTPClient: searxSrv.Client()}),
			NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
		}, ServiceConfig{})

		resp, err := svc.Search(context.Background(), SearchRequest{Query: "golang"})
		require.NoError(t, err)
		assert.Equal(t, ProviderWikipedia, resp.Provider)
		assert.Equal(t, "searxng:upstream_engines_unavailable", resp.FallbackReason)
		require.Len(t, resp.Results, 1)
	})

	t.Run("filtered_empty_results_with_unresponsive_engines_advances_fallback", func(t *testing.T) {
		searxSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":"golang","results":[{"title":"Bad","url":"ftp://invalid.example","content":"skip"}],"unresponsive_engines":[["bing","timeout"]]}`))
		}))
		defer searxSrv.Close()

		wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":{"search":[{"pageid":12,"title":"Go","snippet":"Fallback after filter"}]}}`))
		}))
		defer wikiSrv.Close()

		svc := NewService([]SearchProvider{
			NewSearXNGProvider(SearXNGConfig{BaseURL: searxSrv.URL, HTTPClient: searxSrv.Client()}),
			NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
		}, ServiceConfig{})

		resp, err := svc.Search(context.Background(), SearchRequest{Query: "golang"})
		require.NoError(t, err)
		assert.Equal(t, ProviderWikipedia, resp.Provider)
		assert.Equal(t, "searxng:upstream_engines_unavailable", resp.FallbackReason)
		require.Len(t, resp.Results, 1)
	})

	t.Run("partial_usable_results_with_unresponsive_engines_succeeds", func(t *testing.T) {
		searxSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":"golang","results":[{"title":"Go","url":"https://go.dev/","content":"Official"}],"unresponsive_engines":[["duckduckgo","CAPTCHA"]]}`))
		}))
		defer searxSrv.Close()

		var wikiCalled atomic.Bool
		wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			wikiCalled.Store(true)
			_, _ = w.Write([]byte(`{"query":{"search":[]}}`))
		}))
		defer wikiSrv.Close()

		svc := NewService([]SearchProvider{
			NewSearXNGProvider(SearXNGConfig{BaseURL: searxSrv.URL, HTTPClient: searxSrv.Client()}),
			NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
		}, ServiceConfig{})

		resp, err := svc.Search(context.Background(), SearchRequest{Query: "golang"})
		require.NoError(t, err)
		assert.Equal(t, ProviderSearXNG, resp.Provider)
		assert.Empty(t, resp.FallbackReason)
		assert.False(t, wikiCalled.Load())
		require.Len(t, resp.Results, 1)
	})

	t.Run("genuinely_empty_results_without_unresponsive_engines_ends_chain", func(t *testing.T) {
		searxSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"query":"xyzzy","results":[],"unresponsive_engines":[]}`))
		}))
		defer searxSrv.Close()

		var wikiCalled atomic.Bool
		wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			wikiCalled.Store(true)
			_, _ = w.Write([]byte(`{"query":{"search":[]}}`))
		}))
		defer wikiSrv.Close()

		svc := NewService([]SearchProvider{
			NewSearXNGProvider(SearXNGConfig{BaseURL: searxSrv.URL, HTTPClient: searxSrv.Client()}),
			NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
		}, ServiceConfig{})

		resp, err := svc.Search(context.Background(), SearchRequest{Query: "xyzzy"})
		require.NoError(t, err)
		assert.Equal(t, ProviderSearXNG, resp.Provider)
		assert.Empty(t, resp.Results)
		assert.False(t, wikiCalled.Load())
	})

	t.Run("handles_malformed_json", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`<html>not json</html>`))
		}))
		defer ts.Close()

		p := NewSearXNGProvider(SearXNGConfig{BaseURL: ts.URL, HTTPClient: ts.Client()})
		_, err := p.Search(context.Background(), SearchRequest{Query: "test"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "invalid_response", pErr.Reason)
	})
}

func TestFullFallbackChainTavilyToSearXNGToWikipedia(t *testing.T) {
	tavilySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(tavily.StatusPlanLimitExceeded)
		_, _ = w.Write([]byte(`{"detail":"plan limit"}`))
	}))
	defer tavilySrv.Close()

	searxSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusForbidden)
	}))
	defer searxSrv.Close()

	wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"query":{"search":[{"pageid":42,"title":"Answer","snippet":"The <span>answer</span>"}]}}`))
	}))
	defer wikiSrv.Close()

	svc := NewService([]SearchProvider{
		NewTavilyProvider(tavily.NewClient("key", tavilySrv.URL, tavilySrv.Client()), TavilyProviderConfig{}),
		NewSearXNGProvider(SearXNGConfig{BaseURL: searxSrv.URL, HTTPClient: searxSrv.Client()}),
		NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
	}, ServiceConfig{})

	resp, err := svc.Search(context.Background(), SearchRequest{Query: "life universe everything"})
	require.NoError(t, err)
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, CoverageWikipediaOnly, resp.Coverage)
	assert.Equal(t, "tavily:quota_exceeded", resp.FallbackReason)
	require.Len(t, resp.Results, 1)
	assert.Equal(t, "https://en.wikipedia.org/?curid=42", resp.Results[0].URL)
	assert.Equal(t, "The answer", resp.Results[0].Content)
	assert.False(t, strings.Contains(resp.FallbackReason, "plan limit"), "raw upstream body must not leak")
}

func TestExaProviderRequestParsingCooldownAndErrors(t *testing.T) {
	t.Run("not_configured_without_api_key", func(t *testing.T) {
		p := NewExaProvider(ExaConfig{})
		_, err := p.Search(context.Background(), SearchRequest{Query: "golang"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, ProviderExa, pErr.Provider)
		assert.Equal(t, "not_configured", pErr.Reason)
		assert.False(t, pErr.Retryable)
	})

	t.Run("request_headers_payload_and_result_normalization", func(t *testing.T) {
		var gotKey string
		var gotReq struct {
			Query      string `json:"query"`
			Type       string `json:"type"`
			NumResults int    `json:"numResults"`
			Contents   struct {
				Highlights bool `json:"highlights"`
			} `json:"contents"`
		}
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			assert.Equal(t, http.MethodPost, r.Method)
			assert.Equal(t, "/prefix/search", r.URL.Path)
			assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
			gotKey = r.Header.Get("x-api-key")
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			require.NoError(t, json.Unmarshal(body, &gotReq))

			_ = json.NewEncoder(w).Encode(map[string]any{
				"results": []map[string]any{
					{
						"title":      "  Go   Docs ",
						"url":        "https://go.dev/doc",
						"score":      0.91,
						"highlights": []string{"First  highlight", "Second highlight"},
					},
					{
						"title":   "Duplicate URL",
						"url":     "https://go.dev/doc",
						"summary": "Should be deduped",
					},
					{
						"title":   "ID Fallback With Summary",
						"id":      "https://pkg.go.dev/std",
						"summary": "Standard   library summary",
					},
					{
						"title": "Text Fallback",
						"url":   "https://example.org/text",
						"text":  "Full   cleaned text",
					},
					{
						"title": "Bad URL",
						"url":   "ftp://invalid.example.com",
						"text":  "Skip me",
					},
				},
			})
		}))
		defer ts.Close()

		p := NewExaProvider(ExaConfig{
			APIKey:     "exa-secret-key",
			BaseURL:    ts.URL + "/prefix/",
			HTTPClient: ts.Client(),
		})
		resp, err := p.Search(context.Background(), SearchRequest{Query: "golang docs", MaxResults: 4})
		require.NoError(t, err)
		assert.Equal(t, "exa-secret-key", gotKey)
		assert.Equal(t, "golang docs", gotReq.Query)
		assert.Equal(t, "auto", gotReq.Type)
		assert.Equal(t, 4, gotReq.NumResults)
		assert.True(t, gotReq.Contents.Highlights)

		assert.Equal(t, ProviderExa, resp.Provider)
		assert.Equal(t, CoverageWeb, resp.Coverage)
		require.Len(t, resp.Results, 3)
		assert.Equal(t, "Go Docs", resp.Results[0].Title)
		assert.Equal(t, "https://go.dev/doc", resp.Results[0].URL)
		assert.Equal(t, "First highlight\nSecond highlight", resp.Results[0].Content)
		assert.InDelta(t, 0.91, resp.Results[0].Score, 1e-9)
		assert.Equal(t, "https://pkg.go.dev/std", resp.Results[1].URL)
		assert.Equal(t, "Standard library summary", resp.Results[1].Content)
		assert.Equal(t, "Full cleaned text", resp.Results[2].Content)
	})

	t.Run("402_stalled_quota_cooldown_and_recovery_probe", func(t *testing.T) {
		var nowMu sync.Mutex
		current := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
		nowFn := func() time.Time {
			nowMu.Lock()
			defer nowMu.Unlock()
			return current
		}
		advance := func(d time.Duration) {
			nowMu.Lock()
			current = current.Add(d)
			nowMu.Unlock()
		}

		releaseStall := make(chan struct{})
		var mode atomic.Int32 // 0 = 402 stalled body, 1 = 200 OK
		var calls atomic.Int32
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			if mode.Load() == 0 {
				w.WriteHeader(http.StatusPaymentRequired)
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
				select {
				case <-releaseStall:
				case <-r.Context().Done():
				}
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"results": []map[string]any{
					{"title": "Recovered", "url": "https://example.com/ok", "highlights": []string{"ok"}},
				},
			})
		}))
		defer ts.Close()
		defer close(releaseStall)

		p := NewExaProvider(ExaConfig{
			APIKey:        "exa-key",
			BaseURL:       ts.URL,
			HTTPClient:    ts.Client(),
			QuotaCooldown: 15 * time.Minute,
			Now:           nowFn,
			Jitter:        func(time.Duration) time.Duration { return 0 },
		})

		start := time.Now()
		_, err := p.Search(context.Background(), SearchRequest{Query: "q1"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "quota_exceeded", pErr.Reason)
		assert.Equal(t, http.StatusPaymentRequired, pErr.StatusCode)
		assert.False(t, pErr.Retryable)
		assert.Less(t, time.Since(start), 1*time.Second)
		assert.Equal(t, int32(1), calls.Load())

		advance(5 * time.Minute)
		_, err = p.Search(context.Background(), SearchRequest{Query: "q2"})
		require.ErrorAs(t, err, &pErr)
		assert.True(t, pErr.Cooldown)
		assert.Equal(t, "cooldown_quota_exceeded", pErr.Reason)
		assert.Equal(t, int32(1), calls.Load())

		advance(11 * time.Minute)
		mode.Store(1)
		resp, err := p.Search(context.Background(), SearchRequest{Query: "q3"})
		require.NoError(t, err)
		assert.Equal(t, ProviderExa, resp.Provider)
		assert.Equal(t, int32(2), calls.Load())
	})

	t.Run("429_retry_after_and_caller_cancel_during_probe", func(t *testing.T) {
		var nowMu sync.Mutex
		current := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
		nowFn := func() time.Time {
			nowMu.Lock()
			defer nowMu.Unlock()
			return current
		}
		advance := func(d time.Duration) {
			nowMu.Lock()
			current = current.Add(d)
			nowMu.Unlock()
		}

		probeStarted := make(chan struct{})
		releaseProbe := make(chan struct{})
		var mode atomic.Int32 // 0 = 429, 1 = block probe, 2 = 200 OK
		var calls atomic.Int32

		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			switch mode.Load() {
			case 0:
				w.Header().Set("Retry-After", "90")
				w.WriteHeader(http.StatusTooManyRequests)
			case 1:
				close(probeStarted)
				select {
				case <-releaseProbe:
					w.WriteHeader(http.StatusInternalServerError)
				case <-r.Context().Done():
				}
			case 2:
				_ = json.NewEncoder(w).Encode(map[string]any{"results": []any{}})
			}
		}))
		defer ts.Close()
		defer close(releaseProbe)

		p := NewExaProvider(ExaConfig{
			APIKey:            "exa-key",
			BaseURL:           ts.URL,
			HTTPClient:        ts.Client(),
			RateLimitCooldown: 30 * time.Second,
			Now:               nowFn,
			Jitter:            func(time.Duration) time.Duration { return 0 },
		})

		_, err := p.Search(context.Background(), SearchRequest{Query: "q1"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "rate_limited", pErr.Reason)
		assert.True(t, pErr.Retryable)

		advance(60 * time.Second)
		_, err = p.Search(context.Background(), SearchRequest{Query: "q2"})
		require.ErrorAs(t, err, &pErr)
		assert.True(t, pErr.Cooldown)
		assert.Equal(t, int32(1), calls.Load())

		advance(31 * time.Second)
		mode.Store(1)
		probeCtx, cancel := context.WithCancel(context.Background())
		var wg sync.WaitGroup
		wg.Add(1)
		var probeErr error
		go func() {
			defer wg.Done()
			_, probeErr = p.Search(probeCtx, SearchRequest{Query: "probe"})
		}()
		<-probeStarted
		cancel()
		wg.Wait()
		assert.ErrorIs(t, probeErr, context.Canceled)

		mode.Store(2)
		resp, err := p.Search(context.Background(), SearchRequest{Query: "recovered"})
		require.NoError(t, err)
		assert.Empty(t, resp.Results)
		assert.Equal(t, int32(3), calls.Load())
	})

	t.Run("http_401_500_malformed_missing_results_and_oversized", func(t *testing.T) {
		cases := []struct {
			name      string
			handler   http.HandlerFunc
			reason    string
			retryable bool
		}{
			{
				name: "http_401",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusUnauthorized)
				},
				reason:    "http_4xx",
				retryable: false,
			},
			{
				name: "http_500",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusInternalServerError)
				},
				reason:    "http_5xx",
				retryable: true,
			},
			{
				name: "malformed_json",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write([]byte(`{not-json`))
				},
				reason:    "invalid_response",
				retryable: true,
			},
			{
				name: "missing_results",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write([]byte(`{"requestId":"123"}`))
				},
				reason:    "invalid_response",
				retryable: true,
			},
			{
				name: "nonempty_results_with_no_valid_urls",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write([]byte(`{"results":[{"title":"bad","url":"javascript:alert(1)"},{"title":"empty","url":""}]}`))
				},
				reason:    "invalid_response",
				retryable: true,
			},
			{
				name: "oversized",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write(bytes.Repeat([]byte("a"), maxAdapterResponseBytes+10))
				},
				reason:    "response_too_large",
				retryable: true,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				ts := httptest.NewServer(tc.handler)
				defer ts.Close()
				p := NewExaProvider(ExaConfig{APIKey: "exa-key", BaseURL: ts.URL, HTTPClient: ts.Client()})
				_, err := p.Search(context.Background(), SearchRequest{Query: "test"})
				var pErr *ProviderError
				require.ErrorAs(t, err, &pErr)
				assert.Equal(t, tc.reason, pErr.Reason)
				assert.Equal(t, tc.retryable, pErr.Retryable)
			})
		}
	})
}

func TestExaAndParallelRedirectCredentialProtectionAndInvalidResultsFallback(t *testing.T) {
	t.Run("cross_origin_redirect_does_not_leak_api_key_or_mutate_client", func(t *testing.T) {
		var secondOriginHits atomic.Int32
		var leakedKey atomic.Value
		secondOrigin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			secondOriginHits.Add(1)
			leakedKey.Store(r.Header.Get("x-api-key"))
			_, _ = w.Write([]byte(`{"results":[]}`))
		}))
		defer secondOrigin.Close()

		firstOrigin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, secondOrigin.URL+"/search", http.StatusTemporaryRedirect)
		}))
		defer firstOrigin.Close()

		sharedClient := &http.Client{Timeout: 5 * time.Second}
		exa := NewExaProvider(ExaConfig{APIKey: "secret-exa-key", BaseURL: firstOrigin.URL, HTTPClient: sharedClient})
		_, err := exa.Search(context.Background(), SearchRequest{Query: "q"})
		require.Error(t, err)
		assert.Zero(t, secondOriginHits.Load())
		assert.Nil(t, leakedKey.Load())
		assert.Nil(t, sharedClient.CheckRedirect, "caller HTTP client must not be mutated")

		par := NewParallelProvider(ParallelConfig{APIKey: "secret-parallel-key", BaseURL: firstOrigin.URL, HTTPClient: sharedClient})
		_, err = par.Search(context.Background(), SearchRequest{Query: "q"})
		require.Error(t, err)
		assert.Zero(t, secondOriginHits.Load())
		assert.Nil(t, leakedKey.Load())
	})

	t.Run("preserves_stricter_caller_redirect_policy_on_same_origin", func(t *testing.T) {
		var callerPolicyInvoked atomic.Bool
		var redirectedHits atomic.Int32
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/search" {
				http.Redirect(w, r, "/search-v2", http.StatusTemporaryRedirect)
				return
			}
			redirectedHits.Add(1)
			_, _ = w.Write([]byte(`{"results":[]}`))
		}))
		defer ts.Close()

		callerErr := errors.New("caller blocked redirect")
		callerClient := ts.Client()
		callerClient.CheckRedirect = func(*http.Request, []*http.Request) error {
			callerPolicyInvoked.Store(true)
			return callerErr
		}

		exa := NewExaProvider(ExaConfig{APIKey: "exa-key", BaseURL: ts.URL, HTTPClient: callerClient})
		_, err := exa.Search(context.Background(), SearchRequest{Query: "q"})
		require.Error(t, err)
		assert.True(t, callerPolicyInvoked.Load())
		assert.Zero(t, redirectedHits.Load())
	})

	t.Run("genuine_empty_results_succeeds_without_error", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"results":[]}`))
		}))
		defer ts.Close()

		exa := NewExaProvider(ExaConfig{APIKey: "exa-key", BaseURL: ts.URL, HTTPClient: ts.Client()})
		resp, err := exa.Search(context.Background(), SearchRequest{Query: "q"})
		require.NoError(t, err)
		assert.Empty(t, resp.Results)

		par := NewParallelProvider(ParallelConfig{APIKey: "par-key", BaseURL: ts.URL, HTTPClient: ts.Client()})
		resp, err = par.Search(context.Background(), SearchRequest{Query: "q"})
		require.NoError(t, err)
		assert.Empty(t, resp.Results)
	})

	t.Run("recovery_probe_with_all_invalid_urls_extends_cooldown_and_service_falls_back", func(t *testing.T) {
		now := time.Unix(1_700_000_000, 0)
		var mu sync.Mutex
		advance := func(d time.Duration) {
			mu.Lock()
			defer mu.Unlock()
			now = now.Add(d)
		}
		nowFn := func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return now
		}

		var exaCalls atomic.Int32
		exaTS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			if exaCalls.Add(1) == 1 {
				w.WriteHeader(http.StatusTooManyRequests)
				return
			}
			_, _ = w.Write([]byte(`{"results":[{"title":"bad","url":"not-a-url"}]}`))
		}))
		defer exaTS.Close()

		parTS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"results":[{"title":"Parallel OK","url":"https://parallel.example/ok","excerpts":["valid result"]}]}`))
		}))
		defer parTS.Close()

		exa := NewExaProvider(ExaConfig{
			APIKey:            "exa-key",
			BaseURL:           exaTS.URL,
			HTTPClient:        exaTS.Client(),
			RateLimitCooldown: 30 * time.Second,
			RateLimitJitter:   -1,
			ProbeFailureDelay: 20 * time.Second,
			Now:               nowFn,
		})
		par := NewParallelProvider(ParallelConfig{
			APIKey:     "par-key",
			BaseURL:    parTS.URL,
			HTTPClient: parTS.Client(),
		})
		svc := NewService([]SearchProvider{exa, par}, ServiceConfig{})

		// 1st call: Exa hits 429 -> Parallel succeeds.
		resp, err := svc.Search(context.Background(), SearchRequest{Query: "q1"})
		require.NoError(t, err)
		assert.Equal(t, ProviderParallel, resp.Provider)

		// Advance past 30s cooldown so recovery probe executes and receives invalid-URL results.
		advance(35 * time.Second)
		resp, err = svc.Search(context.Background(), SearchRequest{Query: "q2"})
		require.NoError(t, err)
		assert.Equal(t, ProviderParallel, resp.Provider)
		assert.Equal(t, "exa:invalid_response", resp.FallbackReason)

		// Immediately calling again must still be in extended probe cooldown (Exa call count stays 2).
		resp, err = svc.Search(context.Background(), SearchRequest{Query: "q3"})
		require.NoError(t, err)
		assert.Equal(t, ProviderParallel, resp.Provider)
		assert.Equal(t, int32(2), exaCalls.Load())
	})
}

func TestParallelProviderRequestRoutingCooldownAndErrors(t *testing.T) {
	t.Run("not_configured_without_api_key", func(t *testing.T) {
		p := NewParallelProvider(ParallelConfig{})
		_, err := p.Search(context.Background(), SearchRequest{Query: "golang"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, ProviderParallel, pErr.Provider)
		assert.Equal(t, "not_configured", pErr.Reason)
		assert.False(t, pErr.Retryable)
	})

	t.Run("endpoint_resolution_variants", func(t *testing.T) {
		cases := []struct {
			name    string
			suffix  string
			wantURI string
		}{
			{name: "root", suffix: "", wantURI: "/v1/search"},
			{name: "trailing_v1", suffix: "/v1", wantURI: "/v1/search"},
			{name: "full_v1_search", suffix: "/v1/search", wantURI: "/v1/search"},
			{name: "encoded_prefix", suffix: "/tenant%2Fname/", wantURI: "/tenant%2Fname/v1/search"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var gotURI string
				ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					gotURI = r.RequestURI
					_, _ = w.Write([]byte(`{"search_id":"s1","results":[]}`))
				}))
				defer ts.Close()

				p := NewParallelProvider(ParallelConfig{
					APIKey:     "par-key",
					BaseURL:    ts.URL + tc.suffix,
					HTTPClient: ts.Client(),
				})
				_, err := p.Search(context.Background(), SearchRequest{Query: "test"})
				require.NoError(t, err)
				assert.Equal(t, tc.wantURI, gotURI)
			})
		}
	})

	t.Run("request_headers_nested_settings_truncation_and_excerpts", func(t *testing.T) {
		var gotKey string
		var rawPayload map[string]any
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotKey = r.Header.Get("x-api-key")
			body, err := io.ReadAll(r.Body)
			require.NoError(t, err)
			require.NoError(t, json.Unmarshal(body, &rawPayload))

			_ = json.NewEncoder(w).Encode(map[string]any{
				"search_id": "search_123",
				"results": []map[string]any{
					{
						"title":    "  Parallel   Docs ",
						"url":      "https://docs.parallel.ai/search",
						"excerpts": []string{"First   excerpt", "Second excerpt"},
					},
					{
						"title":    "Dup",
						"url":      "https://docs.parallel.ai/search",
						"excerpts": []string{"Ignored"},
					},
					{
						"title":    "Bad scheme",
						"url":      "javascript:alert(1)",
						"excerpts": []string{"Ignored"},
					},
				},
			})
		}))
		defer ts.Close()

		longQuery := strings.Repeat("word ", 60) // 300 chars > 200 rune limit
		p := NewParallelProvider(ParallelConfig{
			APIKey:     "par-secret-key",
			BaseURL:    ts.URL,
			HTTPClient: ts.Client(),
		})
		resp, err := p.Search(context.Background(), SearchRequest{
			Query:       longQuery,
			SearchDepth: "advanced",
			MaxResults:  7,
		})
		require.NoError(t, err)
		assert.Equal(t, "par-secret-key", gotKey)

		// max_results must live under advanced_settings, never at top level.
		_, hasTopLevelMaxResults := rawPayload["max_results"]
		assert.False(t, hasTopLevelMaxResults)
		assert.Equal(t, "advanced", rawPayload["mode"])
		assert.Equal(t, longQuery, rawPayload["objective"])

		queries, ok := rawPayload["search_queries"].([]any)
		require.True(t, ok)
		require.Len(t, queries, 1)
		qStr, ok := queries[0].(string)
		require.True(t, ok)
		assert.LessOrEqual(t, utf8.RuneCountInString(qStr), parallelMaxQueryRunes)

		adv, ok := rawPayload["advanced_settings"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, float64(7), adv["max_results"])

		assert.Equal(t, ProviderParallel, resp.Provider)
		assert.Equal(t, CoverageWeb, resp.Coverage)
		require.Len(t, resp.Results, 1)
		assert.Equal(t, "Parallel Docs", resp.Results[0].Title)
		assert.Equal(t, "https://docs.parallel.ai/search", resp.Results[0].URL)
		assert.Equal(t, "First excerpt\nSecond excerpt", resp.Results[0].Content)
	})

	t.Run("basic_depth_maps_to_fast_mode", func(t *testing.T) {
		var gotMode string
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			gotMode, _ = body["mode"].(string)
			_, _ = w.Write([]byte(`{"search_id":"s","results":[]}`))
		}))
		defer ts.Close()

		p := NewParallelProvider(ParallelConfig{APIKey: "par-key", BaseURL: ts.URL, HTTPClient: ts.Client()})
		_, err := p.Search(context.Background(), SearchRequest{Query: "test", SearchDepth: "basic"})
		require.NoError(t, err)
		assert.Equal(t, "fast", gotMode)
	})

	t.Run("402_stalled_quota_429_and_error_cases", func(t *testing.T) {
		var nowMu sync.Mutex
		current := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
		nowFn := func() time.Time {
			nowMu.Lock()
			defer nowMu.Unlock()
			return current
		}
		advance := func(d time.Duration) {
			nowMu.Lock()
			current = current.Add(d)
			nowMu.Unlock()
		}

		releaseStall := make(chan struct{})
		var mode atomic.Int32 // 0 = 402 stalled, 1 = 429, 2 = 200 OK
		var calls atomic.Int32
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			switch mode.Load() {
			case 0:
				w.WriteHeader(http.StatusPaymentRequired)
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
				select {
				case <-releaseStall:
				case <-r.Context().Done():
				}
			case 1:
				w.Header().Set("Retry-After", "45")
				w.WriteHeader(http.StatusTooManyRequests)
			case 2:
				_, _ = w.Write([]byte(`{"search_id":"ok","results":[{"title":"OK","url":"https://example.com","excerpts":["ok"]}]}`))
			}
		}))
		defer ts.Close()
		defer close(releaseStall)

		p := NewParallelProvider(ParallelConfig{
			APIKey:            "par-key",
			BaseURL:           ts.URL,
			HTTPClient:        ts.Client(),
			QuotaCooldown:     10 * time.Minute,
			RateLimitCooldown: 20 * time.Second,
			Now:               nowFn,
			Jitter:            func(time.Duration) time.Duration { return 0 },
		})

		start := time.Now()
		_, err := p.Search(context.Background(), SearchRequest{Query: "q1"})
		var pErr *ProviderError
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "quota_exceeded", pErr.Reason)
		assert.Less(t, time.Since(start), 1*time.Second)

		// Recovery probe hits 429 with Retry-After: 45s.
		advance(11 * time.Minute)
		mode.Store(1)
		_, err = p.Search(context.Background(), SearchRequest{Query: "q2"})
		require.ErrorAs(t, err, &pErr)
		assert.Equal(t, "rate_limited", pErr.Reason)

		advance(30 * time.Second)
		_, err = p.Search(context.Background(), SearchRequest{Query: "q3"})
		require.ErrorAs(t, err, &pErr)
		assert.True(t, pErr.Cooldown)
		assert.Equal(t, int32(2), calls.Load())

		advance(20 * time.Second)
		mode.Store(2)
		resp, err := p.Search(context.Background(), SearchRequest{Query: "q4"})
		require.NoError(t, err)
		assert.Equal(t, ProviderParallel, resp.Provider)
		assert.Equal(t, int32(3), calls.Load())
	})

	t.Run("422_500_malformed_and_oversized", func(t *testing.T) {
		cases := []struct {
			name      string
			handler   http.HandlerFunc
			reason    string
			retryable bool
		}{
			{
				name: "http_422",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusUnprocessableEntity)
				},
				reason:    "http_4xx",
				retryable: false,
			},
			{
				name: "http_500",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusInternalServerError)
				},
				reason:    "http_5xx",
				retryable: true,
			},
			{
				name: "malformed_json",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write([]byte(`not-json`))
				},
				reason:    "invalid_response",
				retryable: true,
			},
			{
				name: "nonempty_results_with_no_valid_urls",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write([]byte(`{"results":[{"title":"bad","url":"ftp://example.com/item"},{"title":"missing"}]}`))
				},
				reason:    "invalid_response",
				retryable: true,
			},
			{
				name: "oversized",
				handler: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write(bytes.Repeat([]byte("a"), maxAdapterResponseBytes+10))
				},
				reason:    "response_too_large",
				retryable: true,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				ts := httptest.NewServer(tc.handler)
				defer ts.Close()
				p := NewParallelProvider(ParallelConfig{APIKey: "par-key", BaseURL: ts.URL, HTTPClient: ts.Client()})
				_, err := p.Search(context.Background(), SearchRequest{Query: "test"})
				var pErr *ProviderError
				require.ErrorAs(t, err, &pErr)
				assert.Equal(t, tc.reason, pErr.Reason)
				assert.Equal(t, tc.retryable, pErr.Retryable)
			})
		}
	})
}
