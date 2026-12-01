package websearch

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
