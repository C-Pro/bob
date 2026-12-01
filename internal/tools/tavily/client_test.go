package tavily

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/config"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSearchSuccess(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "POST", r.Method)
		assert.Equal(t, "/search", r.URL.Path)
		assert.Equal(t, "Bearer test-api-key", r.Header.Get("Authorization"))
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
		assert.Equal(t, config.DefaultUserAgent, r.Header.Get("User-Agent"))

		var req SearchRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)
		assert.Equal(t, "golang concurrency", req.Query)
		assert.Equal(t, "basic", req.SearchDepth)
		assert.Equal(t, 5, req.MaxResults)
		assert.True(t, req.IncludeAnswer)

		resp := SearchResponse{
			Query:  "golang concurrency",
			Answer: "Go provides goroutines and channels for concurrency.",
			Results: []SearchResult{
				{
					Title:   "Effective Go: Concurrency",
					URL:     "https://go.dev/doc/effective_go#concurrency",
					Content: "Go provides goroutines and channels for concurrent programming.",
					Score:   0.95,
				},
			},
			ResponseTime: 0.12,
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	resp, err := client.Search(context.Background(), SearchRequest{
		Query: "golang concurrency",
	})

	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, "golang concurrency", resp.Query)
	assert.Equal(t, "Go provides goroutines and channels for concurrency.", resp.Answer)
	require.Len(t, resp.Results, 1)
	assert.Equal(t, "Effective Go: Concurrency", resp.Results[0].Title)
	assert.Equal(t, "https://go.dev/doc/effective_go#concurrency", resp.Results[0].URL)
}

func TestSearchCustomParameters(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req SearchRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)
		assert.Equal(t, "weather in tokyo", req.Query)
		assert.Equal(t, "advanced", req.SearchDepth)
		assert.Equal(t, 3, req.MaxResults)
		assert.Equal(t, "news", req.Topic)

		resp := SearchResponse{
			Query: "weather in tokyo",
			Results: []SearchResult{
				{Title: "Tokyo Weather", URL: "https://weather.example.com", Content: "Sunny, 22C"},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	resp, err := client.Search(context.Background(), SearchRequest{
		Query:       "weather in tokyo",
		SearchDepth: "advanced",
		Topic:       "news",
		MaxResults:  3,
	})

	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Len(t, resp.Results, 1)
}

func TestSearchValidation(t *testing.T) {
	client := NewClient("", "https://api.tavily.com", nil)

	// Missing API key
	_, err := client.Search(context.Background(), SearchRequest{Query: "test"})
	assert.ErrorContains(t, err, "tavily API key is required")

	// Empty query
	client = NewClient("some-key", "https://api.tavily.com", nil)
	_, err = client.Search(context.Background(), SearchRequest{Query: "   "})
	assert.ErrorContains(t, err, "search query cannot be empty")
}

func TestSearchRetryOn5xxAnd429(t *testing.T) {
	var attempts int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		curr := atomic.AddInt32(&attempts, 1)
		if curr == 1 {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error": "rate limit exceeded"}`))
			return
		}
		if curr == 2 {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error": "internal server error"}`))
			return
		}

		resp := SearchResponse{
			Query:   "resilient query",
			Results: []SearchResult{{Title: "Success", URL: "https://example.com"}},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	client.baseDelay = 1 * time.Millisecond

	resp, err := client.Search(context.Background(), SearchRequest{Query: "resilient query"})
	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, int32(3), atomic.LoadInt32(&attempts))
	require.Len(t, resp.Results, 1)
}

func TestSearchFailureAfterRetries(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error": "service unavailable"}`))
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	client.baseDelay = 1 * time.Millisecond
	client.maxRetries = 2

	_, err := client.Search(context.Background(), SearchRequest{Query: "fail query"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tavily API request failed after 2 retries")
}

func TestSearchContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	client := NewClient("test-api-key", "http://127.0.0.1:9", http.DefaultClient)
	_, err := client.Search(ctx, SearchRequest{Query: "timeout query"})
	require.Error(t, err)
	assert.ErrorIs(t, err, context.Canceled)
}

func TestExtractSuccess(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "POST", r.Method)
		assert.Equal(t, "/extract", r.URL.Path)
		assert.Equal(t, "Bearer test-api-key", r.Header.Get("Authorization"))
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
		assert.Equal(t, config.DefaultUserAgent, r.Header.Get("User-Agent"))

		var req ExtractRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)
		assert.Equal(t, []string{"https://example.com/page"}, req.URLs)

		resp := ExtractResponse{
			Results: []ExtractResult{
				{
					URL:        "https://example.com/page",
					RawContent: "# Example Page\nThis is extracted content.",
				},
			},
			ResponseTime: 0.15,
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	resp, err := client.Extract(context.Background(), "https://example.com/page")

	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Len(t, resp.Results, 1)
	assert.Equal(t, "https://example.com/page", resp.Results[0].URL)
	assert.Equal(t, "# Example Page\nThis is extracted content.", resp.Results[0].RawContent)
}

func TestExtractValidation(t *testing.T) {
	client := NewClient("", "https://api.tavily.com", nil)

	// Missing API key
	_, err := client.Extract(context.Background(), "https://example.com")
	assert.ErrorContains(t, err, "tavily API key is required")

	// Empty URLs
	client = NewClient("some-key", "https://api.tavily.com", nil)
	_, err = client.Extract(context.Background(), "   ", "")
	assert.ErrorContains(t, err, "urls cannot be empty")
}

func TestExtractRetryOn5xxAnd429(t *testing.T) {
	var attempts int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		curr := atomic.AddInt32(&attempts, 1)
		if curr == 1 {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error": "rate limit"}`))
			return
		}
		if curr == 2 {
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write([]byte(`{"error": "bad gateway"}`))
			return
		}

		resp := ExtractResponse{
			Results: []ExtractResult{
				{URL: "https://example.com", RawContent: "Extracted after retries"},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	client.baseDelay = 1 * time.Millisecond

	resp, err := client.Extract(context.Background(), "https://example.com")
	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, int32(3), atomic.LoadInt32(&attempts))
	require.Len(t, resp.Results, 1)
	assert.Equal(t, "Extracted after retries", resp.Results[0].RawContent)
}

func TestExtractFailureAfterRetries(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error": "service unavailable"}`))
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	client.baseDelay = 1 * time.Millisecond
	client.maxRetries = 2

	_, err := client.Extract(context.Background(), "https://example.com")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tavily API request failed after 2 retries")

	var apiErr *APIError
	require.True(t, errors.As(err, &apiErr))
	assert.Equal(t, http.StatusServiceUnavailable, apiErr.StatusCode)
	assert.True(t, apiErr.IsRetryable())
}

func TestAPIError(t *testing.T) {
	err429 := &APIError{StatusCode: 429, Message: "rate limited"}
	assert.Equal(t, "tavily API returned status 429: rate limited", err429.Error())
	assert.True(t, err429.IsRetryable())

	err500 := &APIError{StatusCode: 500, Message: "server error"}
	assert.True(t, err500.IsRetryable())

	err401 := &APIError{StatusCode: 401, Message: "unauthorized"}
	assert.False(t, err401.IsRetryable())

	err400 := &APIError{StatusCode: 400, Message: "bad request"}
	assert.False(t, err400.IsRetryable())
	assert.False(t, err400.IsQuotaExceeded())

	err432 := &APIError{StatusCode: StatusPlanLimitExceeded, Message: "plan limit"}
	assert.False(t, err432.IsRetryable())
	assert.True(t, err432.IsQuotaExceeded())

	err433 := &APIError{StatusCode: StatusPayGoLimitExceeded, Message: "paygo limit"}
	assert.False(t, err433.IsRetryable())
	assert.True(t, err433.IsQuotaExceeded())
}

func TestSearchQuotaExceededNoRetry(t *testing.T) {
	for _, status := range []int{StatusPlanLimitExceeded, StatusPayGoLimitExceeded} {
		t.Run(http.StatusText(status)+"_"+string(rune('0'+status%10)), func(t *testing.T) {
			var attempts int32
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&attempts, 1)
				w.WriteHeader(status)
				_, _ = w.Write([]byte(`{"detail":"usage limit exceeded"}`))
			}))
			defer ts.Close()

			client := NewClient("test-api-key", ts.URL, ts.Client())
			client.baseDelay = 1 * time.Millisecond

			_, err := client.Search(context.Background(), SearchRequest{Query: "quota test"})
			require.Error(t, err)
			assert.Equal(t, int32(1), atomic.LoadInt32(&attempts))

			var apiErr *APIError
			require.True(t, errors.As(err, &apiErr))
			assert.Equal(t, status, apiErr.StatusCode)
			assert.True(t, apiErr.IsQuotaExceeded())
			assert.False(t, apiErr.IsRetryable())
		})
	}
}

func TestSearchSingleAttemptNoRetryAndRetryAfter(t *testing.T) {
	fixedNow := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

	var attempts int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		w.Header().Set("Retry-After", "45")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":"rate limited"}`))
	}))
	defer ts.Close()

	client := NewClient("test-api-key", ts.URL, ts.Client())
	client.now = func() time.Time { return fixedNow }

	_, err := client.SearchSingleAttempt(context.Background(), SearchRequest{Query: "rate limit"})
	require.Error(t, err)
	assert.Equal(t, int32(1), atomic.LoadInt32(&attempts))

	var apiErr *APIError
	require.True(t, errors.As(err, &apiErr))
	assert.Equal(t, http.StatusTooManyRequests, apiErr.StatusCode)
	assert.True(t, apiErr.IsRetryable())
	assert.True(t, apiErr.HasRetryAfter)
	assert.Equal(t, 45*time.Second, apiErr.RetryAfter)
}

func TestParseRetryAfter(t *testing.T) {
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

	tests := []struct {
		name    string
		header  string
		wantDur time.Duration
		wantOK  bool
	}{
		{name: "empty", header: "", wantDur: 0, wantOK: false},
		{name: "whitespace_only", header: "   ", wantDur: 0, wantOK: false},
		{name: "zero_seconds", header: "0", wantDur: 0, wantOK: true},
		{name: "positive_seconds_with_spaces", header: "  120  ", wantDur: 120 * time.Second, wantOK: true},
		{name: "negative_seconds", header: "-5", wantDur: 0, wantOK: false},
		{name: "overflow_seconds", header: "999999999999999999999999", wantDur: 0, wantOK: false},
		{name: "duration_overflow", header: "9223372037", wantDur: 0, wantOK: false},
		{name: "future_http_date", header: now.Add(90 * time.Second).Format(http.TimeFormat), wantDur: 90 * time.Second, wantOK: true},
		{name: "past_http_date", header: now.Add(-30 * time.Second).Format(http.TimeFormat), wantDur: 0, wantOK: true},
		{name: "malformed", header: "tomorrow-ish", wantDur: 0, wantOK: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotDur, gotOK := parseRetryAfter(tc.header, now)
			assert.Equal(t, tc.wantOK, gotOK)
			assert.Equal(t, tc.wantDur, gotDur)
		})
	}
}

type failingReadCloser struct{}

func (failingReadCloser) Read(_ []byte) (int, error) { return 0, errors.New("broken stream") }
func (failingReadCloser) Close() error               { return nil }

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestSearchErrorStatusClassifiedEvenIfBodyReadFails(t *testing.T) {
	var attempts int32
	httpClient := &http.Client{
		Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			atomic.AddInt32(&attempts, 1)
			return &http.Response{
				StatusCode: StatusPlanLimitExceeded,
				Header:     make(http.Header),
				Body:       failingReadCloser{},
			}, nil
		}),
	}

	client := NewClient("test-api-key", "https://api.tavily.com", httpClient)
	_, err := client.Search(context.Background(), SearchRequest{Query: "broken body"})
	require.Error(t, err)
	assert.Equal(t, int32(1), atomic.LoadInt32(&attempts))

	var apiErr *APIError
	require.True(t, errors.As(err, &apiErr))
	assert.Equal(t, StatusPlanLimitExceeded, apiErr.StatusCode)
	assert.True(t, apiErr.IsQuotaExceeded())
}
