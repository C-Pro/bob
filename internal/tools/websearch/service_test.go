package websearch

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/tools/tavily"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type stubProvider struct {
	name string
	fn   func(ctx context.Context, req SearchRequest) (*SearchResponse, error)
}

func (s *stubProvider) Name() string { return s.name }
func (s *stubProvider) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	return s.fn(ctx, req)
}

func TestServiceFallbackOnTavilyQuotaAndCooldownRecovery(t *testing.T) {
	var nowMu sync.Mutex
	current := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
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

	var tavilyCalls atomic.Int32
	var returnOK atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		tavilyCalls.Add(1)
		if !returnOK.Load() {
			w.WriteHeader(tavily.StatusPlanLimitExceeded)
			_, _ = w.Write([]byte(`{"detail":"secret-upstream-quota-text"}`))
			return
		}
		_ = json.NewEncoder(w).Encode(tavily.SearchResponse{
			Query:   "golang",
			Results: []tavily.SearchResult{}, // valid empty result must still clear cooldown
		})
	}))
	defer ts.Close()

	tClient := tavily.NewClient("secret-key", ts.URL, ts.Client())
	tProvider := NewTavilyProvider(tClient, TavilyProviderConfig{
		QuotaCooldown: 30 * time.Minute,
		Now:           nowFn,
		Jitter:        func(time.Duration) time.Duration { return 0 },
	})

	var fallbackCalls atomic.Int32
	fallback := &stubProvider{
		name: ProviderWikipedia,
		fn: func(_ context.Context, req SearchRequest) (*SearchResponse, error) {
			fallbackCalls.Add(1)
			return &SearchResponse{
				Query:    req.Query,
				Provider: ProviderWikipedia,
				Coverage: CoverageWikipediaOnly,
				Results:  []SearchResult{{Title: "Go", URL: "https://en.wikipedia.org/?curid=1", Content: "Go language"}},
			}, nil
		},
	}

	svc := NewService([]SearchProvider{tProvider, fallback}, ServiceConfig{})

	// 1. First call hits Tavily 432 -> falls back to Wikipedia and opens 30m cooldown.
	resp, err := svc.Search(context.Background(), SearchRequest{Query: "golang"})
	require.NoError(t, err)
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, CoverageWikipediaOnly, resp.Coverage)
	assert.Equal(t, "tavily:quota_exceeded", resp.FallbackReason)
	assert.Equal(t, int32(1), tavilyCalls.Load())
	assert.Equal(t, int32(1), fallbackCalls.Load())

	// 2. Second call during cooldown skips Tavily completely.
	advance(10 * time.Minute)
	resp, err = svc.Search(context.Background(), SearchRequest{Query: "golang"})
	require.NoError(t, err)
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, "tavily:cooldown_quota_exceeded", resp.FallbackReason)
	assert.Equal(t, int32(1), tavilyCalls.Load())
	assert.Equal(t, int32(2), fallbackCalls.Load())

	// 3. After cooldown expiry, single recovery probe runs; even empty results recover Tavily.
	advance(21 * time.Minute)
	returnOK.Store(true)
	resp, err = svc.Search(context.Background(), SearchRequest{Query: "golang"})
	require.NoError(t, err)
	assert.Equal(t, ProviderTavily, resp.Provider)
	assert.Equal(t, CoverageWeb, resp.Coverage)
	assert.Empty(t, resp.FallbackReason)
	assert.Empty(t, resp.Results)
	assert.Equal(t, int32(2), tavilyCalls.Load())
	assert.Equal(t, int32(2), fallbackCalls.Load()) // valid empty result ends chain
}

func TestCooldownConcurrencySingleProbeAndCancellation(t *testing.T) {
	var nowMu sync.Mutex
	current := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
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
	var tavilyCalls atomic.Int32
	var mode atomic.Int32 // 0 = 432, 1 = block for probe, 2 = 200 OK

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tavilyCalls.Add(1)
		switch mode.Load() {
		case 0:
			w.WriteHeader(tavily.StatusPayGoLimitExceeded)
		case 1:
			close(probeStarted)
			select {
			case <-releaseProbe:
				w.WriteHeader(http.StatusInternalServerError)
			case <-r.Context().Done():
				return
			}
		case 2:
			_ = json.NewEncoder(w).Encode(tavily.SearchResponse{
				Query:   "recovered",
				Results: []tavily.SearchResult{{Title: "OK", URL: "https://example.com"}},
			})
		}
	}))
	defer ts.Close()
	defer close(releaseProbe)

	tProvider := NewTavilyProvider(tavily.NewClient("key", ts.URL, ts.Client()), TavilyProviderConfig{
		QuotaCooldown:     10 * time.Minute,
		ProbeFailureDelay: 5 * time.Minute,
		Now:               nowFn,
		Jitter:            func(time.Duration) time.Duration { return 0 },
	})

	// Trigger 433 cooldown.
	_, err := tProvider.Search(context.Background(), SearchRequest{Query: "q1"})
	require.Error(t, err)
	assert.Equal(t, int32(1), tavilyCalls.Load())

	// Expire cooldown and launch a probe that blocks; concurrent caller must skip immediately.
	advance(11 * time.Minute)
	mode.Store(1)

	probeCtx, probeCancel := context.WithCancel(context.Background())
	var wg sync.WaitGroup
	wg.Add(1)
	var probeErr error
	go func() {
		defer wg.Done()
		_, probeErr = tProvider.Search(probeCtx, SearchRequest{Query: "probe"})
	}()

	<-probeStarted

	// Concurrent caller sees recovery_probe_in_progress without hitting HTTP.
	_, skipErr := tProvider.Search(context.Background(), SearchRequest{Query: "concurrent"})
	var pErr *ProviderError
	require.ErrorAs(t, skipErr, &pErr)
	assert.True(t, pErr.Cooldown)
	assert.Equal(t, "cooldown_recovery_probe_in_progress", pErr.Reason)
	assert.Equal(t, int32(2), tavilyCalls.Load())

	// Cancel the probing caller -> probe ownership must be released cleanly, not wedged.
	probeCancel()
	wg.Wait()
	assert.ErrorIs(t, probeErr, context.Canceled)

	// Next caller can now probe and recover!
	mode.Store(2)
	resp, err := tProvider.Search(context.Background(), SearchRequest{Query: "recovered"})
	require.NoError(t, err)
	assert.Equal(t, ProviderTavily, resp.Provider)
	assert.Equal(t, int32(3), tavilyCalls.Load())
}

func TestCooldownTrackerInvariants(t *testing.T) {
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	tracker := NewCooldownTracker(
		func() time.Time { return now },
		func(max time.Duration) time.Duration { return max },
	)

	// Two ordinary requests admitted while closed.
	d1 := tracker.Acquire()
	d2 := tracker.Acquire()
	require.True(t, d1.Allowed && !d1.IsProbe)
	require.True(t, d2.Allowed && !d2.IsProbe)

	// d2 hits 432 -> opens 30m quota cooldown.
	untilQuota, changed := tracker.RecordCooldown(d2, 30*time.Minute, 0, 0, "quota_exceeded")
	require.True(t, changed)
	assert.Equal(t, now.Add(30*time.Minute), untilQuota)

	// d1 (admitted before cooldown) completes successfully -> must NOT clear cooldown!
	assert.False(t, tracker.CompleteSuccess(d1))
	d3 := tracker.Acquire()
	assert.False(t, d3.Allowed)
	assert.Equal(t, "quota_exceeded", d3.SkipReason)

	// A late 429 (60s + 15s jitter) must NOT shorten the existing 30m quota cooldown.
	untilRate, changed := tracker.RecordCooldown(d1, 60*time.Second, 15*time.Second, 0, "rate_limited")
	assert.False(t, changed)
	assert.Equal(t, untilQuota, untilRate)

	// Rate-limit Retry-After floor is respected and never reduced by jitter.
	now = now.Add(31 * time.Minute)
	probe := tracker.Acquire()
	require.True(t, probe.Allowed && probe.IsProbe)
	untilRetryAfter, changed := tracker.RecordCooldown(probe, 60*time.Second, 15*time.Second, 180*time.Second, "rate_limited")
	require.True(t, changed)
	assert.Equal(t, now.Add(180*time.Second), untilRetryAfter)
}

func TestCooldownInterveningExtensionNotErasedByProbe(t *testing.T) {
	t.Run("probe_success_does_not_clear_intervening_extension", func(t *testing.T) {
		now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
		tracker := NewCooldownTracker(func() time.Time { return now }, func(time.Duration) time.Duration { return 0 })

		ord1 := tracker.Acquire()
		ord2 := tracker.Acquire()
		_, _ = tracker.RecordCooldown(ord1, 1*time.Minute, 0, 0, "rate_limited")

		// Advance past short cooldown and start probe.
		now = now.Add(2 * time.Minute)
		probe := tracker.Acquire()
		require.True(t, probe.Allowed && probe.IsProbe)

		// While probe is in flight, ord2 reports 30m quota exhaustion.
		quotaUntil, changed := tracker.RecordCooldown(ord2, 30*time.Minute, 0, 0, "quota_exceeded")
		require.True(t, changed)

		// Probe succeeds -> must NOT erase the newer 30m quota suspension, and must release probing state.
		assert.False(t, tracker.CompleteSuccess(probe))
		next := tracker.Acquire()
		assert.False(t, next.Allowed)
		assert.Equal(t, "quota_exceeded", next.SkipReason)
		assert.Equal(t, quotaUntil, next.Until)
	})

	t.Run("probe_failure_does_not_shorten_intervening_extension", func(t *testing.T) {
		now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
		tracker := NewCooldownTracker(func() time.Time { return now }, func(time.Duration) time.Duration { return 0 })

		ord1 := tracker.Acquire()
		ord2 := tracker.Acquire()
		_, _ = tracker.RecordCooldown(ord1, 1*time.Minute, 0, 0, "rate_limited")

		now = now.Add(2 * time.Minute)
		probe := tracker.Acquire()
		require.True(t, probe.Allowed && probe.IsProbe)

		quotaUntil, changed := tracker.RecordCooldown(ord2, 30*time.Minute, 0, 0, "quota_exceeded")
		require.True(t, changed)

		// Probe fails with a shorter 5m delay -> must keep the 30m deadline.
		keptUntil, changed := tracker.RecordCooldown(probe, 5*time.Minute, 0, 0, "probe_http_5xx")
		assert.False(t, changed)
		assert.Equal(t, quotaUntil, keptUntil)

		next := tracker.Acquire()
		assert.False(t, next.Allowed)
		assert.Equal(t, "quota_exceeded", next.SkipReason)
		assert.Equal(t, quotaUntil, next.Until)
	})

	t.Run("overflow_safe_delay_and_jitter", func(t *testing.T) {
		now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
		tracker := NewCooldownTracker(func() time.Time { return now }, nil)
		d := tracker.Acquire()
		until, changed := tracker.RecordCooldown(d, time.Duration(1<<62), time.Duration(1<<62), 48*time.Hour, "extreme")
		require.True(t, changed)
		assert.True(t, until.After(now.Add(48*time.Hour)))
	})

	t.Run("retry_after_floor_exceeding_24h_preserved", func(t *testing.T) {
		now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
		tracker := NewCooldownTracker(func() time.Time { return now }, func(time.Duration) time.Duration { return 0 })
		d := tracker.Acquire()
		until, changed := tracker.RecordCooldown(d, 60*time.Second, 0, 48*time.Hour, "rate_limited")
		require.True(t, changed)
		assert.Equal(t, now.Add(48*time.Hour), until)
	})
}

func TestServiceFairBudgetReachesFinalProvider(t *testing.T) {
	slow := func(name string) SearchProvider {
		return &stubProvider{
			name: name,
			fn: func(ctx context.Context, _ SearchRequest) (*SearchResponse, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			},
		}
	}
	var wikiCalled atomic.Bool
	wiki := &stubProvider{
		name: ProviderWikipedia,
		fn: func(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
			wikiCalled.Store(true)
			deadline, ok := ctx.Deadline()
			require.True(t, ok)
			assert.Greater(t, time.Until(deadline), 5*time.Millisecond)
			return &SearchResponse{
				Query:    req.Query,
				Provider: ProviderWikipedia,
				Coverage: CoverageWikipediaOnly,
				Results:  []SearchResult{{Title: "Reached", URL: "https://en.wikipedia.org/?curid=1"}},
			}, nil
		},
	}

	svc := NewService([]SearchProvider{
		slow(ProviderTavily),
		slow(ProviderSearXNG),
		wiki,
	}, ServiceConfig{
		OverallTimeout:  200 * time.Millisecond,
		ProviderTimeout: 150 * time.Millisecond,
	})

	resp, err := svc.Search(context.Background(), SearchRequest{Query: "fair share"})
	require.NoError(t, err)
	assert.True(t, wikiCalled.Load())
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, "tavily:timeout", resp.FallbackReason)
}

func TestServiceCallerCancelDuringSuccessRejected(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p := &stubProvider{
		name: ProviderWikipedia,
		fn: func(_ context.Context, req SearchRequest) (*SearchResponse, error) {
			cancel()
			return &SearchResponse{
				Query:    req.Query,
				Provider: ProviderWikipedia,
				Results:  []SearchResult{{Title: "Too Late", URL: "https://en.wikipedia.org/?curid=1"}},
			}, nil
		},
	}

	svc := NewService([]SearchProvider{p}, ServiceConfig{})
	resp, err := svc.Search(ctx, SearchRequest{Query: "cancel race"})
	assert.Nil(t, resp)
	require.ErrorIs(t, err, context.Canceled)
}

func TestTavilyStalledQuotaBodyFallsBackPromptly(t *testing.T) {
	releaseStall := make(chan struct{})
	var tavilyCalls atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tavilyCalls.Add(1)
		w.WriteHeader(tavily.StatusPlanLimitExceeded)
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		select {
		case <-releaseStall:
		case <-r.Context().Done():
		}
	}))
	defer ts.Close()
	defer close(releaseStall)

	fallback := &stubProvider{
		name: ProviderWikipedia,
		fn: func(_ context.Context, req SearchRequest) (*SearchResponse, error) {
			return &SearchResponse{
				Query:    req.Query,
				Provider: ProviderWikipedia,
				Coverage: CoverageWikipediaOnly,
				Results:  []SearchResult{{Title: "Fast Fallback", URL: "https://en.wikipedia.org/?curid=1"}},
			}, nil
		},
	}

	tProvider := NewTavilyProvider(tavily.NewClient("key", ts.URL, ts.Client()), TavilyProviderConfig{
		QuotaCooldown: 10 * time.Minute,
	})
	svc := NewService([]SearchProvider{tProvider, fallback}, ServiceConfig{
		OverallTimeout:  5 * time.Second,
		ProviderTimeout: 3 * time.Second,
	})

	start := time.Now()
	resp, err := svc.Search(context.Background(), SearchRequest{Query: "stalled 432"})
	elapsed := time.Since(start)
	require.NoError(t, err)
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, "tavily:quota_exceeded", resp.FallbackReason)
	assert.Less(t, elapsed, 1*time.Second, "must fall back immediately without waiting for stalled 432 body")

	// Subsequent call skips Tavily immediately via cooldown.
	resp2, err := svc.Search(context.Background(), SearchRequest{Query: "second call"})
	require.NoError(t, err)
	assert.Equal(t, "tavily:cooldown_quota_exceeded", resp2.FallbackReason)
	assert.Equal(t, int32(1), tavilyCalls.Load())
}

func TestTavily429RetryAfterCooldownAndFailedProbeExtension(t *testing.T) {
	var nowMu sync.Mutex
	current := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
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

	var mode atomic.Int32 // 0 = 429 Retry-After:120, 1 = 503 probe fail, 2 = 200 OK
	var calls atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		switch mode.Load() {
		case 0:
			w.Header().Set("Retry-After", "120")
			w.WriteHeader(http.StatusTooManyRequests)
		case 1:
			w.WriteHeader(http.StatusServiceUnavailable)
		case 2:
			_ = json.NewEncoder(w).Encode(tavily.SearchResponse{
				Query:   "ok",
				Results: []tavily.SearchResult{{Title: "Recovered", URL: "https://example.com"}},
			})
		}
	}))
	defer ts.Close()

	tProvider := NewTavilyProvider(tavily.NewClient("key", ts.URL, ts.Client()), TavilyProviderConfig{
		RateLimitCooldown: 30 * time.Second,
		ProbeFailureDelay: 5 * time.Minute,
		Now:               nowFn,
		Jitter:            func(time.Duration) time.Duration { return 0 },
	})

	// 1. Hit 429 with Retry-After: 120s -> opens 120s cooldown.
	_, err := tProvider.Search(context.Background(), SearchRequest{Query: "q1"})
	require.Error(t, err)
	assert.Equal(t, int32(1), calls.Load())

	// 2. At +60s, still in cooldown (Retry-After floor respected).
	advance(60 * time.Second)
	_, err = tProvider.Search(context.Background(), SearchRequest{Query: "q2"})
	var pErr *ProviderError
	require.ErrorAs(t, err, &pErr)
	assert.True(t, pErr.Cooldown)
	assert.Equal(t, int32(1), calls.Load())

	// 3. At +121s, recovery probe fails with 503 -> extends cooldown by ProbeFailureDelay (5m).
	advance(61 * time.Second)
	mode.Store(1)
	_, err = tProvider.Search(context.Background(), SearchRequest{Query: "probe-fail"})
	require.Error(t, err)
	assert.Equal(t, int32(2), calls.Load())

	// 4. At +2m after probe failure, still suspended (no probe storm).
	advance(2 * time.Minute)
	_, err = tProvider.Search(context.Background(), SearchRequest{Query: "during-extension"})
	require.ErrorAs(t, err, &pErr)
	assert.True(t, pErr.Cooldown)
	assert.Equal(t, int32(2), calls.Load())

	// 5. After 5m extension expires, probe succeeds and clears cooldown.
	advance(4 * time.Minute)
	mode.Store(2)
	resp, err := tProvider.Search(context.Background(), SearchRequest{Query: "ok"})
	require.NoError(t, err)
	assert.Equal(t, ProviderTavily, resp.Provider)
	assert.Equal(t, int32(3), calls.Load())
}

func TestServiceAggregateErrorDoesNotUnwrapProviderTimeout(t *testing.T) {
	slowProvider := &stubProvider{
		name: ProviderSearXNG,
		fn: func(ctx context.Context, _ SearchRequest) (*SearchResponse, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}
	failProvider := &stubProvider{
		name: ProviderWikipedia,
		fn: func(_ context.Context, _ SearchRequest) (*SearchResponse, error) {
			return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "http_5xx", StatusCode: 503, Retryable: true}
		},
	}

	svc := NewService([]SearchProvider{slowProvider, failProvider}, ServiceConfig{
		OverallTimeout:  500 * time.Millisecond,
		ProviderTimeout: 40 * time.Millisecond,
	})

	_, err := svc.Search(context.Background(), SearchRequest{Query: "timeout test"})
	require.Error(t, err)

	var aggErr *AggregateError
	require.ErrorAs(t, err, &aggErr)
	assert.True(t, aggErr.IsRetryable())
	assert.False(t, errors.Is(err, context.DeadlineExceeded), "provider timeout must not leak via Unwrap")
	assert.Contains(t, aggErr.Error(), "searxng:timeout")
	assert.Contains(t, aggErr.Error(), "wikipedia:http_5xx(503)")
}

func TestServiceAllProvidersCooldownIsNotRetryable(t *testing.T) {
	cdProvider := &stubProvider{
		name: ProviderTavily,
		fn: func(_ context.Context, _ SearchRequest) (*SearchResponse, error) {
			return nil, &ProviderError{Provider: ProviderTavily, Reason: "cooldown_quota_exceeded", Retryable: false, Cooldown: true}
		},
	}

	svc := NewService([]SearchProvider{cdProvider}, ServiceConfig{})
	_, err := svc.Search(context.Background(), SearchRequest{Query: "cooldown only"})
	require.Error(t, err)

	var aggErr *AggregateError
	require.ErrorAs(t, err, &aggErr)
	assert.False(t, aggErr.IsRetryable())
}

func TestServiceCallerCancellationStopsImmediately(t *testing.T) {
	var secondCalled atomic.Bool
	first := &stubProvider{
		name: ProviderTavily,
		fn: func(ctx context.Context, _ SearchRequest) (*SearchResponse, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}
	second := &stubProvider{
		name: ProviderWikipedia,
		fn: func(_ context.Context, _ SearchRequest) (*SearchResponse, error) {
			secondCalled.Store(true)
			return &SearchResponse{Query: "q"}, nil
		},
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	svc := NewService([]SearchProvider{first, second}, ServiceConfig{})
	_, err := svc.Search(ctx, SearchRequest{Query: "cancelled"})
	require.ErrorIs(t, err, context.Canceled)
	assert.False(t, secondCalled.Load())
}

func TestFullFallbackChainExaTavilyParallelWikipedia(t *testing.T) {
	var exaFail, tavilyFail, parallelFail atomic.Bool
	var exaCalls, tavilyCalls, parallelCalls, wikiCalls atomic.Int32

	exaSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		exaCalls.Add(1)
		if exaFail.Load() {
			w.WriteHeader(http.StatusPaymentRequired)
			_, _ = w.Write([]byte(`{"error":"no_more_credits"}`))
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"results": []map[string]any{
				{"title": "Exa Hit", "url": "https://exa.example/1", "highlights": []string{"from exa"}},
			},
		})
	}))
	defer exaSrv.Close()

	tavilySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		tavilyCalls.Add(1)
		if tavilyFail.Load() {
			w.WriteHeader(tavily.StatusPlanLimitExceeded)
			_, _ = w.Write([]byte(`{"detail":"plan limit"}`))
			return
		}
		_ = json.NewEncoder(w).Encode(tavily.SearchResponse{
			Query:   "q",
			Results: []tavily.SearchResult{{Title: "Tavily Hit", URL: "https://tavily.example/1", Content: "from tavily"}},
		})
	}))
	defer tavilySrv.Close()

	parallelSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		parallelCalls.Add(1)
		if parallelFail.Load() {
			w.WriteHeader(http.StatusPaymentRequired)
			_, _ = w.Write([]byte(`{"error":"credits exhausted"}`))
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"search_id": "par_1",
			"results": []map[string]any{
				{"title": "Parallel Hit", "url": "https://parallel.example/1", "excerpts": []string{"from parallel"}},
			},
		})
	}))
	defer parallelSrv.Close()

	wikiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		wikiCalls.Add(1)
		_, _ = w.Write([]byte(`{"query":{"search":[{"pageid":77,"title":"Wiki Hit","snippet":"from wikipedia"}]}}`))
	}))
	defer wikiSrv.Close()

	svc := NewService([]SearchProvider{
		NewExaProvider(ExaConfig{APIKey: "exa-k", BaseURL: exaSrv.URL, HTTPClient: exaSrv.Client()}),
		NewTavilyProvider(tavily.NewClient("tav-k", tavilySrv.URL, tavilySrv.Client()), TavilyProviderConfig{}),
		NewParallelProvider(ParallelConfig{APIKey: "par-k", BaseURL: parallelSrv.URL, HTTPClient: parallelSrv.Client()}),
		NewWikipediaProvider(WikipediaConfig{Endpoint: wikiSrv.URL, HTTPClient: wikiSrv.Client(), MinInterval: -1}),
	}, ServiceConfig{})

	// 1. Exa succeeds -> downstream providers are not called.
	resp, err := svc.Search(context.Background(), SearchRequest{Query: "test query"})
	require.NoError(t, err)
	assert.Equal(t, ProviderExa, resp.Provider)
	assert.Equal(t, CoverageWeb, resp.Coverage)
	assert.Empty(t, resp.FallbackReason)
	assert.Equal(t, int32(1), exaCalls.Load())
	assert.Equal(t, int32(0), tavilyCalls.Load())
	assert.Equal(t, int32(0), parallelCalls.Load())
	assert.Equal(t, int32(0), wikiCalls.Load())

	// 2. Exa fails with 402 -> falls back to Tavily.
	exaFail.Store(true)
	resp, err = svc.Search(context.Background(), SearchRequest{Query: "test query"})
	require.NoError(t, err)
	assert.Equal(t, ProviderTavily, resp.Provider)
	assert.Equal(t, CoverageWeb, resp.Coverage)
	assert.Equal(t, "exa:quota_exceeded", resp.FallbackReason)
	assert.Equal(t, int32(2), exaCalls.Load())
	assert.Equal(t, int32(1), tavilyCalls.Load())
	assert.Equal(t, int32(0), parallelCalls.Load())
	assert.Equal(t, int32(0), wikiCalls.Load())

	// 3. Exa is in cooldown (skipped) and Tavily fails with 432 -> falls back to Parallel.
	tavilyFail.Store(true)
	resp, err = svc.Search(context.Background(), SearchRequest{Query: "test query"})
	require.NoError(t, err)
	assert.Equal(t, ProviderParallel, resp.Provider)
	assert.Equal(t, CoverageWeb, resp.Coverage)
	assert.Equal(t, "exa:cooldown_quota_exceeded", resp.FallbackReason)
	assert.Equal(t, int32(2), exaCalls.Load())
	assert.Equal(t, int32(2), tavilyCalls.Load())
	assert.Equal(t, int32(1), parallelCalls.Load())
	assert.Equal(t, int32(0), wikiCalls.Load())

	// 4. Exa (cooldown), Tavily (cooldown), and Parallel (402) all fail -> falls back to Wikipedia.
	parallelFail.Store(true)
	resp, err = svc.Search(context.Background(), SearchRequest{Query: "test query"})
	require.NoError(t, err)
	assert.Equal(t, ProviderWikipedia, resp.Provider)
	assert.Equal(t, CoverageWikipediaOnly, resp.Coverage)
	assert.Equal(t, "exa:cooldown_quota_exceeded", resp.FallbackReason)
	assert.Equal(t, int32(2), exaCalls.Load())
	assert.Equal(t, int32(2), tavilyCalls.Load())
	assert.Equal(t, int32(2), parallelCalls.Load())
	assert.Equal(t, int32(1), wikiCalls.Load())
}
