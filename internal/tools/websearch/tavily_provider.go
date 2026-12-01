package websearch

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"time"

	"bob/internal/tools/tavily"
)

// TavilyProviderConfig configures the Tavily SearchProvider adapter and its cooldown policy.
type TavilyProviderConfig struct {
	QuotaCooldown     time.Duration
	RateLimitCooldown time.Duration
	RateLimitJitter   time.Duration
	ProbeFailureDelay time.Duration
	Now               func() time.Time
	Jitter            func(max time.Duration) time.Duration
	Logger            *slog.Logger
}

// TavilyProvider adapts *tavily.Client to SearchProvider with single-attempt execution
// and mutex-protected cooldown & single-flight recovery probe state.
type TavilyProvider struct {
	client            *tavily.Client
	cooldown          *CooldownTracker
	quotaCooldown     time.Duration
	rateLimitCooldown time.Duration
	rateLimitJitter   time.Duration
	probeFailureDelay time.Duration
	logger            *slog.Logger
}

// NewTavilyProvider creates a new Tavily SearchProvider adapter.
func NewTavilyProvider(client *tavily.Client, cfg TavilyProviderConfig) *TavilyProvider {
	quotaCooldown := cfg.QuotaCooldown
	if quotaCooldown <= 0 {
		quotaCooldown = DefaultQuotaCooldown
	}
	rateLimitCooldown := cfg.RateLimitCooldown
	if rateLimitCooldown <= 0 {
		rateLimitCooldown = DefaultRateLimitCooldown
	}
	rateLimitJitter := cfg.RateLimitJitter
	if rateLimitJitter < 0 {
		rateLimitJitter = 0
	} else if rateLimitJitter == 0 {
		rateLimitJitter = DefaultRateLimitJitter
	}
	probeFailureDelay := cfg.ProbeFailureDelay
	if probeFailureDelay <= 0 {
		probeFailureDelay = DefaultProbeFailureDelay
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}

	return &TavilyProvider{
		client:            client,
		cooldown:          NewCooldownTracker(cfg.Now, cfg.Jitter),
		quotaCooldown:     quotaCooldown,
		rateLimitCooldown: rateLimitCooldown,
		rateLimitJitter:   rateLimitJitter,
		probeFailureDelay: probeFailureDelay,
		logger:            logger,
	}
}

// Name returns the canonical provider name.
func (p *TavilyProvider) Name() string {
	return ProviderTavily
}

// Search executes a single Tavily search attempt, honoring active cooldowns and
// managing single-flight recovery probe transitions.
func (p *TavilyProvider) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	if p.client == nil {
		return nil, &ProviderError{
			Provider:  ProviderTavily,
			Reason:    "not_configured",
			Retryable: false,
		}
	}

	decision := p.cooldown.Acquire()
	if !decision.Allowed {
		reason := decision.SkipReason
		if reason == "" {
			reason = "cooldown_active"
		}
		return nil, &ProviderError{
			Provider:  ProviderTavily,
			Reason:    "cooldown_" + reason,
			Retryable: false,
			Cooldown:  true,
		}
	}

	tReq := tavily.SearchRequest{
		Query:         req.Query,
		SearchDepth:   req.SearchDepth,
		MaxResults:    req.MaxResults,
		IncludeAnswer: true,
	}

	resp, err := p.client.SearchSingleAttempt(ctx, tReq)
	if err != nil {
		// Distinguish caller cancellation/deadline from per-provider timeout.
		if ctx.Err() != nil && !errors.Is(context.Cause(ctx), errProviderTimeout) {
			p.cooldown.CompleteCancel(decision)
			return nil, ctx.Err()
		}

		var apiErr *tavily.APIError
		if errors.As(err, &apiErr) {
			switch {
			case apiErr.IsQuotaExceeded():
				until, changed := p.cooldown.RecordCooldown(decision, p.quotaCooldown, 0, 0, "quota_exceeded")
				if changed {
					p.logger.Warn("tavily cooldown activated",
						"provider", ProviderTavily,
						"reason", "quota_exceeded",
						"status_code", apiErr.StatusCode,
						"probe", decision.IsProbe,
						"cooldown_until", until.UTC().Format(time.RFC3339),
					)
				}
				return nil, &ProviderError{
					Provider:   ProviderTavily,
					Reason:     "quota_exceeded",
					StatusCode: apiErr.StatusCode,
					Retryable:  false,
				}
			case apiErr.StatusCode == http.StatusTooManyRequests:
				var floor time.Duration
				if apiErr.HasRetryAfter {
					floor = apiErr.RetryAfter
				}
				until, changed := p.cooldown.RecordCooldown(decision, p.rateLimitCooldown, p.rateLimitJitter, floor, "rate_limited")
				if changed {
					p.logger.Warn("tavily cooldown activated",
						"provider", ProviderTavily,
						"reason", "rate_limited",
						"status_code", apiErr.StatusCode,
						"has_retry_after", apiErr.HasRetryAfter,
						"retry_after_ms", apiErr.RetryAfter.Milliseconds(),
						"probe", decision.IsProbe,
						"cooldown_until", until.UTC().Format(time.RFC3339),
					)
				}
				return nil, &ProviderError{
					Provider:   ProviderTavily,
					Reason:     "rate_limited",
					StatusCode: apiErr.StatusCode,
					Retryable:  true,
				}
			case apiErr.StatusCode >= 500:
				if decision.IsProbe {
					p.extendProbeCooldown(decision, "http_5xx", apiErr.StatusCode)
				}
				return nil, &ProviderError{
					Provider:   ProviderTavily,
					Reason:     "http_5xx",
					StatusCode: apiErr.StatusCode,
					Retryable:  true,
				}
			default:
				if decision.IsProbe {
					p.extendProbeCooldown(decision, "http_4xx", apiErr.StatusCode)
				}
				return nil, &ProviderError{
					Provider:   ProviderTavily,
					Reason:     "http_4xx",
					StatusCode: apiErr.StatusCode,
					Retryable:  false,
				}
			}
		}

		if errors.Is(context.Cause(ctx), errProviderTimeout) || errors.Is(err, context.DeadlineExceeded) {
			if decision.IsProbe {
				p.extendProbeCooldown(decision, "timeout", 0)
			}
			return nil, &ProviderError{
				Provider:  ProviderTavily,
				Reason:    "timeout",
				Retryable: true,
			}
		}

		if decision.IsProbe {
			p.extendProbeCooldown(decision, "transport_error", 0)
		}
		return nil, &ProviderError{
			Provider:  ProviderTavily,
			Reason:    "transport_error",
			Retryable: true,
		}
	}

	if p.cooldown.CompleteSuccess(decision) {
		p.logger.Info("tavily recovery probe succeeded; cooldown cleared",
			"provider", ProviderTavily,
			"result_count", len(resp.Results),
		)
	}

	results := make([]SearchResult, 0, len(resp.Results))
	for _, r := range resp.Results {
		results = append(results, SearchResult{
			Title:   r.Title,
			URL:     r.URL,
			Content: r.Content,
			Score:   r.Score,
		})
	}

	query := resp.Query
	if query == "" {
		query = req.Query
	}

	return &SearchResponse{
		Query:    query,
		Answer:   resp.Answer,
		Results:  results,
		Provider: ProviderTavily,
		Coverage: CoverageWeb,
	}, nil
}

func (p *TavilyProvider) extendProbeCooldown(decision CooldownDecision, reason string, statusCode int) {
	until, changed := p.cooldown.RecordCooldown(decision, p.probeFailureDelay, 0, 0, "probe_"+reason)
	if changed {
		p.logger.Warn("tavily recovery probe failed; cooldown extended",
			"provider", ProviderTavily,
			"reason", reason,
			"status_code", statusCode,
			"cooldown_until", until.UTC().Format(time.RFC3339),
		)
	}
}
