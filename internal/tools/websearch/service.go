package websearch

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"
)

// ServiceConfig configures timeouts and logging for the fallback web search Service.
type ServiceConfig struct {
	OverallTimeout  time.Duration
	ProviderTimeout time.Duration
	Logger          *slog.Logger
}

// Service orchestrates ordered web search providers with per-provider and overall
// deadline budgeting, normalized metadata, and explicit aggregate error classification.
type Service struct {
	providers       []SearchProvider
	overallTimeout  time.Duration
	providerTimeout time.Duration
	logger          *slog.Logger
}

// NewService constructs a Service executing the provided SearchProviders in order.
func NewService(providers []SearchProvider, cfg ServiceConfig) *Service {
	overallTimeout := cfg.OverallTimeout
	if overallTimeout <= 0 {
		overallTimeout = DefaultOverallTimeout
	}
	providerTimeout := cfg.ProviderTimeout
	if providerTimeout <= 0 {
		providerTimeout = DefaultProviderTimeout
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}

	filtered := make([]SearchProvider, 0, len(providers))
	for _, p := range providers {
		if p != nil {
			filtered = append(filtered, p)
		}
	}

	return &Service{
		providers:       filtered,
		overallTimeout:  overallTimeout,
		providerTimeout: providerTimeout,
		logger:          logger,
	}
}

// ProviderNames returns the ordered names of configured providers in this Service.
func (s *Service) ProviderNames() []string {
	names := make([]string, 0, len(s.providers))
	for _, p := range s.providers {
		names = append(names, p.Name())
	}
	return names
}

// Search executes the search request across configured providers in order until one
// succeeds or all providers fail.
func (s *Service) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	req.Query = strings.TrimSpace(req.Query)
	if req.Query == "" {
		return nil, &AggregateError{
			Message:   "query cannot be empty",
			Retryable: false,
		}
	}
	if req.MaxResults <= 0 {
		req.MaxResults = DefaultMaxResults
	} else if req.MaxResults > MaxAllowedResults {
		req.MaxResults = MaxAllowedResults
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if len(s.providers) == 0 {
		return nil, &AggregateError{
			Message:   "no web search providers configured",
			Retryable: false,
		}
	}

	invocationStart := time.Now()
	overallDeadline := invocationStart.Add(s.overallTimeout)
	if existing, ok := ctx.Deadline(); ok && existing.Before(overallDeadline) {
		overallDeadline = existing
	}

	var (
		attempts           []AttemptSummary
		firstFailureReason string
		anyRetryable       bool
		allCooldown        = true
	)

	for i, provider := range s.providers {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		remaining := time.Until(overallDeadline)
		if remaining <= 0 {
			anyRetryable = true
			allCooldown = false
			attempts = append(attempts, AttemptSummary{
				Provider: provider.Name(),
				Outcome:  "budget_exhausted",
			})
			s.logger.Warn("web_search provider attempt skipped due to exhausted overall budget",
				"provider", provider.Name(),
				"outcome", "budget_exhausted",
				"total_elapsed_ms", time.Since(invocationStart).Milliseconds(),
			)
			break
		}

		// Divide remaining budget fairly across remaining providers so early slow
		// providers cannot starve the final fallback.
		remainingProviders := len(s.providers) - i
		fairShare := remaining / time.Duration(remainingProviders)
		slice := s.providerTimeout
		if fairShare < slice {
			slice = fairShare
		}
		if remaining < slice {
			slice = remaining
		}

		pCtx, pCancel := context.WithDeadlineCause(ctx, time.Now().Add(slice), errProviderTimeout)
		start := time.Now()
		resp, err := provider.Search(pCtx, req)
		elapsed := time.Since(start)
		pCtxCause := context.Cause(pCtx)
		pCancel()

		// Always check caller cancellation/deadline before accepting either outcome.
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}

		if err == nil && errors.Is(pCtxCause, errProviderTimeout) {
			err = &ProviderError{
				Provider:  provider.Name(),
				Reason:    "timeout",
				Retryable: true,
			}
		}

		if err == nil {
			if resp == nil {
				allCooldown = false
				anyRetryable = true
				attempts = append(attempts, AttemptSummary{
					Provider: provider.Name(),
					Outcome:  "empty_response_object",
					Elapsed:  elapsed,
				})
				if firstFailureReason == "" {
					firstFailureReason = provider.Name() + ":empty_response_object"
				}
				s.logger.Warn("web_search provider returned nil response",
					"provider", provider.Name(),
					"outcome", "empty_response_object",
					"elapsed_ms", elapsed.Milliseconds(),
				)
				continue
			}

			if resp.Provider == "" {
				resp.Provider = provider.Name()
			}
			if resp.Query == "" {
				resp.Query = req.Query
			}
			if resp.Coverage == "" {
				resp.Coverage = CoverageWeb
			}
			if resp.Results == nil {
				resp.Results = []SearchResult{}
			}
			if firstFailureReason != "" {
				resp.FallbackReason = firstFailureReason
			}

			attempts = append(attempts, AttemptSummary{
				Provider:    resp.Provider,
				Outcome:     "ok",
				Elapsed:     elapsed,
				ResultCount: len(resp.Results),
			})

			s.logger.Info("web_search completed",
				"provider", resp.Provider,
				"coverage", resp.Coverage,
				"fallback_reason", resp.FallbackReason,
				"result_count", len(resp.Results),
				"elapsed_ms", elapsed.Milliseconds(),
				"total_elapsed_ms", time.Since(invocationStart).Milliseconds(),
				"attempts", len(attempts),
			)
			return resp, nil
		}

		outcome, statusCode, retryable, isCooldown := classifyProviderFailure(err)
		if !isCooldown {
			allCooldown = false
		}
		if retryable {
			anyRetryable = true
		}
		if firstFailureReason == "" {
			firstFailureReason = fmt.Sprintf("%s:%s", provider.Name(), outcome)
		}

		attempts = append(attempts, AttemptSummary{
			Provider:   provider.Name(),
			Outcome:    outcome,
			StatusCode: statusCode,
			Elapsed:    elapsed,
			Cooldown:   isCooldown,
		})

		s.logger.Warn("web_search provider attempt failed",
			"provider", provider.Name(),
			"outcome", outcome,
			"status_code", statusCode,
			"retryable", retryable,
			"cooldown", isCooldown,
			"elapsed_ms", elapsed.Milliseconds(),
		)
	}

	retryable := anyRetryable
	if len(attempts) > 0 && allCooldown {
		retryable = false
	}

	return nil, &AggregateError{
		Message:   "all web search providers failed",
		Attempts:  attempts,
		Retryable: retryable,
	}
}

func classifyProviderFailure(err error) (outcome string, statusCode int, retryable bool, isCooldown bool) {
	var pErr *ProviderError
	if errors.As(err, &pErr) {
		return pErr.Reason, pErr.StatusCode, pErr.Retryable, pErr.Cooldown
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "timeout", 0, true, false
	}
	return "provider_error", 0, true, false
}
