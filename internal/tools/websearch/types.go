package websearch

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
)

const (
	// ProviderExa is the Exa search provider name.
	ProviderExa = "exa"
	// ProviderTavily is the Tavily search provider name.
	ProviderTavily = "tavily"
	// ProviderParallel is the Parallel search provider name.
	ProviderParallel = "parallel"
	// ProviderSearXNG is the optional self-hosted SearXNG JSON provider name.
	ProviderSearXNG = "searxng"
	// ProviderWikipedia is the Wikipedia Action API fallback provider name.
	ProviderWikipedia = "wikipedia"

	// CoverageWeb indicates broad web search results.
	CoverageWeb = "web"
	// CoverageWikipediaOnly indicates results come exclusively from Wikipedia.
	CoverageWikipediaOnly = "wikipedia_only"

	// DefaultMaxResults is used when MaxResults is omitted or non-positive.
	DefaultMaxResults = 5
	// MaxAllowedResults caps MaxResults across all providers.
	MaxAllowedResults = 20

	// DefaultOverallTimeout bounds the total time spent across the fallback chain.
	DefaultOverallTimeout = 24 * time.Second
	// DefaultProviderTimeout bounds a single provider attempt.
	DefaultProviderTimeout = 8 * time.Second

	// DefaultQuotaCooldown is the suspension duration after Tavily HTTP 432/433.
	DefaultQuotaCooldown = 30 * time.Minute
	// DefaultRateLimitCooldown is the base cooldown after Tavily HTTP 429.
	DefaultRateLimitCooldown = 60 * time.Second
	// DefaultRateLimitJitter is the maximum random jitter added to rate-limit cooldowns.
	DefaultRateLimitJitter = 15 * time.Second
	// DefaultProbeFailureDelay is the suspension extension when a recovery probe fails with a transient error.
	DefaultProbeFailureDelay = 5 * time.Minute
)

var errProviderTimeout = errors.New("provider timeout")

// SearchRequest holds normalized search parameters passed to a SearchProvider.
type SearchRequest struct {
	Query       string
	SearchDepth string
	MaxResults  int
}

// SearchResult represents a single normalized web search result.
type SearchResult struct {
	Title   string  `json:"title"`
	URL     string  `json:"url"`
	Content string  `json:"content"`
	Score   float64 `json:"score,omitempty"`
}

// SearchResponse represents a normalized search response returned by a provider or the Service.
type SearchResponse struct {
	Query          string         `json:"query"`
	Answer         string         `json:"answer,omitempty"`
	Results        []SearchResult `json:"results"`
	Provider       string         `json:"provider"`
	Coverage       string         `json:"coverage"`
	FallbackReason string         `json:"fallback_reason,omitempty"`
}

// SearchProvider executes a web search against a single upstream backend.
type SearchProvider interface {
	Name() string
	Search(ctx context.Context, req SearchRequest) (*SearchResponse, error)
}

// ProviderError represents a sanitized, classified failure from a single search provider.
// It intentionally does not expose raw upstream response bodies in Error() and does not
// implement Unwrap() so callers cannot accidentally classify retryability from nested causes.
type ProviderError struct {
	Provider   string
	Reason     string
	StatusCode int
	Retryable  bool
	Cooldown   bool
}

func (e *ProviderError) Error() string {
	if e.StatusCode > 0 {
		return fmt.Sprintf("%s failed (%s, status %d)", e.Provider, e.Reason, e.StatusCode)
	}
	return fmt.Sprintf("%s failed (%s)", e.Provider, e.Reason)
}

// IsRetryable reports whether this provider error is transient.
func (e *ProviderError) IsRetryable() bool {
	return e.Retryable
}

// AttemptSummary records the sanitized outcome of a single provider attempt.
type AttemptSummary struct {
	Provider    string
	Outcome     string
	StatusCode  int
	Elapsed     time.Duration
	ResultCount int
	Cooldown    bool
}

// AggregateError summarizes a failed fallback chain invocation with an explicit retryability
// classification. It intentionally does not implement Unwrap() so downstream classifiers
// (tools.ClassifyWebSearchError, FSM executor) rely solely on its explicit IsRetryable() decision.
type AggregateError struct {
	Message   string
	Attempts  []AttemptSummary
	Retryable bool
}

func (e *AggregateError) Error() string {
	if e.Message != "" && len(e.Attempts) == 0 {
		return e.Message
	}
	parts := make([]string, 0, len(e.Attempts))
	for _, a := range e.Attempts {
		if a.StatusCode > 0 {
			parts = append(parts, fmt.Sprintf("%s:%s(%d)", a.Provider, a.Outcome, a.StatusCode))
		} else {
			parts = append(parts, fmt.Sprintf("%s:%s", a.Provider, a.Outcome))
		}
	}
	prefix := e.Message
	if prefix == "" {
		prefix = "all web search providers failed"
	}
	if len(parts) == 0 {
		return prefix
	}
	return fmt.Sprintf("%s [%s]", prefix, strings.Join(parts, ", "))
}

// IsRetryable reports whether the aggregate failure is transient and eligible for retry.
func (e *AggregateError) IsRetryable() bool {
	return e.Retryable
}
