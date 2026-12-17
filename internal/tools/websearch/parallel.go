package websearch

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"time"
)

const (
	// DefaultParallelBaseURL is the default Parallel Search API base URL.
	DefaultParallelBaseURL = "https://api.parallel.ai"

	parallelMaxQueryRunes     = 200
	parallelMaxObjectiveRunes = 5000
)

// ParallelConfig configures the Parallel SearchProvider adapter and its cooldown policy.
type ParallelConfig struct {
	APIKey            string
	BaseURL           string
	UserAgent         string
	HTTPClient        *http.Client
	QuotaCooldown     time.Duration
	RateLimitCooldown time.Duration
	RateLimitJitter   time.Duration
	ProbeFailureDelay time.Duration
	Now               func() time.Time
	Jitter            func(max time.Duration) time.Duration
	Logger            *slog.Logger
}

// ParallelProvider executes web searches against the Parallel Search API (/v1/search).
type ParallelProvider struct {
	baseURL string
	client  *keyedCooldownClient
}

// NewParallelProvider creates a new Parallel SearchProvider adapter.
func NewParallelProvider(cfg ParallelConfig) *ParallelProvider {
	baseURL := strings.TrimSuffix(strings.TrimSpace(cfg.BaseURL), "/")
	if baseURL == "" {
		baseURL = DefaultParallelBaseURL
	}
	return &ParallelProvider{
		baseURL: baseURL,
		client: newKeyedCooldownClient(keyedCooldownConfig{
			Provider:          ProviderParallel,
			APIKey:            cfg.APIKey,
			UserAgent:         cfg.UserAgent,
			HTTPClient:        cfg.HTTPClient,
			QuotaCooldown:     cfg.QuotaCooldown,
			RateLimitCooldown: cfg.RateLimitCooldown,
			RateLimitJitter:   cfg.RateLimitJitter,
			ProbeFailureDelay: cfg.ProbeFailureDelay,
			Now:               cfg.Now,
			Jitter:            cfg.Jitter,
			Logger:            cfg.Logger,
		}),
	}
}

// Name returns the canonical provider name.
func (p *ParallelProvider) Name() string {
	return ProviderParallel
}

type parallelAdvancedSettings struct {
	MaxResults int `json:"max_results,omitempty"`
}

type parallelSearchRequest struct {
	Objective        string                    `json:"objective,omitempty"`
	SearchQueries    []string                  `json:"search_queries"`
	Mode             string                    `json:"mode,omitempty"`
	AdvancedSettings *parallelAdvancedSettings `json:"advanced_settings,omitempty"`
}

type parallelAPIResponse struct {
	SearchID string `json:"search_id"`
	Results  []struct {
		Title       string   `json:"title"`
		URL         string   `json:"url"`
		PublishDate string   `json:"publish_date"`
		Excerpts    []string `json:"excerpts"`
	} `json:"results"`
}

// Search executes a single Parallel search attempt, honoring active cooldowns and
// managing single-flight recovery probe transitions.
func (p *ParallelProvider) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	if p.client.apiKey == "" {
		return nil, &ProviderError{
			Provider:  ProviderParallel,
			Reason:    "not_configured",
			Retryable: false,
		}
	}

	endpointURL, err := resolveEndpointURL(p.baseURL, func(trimmedEscaped string) string {
		switch {
		case strings.HasSuffix(trimmedEscaped, "/v1/search"):
			return trimmedEscaped
		case strings.HasSuffix(trimmedEscaped, "/v1"):
			return trimmedEscaped + "/search"
		default:
			return trimmedEscaped + "/v1/search"
		}
	})
	if err != nil {
		return nil, &ProviderError{
			Provider:  ProviderParallel,
			Reason:    "invalid_endpoint",
			Retryable: false,
		}
	}

	mode := "fast"
	if strings.EqualFold(strings.TrimSpace(req.SearchDepth), "advanced") {
		mode = "advanced"
	}

	limit := normalizeResultLimit(req.MaxResults)
	searchQuery := truncateRunes(req.Query, parallelMaxQueryRunes)
	if searchQuery == "" {
		searchQuery = req.Query
	}

	payload, err := json.Marshal(parallelSearchRequest{
		Objective:     truncateRunes(req.Query, parallelMaxObjectiveRunes),
		SearchQueries: []string{searchQuery},
		Mode:          mode,
		AdvancedSettings: &parallelAdvancedSettings{
			MaxResults: limit,
		},
	})
	if err != nil {
		return nil, &ProviderError{
			Provider:  ProviderParallel,
			Reason:    "request_build_error",
			Retryable: false,
		}
	}

	return p.client.doJSONSearch(ctx, endpointURL, payload, func(body []byte) (*SearchResponse, error) {
		var apiResp parallelAPIResponse
		if err := json.Unmarshal(body, &apiResp); err != nil {
			return nil, err
		}
		if apiResp.Results == nil {
			return nil, errors.New("missing results array")
		}

		results := make([]SearchResult, 0, limit)
		seen := make(map[string]struct{}, limit)
		for _, item := range apiResp.Results {
			targetURL := strings.TrimSpace(item.URL)
			if !isValidHTTPURL(targetURL) {
				continue
			}
			if _, dup := seen[targetURL]; dup {
				continue
			}
			seen[targetURL] = struct{}{}

			results = append(results, SearchResult{
				Title:   collapseWhitespace(item.Title),
				URL:     targetURL,
				Content: joinBoundedSnippets(item.Excerpts, maxProviderContentRunes),
			})
			if len(results) >= limit {
				break
			}
		}
		if len(apiResp.Results) > 0 && len(results) == 0 {
			return nil, errors.New("results contained no valid URLs")
		}

		return &SearchResponse{
			Query:    req.Query,
			Results:  results,
			Provider: ProviderParallel,
			Coverage: CoverageWeb,
		}, nil
	})
}
