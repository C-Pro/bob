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

// DefaultExaBaseURL is the default Exa Search API base URL.
const DefaultExaBaseURL = "https://api.exa.ai"

// ExaConfig configures the Exa SearchProvider adapter and its cooldown policy.
type ExaConfig struct {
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

// ExaProvider executes web searches against the Exa Search API (/search).
type ExaProvider struct {
	baseURL string
	client  *keyedCooldownClient
}

// NewExaProvider creates a new Exa SearchProvider adapter.
func NewExaProvider(cfg ExaConfig) *ExaProvider {
	baseURL := strings.TrimSuffix(strings.TrimSpace(cfg.BaseURL), "/")
	if baseURL == "" {
		baseURL = DefaultExaBaseURL
	}
	return &ExaProvider{
		baseURL: baseURL,
		client: newKeyedCooldownClient(keyedCooldownConfig{
			Provider:          ProviderExa,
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
func (p *ExaProvider) Name() string {
	return ProviderExa
}

type exaSearchRequest struct {
	Query      string             `json:"query"`
	Type       string             `json:"type"`
	NumResults int                `json:"numResults"`
	Contents   exaContentsRequest `json:"contents"`
}

type exaContentsRequest struct {
	Highlights bool `json:"highlights"`
}

type exaAPIResponse struct {
	Results []struct {
		Title      string   `json:"title"`
		URL        string   `json:"url"`
		ID         string   `json:"id"`
		Score      float64  `json:"score"`
		Highlights []string `json:"highlights"`
		Text       string   `json:"text"`
		Summary    string   `json:"summary"`
	} `json:"results"`
}

// Search executes a single Exa search attempt, honoring active cooldowns and
// managing single-flight recovery probe transitions.
func (p *ExaProvider) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	if p.client.apiKey == "" {
		return nil, &ProviderError{
			Provider:  ProviderExa,
			Reason:    "not_configured",
			Retryable: false,
		}
	}

	endpointURL, err := resolveEndpointURL(p.baseURL, func(trimmedEscaped string) string {
		if strings.HasSuffix(trimmedEscaped, "/search") {
			return trimmedEscaped
		}
		return trimmedEscaped + "/search"
	})
	if err != nil {
		return nil, &ProviderError{
			Provider:  ProviderExa,
			Reason:    "invalid_endpoint",
			Retryable: false,
		}
	}

	limit := normalizeResultLimit(req.MaxResults)
	payload, err := json.Marshal(exaSearchRequest{
		Query:      req.Query,
		Type:       "auto",
		NumResults: limit,
		Contents:   exaContentsRequest{Highlights: true},
	})
	if err != nil {
		return nil, &ProviderError{
			Provider:  ProviderExa,
			Reason:    "request_build_error",
			Retryable: false,
		}
	}

	return p.client.doJSONSearch(ctx, endpointURL, payload, func(body []byte) (*SearchResponse, error) {
		var apiResp exaAPIResponse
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
			if targetURL == "" {
				targetURL = strings.TrimSpace(item.ID)
			}
			if !isValidHTTPURL(targetURL) {
				continue
			}
			if _, dup := seen[targetURL]; dup {
				continue
			}
			seen[targetURL] = struct{}{}

			content := joinBoundedSnippets(item.Highlights, maxProviderContentRunes)
			if content == "" {
				content = truncateRunes(collapseWhitespace(item.Summary), maxProviderContentRunes)
			}
			if content == "" {
				content = truncateRunes(collapseWhitespace(item.Text), maxProviderContentRunes)
			}

			results = append(results, SearchResult{
				Title:   collapseWhitespace(item.Title),
				URL:     targetURL,
				Content: content,
				Score:   item.Score,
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
			Provider: ProviderExa,
			Coverage: CoverageWeb,
		}, nil
	})
}
