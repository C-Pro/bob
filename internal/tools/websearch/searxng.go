package websearch

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"strings"

	"bob/internal/config"
)

// SearXNGConfig configures the optional self-hosted SearXNG JSON provider.
type SearXNGConfig struct {
	BaseURL    string
	UserAgent  string
	HTTPClient *http.Client
}

// SearXNGProvider queries a user-configured SearXNG JSON endpoint.
type SearXNGProvider struct {
	baseURL    string
	userAgent  string
	httpClient *http.Client
}

// NewSearXNGProvider creates a new SearXNG SearchProvider for an explicitly configured URL.
func NewSearXNGProvider(cfg SearXNGConfig) *SearXNGProvider {
	userAgent := strings.TrimSpace(cfg.UserAgent)
	if userAgent == "" {
		userAgent = config.DefaultUserAgent
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: DefaultProviderTimeout}
	}
	return &SearXNGProvider{
		baseURL:    strings.TrimSuffix(strings.TrimSpace(cfg.BaseURL), "/"),
		userAgent:  userAgent,
		httpClient: httpClient,
	}
}

// Name returns the canonical provider name.
func (p *SearXNGProvider) Name() string {
	return ProviderSearXNG
}

type searxngAPIResponse struct {
	Query               string            `json:"query"`
	UnresponsiveEngines []json.RawMessage `json:"unresponsive_engines"`
	Results             []struct {
		Title   string  `json:"title"`
		URL     string  `json:"url"`
		Content string  `json:"content"`
		Score   float64 `json:"score"`
	} `json:"results"`
}

// Search executes a JSON search against the configured SearXNG instance.
func (p *SearXNGProvider) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	if p.baseURL == "" {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "not_configured", Retryable: false}
	}

	u, err := url.Parse(p.baseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "invalid_endpoint", Retryable: false}
	}

	// Preserve any deployment path prefix (including percent-encoded segments) when appending /search.
	escapedPath := strings.TrimSuffix(u.EscapedPath(), "/") + "/search"
	decodedPath, err := url.PathUnescape(escapedPath)
	if err != nil {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "invalid_endpoint", Retryable: false}
	}
	u.Path = decodedPath
	u.RawPath = escapedPath
	q := u.Query()
	q.Set("q", req.Query)
	q.Set("format", "json")
	q.Set("categories", "general")
	q.Set("language", "en")
	u.RawQuery = q.Encode()

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "request_build_error", Retryable: false}
	}
	httpReq.Header.Set("User-Agent", p.userAgent)
	httpReq.Header.Set("Accept", "application/json")

	resp, err := p.httpClient.Do(httpReq)
	if err != nil {
		return nil, classifyHTTPTransportError(ProviderSearXNG, ctx, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		switch {
		case resp.StatusCode == http.StatusForbidden:
			return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "forbidden", StatusCode: resp.StatusCode, Retryable: false}
		case resp.StatusCode == http.StatusTooManyRequests:
			return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "rate_limited", StatusCode: resp.StatusCode, Retryable: true}
		case resp.StatusCode >= 500:
			return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "http_5xx", StatusCode: resp.StatusCode, Retryable: true}
		default:
			return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "http_4xx", StatusCode: resp.StatusCode, Retryable: false}
		}
	}

	body, oversized, err := readBoundedResponseBody(resp.Body, maxAdapterResponseBytes)
	if err != nil {
		return nil, classifyHTTPTransportError(ProviderSearXNG, ctx, err)
	}
	if oversized {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "response_too_large", StatusCode: resp.StatusCode, Retryable: true}
	}

	var apiResp searxngAPIResponse
	if err := json.Unmarshal(body, &apiResp); err != nil {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "invalid_response", StatusCode: resp.StatusCode, Retryable: true}
	}
	if apiResp.Results == nil {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "invalid_response", StatusCode: resp.StatusCode, Retryable: true}
	}

	limit := req.MaxResults
	if limit <= 0 {
		limit = DefaultMaxResults
	} else if limit > MaxAllowedResults {
		limit = MaxAllowedResults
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
			Content: collapseWhitespace(item.Content),
			Score:   item.Score,
		})
		if len(results) >= limit {
			break
		}
	}

	if len(results) == 0 && len(apiResp.UnresponsiveEngines) > 0 {
		return nil, &ProviderError{Provider: ProviderSearXNG, Reason: "upstream_engines_unavailable", StatusCode: resp.StatusCode, Retryable: true}
	}

	query := strings.TrimSpace(apiResp.Query)
	if query == "" {
		query = req.Query
	}

	return &SearchResponse{
		Query:    query,
		Results:  results,
		Provider: ProviderSearXNG,
		Coverage: CoverageWeb,
	}, nil
}
