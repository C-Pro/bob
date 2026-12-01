package websearch

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	xhtml "golang.org/x/net/html"
)

const (
	// DefaultWikipediaEndpoint is the English Wikipedia MediaWiki Action API endpoint.
	DefaultWikipediaEndpoint = "https://en.wikipedia.org/w/api.php"
	// DefaultWikipediaUserAgent is an informative User-Agent compliant with Wikimedia API guidelines.
	DefaultWikipediaUserAgent = "Bob-Agent/1.0 (https://github.com/c-pro/besedka; web_search fallback)"
	// DefaultWikipediaMinInterval spaces out anonymous requests across concurrent chats.
	DefaultWikipediaMinInterval = 200 * time.Millisecond
)

// WikipediaConfig configures the Wikipedia Action API fallback provider.
type WikipediaConfig struct {
	Endpoint    string
	UserAgent   string
	HTTPClient  *http.Client
	MinInterval time.Duration
	Now         func() time.Time
	Wait        func(ctx context.Context, d time.Duration) error
}

// WikipediaProvider queries the Wikipedia Action API (action=query&list=search).
type WikipediaProvider struct {
	endpoint   string
	userAgent  string
	httpClient *http.Client
	pacer      *requestPacer
}

// NewWikipediaProvider creates a new Wikipedia Action API SearchProvider.
func NewWikipediaProvider(cfg WikipediaConfig) *WikipediaProvider {
	endpoint := strings.TrimSpace(cfg.Endpoint)
	if endpoint == "" {
		endpoint = DefaultWikipediaEndpoint
	}
	userAgent := strings.TrimSpace(cfg.UserAgent)
	if userAgent == "" {
		userAgent = DefaultWikipediaUserAgent
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: DefaultProviderTimeout}
	}
	minInterval := cfg.MinInterval
	if minInterval == 0 {
		minInterval = DefaultWikipediaMinInterval
	} else if minInterval < 0 {
		minInterval = 0
	}

	return &WikipediaProvider{
		endpoint:   endpoint,
		userAgent:  userAgent,
		httpClient: httpClient,
		pacer:      newRequestPacer(minInterval, cfg.Now, cfg.Wait),
	}
}

// Name returns the canonical provider name.
func (p *WikipediaProvider) Name() string {
	return ProviderWikipedia
}

type wikipediaAPIResponse struct {
	Query *struct {
		Search []struct {
			PageID  int64  `json:"pageid"`
			Title   string `json:"title"`
			Snippet string `json:"snippet"`
		} `json:"search"`
	} `json:"query"`
	Error *struct {
		Code string `json:"code"`
	} `json:"error,omitempty"`
}

// Search executes a Wikipedia Action API search query.
func (p *WikipediaProvider) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	release, err := p.pacer.Acquire(ctx)
	if err != nil {
		return nil, classifyHTTPTransportError(ProviderWikipedia, ctx, err)
	}
	defer release()

	u, err := url.Parse(p.endpoint)
	if err != nil {
		return nil, &ProviderError{
			Provider:  ProviderWikipedia,
			Reason:    "invalid_endpoint",
			Retryable: false,
		}
	}

	limit := req.MaxResults
	if limit <= 0 {
		limit = DefaultMaxResults
	} else if limit > MaxAllowedResults {
		limit = MaxAllowedResults
	}

	q := u.Query()
	q.Set("action", "query")
	q.Set("list", "search")
	q.Set("srsearch", req.Query)
	q.Set("srnamespace", "0")
	q.Set("srlimit", strconv.Itoa(limit))
	q.Set("format", "json")
	q.Set("formatversion", "2")
	u.RawQuery = q.Encode()

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, &ProviderError{
			Provider:  ProviderWikipedia,
			Reason:    "request_build_error",
			Retryable: false,
		}
	}
	httpReq.Header.Set("User-Agent", p.userAgent)
	httpReq.Header.Set("Accept", "application/json")

	resp, err := p.httpClient.Do(httpReq)
	if err != nil {
		return nil, classifyHTTPTransportError(ProviderWikipedia, ctx, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		switch {
		case resp.StatusCode == http.StatusTooManyRequests:
			return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "rate_limited", StatusCode: resp.StatusCode, Retryable: true}
		case resp.StatusCode >= 500:
			return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "http_5xx", StatusCode: resp.StatusCode, Retryable: true}
		default:
			return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "http_4xx", StatusCode: resp.StatusCode, Retryable: false}
		}
	}

	body, oversized, err := readBoundedResponseBody(resp.Body, maxAdapterResponseBytes)
	if err != nil {
		return nil, classifyHTTPTransportError(ProviderWikipedia, ctx, err)
	}
	if oversized {
		return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "response_too_large", StatusCode: resp.StatusCode, Retryable: true}
	}

	var apiResp wikipediaAPIResponse
	if err := json.Unmarshal(body, &apiResp); err != nil {
		return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "invalid_response", StatusCode: resp.StatusCode, Retryable: true}
	}
	if apiResp.Error != nil {
		return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "api_error", StatusCode: resp.StatusCode, Retryable: true}
	}
	if apiResp.Query == nil || apiResp.Query.Search == nil {
		return nil, &ProviderError{Provider: ProviderWikipedia, Reason: "invalid_response", StatusCode: resp.StatusCode, Retryable: true}
	}

	results := make([]SearchResult, 0, len(apiResp.Query.Search))
	for _, item := range apiResp.Query.Search {
		if item.PageID <= 0 {
			continue
		}
		results = append(results, SearchResult{
			Title:   collapseWhitespace(item.Title),
			URL:     fmt.Sprintf("https://en.wikipedia.org/?curid=%d", item.PageID),
			Content: stripHTMLSnippet(item.Snippet),
		})
		if len(results) >= limit {
			break
		}
	}

	return &SearchResponse{
		Query:    req.Query,
		Results:  results,
		Provider: ProviderWikipedia,
		Coverage: CoverageWikipediaOnly,
	}, nil
}

func stripHTMLSnippet(snippet string) string {
	if strings.TrimSpace(snippet) == "" {
		return ""
	}
	tokenizer := xhtml.NewTokenizer(strings.NewReader(snippet))
	var sb strings.Builder
	for {
		tt := tokenizer.Next()
		switch tt {
		case xhtml.ErrorToken:
			return collapseWhitespace(sb.String())
		case xhtml.TextToken:
			sb.Write(tokenizer.Text())
		}
	}
}
