package tavily

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"bob/internal/config"
)

const (
	// StatusPlanLimitExceeded is returned by Tavily when the plan usage limit is exceeded.
	StatusPlanLimitExceeded = 432
	// StatusPayGoLimitExceeded is returned by Tavily when the pay-as-you-go usage limit is exceeded.
	StatusPayGoLimitExceeded = 433

	maxResponseBodyBytes = 4 << 20  // 4 MiB cap on successful JSON responses
	maxErrorBodyBytes    = 64 << 10 // 64 KiB cap on error response bodies
)

// Client is a lightweight HTTP client for the Tavily Search API.
type Client struct {
	apiKey     string
	baseURL    string
	httpClient *http.Client
	maxRetries int
	baseDelay  time.Duration
	now        func() time.Time
}

// NewClient creates a new Tavily API client.
func NewClient(apiKey, baseURL string, httpClient *http.Client) *Client {
	if baseURL == "" {
		baseURL = "https://api.tavily.com"
	}
	baseURL = strings.TrimSuffix(baseURL, "/")

	if httpClient == nil {
		httpClient = &http.Client{Timeout: 15 * time.Second}
	}

	return &Client{
		apiKey:     apiKey,
		baseURL:    baseURL,
		httpClient: httpClient,
		maxRetries: 3,
		baseDelay:  10 * time.Millisecond,
		now:        time.Now,
	}
}

func (c *Client) currentTime() time.Time {
	if c.now != nil {
		return c.now()
	}
	return time.Now()
}

// APIError represents an HTTP error response from the Tavily API.
type APIError struct {
	StatusCode    int
	Message       string
	RetryAfter    time.Duration
	HasRetryAfter bool
}

func (e *APIError) Error() string {
	return fmt.Sprintf("tavily API returned status %d: %s", e.StatusCode, e.Message)
}

// IsRetryable reports whether this API status code is temporary and eligible for retry.
func (e *APIError) IsRetryable() bool {
	return isRetryableStatus(e.StatusCode)
}

// IsQuotaExceeded reports whether the API error indicates plan or pay-as-you-go quota exhaustion (432/433).
func (e *APIError) IsQuotaExceeded() bool {
	return e.StatusCode == StatusPlanLimitExceeded || e.StatusCode == StatusPayGoLimitExceeded
}

// isRetryableStatus checks if an HTTP response status code indicates a temporary failure.
func isRetryableStatus(statusCode int) bool {
	return statusCode == http.StatusTooManyRequests || statusCode >= 500
}

// parseRetryAfter parses an HTTP Retry-After header value (delta-seconds or HTTP-date) relative to now.
// Returns (duration, true) when valid, distinguishing a valid 0s value from an absent/invalid header.
func parseRetryAfter(headerVal string, now time.Time) (time.Duration, bool) {
	trimmed := strings.TrimSpace(headerVal)
	if trimmed == "" {
		return 0, false
	}

	if secs, err := strconv.ParseInt(trimmed, 10, 64); err == nil {
		if secs < 0 {
			return 0, false
		}
		if secs > math.MaxInt64/int64(time.Second) {
			return 0, false
		}
		return time.Duration(secs) * time.Second, true
	}

	if t, err := http.ParseTime(trimmed); err == nil {
		d := t.Sub(now)
		if d < 0 {
			return 0, true
		}
		return d, true
	}

	return 0, false
}

func readBoundedBody(r io.Reader, maxBytes int64) ([]byte, bool, error) {
	data, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return nil, false, err
	}
	if int64(len(data)) > maxBytes {
		return data[:maxBytes], true, nil
	}
	return data, false, nil
}

// Search executes a web search request against the Tavily API with configured retries.
func (c *Client) Search(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	return c.search(ctx, req, c.maxRetries)
}

// SearchSingleAttempt executes a single web search attempt against the Tavily API without internal retries.
// This is intended for fallback orchestrators that manage their own cooldowns and budgets.
func (c *Client) SearchSingleAttempt(ctx context.Context, req SearchRequest) (*SearchResponse, error) {
	return c.search(ctx, req, 0)
}

func (c *Client) search(ctx context.Context, req SearchRequest, maxRetries int) (*SearchResponse, error) {
	apiKey := req.APIKey
	if apiKey == "" {
		apiKey = c.apiKey
	}
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("tavily API key is required")
	}

	req.Query = strings.TrimSpace(req.Query)
	if req.Query == "" {
		return nil, errors.New("search query cannot be empty")
	}

	// Apply default values
	if req.SearchDepth == "" {
		req.SearchDepth = "basic"
	}
	if req.Topic == "" {
		req.Topic = "general"
	}
	if req.MaxResults <= 0 {
		req.MaxResults = 5
	} else if req.MaxResults > 20 {
		req.MaxResults = 20
	}
	if !req.IncludeAnswer {
		// Include direct answer by default unless explicitly disabled
		req.IncludeAnswer = true
	}

	// Ensure API key is passed in the request body for compatibility
	req.APIKey = apiKey

	bodyBytes, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("failed to encode search request: %w", err)
	}

	searchURL := c.baseURL + "/search"

	var lastErr error
	for attempt := 0; attempt <= maxRetries; attempt++ {
		if attempt > 0 {
			delay := c.baseDelay * (1 << (attempt - 1))
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(delay):
			}
		}

		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, searchURL, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, fmt.Errorf("failed to create http request: %w", err)
		}

		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Authorization", "Bearer "+apiKey)
		httpReq.Header.Set("User-Agent", config.DefaultUserAgent)

		resp, err := c.httpClient.Do(httpReq)
		if err != nil {
			if errors.Is(ctx.Err(), context.Canceled) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return nil, ctx.Err()
			}
			lastErr = err
			continue
		}

		if resp.StatusCode != http.StatusOK {
			retryAfter, hasRetryAfter := parseRetryAfter(resp.Header.Get("Retry-After"), c.currentTime())
			var msg string
			if maxRetries == 0 && (resp.StatusCode == StatusPlanLimitExceeded || resp.StatusCode == StatusPayGoLimitExceeded || resp.StatusCode == http.StatusTooManyRequests) {
				// Avoid waiting on a stalled error body before falling back and activating cooldowns.
				_ = resp.Body.Close()
			} else {
				errBody, _, _ := readBoundedBody(resp.Body, maxErrorBodyBytes)
				_ = resp.Body.Close()
				msg = strings.TrimSpace(string(errBody))
			}

			lastErr = &APIError{
				StatusCode:    resp.StatusCode,
				Message:       msg,
				RetryAfter:    retryAfter,
				HasRetryAfter: hasRetryAfter,
			}
			if !isRetryableStatus(resp.StatusCode) {
				return nil, lastErr
			}
			continue
		}

		respBody, oversized, readErr := readBoundedBody(resp.Body, maxResponseBodyBytes)
		_ = resp.Body.Close()
		if readErr != nil {
			lastErr = fmt.Errorf("failed to read response body: %w", readErr)
			continue
		}
		if oversized {
			return nil, fmt.Errorf("tavily search response exceeded %d bytes limit", maxResponseBodyBytes)
		}

		var searchResp SearchResponse
		if err := json.Unmarshal(respBody, &searchResp); err != nil {
			return nil, fmt.Errorf("failed to decode search response: %w", err)
		}
		if searchResp.Results == nil {
			return nil, errors.New("failed to decode search response: missing results array")
		}
		return &searchResp, nil
	}

	if maxRetries == 0 {
		return nil, lastErr
	}
	return nil, fmt.Errorf("tavily API request failed after %d retries; last error: %w", maxRetries, lastErr)
}

// Extract executes a URL content extraction request against the Tavily API (/extract).
func (c *Client) Extract(ctx context.Context, urls ...string) (*ExtractResponse, error) {
	if strings.TrimSpace(c.apiKey) == "" {
		return nil, errors.New("tavily API key is required")
	}

	var validURLs []string
	for _, u := range urls {
		trimmed := strings.TrimSpace(u)
		if trimmed != "" {
			validURLs = append(validURLs, trimmed)
		}
	}
	if len(validURLs) == 0 {
		return nil, errors.New("urls cannot be empty")
	}

	req := ExtractRequest{
		APIKey: c.apiKey,
		URLs:   validURLs,
	}

	bodyBytes, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("failed to encode extract request: %w", err)
	}

	extractURL := c.baseURL + "/extract"

	var lastErr error
	for attempt := 0; attempt <= c.maxRetries; attempt++ {
		if attempt > 0 {
			delay := c.baseDelay * (1 << (attempt - 1))
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(delay):
			}
		}

		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, extractURL, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, fmt.Errorf("failed to create http request: %w", err)
		}

		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
		httpReq.Header.Set("User-Agent", config.DefaultUserAgent)

		resp, err := c.httpClient.Do(httpReq)
		if err != nil {
			if errors.Is(ctx.Err(), context.Canceled) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return nil, ctx.Err()
			}
			lastErr = err
			continue
		}

		if resp.StatusCode != http.StatusOK {
			retryAfter, hasRetryAfter := parseRetryAfter(resp.Header.Get("Retry-After"), c.currentTime())
			errBody, _, _ := readBoundedBody(resp.Body, maxErrorBodyBytes)
			_ = resp.Body.Close()

			lastErr = &APIError{
				StatusCode:    resp.StatusCode,
				Message:       strings.TrimSpace(string(errBody)),
				RetryAfter:    retryAfter,
				HasRetryAfter: hasRetryAfter,
			}
			if !isRetryableStatus(resp.StatusCode) {
				return nil, lastErr
			}
			continue
		}

		respBody, oversized, readErr := readBoundedBody(resp.Body, maxResponseBodyBytes)
		_ = resp.Body.Close()
		if readErr != nil {
			lastErr = fmt.Errorf("failed to read response body: %w", readErr)
			continue
		}
		if oversized {
			return nil, fmt.Errorf("tavily extract response exceeded %d bytes limit", maxResponseBodyBytes)
		}

		var extractResp ExtractResponse
		if err := json.Unmarshal(respBody, &extractResp); err != nil {
			return nil, fmt.Errorf("failed to decode extract response: %w", err)
		}
		if extractResp.Results == nil && extractResp.FailedResults == nil {
			return nil, errors.New("failed to decode extract response: missing results array")
		}
		return &extractResp, nil
	}

	return nil, fmt.Errorf("tavily API request failed after %d retries; last error: %w", c.maxRetries, lastErr)
}
