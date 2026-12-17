package websearch

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"bob/internal/config"
)

const (
	// maxAdapterResponseBytes caps upstream HTTP response bodies for fallback providers.
	maxAdapterResponseBytes = 2 << 20 // 2 MiB
	// maxProviderContentRunes caps normalized snippet text per result.
	maxProviderContentRunes = 4000
)

func readBoundedResponseBody(r io.Reader, maxBytes int64) ([]byte, bool, error) {
	data, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return nil, false, err
	}
	if int64(len(data)) > maxBytes {
		return data[:maxBytes], true, nil
	}
	return data, false, nil
}

func isValidHTTPURL(raw string) bool {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return false
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return false
	}
	return u.Host != ""
}

func collapseWhitespace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func normalizeResultLimit(limit int) int {
	if limit <= 0 {
		return DefaultMaxResults
	}
	if limit > MaxAllowedResults {
		return MaxAllowedResults
	}
	return limit
}

func truncateRunes(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	if utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	runes := []rune(s)
	cut := maxRunes
	for i := maxRunes; i > maxRunes/2; i-- {
		if unicode.IsSpace(runes[i-1]) {
			cut = i - 1
			break
		}
	}
	return strings.TrimSpace(string(runes[:cut]))
}

func joinBoundedSnippets(parts []string, maxRunes int) string {
	if len(parts) == 0 || maxRunes <= 0 {
		return ""
	}
	cleaned := make([]string, 0, len(parts))
	for _, p := range parts {
		if c := collapseWhitespace(p); c != "" {
			cleaned = append(cleaned, c)
		}
	}
	if len(cleaned) == 0 {
		return ""
	}
	return truncateRunes(strings.Join(cleaned, "\n"), maxRunes)
}

func resolveEndpointURL(baseURL string, computePath func(trimmedEscaped string) string) (string, error) {
	u, err := url.Parse(strings.TrimSpace(baseURL))
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", errors.New("invalid endpoint URL")
	}
	trimmedEscaped := strings.TrimSuffix(u.EscapedPath(), "/")
	escapedPath := computePath(trimmedEscaped)
	decodedPath, err := url.PathUnescape(escapedPath)
	if err != nil {
		return "", err
	}
	u.Path = decodedPath
	u.RawPath = escapedPath
	return u.String(), nil
}

func parseRetryAfterHeader(headerVal string, now time.Time) (time.Duration, bool) {
	trimmed := strings.TrimSpace(headerVal)
	if trimmed == "" {
		return 0, false
	}

	if secs, err := strconv.ParseInt(trimmed, 10, 64); err == nil {
		if secs < 0 || secs > math.MaxInt64/int64(time.Second) {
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

func isCallerContextDone(ctx context.Context) bool {
	return ctx.Err() != nil && !errors.Is(context.Cause(ctx), errProviderTimeout)
}

func classifyHTTPTransportError(provider string, ctx context.Context, err error) error {
	if isCallerContextDone(ctx) {
		return ctx.Err()
	}
	if errors.Is(context.Cause(ctx), errProviderTimeout) || errors.Is(err, context.DeadlineExceeded) {
		return &ProviderError{
			Provider:  provider,
			Reason:    "timeout",
			Retryable: true,
		}
	}
	return &ProviderError{
		Provider:  provider,
		Reason:    "transport_error",
		Retryable: true,
	}
}

type keyedCooldownClient struct {
	provider          string
	apiKey            string
	userAgent         string
	httpClient        *http.Client
	cooldown          *CooldownTracker
	quotaCooldown     time.Duration
	rateLimitCooldown time.Duration
	rateLimitJitter   time.Duration
	probeFailureDelay time.Duration
	now               func() time.Time
	logger            *slog.Logger
}

type keyedCooldownConfig struct {
	Provider          string
	APIKey            string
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

func sameRedirectOrigin(orig, target *url.URL) bool {
	if orig == nil || target == nil {
		return false
	}
	if !strings.EqualFold(orig.Scheme, target.Scheme) {
		return false
	}
	return strings.EqualFold(effectiveOriginHostPort(orig), effectiveOriginHostPort(target))
}

func effectiveOriginHostPort(u *url.URL) string {
	host := strings.ToLower(u.Hostname())
	port := u.Port()
	if port == "" {
		switch strings.ToLower(u.Scheme) {
		case "https":
			port = "443"
		case "http":
			port = "80"
		}
	}
	if port == "" {
		return host
	}
	return host + ":" + port
}

func newRestrictedRedirectClient(base *http.Client) *http.Client {
	var cloned http.Client
	if base != nil {
		cloned = *base
	} else {
		cloned.Timeout = DefaultProviderTimeout
	}
	prevCheck := cloned.CheckRedirect
	cloned.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) > 0 {
			orig := via[0].URL
			if !sameRedirectOrigin(orig, req.URL) || (strings.EqualFold(orig.Scheme, "https") && !strings.EqualFold(req.URL.Scheme, "https")) {
				return errors.New("websearch: cross-origin or insecure redirect blocked")
			}
		}
		if prevCheck != nil {
			return prevCheck(req, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	return &cloned
}

func newKeyedCooldownClient(cfg keyedCooldownConfig) *keyedCooldownClient {
	userAgent := strings.TrimSpace(cfg.UserAgent)
	if userAgent == "" {
		userAgent = config.DefaultUserAgent
	}
	httpClient := newRestrictedRedirectClient(cfg.HTTPClient)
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
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}

	return &keyedCooldownClient{
		provider:          cfg.Provider,
		apiKey:            strings.TrimSpace(cfg.APIKey),
		userAgent:         userAgent,
		httpClient:        httpClient,
		cooldown:          NewCooldownTracker(nowFn, cfg.Jitter),
		quotaCooldown:     quotaCooldown,
		rateLimitCooldown: rateLimitCooldown,
		rateLimitJitter:   rateLimitJitter,
		probeFailureDelay: probeFailureDelay,
		now:               nowFn,
		logger:            logger,
	}
}

func (c *keyedCooldownClient) doJSONSearch(
	ctx context.Context,
	endpointURL string,
	payload []byte,
	parse func(body []byte) (*SearchResponse, error),
) (*SearchResponse, error) {
	if c.apiKey == "" {
		return nil, &ProviderError{
			Provider:  c.provider,
			Reason:    "not_configured",
			Retryable: false,
		}
	}

	decision := c.cooldown.Acquire()
	if !decision.Allowed {
		reason := decision.SkipReason
		if reason == "" {
			reason = "cooldown_active"
		}
		return nil, &ProviderError{
			Provider:  c.provider,
			Reason:    "cooldown_" + reason,
			Retryable: false,
			Cooldown:  true,
		}
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpointURL, bytes.NewReader(payload))
	if err != nil {
		c.cooldown.CompleteCancel(decision)
		return nil, &ProviderError{
			Provider:  c.provider,
			Reason:    "request_build_error",
			Retryable: false,
		}
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "application/json")
	httpReq.Header.Set("x-api-key", c.apiKey)
	httpReq.Header.Set("User-Agent", c.userAgent)

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		if isCallerContextDone(ctx) {
			c.cooldown.CompleteCancel(decision)
			return nil, ctx.Err()
		}
		tErr := classifyHTTPTransportError(c.provider, ctx, err)
		var pErr *ProviderError
		if decision.IsProbe && errors.As(tErr, &pErr) {
			c.extendProbeCooldown(decision, pErr.Reason, 0)
		}
		return nil, tErr
	}

	if resp.StatusCode != http.StatusOK {
		return nil, c.handleHTTPError(decision, resp)
	}

	body, oversized, readErr := readBoundedResponseBody(resp.Body, maxAdapterResponseBytes)
	_ = resp.Body.Close()
	if readErr != nil {
		if isCallerContextDone(ctx) {
			c.cooldown.CompleteCancel(decision)
			return nil, ctx.Err()
		}
		tErr := classifyHTTPTransportError(c.provider, ctx, readErr)
		var pErr *ProviderError
		if decision.IsProbe && errors.As(tErr, &pErr) {
			c.extendProbeCooldown(decision, pErr.Reason, 0)
		}
		return nil, tErr
	}
	if oversized {
		if decision.IsProbe {
			c.extendProbeCooldown(decision, "response_too_large", resp.StatusCode)
		}
		return nil, &ProviderError{
			Provider:   c.provider,
			Reason:     "response_too_large",
			StatusCode: resp.StatusCode,
			Retryable:  true,
		}
	}

	parsed, err := parse(body)
	if err != nil {
		if decision.IsProbe {
			c.extendProbeCooldown(decision, "invalid_response", resp.StatusCode)
		}
		return nil, &ProviderError{
			Provider:   c.provider,
			Reason:     "invalid_response",
			StatusCode: resp.StatusCode,
			Retryable:  true,
		}
	}

	if c.cooldown.CompleteSuccess(decision) {
		c.logger.Info("web_search recovery probe succeeded; cooldown cleared",
			"provider", c.provider,
			"result_count", len(parsed.Results),
		)
	}
	return parsed, nil
}

func (c *keyedCooldownClient) handleHTTPError(decision CooldownDecision, resp *http.Response) error {
	switch {
	case resp.StatusCode == http.StatusPaymentRequired:
		// Close immediately without draining potentially stalled error bodies before falling back.
		_ = resp.Body.Close()
		until, changed := c.cooldown.RecordCooldown(decision, c.quotaCooldown, 0, 0, "quota_exceeded")
		if changed {
			c.logger.Warn("web_search provider cooldown activated",
				"provider", c.provider,
				"reason", "quota_exceeded",
				"status_code", resp.StatusCode,
				"probe", decision.IsProbe,
				"cooldown_until", until.UTC().Format(time.RFC3339),
			)
		}
		return &ProviderError{
			Provider:   c.provider,
			Reason:     "quota_exceeded",
			StatusCode: resp.StatusCode,
			Retryable:  false,
		}
	case resp.StatusCode == http.StatusTooManyRequests:
		retryAfter, hasRetryAfter := parseRetryAfterHeader(resp.Header.Get("Retry-After"), c.now())
		_ = resp.Body.Close()
		var floor time.Duration
		if hasRetryAfter {
			floor = retryAfter
		}
		until, changed := c.cooldown.RecordCooldown(decision, c.rateLimitCooldown, c.rateLimitJitter, floor, "rate_limited")
		if changed {
			c.logger.Warn("web_search provider cooldown activated",
				"provider", c.provider,
				"reason", "rate_limited",
				"status_code", resp.StatusCode,
				"has_retry_after", hasRetryAfter,
				"retry_after_ms", retryAfter.Milliseconds(),
				"probe", decision.IsProbe,
				"cooldown_until", until.UTC().Format(time.RFC3339),
			)
		}
		return &ProviderError{
			Provider:   c.provider,
			Reason:     "rate_limited",
			StatusCode: resp.StatusCode,
			Retryable:  true,
		}
	case resp.StatusCode >= 500:
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
		if decision.IsProbe {
			c.extendProbeCooldown(decision, "http_5xx", resp.StatusCode)
		}
		return &ProviderError{
			Provider:   c.provider,
			Reason:     "http_5xx",
			StatusCode: resp.StatusCode,
			Retryable:  true,
		}
	default:
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
		if decision.IsProbe {
			c.extendProbeCooldown(decision, "http_4xx", resp.StatusCode)
		}
		return &ProviderError{
			Provider:   c.provider,
			Reason:     "http_4xx",
			StatusCode: resp.StatusCode,
			Retryable:  false,
		}
	}
}

func (c *keyedCooldownClient) extendProbeCooldown(decision CooldownDecision, reason string, statusCode int) {
	until, changed := c.cooldown.RecordCooldown(decision, c.probeFailureDelay, 0, 0, "probe_"+reason)
	if changed {
		c.logger.Warn("web_search recovery probe failed; cooldown extended",
			"provider", c.provider,
			"reason", reason,
			"status_code", statusCode,
			"cooldown_until", until.UTC().Format(time.RFC3339),
		)
	}
}

// requestPacer serializes anonymous requests and enforces a minimum interval between
// consecutive requests while respecting caller/provider context cancellation.
type requestPacer struct {
	sem         chan struct{}
	minInterval time.Duration
	lastDone    time.Time
	now         func() time.Time
	wait        func(ctx context.Context, d time.Duration) error
}

func newRequestPacer(minInterval time.Duration, now func() time.Time, wait func(ctx context.Context, d time.Duration) error) *requestPacer {
	if now == nil {
		now = time.Now
	}
	if wait == nil {
		wait = func(ctx context.Context, d time.Duration) error {
			if d <= 0 {
				return nil
			}
			timer := time.NewTimer(d)
			defer timer.Stop()
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-timer.C:
				return nil
			}
		}
	}
	return &requestPacer{
		sem:         make(chan struct{}, 1),
		minInterval: minInterval,
		now:         now,
		wait:        wait,
	}
}

func (p *requestPacer) Acquire(ctx context.Context) (func(), error) {
	select {
	case p.sem <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	if p.minInterval > 0 && !p.lastDone.IsZero() {
		elapsed := p.now().Sub(p.lastDone)
		if elapsed < p.minInterval {
			if err := p.wait(ctx, p.minInterval-elapsed); err != nil {
				<-p.sem
				return nil, err
			}
		}
	}

	return func() {
		p.lastDone = p.now()
		<-p.sem
	}, nil
}
