package websearch

import (
	"context"
	"errors"
	"io"
	"net/url"
	"strings"
	"time"
)

const (
	// maxAdapterResponseBytes caps upstream HTTP response bodies for fallback providers.
	maxAdapterResponseBytes = 2 << 20 // 2 MiB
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
