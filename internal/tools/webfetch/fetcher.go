package webfetch

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"bob/internal/config"
)

// FetchError represents an error during web fetch.
type FetchError struct {
	StatusCode int
	Err        error
}

func (e *FetchError) Error() string {
	if e.StatusCode > 0 {
		return fmt.Sprintf("fetch HTTP %d: %v", e.StatusCode, e.Err)
	}
	return fmt.Sprintf("fetch error: %v", e.Err)
}

func (e *FetchError) Unwrap() error {
	return e.Err
}

// IsRetryable reports whether the fetch error indicates a temporary failure eligible for retry.
func (e *FetchError) IsRetryable() bool {
	if e.StatusCode == http.StatusTooManyRequests || e.StatusCode >= 500 {
		return true
	}
	if e.Err != nil {
		var netErr net.Error
		if errors.As(e.Err, &netErr) && netErr.Timeout() {
			return true
		}
	}
	return false
}

// MaxContentSize is the maximum size (16 KiB) for returned text.
const MaxContentSize = 16 * 1024

// MaxHTMLFetchSize caps raw HTML reads (2 MiB) so navigation headers do not truncate body content before Readability extraction.
const MaxHTMLFetchSize = 2 * 1024 * 1024

// TruncationNotice is appended when content exceeds MaxContentSize.
const TruncationNotice = "\n\n[Content truncated to 16KB.]"

// FetchResult holds the result of a direct HTTP fetch.
type FetchResult struct {
	URL         string
	StatusCode  int
	ContentType string
	RawBody     []byte
	Truncated   bool
}

// Fetch executes a direct HTTP GET request to the target URL.
// It bounds reads by media type and reads one extra byte to detect truncation.
func Fetch(ctx context.Context, targetURL string, client *http.Client) (*FetchResult, error) {
	targetURL = strings.TrimSpace(targetURL)
	if targetURL == "" {
		return nil, errors.New("url cannot be empty")
	}

	if client == nil {
		client = &http.Client{
			Timeout: 15 * time.Second,
		}
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create http request: %w", err)
	}

	req.Header.Set("User-Agent", config.DefaultUserAgent)
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5")

	resp, err := client.Do(req)
	if err != nil {
		return nil, &FetchError{Err: err}
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	if resp.StatusCode >= 400 {
		return nil, &FetchError{
			StatusCode: resp.StatusCode,
			Err:        fmt.Errorf("upstream returned %s", resp.Status),
		}
	}

	contentType := resp.Header.Get("Content-Type")
	mediaType, _, err := mime.ParseMediaType(contentType)
	if err != nil || mediaType == "" {
		mediaType = "text/plain"
	}

	readLimit := int64(MaxContentSize)
	if IsHTML(mediaType) {
		readLimit = MaxHTMLFetchSize
	}

	limitReader := io.LimitReader(resp.Body, readLimit+1)
	buf, err := io.ReadAll(limitReader)
	if err != nil {
		return nil, &FetchError{StatusCode: resp.StatusCode, Err: fmt.Errorf("failed to read response body: %w", err)}
	}

	truncated := false
	if int64(len(buf)) > readLimit {
		buf = buf[:readLimit]
		truncated = true
	}

	finalURL := targetURL
	if resp.Request != nil && resp.Request.URL != nil {
		finalURL = resp.Request.URL.String()
	}

	return &FetchResult{
		URL:         finalURL,
		StatusCode:  resp.StatusCode,
		ContentType: mediaType,
		RawBody:     buf,
		Truncated:   truncated,
	}, nil
}

// IsHTML checks if the media type represents HTML content.
func IsHTML(mediaType string) bool {
	mt := strings.ToLower(strings.TrimSpace(mediaType))
	return mt == "text/html" || mt == "application/xhtml+xml"
}

// IsBinary checks if the media type is likely a binary file.
func IsBinary(mediaType string) bool {
	mt := strings.ToLower(strings.TrimSpace(mediaType))
	if strings.HasPrefix(mt, "image/") ||
		strings.HasPrefix(mt, "video/") ||
		strings.HasPrefix(mt, "audio/") ||
		mt == "application/pdf" ||
		mt == "application/zip" ||
		mt == "application/gzip" ||
		mt == "application/octet-stream" {
		return true
	}
	return false
}

// TruncateUTF8Bytes truncates text to at most maxBytes bytes without splitting a UTF-8 rune.
func TruncateUTF8Bytes(text string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(text) <= maxBytes {
		return text
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(text[cut]) {
		cut--
	}
	return text[:cut]
}

// TruncateText truncates text so the returned string (including TruncationNotice when truncated)
// fits within MaxContentSize bytes cleanly at a UTF-8 rune boundary.
func TruncateText(text string, wasTruncated bool) string {
	if !wasTruncated && len(text) <= MaxContentSize {
		return text
	}
	budget := MaxContentSize - len(TruncationNotice)
	if budget < 0 {
		budget = 0
	}
	return TruncateUTF8Bytes(text, budget) + TruncationNotice
}
