package webfetch

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf8"

	"bob/internal/config"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFetchSuccess(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "GET", r.Method)
		assert.Equal(t, config.DefaultUserAgent, r.Header.Get("User-Agent"))

		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte("<html><head><title>Test Page</title></head><body><p>Hello world!</p></body></html>"))
	}))
	defer ts.Close()

	res, err := Fetch(context.Background(), ts.URL, ts.Client())
	require.NoError(t, err)
	require.NotNil(t, res)
	assert.Equal(t, ts.URL, res.URL)
	assert.Equal(t, http.StatusOK, res.StatusCode)
	assert.Equal(t, "text/html", res.ContentType)
	assert.True(t, IsHTML(res.ContentType))
	assert.False(t, res.Truncated)
	assert.Contains(t, string(res.RawBody), "Hello world!")
}

func TestFetchTruncationAt16KB(t *testing.T) {
	largeData := strings.Repeat("A", 20*1024) // 20KB

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		_, _ = w.Write([]byte(largeData))
	}))
	defer ts.Close()

	res, err := Fetch(context.Background(), ts.URL, ts.Client())
	require.NoError(t, err)
	require.NotNil(t, res)
	assert.Equal(t, "text/plain", res.ContentType)
	assert.True(t, res.Truncated)
	assert.Equal(t, MaxContentSize, len(res.RawBody))

	truncatedText := TruncateText(string(res.RawBody), res.Truncated)
	assert.Contains(t, truncatedText, TruncationNotice)
}

func TestFetchHTMLAllowsLargeNavShellBeforeReadability(t *testing.T) {
	navShell := `<nav>` + strings.Repeat(`<a href="/wiki/Item">Navigation Link Item</a> `, 700) + `</nav>`
	require.Greater(t, len(navShell), MaxContentSize)
	htmlDoc := `<!DOCTYPE html><html><head><title>Large Nav Article</title></head><body>` +
		navShell +
		`<main><article><h1>Main Heading</h1><p>Real Wikipedia article body paragraph with authoritative answer details that exceeded the 16KB raw header boundary. Adding extra explanatory sentences here so readability extraction surpasses the minimum text length threshold reliably and cleanly.</p></article></main></body></html>`

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte(htmlDoc))
	}))
	defer ts.Close()

	res, err := Fetch(context.Background(), ts.URL, ts.Client())
	require.NoError(t, err)
	assert.False(t, res.Truncated)
	assert.Greater(t, len(res.RawBody), MaxContentSize)

	parsed, err := ParseReadability(res.RawBody, res.URL)
	require.NoError(t, err)
	assert.Contains(t, parsed.TextContent, "Real Wikipedia article body paragraph with authoritative answer details")
	assert.LessOrEqual(t, len(TruncateText(parsed.TextContent, false)), MaxContentSize)
}

func TestTruncateText_Strict16KBAndUTF8Boundary(t *testing.T) {
	// Place a 4-byte emoji (🚀) across the byte cutoff MaxContentSize-len(TruncationNotice).
	prefixBytes := MaxContentSize - len(TruncationNotice) - 2
	text := strings.Repeat("a", prefixBytes) + "🚀" + strings.Repeat("b", 1024)
	truncated := TruncateText(text, false)
	assert.LessOrEqual(t, len(truncated), MaxContentSize)
	assert.True(t, utf8.ValidString(truncated), "TruncateText must not split multi-byte UTF-8 runes")
	assert.Contains(t, truncated, TruncationNotice)
}

func TestTypeDetectors(t *testing.T) {
	assert.True(t, IsHTML("text/html"))
	assert.True(t, IsHTML("application/xhtml+xml"))
	assert.False(t, IsHTML("text/plain"))
	assert.False(t, IsHTML("application/json"))

	assert.True(t, IsBinary("application/pdf"))
	assert.True(t, IsBinary("image/png"))
	assert.True(t, IsBinary("video/mp4"))
	assert.True(t, IsBinary("application/octet-stream"))
	assert.False(t, IsBinary("text/plain"))
	assert.False(t, IsBinary("text/html"))
	assert.False(t, IsBinary("application/json"))
}

func TestFetchValidation(t *testing.T) {
	_, err := Fetch(context.Background(), "", nil)
	assert.ErrorContains(t, err, "url cannot be empty")

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = Fetch(ctx, "http://127.0.0.1:9999", nil)
	assert.Error(t, err)

	var fetchErr *FetchError
	require.True(t, errors.As(err, &fetchErr))
}

func TestFetchError(t *testing.T) {
	err429 := &FetchError{StatusCode: 429}
	assert.Equal(t, "fetch HTTP 429: <nil>", err429.Error())
	assert.True(t, err429.IsRetryable())

	err503 := &FetchError{StatusCode: 503}
	assert.True(t, err503.IsRetryable())

	err404 := &FetchError{StatusCode: 404}
	assert.False(t, err404.IsRetryable())

	underlying := errors.New("underlying network failure")
	errWrap := &FetchError{Err: underlying}
	assert.Equal(t, underlying, errWrap.Unwrap())
	assert.Equal(t, "fetch error: underlying network failure", errWrap.Error())
}

func TestFetchHTTPStatusErrors(t *testing.T) {
	tests := []struct {
		name        string
		statusCode  int
		isRetryable bool
	}{
		{name: "TooManyRequests 429", statusCode: http.StatusTooManyRequests, isRetryable: true},
		{name: "ServiceUnavailable 503", statusCode: http.StatusServiceUnavailable, isRetryable: true},
		{name: "InternalServerError 500", statusCode: http.StatusInternalServerError, isRetryable: true},
		{name: "NotFound 404", statusCode: http.StatusNotFound, isRetryable: false},
		{name: "Forbidden 403", statusCode: http.StatusForbidden, isRetryable: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				http.Error(w, "server message", tc.statusCode)
			}))
			defer ts.Close()

			res, err := Fetch(context.Background(), ts.URL, ts.Client())
			assert.Nil(t, res)
			require.Error(t, err)

			var fetchErr *FetchError
			require.True(t, errors.As(err, &fetchErr))
			assert.Equal(t, tc.statusCode, fetchErr.StatusCode)
			assert.Equal(t, tc.isRetryable, fetchErr.IsRetryable())
		})
	}
}
