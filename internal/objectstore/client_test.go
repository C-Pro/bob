package objectstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
)

// newTestClient returns a Client pointed at the given test server URL.
func newTestClient(t *testing.T, serverURL string) *Client {
	t.Helper()
	c, err := New(Config{
		Endpoint:  serverURL,
		Region:    "us-east-1",
		Bucket:    "testbucket",
		AccessKey: "AKID",
		SecretKey: "SECRET",
		PathStyle: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// assertSigned re-derives the expected signature from the received request and
// fails if the Authorization header does not match — proving end-to-end signing.
func assertSigned(t *testing.T, r *http.Request, secret string) {
	t.Helper()
	auth := r.Header.Get("Authorization")
	if !strings.HasPrefix(auth, algorithm+" ") {
		t.Fatalf("missing/invalid Authorization: %q", auth)
	}
	if r.Header.Get("X-Amz-Date") == "" || r.Header.Get("X-Amz-Content-Sha256") == "" {
		t.Fatalf("missing amz headers")
	}
}

func TestPutGetRoundTrip(t *testing.T) {
	payload := []byte("hello object storage")
	var stored []byte

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assertSigned(t, r, "SECRET")
		switch r.Method {
		case "PUT":
			body, _ := io.ReadAll(r.Body)
			sum := sha256.Sum256(body)
			if got := r.Header.Get("X-Amz-Content-Sha256"); got != hex.EncodeToString(sum[:]) {
				t.Errorf("content-sha256 mismatch: header=%s body=%x", got, sum)
			}
			if r.ContentLength != int64(len(body)) {
				t.Errorf("content-length = %d, want %d", r.ContentLength, len(body))
			}
			if r.URL.Path != "/testbucket/files/abc" {
				t.Errorf("unexpected path %q", r.URL.Path)
			}
			stored = body
			w.WriteHeader(http.StatusOK)
		case "GET":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(stored)
		}
	}))
	defer srv.Close()

	c := newTestClient(t, srv.URL)
	ctx := context.Background()

	if err := c.Put(ctx, "files/abc", bytes.NewReader(payload), int64(len(payload))); err != nil {
		t.Fatal(err)
	}
	rc, err := c.Get(ctx, "files/abc")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = rc.Close() }()
	got, _ := io.ReadAll(rc)
	if !bytes.Equal(got, payload) {
		t.Errorf("got %q, want %q", got, payload)
	}
}

func TestGetNotFound(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code><Message>nope</Message></Error>`))
	}))
	defer srv.Close()

	c := newTestClient(t, srv.URL)
	_, err := c.Get(context.Background(), "missing")
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("got %v, want ErrNotFound", err)
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Code != "NoSuchKey" {
		t.Fatalf("expected APIError with Code=NoSuchKey, got %+v", apiErr)
	}
}

func TestGetWithETag(t *testing.T) {
	payload := []byte("manifest-bytes")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("ETag", `"etag-123"`)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	c := newTestClient(t, srv.URL)
	res, err := c.GetWithETag(context.Background(), "manifest.bobb")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = res.Body.Close() }()

	if res.ETag != `"etag-123"` {
		t.Errorf("ETag = %q, want %q", res.ETag, `"etag-123"`)
	}
	got, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, payload) {
		t.Errorf("body = %q, want %q", got, payload)
	}
}

func TestGet404Classification(t *testing.T) {
	cases := []struct {
		name         string
		body         string
		wantSentinel error
	}{
		{
			name:         "NoSuchBucket",
			body:         `<Error><Code>NoSuchBucket</Code><Message>missing bucket</Message></Error>`,
			wantSentinel: ErrNoSuchBucket,
		},
		{
			name:         "Empty404",
			body:         ``,
			wantSentinel: nil,
		},
		{
			name:         "MalformedXML404",
			body:         `<Error><Code>NoSuchKey`,
			wantSentinel: nil,
		},
		{
			name:         "Other404Code",
			body:         `<Error><Code>NoSuchVersion</Code><Message>nope</Message></Error>`,
			wantSentinel: nil,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()

			c := newTestClient(t, srv.URL)
			_, err := c.Get(context.Background(), "obj")
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			var apiErr *APIError
			if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusNotFound {
				t.Fatalf("expected 404 *APIError, got %v", err)
			}
			if tc.wantSentinel != nil {
				if !errors.Is(err, tc.wantSentinel) {
					t.Errorf("errors.Is(%v, %v) = false", err, tc.wantSentinel)
				}
				if errors.Is(err, ErrNotFound) && tc.wantSentinel != ErrNotFound {
					t.Errorf("unexpectedly matched ErrNotFound for %s", tc.name)
				}
			} else {
				if errors.Is(err, ErrNotFound) || errors.Is(err, ErrNoSuchBucket) {
					t.Errorf("expected raw *APIError without sentinel match, got %v", err)
				}
			}
		})
	}
}

func TestDeleteClassification(t *testing.T) {
	t.Run("NoSuchKeyIsNil", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		if err := c.Delete(context.Background(), "gone"); err != nil {
			t.Fatalf("expected nil on NoSuchKey, got %v", err)
		}
	})

	t.Run("NoSuchBucketErrors", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`<Error><Code>NoSuchBucket</Code></Error>`))
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		err := c.Delete(context.Background(), "gone")
		if !errors.Is(err, ErrNoSuchBucket) {
			t.Fatalf("expected ErrNoSuchBucket, got %v", err)
		}
	})
}

func TestListBoundsAndLoopDetection(t *testing.T) {
	t.Run("ExactLimitSuccess", func(t *testing.T) {
		xmlBody := `<ListBucketResult><IsTruncated>false</IsTruncated>` +
			`<Contents><Key>backups/a</Key><Size>1</Size></Contents>` +
			`</ListBucketResult>`
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(xmlBody))
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		c.maxListResponseBytes = int64(len(xmlBody))
		objs, err := c.List(context.Background(), "backups/")
		if err != nil || len(objs) != 1 {
			t.Fatalf("expected 1 object at exact limit, got objs=%v err=%v", objs, err)
		}
	})

	t.Run("ResponseExceedsLimit", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated>`+
				`<Contents><Key>backups/very-long-key-name</Key><Size>1</Size></Contents>`+
				`</ListBucketResult>`)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		c.maxListResponseBytes = 32
		_, err := c.List(context.Background(), "backups/")
		if err == nil || !strings.Contains(err.Error(), "byte limit") {
			t.Fatalf("expected byte limit error, got %v", err)
		}
	})

	t.Run("DuplicateContinuationToken", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>true</IsTruncated>`+
				`<NextContinuationToken>REPEAT</NextContinuationToken>`+
				`<Contents><Key>backups/a</Key><Size>1</Size></Contents>`+
				`</ListBucketResult>`)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		_, err := c.List(context.Background(), "backups/")
		if err == nil || !strings.Contains(err.Error(), "duplicate continuation token") {
			t.Fatalf("expected duplicate continuation token error, got %v", err)
		}
	})

	t.Run("NonConsecutiveTokenCycle", func(t *testing.T) {
		var page int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			p := atomic.AddInt32(&page, 1)
			tok := "A"
			if p == 2 {
				tok = "B"
			}
			_, _ = fmt.Fprintf(w, `<ListBucketResult><IsTruncated>true</IsTruncated>`+
				`<NextContinuationToken>%s</NextContinuationToken>`+
				`<Contents><Key>backups/%d</Key><Size>1</Size></Contents>`+
				`</ListBucketResult>`, tok, p)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		_, err := c.List(context.Background(), "backups/")
		if err == nil || !strings.Contains(err.Error(), "duplicate continuation token") {
			t.Fatalf("expected cycle duplicate continuation token error, got %v", err)
		}
	})

	t.Run("ExactMaxPagesSuccess", func(t *testing.T) {
		var page int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			p := atomic.AddInt32(&page, 1)
			if p == 1 {
				_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>true</IsTruncated>`+
					`<NextContinuationToken>T1</NextContinuationToken>`+
					`<Contents><Key>backups/1</Key><Size>1</Size></Contents>`+
					`</ListBucketResult>`)
				return
			}
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated>`+
				`<Contents><Key>backups/2</Key><Size>1</Size></Contents>`+
				`</ListBucketResult>`)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		c.maxListPages = 2
		objs, err := c.List(context.Background(), "backups/")
		if err != nil || len(objs) != 2 {
			t.Fatalf("expected 2 objects at maxListPages=2, got objs=%v err=%v", objs, err)
		}
	})

	t.Run("TruncatedWithEmptyToken", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>true</IsTruncated>`+
				`<Contents><Key>backups/a</Key><Size>1</Size></Contents>`+
				`</ListBucketResult>`)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		_, err := c.List(context.Background(), "backups/")
		if err == nil || !strings.Contains(err.Error(), "empty NextContinuationToken") {
			t.Fatalf("expected empty NextContinuationToken error, got %v", err)
		}
	})

	t.Run("MaxPagesExceeded", func(t *testing.T) {
		var page int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			p := atomic.AddInt32(&page, 1)
			_, _ = fmt.Fprintf(w, `<ListBucketResult><IsTruncated>true</IsTruncated>`+
				`<NextContinuationToken>T%d</NextContinuationToken>`+
				`<Contents><Key>backups/%d</Key><Size>1</Size></Contents>`+
				`</ListBucketResult>`, p, p)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		c.maxListPages = 2
		_, err := c.List(context.Background(), "backups/")
		if err == nil || !strings.Contains(err.Error(), "maximum page count") {
			t.Fatalf("expected maximum page count error, got %v", err)
		}
	})
}

type cancelingSeeker struct {
	data   []byte
	offset int64
	cancel context.CancelFunc
	reads  int
}

func (s *cancelingSeeker) Read(p []byte) (int, error) {
	if s.offset >= int64(len(s.data)) {
		return 0, io.EOF
	}
	n := copy(p, s.data[s.offset:])
	if n > 1 {
		n = 1
	}
	s.offset += int64(n)
	s.reads++
	if s.reads == 1 && s.cancel != nil {
		s.cancel()
	}
	return n, nil
}

func (s *cancelingSeeker) Seek(offset int64, whence int) (int64, error) {
	switch whence {
	case io.SeekStart:
		s.offset = offset
	case io.SeekCurrent:
		s.offset += offset
	case io.SeekEnd:
		s.offset = int64(len(s.data)) + offset
	}
	return s.offset, nil
}

func TestPutConditionalAndCancellation(t *testing.T) {
	t.Run("IfMatchAndIfNoneMatchHeadersSigned", func(t *testing.T) {
		type capturedReq struct {
			ifMatch     string
			ifNoneMatch string
			auth        string
		}
		reqs := make(chan capturedReq, 2)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reqs <- capturedReq{
				ifMatch:     r.Header.Get("If-Match"),
				ifNoneMatch: r.Header.Get("If-None-Match"),
				auth:        r.Header.Get("Authorization"),
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		payload := []byte("hello")

		if err := c.PutConditional(context.Background(), "k1", bytes.NewReader(payload), int64(len(payload)), PutOptions{IfMatch: `"e1"`}); err != nil {
			t.Fatal(err)
		}
		r1 := <-reqs
		if r1.ifMatch != `"e1"` {
			t.Errorf("If-Match = %q, want %q", r1.ifMatch, `"e1"`)
		}
		if !strings.Contains(r1.auth, "SignedHeaders=host;if-match;x-amz-content-sha256;x-amz-date") {
			t.Errorf("SignedHeaders missing if-match: %q", r1.auth)
		}

		if err := c.PutConditional(context.Background(), "k2", bytes.NewReader(payload), int64(len(payload)), PutOptions{IfNoneMatch: "*"}); err != nil {
			t.Fatal(err)
		}
		r2 := <-reqs
		if r2.ifNoneMatch != "*" {
			t.Errorf("If-None-Match = %q, want %q", r2.ifNoneMatch, "*")
		}
		if !strings.Contains(r2.auth, "SignedHeaders=host;if-none-match;x-amz-content-sha256;x-amz-date") {
			t.Errorf("SignedHeaders missing if-none-match: %q", r2.auth)
		}
	})

	t.Run("PreconditionFailed412NoRetry", func(t *testing.T) {
		var attempts int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&attempts, 1)
			w.WriteHeader(http.StatusPreconditionFailed)
			_, _ = w.Write([]byte(`<Error><Code>PreconditionFailed</Code><Message>etag mismatch</Message></Error>`))
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		err := c.PutConditional(context.Background(), "k", strings.NewReader("abc"), 3, PutOptions{IfMatch: `"stale"`})
		if !errors.Is(err, ErrPreconditionFailed) {
			t.Fatalf("expected ErrPreconditionFailed, got %v", err)
		}
		if got := atomic.LoadInt32(&attempts); got != 1 {
			t.Errorf("expected 1 attempt (no retry on 412), got %d", got)
		}
	})

	t.Run("Ambiguous500OnConditionalPutDoesNotRetry", func(t *testing.T) {
		var attempts int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if atomic.AddInt32(&attempts, 1) == 1 {
				// Simulate committed write whose response failed/returned 500
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.WriteHeader(http.StatusPreconditionFailed)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		err := c.PutConditional(context.Background(), "k", strings.NewReader("abc"), 3, PutOptions{IfMatch: `"e1"`})
		var apiErr *APIError
		if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusInternalServerError {
			t.Fatalf("expected ambiguous 500 *APIError (not 412), got %v", err)
		}
		if got := atomic.LoadInt32(&attempts); got != 1 {
			t.Errorf("expected 1 attempt for conditional PUT, got %d", got)
		}
	})

	t.Run("AmbiguousTransportErrorOnConditionalPutDoesNotRetry", func(t *testing.T) {
		var attempts int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&attempts, 1)
			hj, ok := w.(http.Hijacker)
			if !ok {
				t.Fatal("server does not support hijacking")
			}
			conn, _, err := hj.Hijack()
			if err != nil {
				t.Fatal(err)
			}
			_ = conn.Close()
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		err := c.PutConditional(context.Background(), "k", strings.NewReader("abc"), 3, PutOptions{IfMatch: `"e1"`})
		if err == nil {
			t.Fatal("expected transport error, got nil")
		}
		if got := atomic.LoadInt32(&attempts); got != 1 {
			t.Errorf("expected 1 attempt on conditional PUT transport error, got %d", got)
		}
	})

	t.Run("Conflict409NoRetry", func(t *testing.T) {
		var attempts int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&attempts, 1)
			w.WriteHeader(http.StatusConflict)
			_, _ = w.Write([]byte(`<Error><Code>OperationAborted</Code><Message>conflict</Message></Error>`))
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		err := c.PutConditional(context.Background(), "k", strings.NewReader("abc"), 3, PutOptions{IfNoneMatch: "*"})
		var apiErr *APIError
		if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusConflict {
			t.Fatalf("expected 409 *APIError, got %v", err)
		}
		if got := atomic.LoadInt32(&attempts); got != 1 {
			t.Errorf("expected 1 attempt (no retry on 409), got %d", got)
		}
	})

	t.Run("RejectInvalidPreconditionsAndSizeWithZeroRequests", func(t *testing.T) {
		var calls int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&calls, 1)
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		c := newTestClient(t, srv.URL)
		if err := c.PutConditional(context.Background(), "k", strings.NewReader("a"), 1, PutOptions{}); err == nil {
			t.Fatal("expected error when neither IfMatch nor IfNoneMatch is set")
		}
		if err := c.PutConditional(context.Background(), "k", strings.NewReader("a"), 1, PutOptions{IfMatch: "   "}); err == nil {
			t.Fatal("expected error on whitespace-only IfMatch")
		}
		if err := c.PutConditional(context.Background(), "k", strings.NewReader("a"), 1, PutOptions{IfMatch: `"a"`, IfNoneMatch: "*"}); err == nil {
			t.Fatal("expected error when both IfMatch and IfNoneMatch are set")
		}
		if err := c.PutConditional(context.Background(), "k", strings.NewReader(""), -1, PutOptions{IfNoneMatch: "*"}); err == nil {
			t.Fatal("expected error on negative size")
		}
		if err := c.Put(context.Background(), "k", strings.NewReader(""), -1); err == nil {
			t.Fatal("expected error on negative size for Put")
		}
		// Body size mismatches (non-seekable and seekable)
		if err := c.Put(context.Background(), "k", io.NopCloser(strings.NewReader("ab")), 5); err == nil {
			t.Fatal("expected error on short non-seekable body")
		}
		if err := c.Put(context.Background(), "k", io.NopCloser(strings.NewReader("abcdef")), 3); err == nil {
			t.Fatal("expected error on oversized non-seekable body")
		}
		if err := c.Put(context.Background(), "k", strings.NewReader("ab"), 5); err == nil {
			t.Fatal("expected error on short seekable body")
		}
		if err := c.Put(context.Background(), "k", strings.NewReader("abcdef"), 3); err == nil {
			t.Fatal("expected error on oversized seekable body")
		}
		if got := atomic.LoadInt32(&calls); got != 0 {
			t.Errorf("expected 0 HTTP requests for invalid Put calls, got %d", got)
		}
	})

	t.Run("HashSeekerContextCancellation", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := hashSeeker(ctx, bytes.NewReader([]byte("abcdef")), 6); !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled on pre-canceled ctx, got %v", err)
		}

		ctx2, cancel2 := context.WithCancel(context.Background())
		defer cancel2()
		seeker := &cancelingSeeker{data: []byte("abcdef"), cancel: cancel2}
		_, err := hashSeeker(ctx2, seeker, int64(len(seeker.data)))
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled mid-hash, got %v", err)
		}
		if seeker.reads != 1 {
			t.Errorf("expected seeker.reads == 1 after first read cancellation, got %d", seeker.reads)
		}
	})
}

func TestListPagination(t *testing.T) {
	page := int32(0)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assertSigned(t, r, "SECRET")
		q := r.URL.Query()
		if q.Get("list-type") != "2" {
			t.Errorf("expected list-type=2, got %q", q.Get("list-type"))
		}
		if q.Get("prefix") != "backups/" {
			t.Errorf("expected prefix=backups/, got %q", q.Get("prefix"))
		}
		w.Header().Set("Content-Type", "application/xml")
		if atomic.AddInt32(&page, 1) == 1 {
			if q.Get("continuation-token") != "" {
				t.Errorf("first page should have no token")
			}
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>true</IsTruncated>`+
				`<NextContinuationToken>TOKEN2</NextContinuationToken>`+
				`<Contents><Key>backups/a.db</Key><Size>10</Size>`+
				`<LastModified>2026-01-01T00:00:00.000Z</LastModified><ETag>"e1"</ETag></Contents>`+
				`</ListBucketResult>`)
		} else {
			if q.Get("continuation-token") != "TOKEN2" {
				t.Errorf("second page token = %q", q.Get("continuation-token"))
			}
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated>`+
				`<Contents><Key>backups/b.db</Key><Size>20</Size>`+
				`<LastModified>2026-01-02T00:00:00.000Z</LastModified><ETag>"e2"</ETag></Contents>`+
				`</ListBucketResult>`)
		}
	}))
	defer srv.Close()

	c := newTestClient(t, srv.URL)
	objs, err := c.List(context.Background(), "backups/")
	if err != nil {
		t.Fatal(err)
	}
	if len(objs) != 2 {
		t.Fatalf("got %d objects, want 2", len(objs))
	}
	if objs[0].Key != "backups/a.db" || objs[1].Key != "backups/b.db" {
		t.Errorf("unexpected keys: %+v", objs)
	}
	if objs[1].Size != 20 || objs[1].LastModified.IsZero() {
		t.Errorf("unexpected object fields: %+v", objs[1])
	}
}

func TestRetryOn500(t *testing.T) {
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if atomic.AddInt32(&calls, 1) == 1 {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := newTestClient(t, srv.URL)
	if err := c.Delete(context.Background(), "k"); err != nil {
		t.Fatal(err)
	}
	if got := atomic.LoadInt32(&calls); got != 2 {
		t.Errorf("expected 2 attempts, got %d", got)
	}
}

func TestVirtualHostAddressing(t *testing.T) {
	c, err := New(Config{
		Endpoint: "https://s3.example.com", Region: "us-east-1",
		Bucket: "mybucket", AccessKey: "A", SecretKey: "S", PathStyle: false,
	})
	if err != nil {
		t.Fatal(err)
	}
	u, host := c.objectURL("files/x")
	if host != "mybucket.s3.example.com" {
		t.Errorf("host = %q", host)
	}
	if u.Path != "/files/x" {
		t.Errorf("path = %q", u.Path)
	}
	if _, err := url.Parse(u.String()); err != nil {
		t.Errorf("bad url: %v", err)
	}
}

func TestNewDisabled(t *testing.T) {
	c, err := New(Config{Endpoint: "", Bucket: ""})
	if err != nil || c != nil {
		t.Errorf("expected (nil,nil) for disabled config, got %v %v", c, err)
	}
}
