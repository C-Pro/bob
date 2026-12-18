package objectstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// PutOptions configures conditional PUT preconditions.
type PutOptions struct {
	IfMatch     string
	IfNoneMatch string
}

// Put uploads an object under key. size must be the exact length of the data
// readable from r. If r is an io.ReadSeeker, it is hashed and rewound without
// buffering; otherwise the body is read fully into memory (bounded by size).
//
// Objects larger than 5 GiB are rejected: multipart upload is not implemented.
func (c *Client) Put(ctx context.Context, key string, r io.Reader, size int64) error {
	return c.put(ctx, key, r, size, PutOptions{})
}

// PutConditional uploads an object under key with a required If-Match or
// If-None-Match precondition.
func (c *Client) PutConditional(ctx context.Context, key string, r io.Reader, size int64, opts PutOptions) error {
	opts.IfMatch = strings.TrimSpace(opts.IfMatch)
	opts.IfNoneMatch = strings.TrimSpace(opts.IfNoneMatch)
	if opts.IfMatch == "" && opts.IfNoneMatch == "" {
		return fmt.Errorf("objectstore: PutConditional requires IfMatch or IfNoneMatch")
	}
	if opts.IfMatch != "" && opts.IfNoneMatch != "" {
		return fmt.Errorf("objectstore: IfMatch and IfNoneMatch are mutually exclusive")
	}
	return c.put(ctx, key, r, size, opts)
}

func (c *Client) put(ctx context.Context, key string, r io.Reader, size int64, opts PutOptions) error {
	if size < 0 {
		return fmt.Errorf("objectstore: object %q size %d must be non-negative", key, size)
	}
	if size > maxSinglePut {
		return fmt.Errorf("objectstore: object %q is %d bytes; exceeds 5GiB single-PUT limit (multipart not implemented)", key, size)
	}

	u, host := c.objectURL(key)

	newBody, err := seekableBody(ctx, r, size)
	if err != nil {
		return err
	}

	var headers http.Header
	if opts.IfMatch != "" {
		headers = make(http.Header, 1)
		headers.Set("If-Match", opts.IfMatch)
	} else if opts.IfNoneMatch != "" {
		headers = make(http.Header, 1)
		headers.Set("If-None-Match", opts.IfNoneMatch)
	}

	resp, err := c.doRequest(ctx, "PUT", u, host, headers, size, newBody)
	if err != nil {
		return err
	}
	_ = resp.Body.Close()
	return nil
}

type contextReader struct {
	ctx context.Context
	r   io.Reader
}

func (cr *contextReader) Read(p []byte) (int, error) {
	if err := cr.ctx.Err(); err != nil {
		return 0, err
	}
	return cr.r.Read(p)
}

// seekableBody returns a bodyFunc that yields a fresh body + payload hash on
// each call. For an io.ReadSeeker it hashes in one pass and rewinds; otherwise
// it buffers the content once (bounded by size) and replays it.
func seekableBody(ctx context.Context, r io.Reader, size int64) (bodyFunc, error) {
	if rs, ok := r.(io.ReadSeeker); ok {
		hash, err := hashSeeker(ctx, rs, size)
		if err != nil {
			return nil, err
		}
		return func() (io.ReadCloser, string, error) {
			if _, err := rs.Seek(0, io.SeekStart); err != nil {
				return nil, "", err
			}
			return io.NopCloser(io.LimitReader(rs, size)), hash, nil
		}, nil
	}

	data, err := io.ReadAll(io.LimitReader(&contextReader{ctx: ctx, r: r}, size+1))
	if err != nil {
		return nil, fmt.Errorf("objectstore: failed to read body: %w", err)
	}
	if int64(len(data)) != size {
		return nil, fmt.Errorf("objectstore: body length mismatch: read %d bytes, want %d", len(data), size)
	}
	hash := sha256Hex(data)
	return func() (io.ReadCloser, string, error) {
		return io.NopCloser(bytes.NewReader(data)), hash, nil
	}, nil
}

func hashSeeker(ctx context.Context, rs io.ReadSeeker, size int64) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if _, err := rs.Seek(0, io.SeekStart); err != nil {
		return "", err
	}
	h := sha256.New()
	cr := &contextReader{ctx: ctx, r: io.LimitReader(rs, size+1)}
	n, err := io.Copy(h, cr)
	if err != nil {
		return "", err
	}
	if n != size {
		return "", fmt.Errorf("objectstore: seekable body length mismatch: read %d bytes, want %d", n, size)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
