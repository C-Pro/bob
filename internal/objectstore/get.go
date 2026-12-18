package objectstore

import (
	"context"
	"io"
)

// ObjectRead holds a retrieved object body stream and its verbatim ETag header.
type ObjectRead struct {
	Body io.ReadCloser
	ETag string
}

// GetWithETag retrieves the object at key along with its ETag header.
// The caller must close Body.
func (c *Client) GetWithETag(ctx context.Context, key string) (*ObjectRead, error) {
	u, host := c.objectURL(key)

	resp, err := c.doRequest(ctx, "GET", u, host, nil, 0, nil)
	if err != nil {
		return nil, err
	}
	return &ObjectRead{
		Body: resp.Body,
		ETag: resp.Header.Get("ETag"),
	}, nil
}

// Get retrieves the object at key. The caller must close the returned
// ReadCloser. If the object does not exist, Get returns ErrNotFound.
func (c *Client) Get(ctx context.Context, key string) (io.ReadCloser, error) {
	res, err := c.GetWithETag(ctx, key)
	if err != nil {
		return nil, err
	}
	return res.Body, nil
}
