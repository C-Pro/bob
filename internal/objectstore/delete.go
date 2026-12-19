package objectstore

import (
	"context"
	"errors"
)

// Delete removes the object at key. A missing object (NoSuchKey) is not an error.
func (c *Client) Delete(ctx context.Context, key string) error {
	u, host := c.objectURL(key)

	resp, err := c.doRequest(ctx, "DELETE", u, host, nil, 0, nil)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return nil
		}
		return err
	}
	_ = resp.Body.Close()
	return nil
}
