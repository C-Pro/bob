package objectstore

import (
	"context"
	"encoding/xml"
	"fmt"
	"io"
	"net/url"
	"time"
)

type listBucketResult struct {
	XMLName               xml.Name `xml:"ListBucketResult"`
	IsTruncated           bool     `xml:"IsTruncated"`
	NextContinuationToken string   `xml:"NextContinuationToken"`
	Contents              []struct {
		Key          string    `xml:"Key"`
		Size         int64     `xml:"Size"`
		LastModified time.Time `xml:"LastModified"`
		ETag         string    `xml:"ETag"`
	} `xml:"Contents"`
}

// List returns all objects whose key starts with prefix, following pagination.
func (c *Client) List(ctx context.Context, prefix string) ([]Object, error) {
	limit := c.maxListResponseBytes
	if limit <= 0 {
		limit = defaultMaxListResponseBytes
	}
	maxPages := c.maxListPages
	if maxPages <= 0 {
		maxPages = defaultMaxListPages
	}

	var objects []Object
	var continuation string
	seenTokens := make(map[string]struct{})

	for page := 0; ; page++ {
		if page >= maxPages {
			return nil, fmt.Errorf("objectstore: list exceeded maximum page count (%d)", maxPages)
		}

		q := url.Values{}
		q.Set("list-type", "2")
		if prefix != "" {
			q.Set("prefix", prefix)
		}
		if continuation != "" {
			q.Set("continuation-token", continuation)
		}

		u, host := c.bucketURL(q.Encode())

		resp, err := c.doRequest(ctx, "GET", u, host, nil, 0, nil)
		if err != nil {
			return nil, err
		}

		data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
		_ = resp.Body.Close()
		if err != nil {
			return nil, fmt.Errorf("objectstore: failed to read list response: %w", err)
		}
		if int64(len(data)) > limit {
			return nil, fmt.Errorf("objectstore: list response exceeds %d byte limit", limit)
		}

		var result listBucketResult
		if err := xmlUnmarshal(data, &result); err != nil {
			return nil, fmt.Errorf("objectstore: failed to parse list response: %w", err)
		}

		for _, item := range result.Contents {
			objects = append(objects, Object{
				Key:          item.Key,
				Size:         item.Size,
				LastModified: item.LastModified,
				ETag:         item.ETag,
			})
		}

		if !result.IsTruncated {
			break
		}
		if result.NextContinuationToken == "" {
			return nil, fmt.Errorf("objectstore: list response is truncated with empty NextContinuationToken")
		}
		if _, seen := seenTokens[result.NextContinuationToken]; seen {
			return nil, fmt.Errorf("objectstore: duplicate continuation token in list response")
		}
		seenTokens[result.NextContinuationToken] = struct{}{}
		continuation = result.NextContinuationToken
	}

	return objects, nil
}

func xmlUnmarshal(data []byte, v any) error {
	return xml.Unmarshal(data, v)
}
