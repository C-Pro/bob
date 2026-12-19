package llm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
)

// NewEmbeddingClient returns an LLM client configured for the effective embedding endpoint and API key.
// When effective base URL and API key match mainClient's actual endpoint and credentials, mainClient is reused.
// Returns (nil, nil) when no API key is configured for a non-distinct-loopback endpoint.
func NewEmbeddingClient(cfg *config.Config, httpClient *http.Client, mainClient *Client) (*Client, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}

	baseURL, apiKey, err := cfg.EffectiveEmbeddingConfig()
	if err != nil {
		return nil, err
	}

	primaryBaseURL := strings.TrimSpace(cfg.OpenAIBaseURL)
	if primaryBaseURL == "" {
		primaryBaseURL = strings.TrimSpace(cfg.GeminiBaseURL)
	}

	normBase := strings.TrimRight(baseURL, "/")
	if normBase == "" {
		normBase = strings.TrimRight(openai.DefaultConfig("").BaseURL, "/")
	}
	hasNoEndpointOrKeyCfg := strings.TrimSpace(cfg.EmbeddingBaseURL) == "" &&
		strings.TrimSpace(cfg.EmbeddingAPIKey) == "" &&
		strings.TrimSpace(cfg.OpenAIBaseURL) == "" &&
		strings.TrimSpace(cfg.OpenAIAPIKey) == "" &&
		strings.TrimSpace(cfg.GeminiBaseURL) == "" &&
		strings.TrimSpace(cfg.GeminiAPIKey) == ""
	if mainClient != nil && (hasNoEndpointOrKeyCfg || (normBase == strings.TrimRight(mainClient.baseURL, "/") && apiKey == mainClient.apiKey)) {
		return mainClient, nil
	}

	explicitDistinctLoopback := false
	if embBase := strings.TrimSpace(cfg.EmbeddingBaseURL); embBase != "" {
		sameOrigin, originErr := config.SameOrigin(embBase, primaryBaseURL)
		if (originErr != nil || !sameOrigin) && config.IsLoopbackURL(embBase) {
			explicitDistinctLoopback = true
		}
	}
	if apiKey == "" && !explicitDistinctLoopback {
		return nil, nil
	}

	return newDedicatedEmbeddingClient(cfg, httpClient, baseURL, apiKey), nil
}

// NewUnauthenticatedLoopbackEmbeddingClient builds a reasoning-free embedding client targeting a
// validated loopback baseURL without credentials (used to preserve legacy local -regenerate-vectors).
func NewUnauthenticatedLoopbackEmbeddingClient(cfg *config.Config, httpClient *http.Client, baseURL string) (*Client, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}
	if !config.IsLoopbackURL(baseURL) {
		return nil, errors.New("unauthenticated embedding client requires a loopback URL")
	}
	return newDedicatedEmbeddingClient(cfg, httpClient, strings.TrimSpace(baseURL), ""), nil
}

func newDedicatedEmbeddingClient(cfg *config.Config, httpClient *http.Client, baseURL, apiKey string) *Client {
	clientCfg := *cfg
	clientCfg.OpenAIBaseURL = baseURL
	clientCfg.GeminiBaseURL = baseURL
	clientCfg.OpenAIAPIKey = apiKey
	clientCfg.GeminiAPIKey = apiKey
	clientCfg.OpenAIModel = ""
	clientCfg.GeminiModel = ""
	clientCfg.LLMReasoningEffort = ""
	clientCfg.LLMReasoningBudgetTokens = 0
	clientCfg.LLMReasoningBudgetExplicit = false
	return NewClient(&clientCfg, httpClient)
}

// CreateEmbeddings generates vector embeddings for the provided texts using the specified model.
func (c *Client) CreateEmbeddings(ctx context.Context, texts []string, model string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}

	if model == "" {
		if c.cfg != nil && c.cfg.EmbeddingModel != "" {
			model = c.cfg.EmbeddingModel
		} else {
			return nil, errors.New("embedding model is not configured")
		}
	}

	req := openai.EmbeddingRequest{
		Input: texts,
		Model: openai.EmbeddingModel(model),
	}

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

		reqCtx := ctx
		var cancel context.CancelFunc
		if c.requestTimeout > 0 {
			reqCtx, cancel = context.WithTimeout(ctx, c.requestTimeout)
		}
		resp, err := c.apiClient.CreateEmbeddings(reqCtx, req)
		if cancel != nil {
			cancel()
		}
		if err == nil {
			if len(resp.Data) == 0 {
				return nil, errors.New("no embeddings returned by API")
			}

			results := make([][]float32, len(texts))
			for _, item := range resp.Data {
				if item.Index >= 0 && item.Index < len(results) {
					results[item.Index] = item.Embedding
				}
			}
			return results, nil
		}

		if ctx.Err() != nil {
			return nil, ctx.Err()
		}

		if tErr := c.classifyTimeout(ctx, err); tErr != nil {
			err = tErr
		}

		if timeoutErr := c.terminalTimeout(err, attempt); timeoutErr != nil {
			return nil, timeoutErr
		}

		lastErr = err
		if !isRetryableError(err) {
			return nil, c.formatAPIError(ctx, err)
		}
	}

	var timeoutErr *TimeoutError
	if errors.As(lastErr, &timeoutErr) {
		return nil, timeoutErr
	}
	return nil, fmt.Errorf("embedding request failed after %d retries; last error: %w", c.maxRetries, c.formatAPIError(ctx, lastErr))
}

// Embedder provides text-to-vector embedding generation conforming to the CortexDB Embedder interface.
type Embedder struct {
	client *Client
	model  string
	mu     sync.RWMutex
	dim    int
}

// NewEmbedder creates an Embedder using the given client and model.
func NewEmbedder(client *Client, model string) *Embedder {
	if model == "" && client != nil && client.cfg != nil {
		model = client.cfg.EmbeddingModel
	}
	return &Embedder{
		client: client,
		model:  model,
	}
}

// Embed converts a single text string into a vector by delegating to EmbedBatch.
func (e *Embedder) Embed(ctx context.Context, text string) ([]float32, error) {
	if e == nil {
		return nil, errors.New("embedder is nil")
	}
	if strings.TrimSpace(text) == "" {
		return nil, errors.New("empty text provided")
	}
	vecs, err := e.EmbedBatch(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	if len(vecs) == 0 || len(vecs[0]) == 0 {
		return nil, errors.New("no embedding returned")
	}
	return vecs[0], nil
}

// EmbedBatch converts multiple texts into vectors using the OpenAI-compatible batch API client.
func (e *Embedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if e == nil {
		return nil, errors.New("embedder is nil")
	}
	if len(texts) == 0 {
		return nil, nil
	}
	if e.client == nil {
		return nil, errors.New("embedding client not configured")
	}
	vecs, err := e.client.CreateEmbeddings(ctx, texts, e.model)
	if err != nil {
		return nil, err
	}
	if len(vecs) > 0 && len(vecs[0]) > 0 {
		e.mu.Lock()
		e.dim = len(vecs[0])
		e.mu.Unlock()
	}
	return vecs, nil
}

// Dim returns the known vector dimension of the embedder (or 0 if not yet determined).
func (e *Embedder) Dim() int {
	if e == nil {
		return 0
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.dim
}

// Model returns the configured embedding model name.
func (e *Embedder) Model() string {
	if e == nil {
		return ""
	}
	return e.model
}
