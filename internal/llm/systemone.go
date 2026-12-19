package llm

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"net"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"syscall"
	"time"

	"bob/internal/config"
)

const (
	// SystemOneProtocolV1 is the decision protocol version supported by the bob-s1 sidecar.
	SystemOneProtocolV1 = "bob-s1.decision.v1"

	// SystemOneProbabilityKindProviderCalibrated marks probabilities reported as calibrated by an external provider.
	SystemOneProbabilityKindProviderCalibrated = "provider_calibrated"

	SystemOneTaskCompaction    = "compaction"
	SystemOneTaskOutcomePrefix = "outcome_prefix"
	SystemOneTaskLoopGuard     = "loop_guard"

	SystemOneScoringJoint       = "joint"
	SystemOneScoringEquivariant = "equivariant"

	SystemOnePrefixPerQuestion = "per_question"
	SystemOnePrefixShared      = "shared_prefix"

	SystemOneTruncationHeadTail = "head_tail"
	SystemOneTruncationError    = "error"

	// SystemOneCalibratedSeqLen is the training/calibration sequence budget (4k tokens).
	SystemOneCalibratedSeqLen = 4096

	// Sidecar resource and batch caps.
	SystemOneMaxBatchSize        = 16
	SystemOneMaxImagesPerItem    = 8
	SystemOneMaxImagesPerRequest = 16
	SystemOneMaxDecisions        = 16

	defaultSystemOneMaxAttempts    = 8
	defaultSystemOneRetryBaseDelay = 250 * time.Millisecond
	defaultSystemOneRetryMaxDelay  = 3 * time.Second
	maxSystemOneErrorBodyBytes     = 64 * 1024
	maxSystemOneSuccessBodyBytes   = 4 * 1024 * 1024
	maxJevProbabilityTolerance     = 1.001
)

type systemOneRubric struct {
	Instructions string
	Options      []DecisionOptionSpec
}

// Canonical built-in rubrics matching services/bob_s1/bob_s1/calibration.py BUILTIN_QUESTIONS.
var systemOneBuiltinRubrics = map[string]systemOneRubric{
	SystemOneTaskCompaction: {
		Instructions: "Should the observed task state be compacted now?",
		Options: []DecisionOptionSpec{
			{ID: "skip", Description: "Keep raw context; no coherent verified checkpoint yet."},
			{ID: "compact", Description: "Summarize a coherent verified checkpoint into task state."},
		},
	},
	SystemOneTaskOutcomePrefix: {
		Instructions: "Does the observed progress suggest eventual task success?",
		Options: []DecisionOptionSpec{
			{ID: "failed", Description: "The task will fail its clean terminal evaluation."},
			{ID: "passed", Description: "The task will pass its clean terminal evaluation."},
		},
	},
	SystemOneTaskLoopGuard: {
		Instructions: "Is this proposed tool execution stuck in a repeating loop?",
		Options: []DecisionOptionSpec{
			{ID: "none", Description: "Allow productive progress or a constructive error."},
			{ID: "intercept", Description: "Block repeated calls with unchanged observations."},
			{ID: "force_synthesis", Description: "A blocked call is repeated; stop the tool loop."},
		},
	},
}

var (
	validSystemOneImageDataURIRegex = regexp.MustCompile(`^data:image/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=\r\n]+$`)
	errSystemOneCrossOriginRedirect = errors.New("refusing cross-origin redirect for system1 request")
)

// IsValidSystemOneImageDataURI reports whether uri matches bob-s1's accepted inline image data URI format.
func IsValidSystemOneImageDataURI(uri string) bool {
	trimmed := strings.TrimSpace(uri)
	if trimmed == "" {
		return false
	}
	return validSystemOneImageDataURIRegex.MatchString(trimmed)
}

// SystemOneAPIError represents a structured error response returned by a System-1 endpoint.
type SystemOneAPIError struct {
	StatusCode int
	Message    string
	Type       string
	Param      string
	Code       string
	Protocol   string
}

func (e *SystemOneAPIError) Error() string {
	if e == nil {
		return ""
	}
	label := "bob-s1"
	if e.Protocol == config.SystemOneProtocolJev {
		label = "system1"
	}
	if e.Code != "" {
		return fmt.Sprintf("%s HTTP %d (%s): %s", label, e.StatusCode, e.Code, e.Message)
	}
	return fmt.Sprintf("%s HTTP %d: %s", label, e.StatusCode, e.Message)
}

// SystemOneHealth represents the GET /healthz readiness payload from bob-s1.
type SystemOneHealth struct {
	Status             string `json:"status"`
	ModelID            string `json:"model_id"`
	CheckpointID       string `json:"checkpoint_id"`
	Device             string `json:"device"`
	DType              string `json:"dtype"`
	AttnImplementation string `json:"attn_implementation"`
	MaxSeqLen          int    `json:"max_seq_len"`
}

// DecisionOptionSpec defines a candidate choice inside a bob-s1.decision.v1 request.
type DecisionOptionSpec struct {
	ID          string   `json:"id"`
	Description string   `json:"description"`
	Value       *float64 `json:"value,omitempty"`
}

// DecisionSpec defines a single built-in or custom decision within a DecisionRequest.
type DecisionSpec struct {
	ID                string               `json:"id"`
	Task              string               `json:"task,omitempty"`
	Question          string               `json:"question,omitempty"`
	Options           []DecisionOptionSpec `json:"options,omitempty"`
	ScoringMode       string               `json:"scoring_mode,omitempty"`
	ApplyCalibration  *bool                `json:"apply_calibration,omitempty"`
	RequireCalibrated *bool                `json:"require_calibrated,omitempty"`
}

// JointEmbeddingSpec requests an optional joint prefix embedding alongside a decision.
type JointEmbeddingSpec struct {
	Dimensions     int    `json:"dimensions,omitempty"`
	EncodingFormat string `json:"encoding_format,omitempty"`
}

// DecisionRequest represents the bob-s1.decision.v1 payload and optional attached images.
type DecisionRequest struct {
	Protocol   string              `json:"protocol"`
	State      string              `json:"state"`
	Decisions  []DecisionSpec      `json:"decisions"`
	Embedding  *JointEmbeddingSpec `json:"embedding,omitempty"`
	PrefixMode string              `json:"prefix_mode,omitempty"`
	Truncation string              `json:"truncation,omitempty"`
	MaxSeqLen  *int                `json:"max_seq_len,omitempty"`

	Images []string `json:"-"`
	User   string   `json:"-"`
}

// DecisionScoreEntry contains raw logit and probability for one option.
type DecisionScoreEntry struct {
	ID          string  `json:"id"`
	Logit       float64 `json:"logit"`
	Probability float64 `json:"probability"`
}

// DecisionCalibrationMeta describes calibration profile application for a decision.
type DecisionCalibrationMeta struct {
	Profile           *string  `json:"profile"`
	Applied           bool     `json:"applied"`
	MismatchReason    *string  `json:"mismatch_reason"`
	Temperature       *float64 `json:"temperature"`
	Bias              *float64 `json:"bias"`
	BalancedThreshold *float64 `json:"balanced_threshold"`
	RiskThreshold5Pct *float64 `json:"risk_threshold_5pct"`
	SelectivePolicy   bool     `json:"selective_policy,omitempty"`
}

// DecisionResultEntry holds the scored result for one decision item.
type DecisionResultEntry struct {
	ID              string                  `json:"id"`
	Task            *string                 `json:"task"`
	ScoringMode     string                  `json:"scoring_mode"`
	Choice          string                  `json:"choice"`
	ChoiceBasis     string                  `json:"choice_basis"`
	Scores          []DecisionScoreEntry    `json:"scores"`
	ProbabilityKind string                  `json:"probability_kind"`
	ExpectedScore   *float64                `json:"expected_score"`
	Calibration     DecisionCalibrationMeta `json:"calibration"`
	PrefixTokens    int                     `json:"prefix_tokens"`
	SuffixTokens    int                     `json:"suffix_tokens"`
	Truncated       bool                    `json:"truncated"`
}

// Probability returns the score probability for optionID.
func (e *DecisionResultEntry) Probability(optionID string) (float64, bool) {
	if e == nil {
		return 0, false
	}
	for _, s := range e.Scores {
		if s.ID == optionID {
			return s.Probability, true
		}
	}
	return 0, false
}

// MaxProbability returns the maximum probability across scored options.
func (e *DecisionResultEntry) MaxProbability() float64 {
	if e == nil || len(e.Scores) == 0 {
		return 0
	}
	best := e.Scores[0].Probability
	for _, s := range e.Scores[1:] {
		if s.Probability > best {
			best = s.Probability
		}
	}
	return best
}

// StallProbability returns P(stall) = 1 - P(none), clamped to [0, 1], for loop_guard decisions.
func (e *DecisionResultEntry) StallProbability() (float64, bool) {
	pNone, ok := e.Probability("none")
	if !ok || math.IsNaN(pNone) || math.IsInf(pNone, 0) {
		return 0, false
	}
	pStall := 1.0 - pNone
	if pStall < 0 {
		pStall = 0
	} else if pStall > 1 {
		pStall = 1
	}
	return pStall, true
}

// JointEmbeddingResult holds an optional joint embedding returned from /v1/chat/completions.
type JointEmbeddingResult struct {
	Dimensions     int             `json:"dimensions"`
	EncodingFormat string          `json:"encoding_format"`
	RawVector      json.RawMessage `json:"vector"`
	Vector         []float32       `json:"-"`
}

// DecisionPreparation summarizes sequence preparation parameters applied by bob-s1.
type DecisionPreparation struct {
	PrefixMode         string `json:"prefix_mode"`
	TruncationPolicy   string `json:"truncation_policy"`
	EffectiveMaxSeqLen int    `json:"effective_max_seq_len"`
	SuffixReserve      *int   `json:"suffix_reserve"`
	PrefixTokens       *int   `json:"prefix_tokens"`
	Truncated          bool   `json:"truncated"`
}

// DecisionResponse represents the parsed bob-s1.decision.v1 JSON payload from /v1/chat/completions.
type DecisionResponse struct {
	Protocol     string                `json:"protocol"`
	Decisions    []DecisionResultEntry `json:"decisions"`
	Embedding    *JointEmbeddingResult `json:"embedding"`
	Preparation  DecisionPreparation   `json:"preparation"`
	PromptTokens int                   `json:"-"`
	Latency      time.Duration         `json:"-"`
}

// Decision looks up a decision entry by ID.
func (r *DecisionResponse) Decision(id string) (*DecisionResultEntry, bool) {
	if r == nil {
		return nil, false
	}
	for i := range r.Decisions {
		if r.Decisions[i].ID == id {
			return &r.Decisions[i], true
		}
	}
	return nil, false
}

type systemOneChatResponseFormat struct {
	Type string `json:"type"`
}

type systemOneChatImageURL struct {
	URL string `json:"url"`
}

type systemOneChatContentPart struct {
	Type     string                 `json:"type"`
	ImageURL *systemOneChatImageURL `json:"image_url,omitempty"`
	Text     string                 `json:"text,omitempty"`
}

type systemOneChatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type systemOneChatRequest struct {
	Model          string                       `json:"model"`
	Messages       []systemOneChatMessage       `json:"messages"`
	ResponseFormat *systemOneChatResponseFormat `json:"response_format,omitempty"`
	User           string                       `json:"user,omitempty"`
}

type systemOneChatCompletionEnvelope struct {
	Choices []struct {
		Index   int `json:"index"`
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

type systemOneErrorEnvelope struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Param   string `json:"param"`
		Code    string `json:"code"`
	} `json:"error"`
}

type jevChoiceQuestion struct {
	Type         string            `json:"type"`
	Instructions string            `json:"instructions"`
	Criteria     map[string]string `json:"criteria"`
}

type jevDecisionRequest struct {
	Model     string                       `json:"model"`
	State     any                          `json:"state"`
	Questions map[string]jevChoiceQuestion `json:"questions"`
}

type jevDecisionAnswer struct {
	Type          json.RawMessage     `json:"type"`
	Choice        string              `json:"choice"`
	Confidence    *float64            `json:"confidence,omitempty"`
	Probabilities map[string]*float64 `json:"probabilities"`
}

type jevDecisionResponse struct {
	Model   string                       `json:"model"`
	Answers map[string]jevDecisionAnswer `json:"answers"`
	Usage   struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
}

// SystemOneClient communicates with bob-s1 or an external Jev-compatible /v1/systemone endpoint
// without geminiTransport hooks.
type SystemOneClient struct {
	protocol      string
	openAIBaseURL string
	decisionURL   string
	healthURL     string
	apiKey        string
	model         string
	timeout       time.Duration
	maxSeqLen     int
	embeddingDims int

	httpClient     *http.Client
	retryMu        sync.RWMutex
	maxAttempts    int
	retryBaseDelay time.Duration
	retryMaxDelay  time.Duration
}

// NewSystemOneClient builds a dedicated SystemOneClient from config.
// When httpClient is provided, a shallow copy is configured with the System-1 timeout if needed.
func NewSystemOneClient(cfg *config.Config, httpClient ...*http.Client) (*SystemOneClient, error) {
	if cfg == nil {
		return nil, errors.New("config is required")
	}
	if !cfg.SystemOneEnabled() {
		return nil, errors.New("system1.base_url is not configured")
	}

	proto, err := config.NormalizeSystemOneProtocol(cfg.SystemOneProtocol)
	if err != nil {
		return nil, err
	}

	apiURL, healthURL, err := config.NormalizeSystemOneURLsForProtocol(cfg.SystemOneBaseURL, proto)
	if err != nil {
		return nil, err
	}

	model := strings.TrimSpace(cfg.SystemOneModel)
	if proto == config.SystemOneProtocolJev {
		if model == "" {
			return nil, errors.New("SYSTEM1_MODEL is required when SYSTEM1_PROTOCOL=jev")
		}
	} else if model == "" {
		model = config.DefaultSystemOneModel
	}

	var openAIBaseURL, decisionURL string
	if proto == config.SystemOneProtocolJev {
		decisionURL = apiURL
		healthURL = ""
	} else {
		openAIBaseURL = apiURL
		decisionURL = apiURL + "/chat/completions"
	}

	timeout := cfg.SystemOneTimeout
	if timeout <= 0 {
		timeout = config.DefaultSystemOneTimeout
	}

	var hc *http.Client
	var baseCheckRedirect func(req *http.Request, via []*http.Request) error
	if len(httpClient) > 0 && httpClient[0] != nil {
		copied := *httpClient[0]
		baseCheckRedirect = httpClient[0].CheckRedirect
		if copied.Timeout <= 0 {
			copied.Timeout = timeout
		}
		hc = &copied
	} else {
		hc = &http.Client{
			Timeout: timeout,
			Transport: &http.Transport{
				DialContext:           (&net.Dialer{Timeout: 10 * time.Second}).DialContext,
				ResponseHeaderTimeout: timeout,
				MaxIdleConns:          32,
				IdleConnTimeout:       90 * time.Second,
			},
		}
	}
	hc.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) > 0 {
			same, sameErr := config.SameOrigin(via[0].URL.String(), req.URL.String())
			if sameErr != nil || !same {
				return errSystemOneCrossOriginRedirect
			}
		}
		if baseCheckRedirect != nil {
			return baseCheckRedirect(req, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}

	dims := cfg.SystemOneEmbeddingDims
	if dims == 0 {
		dims = config.DefaultSystemOneEmbeddingDims
	}

	return &SystemOneClient{
		protocol:       proto,
		openAIBaseURL:  openAIBaseURL,
		decisionURL:    decisionURL,
		healthURL:      healthURL,
		apiKey:         strings.TrimSpace(cfg.SystemOneAPIKey),
		model:          model,
		timeout:        timeout,
		maxSeqLen:      cfg.SystemOneMaxSeqLen,
		embeddingDims:  dims,
		httpClient:     hc,
		maxAttempts:    defaultSystemOneMaxAttempts,
		retryBaseDelay: defaultSystemOneRetryBaseDelay,
		retryMaxDelay:  defaultSystemOneRetryMaxDelay,
	}, nil
}

// SetRetryPolicy updates the transient retry count and backoff delays on the client.
func (c *SystemOneClient) SetRetryPolicy(maxAttempts int, baseDelay, maxDelay time.Duration) {
	if c == nil {
		return
	}
	c.retryMu.Lock()
	defer c.retryMu.Unlock()
	if maxAttempts > 0 {
		c.maxAttempts = maxAttempts
	}
	if baseDelay > 0 {
		c.retryBaseDelay = baseDelay
	}
	if maxDelay > 0 {
		c.retryMaxDelay = maxDelay
	}
}

func (c *SystemOneClient) retryPolicySnapshot() (maxAttempts int, baseDelay, maxDelay time.Duration) {
	if c == nil {
		return 1, defaultSystemOneRetryBaseDelay, defaultSystemOneRetryMaxDelay
	}
	c.retryMu.RLock()
	maxAttempts = c.maxAttempts
	baseDelay = c.retryBaseDelay
	maxDelay = c.retryMaxDelay
	c.retryMu.RUnlock()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	if baseDelay <= 0 {
		baseDelay = defaultSystemOneRetryBaseDelay
	}
	if maxDelay <= 0 {
		maxDelay = defaultSystemOneRetryMaxDelay
	}
	return maxAttempts, baseDelay, maxDelay
}

// Protocol returns the active System-1 protocol ("bob-s1" or "jev").
func (c *SystemOneClient) Protocol() string {
	return c.protocol
}

// OpenAIBaseURL returns the normalized /v1 base URL (empty for protocol "jev").
func (c *SystemOneClient) OpenAIBaseURL() string {
	return c.openAIBaseURL
}

// DecisionURL returns the resolved decision endpoint URL.
func (c *SystemOneClient) DecisionURL() string {
	return c.decisionURL
}

// HealthURL returns the normalized /healthz URL (empty for protocol "jev").
func (c *SystemOneClient) HealthURL() string {
	return c.healthURL
}

// Model returns the configured System-1 model identifier.
func (c *SystemOneClient) Model() string {
	return c.model
}

// MaxSeqLen returns the configured System-1 max sequence length override (0 when omitted).
func (c *SystemOneClient) MaxSeqLen() int {
	return c.maxSeqLen
}

// EmbeddingDims returns the configured System-1 embedding dimensionality.
func (c *SystemOneClient) EmbeddingDims() int {
	return c.embeddingDims
}

// Health queries GET /healthz and validates readiness (bob-s1 protocol only).
func (c *SystemOneClient) Health(ctx context.Context) (*SystemOneHealth, error) {
	if c.protocol == config.SystemOneProtocolJev {
		return nil, errors.New(`system1 health check (/healthz) is not supported for protocol "jev"`)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.healthURL, nil)
	if err != nil {
		return nil, fmt.Errorf("create healthz request: %w", err)
	}
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		if sanitized := c.sanitizeAPIKey(err.Error()); sanitized != err.Error() {
			return nil, fmt.Errorf("bob-s1 healthz request failed: %s", sanitized)
		}
		return nil, fmt.Errorf("bob-s1 healthz request failed: %w", err)
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxSystemOneErrorBodyBytes))
	if err != nil {
		return nil, fmt.Errorf("read bob-s1 healthz response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, c.parseHTTPError(resp.StatusCode, body)
	}

	var health SystemOneHealth
	if err := json.Unmarshal(body, &health); err != nil {
		return nil, fmt.Errorf("decode bob-s1 healthz response: %w", err)
	}
	if health.Status != "ok" {
		return &health, fmt.Errorf("bob-s1 unhealthy status: %q", health.Status)
	}
	return &health, nil
}

// Decide executes a decision request using either bob-s1 (/v1/chat/completions) or jev (POST /v1/systemone).
func (c *SystemOneClient) Decide(ctx context.Context, req DecisionRequest) (*DecisionResponse, error) {
	if len(req.Decisions) == 0 {
		return nil, errors.New("at least one decision is required")
	}
	if len(req.Decisions) > SystemOneMaxDecisions {
		return nil, fmt.Errorf("decision count %d exceeds maximum %d", len(req.Decisions), SystemOneMaxDecisions)
	}
	if len(req.Images) > SystemOneMaxImagesPerItem {
		return nil, fmt.Errorf("image count %d exceeds maximum %d", len(req.Images), SystemOneMaxImagesPerItem)
	}
	for i, img := range req.Images {
		if !IsValidSystemOneImageDataURI(img) {
			return nil, fmt.Errorf("images[%d] must be an inline data:image/(png|jpeg|webp|gif);base64 URI", i)
		}
	}

	if c.protocol == config.SystemOneProtocolJev {
		return c.decideJev(ctx, req)
	}

	protoReq := req
	if protoReq.Protocol == "" {
		protoReq.Protocol = SystemOneProtocolV1
	}
	if protoReq.PrefixMode == "" {
		protoReq.PrefixMode = SystemOnePrefixPerQuestion
	}
	if protoReq.Truncation == "" {
		protoReq.Truncation = SystemOneTruncationHeadTail
	}
	if protoReq.MaxSeqLen == nil && c.maxSeqLen > 0 {
		msl := c.maxSeqLen
		protoReq.MaxSeqLen = &msl
	}

	protoBytes, err := json.Marshal(protoReq)
	if err != nil {
		return nil, fmt.Errorf("marshal decision protocol payload: %w", err)
	}

	var content any
	if len(req.Images) == 0 {
		content = string(protoBytes)
	} else {
		parts := make([]systemOneChatContentPart, 0, len(req.Images)+1)
		for _, img := range req.Images {
			parts = append(parts, systemOneChatContentPart{
				Type:     "image_url",
				ImageURL: &systemOneChatImageURL{URL: strings.TrimSpace(img)},
			})
		}
		parts = append(parts, systemOneChatContentPart{
			Type: "text",
			Text: string(protoBytes),
		})
		content = parts
	}

	outerReq := systemOneChatRequest{
		Model: c.model,
		Messages: []systemOneChatMessage{
			{
				Role:    "user",
				Content: content,
			},
		},
		ResponseFormat: &systemOneChatResponseFormat{Type: "json_object"},
		User:           strings.TrimSpace(req.User),
	}

	outerBytes, err := json.Marshal(outerReq)
	if err != nil {
		return nil, fmt.Errorf("marshal bob-s1 chat request: %w", err)
	}

	start := time.Now()
	respBody, err := c.doPostJSONWithRetry(ctx, c.decisionURL, outerBytes)
	if err != nil {
		return nil, err
	}
	latency := time.Since(start)

	var envelope systemOneChatCompletionEnvelope
	if err := json.Unmarshal(respBody, &envelope); err != nil {
		return nil, fmt.Errorf("decode bob-s1 chat completion envelope: %w", err)
	}
	if len(envelope.Choices) == 0 {
		return nil, errors.New("bob-s1 chat completion returned empty choices")
	}

	var parsed DecisionResponse
	if err := json.Unmarshal([]byte(envelope.Choices[0].Message.Content), &parsed); err != nil {
		return nil, fmt.Errorf("decode bob-s1 decision payload: %w", err)
	}
	if parsed.Protocol != SystemOneProtocolV1 {
		return nil, fmt.Errorf("unexpected bob-s1 decision protocol %q", parsed.Protocol)
	}
	if len(parsed.Decisions) != len(req.Decisions) {
		return nil, fmt.Errorf("expected %d decisions in bob-s1 response, got %d", len(req.Decisions), len(parsed.Decisions))
	}

	if parsed.Embedding != nil {
		if err := decodeJointEmbeddingResult(parsed.Embedding); err != nil {
			return nil, fmt.Errorf("invalid joint embedding in bob-s1 decision response: %w", err)
		}
	}

	parsed.PromptTokens = envelope.Usage.PromptTokens
	parsed.Latency = latency
	return &parsed, nil
}

type resolvedJevDecision struct {
	id      string
	task    string
	options []DecisionOptionSpec
}

func (c *SystemOneClient) decideJev(ctx context.Context, req DecisionRequest) (*DecisionResponse, error) {
	if req.Embedding != nil {
		return nil, errors.New(`joint embedding requests are not supported for protocol "jev"`)
	}

	questions := make(map[string]jevChoiceQuestion, len(req.Decisions))
	resolvedList := make([]resolvedJevDecision, 0, len(req.Decisions))
	seenIDs := make(map[string]struct{}, len(req.Decisions))

	for i, dec := range req.Decisions {
		id := strings.TrimSpace(dec.ID)
		if id == "" {
			return nil, fmt.Errorf("decisions[%d].id must not be empty", i)
		}
		if _, dup := seenIDs[id]; dup {
			return nil, fmt.Errorf("duplicate decision id %q", id)
		}
		seenIDs[id] = struct{}{}

		var instructions string
		var opts []DecisionOptionSpec
		task := strings.TrimSpace(dec.Task)
		if task != "" {
			rubric, ok := systemOneBuiltinRubrics[task]
			if !ok {
				return nil, fmt.Errorf("unknown built-in decision task %q", task)
			}
			instructions = rubric.Instructions
			opts = rubric.Options
		} else {
			instructions = strings.TrimSpace(dec.Question)
			if instructions == "" {
				return nil, fmt.Errorf("decision %q question must not be empty", id)
			}
			if len(dec.Options) < 2 {
				return nil, fmt.Errorf("decision %q requires at least 2 options", id)
			}
			opts = dec.Options
		}

		criteria := make(map[string]string, len(opts))
		for j, opt := range opts {
			optID := strings.TrimSpace(opt.ID)
			if optID == "" {
				return nil, fmt.Errorf("decision %q options[%d].id must not be empty", id, j)
			}
			if _, dup := criteria[optID]; dup {
				return nil, fmt.Errorf("decision %q has duplicate option id %q", id, optID)
			}
			criteria[optID] = opt.Description
		}

		questions[id] = jevChoiceQuestion{
			Type:         "choice",
			Instructions: instructions,
			Criteria:     criteria,
		}
		resolvedList = append(resolvedList, resolvedJevDecision{
			id:      id,
			task:    task,
			options: opts,
		})
	}

	var statePayload any
	if len(req.Images) == 0 {
		statePayload = req.State
	} else {
		parts := make([]systemOneChatContentPart, 0, len(req.Images)+1)
		for _, img := range req.Images {
			parts = append(parts, systemOneChatContentPart{
				Type:     "image_url",
				ImageURL: &systemOneChatImageURL{URL: strings.TrimSpace(img)},
			})
		}
		if req.State != "" {
			parts = append(parts, systemOneChatContentPart{
				Type: "text",
				Text: req.State,
			})
		}
		statePayload = parts
	}

	wireReq := jevDecisionRequest{
		Model:     c.model,
		State:     statePayload,
		Questions: questions,
	}
	wireBytes, err := json.Marshal(wireReq)
	if err != nil {
		return nil, fmt.Errorf("marshal jev decision request: %w", err)
	}

	start := time.Now()
	respBody, err := c.doPostJSONWithRetry(ctx, c.decisionURL, wireBytes)
	if err != nil {
		return nil, err
	}
	latency := time.Since(start)

	var parsed jevDecisionResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return nil, fmt.Errorf("decode jev decision response: %w", err)
	}

	respModel := c.sanitizeAPIKey(strings.TrimSpace(parsed.Model))
	if respModel == "" {
		respModel = c.model
	}
	profileName := "jev:" + respModel

	entries := make([]DecisionResultEntry, 0, len(resolvedList))
	for _, r := range resolvedList {
		ans, ok := parsed.Answers[r.id]
		if !ok {
			return nil, fmt.Errorf("jev response missing answer for decision %q", r.id)
		}
		if len(ans.Type) > 0 {
			trimmedTypeRaw := bytes.TrimSpace(ans.Type)
			if bytes.Equal(trimmedTypeRaw, []byte("null")) {
				return nil, fmt.Errorf("jev response decision %q has unsupported null type", r.id)
			}
			var ansTypeStr string
			if err := json.Unmarshal(trimmedTypeRaw, &ansTypeStr); err != nil {
				return nil, fmt.Errorf("jev response decision %q has invalid type field", r.id)
			}
			if strings.ToLower(strings.TrimSpace(ansTypeStr)) != "choice" {
				return nil, fmt.Errorf("jev response decision %q has unsupported type %q", r.id, c.sanitizeAPIKey(ansTypeStr))
			}
		}
		allowedOpts := make(map[string]struct{}, len(r.options))
		for _, opt := range r.options {
			allowedOpts[strings.TrimSpace(opt.ID)] = struct{}{}
		}
		choice := strings.TrimSpace(ans.Choice)
		if choice == "" {
			return nil, fmt.Errorf("jev response decision %q returned empty choice", r.id)
		}
		if _, ok := allowedOpts[choice]; !ok {
			return nil, fmt.Errorf("jev response decision %q returned unexpected choice %q", r.id, c.sanitizeAPIKey(choice))
		}

		scores := make([]DecisionScoreEntry, 0, len(r.options))
		for _, opt := range r.options {
			optID := strings.TrimSpace(opt.ID)
			probPtr, exists := ans.Probabilities[optID]
			if !exists || probPtr == nil {
				return nil, fmt.Errorf("jev response decision %q missing probability for option %q", r.id, optID)
			}
			prob := *probPtr
			if math.IsNaN(prob) || math.IsInf(prob, 0) || prob < 0 || prob > maxJevProbabilityTolerance {
				return nil, fmt.Errorf("jev response decision %q has invalid probability %v for option %q", r.id, prob, optID)
			}
			if prob > 1.0 {
				prob = 1.0
			}
			scores = append(scores, DecisionScoreEntry{
				ID:          optID,
				Logit:       0,
				Probability: prob,
			})
		}

		var taskPtr *string
		if r.task != "" {
			t := r.task
			taskPtr = &t
		}
		prof := profileName
		inputTokens := 0
		outputTokens := 0
		if len(resolvedList) == 1 {
			inputTokens = max(0, parsed.Usage.InputTokens)
			outputTokens = max(0, parsed.Usage.OutputTokens)
		}
		entries = append(entries, DecisionResultEntry{
			ID:              r.id,
			Task:            taskPtr,
			ScoringMode:     SystemOneScoringJoint,
			Choice:          choice,
			ChoiceBasis:     SystemOneProbabilityKindProviderCalibrated,
			Scores:          scores,
			ProbabilityKind: SystemOneProbabilityKindProviderCalibrated,
			Calibration: DecisionCalibrationMeta{
				Profile: &prof,
				Applied: true,
			},
			PrefixTokens: inputTokens,
			SuffixTokens: outputTokens,
		})
	}

	return &DecisionResponse{
		Protocol:     config.SystemOneProtocolJev,
		Decisions:    entries,
		PromptTokens: max(0, parsed.Usage.InputTokens),
		Latency:      latency,
	}, nil
}

// DecideCompaction runs the calibrated compaction binary decision at max_seq_len <= 4096.
func (c *SystemOneClient) DecideCompaction(ctx context.Context, state string, maxSeqLen int) (*DecisionResultEntry, *DecisionResponse, error) {
	if maxSeqLen <= 0 {
		maxSeqLen = SystemOneCalibratedSeqLen
	}
	applyCal := true
	reqCal := true
	return c.decideSingle(ctx, DecisionRequest{
		Protocol: SystemOneProtocolV1,
		State:    state,
		Decisions: []DecisionSpec{
			{
				ID:                "compaction",
				Task:              SystemOneTaskCompaction,
				ScoringMode:       SystemOneScoringJoint,
				ApplyCalibration:  &applyCal,
				RequireCalibrated: &reqCal,
			},
		},
		PrefixMode: SystemOnePrefixPerQuestion,
		Truncation: SystemOneTruncationHeadTail,
		MaxSeqLen:  &maxSeqLen,
	})
}

// DecideLoopGuard runs the semantic loop_guard 3-way classification decision.
// When max_seq_len is unset on the client (0), MaxSeqLen is omitted so sub-4K sidecars
// continue scoring at their server budget while 4K sidecars apply calibration automatically.
func (c *SystemOneClient) DecideLoopGuard(ctx context.Context, state string, images []string) (*DecisionResultEntry, *DecisionResponse, error) {
	applyCal := true
	reqCal := false
	return c.decideSingle(ctx, DecisionRequest{
		Protocol: SystemOneProtocolV1,
		State:    state,
		Images:   images,
		Decisions: []DecisionSpec{
			{
				ID:                "loop_guard",
				Task:              SystemOneTaskLoopGuard,
				ScoringMode:       SystemOneScoringJoint,
				ApplyCalibration:  &applyCal,
				RequireCalibrated: &reqCal,
			},
		},
		PrefixMode: SystemOnePrefixPerQuestion,
		Truncation: SystemOneTruncationHeadTail,
	})
}

// DecideOutcomePrefix runs the outcome_prefix decision helper (not wired into active FSM control flow).
func (c *SystemOneClient) DecideOutcomePrefix(ctx context.Context, state string, requireCalibrated bool) (*DecisionResultEntry, *DecisionResponse, error) {
	applyCal := true
	var maxSeqPtr *int
	if requireCalibrated || c.maxSeqLen <= 0 {
		msl := SystemOneCalibratedSeqLen
		maxSeqPtr = &msl
	}
	return c.decideSingle(ctx, DecisionRequest{
		Protocol: SystemOneProtocolV1,
		State:    state,
		Decisions: []DecisionSpec{
			{
				ID:                "outcome_prefix",
				Task:              SystemOneTaskOutcomePrefix,
				ScoringMode:       SystemOneScoringJoint,
				ApplyCalibration:  &applyCal,
				RequireCalibrated: &requireCalibrated,
			},
		},
		PrefixMode: SystemOnePrefixPerQuestion,
		Truncation: SystemOneTruncationHeadTail,
		MaxSeqLen:  maxSeqPtr,
	})
}

// DecideCustom executes a custom uncalibrated question/options decision query.
func (c *SystemOneClient) DecideCustom(ctx context.Context, id, question string, options []DecisionOptionSpec, state string, images []string) (*DecisionResultEntry, *DecisionResponse, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		id = "custom"
	}
	if strings.TrimSpace(question) == "" {
		return nil, nil, errors.New("question must not be empty")
	}
	if len(options) < 2 {
		return nil, nil, fmt.Errorf("custom decision %q requires at least 2 options", id)
	}
	applyCal := false
	reqCal := false
	return c.decideSingle(ctx, DecisionRequest{
		Protocol: SystemOneProtocolV1,
		State:    state,
		Images:   images,
		Decisions: []DecisionSpec{
			{
				ID:                id,
				Question:          question,
				Options:           options,
				ScoringMode:       SystemOneScoringJoint,
				ApplyCalibration:  &applyCal,
				RequireCalibrated: &reqCal,
			},
		},
		PrefixMode: SystemOnePrefixPerQuestion,
		Truncation: SystemOneTruncationHeadTail,
	})
}

func (c *SystemOneClient) decideSingle(ctx context.Context, req DecisionRequest) (*DecisionResultEntry, *DecisionResponse, error) {
	if len(req.Decisions) != 1 {
		return nil, nil, fmt.Errorf("expected exactly 1 decision, got %d", len(req.Decisions))
	}
	resp, err := c.Decide(ctx, req)
	if err != nil {
		return nil, nil, err
	}
	entry, ok := resp.Decision(req.Decisions[0].ID)
	if !ok {
		return nil, resp, fmt.Errorf("bob-s1 response missing expected decision id %q", req.Decisions[0].ID)
	}
	return entry, resp, nil
}

func (c *SystemOneClient) doPostJSONWithRetry(ctx context.Context, endpoint string, payload []byte) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	attempts, _, _ := c.retryPolicySnapshot()

	var lastErr error
	for attempt := 0; attempt < attempts; attempt++ {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}

		body, err := c.doPostJSONOnce(ctx, endpoint, payload)
		if err == nil {
			return body, nil
		}
		lastErr = err

		if !shouldRetrySystemOneError(ctx, err) || attempt == attempts-1 {
			return nil, err
		}

		delay := c.retryDelay(attempt)
		if err := sleepWithContext(ctx, delay); err != nil {
			return nil, err
		}
	}
	return nil, lastErr
}

func (c *SystemOneClient) doPostJSONOnce(ctx context.Context, endpoint string, payload []byte) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("create system1 POST request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		if sanitized := c.sanitizeAPIKey(err.Error()); sanitized != err.Error() {
			return nil, fmt.Errorf("system1 POST %s failed: %s", endpoint, sanitized)
		}
		return nil, fmt.Errorf("system1 POST %s failed: %w", endpoint, err)
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		errBody, readErr := io.ReadAll(io.LimitReader(resp.Body, maxSystemOneErrorBodyBytes))
		if readErr != nil {
			return nil, fmt.Errorf("read system1 error response: %w", readErr)
		}
		return nil, c.parseHTTPError(resp.StatusCode, errBody)
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxSystemOneSuccessBodyBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read system1 response: %w", err)
	}
	if len(body) > maxSystemOneSuccessBodyBytes {
		return nil, fmt.Errorf("system1 response body exceeds %d bytes", maxSystemOneSuccessBodyBytes)
	}
	return body, nil
}

func (c *SystemOneClient) retryDelay(attempt int) time.Duration {
	_, base, maxDelay := c.retryPolicySnapshot()
	delay := base * time.Duration(1<<min(attempt, 5))
	if delay > maxDelay {
		delay = maxDelay
	}
	jitterSpan := delay / 4
	if jitterSpan <= 0 {
		return delay
	}
	n, err := rand.Int(rand.Reader, big.NewInt(int64(jitterSpan)))
	if err != nil {
		return delay
	}
	total := delay + time.Duration(n.Int64())
	if total > maxDelay {
		return maxDelay
	}
	return total
}

func sleepWithContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	if ctx == nil {
		<-timer.C
		return nil
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func (c *SystemOneClient) sanitizeAPIKey(s string) string {
	if s == "" || c == nil || c.apiKey == "" {
		return s
	}
	return strings.ReplaceAll(s, c.apiKey, "[REDACTED]")
}

func (c *SystemOneClient) parseHTTPError(statusCode int, body []byte) error {
	var env systemOneErrorEnvelope
	if len(body) > 0 && json.Unmarshal(body, &env) == nil && env.Error.Message != "" {
		return &SystemOneAPIError{
			StatusCode: statusCode,
			Message:    c.sanitizeAPIKey(env.Error.Message),
			Type:       c.sanitizeAPIKey(env.Error.Type),
			Param:      c.sanitizeAPIKey(env.Error.Param),
			Code:       c.sanitizeAPIKey(env.Error.Code),
			Protocol:   c.protocol,
		}
	}
	msg := c.sanitizeAPIKey(strings.TrimSpace(string(body)))
	if len(msg) > 512 {
		msg = msg[:512] + "..."
	}
	if msg == "" {
		msg = http.StatusText(statusCode)
	}
	return &SystemOneAPIError{
		StatusCode: statusCode,
		Message:    msg,
		Protocol:   c.protocol,
	}
}

func shouldRetrySystemOneError(ctx context.Context, err error) bool {
	if err == nil {
		return false
	}
	if ctx != nil && ctx.Err() != nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, errSystemOneCrossOriginRedirect) {
		return false
	}

	var apiErr *SystemOneAPIError
	if errors.As(err, &apiErr) {
		if apiErr.StatusCode == http.StatusTooManyRequests || (apiErr.StatusCode >= 500 && apiErr.StatusCode <= 599) {
			return true
		}
		return false
	}

	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ECONNRESET) {
		return true
	}
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)
}

func decodeJointEmbeddingResult(res *JointEmbeddingResult) error {
	if res == nil {
		return nil
	}
	if res.Dimensions <= 0 {
		return fmt.Errorf("invalid joint embedding dimensions %d", res.Dimensions)
	}
	switch res.EncodingFormat {
	case "base64":
		var b64 string
		if err := json.Unmarshal(res.RawVector, &b64); err != nil {
			return fmt.Errorf("expected base64 string vector: %w", err)
		}
		vec, err := decodeStrictBase64Float32(b64, res.Dimensions)
		if err != nil {
			return err
		}
		res.Vector = vec
		return nil
	case "float", "":
		var floats []float64
		if err := json.Unmarshal(res.RawVector, &floats); err != nil {
			return fmt.Errorf("expected float array vector: %w", err)
		}
		if len(floats) != res.Dimensions {
			return fmt.Errorf("expected %d embedding floats, got %d", res.Dimensions, len(floats))
		}
		vec := make([]float32, len(floats))
		for i, v := range floats {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("embedding element %d is not finite", i)
			}
			vec[i] = float32(v)
		}
		res.Vector = vec
		return nil
	default:
		return fmt.Errorf("unsupported joint embedding encoding_format %q", res.EncodingFormat)
	}
}

func decodeStrictBase64Float32(b64 string, expectedDims int) ([]float32, error) {
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, fmt.Errorf("decode base64 embedding vector: %w", err)
	}
	expectedBytes := expectedDims * 4
	if len(raw) != expectedBytes {
		return nil, fmt.Errorf("expected %d bytes for %d float32 values, got %d bytes", expectedBytes, expectedDims, len(raw))
	}
	vec := make([]float32, expectedDims)
	for i := 0; i < expectedDims; i++ {
		bits := binary.LittleEndian.Uint32(raw[i*4 : (i+1)*4])
		val := math.Float32frombits(bits)
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return nil, fmt.Errorf("decoded embedding element %d is not finite", i)
		}
		vec[i] = val
	}
	return vec, nil
}
