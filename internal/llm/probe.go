package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
)

const (
	defaultProbeTimeout       = 10 * time.Second
	maxProbeErrorBodyBytes    = 8 * 1024
	maxProbeResponseBodyBytes = 1 * 1024 * 1024
)

// ModelListedStatus reports whether a configured model appeared in endpoint discovery.
type ModelListedStatus string

const (
	ModelListedTrue    ModelListedStatus = "true"
	ModelListedFalse   ModelListedStatus = "false"
	ModelListedUnknown ModelListedStatus = "unknown"
)

// AdapterVerifiedStatus reports provenance confidence for a configured LoRA adapter ID.
type AdapterVerifiedStatus string

const (
	AdapterVerifiedNone             AdapterVerifiedStatus = ""
	AdapterVerifiedOperatorAsserted AdapterVerifiedStatus = "operator_asserted"
	AdapterVerifiedServerReported   AdapterVerifiedStatus = "verified"
	AdapterVerifiedInventoryBound   AdapterVerifiedStatus = "inventory_verified"
)

// ProbeInventory supplies an optional trusted serving inventory or launch record binding a
// running server instance to its executable build, base digest, quantization, adapter digest, and args.
// /models HTTP 200 and synthetic smoke probes alone never certify resident weights.
type ProbeInventory struct {
	Endpoint                 string
	InstanceID               string
	ExecutableBuild          string
	BaseDigestSHA256         string
	ExpectedBaseDigestSHA256 string
	Quantization             string
	ExpectedQuantization     string
	ActiveAdapterSHA256      string
	ExpectedAdapterSHA256    string
	StartupArgs              []string
	ExpectedStartupArgs      []string
}

func stringSlicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func isLowerHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// ProbeOptions configures an on-demand diagnostic probe against an OpenAI-compatible backend.
type ProbeOptions struct {
	Role               string
	BaseURL            string
	APIKey             string
	Model              string
	AdapterID          string
	Smoke              bool
	Timeout            time.Duration
	ReasoningEffort    string
	ReasoningBudget    int
	ReasoningExplicit  bool
	HTTPClient         *http.Client
	ExtraRedactSecrets []string
	TrustedInventory   *ProbeInventory
}

// ProbeResult captures sanitized diagnostic state for a single configured model role.
type ProbeResult struct {
	Role             string                `json:"role"`
	Origin           string                `json:"origin"`
	Model            string                `json:"model,omitempty"`
	AdapterID        string                `json:"adapter_id,omitempty"`
	Reachable        bool                  `json:"reachable"`
	HTTPStatus       int                   `json:"http_status,omitempty"`
	ModelListed      ModelListedStatus     `json:"model_listed"`
	ToolCallVerified *bool                 `json:"tool_call_verified,omitempty"`
	AdapterVerified  AdapterVerifiedStatus `json:"adapter_verified,omitempty"`
	WeightsVerified  bool                  `json:"weights_verified"`
	InventoryBound   bool                  `json:"inventory_bound,omitempty"`
	LatencyMS        int64                 `json:"latency_ms,omitempty"`
	Skipped          bool                  `json:"skipped,omitempty"`
	Note             string                `json:"note,omitempty"`
	Error            string                `json:"error,omitempty"`
}

func redactProbeText(text string, secrets ...string) string {
	out := text
	for _, secret := range secrets {
		trimmed := strings.TrimSpace(secret)
		if trimmed != "" {
			out = strings.ReplaceAll(out, trimmed, "[REDACTED]")
		}
	}
	return out
}

func sanitizeProbeTransportError(err error, secrets ...string) string {
	if err == nil {
		return ""
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		if urlErr.Timeout() || errors.Is(urlErr.Err, context.DeadlineExceeded) {
			return "request timed out"
		}
		if errors.Is(urlErr.Err, context.Canceled) {
			return "request canceled"
		}
		if errors.Is(urlErr.Err, ErrCrossOriginRedirect) {
			return "refusing cross-origin redirect for diagnostic probe"
		}
		if urlErr.Err != nil {
			msg := urlErr.Err.Error()
			if strings.Contains(msg, "response body exceeded") {
				return redactProbeText(msg, secrets...)
			}
		}
		return "transport request failed"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "request timed out"
	}
	if errors.Is(err, context.Canceled) {
		return "request canceled"
	}
	if errors.Is(err, ErrCrossOriginRedirect) {
		return "refusing cross-origin redirect for diagnostic probe"
	}
	return redactProbeText("transport request failed", secrets...)
}

func validateAndBuildModelsURL(rawBase string) (origin string, modelsURL string, err error) {
	trimmed := strings.TrimSpace(rawBase)
	if trimmed == "" {
		return "[invalid-url]", "", errors.New("invalid or empty backend base URL")
	}
	if strings.Contains(trimmed, "#") {
		return "[invalid-url]", "", errors.New("backend base URL must not contain fragments")
	}
	u, parseErr := url.Parse(trimmed)
	if parseErr != nil {
		return "[invalid-url]", "", errors.New("invalid backend base URL syntax")
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return "[invalid-url]", "", errors.New("backend base URL must use http or https")
	}
	if u.User != nil {
		return "[invalid-url]", "", errors.New("backend base URL must not contain userinfo")
	}
	if u.ForceQuery || u.RawQuery != "" {
		return "[invalid-url]", "", errors.New("backend base URL must not contain query parameters")
	}
	if u.Fragment != "" {
		return "[invalid-url]", "", errors.New("backend base URL must not contain fragments")
	}
	if strings.TrimSpace(u.Hostname()) == "" {
		return "[invalid-url]", "", errors.New("backend base URL must specify a hostname")
	}
	if strings.HasSuffix(u.Host, ":") {
		return "[invalid-url]", "", errors.New("backend base URL has empty port")
	}
	if rawPort := u.Port(); rawPort != "" {
		portNum, convErr := strconv.Atoi(rawPort)
		if convErr != nil || portNum < 1 || portNum > 65535 {
			return "[invalid-url]", "", errors.New("backend base URL port must be between 1 and 65535")
		}
	}
	normOrigin, origErr := config.NormalizeOrigin(trimmed)
	if origErr != nil {
		return "[invalid-url]", "", errors.New("invalid backend base URL origin")
	}
	u.Path = strings.TrimRight(u.Path, "/") + "/models"
	if u.RawPath != "" {
		u.RawPath = strings.TrimRight(u.RawPath, "/") + "/models"
	}
	return normOrigin, u.String(), nil
}

func probeOrigin(rawURL string) string {
	origin, err := config.NormalizeOrigin(rawURL)
	if err != nil {
		return "[invalid-url]"
	}
	return origin
}

type limitBodyTransport struct {
	base     http.RoundTripper
	okCap    int64
	errorCap int64
}

func (t *limitBodyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	resp, err := base.RoundTrip(req)
	if err != nil || resp == nil || resp.Body == nil {
		return resp, err
	}
	capBytes := t.okCap
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		capBytes = t.errorCap
	}
	if capBytes > 0 {
		resp.Body = &boundedReadOnlyCloser{
			orig:  resp.Body,
			limit: capBytes,
			read:  0,
		}
	}
	return resp, nil
}

type boundedReadOnlyCloser struct {
	orig  io.ReadCloser
	limit int64
	read  int64
}

func (b *boundedReadOnlyCloser) Read(p []byte) (int, error) {
	remaining := b.limit - b.read
	if remaining <= 0 {
		var extra [1]byte
		n, err := b.orig.Read(extra[:])
		if n > 0 {
			return 0, fmt.Errorf("response body exceeded %d bytes", b.limit)
		}
		if err != nil {
			return 0, err
		}
		return 0, io.EOF
	}
	if int64(len(p)) > remaining {
		p = p[:remaining]
	}
	n, err := b.orig.Read(p)
	b.read += int64(n)
	return n, err
}

func (b *boundedReadOnlyCloser) Close() error {
	return b.orig.Close()
}

func buildProbeHTTPClient(base *http.Client, timeout time.Duration, limitBodies bool) *http.Client {
	var baseCheckRedirect func(req *http.Request, via []*http.Request) error
	var client http.Client
	if base != nil {
		client = *base
		baseCheckRedirect = base.CheckRedirect
	}
	if limitBodies {
		client.Transport = &limitBodyTransport{
			base:     client.Transport,
			okCap:    maxProbeResponseBodyBytes,
			errorCap: maxProbeErrorBodyBytes,
		}
	}
	client.Timeout = timeout
	client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) > 0 {
			same, err := config.SameOrigin(via[0].URL.String(), req.URL.String())
			if err != nil || !same {
				return ErrCrossOriginRedirect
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
	return &client
}

type modelsDiscoveryResponse struct {
	Data     *[]modelsDiscoveryEntry `json:"data"`
	Adapters []string                `json:"adapters"`
}

type modelsDiscoveryEntry struct {
	ID       string   `json:"id"`
	Adapters []string `json:"adapters"`
}

func containsTrimmedFold(items []string, target string) bool {
	for _, item := range items {
		if strings.EqualFold(strings.TrimSpace(item), target) {
			return true
		}
	}
	return false
}

// ProbeBackend checks endpoint reachability and model discovery against <normalized_base>/models
// (never hardcoding /v1/models), with optional synthetic completion and tool-call smoke tests.
func ProbeBackend(ctx context.Context, opts ProbeOptions) ProbeResult {
	res := ProbeResult{
		Role:        opts.Role,
		Origin:      "[invalid-url]",
		Model:       strings.TrimSpace(opts.Model),
		AdapterID:   strings.TrimSpace(opts.AdapterID),
		ModelListed: ModelListedUnknown,
	}
	if res.AdapterID != "" {
		res.AdapterVerified = AdapterVerifiedOperatorAsserted
	}

	secrets := append([]string{opts.APIKey}, opts.ExtraRedactSecrets...)
	origin, modelsURL, urlErr := validateAndBuildModelsURL(opts.BaseURL)
	res.Origin = origin
	if urlErr != nil {
		res.Error = redactProbeText(urlErr.Error(), secrets...)
		return res
	}

	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = defaultProbeTimeout
	}
	probeCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	client := buildProbeHTTPClient(opts.HTTPClient, timeout, false)
	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, modelsURL, nil)
	if err != nil {
		res.Error = "failed to build diagnostic probe request"
		return res
	}
	req.Header.Set("Accept", "application/json")
	if apiKey := strings.TrimSpace(opts.APIKey); apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	start := time.Now()
	resp, err := client.Do(req)
	res.LatencyMS = time.Since(start).Milliseconds()
	if err != nil {
		res.Error = sanitizeProbeTransportError(err, secrets...)
		return res
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	res.Reachable = true
	res.HTTPStatus = resp.StatusCode

	switch resp.StatusCode {
	case http.StatusOK:
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxProbeResponseBodyBytes+1))
		if readErr != nil {
			res.ModelListed = ModelListedUnknown
			res.Error = "failed to read discovery response"
			break
		}
		if len(body) > maxProbeResponseBodyBytes {
			res.ModelListed = ModelListedUnknown
			res.Error = fmt.Sprintf("discovery response exceeded %d bytes", maxProbeResponseBodyBytes)
			break
		}
		var parsed modelsDiscoveryResponse
		if jsonErr := json.Unmarshal(body, &parsed); jsonErr != nil || parsed.Data == nil {
			res.ModelListed = ModelListedUnknown
			res.Note = "discovery endpoint did not return a valid models list"
			break
		}
		listed := false
		adapterReported := res.AdapterID != "" && containsTrimmedFold(parsed.Adapters, res.AdapterID)
		for _, entry := range *parsed.Data {
			entryID := strings.TrimSpace(entry.ID)
			if res.Model != "" && strings.EqualFold(entryID, res.Model) {
				listed = true
			}
			// Require explicit adapter metadata; a model ID matching adapter_id is not independent verification.
			if res.AdapterID != "" && containsTrimmedFold(entry.Adapters, res.AdapterID) {
				adapterReported = true
			}
		}
		if res.Model != "" {
			if listed {
				res.ModelListed = ModelListedTrue
			} else {
				res.ModelListed = ModelListedFalse
			}
		}
		if res.AdapterID != "" {
			if adapterReported {
				res.AdapterVerified = AdapterVerifiedServerReported
			} else {
				res.AdapterVerified = AdapterVerifiedOperatorAsserted
			}
		}
	case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxProbeErrorBodyBytes))
		res.ModelListed = ModelListedUnknown
		res.Note = fmt.Sprintf("models discovery unsupported (HTTP %d)", resp.StatusCode)
	default:
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxProbeErrorBodyBytes))
		res.ModelListed = ModelListedUnknown
		res.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
	}

	if opts.Smoke && res.Reachable {
		ok, smokeErr := runSyntheticSmokeProbe(ctx, opts, timeout, secrets)
		res.ToolCallVerified = &ok
		if smokeErr != nil && res.Error == "" {
			res.Error = redactProbeText(smokeErr.Error(), secrets...)
		}
	}

	// /models HTTP 200 and synthetic smoke tests alone NEVER prove resident weights.
	// Bind WeightsVerified strictly to a verified trusted serving inventory record.
	if opts.TrustedInventory != nil {
		inv := opts.TrustedInventory
		invOrigin := probeOrigin(inv.Endpoint)
		baseSHA := strings.ToLower(strings.TrimSpace(inv.BaseDigestSHA256))
		expBaseSHA := strings.ToLower(strings.TrimSpace(inv.ExpectedBaseDigestSHA256))
		actAdapterSHA := strings.ToLower(strings.TrimSpace(inv.ActiveAdapterSHA256))
		expAdapterSHA := strings.ToLower(strings.TrimSpace(inv.ExpectedAdapterSHA256))
		quant := strings.TrimSpace(inv.Quantization)
		expQuant := strings.TrimSpace(inv.ExpectedQuantization)
		adapterExpected := res.AdapterID != "" || actAdapterSHA != "" || expAdapterSHA != ""

		var invErr string
		switch {
		case !res.Reachable || res.HTTPStatus != http.StatusOK || res.ModelListed != ModelListedTrue:
			invErr = "trusted inventory requires successful model discovery"
		case invOrigin == "" || invOrigin != res.Origin:
			invErr = "trusted inventory endpoint origin mismatch"
		case strings.TrimSpace(inv.InstanceID) == "":
			invErr = "trusted inventory missing instance_id"
		case strings.TrimSpace(inv.ExecutableBuild) == "":
			invErr = "trusted inventory missing executable_build"
		case !isLowerHexSHA256(baseSHA):
			invErr = "trusted inventory base_digest_sha256 is missing or invalid"
		case !isLowerHexSHA256(expBaseSHA):
			invErr = "trusted inventory expected_base_digest_sha256 is missing or invalid"
		case baseSHA != expBaseSHA:
			invErr = "trusted inventory base_digest_sha256 mismatch"
		case expQuant != "" && !strings.EqualFold(quant, expQuant):
			invErr = "trusted inventory quantization mismatch"
		case len(inv.ExpectedStartupArgs) > 0 && !stringSlicesEqual(inv.StartupArgs, inv.ExpectedStartupArgs):
			invErr = "trusted inventory startup_args mismatch"
		case adapterExpected && !isLowerHexSHA256(actAdapterSHA):
			invErr = "trusted inventory active_adapter_sha256 is missing or invalid"
		case adapterExpected && !isLowerHexSHA256(expAdapterSHA):
			invErr = "trusted inventory expected_adapter_sha256 is missing or invalid"
		case adapterExpected && actAdapterSHA != expAdapterSHA:
			invErr = "trusted inventory active_adapter_sha256 mismatch"
		}
		if invErr != "" {
			res.WeightsVerified = false
			res.InventoryBound = false
			if res.Error == "" {
				res.Error = invErr
			}
		} else {
			res.WeightsVerified = true
			res.InventoryBound = true
			if adapterExpected {
				res.AdapterVerified = AdapterVerifiedInventoryBound
			}
		}
	}

	return res
}

func sanitizeSmokeError(stage string, err error, secrets ...string) error {
	if err == nil {
		return nil
	}
	var te *TimeoutError
	if errors.As(err, &te) {
		return fmt.Errorf("%s failed: request timed out", stage)
	}
	var apiErr *openai.APIError
	if errors.As(err, &apiErr) && apiErr.HTTPStatusCode > 0 {
		return fmt.Errorf("%s failed: HTTP %d", stage, apiErr.HTTPStatusCode)
	}
	var reqErr *openai.RequestError
	if errors.As(err, &reqErr) && reqErr.HTTPStatusCode > 0 {
		return fmt.Errorf("%s failed: HTTP %d", stage, reqErr.HTTPStatusCode)
	}
	if errors.Is(err, ErrNoChoices) {
		return fmt.Errorf("%s failed: %w", stage, ErrNoChoices)
	}
	if strings.Contains(err.Error(), "response body exceeded") {
		return fmt.Errorf("%s failed: response body exceeded limit", stage)
	}
	if errors.Is(err, ErrCrossOriginRedirect) {
		return fmt.Errorf("%s failed: refusing cross-origin redirect", stage)
	}
	return fmt.Errorf("%s failed: %s", stage, sanitizeProbeTransportError(err, secrets...))
}

func runSyntheticSmokeProbe(ctx context.Context, opts ProbeOptions, timeout time.Duration, secrets []string) (bool, error) {
	if strings.TrimSpace(opts.Model) == "" {
		return false, errors.New("synthetic smoke probe requires a configured model")
	}

	smokeCfg := &config.Config{
		OpenAIBaseURL:              strings.TrimSpace(opts.BaseURL),
		OpenAIAPIKey:               strings.TrimSpace(opts.APIKey),
		OpenAIModel:                strings.TrimSpace(opts.Model),
		LLMRequestTimeout:          timeout,
		LLMFirstByteTimeout:        timeout,
		LLMReasoningEffort:         strings.TrimSpace(opts.ReasoningEffort),
		LLMReasoningBudgetTokens:   opts.ReasoningBudget,
		LLMReasoningBudgetExplicit: opts.ReasoningExplicit,
	}
	boundedHTTP := buildProbeHTTPClient(opts.HTTPClient, timeout, true)
	client := NewClient(smokeCfg, boundedHTTP)
	client.maxRetries = 0
	client.extraRedactSecrets = append(client.extraRedactSecrets, secrets...)

	smokeCtx, cancel := context.WithTimeout(ctx, timeout*2)
	defer cancel()

	// 1. Minimal non-sensitive completion check (zero user or workspace data).
	if _, err := client.CreateChatCompletion(smokeCtx, openai.ChatCompletionRequest{
		Model:               smokeCfg.OpenAIModel,
		MaxCompletionTokens: 32,
		Messages: []openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleUser, Content: "Reply with OK."},
		},
	}); err != nil {
		return false, sanitizeSmokeError("smoke completion", err, secrets...)
	}

	// 2. Synthetic structured tool-call schema check.
	toolDef := openai.Tool{
		Type: openai.ToolTypeFunction,
		Function: &openai.FunctionDefinition{
			Name:        "echo_ping",
			Description: "Synthetic diagnostic ping tool.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ping": map[string]any{"type": "string"},
				},
				"required": []string{"ping"},
			},
		},
	}
	resp, err := client.CreateChatCompletion(smokeCtx, openai.ChatCompletionRequest{
		Model:               smokeCfg.OpenAIModel,
		MaxCompletionTokens: 64,
		Tools:               []openai.Tool{toolDef},
		Messages: []openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleUser, Content: "Call echo_ping with ping=\"pong\"."},
		},
	})
	if err != nil {
		return false, sanitizeSmokeError("smoke tool-call", err, secrets...)
	}
	if len(resp.Choices) == 0 {
		return false, fmt.Errorf("smoke tool-call failed: %w", ErrNoChoices)
	}
	msg := resp.Choices[0].Message
	if len(msg.ToolCalls) == 0 {
		return false, errors.New("smoke tool-call returned no tool_calls")
	}
	tc := msg.ToolCalls[0]
	if tc.Function.Name != "echo_ping" {
		return false, errors.New("smoke tool-call returned unexpected function name")
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
		return false, errors.New("smoke tool-call returned invalid JSON arguments")
	}
	if _, ok := args["ping"].(string); !ok {
		return false, errors.New("smoke tool-call missing required string field 'ping'")
	}
	return true, nil
}

// ProbeSystemOne runs an on-demand diagnostic check for the configured Tier 0 System-1 backend.
func ProbeSystemOne(ctx context.Context, cfg *config.Config, httpClient *http.Client) ProbeResult {
	res := ProbeResult{
		Role:        "tier0",
		ModelListed: ModelListedUnknown,
	}
	if cfg == nil || !cfg.SystemOneEnabled() {
		res.Skipped = true
		res.Note = "system1 not configured"
		return res
	}
	res.Origin = probeOrigin(cfg.SystemOneBaseURL)
	res.Model = strings.TrimSpace(cfg.SystemOneModel)
	secrets := []string{cfg.SystemOneAPIKey, cfg.OpenAIAPIKey, cfg.GeminiAPIKey, cfg.EmbeddingAPIKey, cfg.TeacherAPIKey}

	proto, err := config.NormalizeSystemOneProtocol(cfg.SystemOneProtocol)
	if err != nil {
		res.Error = redactProbeText(err.Error(), secrets...)
		return res
	}
	if proto == config.SystemOneProtocolJev {
		res.Skipped = true
		res.Note = "healthz probe skipped for external protocol jev"
		return res
	}

	probeClient := buildProbeHTTPClient(httpClient, defaultProbeTimeout, true)
	s1Client, err := NewSystemOneClient(cfg, probeClient)
	if err != nil {
		res.Error = redactProbeText(err.Error(), secrets...)
		return res
	}

	healthCtx, cancel := context.WithTimeout(ctx, defaultProbeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(healthCtx, http.MethodGet, s1Client.HealthURL(), nil)
	if err != nil {
		res.Error = "failed to build system1 healthz request"
		return res
	}
	req.Header.Set("Accept", "application/json")

	start := time.Now()
	resp, err := probeClient.Do(req)
	res.LatencyMS = time.Since(start).Milliseconds()
	if err != nil {
		res.Error = sanitizeProbeTransportError(err, secrets...)
		return res
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	res.Reachable = true
	res.HTTPStatus = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxProbeErrorBodyBytes))
		res.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
		return res
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxProbeResponseBodyBytes))
	if err != nil {
		res.Error = "failed to read system1 healthz response"
		return res
	}
	var health SystemOneHealth
	if err := json.Unmarshal(body, &health); err != nil {
		res.Error = "invalid system1 healthz JSON response"
		return res
	}
	if health.Status != "ok" {
		res.Error = "system1 reported unhealthy status"
		return res
	}
	if strings.TrimSpace(health.ModelID) != "" {
		if strings.EqualFold(strings.TrimSpace(health.ModelID), res.Model) || res.Model == "" {
			res.ModelListed = ModelListedTrue
		} else {
			res.ModelListed = ModelListedFalse
		}
	}
	return res
}
