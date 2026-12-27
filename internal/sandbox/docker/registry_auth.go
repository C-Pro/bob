package docker

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"
)

const (
	dockerHubHost               = "docker.io"
	defaultGCEMetadataTokenURL  = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
	gceMetadataTimeout          = 2 * time.Second
	gceMetadataMaxResponseBytes = 16 * 1024
)

type registryAuthEntry struct {
	Auth          string `json:"auth"`
	Username      string `json:"username"`
	Password      string `json:"password"`
	IdentityToken string `json:"identitytoken"`
}

type registryAuthFile struct {
	Auths map[string]registryAuthEntry `json:"auths"`
}

type registryAuthConfig struct {
	Username      string `json:"username,omitempty"`
	Password      string `json:"password,omitempty"`
	IdentityToken string `json:"identitytoken,omitempty"`
	ServerAddress string `json:"serveraddress,omitempty"`
}

// imageRegistryHost returns the normalized registry host of an image reference.
func imageRegistryHost(image string) string {
	image = strings.TrimSpace(image)
	slash := strings.Index(image, "/")
	if slash < 0 {
		return dockerHubHost
	}
	first := image[:slash]
	if first == "localhost" || strings.ContainsAny(first, ".:") || strings.ToLower(first) != first {
		return normalizeRegistryHost(first)
	}
	return dockerHubHost
}

func normalizeRegistryHost(key string) string {
	key = strings.ToLower(strings.TrimSpace(key))
	key = strings.TrimPrefix(key, "https://")
	key = strings.TrimPrefix(key, "http://")
	if i := strings.Index(key, "/"); i >= 0 {
		key = key[:i]
	}
	switch key {
	case "index.docker.io", "registry-1.docker.io", "registry.hub.docker.com":
		return dockerHubHost
	}
	return key
}

// isGoogleRegistryHost reports whether host is a valid Google Container Registry or
// Artifact Registry hostname eligible for GCE metadata server credentials.
func isGoogleRegistryHost(host string) bool {
	if !isValidRegistryDNSName(host) {
		return false
	}
	return host == "gcr.io" ||
		strings.HasSuffix(host, ".gcr.io") ||
		strings.HasSuffix(host, ".pkg.dev")
}

func isValidRegistryDNSName(host string) bool {
	if host == "" || len(host) > 253 {
		return false
	}
	labels := strings.Split(host, ".")
	for _, label := range labels {
		if label == "" || len(label) > 63 {
			return false
		}
		if label[0] == '-' || label[len(label)-1] == '-' {
			return false
		}
		for i := 0; i < len(label); i++ {
			c := label[i]
			isLower := c >= 'a' && c <= 'z'
			isDigit := c >= '0' && c <= '9'
			if !isLower && !isDigit && c != '-' {
				return false
			}
		}
	}
	return true
}

// registryAuthHeader builds the base64url-encoded X-Registry-Auth header value for
// the registry hosting image. It checks explicit authJSON (Docker config.json format)
// first. When no explicit entry matches and the image is hosted on a Google registry,
// it falls back to the GCE instance metadata server token when reachable.
func registryAuthHeader(ctx context.Context, authJSON, metadataURL, image string) (string, error) {
	host := imageRegistryHost(image)

	header, err := parseRegistryAuthJSON(authJSON, host)
	if err != nil {
		return "", err
	}
	if header != "" {
		return header, nil
	}

	if !isGoogleRegistryHost(host) {
		return "", nil
	}

	if strings.TrimSpace(metadataURL) == "" {
		metadataURL = defaultGCEMetadataTokenURL
	}
	tokenHeader, err := fetchGCEMetadataAuth(ctx, metadataURL, host)
	if err != nil {
		slog.Debug("GCE metadata registry auth unavailable, continuing without auth header", "host", host, "reason", err.Error())
		return "", nil
	}
	return tokenHeader, nil
}

func parseRegistryAuthJSON(authJSON, host string) (string, error) {
	authJSON = strings.TrimSpace(authJSON)
	if authJSON == "" {
		return "", nil
	}
	var parsed registryAuthFile
	if err := json.Unmarshal([]byte(authJSON), &parsed); err != nil {
		return "", errors.New("failed to parse SANDBOX_REGISTRY_AUTH JSON")
	}

	var matched []registryAuthEntry
	for key, entry := range parsed.Auths {
		if normalizeRegistryHost(key) == host {
			matched = append(matched, entry)
		}
	}
	switch len(matched) {
	case 0:
		return "", nil
	case 1:
	default:
		return "", fmt.Errorf("registry auth config has %d conflicting entries for %s", len(matched), host)
	}

	cfg, err := matched[0].toAuthConfig(host)
	if err != nil {
		return "", fmt.Errorf("invalid registry credentials for %s: %w", host, err)
	}
	return encodeAuthConfig(cfg)
}

func fetchGCEMetadataAuth(ctx context.Context, metadataURL, host string) (string, error) {
	reqCtx, cancel := context.WithTimeout(ctx, gceMetadataTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, metadataURL, nil)
	if err != nil {
		return "", errors.New("failed to build metadata token request")
	}
	req.Header.Set("Metadata-Flavor", "Google")

	transport := &http.Transport{
		Proxy: nil,
	}
	defer transport.CloseIdleConnections()

	client := &http.Client{
		Transport: transport,
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := client.Do(req)
	if err != nil {
		return "", errors.New("metadata server unreachable")
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("metadata server returned status %d", resp.StatusCode)
	}
	if resp.Header.Get("Metadata-Flavor") != "Google" {
		return "", errors.New("metadata server response missing Metadata-Flavor: Google header")
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, gceMetadataMaxResponseBytes+1))
	if err != nil {
		return "", errors.New("failed to read metadata token response")
	}
	if len(body) > gceMetadataMaxResponseBytes {
		return "", errors.New("metadata token response exceeds size limit")
	}

	var tok struct {
		AccessToken string `json:"access_token"`
	}
	if err := json.Unmarshal(body, &tok); err != nil {
		return "", errors.New("failed to parse metadata token response")
	}
	if strings.TrimSpace(tok.AccessToken) == "" {
		return "", errors.New("metadata token response missing access_token")
	}

	return encodeAuthConfig(registryAuthConfig{
		Username:      "oauth2accesstoken",
		Password:      tok.AccessToken,
		ServerAddress: host,
	})
}

func encodeAuthConfig(cfg registryAuthConfig) (string, error) {
	payload, err := json.Marshal(cfg)
	if err != nil {
		return "", fmt.Errorf("failed to encode registry credentials: %w", err)
	}
	return base64.URLEncoding.EncodeToString(payload), nil
}

func (e registryAuthEntry) toAuthConfig(host string) (registryAuthConfig, error) {
	cfg := registryAuthConfig{ServerAddress: host}
	if e.IdentityToken != "" {
		cfg.IdentityToken = e.IdentityToken
		return cfg, nil
	}
	if e.Username != "" || e.Password != "" {
		cfg.Username, cfg.Password = e.Username, e.Password
		return cfg, nil
	}
	if e.Auth == "" {
		return cfg, errors.New("entry has no credentials")
	}
	decoded, err := base64.StdEncoding.DecodeString(e.Auth)
	if err != nil {
		return cfg, errors.New("auth field is not valid base64")
	}
	user, pass, ok := strings.Cut(string(decoded), ":")
	if !ok {
		return cfg, errors.New("auth field must decode to username:password")
	}
	cfg.Username, cfg.Password = user, pass
	return cfg, nil
}
