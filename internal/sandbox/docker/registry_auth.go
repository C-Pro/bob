package docker

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
)

const dockerHubHost = "docker.io"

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

// registryAuthHeader builds the base64url-encoded X-Registry-Auth header value for
// the registry hosting image, reading credentials from a Docker config.json-style
// file. It returns an empty string when no file is configured or no credentials
// match the image's registry.
func registryAuthHeader(authFile, image string) (string, error) {
	authFile = strings.TrimSpace(authFile)
	if authFile == "" {
		return "", nil
	}
	data, err := os.ReadFile(authFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("registry auth file %q does not exist", authFile)
		}
		return "", fmt.Errorf("failed to read registry auth file: %w", err)
	}
	var parsed registryAuthFile
	if err := json.Unmarshal(data, &parsed); err != nil {
		return "", fmt.Errorf("failed to parse registry auth file %q: %w", authFile, err)
	}

	host := imageRegistryHost(image)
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
		return "", fmt.Errorf("registry auth file has %d conflicting entries for %s", len(matched), host)
	}

	cfg, err := matched[0].toAuthConfig(host)
	if err != nil {
		return "", fmt.Errorf("invalid registry credentials for %s: %w", host, err)
	}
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
