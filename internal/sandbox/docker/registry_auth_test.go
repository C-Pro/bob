package docker

import (
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestImageRegistryHost(t *testing.T) {
	cases := map[string]string{
		"ubuntu:24.04":     "docker.io",
		"library/ubuntu":   "docker.io",
		"myorg/app:1":      "docker.io",
		"localhost/app":    "localhost",
		"localhost:5000/a": "localhost:5000",
		"gcr.io/p/i:tag":   "gcr.io",
		"Asia-SoutheAST2-docker.pkg.dev/p/r/i@sha256:abc": "asia-southeast2-docker.pkg.dev",
		"index.docker.io/library/alpine":                  "docker.io",
		"CORP/app:tag":                                    "corp",
	}
	for image, want := range cases {
		assert.Equal(t, want, imageRegistryHost(image), image)
	}
}

func writeAuthFile(t *testing.T, content string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "config.json")
	require.NoError(t, os.WriteFile(p, []byte(content), 0o600))
	return p
}

func decodeHeader(t *testing.T, header string) registryAuthConfig {
	t.Helper()
	raw, err := base64.URLEncoding.DecodeString(header)
	require.NoError(t, err)
	var cfg registryAuthConfig
	require.NoError(t, json.Unmarshal(raw, &cfg))
	return cfg
}

func TestRegistryAuthHeader_Disabled(t *testing.T) {
	h, err := registryAuthHeader("", "gcr.io/p/i")
	require.NoError(t, err)
	assert.Empty(t, h)
}

func TestRegistryAuthHeader_AuthField(t *testing.T) {
	enc := base64.StdEncoding.EncodeToString([]byte("_json_key:{\"k\":\"v\"}"))
	p := writeAuthFile(t, `{"auths":{"https://asia-southeast2-docker.pkg.dev":{"auth":"`+enc+`"}}}`)

	h, err := registryAuthHeader(p, "asia-southeast2-docker.pkg.dev/proj/repo/img:tag")
	require.NoError(t, err)
	cfg := decodeHeader(t, h)
	assert.Equal(t, "_json_key", cfg.Username)
	assert.Equal(t, `{"k":"v"}`, cfg.Password)
	assert.Equal(t, "asia-southeast2-docker.pkg.dev", cfg.ServerAddress)
}

func TestRegistryAuthHeader_UsernamePasswordAndToken(t *testing.T) {
	p := writeAuthFile(t, `{"auths":{"gcr.io":{"username":"u","password":"p"},"ghcr.io":{"identitytoken":"tok"}}}`)

	h, err := registryAuthHeader(p, "gcr.io/x/y")
	require.NoError(t, err)
	assert.Equal(t, "u", decodeHeader(t, h).Username)

	h, err = registryAuthHeader(p, "ghcr.io/x/y")
	require.NoError(t, err)
	assert.Equal(t, "tok", decodeHeader(t, h).IdentityToken)
}

func TestRegistryAuthHeader_NoMatchAndDockerHubAlias(t *testing.T) {
	p := writeAuthFile(t, `{"auths":{"https://index.docker.io/v1/":{"username":"hub","password":"p"}}}`)

	h, err := registryAuthHeader(p, "gcr.io/x/y")
	require.NoError(t, err)
	assert.Empty(t, h)

	h, err = registryAuthHeader(p, "alpine:latest")
	require.NoError(t, err)
	assert.Equal(t, "hub", decodeHeader(t, h).Username)
}

func TestRegistryAuthHeader_Errors(t *testing.T) {
	_, err := registryAuthHeader(filepath.Join(t.TempDir(), "missing.json"), "gcr.io/x")
	require.Error(t, err)

	_, err = registryAuthHeader(writeAuthFile(t, `not json`), "gcr.io/x")
	require.Error(t, err)

	_, err = registryAuthHeader(writeAuthFile(t, `{"auths":{"gcr.io":{"auth":"!!!"}}}`), "gcr.io/x")
	require.Error(t, err)

	nocolon := base64.StdEncoding.EncodeToString([]byte("nocolon"))
	_, err = registryAuthHeader(writeAuthFile(t, `{"auths":{"gcr.io":{"auth":"`+nocolon+`"}}}`), "gcr.io/x")
	require.Error(t, err)

	_, err = registryAuthHeader(writeAuthFile(t, `{"auths":{"gcr.io":{}}}`), "gcr.io/x")
	require.Error(t, err)
}

func TestRegistryAuthHeader_ErrorDoesNotLeakSecret(t *testing.T) {
	p := writeAuthFile(t, `{"auths":{"gcr.io":{"auth":"s3cret!!"}}}`)
	_, err := registryAuthHeader(p, "gcr.io/x")
	require.Error(t, err)
	assert.NotContains(t, err.Error(), "s3cret")
}

func TestRegistryAuthHeader_UppercaseSingleLabelHostIsNotDockerHub(t *testing.T) {
	p := writeAuthFile(t, `{"auths":{"docker.io":{"username":"hub","password":"p"}}}`)
	h, err := registryAuthHeader(p, "CORP/app:tag")
	require.NoError(t, err)
	assert.Empty(t, h)
}

func TestRegistryAuthHeader_ConflictingEntriesRejected(t *testing.T) {
	p := writeAuthFile(t, `{"auths":{"gcr.io":{"username":"a","password":"1"},"https://gcr.io/v1/":{"username":"b","password":"2"}}}`)
	_, err := registryAuthHeader(p, "gcr.io/x/y")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "conflicting")
	assert.NotContains(t, err.Error(), "1")
}
