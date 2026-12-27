package docker

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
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

func TestIsGoogleRegistryHost(t *testing.T) {
	assert.True(t, isGoogleRegistryHost("gcr.io"))
	assert.True(t, isGoogleRegistryHost("us.gcr.io"))
	assert.True(t, isGoogleRegistryHost("asia-southeast2-docker.pkg.dev"))
	assert.False(t, isGoogleRegistryHost("pkg.dev"))
	assert.False(t, isGoogleRegistryHost("docker.io"))
	assert.False(t, isGoogleRegistryHost("ghcr.io"))
	assert.False(t, isGoogleRegistryHost("notpkg.dev"))
	assert.False(t, isGoogleRegistryHost("evil-gcr.io"))
	assert.False(t, isGoogleRegistryHost("evil@foo.pkg.dev"))
	assert.False(t, isGoogleRegistryHost("evil..pkg.dev"))
	assert.False(t, isGoogleRegistryHost("-bad.pkg.dev"))
	assert.False(t, isGoogleRegistryHost("gcr.io:8080"))
}

func decodeHeader(t *testing.T, header string) registryAuthConfig {
	t.Helper()
	raw, err := base64.URLEncoding.DecodeString(header)
	require.NoError(t, err)
	var cfg registryAuthConfig
	require.NoError(t, json.Unmarshal(raw, &cfg))
	return cfg
}

func TestRegistryAuthHeader_DisabledNonGoogle(t *testing.T) {
	h, err := registryAuthHeader(context.Background(), "", "", "ghcr.io/p/i")
	require.NoError(t, err)
	assert.Empty(t, h)
}

func TestRegistryAuthHeader_AuthField(t *testing.T) {
	enc := base64.StdEncoding.EncodeToString([]byte(`_json_key:{"k":"v"}`))
	authJSON := `{"auths":{"https://asia-southeast2-docker.pkg.dev":{"auth":"` + enc + `"}}}`

	h, err := registryAuthHeader(context.Background(), authJSON, "", "asia-southeast2-docker.pkg.dev/proj/repo/img:tag")
	require.NoError(t, err)
	cfg := decodeHeader(t, h)
	assert.Equal(t, "_json_key", cfg.Username)
	assert.Equal(t, `{"k":"v"}`, cfg.Password)
	assert.Equal(t, "asia-southeast2-docker.pkg.dev", cfg.ServerAddress)
}

func TestRegistryAuthHeader_UsernamePasswordAndToken(t *testing.T) {
	authJSON := `{"auths":{"gcr.io":{"username":"u","password":"p"},"ghcr.io":{"identitytoken":"tok"}}}`

	h, err := registryAuthHeader(context.Background(), authJSON, "", "gcr.io/x/y")
	require.NoError(t, err)
	assert.Equal(t, "u", decodeHeader(t, h).Username)

	h, err = registryAuthHeader(context.Background(), authJSON, "", "ghcr.io/x/y")
	require.NoError(t, err)
	assert.Equal(t, "tok", decodeHeader(t, h).IdentityToken)
}

func TestRegistryAuthHeader_NoMatchAndDockerHubAlias(t *testing.T) {
	authJSON := `{"auths":{"https://index.docker.io/v1/":{"username":"hub","password":"p"}}}`

	h, err := registryAuthHeader(context.Background(), authJSON, "", "ghcr.io/x/y")
	require.NoError(t, err)
	assert.Empty(t, h)

	h, err = registryAuthHeader(context.Background(), authJSON, "", "alpine:latest")
	require.NoError(t, err)
	assert.Equal(t, "hub", decodeHeader(t, h).Username)
}

func TestRegistryAuthHeader_UppercaseSingleLabelHostIsNotDockerHub(t *testing.T) {
	authJSON := `{"auths":{"docker.io":{"username":"hub","password":"p"}}}`
	h, err := registryAuthHeader(context.Background(), authJSON, "", "CORP/app:tag")
	require.NoError(t, err)
	assert.Empty(t, h)
}

func TestRegistryAuthHeader_ConflictingEntriesRejected(t *testing.T) {
	authJSON := `{"auths":{"gcr.io":{"username":"a","password":"1"},"https://gcr.io/v1/":{"username":"b","password":"2"}}}`
	_, err := registryAuthHeader(context.Background(), authJSON, "", "gcr.io/x/y")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "conflicting")
	assert.NotContains(t, err.Error(), "1")
}

func TestRegistryAuthHeader_Errors(t *testing.T) {
	_, err := parseRegistryAuthJSON(`not json`, "gcr.io")
	require.Error(t, err)

	_, err = parseRegistryAuthJSON(`{"auths":{"gcr.io":{"auth":"!!!"}}}`, "gcr.io")
	require.Error(t, err)

	nocolon := base64.StdEncoding.EncodeToString([]byte("nocolon"))
	_, err = parseRegistryAuthJSON(`{"auths":{"gcr.io":{"auth":"`+nocolon+`"}}}`, "gcr.io")
	require.Error(t, err)

	_, err = parseRegistryAuthJSON(`{"auths":{"gcr.io":{}}}`, "gcr.io")
	require.Error(t, err)
}

func TestRegistryAuthHeader_ErrorDoesNotLeakSecret(t *testing.T) {
	_, err := parseRegistryAuthJSON(`{"auths":{"gcr.io":{"auth":"s3cret!!"}}}`, "gcr.io")
	require.Error(t, err)
	assert.NotContains(t, err.Error(), "s3cret")

	_, err = parseRegistryAuthJSON(`{bad "s3cret_payload"`, "gcr.io")
	require.Error(t, err)
	assert.NotContains(t, err.Error(), "s3cret_payload")
}

func TestRegistryAuthHeader_GCEMetadataFallback(t *testing.T) {
	flavorCh := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flavorCh <- r.Header.Get("Metadata-Flavor")
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Metadata-Flavor", "Google")
		_, _ = w.Write([]byte(`{"access_token":"ya29.test-token","expires_in":3599,"token_type":"Bearer"}`))
	}))
	defer srv.Close()

	// Google registry uses metadata token when no explicit auth matches.
	h, err := registryAuthHeader(context.Background(), "", srv.URL, "asia-southeast2-docker.pkg.dev/proj/repo/img:tag")
	require.NoError(t, err)
	select {
	case flavor := <-flavorCh:
		assert.Equal(t, "Google", flavor)
	default:
		t.Fatal("expected metadata server to be queried")
	}
	cfg := decodeHeader(t, h)
	assert.Equal(t, "oauth2accesstoken", cfg.Username)
	assert.Equal(t, "ya29.test-token", cfg.Password)
	assert.Equal(t, "asia-southeast2-docker.pkg.dev", cfg.ServerAddress)

	// Non-Google registry must NEVER query metadata server.
	h, err = registryAuthHeader(context.Background(), "", srv.URL, "ghcr.io/org/img:tag")
	require.NoError(t, err)
	assert.Empty(t, h)
	assert.Empty(t, flavorCh)

	// Explicit SANDBOX_REGISTRY_AUTH takes precedence over metadata server.
	authJSON := `{"auths":{"asia-southeast2-docker.pkg.dev":{"username":"explicit","password":"secret"}}}`
	h, err = registryAuthHeader(context.Background(), authJSON, srv.URL, "asia-southeast2-docker.pkg.dev/proj/repo/img:tag")
	require.NoError(t, err)
	assert.Empty(t, flavorCh)
	assert.Equal(t, "explicit", decodeHeader(t, h).Username)
}

func TestRegistryAuthHeader_GCEMetadataSecurityAndErrors(t *testing.T) {
	t.Run("missing response flavor header rejected", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"ya29.bad"}`))
		}))
		defer srv.Close()

		_, err := fetchGCEMetadataAuth(context.Background(), srv.URL, "gcr.io")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "Metadata-Flavor")
	})

	t.Run("redirect rejected", func(t *testing.T) {
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Error("metadata redirect must not be followed")
		}))
		defer target.Close()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, target.URL, http.StatusFound)
		}))
		defer srv.Close()

		_, err := fetchGCEMetadataAuth(context.Background(), srv.URL, "gcr.io")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "status 302")
	})

	t.Run("oversized response rejected", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Metadata-Flavor", "Google")
			_, _ = w.Write([]byte(`{"access_token":"` + strings.Repeat("a", gceMetadataMaxResponseBytes+1) + `"}`))
		}))
		defer srv.Close()

		_, err := fetchGCEMetadataAuth(context.Background(), srv.URL, "gcr.io")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "size limit")
	})

	t.Run("malformed response rejected", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Metadata-Flavor", "Google")
			_, _ = w.Write([]byte(`not json`))
		}))
		defer srv.Close()

		_, err := fetchGCEMetadataAuth(context.Background(), srv.URL, "gcr.io")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "parse")
	})

	t.Run("proxy env bypassed", func(t *testing.T) {
		t.Setenv("HTTP_PROXY", "http://127.0.0.1:1")
		t.Setenv("NO_PROXY", "")
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Metadata-Flavor", "Google")
			_, _ = w.Write([]byte(`{"access_token":"ya29.direct"}`))
		}))
		defer srv.Close()

		h, err := fetchGCEMetadataAuth(context.Background(), srv.URL, "gcr.io")
		require.NoError(t, err)
		assert.Equal(t, "ya29.direct", decodeHeader(t, h).Password)
	})
}

func TestRegistryAuthHeader_GCEMetadataUnavailableFallsBack(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	h, err := registryAuthHeader(context.Background(), "", srv.URL, "asia-southeast2-docker.pkg.dev/proj/repo/img:tag")
	require.NoError(t, err)
	assert.Empty(t, h)
}
