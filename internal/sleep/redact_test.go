package sleep

import (
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
)

func TestRedactSecrets(t *testing.T) {
	input := strings.Join([]string{
		"Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjMifQ.signature123",
		"Authorization: Basic dXNlcjpzZWNyZXRwYXNz",
		`Authorization: Digest username="alice", realm="example.com", nonce="dcd98b71", response="deadbeefdigest"`,
		`Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20261210/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-date, Signature=deadbeefaws4sig`,
		`curl -H 'Authorization: Digest username="bob", nonce="n1", response="curlSingleDigest"' https://api.example.com`,
		`curl -H "Authorization: AWS4-HMAC-SHA256 Credential=AKIA/1, SignedHeaders=host;x-amz-date, Signature=curlDoubleAws4" https://api.example.com`,
		"X-Api-Key: header-secret-key-987",
		"X-Auth-Token: auth-tok-555",
		`{"api_key": "super-secret-json-val", "token": "tok-123456", "client_secret": "oauth-secret-val", "db_password": "pg-secret-password"}`,
		`{'password': 'pySingleSecret', "password": 'mixedYamlSecret', 'client_secret': "mixedClientSecret", "token": unquotedJsonTok}`,
		"https://alice:hunter2pass@git.example.com/repo.git",
		"postgres://appuser:dbpass123@db.internal:5432/app?sslmode=require",
		"redis://:redispass456@cache.internal:6379/0",
		"Cookie: sessionid=abc123def456",
		"Set-Cookie: sid=xyz987",
		"OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456",
		"PASSWORD=barepassvalue TOKEN=baretokenvalue SECRET=baresecretvalue",
		"psql --password clipassone --api-key=clikeyval --client-secret 'quoted secret'",
		"password: yamlpassval",
		"client_secret: yamlclientsecret",
		"standalone jwt: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VyIjoiYWxpY2UifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
		"slack xoxb-123456789012-1234567890123-abcdefsecret",
		"tvly-abcdefghijklmnop",
		"ghp_1234567890abcdef1234567890abcdef",
		"AIzaSyDummyKeyValue1234567890abcdef",
		"AKIAIOSFODNN7EXAMPLE",
		"-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA12345\n-----END RSA PRIVATE KEY-----",
	}, "\n")

	redacted := RedactSecrets(input)
	for _, secret := range []string{
		"eyJhbGciOi",
		"dXNlcjpzZWNyZXRwYXNz",
		"dcd98b71",
		"deadbeefdigest",
		"aws4_request",
		"deadbeefaws4sig",
		"curlSingleDigest",
		"curlDoubleAws4",
		"header-secret-key-987",
		"auth-tok-555",
		"super-secret-json-val",
		"tok-123456",
		"oauth-secret-val",
		"pg-secret-password",
		"pySingleSecret",
		"mixedYamlSecret",
		"mixedClientSecret",
		"unquotedJsonTok",
		"hunter2pass",
		"dbpass123",
		"redispass456",
		"abc123def456",
		"xyz987",
		"sk-proj-",
		"barepassvalue",
		"baretokenvalue",
		"baresecretvalue",
		"clipassone",
		"clikeyval",
		"quoted secret",
		"yamlpassval",
		"yamlclientsecret",
		"xoxb-123456789012",
		"abcdefsecret",
		"tvly-abc",
		"ghp_1234",
		"AIzaSy",
		"AKIAIOSFODNN7EXAMPLE",
		"MIIEowIBAAKCAQEA12345",
	} {
		assert.NotContains(t, redacted, secret)
	}
	assert.Contains(t, redacted, "PASSWORD=[REDACTED]")
	assert.Contains(t, redacted, "TOKEN=[REDACTED]")
	assert.Contains(t, redacted, "postgres://[REDACTED]:[REDACTED]@db.internal:5432/app")
	assert.Contains(t, redacted, "Authorization: Basic [REDACTED]")
	assert.Contains(t, redacted, "Authorization: Digest [REDACTED]")
	assert.Contains(t, redacted, "Authorization: AWS4-HMAC-SHA256 [REDACTED]")
	assert.Contains(t, redacted, "curl -H 'Authorization: Digest [REDACTED]' https://api.example.com")
	assert.Contains(t, redacted, `curl -H "Authorization: AWS4-HMAC-SHA256 [REDACTED]" https://api.example.com`)
	assert.Contains(t, redacted, "X-Api-Key: [REDACTED]")
	assert.Contains(t, redacted, `"client_secret": "[REDACTED]"`)
	assert.Contains(t, redacted, `'password': '[REDACTED]'`)
	assert.Contains(t, redacted, `"password": '[REDACTED]'`)
	assert.Contains(t, redacted, `'client_secret': "[REDACTED]"`)
	assert.Contains(t, redacted, `"token": [REDACTED]`)
	assert.Contains(t, redacted, "--password [REDACTED]")
	assert.Contains(t, redacted, "--api-key=[REDACTED]")
	assert.Contains(t, redacted, "password: [REDACTED]")

	// Idempotent and avoids false positives on benign counters/flags/URLs.
	assert.Equal(t, redacted, RedactSecrets(redacted))
	benign := strings.Join([]string{
		`{"total_tokens": 1200, "op_key": "abc123", "token_count": 42}`,
		`{'total_tokens': 1200, 'op_key': 'abc123'}`,
		"https://example.com/docs/auth",
		"password:\n  min_length: 12",
		"go test -race ./...",
	}, "\n")
	assert.Equal(t, benign, RedactSecrets(benign))
}

func TestSanitizeProposedSkillSpec(t *testing.T) {
	orig := &ProposedSkillSpec{
		Name:                 "deploy_helper",
		Description:          "Use postgres://user:topsecret@db.internal/app safely",
		Triggers:             []string{"PASSWORD=mysecret", " "},
		Tags:                 []string{"Authorization: Basic abcdef123456"},
		InstructionsMarkdown: "Run curl -H 'X-Api-Key: secret999' or `--token tokval123` with env KEY",
	}
	clean := SanitizeProposedSkillSpec(orig)
	assert.NotNil(t, clean)
	assert.NotContains(t, clean.Description, "topsecret")
	assert.Equal(t, []string{"PASSWORD=[REDACTED]"}, clean.Triggers)
	assert.NotContains(t, clean.Tags[0], "abcdef123456")
	assert.NotContains(t, clean.InstructionsMarkdown, "secret999")
	assert.NotContains(t, clean.InstructionsMarkdown, "tokval123")
	// Original struct is untouched.
	assert.Contains(t, orig.Description, "topsecret")
}

func TestTruncateHeadTail_UTF8Safe(t *testing.T) {
	long := strings.Repeat("Привет мир 🚀 ", 100)
	out := TruncateHeadTail(long, 120)
	assert.True(t, utf8.ValidString(out))
	assert.LessOrEqual(t, len(out), 120)
	assert.Contains(t, out, "...[truncated]...")
}

func TestSanitizeErrorAndRationale(t *testing.T) {
	err := errors.New("request failed with Bearer mysecrettokenvalue12345 and " + strings.Repeat("x", 800))
	san := SanitizeError(err, 512)
	assert.NotContains(t, san, "mysecrettokenvalue12345")
	assert.LessOrEqual(t, len(san), 512)
	assert.True(t, utf8.ValidString(san))

	rat := SanitizeRationale("Used tvly-secretkey9999999999 to search "+strings.Repeat("y", 1500), 1024)
	assert.NotContains(t, rat, "tvly-secretkey9999999999")
	assert.LessOrEqual(t, len(rat), 1024)
}
