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
		"Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
		`{"api_key": "super-secret-json-val", "token": "tok-123456"}`,
		"https://alice:hunter2pass@git.example.com/repo.git",
		"Cookie: sessionid=abc123def456",
		"Set-Cookie: sid=xyz987",
		"OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456",
		"tvly-abcdefghijklmnop",
		"ghp_1234567890abcdef1234567890abcdef",
		"AIzaSyDummyKeyValue1234567890abcdef",
		"AKIAIOSFODNN7EXAMPLE",
		"-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA12345\n-----END RSA PRIVATE KEY-----",
	}, "\n")

	redacted := RedactSecrets(input)
	assert.NotContains(t, redacted, "eyJhbGciOi")
	assert.NotContains(t, redacted, "super-secret-json-val")
	assert.NotContains(t, redacted, "tok-123456")
	assert.NotContains(t, redacted, "hunter2pass")
	assert.NotContains(t, redacted, "abc123def456")
	assert.NotContains(t, redacted, "xyz987")
	assert.NotContains(t, redacted, "sk-proj-")
	assert.NotContains(t, redacted, "tvly-abc")
	assert.NotContains(t, redacted, "ghp_1234")
	assert.NotContains(t, redacted, "AIzaSy")
	assert.NotContains(t, redacted, "AKIAIOSFODNN7EXAMPLE")
	assert.NotContains(t, redacted, "MIIEowIBAAKCAQEA12345")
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

	rat := SanitizeRationale("Used tvly-secretkey9999999999 to search " + strings.Repeat("y", 1500), 1024)
	assert.NotContains(t, rat, "tvly-secretkey9999999999")
	assert.LessOrEqual(t, len(rat), 1024)
}
