package sleep

import (
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	defaultMaxErrorBytes     = 512
	defaultMaxRationaleBytes = 1024
)

var (
	rePEMPrivateKey = regexp.MustCompile(`(?is)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----`)
	reBearerToken   = regexp.MustCompile(`(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}`)
	reURLBasicAuth  = regexp.MustCompile(`(?i)(https?://)([^:/\s@]+):([^@/\s]+)@`)
	reCookieHeader  = regexp.MustCompile(`(?im)^((?:set-)?cookie\s*:\s*).*$`)
	reJSONSecret    = regexp.MustCompile(`(?i)("(?:api_?key|access_?token|refresh_?token|auth_?token|token|secret|password|passwd|private_?key|authorization|cookie|set_cookie)"\s*:\s*)"(?:\\.|[^"\\])*"`)
	reEnvSecret     = regexp.MustCompile(`(?i)\b([A-Z0-9_]*(?:_KEY|_TOKEN|_SECRET|_PASSWORD|_PASSWD))\s*=\s*(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)`)
	reKnownPrefix   = regexp.MustCompile(`\b(?:sk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{12,}|tvly-[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b`)
)

// RedactSecrets performs best-effort secret masking across prompt text, tool outputs,
// error messages, and loaded skill/memory bodies. Always apply before truncation.
func RedactSecrets(s string) string {
	if s == "" {
		return ""
	}
	out := rePEMPrivateKey.ReplaceAllString(s, "[REDACTED_PRIVATE_KEY]")
	out = reURLBasicAuth.ReplaceAllString(out, `${1}[REDACTED]:[REDACTED]@`)
	out = reBearerToken.ReplaceAllString(out, "Bearer [REDACTED]")
	out = reCookieHeader.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reJSONSecret.ReplaceAllString(out, `${1}"[REDACTED]"`)
	out = reEnvSecret.ReplaceAllString(out, `${1}=[REDACTED]`)
	out = reKnownPrefix.ReplaceAllString(out, "[REDACTED_KEY]")
	return out
}

// TruncateHeadTail truncates s at valid UTF-8 boundaries to fit within maxBytes,
// preserving both the beginning and ending context when truncated.
func TruncateHeadTail(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	const marker = "\n...[truncated]...\n"
	if maxBytes <= len(marker)+8 {
		return truncateUTF8(s, maxBytes)
	}
	avail := maxBytes - len(marker)
	headBudget := avail / 2
	tailBudget := avail - headBudget

	head := truncateUTF8(s, headBudget)
	tail := truncateTailUTF8(s, tailBudget)
	return head + marker + tail
}

func truncateUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

func truncateTailUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	start := len(s) - maxBytes
	for start < len(s) && !utf8.RuneStart(s[start]) {
		start++
	}
	return s[start:]
}

// SanitizeError redacts secrets and bounds an error message to maxBytes (default 512).
func SanitizeError(err error, maxBytes int) string {
	if err == nil {
		return ""
	}
	if maxBytes <= 0 {
		maxBytes = defaultMaxErrorBytes
	}
	redacted := strings.TrimSpace(RedactSecrets(err.Error()))
	return truncateUTF8(redacted, maxBytes)
}

// SanitizeRationale redacts secrets and bounds a proposer rationale to maxBytes (default 1024).
func SanitizeRationale(s string, maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = defaultMaxRationaleBytes
	}
	redacted := strings.TrimSpace(RedactSecrets(s))
	return truncateUTF8(redacted, maxBytes)
}
