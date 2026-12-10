package sleep

import (
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	defaultMaxErrorBytes     = 512
	defaultMaxRationaleBytes = 1024

	authSchemesPattern    = `(?:Basic|Bearer|Token|Api-?Key|AWS4-HMAC-SHA256|Digest|OAuth|NTLM|Negotiate)`
	multiParamAuthScheme  = `(?:AWS4-HMAC-SHA256|Digest|OAuth)`
	kvSecretKeyNames      = `api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|id[_-]?token|session[_-]?token|token|secret|password|passwd|passphrase`
	quotedSecretKeyNames  = kvSecretKeyNames + `|authorization|set[_-]?cookie|cookie`
	quotedSecretKeyPrefix = `(?:"[a-z0-9_.-]*(?:` + quotedSecretKeyNames + `)"|'[a-z0-9_.-]*(?:` + quotedSecretKeyNames + `)')`
	redactedTokenPattern  = `\[REDACTED(?:_[A-Z0-9_]+)?\]`
)

var (
	rePEMPrivateKey          = regexp.MustCompile(`(?is)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----`)
	reURLBasicAuth           = regexp.MustCompile(`(?i)([a-z][a-z0-9+.-]*://)([^:/\s@"'` + "`" + `]*):([^@/\s"'` + "`" + `]+)@`)
	reAuthHeaderSingleQuoted = regexp.MustCompile(`(?i)('(?:Proxy-)?Authorization\s*:\s*` + authSchemesPattern + `\s+)(?:\\.|[^'\\\r\n])*(')`)
	reAuthHeaderDoubleQuoted = regexp.MustCompile(`(?i)("(?:Proxy-)?Authorization\s*:\s*` + authSchemesPattern + `\s+)(?:\\.|[^"\\\r\n])*(")`)
	reAuthHeaderMultiParam   = regexp.MustCompile(`(?i)\b((?:Proxy-)?Authorization\s*:\s*` + multiParamAuthScheme + `\s+)(?:` + redactedTokenPattern + `|[A-Za-z0-9_.-]+=(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,"'` + "`" + `\r\n]+)(?:\s*,\s*[A-Za-z0-9_.-]+=(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,"'` + "`" + `\r\n]+))*)`)
	reAuthHeader             = regexp.MustCompile(`(?i)\b((?:Proxy-)?Authorization\s*:\s*` + authSchemesPattern + `\s+)(?:` + redactedTokenPattern + `|[^\s"',;` + "`" + `]+)`)
	reBearerToken            = regexp.MustCompile(`(?i)\bBearer\s+(?:\[REDACTED\]|[A-Za-z0-9._~+/=-]{8,})`)
	reAPIKeyHeader           = regexp.MustCompile(`(?i)\b((?:X-Api-Key|Api-Key|X-Auth-Token|X-Access-Token|X-Secret-Key|X-Secret-Token)\s*:\s*)(?:` + redactedTokenPattern + `|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s"',;` + "`" + `]+)`)
	reCookieHeader           = regexp.MustCompile(`(?im)^((?:set-)?cookie\s*:\s*).*$`)
	reQuotedDoubleVal        = regexp.MustCompile(`(?i)(` + quotedSecretKeyPrefix + `\s*:\s*)"(?:\\.|[^"\\])*"`)
	reQuotedSingleVal        = regexp.MustCompile(`(?i)(` + quotedSecretKeyPrefix + `\s*:\s*)'(?:\\.|[^'\\])*'`)
	reQuotedUnquotedVal      = regexp.MustCompile(`(?i)(` + quotedSecretKeyPrefix + `[ \t]*:[ \t]+)(?:` + redactedTokenPattern + `|[^\s"',;}\]` + "`" + `]+)`)
	reCLISecretFlag          = regexp.MustCompile(`(?i)((?:^|[\s(` + "`" + `'"])--?(?:[a-z0-9_-]*[-_])?(?:password|passwd|passphrase|token|secret|api[-_]?key|access[-_]?key|private[-_]?key)(?:=|\s+))(?:` + redactedTokenPattern + `|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s"';|&)` + "`" + `]+)`)
	reEnvSecret              = regexp.MustCompile(`(?i)\b((?:[A-Z0-9_]*_(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE)|API_?KEY|ACCESS_?KEY|SECRET_?KEY|PRIVATE_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE))[ \t]*=[ \t]*(?:` + redactedTokenPattern + `|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)`)
	reKVSecret               = regexp.MustCompile(`(?i)((?:^|[\s,;({\[` + "`" + `'-])(?:[a-z0-9_.-]*[_-])?(?:` + kvSecretKeyNames + `)[ \t]*:[ \t]+)(?:` + redactedTokenPattern + `|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s"',;}\]` + "`" + `]+)`)
	reKnownPrefix            = regexp.MustCompile(`\b(?:eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{3,}|xox[baprs]-[A-Za-z0-9-]{10,}|xapp-[0-9]-[A-Za-z0-9-]{10,}|sk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{12,}|sk_(?:live|test)_[A-Za-z0-9]{12,}|tvly-[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})`)
)

// RedactSecrets performs best-effort secret masking across prompt text, tool outputs,
// error messages, and loaded skill/memory bodies. Always apply before truncation.
func RedactSecrets(s string) string {
	if s == "" {
		return ""
	}
	out := rePEMPrivateKey.ReplaceAllString(s, "[REDACTED_PRIVATE_KEY]")
	out = reURLBasicAuth.ReplaceAllString(out, `${1}[REDACTED]:[REDACTED]@`)
	out = reAuthHeaderSingleQuoted.ReplaceAllString(out, `${1}[REDACTED]${2}`)
	out = reAuthHeaderDoubleQuoted.ReplaceAllString(out, `${1}[REDACTED]${2}`)
	out = reAuthHeaderMultiParam.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reAuthHeader.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reBearerToken.ReplaceAllString(out, "Bearer [REDACTED]")
	out = reAPIKeyHeader.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reCookieHeader.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reQuotedDoubleVal.ReplaceAllString(out, `${1}"[REDACTED]"`)
	out = reQuotedSingleVal.ReplaceAllString(out, `${1}'[REDACTED]'`)
	out = reQuotedUnquotedVal.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reCLISecretFlag.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reEnvSecret.ReplaceAllString(out, `${1}=[REDACTED]`)
	out = reKVSecret.ReplaceAllString(out, `${1}[REDACTED]`)
	out = reKnownPrefix.ReplaceAllString(out, "[REDACTED_KEY]")
	return out
}

// SanitizeProposedSkillSpec returns a deep-copied skill spec with secrets redacted and whitespace trimmed.
func SanitizeProposedSkillSpec(spec *ProposedSkillSpec) *ProposedSkillSpec {
	if spec == nil {
		return nil
	}
	out := &ProposedSkillSpec{
		Name:                 strings.TrimSpace(RedactSecrets(spec.Name)),
		Description:          strings.TrimSpace(RedactSecrets(spec.Description)),
		Triggers:             make([]string, 0, len(spec.Triggers)),
		Tags:                 make([]string, 0, len(spec.Tags)),
		InstructionsMarkdown: strings.TrimSpace(RedactSecrets(spec.InstructionsMarkdown)),
	}
	for _, raw := range spec.Triggers {
		if t := strings.TrimSpace(RedactSecrets(raw)); t != "" {
			out.Triggers = append(out.Triggers, t)
		}
	}
	for _, raw := range spec.Tags {
		if tg := strings.TrimSpace(RedactSecrets(raw)); tg != "" {
			out.Tags = append(out.Tags, tg)
		}
	}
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
