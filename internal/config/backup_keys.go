package config

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"strings"
)

const (
	// BackupKeyLen is the required byte length for BOBB v2 AES-256 master keys.
	BackupKeyLen = 32
	// BackupKeyIDLen is the byte length of a truncated deterministic key identifier (kid).
	BackupKeyIDLen = 16
	// MaxBackupDecryptionKeys is the maximum number of historical decryption keys in rotation.
	MaxBackupDecryptionKeys = 8
	// MaxBackupKeep is the maximum number of retained backup generations in manifest.bobb.
	MaxBackupKeep = 1000
	// MaxBackupKeyFileBytes bounds key file reads from *_FILE variables.
	MaxBackupKeyFileBytes int64 = 64 << 10

	backupKeyIDDomain = "bob/backup/v2/kid"
)

// BackupKey holds a validated 32-byte master key and its deterministic 16-byte kid.
type BackupKey struct {
	ID  [BackupKeyIDLen]byte
	Key [BackupKeyLen]byte `json:"-"`
}

// IDHex returns the lowercase 32-character hex encoding of the key identifier.
func (k BackupKey) IDHex() string {
	return hex.EncodeToString(k.ID[:])
}

// String implements fmt.Stringer without exposing key material.
func (k BackupKey) String() string {
	return fmt.Sprintf("BackupKey(kid=%s)", k.IDHex())
}

// GoString implements fmt.GoStringer without exposing key material.
func (k BackupKey) GoString() string {
	return k.String()
}

// LogValue implements slog.LogValuer without exposing key material.
func (k BackupKey) LogValue() slog.Value {
	return slog.StringValue("kid:" + k.IDHex())
}

// BackupKeyring holds the active encryption/decryption key and optional historical keys.
type BackupKeyring struct {
	Active     BackupKey   `json:"-"`
	HasActive  bool        `json:"-"`
	Decryption []BackupKey `json:"-"`
}

// Lookup finds a key matching id in the active key or historical decryption keyring.
func (kr *BackupKeyring) Lookup(id [BackupKeyIDLen]byte) (BackupKey, bool) {
	if kr == nil {
		return BackupKey{}, false
	}
	if kr.HasActive && subtle.ConstantTimeCompare(kr.Active.ID[:], id[:]) == 1 {
		return kr.Active, true
	}
	for _, k := range kr.Decryption {
		if subtle.ConstantTimeCompare(k.ID[:], id[:]) == 1 {
			return k, true
		}
	}
	return BackupKey{}, false
}

// ComputeBackupKeyID derives the deterministic 16-byte kid for a master key.
func ComputeBackupKeyID(key []byte) [BackupKeyIDLen]byte {
	h := sha256.New()
	_, _ = h.Write([]byte(backupKeyIDDomain))
	_, _ = h.Write(key)
	sum := h.Sum(nil)
	var id [BackupKeyIDLen]byte
	copy(id[:], sum[:BackupKeyIDLen])
	return id
}

func readKeyFileContents(f *os.File, path, envName string) (string, error) {
	data, err := io.ReadAll(io.LimitReader(f, MaxBackupKeyFileBytes+1))
	if err != nil {
		return "", fmt.Errorf("failed to read %s file %q: %w", envName, path, err)
	}
	if int64(len(data)) > MaxBackupKeyFileBytes {
		return "", fmt.Errorf("%s file %q exceeds %d byte limit", envName, path, MaxBackupKeyFileBytes)
	}
	s := string(data)
	if strings.HasSuffix(s, "\r\n") {
		s = strings.TrimSuffix(s, "\r\n")
	} else {
		s = strings.TrimSuffix(s, "\n")
	}
	return s, nil
}

func parseBackupKey(raw, label string) (BackupKey, error) {
	if raw == "" {
		return BackupKey{}, fmt.Errorf("%s cannot be empty", label)
	}
	if strings.ContainsAny(raw, "\r\n") {
		return BackupKey{}, fmt.Errorf("%s must not contain newline characters", label)
	}

	decoded, err := base64.StdEncoding.Strict().DecodeString(raw)
	if err != nil {
		return BackupKey{}, fmt.Errorf("%s must be valid standard padded base64", label)
	}
	defer clear(decoded)

	if len(decoded) != BackupKeyLen {
		return BackupKey{}, fmt.Errorf("%s must decode to %d bytes, got %d", label, BackupKeyLen, len(decoded))
	}

	var zero [BackupKeyLen]byte
	if subtle.ConstantTimeCompare(decoded, zero[:]) == 1 {
		return BackupKey{}, fmt.Errorf("%s must not be all zeros", label)
	}

	var out BackupKey
	copy(out.Key[:], decoded)
	out.ID = ComputeBackupKeyID(decoded)
	return out, nil
}

func parseBackupDecryptionKeys(rawJSON string) ([]BackupKey, error) {
	dec := json.NewDecoder(strings.NewReader(rawJSON))
	var rawList []string
	if err := dec.Decode(&rawList); err != nil {
		return nil, fmt.Errorf("BACKUP_DECRYPTION_KEYS must be a JSON array of base64 key strings")
	}
	if rawList == nil {
		return nil, fmt.Errorf("BACKUP_DECRYPTION_KEYS must be a JSON array of base64 key strings")
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, fmt.Errorf("BACKUP_DECRYPTION_KEYS contains trailing JSON data")
	}
	if len(rawList) > MaxBackupDecryptionKeys {
		return nil, fmt.Errorf("BACKUP_DECRYPTION_KEYS supports at most %d keys, got %d", MaxBackupDecryptionKeys, len(rawList))
	}

	keys := make([]BackupKey, 0, len(rawList))
	for i, s := range rawList {
		k, err := parseBackupKey(s, fmt.Sprintf("BACKUP_DECRYPTION_KEYS[%d]", i))
		if err != nil {
			return nil, err
		}
		keys = append(keys, k)
	}
	return keys, nil
}

func validateKeyringCollisions(kr *BackupKeyring) error {
	if kr == nil {
		return nil
	}
	seen := make([]BackupKey, 0, len(kr.Decryption)+1)
	if kr.HasActive {
		seen = append(seen, kr.Active)
	}
	for _, k := range kr.Decryption {
		for _, prev := range seen {
			if subtle.ConstantTimeCompare(k.Key[:], prev.Key[:]) == 1 {
				return fmt.Errorf("duplicate backup encryption key in keyring (kid=%s)", k.IDHex())
			}
			if subtle.ConstantTimeCompare(k.ID[:], prev.ID[:]) == 1 {
				return fmt.Errorf("backup key ID (kid) collision detected (kid=%s)", k.IDHex())
			}
		}
		seen = append(seen, k)
	}
	return nil
}

// LoadBackupKeyring parses and validates configured active and historical backup keys.
// Returns (nil, nil) when no backup key configuration fields are set.
func (c *Config) LoadBackupKeyring() (*BackupKeyring, error) {
	if c == nil {
		return nil, errors.New("config is nil")
	}
	if c.BackupEncryptionKey != "" && c.BackupEncryptionKeyFile != "" {
		return nil, errors.New("BACKUP_ENCRYPTION_KEY and BACKUP_ENCRYPTION_KEY_FILE are mutually exclusive")
	}
	if c.BackupDecryptionKeys != "" && c.BackupDecryptionKeysFile != "" {
		return nil, errors.New("BACKUP_DECRYPTION_KEYS and BACKUP_DECRYPTION_KEYS_FILE are mutually exclusive")
	}

	kr := &BackupKeyring{}

	if c.BackupEncryptionKey != "" {
		k, err := parseBackupKey(c.BackupEncryptionKey, "BACKUP_ENCRYPTION_KEY")
		if err != nil {
			return nil, err
		}
		kr.Active = k
		kr.HasActive = true
	} else if c.BackupEncryptionKeyFile != "" {
		raw, err := readPrivateKeyFile(c.BackupEncryptionKeyFile, "BACKUP_ENCRYPTION_KEY_FILE")
		if err != nil {
			return nil, err
		}
		k, err := parseBackupKey(raw, "BACKUP_ENCRYPTION_KEY_FILE")
		if err != nil {
			return nil, err
		}
		kr.Active = k
		kr.HasActive = true
	}

	if c.BackupDecryptionKeys != "" {
		keys, err := parseBackupDecryptionKeys(c.BackupDecryptionKeys)
		if err != nil {
			return nil, err
		}
		kr.Decryption = keys
	} else if c.BackupDecryptionKeysFile != "" {
		raw, err := readPrivateKeyFile(c.BackupDecryptionKeysFile, "BACKUP_DECRYPTION_KEYS_FILE")
		if err != nil {
			return nil, err
		}
		keys, err := parseBackupDecryptionKeys(raw)
		if err != nil {
			return nil, err
		}
		kr.Decryption = keys
	}

	if !kr.HasActive && len(kr.Decryption) == 0 {
		return nil, nil
	}
	if err := validateKeyringCollisions(kr); err != nil {
		return nil, err
	}
	return kr, nil
}

// ValidateBackupEncryption validates backup key material and populates BackupKeyring.
func (c *Config) ValidateBackupEncryption() error {
	kr, err := c.LoadBackupKeyring()
	if err != nil {
		return err
	}
	if c.S3Enabled() {
		if kr == nil || !kr.HasActive {
			return errors.New("BACKUP_ENCRYPTION_KEY (or BACKUP_ENCRYPTION_KEY_FILE) is required when S3 backup is enabled")
		}
		if c.BackupAllowLegacyV1 && strings.TrimSpace(c.Secret) == "" {
			return errors.New("SECRET (or AUTH_SECRET) is required when BACKUP_ALLOW_LEGACY_V1 is enabled")
		}
	}
	c.BackupKeyring = kr
	return nil
}
