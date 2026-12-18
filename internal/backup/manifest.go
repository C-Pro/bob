package backup

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/google/uuid"
)

const (
	ManifestVersion  = 1
	ManifestFile     = "manifest.json"
	ManifestVersion2 = 2
	ManifestFileV2   = "manifest.bobb"

	MaxManifestGens      = config.MaxBackupKeep
	MaxManifestDBsPerGen = 10000
)

// DBBackupEntry holds metadata for a single legacy v1 database's latest backup.
type DBBackupEntry struct {
	Key       string    `json:"key"`
	Timestamp time.Time `json:"timestamp"`
	Size      int64     `json:"size"`
}

// Manifest tracks legacy v1 backup state in object storage.
type Manifest struct {
	Version   int                      `json:"version"`
	UpdatedAt time.Time                `json:"updated_at"`
	Databases map[string]DBBackupEntry `json:"databases"`
}

// NewManifest creates an initialized empty legacy v1 Manifest.
func NewManifest() *Manifest {
	return &Manifest{
		Version:   ManifestVersion,
		UpdatedAt: time.Now().UTC(),
		Databases: make(map[string]DBBackupEntry),
	}
}

// DBArtifactV2 records a single database snapshot inside an authenticated ManifestV2 generation.
type DBArtifactV2 struct {
	Name           string `json:"name"`
	ObjectID       string `json:"object_id"`
	PlaintextSize  int64  `json:"plaintext_size"`
	CiphertextSize int64  `json:"ciphertext_size"`
	SHA256         string `json:"sha256"`
}

// GenerationV2 represents a complete backup snapshot across all discovered databases.
type GenerationV2 struct {
	GenerationID string         `json:"generation_id"`
	CreatedAt    time.Time      `json:"created_at"`
	KID          string         `json:"kid"`
	Databases    []DBArtifactV2 `json:"databases"`
}

// ManifestV2 is the authenticated, encrypted v2 backup manifest schema.
type ManifestV2 struct {
	Version           int            `json:"version"`
	Revision          uint64         `json:"revision"`
	UpdatedAt         time.Time      `json:"updated_at"`
	CurrentGeneration string         `json:"current_generation"`
	Generations       []GenerationV2 `json:"generations"`
}

// FetchedManifestV2 holds the result of fetching and authenticating manifest.bobb.
type FetchedManifestV2 struct {
	Manifest *ManifestV2
	Header   HeaderV2
	ETag     string
	Found    bool
}

func isCanonicalUUIDv4(s string) (uuid.UUID, error) {
	if len(s) != 36 {
		return uuid.Nil, fmt.Errorf("invalid UUIDv4 length %d", len(s))
	}
	id, err := uuid.Parse(s)
	if err != nil {
		return uuid.Nil, fmt.Errorf("invalid UUIDv4: %w", err)
	}
	if s != id.String() {
		return uuid.Nil, fmt.Errorf("UUIDv4 must be canonical lowercase")
	}
	if id.Version() != 4 || id.Variant() != uuid.RFC4122 {
		return uuid.Nil, fmt.Errorf("UUID must be RFC4122 v4")
	}
	return id, nil
}

func isLowerHex(s string, expectedLen int) bool {
	if len(s) != expectedLen {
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

// ObjectKeyV2 returns the opaque S3 object key for a v2 database snapshot.
func ObjectKeyV2(prefix, generationID, objectID string) string {
	return prefix + "v2/" + generationID + "/" + objectID + ".bk"
}

// Validate enforces all ManifestV2 schema, ordering, UUIDv4, DB name, and digest invariants.
func (m *ManifestV2) Validate() error {
	if m == nil {
		return fmt.Errorf("backup: manifest is nil")
	}
	if m.Version != ManifestVersion2 {
		return fmt.Errorf("backup: unsupported manifest version %d", m.Version)
	}
	if m.Revision < 1 {
		return fmt.Errorf("backup: manifest revision must be >= 1, got %d", m.Revision)
	}
	if m.UpdatedAt.IsZero() {
		return fmt.Errorf("backup: manifest updated_at cannot be zero")
	}
	if len(m.Generations) == 0 || len(m.Generations) > MaxManifestGens {
		return fmt.Errorf("backup: manifest generation count %d out of range [1..%d]", len(m.Generations), MaxManifestGens)
	}
	if _, err := isCanonicalUUIDv4(m.CurrentGeneration); err != nil {
		return fmt.Errorf("backup: invalid current_generation: %w", err)
	}
	if m.CurrentGeneration != m.Generations[0].GenerationID {
		return fmt.Errorf("backup: current_generation %q does not match newest generation %q", m.CurrentGeneration, m.Generations[0].GenerationID)
	}

	seenGens := make(map[string]struct{}, len(m.Generations))
	var prevCreated time.Time
	minCipherSize := int64(HeaderV2Len) + 5 + gcmTagLen

	for gi, gen := range m.Generations {
		if _, err := isCanonicalUUIDv4(gen.GenerationID); err != nil {
			return fmt.Errorf("backup: generation[%d] invalid generation_id: %w", gi, err)
		}
		if _, dup := seenGens[gen.GenerationID]; dup {
			return fmt.Errorf("backup: duplicate generation_id %q", gen.GenerationID)
		}
		seenGens[gen.GenerationID] = struct{}{}

		if gen.CreatedAt.IsZero() {
			return fmt.Errorf("backup: generation[%d] created_at cannot be zero", gi)
		}
		if gi > 0 && gen.CreatedAt.After(prevCreated) {
			return fmt.Errorf("backup: generations must be ordered newest-first")
		}
		prevCreated = gen.CreatedAt

		if !isLowerHex(gen.KID, config.BackupKeyIDLen*2) {
			return fmt.Errorf("backup: generation[%d] invalid kid", gi)
		}
		if len(gen.Databases) == 0 || len(gen.Databases) > MaxManifestDBsPerGen {
			return fmt.Errorf("backup: generation[%d] database count %d out of range", gi, len(gen.Databases))
		}

		seenDBs := make(map[string]struct{}, len(gen.Databases))
		seenObjs := make(map[string]struct{}, len(gen.Databases))
		for di, db := range gen.Databases {
			if err := ValidateDBName(db.Name); err != nil {
				return fmt.Errorf("backup: generation[%d].databases[%d]: %w", gi, di, err)
			}
			if _, dup := seenDBs[db.Name]; dup {
				return fmt.Errorf("backup: duplicate database %q in generation %s", db.Name, gen.GenerationID)
			}
			seenDBs[db.Name] = struct{}{}

			if _, err := isCanonicalUUIDv4(db.ObjectID); err != nil {
				return fmt.Errorf("backup: generation[%d].databases[%d] invalid object_id: %w", gi, di, err)
			}
			if _, dup := seenObjs[db.ObjectID]; dup {
				return fmt.Errorf("backup: duplicate object_id %q in generation %s", db.ObjectID, gen.GenerationID)
			}
			seenObjs[db.ObjectID] = struct{}{}

			if db.PlaintextSize <= 0 || db.PlaintextSize > MaxSnapshotBytes {
				return fmt.Errorf("backup: invalid plaintext_size %d for %s", db.PlaintextSize, db.Name)
			}
			if db.CiphertextSize < minCipherSize {
				return fmt.Errorf("backup: invalid ciphertext_size %d for %s", db.CiphertextSize, db.Name)
			}
			if !isLowerHex(db.SHA256, 64) {
				return fmt.Errorf("backup: invalid sha256 for %s", db.Name)
			}
		}
	}
	return nil
}

// EncodeManifestV2 validates, serializes, and encrypts m as a BOBB v2 manifest.bobb payload.
func EncodeManifestV2(activeKey config.BackupKey, m *ManifestV2, salt [16]byte, genID, objID uuid.UUID) ([]byte, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}
	if m.CurrentGeneration != genID.String() {
		return nil, fmt.Errorf("backup: manifest header generation_id mismatch")
	}
	if m.Generations[0].KID != activeKey.IDHex() {
		return nil, fmt.Errorf("backup: newest generation kid does not match active key")
	}

	plain, err := json.Marshal(m)
	if err != nil {
		return nil, fmt.Errorf("backup: failed to marshal v2 manifest: %w", err)
	}
	if int64(len(plain)) > MaxManifestBytes {
		return nil, fmt.Errorf("backup: marshaled manifest exceeds %d byte limit", MaxManifestBytes)
	}

	hdr, err := NewHeaderV2(ArtifactManifest, activeKey.ID, salt, genID, objID)
	if err != nil {
		return nil, err
	}
	ct, err := EncryptBytesV2(activeKey, hdr, ManifestFileV2, plain)
	if err != nil {
		return nil, err
	}
	if int64(len(ct)) > MaxManifestBytes {
		return nil, fmt.Errorf("backup: encrypted manifest exceeds %d byte limit", MaxManifestBytes)
	}
	return ct, nil
}

// DecodeManifestV2 decrypts, strictly parses, and validates an encrypted manifest.bobb payload.
func DecodeManifestV2(data []byte, keyring *config.BackupKeyring) (*ManifestV2, HeaderV2, error) {
	if int64(len(data)) > MaxManifestBytes {
		return nil, HeaderV2{}, fmt.Errorf("backup: encrypted manifest exceeds %d byte limit", MaxManifestBytes)
	}
	plain, hdr, err := DecryptBytesV2(data, keyring, ManifestFileV2, MaxManifestBytes)
	if err != nil {
		return nil, HeaderV2{}, err
	}
	if hdr.ArtifactType != ArtifactManifest || hdr.Compression != CompressionNone {
		return nil, HeaderV2{}, fmt.Errorf("backup: invalid header type/compression for manifest")
	}

	if err := checkNoDuplicateJSONKeys(plain); err != nil {
		return nil, HeaderV2{}, fmt.Errorf("backup: invalid v2 manifest JSON: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(plain))
	dec.DisallowUnknownFields()
	var m ManifestV2
	if err := dec.Decode(&m); err != nil {
		return nil, HeaderV2{}, fmt.Errorf("backup: failed to decode v2 manifest JSON: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, HeaderV2{}, fmt.Errorf("backup: trailing JSON data in manifest")
	}

	if err := m.Validate(); err != nil {
		return nil, HeaderV2{}, err
	}
	if hex.EncodeToString(hdr.KeyID[:]) != m.Generations[0].KID {
		return nil, HeaderV2{}, fmt.Errorf("backup: manifest header kid mismatch")
	}
	if uuid.UUID(hdr.GenerationID).String() != m.CurrentGeneration {
		return nil, HeaderV2{}, fmt.Errorf("backup: manifest header generation_id mismatch")
	}
	return &m, hdr, nil
}

// FetchManifestV2 retrieves, authenticates, and validates <prefix>manifest.bobb.
func FetchManifestV2(ctx context.Context, obj *objectstore.Client, prefix string, keyring *config.BackupKeyring) (*FetchedManifestV2, error) {
	if obj == nil {
		return nil, fmt.Errorf("objectstore client is nil")
	}
	if keyring == nil {
		return nil, fmt.Errorf("backup decryption keyring is nil")
	}

	res, err := obj.GetWithETag(ctx, prefix+ManifestFileV2)
	if err != nil {
		if errors.Is(err, objectstore.ErrNotFound) {
			return &FetchedManifestV2{Found: false}, nil
		}
		return nil, fmt.Errorf("failed to fetch v2 manifest: %w", err)
	}
	defer func() { _ = res.Body.Close() }()

	data, err := io.ReadAll(io.LimitReader(res.Body, MaxManifestBytes+1))
	if err != nil {
		return nil, fmt.Errorf("failed to read v2 manifest payload: %w", err)
	}
	if int64(len(data)) > MaxManifestBytes {
		return nil, fmt.Errorf("v2 manifest payload exceeds %d byte limit", MaxManifestBytes)
	}

	m, hdr, err := DecodeManifestV2(data, keyring)
	if err != nil {
		return nil, err
	}
	return &FetchedManifestV2{
		Manifest: m,
		Header:   hdr,
		ETag:     res.ETag,
		Found:    true,
	}, nil
}

func checkNoDuplicateJSONKeys(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	type frame struct {
		isObject  bool
		expectKey bool
		keys      map[string]struct{}
	}
	var stack []frame
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		switch v := tok.(type) {
		case json.Delim:
			switch v {
			case '{':
				stack = append(stack, frame{isObject: true, expectKey: true, keys: make(map[string]struct{})})
			case '[':
				stack = append(stack, frame{isObject: false})
			case '}', ']':
				if len(stack) > 0 {
					stack = stack[:len(stack)-1]
					if len(stack) > 0 && stack[len(stack)-1].isObject {
						stack[len(stack)-1].expectKey = true
					}
				}
			}
		case string:
			if len(stack) > 0 && stack[len(stack)-1].isObject {
				top := &stack[len(stack)-1]
				if top.expectKey {
					if _, dup := top.keys[v]; dup {
						return fmt.Errorf("duplicate JSON key %q", v)
					}
					top.keys[v] = struct{}{}
					top.expectKey = false
				} else {
					top.expectKey = true
				}
			}
		default:
			if len(stack) > 0 && stack[len(stack)-1].isObject && !stack[len(stack)-1].expectKey {
				stack[len(stack)-1].expectKey = true
			}
		}
	}
}

func isStrongQuotedETag(etag string) bool {
	s := strings.TrimSpace(etag)
	if len(s) < 3 || s[0] != '"' || s[len(s)-1] != '"' {
		return false
	}
	inner := s[1 : len(s)-1]
	for i := 0; i < len(inner); i++ {
		c := inner[i]
		if c == '"' || c < 0x20 || c == 0x7f {
			return false
		}
	}
	return true
}

// PutManifestV2Conditional uploads encrypted manifest.bobb using If-None-Match: * on creation or If-Match: priorETag on update.
func PutManifestV2Conditional(ctx context.Context, obj *objectstore.Client, prefix string, data []byte, priorETag string, isCreate bool) error {
	if obj == nil {
		return fmt.Errorf("objectstore client is nil")
	}
	if int64(len(data)) > MaxManifestBytes {
		return fmt.Errorf("v2 manifest payload exceeds %d byte limit", MaxManifestBytes)
	}
	opts := objectstore.PutOptions{}
	if isCreate {
		opts.IfNoneMatch = "*"
	} else {
		if !isStrongQuotedETag(priorETag) {
			return fmt.Errorf("backup: missing or invalid strong quoted ETag for conditional manifest update")
		}
		opts.IfMatch = priorETag
	}
	return obj.PutConditional(ctx, prefix+ManifestFileV2, bytes.NewReader(data), int64(len(data)), opts)
}

// FetchManifest retrieves and parses the legacy v1 manifest.json from object storage.
// If the manifest file does not exist (confirmed NoSuchKey), a new empty manifest is returned.
func FetchManifest(ctx context.Context, obj *objectstore.Client, prefix string) (*Manifest, error) {
	if obj == nil {
		return nil, fmt.Errorf("objectstore client is nil")
	}

	key := prefix + ManifestFile
	rc, err := obj.Get(ctx, key)
	if err != nil {
		if errors.Is(err, objectstore.ErrNotFound) {
			return NewManifest(), nil
		}
		return nil, fmt.Errorf("failed to fetch manifest: %w", err)
	}
	defer func() { _ = rc.Close() }()

	data, err := io.ReadAll(io.LimitReader(rc, MaxManifestBytes+1))
	if err != nil {
		return nil, fmt.Errorf("failed to read manifest payload: %w", err)
	}
	if int64(len(data)) > MaxManifestBytes {
		return nil, fmt.Errorf("manifest payload exceeds %d byte limit", MaxManifestBytes)
	}

	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("failed to unmarshal manifest JSON: %w", err)
	}
	if m.Databases == nil {
		m.Databases = make(map[string]DBBackupEntry)
	}

	return &m, nil
}

// PutManifest serializes and uploads the legacy v1 manifest to object storage (retired from production in Phase 5).
func PutManifest(ctx context.Context, obj *objectstore.Client, prefix string, m *Manifest) error {
	if obj == nil {
		return fmt.Errorf("objectstore client is nil")
	}
	if m == nil {
		return fmt.Errorf("manifest is nil")
	}

	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal manifest: %w", err)
	}

	key := prefix + ManifestFile
	if err := obj.Put(ctx, key, bytes.NewReader(data), int64(len(data))); err != nil {
		return fmt.Errorf("failed to upload manifest: %w", err)
	}

	return nil
}
