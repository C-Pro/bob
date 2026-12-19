package backup

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func sampleManifestV2(t *testing.T, k config.BackupKey) (*ManifestV2, uuid.UUID) {
	t.Helper()
	genID := uuid.New()
	objID := uuid.New()
	now := time.Date(2026, 12, 17, 10, 30, 0, 0, time.UTC)
	sum := sha256.Sum256([]byte("sample"))
	m := &ManifestV2{
		Version:           ManifestVersion2,
		Revision:          1,
		UpdatedAt:         now,
		CurrentGeneration: genID.String(),
		Generations: []GenerationV2{
			{
				GenerationID: genID.String(),
				CreatedAt:    now,
				KID:          k.IDHex(),
				Databases: []DBArtifactV2{
					{
						Name:           "bob.db",
						ObjectID:       objID.String(),
						PlaintextSize:  4096,
						CiphertextSize: int64(HeaderV2Len) + 5 + 100,
						SHA256:         hex.EncodeToString(sum[:]),
					},
				},
			},
		},
	}
	return m, genID
}

func TestManifestFetchAndPut(t *testing.T) {
	var storedManifest []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case "PUT":
			buf := make([]byte, r.ContentLength)
			_, _ = r.Body.Read(buf)
			storedManifest = buf
			w.WriteHeader(http.StatusOK)
		case "GET":
			if storedManifest == nil {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte("<Error><Code>NoSuchKey</Code></Error>"))
				return
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(storedManifest)
		}
	}))
	defer srv.Close()

	client, err := objectstore.New(objectstore.Config{
		Endpoint:  srv.URL,
		Region:    "us-east-1",
		Bucket:    "bob-bucket",
		AccessKey: "KEY",
		SecretKey: "SECRET",
		PathStyle: true,
	})
	require.NoError(t, err)

	ctx := context.Background()
	prefix := "bob_agent/"

	m, err := FetchManifest(ctx, client, prefix)
	require.NoError(t, err)
	assert.Equal(t, ManifestVersion, m.Version)
	assert.Empty(t, m.Databases)

	now := time.Date(2026, 8, 31, 10, 0, 0, 0, time.UTC)
	m.UpdatedAt = now
	m.Databases["bob.db"] = DBBackupEntry{
		Key:       "bob_agent/bob.db/20260831T100000Z.bk",
		Timestamp: now,
		Size:      1024,
	}

	err = PutManifest(ctx, client, prefix, m)
	require.NoError(t, err)

	fetched, err := FetchManifest(ctx, client, prefix)
	require.NoError(t, err)
	assert.Equal(t, ManifestVersion, fetched.Version)
	assert.Len(t, fetched.Databases, 1)
	assert.Equal(t, "bob_agent/bob.db/20260831T100000Z.bk", fetched.Databases["bob.db"].Key)
	assert.Equal(t, int64(1024), fetched.Databases["bob.db"].Size)
}

func TestManifestV2CodecAndValidation(t *testing.T) {
	k := makeTestBackupKey(0x19)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte
	salt[0] = 0x42

	m, genID := sampleManifestV2(t, k)
	enc, err := EncodeManifestV2(k, m, salt, genID, uuid.New())
	require.NoError(t, err)

	dec, hdr, err := DecodeManifestV2(enc, kr)
	require.NoError(t, err)
	assert.Equal(t, m, dec)
	assert.Equal(t, ArtifactManifest, hdr.ArtifactType)
	assert.Equal(t, CompressionNone, hdr.Compression)

	// Header/manifest mismatches
	otherGen := uuid.New()
	_, err = EncodeManifestV2(k, m, salt, otherGen, uuid.New())
	assert.ErrorContains(t, err, "generation_id mismatch")

	otherKey := makeTestBackupKey(0x29)
	_, err = EncodeManifestV2(otherKey, m, salt, genID, uuid.New())
	assert.ErrorContains(t, err, "kid")

	// Schema mutation tests
	badCases := []struct {
		name   string
		mutate func(m *ManifestV2)
	}{
		{"BadVersion", func(m *ManifestV2) { m.Version = 1 }},
		{"ZeroRevision", func(m *ManifestV2) { m.Revision = 0 }},
		{"ZeroUpdatedAt", func(m *ManifestV2) { m.UpdatedAt = time.Time{} }},
		{"EmptyGenerations", func(m *ManifestV2) { m.Generations = nil }},
		{"CurrentGenMismatch", func(m *ManifestV2) { m.CurrentGeneration = uuid.New().String() }},
		{"NonV4GenUUID", func(m *ManifestV2) {
			v1 := "00000000-0000-1000-8000-000000000000"
			m.CurrentGeneration = v1
			m.Generations[0].GenerationID = v1
		}},
		{"UppercaseGenUUID", func(m *ManifestV2) {
			upper := strings.ToUpper(m.CurrentGeneration)
			m.CurrentGeneration = upper
			m.Generations[0].GenerationID = upper
		}},
		{"DuplicateGenID", func(m *ManifestV2) {
			g2 := m.Generations[0]
			g2.CreatedAt = g2.CreatedAt.Add(-time.Minute)
			m.Generations = append(m.Generations, g2)
		}},
		{"NotNewestFirst", func(m *ManifestV2) {
			g2 := m.Generations[0]
			g2.GenerationID = uuid.New().String()
			g2.CreatedAt = g2.CreatedAt.Add(time.Minute)
			m.Generations = append(m.Generations, g2)
		}},
		{"InvalidKID", func(m *ManifestV2) { m.Generations[0].KID = "bad" }},
		{"EmptyDatabases", func(m *ManifestV2) { m.Generations[0].Databases = nil }},
		{"InvalidDBName", func(m *ManifestV2) { m.Generations[0].Databases[0].Name = "../evil.db" }},
		{"DuplicateDBName", func(m *ManifestV2) {
			db2 := m.Generations[0].Databases[0]
			db2.ObjectID = uuid.New().String()
			m.Generations[0].Databases = append(m.Generations[0].Databases, db2)
		}},
		{"DuplicateObjectID", func(m *ManifestV2) {
			db2 := m.Generations[0].Databases[0]
			db2.Name = "townhall.db"
			m.Generations[0].Databases = append(m.Generations[0].Databases, db2)
		}},
		{"ZeroPlaintext", func(m *ManifestV2) { m.Generations[0].Databases[0].PlaintextSize = 0 }},
		{"NegativePlaintext", func(m *ManifestV2) { m.Generations[0].Databases[0].PlaintextSize = -1 }},
		{"TinyCiphertext", func(m *ManifestV2) { m.Generations[0].Databases[0].CiphertextSize = 10 }},
		{"BadSHA256", func(m *ManifestV2) { m.Generations[0].Databases[0].SHA256 = "abcd" }},
	}

	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			clone, _ := sampleManifestV2(t, k)
			tc.mutate(clone)
			assert.Error(t, clone.Validate())
		})
	}

	// Unknown JSON fields rejected by DecodeManifestV2
	unknownHdr, err := NewHeaderV2(ArtifactManifest, k.ID, salt, genID, uuid.New())
	require.NoError(t, err)
	badJSON := `{"version":2,"revision":1,"updated_at":"2026-12-17T10:30:00Z","current_generation":"` + genID.String() + `","extra":1,"generations":[]}`
	encUnknown, err := EncryptBytesV2(k, unknownHdr, ManifestFileV2, []byte(badJSON))
	require.NoError(t, err)
	_, _, err = DecodeManifestV2(encUnknown, kr)
	assert.Error(t, err)

	// Duplicate JSON keys rejected by DecodeManifestV2
	dupJSON := `{"version":2,"version":2,"revision":1,"updated_at":"2026-12-17T10:30:00Z","current_generation":"` + genID.String() + `","generations":[]}`
	dupHdr, err := NewHeaderV2(ArtifactManifest, k.ID, salt, genID, uuid.New())
	require.NoError(t, err)
	encDup, err := EncryptBytesV2(k, dupHdr, ManifestFileV2, []byte(dupJSON))
	require.NoError(t, err)
	_, _, err = DecodeManifestV2(encDup, kr)
	assert.ErrorContains(t, err, "duplicate JSON key")
}

func TestManifestV2ConditionalFetchAndPut(t *testing.T) {
	k := makeTestBackupKey(0x28)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte

	var stored []byte
	var etag string
	var noBucket bool
	var oversize bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if noBucket {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`<Error><Code>NoSuchBucket</Code></Error>`))
			return
		}
		switch r.Method {
		case "GET":
			if oversize {
				w.Header().Set("ETag", `"big"`)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(bytes.Repeat([]byte("X"), int(MaxManifestBytes)+1))
				return
			}
			if stored == nil {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
				return
			}
			w.Header().Set("ETag", etag)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(stored)
		case "PUT":
			if ifNone := r.Header.Get("If-None-Match"); ifNone == "*" && stored != nil {
				w.WriteHeader(http.StatusPreconditionFailed)
				return
			}
			if ifMatch := r.Header.Get("If-Match"); ifMatch != "" && ifMatch != etag {
				w.WriteHeader(http.StatusPreconditionFailed)
				return
			}
			data := make([]byte, r.ContentLength)
			_, _ = r.Body.Read(data)
			stored = data
			etag = `"etag-v1"`
			w.Header().Set("ETag", etag)
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer srv.Close()

	client, err := objectstore.New(objectstore.Config{
		Endpoint:  srv.URL,
		Region:    "us-east-1",
		Bucket:    "bob-bucket",
		AccessKey: "KEY",
		SecretKey: "SECRET",
		PathStyle: true,
	})
	require.NoError(t, err)

	ctx := context.Background()
	f, err := FetchManifestV2(ctx, client, "bob_agent/", kr)
	require.NoError(t, err)
	assert.False(t, f.Found)

	m, genID := sampleManifestV2(t, k)
	enc, err := EncodeManifestV2(k, m, salt, genID, uuid.New())
	require.NoError(t, err)

	// Create with If-None-Match: * succeeds once, second create returns 412
	require.NoError(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, "", true))
	err = PutManifestV2Conditional(ctx, client, "bob_agent/", enc, "", true)
	assert.True(t, errors.Is(err, objectstore.ErrPreconditionFailed))

	// Fetch returns ETag, stale If-Match fails, valid If-Match succeeds
	f2, err := FetchManifestV2(ctx, client, "bob_agent/", kr)
	require.NoError(t, err)
	assert.True(t, f2.Found)
	assert.Equal(t, `"etag-v1"`, f2.ETag)

	err = PutManifestV2Conditional(ctx, client, "bob_agent/", enc, `"stale"`, false)
	assert.True(t, errors.Is(err, objectstore.ErrPreconditionFailed))
	require.NoError(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, f2.ETag, false))

	// Missing/weak/wildcard/embedded-quote ETag on non-create rejected client-side
	assert.Error(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, "", false))
	assert.Error(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, "*", false))
	assert.Error(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, `W/"weak"`, false))
	assert.Error(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, `unquoted`, false))
	assert.Error(t, PutManifestV2Conditional(ctx, client, "bob_agent/", enc, `"a", "b"`, false))

	// Oversize manifest rejected
	oversize = true
	_, err = FetchManifestV2(ctx, client, "bob_agent/", kr)
	assert.ErrorContains(t, err, "exceeds")
	oversize = false

	// NoSuchBucket surfaces as ErrNoSuchBucket instead of Found=false
	noBucket = true
	_, err = FetchManifestV2(ctx, client, "bob_agent/", kr)
	assert.True(t, errors.Is(err, objectstore.ErrNoSuchBucket))
}
