package backup

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"bob/internal/config"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func TestEncodeAndDecodeSnapshotRoundtrip(t *testing.T) {
	withFastArgon2(t)
	tempDir := t.TempDir()
	dbPath := filepath.Join(tempDir, "source.db")

	db, err := sql.Open("sqlite", dbPath)
	require.NoError(t, err)

	_, err = db.Exec("CREATE TABLE messages (id INTEGER PRIMARY KEY, msg TEXT);")
	require.NoError(t, err)
	_, err = db.Exec("INSERT INTO messages (msg) VALUES ('hello from bob'), ('backup test');")
	require.NoError(t, err)
	_ = db.Close()

	secret := "test-secret-123"
	var buf bytes.Buffer
	err = EncodeSnapshot(dbPath, secret, &buf)
	require.NoError(t, err)
	artifact := buf.Bytes()
	assert.NotEmpty(t, artifact)
	assert.True(t, bytes.HasPrefix(artifact, []byte("BOBB\x01\x10")))

	restoredPath := filepath.Join(tempDir, "restored.db")
	err = DecodeSnapshot(bytes.NewReader(artifact), secret, restoredPath)
	require.NoError(t, err)

	restoredDB, err := sql.Open("sqlite", restoredPath)
	require.NoError(t, err)
	defer func() { _ = restoredDB.Close() }()

	var count int
	err = restoredDB.QueryRow("SELECT COUNT(*) FROM messages;").Scan(&count)
	require.NoError(t, err)
	assert.Equal(t, 2, count)

	var msg string
	err = restoredDB.QueryRow("SELECT msg FROM messages WHERE id = 1;").Scan(&msg)
	require.NoError(t, err)
	assert.Equal(t, "hello from bob", msg)
}

func TestDecodeSnapshotWrongSecret(t *testing.T) {
	withFastArgon2(t)
	tempDir := t.TempDir()
	dbPath := filepath.Join(tempDir, "source.db")

	err := os.WriteFile(dbPath, []byte("dummy sqlite database content"), 0600)
	require.NoError(t, err)

	secret := "correct-secret"
	var buf bytes.Buffer
	err = EncodeSnapshot(dbPath, secret, &buf)
	require.NoError(t, err)

	restoredPath := filepath.Join(tempDir, "restored.db")
	err = DecodeSnapshot(bytes.NewReader(buf.Bytes()), "wrong-secret", restoredPath)
	assert.ErrorContains(t, err, "failed to decrypt artifact")
	assert.NoFileExists(t, restoredPath)
}

func TestEncodeAndDecodeSnapshotV2Roundtrip(t *testing.T) {
	tempDir := t.TempDir()
	dbPath := filepath.Join(tempDir, "bob.db")

	db, err := sql.Open("sqlite", dbPath)
	require.NoError(t, err)
	_, err = db.Exec("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT); INSERT INTO notes (body) VALUES ('v2 encrypted');")
	require.NoError(t, err)
	require.NoError(t, db.Close())

	stat, err := os.Stat(dbPath)
	require.NoError(t, err)

	k := makeTestBackupKey(0x42)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte
	salt[0] = 0x10
	hdr, err := NewHeaderV2(ArtifactSnapshot, k.ID, salt, uuid.New(), uuid.New())
	require.NoError(t, err)

	var buf bytes.Buffer
	art, err := EncodeSnapshotV2(context.Background(), dbPath, k, hdr, "bob.db", &buf)
	require.NoError(t, err)
	assert.Equal(t, stat.Size(), art.PlaintextSize)
	assert.Equal(t, int64(buf.Len()), art.CiphertextSize)
	sum := sha256.Sum256(buf.Bytes())
	assert.Equal(t, hex.EncodeToString(sum[:]), art.SHA256)

	// Wrong logical name rejected
	restoredBad := filepath.Join(tempDir, "bad.db")
	_, _, err = DecodeSnapshotV2(context.Background(), bytes.NewReader(buf.Bytes()), kr, "townhall.db", restoredBad)
	assert.Error(t, err)
	assert.NoFileExists(t, restoredBad)

	// Valid restore
	restoredPath := filepath.Join(tempDir, "restored.db")
	gotHdr, gotPlain, err := DecodeSnapshotV2(context.Background(), bytes.NewReader(buf.Bytes()), kr, "bob.db", restoredPath)
	require.NoError(t, err)
	assert.Equal(t, hdr, gotHdr)
	assert.Equal(t, stat.Size(), gotPlain)

	rdb, err := sql.Open("sqlite", restoredPath)
	require.NoError(t, err)
	defer func() { _ = rdb.Close() }()
	var body string
	require.NoError(t, rdb.QueryRow("SELECT body FROM notes WHERE id = 1").Scan(&body))
	assert.Equal(t, "v2 encrypted", body)
}

func TestDecodeSnapshotV2SecurityRejections(t *testing.T) {
	tempDir := t.TempDir()
	k := makeTestBackupKey(0x61)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte

	makeGzip := func(content []byte) []byte {
		var b bytes.Buffer
		gw := gzip.NewWriter(&b)
		_, _ = gw.Write(content)
		_ = gw.Close()
		return b.Bytes()
	}

	// 1. Concatenated gzip members inside valid AEAD stream rejected
	gz1 := makeGzip([]byte("member1"))
	gz2 := makeGzip([]byte("member2"))
	concatGZ := append(append([]byte(nil), gz1...), gz2...)
	hdr1, err := NewHeaderV2(ArtifactSnapshot, k.ID, salt, uuid.New(), uuid.New())
	require.NoError(t, err)
	encConcat, err := EncryptBytesV2(k, hdr1, "bob.db", concatGZ)
	require.NoError(t, err)
	_, _, err = DecodeSnapshotV2(context.Background(), bytes.NewReader(encConcat), kr, "bob.db", filepath.Join(tempDir, "r1.db"))
	assert.ErrorContains(t, err, "trailing data after gzip stream")

	// 2. Trailing plaintext after gzip member inside valid AEAD stream rejected
	trailingPlain := append(append([]byte(nil), gz1...), []byte("junk-after-gzip")...)
	hdr2, err := NewHeaderV2(ArtifactSnapshot, k.ID, salt, uuid.New(), uuid.New())
	require.NoError(t, err)
	encTrail, err := EncryptBytesV2(k, hdr2, "bob.db", trailingPlain)
	require.NoError(t, err)
	_, _, err = DecodeSnapshotV2(context.Background(), bytes.NewReader(encTrail), kr, "bob.db", filepath.Join(tempDir, "r2.db"))
	assert.ErrorContains(t, err, "trailing data after gzip stream")

	// 3. Exact 1-chunk gzip member (65,536 compressed bytes): missing or corrupted empty final AEAD chunk after gzip EOF
	var baseGZ bytes.Buffer
	gwBase := gzip.NewWriter(&baseGZ)
	_, err = gwBase.Write([]byte("exact-chunk-boundary-sqlite-payload"))
	require.NoError(t, err)
	require.NoError(t, gwBase.Close())
	extraNeeded := int(ChunkSizeV2) - baseGZ.Len() - 2 // 2-byte XLEN header added when Header.Extra is non-empty
	require.Greater(t, extraNeeded, 0)

	var exactGZBuf bytes.Buffer
	gwExact := gzip.NewWriter(&exactGZBuf)
	gwExact.Header.Extra = bytes.Repeat([]byte("X"), extraNeeded)
	_, err = gwExact.Write([]byte("exact-chunk-boundary-sqlite-payload"))
	require.NoError(t, err)
	require.NoError(t, gwExact.Close())
	exactGZ := exactGZBuf.Bytes()
	require.Equal(t, int(ChunkSizeV2), len(exactGZ))

	hdr3, err := NewHeaderV2(ArtifactSnapshot, k.ID, salt, uuid.New(), uuid.New())
	require.NoError(t, err)
	encExactV2, err := EncryptBytesV2(k, hdr3, "bob.db", exactGZ)
	require.NoError(t, err)
	// Strip the empty final AEAD chunk (5-byte header + 16-byte GCM tag = 21 bytes)
	noFinalChunkV2 := encExactV2[:len(encExactV2)-(5+gcmTagLen)]
	_, _, err = DecodeSnapshotV2(context.Background(), bytes.NewReader(noFinalChunkV2), kr, "bob.db", filepath.Join(tempDir, "r3a.db"))
	assert.Error(t, err)
	// Corrupt the empty final AEAD chunk
	corruptFinalV2 := append([]byte(nil), encExactV2...)
	corruptFinalV2[len(corruptFinalV2)-1] ^= 0xFF
	_, _, err = DecodeSnapshotV2(context.Background(), bytes.NewReader(corruptFinalV2), kr, "bob.db", filepath.Join(tempDir, "r3b.db"))
	assert.Error(t, err)

	// Same exact-65536 gzip boundary test on legacy v1 decoder
	withFastArgon2(t)
	v1Crypter, err := NewCrypter([]byte("v1-secret"), nil)
	require.NoError(t, err)
	var v1Art bytes.Buffer
	require.NoError(t, WriteHeader(&v1Art, Header{Version: HeaderVersion1, Salt: v1Crypter.Salt()}))
	v1Enc, err := v1Crypter.Encrypt(exactGZ)
	require.NoError(t, err)
	v1Full := append(v1Art.Bytes(), v1Enc...)
	noFinalV1 := v1Full[:len(v1Full)-(5+gcmTagLen)]
	err = DecodeSnapshotV1(context.Background(), bytes.NewReader(noFinalV1), "v1-secret", false, filepath.Join(tempDir, "r4a.db"))
	assert.Error(t, err)
	corruptFinalV1 := append([]byte(nil), v1Full...)
	corruptFinalV1[len(corruptFinalV1)-1] ^= 0xFF
	err = DecodeSnapshotV1(context.Background(), bytes.NewReader(corruptFinalV1), "v1-secret", false, filepath.Join(tempDir, "r4b.db"))
	assert.Error(t, err)
}

func TestSnapshotV2SizeLimitBoundary(t *testing.T) {
	const testLimit = 1024
	prev := maxSnapshotBytes
	t.Cleanup(func() {
		maxSnapshotBytes = prev
	})

	tempDir := t.TempDir()
	k := makeTestBackupKey(0x77)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte

	for _, tc := range []struct {
		name        string
		size        int
		encodeLimit int64
		decodeLimit int64
		wantEncErr  bool
		wantDecErr  bool
	}{
		{"LimitMinusOne", testLimit - 1, testLimit, testLimit, false, false},
		{"ExactLimit", testLimit, testLimit, testLimit, false, false},
		{"EncodeLimitPlusOne", testLimit + 1, testLimit, testLimit, true, false},
		{"DecodeLimitPlusOne", testLimit + 1, testLimit * 2, testLimit, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := filepath.Join(tempDir, tc.name+".src")
			require.NoError(t, os.WriteFile(src, bytes.Repeat([]byte("A"), tc.size), 0600))

			hdr, err := NewHeaderV2(ArtifactSnapshot, k.ID, salt, uuid.New(), uuid.New())
			require.NoError(t, err)

			maxSnapshotBytes = tc.encodeLimit
			var buf bytes.Buffer
			_, err = EncodeSnapshotV2(context.Background(), src, k, hdr, "bob.db", &buf)
			if tc.wantEncErr {
				assert.ErrorContains(t, err, "exceeds")
				return
			}
			require.NoError(t, err)

			maxSnapshotBytes = tc.decodeLimit
			dest := filepath.Join(tempDir, tc.name+".dst")
			_, n, err := DecodeSnapshotV2(context.Background(), bytes.NewReader(buf.Bytes()), kr, "bob.db", dest)
			if tc.wantDecErr {
				assert.ErrorContains(t, err, "exceeds")
				assert.NoFileExists(t, dest)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, int64(tc.size), n)
		})
	}
}
