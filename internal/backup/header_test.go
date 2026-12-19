package backup

import (
	"bytes"
	"testing"

	"bob/internal/config"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestHeaderWriteAndRead(t *testing.T) {
	salt := []byte("1234567890123456")
	payload := []byte("encrypted-payload-bytes")

	var buf bytes.Buffer
	err := WriteHeader(&buf, Header{Salt: salt}, payload)
	require.NoError(t, err)

	data := buf.Bytes()
	assert.True(t, bytes.HasPrefix(data, []byte("BOBB\x01\x10")))

	h, remaining, err := ReadHeader(data)
	require.NoError(t, err)
	assert.Equal(t, HeaderVersion1, h.Version)
	assert.Equal(t, salt, h.Salt)
	assert.Equal(t, payload, remaining)
}

func TestHeaderInvalidArtifacts(t *testing.T) {
	// Too short
	_, _, err := ReadHeader([]byte("BOB"))
	assert.ErrorContains(t, err, "too short")

	// Bad magic
	_, _, err = ReadHeader([]byte("BSKB\x01\x101234567890123456payload"))
	assert.ErrorContains(t, err, "bad magic")

	// Unsupported version
	_, _, err = ReadHeader([]byte("BOBB\x02\x101234567890123456payload"))
	assert.ErrorContains(t, err, "unsupported header version")

	// Truncated salt
	_, _, err = ReadHeader([]byte("BOBB\x01\x101234"))
	assert.ErrorContains(t, err, "truncated salt")

	// Zero-length or non-16 salt rejected
	_, _, err = ReadHeader([]byte("BOBB\x01\x00payload"))
	assert.ErrorContains(t, err, "invalid v1 salt length")
}

func TestValidateLogicalNames(t *testing.T) {
	assert.NoError(t, ValidateDBName("bob.db"))
	assert.NoError(t, ValidateDBName("townhall.db"))
	assert.NoError(t, ValidateDBName("dm_user-1_A.db"))

	for _, bad := range []string{"", "../bob.db", "other.db", "dm_.db", "dm_bad/1.db", "manifest.bobb"} {
		assert.Error(t, ValidateDBName(bad), "expected error for %q", bad)
	}

	assert.NoError(t, ValidateArtifactLogicalName(ArtifactManifest, "manifest.bobb"))
	assert.Error(t, ValidateArtifactLogicalName(ArtifactManifest, "bob.db"))
	assert.NoError(t, ValidateArtifactLogicalName(ArtifactSnapshot, "bob.db"))
	assert.Error(t, ValidateArtifactLogicalName(ArtifactSnapshot, "manifest.bobb"))
	assert.Error(t, ValidateArtifactLogicalName(ArtifactSnapshot, "../bob.db"))
}

func TestHeaderV2RoundtripAndValidation(t *testing.T) {
	var kid [config.BackupKeyIDLen]byte
	kid[0] = 0xAB
	var salt [16]byte
	salt[0] = 0xCD
	genID := uuid.New()
	objID := uuid.New()

	for _, artType := range []byte{ArtifactSnapshot, ArtifactManifest} {
		hdr, err := NewHeaderV2(artType, kid, salt, genID, objID)
		require.NoError(t, err)

		var buf bytes.Buffer
		rawWritten, err := WriteHeaderV2(&buf, hdr)
		require.NoError(t, err)
		assert.Len(t, buf.Bytes(), int(HeaderV2Len))

		parsed, rawRead, err := ReadHeaderV2From(&buf)
		require.NoError(t, err)
		assert.Equal(t, rawWritten, rawRead)
		assert.Equal(t, hdr, parsed)
	}

	baseHdr, err := NewHeaderV2(ArtifactSnapshot, kid, salt, genID, objID)
	require.NoError(t, err)
	baseRaw, err := baseHdr.MarshalBinary()
	require.NoError(t, err)

	// Short/long raw slices
	_, err = ParseHeaderV2(baseRaw[:HeaderV2Len-1])
	assert.ErrorContains(t, err, "invalid v2 header length")
	_, err = ParseHeaderV2(append(baseRaw[:], 0))
	assert.ErrorContains(t, err, "invalid v2 header length")
	_, _, err = ReadHeaderV2From(bytes.NewReader(baseRaw[:20]))
	assert.ErrorContains(t, err, "too short")

	// Mutate fixed/reserved/enum bytes
	nonV4 := uuid.MustParse("00000000-0000-1000-8000-000000000000")
	mutations := []struct {
		name   string
		mutate func(b []byte)
	}{
		{"BadMagic", func(b []byte) { b[0] = 'X' }},
		{"BadVersion", func(b []byte) { b[4] = 1 }},
		{"BadArtifactType", func(b []byte) { b[5] = 3 }},
		{"BadCipherSuite", func(b []byte) { b[6] = 2 }},
		{"BadKDF", func(b []byte) { b[7] = 2 }},
		{"SnapshotWithCompressionNone", func(b []byte) { b[8] = CompressionNone }},
		{"ManifestWithCompressionGzip", func(b []byte) { b[5] = ArtifactManifest; b[8] = CompressionGzip }},
		{"NonZeroFlags", func(b []byte) { b[9] = 1 }},
		{"WrongHeaderLen", func(b []byte) { b[11] = 109 }},
		{"WrongChunkSize", func(b []byte) { b[12] = 1 }},
		{"NonZeroArgon2Time", func(b []byte) { b[19] = 1 }},
		{"NonZeroArgon2Mem", func(b []byte) { b[23] = 1 }},
		{"NonZeroArgon2Threads", func(b []byte) { b[24] = 1 }},
		{"NonZeroReserved1", func(b []byte) { b[26] = 1 }},
		{"NonZeroReserved2", func(b []byte) { b[107] = 1 }},
		{"NonV4GenUUID", func(b []byte) { copy(b[72:88], nonV4[:]) }},
		{"NonV4ObjUUID", func(b []byte) { copy(b[88:104], nonV4[:]) }},
	}

	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			mutated := append([]byte(nil), baseRaw[:]...)
			tc.mutate(mutated)
			_, err := ParseHeaderV2(mutated)
			assert.Error(t, err)
		})
	}
}
