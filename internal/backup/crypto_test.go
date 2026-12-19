package backup

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"io"
	"math"
	"testing"

	"bob/internal/config"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func withFastArgon2(t *testing.T) {
	t.Helper()
	prev := activeArgon2Params
	activeArgon2Params = legacyCIArgon2Params
	t.Cleanup(func() {
		activeArgon2Params = prev
	})
}

func makeTestBackupKey(fill byte) config.BackupKey {
	var raw [config.BackupKeyLen]byte
	for i := range raw {
		raw[i] = fill
	}
	return config.BackupKey{
		ID:  config.ComputeBackupKeyID(raw[:]),
		Key: raw,
	}
}

func TestCryptoEncryptDecrypt(t *testing.T) {
	withFastArgon2(t)
	secret := []byte("test-super-secret-passphrase")
	crypter, err := NewCrypter(secret, nil)
	require.NoError(t, err)
	assert.Len(t, crypter.Salt(), SaltLen)

	plaintext := []byte("SQLite format 3\x00this is a secret database content with sensitive memory vectors")
	ciphertext, err := crypter.Encrypt(plaintext)
	require.NoError(t, err)
	assert.NotEqual(t, plaintext, ciphertext)

	decryptCrypter, err := NewCrypter(secret, crypter.Salt())
	require.NoError(t, err)

	decrypted, err := decryptCrypter.Decrypt(ciphertext)
	require.NoError(t, err)
	assert.Equal(t, plaintext, decrypted)
}

func TestCryptoWrongSecret(t *testing.T) {
	withFastArgon2(t)
	secret := []byte("correct-secret")
	wrongSecret := []byte("wrong-secret")

	crypter, err := NewCrypter(secret, nil)
	require.NoError(t, err)

	plaintext := []byte("confidential backup data")
	ciphertext, err := crypter.Encrypt(plaintext)
	require.NoError(t, err)

	wrongCrypter, err := NewCrypter(wrongSecret, crypter.Salt())
	require.NoError(t, err)

	_, err = wrongCrypter.Decrypt(ciphertext)
	assert.Error(t, err)
}

func TestCryptoInvalidSaltLength(t *testing.T) {
	secret := []byte("secret")
	shortSalt := []byte("too-short")

	_, err := NewCrypter(secret, shortSalt)
	assert.ErrorContains(t, err, "invalid salt length")
}

func TestCryptoSaltCopy(t *testing.T) {
	withFastArgon2(t)
	secret := []byte("secret")
	crypter, err := NewCrypter(secret, nil)
	require.NoError(t, err)

	s1 := crypter.Salt()
	s2 := crypter.Salt()
	assert.True(t, bytes.Equal(s1, s2))

	s1[0] ^= 0xFF
	s3 := crypter.Salt()
	assert.False(t, bytes.Equal(s1, s3))
}

func TestCryptoV2RoundtripAndEdgeSizes(t *testing.T) {
	k := makeTestBackupKey(0x2A)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte
	salt[0] = 0x7F

	for _, size := range []int{
		0,
		1,
		123,
		int(ChunkSizeV2) - 1,
		int(ChunkSizeV2),     // exact multiple -> emits empty authenticated final chunk
		int(ChunkSizeV2) + 1, // 2 chunks
		int(ChunkSizeV2)*2 + 19,
	} {
		payload := bytes.Repeat([]byte{0x5A}, size)
		hdr, err := NewHeaderV2(ArtifactManifest, k.ID, salt, uuid.New(), uuid.New())
		require.NoError(t, err)

		enc, err := EncryptBytesV2(k, hdr, "manifest.bobb", payload)
		require.NoError(t, err)

		dec, parsedHdr, err := DecryptBytesV2(enc, kr, "manifest.bobb", int64(size)+1024)
		require.NoError(t, err)
		assert.Equal(t, hdr, parsedHdr)
		assert.Equal(t, payload, dec)
	}
}

func TestCryptoV2AADAndMutationProtections(t *testing.T) {
	kOld := makeTestBackupKey(0x11)
	kNew := makeTestBackupKey(0x22)
	kr := &config.BackupKeyring{
		Active:     kNew,
		HasActive:  true,
		Decryption: []config.BackupKey{kOld},
	}

	var salt [16]byte
	salt[0] = 0x99
	hdr, err := NewHeaderV2(ArtifactSnapshot, kOld.ID, salt, uuid.New(), uuid.New())
	require.NoError(t, err)

	// 2-chunk plaintext (> 64 KiB)
	plaintext := bytes.Repeat([]byte("ABCDEF01"), 9000) // 72,000 bytes
	enc, err := EncryptBytesV2(kOld, hdr, "bob.db", plaintext)
	require.NoError(t, err)

	// Key rotation: old key in Decryption succeeds
	dec, _, err := DecryptBytesV2(enc, kr, "bob.db", int64(len(plaintext)))
	require.NoError(t, err)
	assert.Equal(t, plaintext, dec)

	// Unknown kid fails without leaking key
	krOnlyNew := &config.BackupKeyring{Active: kNew, HasActive: true}
	_, _, err = DecryptBytesV2(enc, krOnlyNew, "bob.db", int64(len(plaintext)))
	assert.ErrorContains(t, err, kOld.IDHex())

	// Cross-DB logical name swap rejected by AAD
	_, _, err = DecryptBytesV2(enc, kr, "dm_other.db", int64(len(plaintext)))
	assert.ErrorContains(t, err, "authentication failed")

	// Invalid logical names rejected
	_, _, err = DecryptBytesV2(enc, kr, "manifest.bobb", int64(len(plaintext)))
	assert.Error(t, err)
	_, _, err = DecryptBytesV2(enc, kr, "../bob.db", int64(len(plaintext)))
	assert.Error(t, err)

	// Every single byte of the 108-byte header is authenticated by AAD/validation
	for offset := 0; offset < int(HeaderV2Len); offset++ {
		mut := append([]byte(nil), enc...)
		mut[offset] ^= 0x01
		_, _, err = DecryptBytesV2(mut, kr, "bob.db", int64(len(plaintext)))
		assert.Error(t, err, "expected failure mutating header offset %d", offset)
	}

	// Trailing bytes after final chunk rejected
	trailing := append(append([]byte(nil), enc...), 0x00)
	_, _, err = DecryptBytesV2(trailing, kr, "bob.db", int64(len(plaintext)))
	assert.ErrorContains(t, err, "trailing data")

	// Truncated final chunk rejected
	_, _, err = DecryptBytesV2(enc[:len(enc)-5], kr, "bob.db", int64(len(plaintext)))
	assert.Error(t, err)

	// Chunk 0 finalFlag flip 0 -> 1 rejected
	flagFlip := append([]byte(nil), enc...)
	flagFlip[int(HeaderV2Len)+4] = 1
	_, _, err = DecryptBytesV2(flagFlip, kr, "bob.db", int64(len(plaintext)))
	assert.Error(t, err)

	// Invalid finalFlag = 2 rejected
	badFlag := append([]byte(nil), enc...)
	badFlag[int(HeaderV2Len)+4] = 2
	_, _, err = DecryptBytesV2(badFlag, kr, "bob.db", int64(len(plaintext)))
	assert.ErrorContains(t, err, "invalid chunk final flag")

	// Chunk reordering (swap chunk 0 and chunk 1) rejected
	c0Start := int(HeaderV2Len)
	c0Len := int(binary.BigEndian.Uint32(enc[c0Start : c0Start+4]))
	c0Total := 5 + c0Len
	c1Start := c0Start + c0Total
	reordered := make([]byte, 0, len(enc))
	reordered = append(reordered, enc[:c0Start]...)
	reordered = append(reordered, enc[c1Start:]...)
	reordered = append(reordered, enc[c0Start:c1Start]...)
	_, _, err = DecryptBytesV2(reordered, kr, "bob.db", int64(len(plaintext)))
	assert.Error(t, err)

	// DecryptBytesV2 maxPlaintext boundary and overflow guard
	_, _, err = DecryptBytesV2(enc, kr, "bob.db", int64(len(plaintext))-1)
	assert.ErrorContains(t, err, "exceeds")
	_, _, err = DecryptBytesV2(enc, kr, "bob.db", math.MaxInt64)
	assert.ErrorContains(t, err, "invalid maxPlaintext")
}

func TestCryptoV2IndependentVectorAndOverflow(t *testing.T) {
	k := makeTestBackupKey(0x31)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte
	for i := range salt {
		salt[i] = byte(0xA0 + i)
	}
	var baseNonce [12]byte
	for i := range baseNonce {
		baseNonce[i] = byte(0x10 + i)
	}
	genID := uuid.MustParse("11111111-2222-4333-8444-555555555555")
	objID := uuid.MustParse("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")

	hdr := HeaderV2{
		Magic:        Magic,
		Version:      HeaderVersion2,
		ArtifactType: ArtifactSnapshot,
		CipherSuite:  CipherAES256GCM,
		KDF:          KDFHKDFSHA256,
		Compression:  CompressionGzip,
		HeaderLen:    HeaderV2Len,
		ChunkSize:    ChunkSizeV2,
		KeyID:        k.ID,
		Salt:         salt,
		BaseNonce:    baseNonce,
		GenerationID: [16]byte(genID),
		ObjectID:     [16]byte(objID),
	}
	rawHdr, err := hdr.MarshalBinary()
	require.NoError(t, err)

	// Independent HKDF-SHA256 + AAD + AES-256-GCM vector
	info := append([]byte("bob/backup/v2/artifact"), ArtifactSnapshot)
	info = append(info, genID[:]...)
	info = append(info, objID[:]...)
	wantKey, err := hkdf.Key(sha256.New, k.Key[:], salt[:], string(info), 32)
	require.NoError(t, err)
	gotKey, err := DeriveArtifactKey(k.Key, hdr)
	require.NoError(t, err)
	assert.Equal(t, wantKey, gotKey)

	payload := []byte("independent-vector-payload")
	ctLen := uint32(len(payload) + gcmTagLen)
	wantAAD := append([]byte("bob/backup/v2/chunk"), rawHdr[:]...)
	var b8 [8]byte
	binary.BigEndian.PutUint64(b8[:], 0)
	wantAAD = append(wantAAD, b8[:]...)
	var b4 [4]byte
	binary.BigEndian.PutUint32(b4[:], ctLen)
	wantAAD = append(wantAAD, b4[:]...)
	wantAAD = append(wantAAD, 1)
	var b2 [2]byte
	binary.BigEndian.PutUint16(b2[:], uint16(len("bob.db")))
	wantAAD = append(wantAAD, b2[:]...)
	wantAAD = append(wantAAD, "bob.db"...)

	block, err := aes.NewCipher(wantKey)
	require.NoError(t, err)
	aead, err := cipher.NewGCM(block)
	require.NoError(t, err)
	wantCT := aead.Seal(nil, baseNonce[:], payload, wantAAD)

	var wantStream bytes.Buffer
	wantStream.Write(rawHdr[:])
	wantStream.Write(b4[:])
	wantStream.WriteByte(1)
	wantStream.Write(wantCT)

	gotStream, err := EncryptBytesV2(k, hdr, "bob.db", payload)
	require.NoError(t, err)
	assert.Equal(t, wantStream.Bytes(), gotStream)

	dec, _, err := DecryptBytesV2(wantStream.Bytes(), kr, "bob.db", 1024)
	require.NoError(t, err)
	assert.Equal(t, payload, dec)

	// Near-MaxUint64 counter overflow on writer and reader
	var wBuf bytes.Buffer
	ewIface, err := NewEncryptWriterV2(&wBuf, k, hdr, "bob.db")
	require.NoError(t, err)
	ew := ewIface.(*encryptWriterV2)
	ew.chunkIndex = math.MaxUint64
	// Writing ChunkSizeV2 writes chunk MaxUint64 (non-final), then Close() attempts final chunk -> overflow
	_, err = ew.Write(bytes.Repeat([]byte("Z"), int(ChunkSizeV2)))
	require.NoError(t, err)
	err = ew.Close()
	assert.ErrorContains(t, err, "chunk index overflow")

	drIface, _, err := NewDecryptReaderV2(bytes.NewReader(wBuf.Bytes()), kr, "bob.db")
	require.NoError(t, err)
	dr := drIface.(*decryptReaderV2)
	dr.chunkIndex = math.MaxUint64
	buf := make([]byte, ChunkSizeV2)
	n, err := io.ReadFull(dr, buf)
	require.NoError(t, err)
	assert.Equal(t, int(ChunkSizeV2), n)
	// Next read hits EOF or overflow depending on frame; craft 2nd non-final frame to test reader overflow directly
	var twoFrames bytes.Buffer
	twoFrames.Write(rawHdr[:])
	// Frame at MaxUint64 (non-final)
	c0 := bytes.Repeat([]byte("A"), int(ChunkSizeV2))
	var nonceMax [12]byte
	copy(nonceMax[:], baseNonce[:])
	binary.BigEndian.PutUint64(nonceMax[4:], binary.BigEndian.Uint64(baseNonce[4:])^math.MaxUint64)
	aad0, err := buildChunkAAD(rawHdr, math.MaxUint64, ChunkSizeV2+gcmTagLen, 0, "bob.db")
	require.NoError(t, err)
	ct0 := aead.Seal(nil, nonceMax[:], c0, aad0)
	var fh [5]byte
	binary.BigEndian.PutUint32(fh[:4], ChunkSizeV2+gcmTagLen)
	twoFrames.Write(fh[:])
	twoFrames.Write(ct0)
	// Append a valid-looking 2nd frame header so reader attempts chunkIndex overflow check
	binary.BigEndian.PutUint32(fh[:4], gcmTagLen)
	fh[4] = 1
	twoFrames.Write(fh[:])
	twoFrames.Write(make([]byte, gcmTagLen))

	dr2Iface, _, err := NewDecryptReaderV2(bytes.NewReader(twoFrames.Bytes()), kr, "bob.db")
	require.NoError(t, err)
	dr2 := dr2Iface.(*decryptReaderV2)
	dr2.chunkIndex = math.MaxUint64
	_, err = io.ReadAll(dr2)
	assert.ErrorContains(t, err, "chunk index overflow")
}

func TestLegacyV1Hardening(t *testing.T) {
	withFastArgon2(t)
	secret := []byte("v1-secret")
	c, err := NewCrypter(secret, nil)
	require.NoError(t, err)

	// Zero-length salt rejected by NewLegacyV1DecryptReader
	_, err = NewLegacyV1DecryptReader(bytes.NewReader(nil), secret, []byte{}, false)
	assert.ErrorContains(t, err, "invalid salt length")

	enc, err := c.Encrypt([]byte("hello legacy"))
	require.NoError(t, err)

	// hdr[4] = 2 rejected
	badFlag := append([]byte(nil), enc...)
	badFlag[nonceLen+4] = 2
	_, err = c.Decrypt(badFlag)
	assert.ErrorContains(t, err, "invalid chunk final flag")

	// Trailing bytes rejected
	trailing := append(append([]byte(nil), enc...), 0x99)
	_, err = c.Decrypt(trailing)
	assert.ErrorContains(t, err, "trailing data")

	// Truncated rejected
	_, err = c.Decrypt(enc[:len(enc)-3])
	assert.Error(t, err)

	// Exact full chunk (65536 bytes): stripping empty final frame and flipping hdr[4] 0->1 rejected
	fullChunkEnc, err := c.Encrypt(bytes.Repeat([]byte("F"), chunkSize))
	require.NoError(t, err)
	truncatedFull := append([]byte(nil), fullChunkEnc[:nonceLen+5+chunkSize+gcmTagLen]...)
	truncatedFull[nonceLen+4] = 1
	_, err = c.Decrypt(truncatedFull)
	assert.ErrorContains(t, err, "invalid final chunk size")
}

func TestLegacyV1ProductionArgon2AndCIFallback(t *testing.T) {
	// Hardcoded golden fixtures generated independently for:
	// - production Argon2id (15, 65536, 4)
	// - legacy CI Argon2id (1, 16384, 1)
	const (
		prodSmallHex = "6e6f6e63656e6f6e636531320000002301d89b93430920fdcc3011bf875b9f133bd59754bb3ff40927072752afc433ce959a7e08"
		ciSmallHex   = "6e6f6e63656e6f6e6365313200000021012781b91cf8d0755d3f54e2d65953c3ec126cf5ac59c1f2f0d8d764ece1061ab7fa"
	)
	secret := []byte("golden-v1-secret")
	salt := []byte("0123456789abcdef")

	prodBytes, err := hex.DecodeString(prodSmallHex)
	require.NoError(t, err)
	ciBytes, err := hex.DecodeString(ciSmallHex)
	require.NoError(t, err)

	// 1. Golden production fixture decrypts with real prod params (15, 65536, 4)
	drProd, err := NewLegacyV1DecryptReader(bytes.NewReader(prodBytes), secret, salt, false)
	require.NoError(t, err)
	gotProd, err := io.ReadAll(drProd)
	require.NoError(t, err)
	assert.Equal(t, []byte("golden-prod-payload"), gotProd)

	// Use fast distinct primary params (time=2 != legacyCI time=1) for repeated fallback/mixed checks
	// so CI stays fast while still exercising the real (1, 16384, 1) fallback path.
	prev := activeArgon2Params
	fastDistinctParams := argon2Params{time: 2, memKiB: 16 * 1024, threads: 1}
	activeArgon2Params = fastDistinctParams
	t.Cleanup(func() {
		activeArgon2Params = prev
	})

	// 2. Golden CI fixture fails when allowLegacyCI=false, succeeds when allowLegacyCI=true
	drNoCI, err := NewLegacyV1DecryptReader(bytes.NewReader(ciBytes), secret, salt, false)
	require.NoError(t, err)
	_, err = io.ReadAll(drNoCI)
	assert.ErrorContains(t, err, "failed to decrypt artifact")

	drWithCI, err := NewLegacyV1DecryptReader(bytes.NewReader(ciBytes), secret, salt, true)
	require.NoError(t, err)
	gotCI, err := io.ReadAll(drWithCI)
	require.NoError(t, err)
	assert.Equal(t, []byte("golden-ci-payload"), gotCI)

	// 3. Mixed 2-chunk stream (chunk 0 under primary params, chunk 1 under CI params):
	// proves chunk-1 auth failure NEVER triggers legacy CI fallback even when allowLegacyCI=true.
	primaryKey := deriveKeyWithParams(secret, salt, fastDistinctParams)
	ciKey := deriveKeyWithParams(secret, salt, legacyCIArgon2Params)
	primaryAEAD, err := newGCMFromKey(primaryKey)
	require.NoError(t, err)
	ciAEAD, err := newGCMFromKey(ciKey)
	require.NoError(t, err)

	baseNonce := [nonceLen]byte{'m', 'i', 'x', 'e', 'd', 'n', 'o', 'n', 'c', 'e', '1', '2'}
	var mixed bytes.Buffer
	mixed.Write(baseNonce[:])

	ct0 := primaryAEAD.Seal(nil, baseNonce[:], bytes.Repeat([]byte("A"), chunkSize), nil)
	var h0 [5]byte
	binary.BigEndian.PutUint32(h0[:4], uint32(len(ct0)))
	mixed.Write(h0[:])
	mixed.Write(ct0)

	n1 := deriveChunkNonce(baseNonce, 1)
	ct1 := ciAEAD.Seal(nil, n1[:], []byte("chunk1-ci"), nil)
	var h1 [5]byte
	binary.BigEndian.PutUint32(h1[:4], uint32(len(ct1)))
	h1[4] = 1
	mixed.Write(h1[:])
	mixed.Write(ct1)

	drMixed, err := NewLegacyV1DecryptReader(bytes.NewReader(mixed.Bytes()), secret, salt, true)
	require.NoError(t, err)
	_, err = io.ReadAll(drMixed)
	assert.ErrorContains(t, err, "failed to decrypt artifact")
}
