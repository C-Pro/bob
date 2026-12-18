package backup

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"bob/internal/config"

	"golang.org/x/crypto/argon2"
)

const (
	// SaltLen is the default byte length of the KDF salt.
	SaltLen = 16
	keyLen  = 32

	chunkSize = 64 * 1024 // 64 KiB chunk size for streaming AEAD
	nonceLen  = 12

	v2ArtifactInfoDomain = "bob/backup/v2/artifact"
	v2ChunkAADDomain     = "bob/backup/v2/chunk"
)

type argon2Params struct {
	time    uint32
	memKiB  uint32
	threads uint8
}

var (
	prodArgon2Params     = argon2Params{time: 15, memKiB: 64 * 1024, threads: 4}
	legacyCIArgon2Params = argon2Params{time: 1, memKiB: 16 * 1024, threads: 1}
	// activeArgon2Params defaults to production parameters; tests may override via withFastArgon2.
	activeArgon2Params = prodArgon2Params
)

// DeriveArtifactKey derives a unique 32-byte AES-256-GCM key for a BOBB v2 artifact via HKDF-SHA256.
func DeriveArtifactKey(masterKey [config.BackupKeyLen]byte, hdr HeaderV2) ([]byte, error) {
	if err := hdr.Validate(); err != nil {
		return nil, err
	}
	info := make([]byte, 0, len(v2ArtifactInfoDomain)+1+16+16)
	info = append(info, v2ArtifactInfoDomain...)
	info = append(info, hdr.ArtifactType)
	info = append(info, hdr.GenerationID[:]...)
	info = append(info, hdr.ObjectID[:]...)
	return hkdf.Key(sha256.New, masterKey[:], hdr.Salt[:], string(info), config.BackupKeyLen)
}

// NewAEADV2 constructs an AES-256-GCM cipher for a BOBB v2 artifact.
func NewAEADV2(masterKey [config.BackupKeyLen]byte, hdr HeaderV2) (cipher.AEAD, error) {
	artifactKey, err := DeriveArtifactKey(masterKey, hdr)
	if err != nil {
		return nil, err
	}
	defer clear(artifactKey)

	block, err := aes.NewCipher(artifactKey)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCM(block)
}

func buildChunkAAD(rawHeader [HeaderV2Len]byte, chunkIndex uint64, ciphertextLen uint32, finalFlag byte, logicalName string) ([]byte, error) {
	if logicalName == "" {
		return nil, fmt.Errorf("backup: logical name cannot be empty")
	}
	if len(logicalName) > math.MaxUint16 {
		return nil, fmt.Errorf("backup: logical name too long: %d", len(logicalName))
	}
	aad := make([]byte, 0, len(v2ChunkAADDomain)+int(HeaderV2Len)+8+4+1+2+len(logicalName))
	aad = append(aad, v2ChunkAADDomain...)
	aad = append(aad, rawHeader[:]...)
	var tmp8 [8]byte
	binary.BigEndian.PutUint64(tmp8[:], chunkIndex)
	aad = append(aad, tmp8[:]...)
	var tmp4 [4]byte
	binary.BigEndian.PutUint32(tmp4[:], ciphertextLen)
	aad = append(aad, tmp4[:]...)
	aad = append(aad, finalFlag)
	var tmp2 [2]byte
	binary.BigEndian.PutUint16(tmp2[:], uint16(len(logicalName)))
	aad = append(aad, tmp2[:]...)
	aad = append(aad, logicalName...)
	return aad, nil
}

// NewEncryptWriterV2 writes the 108-byte HeaderV2 and returns an io.WriteCloser that encrypts 64 KiB chunks with full AAD.
func NewEncryptWriterV2(w io.Writer, activeKey config.BackupKey, hdr HeaderV2, logicalName string) (io.WriteCloser, error) {
	if err := hdr.Validate(); err != nil {
		return nil, err
	}
	if err := ValidateArtifactLogicalName(hdr.ArtifactType, logicalName); err != nil {
		return nil, err
	}
	if subtle.ConstantTimeCompare(hdr.KeyID[:], activeKey.ID[:]) != 1 {
		return nil, fmt.Errorf("backup: header kid %x does not match active key %s", hdr.KeyID, activeKey.IDHex())
	}

	aead, err := NewAEADV2(activeKey.Key, hdr)
	if err != nil {
		return nil, err
	}
	rawHeader, err := WriteHeaderV2(w, hdr)
	if err != nil {
		return nil, fmt.Errorf("backup: failed to write v2 header: %w", err)
	}

	return &encryptWriterV2{
		w:           w,
		aead:        aead,
		rawHeader:   rawHeader,
		baseNonce:   hdr.BaseNonce,
		logicalName: logicalName,
		buf:         make([]byte, 0, ChunkSizeV2),
	}, nil
}

type encryptWriterV2 struct {
	w           io.Writer
	aead        cipher.AEAD
	rawHeader   [HeaderV2Len]byte
	baseNonce   [nonceLen]byte
	logicalName string
	chunkIndex  uint64
	exhausted   bool
	buf         []byte
	closed      bool
}

func (ew *encryptWriterV2) Write(p []byte) (int, error) {
	if ew.closed {
		return 0, fmt.Errorf("write on closed encryptWriterV2")
	}
	total := len(p)
	for len(p) > 0 {
		avail := int(ChunkSizeV2) - len(ew.buf)
		if avail > len(p) {
			avail = len(p)
		}
		ew.buf = append(ew.buf, p[:avail]...)
		p = p[avail:]
		if len(ew.buf) == int(ChunkSizeV2) {
			if err := ew.flushChunk(false); err != nil {
				return 0, err
			}
		}
	}
	return total, nil
}

func (ew *encryptWriterV2) Close() error {
	if ew.closed {
		return nil
	}
	ew.closed = true
	return ew.flushChunk(true)
}

func (ew *encryptWriterV2) flushChunk(isLast bool) error {
	if ew.exhausted {
		return fmt.Errorf("backup: chunk index overflow")
	}
	currentIdx := ew.chunkIndex
	if ew.chunkIndex == math.MaxUint64 {
		ew.exhausted = true
	} else {
		ew.chunkIndex++
	}

	var finalFlag byte
	if isLast {
		finalFlag = 1
	}
	ciphertextLen := uint32(len(ew.buf) + gcmTagLen)
	aad, err := buildChunkAAD(ew.rawHeader, currentIdx, ciphertextLen, finalFlag, ew.logicalName)
	if err != nil {
		return err
	}

	nonce := deriveChunkNonce(ew.baseNonce, currentIdx)
	ciphertext := ew.aead.Seal(nil, nonce[:], ew.buf, aad)
	clear(ew.buf)
	ew.buf = ew.buf[:0]

	var hdr [5]byte
	binary.BigEndian.PutUint32(hdr[:4], ciphertextLen)
	hdr[4] = finalFlag

	if _, err := ew.w.Write(hdr[:]); err != nil {
		return fmt.Errorf("backup: failed to write chunk header: %w", err)
	}
	if _, err := ew.w.Write(ciphertext); err != nil {
		return fmt.Errorf("backup: failed to write chunk ciphertext: %w", err)
	}
	return nil
}

// NewDecryptReaderV2 reads and validates HeaderV2 from r, resolves the key from keyring by kid,
// and returns a streaming decrypting reader enforcing full AAD and strict EOF framing.
func NewDecryptReaderV2(r io.Reader, keyring *config.BackupKeyring, logicalName string) (io.Reader, HeaderV2, error) {
	if keyring == nil {
		return nil, HeaderV2{}, fmt.Errorf("backup: decryption keyring is nil")
	}

	hdr, rawHeader, err := ReadHeaderV2From(r)
	if err != nil {
		return nil, HeaderV2{}, err
	}
	if err := ValidateArtifactLogicalName(hdr.ArtifactType, logicalName); err != nil {
		return nil, HeaderV2{}, err
	}
	key, ok := keyring.Lookup(hdr.KeyID)
	if !ok {
		return nil, HeaderV2{}, fmt.Errorf("backup: no decryption key configured for kid %x", hdr.KeyID)
	}
	aead, err := NewAEADV2(key.Key, hdr)
	if err != nil {
		return nil, HeaderV2{}, err
	}

	return &decryptReaderV2{
		r:           r,
		aead:        aead,
		rawHeader:   rawHeader,
		baseNonce:   hdr.BaseNonce,
		logicalName: logicalName,
	}, hdr, nil
}

type decryptReaderV2 struct {
	r           io.Reader
	aead        cipher.AEAD
	rawHeader   [HeaderV2Len]byte
	baseNonce   [nonceLen]byte
	logicalName string
	chunkIndex  uint64
	exhausted   bool
	buf         []byte
	lastSeen    bool
	err         error
}

func (dr *decryptReaderV2) Read(p []byte) (int, error) {
	for len(dr.buf) == 0 {
		if dr.err != nil {
			return 0, dr.err
		}
		if dr.lastSeen {
			dr.err = io.EOF
			return 0, io.EOF
		}
		if err := dr.readNextChunk(); err != nil {
			dr.err = err
			return 0, err
		}
	}
	n := copy(p, dr.buf)
	dr.buf = dr.buf[n:]
	return n, nil
}

func (dr *decryptReaderV2) readNextChunk() error {
	var hdr [5]byte
	if _, err := io.ReadFull(dr.r, hdr[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return fmt.Errorf("backup: truncated encrypted stream")
		}
		return fmt.Errorf("backup: failed to read chunk header: %w", err)
	}

	ciphertextLen := binary.BigEndian.Uint32(hdr[:4])
	finalFlag := hdr[4]
	switch finalFlag {
	case 0:
		if ciphertextLen != ChunkSizeV2+gcmTagLen {
			return fmt.Errorf("backup: invalid non-final chunk length %d", ciphertextLen)
		}
	case 1:
		if ciphertextLen < gcmTagLen || ciphertextLen > ChunkSizeV2-1+gcmTagLen {
			return fmt.Errorf("backup: invalid final chunk length %d", ciphertextLen)
		}
	default:
		return fmt.Errorf("backup: invalid chunk final flag %d", finalFlag)
	}

	if dr.exhausted {
		return fmt.Errorf("backup: chunk index overflow")
	}
	currentIdx := dr.chunkIndex
	if dr.chunkIndex == math.MaxUint64 {
		dr.exhausted = true
	} else {
		dr.chunkIndex++
	}

	ciphertext := make([]byte, ciphertextLen)
	if _, err := io.ReadFull(dr.r, ciphertext); err != nil {
		return fmt.Errorf("backup: truncated chunk ciphertext: %w", err)
	}

	aad, err := buildChunkAAD(dr.rawHeader, currentIdx, ciphertextLen, finalFlag, dr.logicalName)
	if err != nil {
		return err
	}
	nonce := deriveChunkNonce(dr.baseNonce, currentIdx)
	plaintext, err := dr.aead.Open(nil, nonce[:], ciphertext, aad)
	if err != nil {
		return fmt.Errorf("backup: artifact authentication failed")
	}

	if finalFlag == 0 && len(plaintext) != int(ChunkSizeV2) {
		return fmt.Errorf("backup: non-final chunk plaintext size %d != %d", len(plaintext), ChunkSizeV2)
	}
	if finalFlag == 1 && len(plaintext) >= int(ChunkSizeV2) {
		return fmt.Errorf("backup: final chunk plaintext size %d >= %d", len(plaintext), ChunkSizeV2)
	}

	if finalFlag == 1 {
		if err := ensurePhysicalEOF(dr.r); err != nil {
			return err
		}
	}

	dr.buf = plaintext
	dr.lastSeen = finalFlag == 1
	return nil
}

func ensurePhysicalEOF(r io.Reader) error {
	var probe [1]byte
	n, err := io.ReadFull(r, probe[:])
	if n > 0 || err == nil || err == io.ErrUnexpectedEOF {
		return fmt.Errorf("backup: trailing data after final chunk")
	}
	if err != io.EOF {
		return fmt.Errorf("backup: failed to verify EOF after final chunk: %w", err)
	}
	return nil
}

// EncryptBytesV2 encrypts an in-memory payload using BOBB v2 framing and full AAD.
func EncryptBytesV2(activeKey config.BackupKey, hdr HeaderV2, logicalName string, plaintext []byte) ([]byte, error) {
	var buf bytes.Buffer
	ew, err := NewEncryptWriterV2(&buf, activeKey, hdr, logicalName)
	if err != nil {
		return nil, err
	}
	if _, err := ew.Write(plaintext); err != nil {
		_ = ew.Close()
		return nil, err
	}
	if err := ew.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// DecryptBytesV2 decrypts an in-memory BOBB v2 artifact bounded by maxPlaintext bytes.
func DecryptBytesV2(data []byte, keyring *config.BackupKeyring, logicalName string, maxPlaintext int64) ([]byte, HeaderV2, error) {
	if maxPlaintext < 0 || maxPlaintext == math.MaxInt64 {
		return nil, HeaderV2{}, fmt.Errorf("backup: invalid maxPlaintext %d", maxPlaintext)
	}
	dr, hdr, err := NewDecryptReaderV2(bytes.NewReader(data), keyring, logicalName)
	if err != nil {
		return nil, HeaderV2{}, err
	}
	out, err := io.ReadAll(io.LimitReader(dr, maxPlaintext+1))
	if err != nil {
		return nil, HeaderV2{}, err
	}
	if int64(len(out)) > maxPlaintext {
		return nil, HeaderV2{}, fmt.Errorf("backup: decrypted payload exceeds %d byte limit", maxPlaintext)
	}
	return out, hdr, nil
}

// Crypter handles legacy BOBB v1 AES-256-GCM streaming chunked encryption and decryption with derived Argon2id keys.
type Crypter struct {
	salt []byte
	aead cipher.AEAD
}

// NewCrypter creates an instance of Crypter.
// If salt is empty, a cryptographically random salt is generated.
func NewCrypter(secret []byte, salt []byte) (*Crypter, error) {
	var err error
	if len(salt) == 0 {
		if salt, err = genSalt(); err != nil {
			return nil, err
		}
	} else if len(salt) != SaltLen {
		return nil, fmt.Errorf("invalid salt length: expected %d, got %d", SaltLen, len(salt))
	}

	key := deriveKey(secret, salt)
	defer clear(key)

	aead, err := newGCMFromKey(key)
	if err != nil {
		return nil, err
	}

	return &Crypter{
		salt: salt,
		aead: aead,
	}, nil
}

func newGCMFromKey(key []byte) (cipher.AEAD, error) {
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCM(block)
}

// Salt returns a copy of the salt used for key derivation.
func (c *Crypter) Salt() []byte {
	saltCopy := make([]byte, len(c.salt))
	copy(saltCopy, c.salt)
	return saltCopy
}

// EncryptWriter returns an io.WriteCloser that encrypts written data in 64 KiB AES-256-GCM chunks to w.
func (c *Crypter) EncryptWriter(w io.Writer) (io.WriteCloser, error) {
	var baseNonce [nonceLen]byte
	if _, err := rand.Read(baseNonce[:]); err != nil {
		return nil, fmt.Errorf("failed to generate nonce: %w", err)
	}
	if _, err := w.Write(baseNonce[:]); err != nil {
		return nil, fmt.Errorf("failed to write nonce: %w", err)
	}

	return &encryptWriter{
		w:         w,
		aead:      c.aead,
		baseNonce: baseNonce,
		buf:       make([]byte, 0, chunkSize),
	}, nil
}

// DecryptReader returns an io.Reader that streams and decrypts 64 KiB AES-256-GCM chunks from r.
func (c *Crypter) DecryptReader(r io.Reader) (io.Reader, error) {
	var baseNonce [nonceLen]byte
	if _, err := io.ReadFull(r, baseNonce[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return nil, fmt.Errorf("backup: truncated encrypted stream: missing nonce")
		}
		return nil, fmt.Errorf("failed to read nonce: %w", err)
	}

	return &decryptReader{
		r:         r,
		aead:      c.aead,
		baseNonce: baseNonce,
	}, nil
}

// NewLegacyV1DecryptReader creates a hardened legacy BOBB v1 decrypting reader with optional chunk-0 CI Argon2id fallback.
func NewLegacyV1DecryptReader(r io.Reader, secret, salt []byte, allowLegacyCI bool) (io.Reader, error) {
	if len(salt) != SaltLen {
		return nil, fmt.Errorf("invalid salt length: expected %d, got %d", SaltLen, len(salt))
	}
	c, err := NewCrypter(secret, salt)
	if err != nil {
		return nil, err
	}
	var baseNonce [nonceLen]byte
	if _, err := io.ReadFull(r, baseNonce[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return nil, fmt.Errorf("backup: truncated encrypted stream: missing nonce")
		}
		return nil, fmt.Errorf("failed to read nonce: %w", err)
	}
	dr := &decryptReader{
		r:         r,
		aead:      c.aead,
		baseNonce: baseNonce,
	}
	if allowLegacyCI {
		dr.allowLegacyCI = true
		dr.fallbackSecret = append([]byte(nil), secret...)
		dr.fallbackSalt = append([]byte(nil), salt...)
	}
	return dr, nil
}

type encryptWriter struct {
	w          io.Writer
	aead       cipher.AEAD
	baseNonce  [nonceLen]byte
	chunkIndex uint64
	buf        []byte
	closed     bool
}

func (ew *encryptWriter) Write(p []byte) (int, error) {
	if ew.closed {
		return 0, fmt.Errorf("write on closed encryptWriter")
	}
	total := len(p)
	for len(p) > 0 {
		avail := chunkSize - len(ew.buf)
		if avail > len(p) {
			avail = len(p)
		}
		ew.buf = append(ew.buf, p[:avail]...)
		p = p[avail:]
		if len(ew.buf) == chunkSize {
			if err := ew.flushChunk(false); err != nil {
				return 0, err
			}
		}
	}
	return total, nil
}

func (ew *encryptWriter) Close() error {
	if ew.closed {
		return nil
	}
	ew.closed = true
	return ew.flushChunk(true)
}

func (ew *encryptWriter) flushChunk(isLast bool) error {
	nonce := deriveChunkNonce(ew.baseNonce, ew.chunkIndex)
	ew.chunkIndex++

	ciphertext := ew.aead.Seal(nil, nonce[:], ew.buf, nil)
	ew.buf = ew.buf[:0]

	var hdr [5]byte
	binary.BigEndian.PutUint32(hdr[:4], uint32(len(ciphertext)))
	if isLast {
		hdr[4] = 1
	} else {
		hdr[4] = 0
	}

	if _, err := ew.w.Write(hdr[:]); err != nil {
		return fmt.Errorf("failed to write chunk header: %w", err)
	}
	if _, err := ew.w.Write(ciphertext); err != nil {
		return fmt.Errorf("failed to write chunk ciphertext: %w", err)
	}
	return nil
}

type decryptReader struct {
	r              io.Reader
	aead           cipher.AEAD
	baseNonce      [nonceLen]byte
	chunkIndex     uint64
	exhausted      bool
	buf            []byte
	lastSeen       bool
	err            error
	allowLegacyCI  bool
	fallbackSecret []byte
	fallbackSalt   []byte
}

func (dr *decryptReader) clearFallback() {
	clear(dr.fallbackSecret)
	dr.fallbackSecret = nil
	clear(dr.fallbackSalt)
	dr.fallbackSalt = nil
	dr.allowLegacyCI = false
}

func (dr *decryptReader) Read(p []byte) (int, error) {
	for len(dr.buf) == 0 {
		if dr.err != nil {
			return 0, dr.err
		}
		if dr.lastSeen {
			dr.err = io.EOF
			return 0, io.EOF
		}
		if err := dr.readNextChunk(); err != nil {
			dr.err = err
			return 0, err
		}
	}
	n := copy(p, dr.buf)
	dr.buf = dr.buf[n:]
	return n, nil
}

func (dr *decryptReader) readNextChunk() error {
	var hdr [5]byte
	if _, err := io.ReadFull(dr.r, hdr[:]); err != nil {
		dr.clearFallback()
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return fmt.Errorf("backup: truncated encrypted stream")
		}
		return fmt.Errorf("failed to read chunk header: %w", err)
	}

	chunkLen := binary.BigEndian.Uint32(hdr[:4])
	switch hdr[4] {
	case 0:
		if chunkLen != chunkSize+gcmTagLen {
			dr.clearFallback()
			return fmt.Errorf("backup: invalid non-final chunk size %d", chunkLen)
		}
	case 1:
		if chunkLen < gcmTagLen || chunkLen > chunkSize-1+gcmTagLen {
			dr.clearFallback()
			return fmt.Errorf("backup: invalid final chunk size %d", chunkLen)
		}
	default:
		dr.clearFallback()
		return fmt.Errorf("backup: invalid chunk final flag %d", hdr[4])
	}
	isLast := hdr[4] == 1

	if dr.exhausted {
		dr.clearFallback()
		return fmt.Errorf("backup: chunk index overflow")
	}
	currentIdx := dr.chunkIndex
	if dr.chunkIndex == math.MaxUint64 {
		dr.exhausted = true
	} else {
		dr.chunkIndex++
	}

	ciphertext := make([]byte, chunkLen)
	if _, err := io.ReadFull(dr.r, ciphertext); err != nil {
		dr.clearFallback()
		return fmt.Errorf("backup: truncated chunk ciphertext: %w", err)
	}

	nonce := deriveChunkNonce(dr.baseNonce, currentIdx)
	plaintext, err := dr.aead.Open(nil, nonce[:], ciphertext, nil)
	if err != nil && currentIdx == 0 && dr.allowLegacyCI && activeArgon2Params != legacyCIArgon2Params && len(dr.fallbackSecret) > 0 {
		fbKey := deriveKeyWithParams(dr.fallbackSecret, dr.fallbackSalt, legacyCIArgon2Params)
		fbAEAD, fbErr := newGCMFromKey(fbKey)
		clear(fbKey)
		if fbErr == nil {
			if fbPlain, openErr := fbAEAD.Open(nil, nonce[:], ciphertext, nil); openErr == nil {
				dr.aead = fbAEAD
				plaintext = fbPlain
				err = nil
			}
		}
	}
	dr.clearFallback()

	if err != nil {
		return fmt.Errorf("failed to decrypt artifact (wrong SECRET?): %w", err)
	}

	if !isLast && len(plaintext) != chunkSize {
		return fmt.Errorf("backup: non-final chunk plaintext size %d != %d", len(plaintext), chunkSize)
	}
	if isLast && len(plaintext) >= chunkSize {
		return fmt.Errorf("backup: final chunk plaintext size %d >= %d", len(plaintext), chunkSize)
	}

	if isLast {
		if err := ensurePhysicalEOF(dr.r); err != nil {
			return err
		}
	}

	dr.buf = plaintext
	dr.lastSeen = isLast
	return nil
}

func deriveChunkNonce(base [nonceLen]byte, index uint64) [nonceLen]byte {
	out := base
	idx := binary.BigEndian.Uint64(base[4:]) ^ index
	binary.BigEndian.PutUint64(out[4:], idx)
	return out
}

func genSalt() ([]byte, error) {
	salt := make([]byte, SaltLen)
	if _, err := rand.Read(salt); err != nil {
		return nil, err
	}
	return salt, nil
}

func deriveKeyWithParams(secret, salt []byte, p argon2Params) []byte {
	return argon2.IDKey(secret, salt, p.time, p.memKiB, p.threads, keyLen)
}

func deriveKey(secret, salt []byte) []byte {
	return deriveKeyWithParams(secret, salt, activeArgon2Params)
}

// Encrypt encrypts data into a byte slice using the streaming chunked AEAD format.
func (c *Crypter) Encrypt(data []byte) ([]byte, error) {
	var buf bytes.Buffer
	ew, err := c.EncryptWriter(&buf)
	if err != nil {
		return nil, err
	}
	if _, err := ew.Write(data); err != nil {
		_ = ew.Close()
		return nil, err
	}
	if err := ew.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Decrypt decrypts ciphertext produced by Encrypt.
func (c *Crypter) Decrypt(data []byte) ([]byte, error) {
	dr, err := c.DecryptReader(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	return io.ReadAll(dr)
}
