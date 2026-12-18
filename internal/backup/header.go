package backup

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"io"
	"regexp"

	"bob/internal/config"

	"github.com/google/uuid"
)

var dmDBNamePattern = regexp.MustCompile(`^dm_[A-Za-z0-9_-]+\.db$`)

// ValidateDBName verifies that name is a recognized Bob SQLite database filename.
func ValidateDBName(name string) error {
	if name == "bob.db" || name == "townhall.db" || dmDBNamePattern.MatchString(name) {
		return nil
	}
	return fmt.Errorf("backup: unrecognized database filename %q", name)
}

// ValidateArtifactLogicalName verifies that logicalName is valid for artifactType.
func ValidateArtifactLogicalName(artifactType byte, logicalName string) error {
	switch artifactType {
	case ArtifactManifest:
		if logicalName != "manifest.bobb" {
			return fmt.Errorf("backup: manifest logical name must be manifest.bobb, got %q", logicalName)
		}
		return nil
	case ArtifactSnapshot:
		return ValidateDBName(logicalName)
	default:
		return fmt.Errorf("backup: unsupported artifact type %d", artifactType)
	}
}

// Magic is the 4-byte identifier for Bob backup artifacts.
var Magic = [4]byte{'B', 'O', 'B', 'B'}

const (
	HeaderVersion1 byte   = 1
	HeaderVersion2 byte   = 2
	HeaderV2Len    uint16 = 108
	ChunkSizeV2    uint32 = 65536

	ArtifactSnapshot byte = 1
	ArtifactManifest byte = 2

	CipherAES256GCM byte = 1
	KDFHKDFSHA256   byte = 1

	CompressionNone byte = 0
	CompressionGzip byte = 1

	gcmTagLen = 16

	MaxSnapshotBytes int64 = 5 << 30
	MaxManifestBytes int64 = 16 << 20
)

// Header describes the metadata header of a legacy BOBB v1 backup artifact.
type Header struct {
	Version byte
	Salt    []byte
}

// HeaderV2 describes the fixed 108-byte big-endian BOBB v2 header.
type HeaderV2 struct {
	Magic         [4]byte
	Version       byte
	ArtifactType  byte
	CipherSuite   byte
	KDF           byte
	Compression   byte
	Flags         byte
	HeaderLen     uint16
	ChunkSize     uint32
	Argon2Time    uint32
	Argon2MemKiB  uint32
	Argon2Threads byte
	Reserved1     [3]byte
	KeyID         [config.BackupKeyIDLen]byte
	Salt          [16]byte
	BaseNonce     [12]byte
	GenerationID  [16]byte
	ObjectID      [16]byte
	Reserved2     [4]byte
}

// NewHeaderV2 constructs a validated BOBB v2 header with a fresh random BaseNonce.
func NewHeaderV2(artifactType byte, keyID [config.BackupKeyIDLen]byte, salt [16]byte, genID, objID uuid.UUID) (HeaderV2, error) {
	if genID.Version() != 4 || genID.Variant() != uuid.RFC4122 {
		return HeaderV2{}, fmt.Errorf("backup: generation ID must be UUIDv4")
	}
	if objID.Version() != 4 || objID.Variant() != uuid.RFC4122 {
		return HeaderV2{}, fmt.Errorf("backup: object ID must be UUIDv4")
	}

	var compression byte
	switch artifactType {
	case ArtifactSnapshot:
		compression = CompressionGzip
	case ArtifactManifest:
		compression = CompressionNone
	default:
		return HeaderV2{}, fmt.Errorf("backup: unsupported artifact type %d", artifactType)
	}

	var baseNonce [12]byte
	if _, err := rand.Read(baseNonce[:]); err != nil {
		return HeaderV2{}, fmt.Errorf("backup: failed to generate base nonce: %w", err)
	}

	h := HeaderV2{
		Magic:        Magic,
		Version:      HeaderVersion2,
		ArtifactType: artifactType,
		CipherSuite:  CipherAES256GCM,
		KDF:          KDFHKDFSHA256,
		Compression:  compression,
		HeaderLen:    HeaderV2Len,
		ChunkSize:    ChunkSizeV2,
		KeyID:        keyID,
		Salt:         salt,
		BaseNonce:    baseNonce,
		GenerationID: [16]byte(genID),
		ObjectID:     [16]byte(objID),
	}
	if err := h.Validate(); err != nil {
		return HeaderV2{}, err
	}
	return h, nil
}

// Validate checks every fixed constant, reserved field, pairing rule, and UUIDv4 field in HeaderV2.
func (h HeaderV2) Validate() error {
	if h.Magic != Magic {
		return fmt.Errorf("backup: bad magic")
	}
	if h.Version != HeaderVersion2 {
		return fmt.Errorf("backup: unsupported header version %d", h.Version)
	}
	if h.CipherSuite != CipherAES256GCM {
		return fmt.Errorf("backup: unsupported cipher suite %d", h.CipherSuite)
	}
	if h.KDF != KDFHKDFSHA256 {
		return fmt.Errorf("backup: unsupported KDF %d", h.KDF)
	}
	switch h.ArtifactType {
	case ArtifactSnapshot:
		if h.Compression != CompressionGzip {
			return fmt.Errorf("backup: snapshot artifact requires gzip compression, got %d", h.Compression)
		}
	case ArtifactManifest:
		if h.Compression != CompressionNone {
			return fmt.Errorf("backup: manifest artifact requires compression none, got %d", h.Compression)
		}
	default:
		return fmt.Errorf("backup: unsupported artifact type %d", h.ArtifactType)
	}
	if h.Flags != 0 {
		return fmt.Errorf("backup: non-zero header flags %d", h.Flags)
	}
	if h.HeaderLen != HeaderV2Len {
		return fmt.Errorf("backup: invalid header length %d", h.HeaderLen)
	}
	if h.ChunkSize != ChunkSizeV2 {
		return fmt.Errorf("backup: unsupported chunk size %d", h.ChunkSize)
	}
	if h.Argon2Time != 0 || h.Argon2MemKiB != 0 || h.Argon2Threads != 0 {
		return fmt.Errorf("backup: non-zero Argon2 parameters for HKDF header")
	}
	if h.Reserved1 != [3]byte{} || h.Reserved2 != [4]byte{} {
		return fmt.Errorf("backup: non-zero reserved header bytes")
	}

	genUUID, err := uuid.FromBytes(h.GenerationID[:])
	if err != nil || genUUID.Version() != 4 || genUUID.Variant() != uuid.RFC4122 {
		return fmt.Errorf("backup: invalid generation UUIDv4 in header")
	}
	objUUID, err := uuid.FromBytes(h.ObjectID[:])
	if err != nil || objUUID.Version() != 4 || objUUID.Variant() != uuid.RFC4122 {
		return fmt.Errorf("backup: invalid object UUIDv4 in header")
	}
	return nil
}

// MarshalBinary serializes HeaderV2 into its canonical 108-byte big-endian representation.
func (h HeaderV2) MarshalBinary() ([HeaderV2Len]byte, error) {
	var raw [HeaderV2Len]byte
	if err := h.Validate(); err != nil {
		return raw, err
	}
	copy(raw[0:4], h.Magic[:])
	raw[4] = h.Version
	raw[5] = h.ArtifactType
	raw[6] = h.CipherSuite
	raw[7] = h.KDF
	raw[8] = h.Compression
	raw[9] = h.Flags
	binary.BigEndian.PutUint16(raw[10:12], h.HeaderLen)
	binary.BigEndian.PutUint32(raw[12:16], h.ChunkSize)
	binary.BigEndian.PutUint32(raw[16:20], h.Argon2Time)
	binary.BigEndian.PutUint32(raw[20:24], h.Argon2MemKiB)
	raw[24] = h.Argon2Threads
	copy(raw[25:28], h.Reserved1[:])
	copy(raw[28:44], h.KeyID[:])
	copy(raw[44:60], h.Salt[:])
	copy(raw[60:72], h.BaseNonce[:])
	copy(raw[72:88], h.GenerationID[:])
	copy(raw[88:104], h.ObjectID[:])
	copy(raw[104:108], h.Reserved2[:])
	return raw, nil
}

// ParseHeaderV2 parses and validates a 108-byte BOBB v2 header.
func ParseHeaderV2(raw []byte) (HeaderV2, error) {
	if len(raw) != int(HeaderV2Len) {
		return HeaderV2{}, fmt.Errorf("backup: invalid v2 header length %d", len(raw))
	}
	var h HeaderV2
	copy(h.Magic[:], raw[0:4])
	h.Version = raw[4]
	h.ArtifactType = raw[5]
	h.CipherSuite = raw[6]
	h.KDF = raw[7]
	h.Compression = raw[8]
	h.Flags = raw[9]
	h.HeaderLen = binary.BigEndian.Uint16(raw[10:12])
	h.ChunkSize = binary.BigEndian.Uint32(raw[12:16])
	h.Argon2Time = binary.BigEndian.Uint32(raw[16:20])
	h.Argon2MemKiB = binary.BigEndian.Uint32(raw[20:24])
	h.Argon2Threads = raw[24]
	copy(h.Reserved1[:], raw[25:28])
	copy(h.KeyID[:], raw[28:44])
	copy(h.Salt[:], raw[44:60])
	copy(h.BaseNonce[:], raw[60:72])
	copy(h.GenerationID[:], raw[72:88])
	copy(h.ObjectID[:], raw[88:104])
	copy(h.Reserved2[:], raw[104:108])

	if err := h.Validate(); err != nil {
		return HeaderV2{}, err
	}
	return h, nil
}

// ReadHeaderV2From reads and validates a 108-byte BOBB v2 header from r, returning both the parsed struct and raw bytes.
func ReadHeaderV2From(r io.Reader) (HeaderV2, [HeaderV2Len]byte, error) {
	var raw [HeaderV2Len]byte
	if _, err := io.ReadFull(r, raw[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return HeaderV2{}, raw, fmt.Errorf("backup: artifact too short")
		}
		return HeaderV2{}, raw, fmt.Errorf("backup: failed to read header: %w", err)
	}
	h, err := ParseHeaderV2(raw[:])
	if err != nil {
		return HeaderV2{}, raw, err
	}
	return h, raw, nil
}

// WriteHeaderV2 serializes and writes HeaderV2 to w, returning the exact canonical header bytes.
func WriteHeaderV2(w io.Writer, h HeaderV2) ([HeaderV2Len]byte, error) {
	raw, err := h.MarshalBinary()
	if err != nil {
		return raw, err
	}
	if _, err := w.Write(raw[:]); err != nil {
		return raw, err
	}
	return raw, nil
}

// WriteHeader writes the legacy v1 backup artifact header to w. If payload is provided, it is appended to w.
func WriteHeader(w io.Writer, h Header, payload ...[]byte) error {
	if len(h.Salt) > 255 {
		return fmt.Errorf("backup: salt too long: %d", len(h.Salt))
	}
	version := h.Version
	if version == 0 {
		version = HeaderVersion1
	}
	if version != HeaderVersion1 {
		return fmt.Errorf("backup: unsupported header version %d", version)
	}

	var buf bytes.Buffer
	buf.Write(Magic[:])
	buf.WriteByte(version)
	buf.WriteByte(byte(len(h.Salt)))
	buf.Write(h.Salt)

	if _, err := w.Write(buf.Bytes()); err != nil {
		return err
	}
	for _, p := range payload {
		if _, err := w.Write(p); err != nil {
			return err
		}
	}
	return nil
}

// ReadHeaderFrom reads and parses the legacy v1 Header from r.
func ReadHeaderFrom(r io.Reader) (Header, error) {
	const fixedLen = 4 + 1 + 1 // magic (4) + version (1) + saltLen (1)
	var prefix [fixedLen]byte
	if _, err := io.ReadFull(r, prefix[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return Header{}, fmt.Errorf("backup: artifact too short")
		}
		return Header{}, fmt.Errorf("backup: failed to read header: %w", err)
	}
	if !bytes.Equal(prefix[:4], Magic[:]) {
		return Header{}, fmt.Errorf("backup: bad magic")
	}
	version := prefix[4]
	if version != HeaderVersion1 {
		return Header{}, fmt.Errorf("backup: unsupported header version %d", version)
	}
	saltLen := int(prefix[5])
	if saltLen != SaltLen {
		return Header{}, fmt.Errorf("backup: invalid v1 salt length %d", saltLen)
	}
	salt := make([]byte, saltLen)
	if _, err := io.ReadFull(r, salt); err != nil {
		return Header{}, fmt.Errorf("backup: truncated salt in header")
	}

	return Header{
		Version: version,
		Salt:    salt,
	}, nil
}

// ReadHeader parses the legacy v1 header from data and returns the parsed Header and remaining payload bytes.
func ReadHeader(data []byte) (Header, []byte, error) {
	r := bytes.NewReader(data)
	h, err := ReadHeaderFrom(r)
	if err != nil {
		return Header{}, nil, err
	}
	remaining, _ := io.ReadAll(r)
	return h, remaining, nil
}
