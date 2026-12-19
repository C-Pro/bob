package backup

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/cipher"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"bob/internal/objectstore"
)

// Test-only legacy BOBB v1 and plaintext manifest writers (retired from production in Phase 5).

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

func EncodeSnapshot(snapshotPath string, secret string, w io.Writer) error {
	snapFile, err := os.Open(snapshotPath)
	if err != nil {
		return fmt.Errorf("failed to open snapshot file: %w", err)
	}
	defer func() { _ = snapFile.Close() }()

	crypter, err := NewCrypter([]byte(secret), nil)
	if err != nil {
		return fmt.Errorf("failed to initialize crypter: %w", err)
	}

	h := Header{
		Version: HeaderVersion1,
		Salt:    crypter.Salt(),
	}
	if err := WriteHeader(w, h); err != nil {
		return fmt.Errorf("failed to write artifact header: %w", err)
	}

	encWriter, err := crypter.EncryptWriter(w)
	if err != nil {
		return fmt.Errorf("failed to initialize encrypt writer: %w", err)
	}

	gw := gzip.NewWriter(encWriter)
	if _, err := io.Copy(gw, snapFile); err != nil {
		_ = gw.Close()
		_ = encWriter.Close()
		return fmt.Errorf("gzip compression failed: %w", err)
	}
	if err := gw.Close(); err != nil {
		_ = encWriter.Close()
		return fmt.Errorf("gzip writer close failed: %w", err)
	}
	if err := encWriter.Close(); err != nil {
		return fmt.Errorf("encrypt writer close failed: %w", err)
	}

	return nil
}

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
