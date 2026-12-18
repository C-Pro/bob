package backup

import (
	"bufio"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"hash"
	"io"
	"os"
	"path/filepath"

	"bob/internal/config"
)

// maxSnapshotBytes caps single snapshot plaintext size at 5 GiB (overridable in tests).
var maxSnapshotBytes = MaxSnapshotBytes

// EncodedArtifact reports the exact streaming byte counts and ciphertext digest of an encoded snapshot.
type EncodedArtifact struct {
	PlaintextSize  int64
	CiphertextSize int64
	SHA256         string
}

type contextReader struct {
	ctx context.Context
	r   io.Reader
}

func (cr *contextReader) Read(p []byte) (int, error) {
	if err := cr.ctx.Err(); err != nil {
		return 0, err
	}
	return cr.r.Read(p)
}

type countingHashWriter struct {
	w io.Writer
	h hash.Hash
	n int64
}

func (chw *countingHashWriter) Write(p []byte) (int, error) {
	written, err := chw.w.Write(p)
	if written > 0 {
		chw.n += int64(written)
		_, _ = chw.h.Write(p[:written])
	}
	return written, err
}

// EncodeSnapshotV2 streams a SQLite snapshot through gzip compression and BOBB v2 encryption
// to w, enforcing maxSnapshotBytes and computing plaintext/ciphertext sizes and ciphertext SHA-256.
func EncodeSnapshotV2(ctx context.Context, snapshotPath string, activeKey config.BackupKey, hdr HeaderV2, logicalName string, w io.Writer) (EncodedArtifact, error) {
	if hdr.ArtifactType != ArtifactSnapshot || hdr.Compression != CompressionGzip {
		return EncodedArtifact{}, fmt.Errorf("backup: EncodeSnapshotV2 requires snapshot gzip header")
	}
	if err := ctx.Err(); err != nil {
		return EncodedArtifact{}, err
	}

	snapFile, err := os.Open(snapshotPath)
	if err != nil {
		return EncodedArtifact{}, fmt.Errorf("failed to open snapshot file: %w", err)
	}
	defer func() { _ = snapFile.Close() }()

	chw := &countingHashWriter{
		w: w,
		h: sha256.New(),
	}
	encWriter, err := NewEncryptWriterV2(chw, activeKey, hdr, logicalName)
	if err != nil {
		return EncodedArtifact{}, fmt.Errorf("failed to initialize v2 encrypt writer: %w", err)
	}

	gw := gzip.NewWriter(encWriter)
	plainBytes, err := io.Copy(gw, io.LimitReader(&contextReader{ctx: ctx, r: snapFile}, maxSnapshotBytes+1))
	if err != nil {
		_ = gw.Close()
		_ = encWriter.Close()
		return EncodedArtifact{}, fmt.Errorf("gzip compression failed: %w", err)
	}
	if plainBytes > maxSnapshotBytes {
		_ = gw.Close()
		_ = encWriter.Close()
		return EncodedArtifact{}, fmt.Errorf("backup: snapshot plaintext exceeds %d byte limit", maxSnapshotBytes)
	}
	if err := gw.Close(); err != nil {
		_ = encWriter.Close()
		return EncodedArtifact{}, fmt.Errorf("gzip writer close failed: %w", err)
	}
	if err := encWriter.Close(); err != nil {
		return EncodedArtifact{}, fmt.Errorf("encrypt writer close failed: %w", err)
	}

	return EncodedArtifact{
		PlaintextSize:  plainBytes,
		CiphertextSize: chw.n,
		SHA256:         hex.EncodeToString(chw.h.Sum(nil)),
	}, nil
}

// DecodeSnapshotV2 parses a BOBB v2 snapshot from r, verifies header/AAD/gzip/EOF, and writes atomically to destPath.
func DecodeSnapshotV2(ctx context.Context, r io.Reader, keyring *config.BackupKeyring, logicalName string, destPath string) (HeaderV2, int64, error) {
	if err := ctx.Err(); err != nil {
		return HeaderV2{}, 0, err
	}
	decReader, hdr, err := NewDecryptReaderV2(r, keyring, logicalName)
	if err != nil {
		return HeaderV2{}, 0, fmt.Errorf("failed to initialize v2 decrypt reader: %w", err)
	}
	if hdr.ArtifactType != ArtifactSnapshot || hdr.Compression != CompressionGzip {
		return HeaderV2{}, 0, fmt.Errorf("backup: unexpected artifact type %d / compression %d for snapshot", hdr.ArtifactType, hdr.Compression)
	}

	n, err := decodeGzipStreamAtomic(ctx, decReader, destPath)
	if err != nil {
		return HeaderV2{}, 0, err
	}
	return hdr, n, nil
}

// DecodeSnapshotV1 parses a legacy BOBB v1 snapshot from r, verifies gzip and full AEAD EOF, and writes atomically to destPath.
func DecodeSnapshotV1(ctx context.Context, r io.Reader, secret string, allowLegacyCI bool, destPath string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	hdr, err := ReadHeaderFrom(r)
	if err != nil {
		return fmt.Errorf("invalid backup artifact: %w", err)
	}
	decReader, err := NewLegacyV1DecryptReader(r, []byte(secret), hdr.Salt, allowLegacyCI)
	if err != nil {
		return fmt.Errorf("failed to initialize decrypt reader: %w", err)
	}
	_, err = decodeGzipStreamAtomic(ctx, decReader, destPath)
	return err
}

func decodeGzipStreamAtomic(ctx context.Context, decReader io.Reader, destPath string) (int64, error) {
	// Wrap decReader in a single bufio.Reader (which implements flate.Reader) so
	// gzip.NewReader does not allocate a hidden internal buffer that swallows
	// trailing bytes before we drain the stream after gr.Close().
	br := bufio.NewReader(decReader)
	gr, err := gzip.NewReader(br)
	if err != nil {
		return 0, fmt.Errorf("gzip reader init failed (wrong key/secret?): %w", err)
	}
	// Reject concatenated gzip members by stopping after the first member and draining br below.
	gr.Multistream(false)
	defer func() { _ = gr.Close() }()

	dir := filepath.Dir(destPath)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return 0, fmt.Errorf("failed to create destination directory: %w", err)
	}

	tmpFile, err := os.CreateTemp(dir, "restore-*.tmp")
	if err != nil {
		return 0, fmt.Errorf("failed to create temp file: %w", err)
	}
	tmpName := tmpFile.Name()
	defer func() {
		_ = tmpFile.Close()
		_ = os.Remove(tmpName)
	}()

	n, err := io.Copy(tmpFile, io.LimitReader(&contextReader{ctx: ctx, r: gr}, maxSnapshotBytes+1))
	if err != nil {
		return 0, fmt.Errorf("failed to write decompressed data: %w", err)
	}
	if n > maxSnapshotBytes {
		return 0, fmt.Errorf("backup: decompressed snapshot exceeds %d byte limit", maxSnapshotBytes)
	}
	if err := gr.Close(); err != nil {
		return 0, fmt.Errorf("gzip trailer verification failed: %w", err)
	}

	// Drain br (and underlying authenticated AEAD stream) to EOF so concatenated gzip
	// members, trailing plaintext, or truncated/tampered final AEAD chunks cannot pass.
	var extra [1]byte
	extraN, drainErr := io.ReadFull(br, extra[:])
	if extraN > 0 || drainErr == nil || drainErr == io.ErrUnexpectedEOF {
		return 0, fmt.Errorf("backup: trailing data after gzip stream")
	}
	if drainErr != io.EOF {
		return 0, fmt.Errorf("failed to drain authenticated stream: %w", drainErr)
	}

	if err := tmpFile.Sync(); err != nil {
		return 0, fmt.Errorf("failed to sync temp file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return 0, fmt.Errorf("failed to close temp file: %w", err)
	}
	if err := os.Rename(tmpName, destPath); err != nil {
		return 0, fmt.Errorf("failed to rename temp file to %s: %w", destPath, err)
	}
	return n, nil
}

// EncodeSnapshot reads a SQLite snapshot file, compresses it with gzip,
// encrypts it with legacy BOBB v1 AES-256-GCM using a key derived from secret,
// and streams the assembled artifact directly to w via chained writers.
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

// DecodeSnapshot parses a legacy BOBB v1 artifact from r, decrypts it using secret,
// decompresses the gzip payload, and streams the resulting SQLite database atomically to destPath.
func DecodeSnapshot(r io.Reader, secret string, destPath string) error {
	return DecodeSnapshotV1(context.Background(), r, secret, false, destPath)
}
