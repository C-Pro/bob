package adapters

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

const (
	adaptersSubdir = "adapters"
	storeSubdir    = "store"
)

// StagedArtifact describes an immutable verified bundle staged under <data_dir>/adapters/store/<manifest_sha256>/.
type StagedArtifact struct {
	ManifestSHA256 string
	RootDir        string
	ManifestPath   string
	SidecarPath    string
	PEFTConfigPath string
	PEFTWeightPath string
	GGUFPath       string
	ReportPath     string
}

// StagingStore manages a daemon-owned 0700 content-addressed store for verified adapter bundles.
type StagingStore struct {
	root string
}

// ensureSecureDir creates dir with mode 0700 if absent and verifies it is a real directory
// owned by the current effective UID with zero group/other permission bits.
func ensureSecureDir(dir string) error {
	clean := filepath.Clean(dir)
	if info, err := os.Lstat(clean); os.IsNotExist(err) {
		if mkErr := os.MkdirAll(clean, 0o700); mkErr != nil {
			return fmt.Errorf("failed to create secure directory %s: %w", clean, mkErr)
		}
		if chErr := os.Chmod(clean, 0o700); chErr != nil {
			return fmt.Errorf("failed to set 0700 mode on %s: %w", clean, chErr)
		}
	} else if err != nil {
		return fmt.Errorf("failed to lstat %s: %w", clean, err)
	} else if info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("refusing symlink directory %s", clean)
	} else if !info.IsDir() {
		return fmt.Errorf("expected directory at %s", clean)
	}

	var st unix.Stat_t
	if err := unix.Lstat(clean, &st); err != nil {
		return fmt.Errorf("failed to stat %s: %w", clean, err)
	}
	if st.Mode&unix.S_IFMT != unix.S_IFDIR {
		return fmt.Errorf("expected real directory at %s", clean)
	}
	if int(st.Uid) != os.Geteuid() {
		return fmt.Errorf("unsafe ownership on %s: uid=%d expected=%d", clean, st.Uid, os.Geteuid())
	}
	if st.Mode&0o077 != 0 {
		return fmt.Errorf("unsafe permissions on %s: mode=%#o (must have no group/other bits)", clean, st.Mode&0o777)
	}
	return nil
}

// ensureSecureFile verifies path is a symlink-free regular file owned by euid with no group/other bits.
func ensureSecureFile(path string) error {
	var st unix.Stat_t
	if err := unix.Lstat(path, &st); err != nil {
		return err
	}
	if st.Mode&unix.S_IFMT == unix.S_IFLNK {
		return fmt.Errorf("refusing symlink file %s", path)
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG {
		return fmt.Errorf("expected regular file at %s", path)
	}
	if int(st.Uid) != os.Geteuid() {
		return fmt.Errorf("unsafe ownership on %s: uid=%d expected=%d", path, st.Uid, os.Geteuid())
	}
	if st.Mode&0o077 != 0 {
		return fmt.Errorf("unsafe permissions on %s: mode=%#o (must have no group/other bits)", path, st.Mode&0o777)
	}
	return nil
}

// NewStagingStore initializes and verifies <data_dir>/adapters/store with mode 0700.
func NewStagingStore(dataDir string) (*StagingStore, error) {
	if strings.TrimSpace(dataDir) == "" {
		return nil, errors.New("dataDir is required")
	}
	adaptersDir := filepath.Join(dataDir, adaptersSubdir)
	if err := ensureSecureDir(adaptersDir); err != nil {
		return nil, err
	}
	storeDir := filepath.Join(adaptersDir, storeSubdir)
	if err := ensureSecureDir(storeDir); err != nil {
		return nil, err
	}
	return &StagingStore{root: storeDir}, nil
}

// Root returns the absolute path of the content-addressed staging root.
func (s *StagingStore) Root() string {
	return s.root
}

func openNoFollowRelative(baseDir, rel string) (int, error) {
	if err := ensureSecureDir(filepath.Clean(baseDir)); err != nil {
		return -1, err
	}
	parts := strings.Split(filepath.ToSlash(rel), "/")
	dirFD, err := unix.Open(baseDir, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, fmt.Errorf("failed to open base dir %s without following symlinks: %w", baseDir, err)
	}
	for i := 0; i < len(parts)-1; i++ {
		part := parts[i]
		if part == "" || part == "." {
			continue
		}
		if part == ".." {
			_ = unix.Close(dirFD)
			return -1, fmt.Errorf("parent traversal forbidden in %q", rel)
		}
		nextFD, err := unix.Openat(dirFD, part, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		_ = unix.Close(dirFD)
		if err != nil {
			return -1, fmt.Errorf("failed to traverse dir %q in %s without following symlinks: %w", part, rel, err)
		}
		dirFD = nextFD
	}
	leaf := parts[len(parts)-1]
	if leaf == "" || leaf == "." || leaf == ".." {
		_ = unix.Close(dirFD)
		return -1, fmt.Errorf("invalid filename in %q", rel)
	}
	fileFD, err := unix.Openat(dirFD, leaf, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	_ = unix.Close(dirFD)
	if err != nil {
		return -1, fmt.Errorf("failed to open source %s without following symlinks: %w", rel, err)
	}
	return fileFD, nil
}

func copyVerifiedNoFollow(ctx context.Context, srcBase, srcRel, dst, expectedSHA string, expectedBytes int64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var (
		fd  int
		err error
	)
	if srcBase != "" {
		fd, err = openNoFollowRelative(srcBase, srcRel)
	} else {
		fd, err = unix.Open(srcRel, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	}
	if err != nil {
		return fmt.Errorf("failed to open source %s without following symlinks: %w", srcRel, err)
	}
	in := os.NewFile(uintptr(fd), srcRel)
	defer func() { _ = in.Close() }()

	if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
		return err
	}
	if err := ensureSecureDir(filepath.Dir(dst)); err != nil {
		return err
	}

	outFD, err := unix.Open(dst, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return fmt.Errorf("failed to create staged file %s: %w", dst, err)
	}
	out := os.NewFile(uintptr(outFD), dst)
	closeErr := func() error { return out.Close() }

	h := sha256.New()
	written, err := io.Copy(io.MultiWriter(out, h), in)
	if err != nil {
		_ = closeErr()
		return fmt.Errorf("failed copying %s to staging: %w", srcRel, err)
	}
	if err := out.Sync(); err != nil {
		_ = closeErr()
		return fmt.Errorf("failed syncing staged file %s: %w", dst, err)
	}
	if err := closeErr(); err != nil {
		return fmt.Errorf("failed closing staged file %s: %w", dst, err)
	}
	actualSHA := hex.EncodeToString(h.Sum(nil))
	if expectedSHA != "" && actualSHA != expectedSHA {
		return fmt.Errorf("staged digest mismatch for %s: expected %s got %s", dst, expectedSHA, actualSHA)
	}
	if expectedBytes >= 0 && written != expectedBytes {
		return fmt.Errorf("staged byte count mismatch for %s: expected %d got %d", dst, expectedBytes, written)
	}
	return nil
}

func syncDir(path string) error {
	df, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { _ = df.Close() }()
	return df.Sync()
}

func randomHex(n int) (string, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

// StageVerifiedBundle copies verified immutable bytes into <store>/<manifest_sha256>/
// using O_NOFOLLOW and atomic rename without ever modifying adapter_manifest.json.
func (s *StagingStore) StageVerifiedBundle(ctx context.Context, bundle *VerifiedBundle) (*StagedArtifact, error) {
	if s == nil || s.root == "" {
		return nil, errors.New("staging store is uninitialized")
	}
	if bundle == nil || bundle.Manifest == nil {
		return nil, errors.New("verified bundle is required")
	}
	sha, err := requireSHA256(bundle.ManifestSHA256, "manifest_sha256")
	if err != nil {
		return nil, err
	}
	if err := ensureSecureDir(s.root); err != nil {
		return nil, err
	}

	arts := bundle.Manifest["artifacts"].(map[string]any)
	peftCfg := arts["peft_config"].(map[string]any)
	peftWts := arts["peft_weights"].(map[string]any)
	ggufArt := arts["gguf"].(map[string]any)

	finalDir := filepath.Join(s.root, sha)
	if _, statErr := os.Lstat(finalDir); statErr == nil {
		if err := ensureSecureDir(finalDir); err != nil {
			return nil, fmt.Errorf("existing staged dir invalid: %w", err)
		}
		staged, err := s.verifyExistingStaged(finalDir, bundle)
		if err != nil {
			return nil, fmt.Errorf("existing staged artifact %s failed integrity check: %w", sha, err)
		}
		return staged, nil
	} else if !os.IsNotExist(statErr) {
		return nil, statErr
	}

	nonce, err := randomHex(6)
	if err != nil {
		return nil, err
	}
	tmpDir := filepath.Join(s.root, fmt.Sprintf(".tmp_%s_%s", sha[:12], nonce))
	if err := os.Mkdir(tmpDir, 0o700); err != nil {
		return nil, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(tmpDir)
		}
	}()

	srcDir := filepath.Dir(bundle.ManifestPath)
	stagedMan := filepath.Join(tmpDir, "adapter_manifest.json")
	stagedSide := filepath.Join(tmpDir, "adapter_manifest.json.sha256")
	stagedRep := filepath.Join(tmpDir, "offline_gate_report.json")
	stagedCfg := filepath.Join(tmpDir, filepath.FromSlash(peftCfg["path"].(string)))
	stagedWts := filepath.Join(tmpDir, filepath.FromSlash(peftWts["path"].(string)))
	stagedGGUF := filepath.Join(tmpDir, filepath.FromSlash(ggufArt["path"].(string)))

	if err := copyVerifiedNoFollow(ctx, "", bundle.ManifestPath, stagedMan, sha, -1); err != nil {
		return nil, err
	}
	if err := copyVerifiedNoFollow(ctx, "", bundle.SidecarPath, stagedSide, "", -1); err != nil {
		return nil, err
	}
	sideBytes, err := os.ReadFile(stagedSide)
	if err != nil {
		return nil, err
	}
	sideSHA, err := parseSidecar(sideBytes, filepath.Base(bundle.ManifestPath))
	if err != nil || sideSHA != sha {
		return nil, fmt.Errorf("staged sidecar mismatch: %v", err)
	}
	if err := copyVerifiedNoFollow(ctx, "", bundle.ReportPath, stagedRep, bundle.ReportSHA256, bundle.ReportBytes); err != nil {
		return nil, err
	}
	for _, spec := range []struct {
		art map[string]any
		dst string
	}{
		{peftCfg, stagedCfg},
		{peftWts, stagedWts},
		{ggufArt, stagedGGUF},
	} {
		rel := spec.art["path"].(string)
		sz, _ := requireExactInt(spec.art["bytes"], rel+".bytes")
		if err := copyVerifiedNoFollow(ctx, srcDir, rel, spec.dst, spec.art["sha256"].(string), sz); err != nil {
			return nil, err
		}
	}

	if err := syncDir(tmpDir); err != nil {
		return nil, err
	}
	if err := os.Rename(tmpDir, finalDir); err != nil {
		// Handle concurrent idempotent staging of the exact same digest.
		if _, lErr := os.Lstat(finalDir); lErr == nil {
			return s.verifyExistingStaged(finalDir, bundle)
		}
		return nil, err
	}
	cleanup = false
	if err := syncDir(s.root); err != nil {
		return nil, err
	}
	return &StagedArtifact{
		ManifestSHA256: sha,
		RootDir:        finalDir,
		ManifestPath:   filepath.Join(finalDir, "adapter_manifest.json"),
		SidecarPath:    filepath.Join(finalDir, "adapter_manifest.json.sha256"),
		PEFTConfigPath: filepath.Join(finalDir, filepath.FromSlash(peftCfg["path"].(string))),
		PEFTWeightPath: filepath.Join(finalDir, filepath.FromSlash(peftWts["path"].(string))),
		GGUFPath:       filepath.Join(finalDir, filepath.FromSlash(ggufArt["path"].(string))),
		ReportPath:     filepath.Join(finalDir, "offline_gate_report.json"),
	}, nil
}

func (s *StagingStore) verifyExistingStaged(dir string, bundle *VerifiedBundle) (*StagedArtifact, error) {
	if err := ensureSecureDir(dir); err != nil {
		return nil, err
	}
	arts := bundle.Manifest["artifacts"].(map[string]any)
	peftCfg := arts["peft_config"].(map[string]any)
	peftWts := arts["peft_weights"].(map[string]any)
	ggufArt := arts["gguf"].(map[string]any)

	checks := []struct {
		rel string
		sha string
		sz  int64
	}{
		{"adapter_manifest.json", bundle.ManifestSHA256, -1},
		{"offline_gate_report.json", bundle.ReportSHA256, bundle.ReportBytes},
	}
	for _, art := range []map[string]any{peftCfg, peftWts, ggufArt} {
		sz, _ := requireExactInt(art["bytes"], "artifact.bytes")
		checks = append(checks, struct {
			rel string
			sha string
			sz  int64
		}{art["path"].(string), art["sha256"].(string), sz})
	}
	for _, chk := range checks {
		fd, err := openNoFollowRelative(dir, chk.rel)
		if err != nil {
			return nil, err
		}
		_ = unix.Close(fd)
		full := filepath.Join(dir, filepath.FromSlash(chk.rel))
		if err := ensureSecureFile(full); err != nil {
			return nil, err
		}
		gotSHA, gotSz, err := sha256FileAndSize(full)
		if err != nil {
			return nil, err
		}
		if gotSHA != chk.sha {
			return nil, fmt.Errorf("digest mismatch for %s", chk.rel)
		}
		if chk.sz >= 0 && gotSz != chk.sz {
			return nil, fmt.Errorf("size mismatch for %s", chk.rel)
		}
	}
	sidePath := filepath.Join(dir, "adapter_manifest.json.sha256")
	if err := ensureSecureFile(sidePath); err != nil {
		return nil, err
	}
	sideBytes, err := os.ReadFile(sidePath)
	if err != nil {
		return nil, err
	}
	sideSHA, err := parseSidecar(sideBytes, "adapter_manifest.json")
	if err != nil || sideSHA != bundle.ManifestSHA256 {
		return nil, fmt.Errorf("staged sidecar integrity mismatch: %v", err)
	}
	return &StagedArtifact{
		ManifestSHA256: bundle.ManifestSHA256,
		RootDir:        dir,
		ManifestPath:   filepath.Join(dir, "adapter_manifest.json"),
		SidecarPath:    sidePath,
		PEFTConfigPath: filepath.Join(dir, filepath.FromSlash(peftCfg["path"].(string))),
		PEFTWeightPath: filepath.Join(dir, filepath.FromSlash(peftWts["path"].(string))),
		GGUFPath:       filepath.Join(dir, filepath.FromSlash(ggufArt["path"].(string))),
		ReportPath:     filepath.Join(dir, "offline_gate_report.json"),
	}, nil
}

// GarbageCollect removes unreferenced content-addressed artifact directories while
// strictly refusing to remove any digest in protectedSHAs.
func (s *StagingStore) GarbageCollect(ctx context.Context, protectedSHAs map[string]struct{}) ([]string, error) {
	if err := ensureSecureDir(s.root); err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(s.root)
	if err != nil {
		return nil, err
	}
	var removed []string
	for _, ent := range entries {
		if err := ctx.Err(); err != nil {
			return removed, err
		}
		name := ent.Name()
		if !sha256Re.MatchString(name) {
			continue
		}
		if _, keep := protectedSHAs[name]; keep {
			continue
		}
		target := filepath.Join(s.root, name)
		if info, err := os.Lstat(target); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
			continue
		}
		if err := os.RemoveAll(target); err != nil {
			return removed, fmt.Errorf("failed to remove unreferenced artifact %s: %w", name, err)
		}
		removed = append(removed, name)
	}
	return removed, nil
}
