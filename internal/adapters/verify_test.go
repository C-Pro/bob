package adapters

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type parityCasesDoc struct {
	SchemaVersion       string       `json:"schema_version"`
	TestV2PolicyDigest  string       `json:"test_v2_policy_digest"`
	Cases               []parityCase `json:"cases"`
}

type parityCase struct {
	Name                   string        `json:"name"`
	ManifestPath           string        `json:"manifest_path"`
	ContainmentRoot        string        `json:"containment_root"`
	ExpectedVerifyOK       bool          `json:"expected_verify_ok"`
	ExpectedProdEligible   bool          `json:"expected_prod_eligible"`
	ExpectedTestEligible   bool          `json:"expected_test_eligible"`
	ExpectedManifestSHA256 string        `json:"expected_manifest_sha256"`
	Target                 ServingTarget `json:"target"`
}

func parityFixturesDir(t *testing.T) string {
	t.Helper()
	return filepath.Join("..", "..", "eval", "peso", "tests", "fixtures", "adapter_parity_v1")
}

func copyDir(t *testing.T, src, dst string) {
	t.Helper()
	err := filepath.Walk(src, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(src, path)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)
		if info.IsDir() {
			return os.MkdirAll(target, 0o700)
		}
		in, err := os.Open(path)
		if err != nil {
			return err
		}
		defer func() { _ = in.Close() }()
		out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
		if err != nil {
			return err
		}
		if _, err := io.Copy(out, in); err != nil {
			_ = out.Close()
			return err
		}
		return out.Close()
	})
	require.NoError(t, err)
}

func TestSharedParityFixtures(t *testing.T) {
	fixturesDir := parityFixturesDir(t)
	raw, err := os.ReadFile(filepath.Join(fixturesDir, "cases.json"))
	require.NoError(t, err)
	var doc parityCasesDoc
	require.NoError(t, json.Unmarshal(raw, &doc))
	require.Len(t, doc.Cases, 18)

	testTrust := newTrustPolicyForTest(doc.TestV2PolicyDigest)

	for _, tc := range doc.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			manPath := filepath.Join(fixturesDir, filepath.FromSlash(tc.ManifestPath))
			var opts VerifyOptions
			if tc.ContainmentRoot != "" {
				opts.ContainmentRoot = filepath.Join(fixturesDir, filepath.FromSlash(tc.ContainmentRoot))
			}
			bundle, err := VerifyBundle(manPath, opts)
			if !tc.ExpectedVerifyOK {
				require.Error(t, err, "expected verify failure for %s", tc.Name)
				return
			}
			require.NoError(t, err, "expected verify success for %s", tc.Name)
			require.NotNil(t, bundle)

			// Production trust policy MUST reject every fixture (empty allowlist until 7A.7).
			prodErr := CheckPromotionEligibility(bundle, PromotionCheckRequest{
				ExpectedManifestSHA256: tc.ExpectedManifestSHA256,
				Target:                 tc.Target,
			})
			if tc.ExpectedProdEligible {
				require.NoError(t, prodErr)
			} else {
				require.Error(t, prodErr, "production trust policy must reject %s", tc.Name)
			}

			// Test trust policy must match Python parity matrix identically.
			testErr := CheckPromotionEligibility(bundle, PromotionCheckRequest{
				ExpectedManifestSHA256: tc.ExpectedManifestSHA256,
				Target:                 tc.Target,
				TrustPolicy:            &testTrust,
			})
			if tc.ExpectedTestEligible {
				require.NoError(t, testErr, "test trust policy should accept %s", tc.Name)
			} else {
				require.Error(t, testErr, "test trust policy must reject %s", tc.Name)
			}
		})
	}
}

func TestVerifyBundle_RejectsSymlinkArtifactAndReport(t *testing.T) {
	src := filepath.Join(parityFixturesDir(t), "valid_v2_continual_pass")

	t.Run("symlink_gguf", func(t *testing.T) {
		root := t.TempDir()
		bundle := filepath.Join(root, "bundle")
		copyDir(t, src, bundle)
		ggufPath := filepath.Join(bundle, "gguf", "adapter.gguf")
		data, err := os.ReadFile(ggufPath)
		require.NoError(t, err)
		outside := filepath.Join(root, "outside.gguf")
		require.NoError(t, os.WriteFile(outside, data, 0o600))
		require.NoError(t, os.Remove(ggufPath))
		require.NoError(t, os.Symlink(outside, ggufPath))

		_, err = VerifyBundle(filepath.Join(bundle, "adapter_manifest.json"), VerifyOptions{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "symlink forbidden")
	})

	t.Run("symlink_report", func(t *testing.T) {
		root := t.TempDir()
		bundle := filepath.Join(root, "bundle")
		copyDir(t, src, bundle)
		repPath := filepath.Join(bundle, "offline_gate_report.json")
		data, err := os.ReadFile(repPath)
		require.NoError(t, err)
		outside := filepath.Join(root, "outside_report.json")
		require.NoError(t, os.WriteFile(outside, data, 0o600))
		require.NoError(t, os.Remove(repPath))
		require.NoError(t, os.Symlink(outside, repPath))

		_, err = VerifyBundle(filepath.Join(bundle, "adapter_manifest.json"), VerifyOptions{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "symlink forbidden")
	})
}
