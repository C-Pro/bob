package backup

import (
	"context"
	"database/sql"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

type mockS3Object struct {
	data []byte
	etag string
	mod  time.Time
}

type mockS3Server struct {
	srv     *httptest.Server
	mu      sync.Mutex
	objects map[string]mockS3Object
	seq     int
	now     func() time.Time

	onPut func(key string, r *http.Request, data []byte, s *mockS3Server) (handled bool, status int)
}

func newMockS3Server(now func() time.Time) *mockS3Server {
	m := &mockS3Server{
		objects: make(map[string]mockS3Object),
		now:     now,
	}
	m.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		if (path == "/testbucket" || path == "/testbucket/") && r.Method == "GET" {
			prefix := r.URL.Query().Get("prefix")
			m.mu.Lock()
			defer m.mu.Unlock()
			w.Header().Set("Content-Type", "application/xml")
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated>`)
			for key, obj := range m.objects {
				if prefix != "" && !strings.HasPrefix(key, prefix) {
					continue
				}
				_, _ = fmt.Fprintf(w, `<Contents><Key>%s</Key><Size>%d</Size><LastModified>%s</LastModified><ETag>%s</ETag></Contents>`,
					key, len(obj.data), obj.mod.UTC().Format("2006-01-02T15:04:05.000Z"), obj.etag)
			}
			_, _ = fmt.Fprint(w, `</ListBucketResult>`)
			return
		}

		key := strings.TrimPrefix(path, "/testbucket/")
		switch r.Method {
		case "PUT":
			data, _ := io.ReadAll(r.Body)
			if m.onPut != nil {
				if handled, status := m.onPut(key, r, data, m); handled {
					w.WriteHeader(status)
					return
				}
			}
			m.mu.Lock()
			defer m.mu.Unlock()
			if r.Header.Get("If-None-Match") == "*" {
				if _, exists := m.objects[key]; exists {
					w.WriteHeader(http.StatusPreconditionFailed)
					return
				}
			}
			if ifMatch := r.Header.Get("If-Match"); ifMatch != "" {
				cur, exists := m.objects[key]
				if !exists || cur.etag != ifMatch {
					w.WriteHeader(http.StatusPreconditionFailed)
					return
				}
			}
			m.seq++
			etag := fmt.Sprintf(`"etag-%d"`, m.seq)
			m.objects[key] = mockS3Object{data: data, etag: etag, mod: m.now()}
			w.Header().Set("ETag", etag)
			w.WriteHeader(http.StatusOK)
		case "GET":
			m.mu.Lock()
			obj, ok := m.objects[key]
			m.mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
				return
			}
			w.Header().Set("ETag", obj.etag)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(obj.data)
		case "DELETE":
			m.mu.Lock()
			delete(m.objects, key)
			m.mu.Unlock()
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	}))
	return m
}

func (m *mockS3Server) close() { m.srv.Close() }

func (m *mockS3Server) client(t *testing.T) *objectstore.Client {
	t.Helper()
	c, err := objectstore.New(objectstore.Config{
		Endpoint:  m.srv.URL,
		Region:    "us-east-1",
		Bucket:    "testbucket",
		AccessKey: "AK",
		SecretKey: "SK",
		PathStyle: true,
	})
	require.NoError(t, err)
	return c
}

func newTestConfig(dataDir string, keep int) *config.Config {
	raw := make([]byte, config.BackupKeyLen)
	for i := range raw {
		raw[i] = 0x5A
	}
	cfg := &config.Config{
		DataDir:             dataDir,
		BackupEncryptionKey: base64.StdEncoding.EncodeToString(raw),
		S3BackupPrefix:      "bob_agent/",
		S3BackupKeep:        keep,
		S3BackupInterval:    time.Hour,
	}
	kr, err := cfg.LoadBackupKeyring()
	if err != nil {
		panic(err)
	}
	cfg.BackupKeyring = kr
	return cfg
}

func TestSchedulerDoBackupV2OpaqueKeysAndRetention(t *testing.T) {
	now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
	s3 := newMockS3Server(func() time.Time { return now })
	defer s3.close()
	client := s3.client(t)

	tempDir := t.TempDir()
	db1Path := filepath.Join(tempDir, "bob.db")
	db1, err := sql.Open("sqlite", db1Path)
	require.NoError(t, err)
	defer func() { _ = db1.Close() }()
	_, err = db1.Exec("CREATE TABLE test (id INTEGER PRIMARY KEY); INSERT INTO test VALUES (1);")
	require.NoError(t, err)

	dmPath := filepath.Join(tempDir, "dm_alice.db")
	createTestSQLiteFile(t, dmPath)

	cfg := newTestConfig(tempDir, 2)
	scheduler := NewScheduler(cfg, client, func() map[string]*sql.DB {
		return map[string]*sql.DB{"bob.db": db1}
	})
	scheduler.now = func() time.Time { return now }

	// Gen 1: bob.db + dm_alice.db
	require.NoError(t, scheduler.DoBackup(context.Background()))

	s3.mu.Lock()
	assert.Contains(t, s3.objects, "bob_agent/manifest.bobb")
	assert.NotContains(t, s3.objects, "bob_agent/manifest.json")
	for k := range s3.objects {
		assert.NotContains(t, k, "dm_alice.db", "DM db name must not appear in S3 keys")
		assert.NotContains(t, k, "bob.db", "DB name must not appear in S3 keys")
	}
	s3.mu.Unlock()

	// Delete dm_alice.db locally before Gen 2: Gen 2 should NOT carry forward deleted DB,
	// while Gen 1 remains retained (keep=2) so dm_alice.db is still recoverable from Gen 1.
	require.NoError(t, os.Remove(dmPath))
	now = now.Add(time.Hour)
	require.NoError(t, scheduler.DoBackup(context.Background()))

	fetched2, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
	require.NoError(t, err)
	require.True(t, fetched2.Found)
	assert.Equal(t, uint64(2), fetched2.Manifest.Revision)
	require.Len(t, fetched2.Manifest.Generations, 2)
	assert.Len(t, fetched2.Manifest.Generations[0].Databases, 1) // bob.db only
	assert.Len(t, fetched2.Manifest.Generations[1].Databases, 2) // bob.db + dm_alice.db

	// Gen 3 with keep=2 drops Gen 1 and prunes its 2 objects
	now = now.Add(time.Hour)
	require.NoError(t, scheduler.DoBackup(context.Background()))
	s3.mu.Lock()
	// 1 manifest + gen2(1 db) + gen3(1 db) = 3 objects total
	assert.Len(t, s3.objects, 3)
	s3.mu.Unlock()
}

func TestSchedulerFaultInjection(t *testing.T) {
	t.Run("Keep1UploadFailurePreservesExistingManifestAndBlobs", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 1)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		// Initial successful backup (keep=1)
		require.NoError(t, s.DoBackup(context.Background()))
		firstManifest, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		firstObjKey := ObjectKeyV2("bob_agent/", firstManifest.Manifest.CurrentGeneration, firstManifest.Manifest.Generations[0].Databases[0].ObjectID)

		// Fail next blob upload
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			if strings.HasSuffix(key, ".bk") {
				return true, http.StatusInternalServerError
			}
			return false, 0
		}
		now = now.Add(time.Hour)
		err = s.DoBackup(context.Background())
		require.Error(t, err)

		// Existing manifest and gen1 blob remain intact
		s3.mu.Lock()
		assert.Contains(t, s3.objects, firstObjKey)
		s3.mu.Unlock()
		afterManifest, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		assert.Equal(t, firstManifest.Manifest.CurrentGeneration, afterManifest.Manifest.CurrentGeneration)
	})

	t.Run("Conditional412ConflictAbortsWithoutPruning", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 1)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		require.NoError(t, s.DoBackup(context.Background()))
		firstManifest, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		firstObjKey := ObjectKeyV2("bob_agent/", firstManifest.Manifest.CurrentGeneration, firstManifest.Manifest.Generations[0].Databases[0].ObjectID)

		// Simulate concurrent writer returning 412 on manifest PUT
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			if key == "bob_agent/manifest.bobb" {
				return true, http.StatusPreconditionFailed
			}
			return false, 0
		}
		now = now.Add(time.Hour)
		err = s.DoBackup(context.Background())
		require.Error(t, err)
		assert.ErrorIs(t, err, objectstore.ErrPreconditionFailed)

		s3.mu.Lock()
		assert.Contains(t, s3.objects, firstObjKey)
		s3.mu.Unlock()
	})

	t.Run("AmbiguousManifest500Recovery", func(t *testing.T) {
		for _, commitOnServer := range []bool{true, false} {
			name := "Uncommitted"
			if commitOnServer {
				name = "Committed"
			}
			t.Run(name, func(t *testing.T) {
				now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
				s3 := newMockS3Server(func() time.Time { return now })
				defer s3.close()
				client := s3.client(t)

				tempDir := t.TempDir()
				createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
				cfg := newTestConfig(tempDir, 1)
				s := NewScheduler(cfg, client, nil)
				s.now = func() time.Time { return now }

				require.NoError(t, s.DoBackup(context.Background()))
				firstManifest, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
				require.NoError(t, err)
				firstObjKey := ObjectKeyV2("bob_agent/", firstManifest.Manifest.CurrentGeneration, firstManifest.Manifest.Generations[0].Databases[0].ObjectID)

				s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
					if key == "bob_agent/manifest.bobb" {
						if commitOnServer {
							srv.mu.Lock()
							srv.seq++
							srv.objects[key] = mockS3Object{data: data, etag: fmt.Sprintf(`"etag-%d"`, srv.seq), mod: now}
							srv.mu.Unlock()
						}
						return true, http.StatusInternalServerError
					}
					return false, 0
				}

				now = now.Add(time.Hour)
				err = s.DoBackup(context.Background())
				if commitOnServer {
					require.NoError(t, err)
					s3.mu.Lock()
					assert.NotContains(t, s3.objects, firstObjKey, "old gen should be pruned once ambiguous publish confirmed")
					s3.mu.Unlock()
				} else {
					require.Error(t, err)
					s3.mu.Lock()
					assert.Contains(t, s3.objects, firstObjKey, "old gen must NOT be pruned when publish did not commit")
					s3.mu.Unlock()
				}
			})
		}
	})

	t.Run("ShutdownSkipsOrphanGCAndRejectsMissingKey", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 2)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		require.NoError(t, s.DoBackup(context.Background()))

		orphanKey := ObjectKeyV2("bob_agent/", uuid.New().String(), uuid.New().String())
		s3.mu.Lock()
		s3.objects[orphanKey] = mockS3Object{data: []byte("orphan"), etag: `"o1"`, mod: now.Add(-48 * time.Hour)}
		s3.mu.Unlock()

		now = now.Add(time.Hour)
		require.NoError(t, s.DoShutdownBackup(context.Background()))
		s3.mu.Lock()
		assert.Contains(t, s3.objects, orphanKey, "shutdown backup must not run orphan GC")
		s3.mu.Unlock()

		// Normal DoBackup runs orphan GC
		now = now.Add(time.Hour)
		require.NoError(t, s.DoBackup(context.Background()))
		s3.mu.Lock()
		assert.NotContains(t, s3.objects, orphanKey, "periodic DoBackup must run orphan GC")
		s3.mu.Unlock()

		// Missing key fails closed with 0 uploads
		noKeyCfg := &config.Config{DataDir: tempDir, S3BackupPrefix: "bob_agent/", S3BackupKeep: 2}
		err := NewScheduler(noKeyCfg, client, nil).DoBackup(context.Background())
		assert.ErrorContains(t, err, "BACKUP_ENCRYPTION_KEY")
	})

	t.Run("DeletedEstablishedManifestFailsClosedAndPreservesBlobs", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 2)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		// Establish 2 generations
		require.NoError(t, s.DoBackup(context.Background()))
		now = now.Add(time.Hour)
		require.NoError(t, s.DoBackup(context.Background()))

		s3.mu.Lock()
		delete(s3.objects, "bob_agent/manifest.bobb")
		savedKeys := make([]string, 0, len(s3.objects))
		for k := range s3.objects {
			savedKeys = append(savedKeys, k)
		}
		s3.mu.Unlock()
		require.Len(t, savedKeys, 2)

		var puts int32
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			atomic.AddInt32(&puts, 1)
			return false, 0
		}

		// Subsequent backup 48h later must fail closed and preserve both old generations
		now = now.Add(48 * time.Hour)
		err := s.DoBackup(context.Background())
		require.Error(t, err)
		assert.ErrorContains(t, err, "unrecorded v2 generation")
		assert.Equal(t, int32(0), atomic.LoadInt32(&puts))

		s3.mu.Lock()
		for _, k := range savedKeys {
			assert.Contains(t, s3.objects, k)
		}
		s3.mu.Unlock()
	})

	t.Run("InitialListFailureFailsClosed", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		var puts int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if (r.URL.Path == "/testbucket" || r.URL.Path == "/testbucket/") && r.Method == "GET" {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			if r.Method == "PUT" {
				atomic.AddInt32(&puts, 1)
			}
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
		}))
		defer srv.Close()

		client, err := objectstore.New(objectstore.Config{
			Endpoint: srv.URL, Region: "us-east-1", Bucket: "testbucket",
			AccessKey: "AK", SecretKey: "SK", PathStyle: true,
		})
		require.NoError(t, err)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 2)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		err = s.DoBackup(context.Background())
		require.Error(t, err)
		assert.ErrorContains(t, err, "verify v2 prefix")
		assert.Equal(t, int32(0), atomic.LoadInt32(&puts))
	})

	t.Run("InterruptedInitialPublicationDoesNotWedgeNextBackup", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 2)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		// Fail initial manifest PUT ambiguously (500 without committing) after snapshot blob uploaded
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			if key == "bob_agent/manifest.bobb" {
				return true, http.StatusInternalServerError
			}
			return false, 0
		}
		err := s.DoBackup(context.Background())
		require.Error(t, err)
		assert.FileExists(t, filepath.Join(tempDir, initPendingFile))

		// Next backup recovers and publishes cleanly despite leftover v2/ blob from interrupted run
		s3.onPut = nil
		now = now.Add(time.Hour)
		require.NoError(t, s.DoBackup(context.Background()))
		assert.NoFileExists(t, filepath.Join(tempDir, initPendingFile))
		f, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		assert.True(t, f.Found)
		assert.Equal(t, uint64(1), f.Manifest.Revision)
	})

	t.Run("InvalidETagRejectsBeforeAnyBlobPut", func(t *testing.T) {
		for _, badETag := range []string{"", "*", `W/"weak"`, "unquoted", `"a", "b"`} {
			now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
			s3 := newMockS3Server(func() time.Time { return now })
			client := s3.client(t)

			tempDir := t.TempDir()
			createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
			cfg := newTestConfig(tempDir, 2)
			s := NewScheduler(cfg, client, nil)
			require.NoError(t, s.DoBackup(context.Background()))

			s3.mu.Lock()
			obj := s3.objects["bob_agent/manifest.bobb"]
			obj.etag = badETag
			s3.objects["bob_agent/manifest.bobb"] = obj
			s3.mu.Unlock()

			var blobPuts int32
			s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
				atomic.AddInt32(&blobPuts, 1)
				return false, 0
			}
			err := s.DoBackup(context.Background())
			require.Error(t, err)
			assert.ErrorContains(t, err, "ETag")
			assert.Equal(t, int32(0), atomic.LoadInt32(&blobPuts))
			s3.close()
		}
	})

	t.Run("Conflict409AndAmbiguousTransportAndVerifyMismatch", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 1)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		require.NoError(t, s.DoBackup(context.Background()))
		first, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		firstObjKey := ObjectKeyV2("bob_agent/", first.Manifest.CurrentGeneration, first.Manifest.Generations[0].Databases[0].ObjectID)

		// 1. HTTP 409 Conflict aborts without pruning
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			if key == "bob_agent/manifest.bobb" {
				return true, http.StatusConflict
			}
			return false, 0
		}
		now = now.Add(time.Hour)
		err = s.DoBackup(context.Background())
		require.Error(t, err)
		s3.mu.Lock()
		assert.Contains(t, s3.objects, firstObjKey)
		s3.mu.Unlock()

		// Run once cleanly so secondObjKey is in place
		s3.onPut = nil
		now = now.Add(time.Hour)
		require.NoError(t, s.DoBackup(context.Background()))

		second, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		secondObjKey := ObjectKeyV2("bob_agent/", second.Manifest.CurrentGeneration, second.Manifest.Generations[0].Databases[0].ObjectID)

		// Simulate matching generation_id but mismatched manifest object_id on re-GET -> must NOT prune!
		var capturedGen string
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			if key == "bob_agent/manifest.bobb" {
				decM, _, decErr := DecodeManifestV2(data, cfg.BackupKeyring)
				if decErr == nil {
					capturedGen = decM.CurrentGeneration
					// Re-encode with same generation_id but DIFFERENT manifest object_id
					var otherSalt [16]byte
					reEnc, _ := EncodeManifestV2(cfg.BackupKeyring.Active, decM, otherSalt, uuid.MustParse(capturedGen), uuid.New())
					srv.mu.Lock()
					srv.seq++
					srv.objects[key] = mockS3Object{data: reEnc, etag: fmt.Sprintf(`"etag-%d"`, srv.seq), mod: now}
					srv.mu.Unlock()
				}
				return true, http.StatusInternalServerError
			}
			return false, 0
		}
		now = now.Add(time.Hour)
		err = s.DoBackup(context.Background())
		require.Error(t, err)
		s3.mu.Lock()
		assert.Contains(t, s3.objects, secondObjKey, "mismatched manifest object_id must not confirm or prune")
		s3.mu.Unlock()
	})

	t.Run("AmbiguousTransportDropReconciliation", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		var mu sync.Mutex
		objects := make(map[string]mockS3Object)
		seq := 0
		var dropManifestConn atomic.Bool

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			key := strings.TrimPrefix(r.URL.Path, "/testbucket/")
			if (r.URL.Path == "/testbucket" || r.URL.Path == "/testbucket/") && r.Method == "GET" {
				mu.Lock()
				defer mu.Unlock()
				w.Header().Set("Content-Type", "application/xml")
				_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated>`)
				for k, o := range objects {
					_, _ = fmt.Fprintf(w, `<Contents><Key>%s</Key><Size>%d</Size><ETag>%s</ETag></Contents>`, k, len(o.data), o.etag)
				}
				_, _ = fmt.Fprint(w, `</ListBucketResult>`)
				return
			}
			switch r.Method {
			case "PUT":
				data, _ := io.ReadAll(r.Body)
				mu.Lock()
				seq++
				objects[key] = mockS3Object{data: data, etag: fmt.Sprintf(`"e-%d"`, seq), mod: now}
				mu.Unlock()
				if key == "bob_agent/manifest.bobb" && dropManifestConn.Load() {
					if hj, ok := w.(http.Hijacker); ok {
						conn, _, err := hj.Hijack()
						if err == nil {
							_ = conn.Close()
							return
						}
					}
				}
				w.Header().Set("ETag", fmt.Sprintf(`"e-%d"`, seq))
				w.WriteHeader(http.StatusOK)
			case "GET":
				mu.Lock()
				o, ok := objects[key]
				mu.Unlock()
				if !ok {
					w.WriteHeader(http.StatusNotFound)
					_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
					return
				}
				w.Header().Set("ETag", o.etag)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(o.data)
			case "DELETE":
				mu.Lock()
				delete(objects, key)
				mu.Unlock()
				w.WriteHeader(http.StatusOK)
			}
		}))
		defer srv.Close()

		client, err := objectstore.New(objectstore.Config{
			Endpoint: srv.URL, Region: "us-east-1", Bucket: "testbucket",
			AccessKey: "AK", SecretKey: "SK", PathStyle: true,
		})
		require.NoError(t, err)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 1)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		require.NoError(t, s.DoBackup(context.Background()))
		first, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		firstObjKey := ObjectKeyV2("bob_agent/", first.Manifest.CurrentGeneration, first.Manifest.Generations[0].Databases[0].ObjectID)

		dropManifestConn.Store(true)
		now = now.Add(time.Hour)
		require.NoError(t, s.DoBackup(context.Background()))
		mu.Lock()
		assert.NotContains(t, objects, firstObjKey, "committed manifest before transport drop should prune gen1")
		mu.Unlock()
	})

	t.Run("RunFiresOnFirstTick", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		var manifestPuts int32
		firstDone := make(chan struct{})
		var once sync.Once
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			if key == "bob_agent/manifest.bobb" {
				atomic.AddInt32(&manifestPuts, 1)
				once.Do(func() { close(firstDone) })
			}
			return false, 0
		}

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 2)
		s := NewScheduler(cfg, s3.client(t), nil)
		tickCh := make(chan time.Time, 1)
		s.newTicker = func(time.Duration) (<-chan time.Time, func()) {
			return tickCh, func() {}
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		runDone := make(chan error, 1)
		go func() {
			runDone <- s.Run(ctx)
		}()

		// Send exactly 1 tick: must trigger DoBackup immediately without skipping the first tick.
		tickCh <- now
		select {
		case <-firstDone:
		case <-time.After(5 * time.Second):
			t.Fatal("first tick did not trigger backup")
		}
		cancel()
		err := <-runDone
		assert.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, int32(1), atomic.LoadInt32(&manifestPuts))
	})

	t.Run("AcquireBackupLockRespectsCancellation", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("cross-process advisory lock requires Unix flock")
		}
		dir := t.TempDir()
		unlock, err := AcquireBackupLock(context.Background(), dir)
		require.NoError(t, err)
		defer func() { _ = unlock() }()

		waitCtx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
		defer cancel()
		_, err = AcquireBackupLock(waitCtx, dir)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
	})

	t.Run("PendingRestoreJournalBlocksDoBackup", func(t *testing.T) {
		now := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		tempDir := t.TempDir()
		createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
		cfg := newTestConfig(tempDir, 1)
		s := NewScheduler(cfg, client, nil)
		s.now = func() time.Time { return now }

		// Establish initial valid generation
		require.NoError(t, s.DoBackup(context.Background()))
		first, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)

		// Write a pending restore journal into tempDir
		require.NoError(t, saveRestoreJournal(tempDir, &RestoreJournal{
			Version:      1,
			GenerationID: first.Manifest.CurrentGeneration,
			Files: []RestoreJournalFile{
				{Name: "bob.db", PlaintextSize: 4096, PlainSHA256: strings.Repeat("a", 64)},
			},
		}))

		var puts int32
		s3.onPut = func(key string, r *http.Request, data []byte, srv *mockS3Server) (bool, int) {
			atomic.AddInt32(&puts, 1)
			return false, 0
		}

		err = s.DoBackup(context.Background())
		require.Error(t, err)
		assert.ErrorContains(t, err, "restore journal")
		assert.Equal(t, int32(0), atomic.LoadInt32(&puts))

		after, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
		require.NoError(t, err)
		assert.Equal(t, first.Manifest.CurrentGeneration, after.Manifest.CurrentGeneration)
	})
}
