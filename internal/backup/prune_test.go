package backup

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPruneDroppedGenerations(t *testing.T) {
	var mu sync.Mutex
	objects := make(map[string]bool)

	gen1, gen2, gen3 := uuid.New().String(), uuid.New().String(), uuid.New().String()
	obj1, obj2, obj3 := uuid.New().String(), uuid.New().String(), uuid.New().String()
	sharedObj := uuid.New().String()

	k1 := ObjectKeyV2("bob_agent/", gen1, obj1)
	k2 := ObjectKeyV2("bob_agent/", gen2, obj2)
	k3 := ObjectKeyV2("bob_agent/", gen3, obj3)
	kShared := ObjectKeyV2("bob_agent/", gen2, sharedObj)
	objects[k1] = true
	objects[k2] = true
	objects[k3] = true
	objects[kShared] = true

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "DELETE" {
			key := r.URL.Path[len("/bob-bucket/"):]
			mu.Lock()
			delete(objects, key)
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	client, err := objectstore.New(objectstore.Config{
		Endpoint:  srv.URL,
		Region:    "us-east-1",
		Bucket:    "bob-bucket",
		AccessKey: "KEY",
		SecretKey: "SECRET",
		PathStyle: true,
	})
	require.NoError(t, err)

	prior := &ManifestV2{
		Generations: []GenerationV2{
			{GenerationID: gen2, Databases: []DBArtifactV2{{Name: "bob.db", ObjectID: obj2}, {Name: "townhall.db", ObjectID: sharedObj}}},
			{GenerationID: gen1, Databases: []DBArtifactV2{{Name: "bob.db", ObjectID: obj1}}},
		},
	}
	current := &ManifestV2{
		Generations: []GenerationV2{
			{GenerationID: gen3, Databases: []DBArtifactV2{{Name: "bob.db", ObjectID: obj3}}},
			{GenerationID: gen2, Databases: []DBArtifactV2{{Name: "bob.db", ObjectID: obj2}, {Name: "townhall.db", ObjectID: sharedObj}}},
		},
	}

	require.NoError(t, PruneDroppedGenerations(context.Background(), client, "bob_agent/", prior, current))
	mu.Lock()
	defer mu.Unlock()
	assert.False(t, objects[k1], "dropped gen1 object must be deleted")
	assert.True(t, objects[k2], "retained gen2 object must stay")
	assert.True(t, objects[kShared], "retained gen2 shared object must stay")
	assert.True(t, objects[k3], "current gen3 object must stay")
}

func TestGarbageCollectOrphansGuards(t *testing.T) {
	k := makeTestBackupKey(0x52)
	kr := &config.BackupKeyring{Active: k, HasActive: true}
	var salt [16]byte

	m, genUUID := sampleManifestV2(t, k)
	genID := genUUID.String()
	refKey := ObjectKeyV2("bob_agent/", genID, m.Generations[0].Databases[0].ObjectID)

	oldOrphanKey := ObjectKeyV2("bob_agent/", uuid.New().String(), uuid.New().String())
	freshOrphanKey := ObjectKeyV2("bob_agent/", uuid.New().String(), uuid.New().String())
	nonMatchingKey := "bob_agent/v2/not-a-uuid/foo.txt"

	now := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

	type storedObj struct {
		data []byte
		mod  time.Time
	}
	var mu sync.Mutex
	store := map[string]storedObj{
		refKey:         {data: []byte("ref"), mod: now.Add(-48 * time.Hour)},
		oldOrphanKey:   {data: []byte("old"), mod: now.Add(-25 * time.Hour)},
		freshOrphanKey: {data: []byte("fresh"), mod: now.Add(-1 * time.Hour)},
		nonMatchingKey: {data: []byte("other"), mod: now.Add(-48 * time.Hour)},
	}

	manifestBytes, err := EncodeManifestV2(k, m, salt, genUUID, uuid.New())
	require.NoError(t, err)
	store["bob_agent/"+ManifestFileV2] = storedObj{data: manifestBytes, mod: now}

	var bumpOnVerify bool
	var failList bool
	var badPagination bool
	var deleteCalls int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()

		if r.URL.Path == "/bob-bucket" || r.URL.Path == "/bob-bucket/" {
			if failList {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/xml")
			if badPagination {
				_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>`)
				return
			}
			_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated>`)
			for key, obj := range store {
				_, _ = fmt.Fprintf(w, `<Contents><Key>%s</Key><Size>%d</Size><LastModified>%s</LastModified></Contents>`,
					key, len(obj.data), obj.mod.UTC().Format("2006-01-02T15:04:05.000Z"))
			}
			_, _ = fmt.Fprint(w, `</ListBucketResult>`)
			return
		}

		key := r.URL.Path[len("/bob-bucket/"):]
		switch r.Method {
		case "GET":
			if key == "bob_agent/"+ManifestFileV2 && bumpOnVerify {
				m2 := *m
				m2.Revision++
				b2, _ := EncodeManifestV2(k, &m2, salt, genUUID, uuid.New())
				w.Header().Set("ETag", `"e2"`)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(b2)
				return
			}
			obj, ok := store[key]
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
				return
			}
			w.Header().Set("ETag", `"e1"`)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(obj.data)
		case "DELETE":
			deleteCalls++
			delete(store, key)
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer srv.Close()

	client, err := objectstore.New(objectstore.Config{
		Endpoint:  srv.URL,
		Region:    "us-east-1",
		Bucket:    "bob-bucket",
		AccessKey: "KEY",
		SecretKey: "SECRET",
		PathStyle: true,
	})
	require.NoError(t, err)

	ctx := context.Background()

	// 1. Abort on list failure
	failList = true
	_, err = GarbageCollectOrphans(ctx, client, "bob_agent/", kr, m, now, defaultOrphanGracePeriod)
	assert.Error(t, err)
	failList = false

	// 1b. Abort on pagination anomaly (truncated with empty token) with zero DELETEs
	badPagination = true
	_, err = GarbageCollectOrphans(ctx, client, "bob_agent/", kr, m, now, defaultOrphanGracePeriod)
	assert.Error(t, err)
	badPagination = false
	mu.Lock()
	assert.Equal(t, 0, deleteCalls)
	mu.Unlock()

	// 2. Abort if manifest revision changed before deletion
	bumpOnVerify = true
	_, err = GarbageCollectOrphans(ctx, client, "bob_agent/", kr, m, now, defaultOrphanGracePeriod)
	assert.ErrorContains(t, err, "manifest revision changed")
	bumpOnVerify = false
	mu.Lock()
	assert.Contains(t, store, oldOrphanKey)
	mu.Unlock()

	// 3. Normal orphan GC deletes only oldOrphanKey, preserving referenced, fresh (<24h), and non-matching keys
	deleted, err := GarbageCollectOrphans(ctx, client, "bob_agent/", kr, m, now, defaultOrphanGracePeriod)
	require.NoError(t, err)
	assert.Equal(t, 1, deleted)

	mu.Lock()
	defer mu.Unlock()
	assert.NotContains(t, store, oldOrphanKey)
	assert.Contains(t, store, refKey)
	assert.Contains(t, store, freshOrphanKey)
	assert.Contains(t, store, nonMatchingKey)
}
