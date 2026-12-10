package gateway

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/fasthttp/websocket"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newInMemoryWSConn(t *testing.T) (*websocket.Conn, net.Conn) {
	t.Helper()
	clientSide, serverSide := net.Pipe()
	t.Cleanup(func() {
		_ = clientSide.Close()
		_ = serverSide.Close()
	})

	// Minimal RFC 6455 handshake on serverSide so Dialer succeeds in-memory without TCP sockets.
	errCh := make(chan error, 1)
	go func() {
		br := bufio.NewReader(serverSide)
		req, err := http.ReadRequest(br)
		if err != nil {
			errCh <- err
			return
		}
		key := req.Header.Get("Sec-WebSocket-Key")
		h := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		accept := base64.StdEncoding.EncodeToString(h[:])
		resp := "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n"
		_, err = serverSide.Write([]byte(resp))
		errCh <- err
	}()

	dialer := websocket.Dialer{
		NetDial: func(string, string) (net.Conn, error) {
			return clientSide, nil
		},
	}
	conn, _, err := dialer.Dial("ws://in-memory/ws", nil)
	require.NoError(t, err)
	require.NoError(t, <-errCh)
	return conn, serverSide
}

func TestGateway_SendMessageContext_InterruptBlockedWriteAndUnlockStop(t *testing.T) {
	conn, _ := newInMemoryWSConn(t)
	gw := &Gateway{
		conn: conn,
	}

	// Because nothing reads from serverSide of net.Pipe, writing a large payload blocks inside WriteJSON.
	payload := strings.Repeat("a", 64*1024)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	sendErrCh := make(chan error, 1)
	go func() {
		sendErrCh <- gw.SendMessageContext(ctx, "dm_alice", payload)
	}()

	// Stop must not deadlock on g.mu while SendMessageContext is blocked writing.
	stopDone := make(chan struct{})
	time.Sleep(15 * time.Millisecond)
	go func() {
		gw.Stop()
		close(stopDone)
	}()

	select {
	case <-stopDone:
	case <-time.After(2 * time.Second):
		t.Fatal("Gateway.Stop deadlocked during blocked SendMessageContext")
	}

	select {
	case err := <-sendErrCh:
		require.Error(t, err)
		assert.NotNil(t, err)
	case <-time.After(2 * time.Second):
		t.Fatal("SendMessageContext did not unblock on Stop/timeout")
	}

	gw.mu.Lock()
	assert.Nil(t, gw.conn)
	gw.mu.Unlock()
}
