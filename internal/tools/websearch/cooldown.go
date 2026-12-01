package websearch

import (
	"crypto/rand"
	"math"
	"math/big"
	"sync"
	"time"
)

const maxJitterBound = time.Duration(math.MaxInt64 - 1)

type cooldownState int

const (
	cooldownClosed cooldownState = iota
	cooldownOpen
	cooldownProbing
)

// CooldownDecision describes whether a caller is permitted to attempt the provider
// and carries ownership metadata required when reporting the attempt outcome.
type CooldownDecision struct {
	Allowed    bool
	IsProbe    bool
	Generation uint64
	ProbeToken uint64
	SkipReason string
	Until      time.Time
}

// CooldownTracker coordinates mutex-protected suspension windows and single-flight
// recovery probes across concurrent callers.
type CooldownTracker struct {
	mu         sync.Mutex
	state      cooldownState
	until      time.Time
	reason     string
	generation uint64
	probeToken uint64
	now        func() time.Time
	jitter     func(max time.Duration) time.Duration
}

// NewCooldownTracker creates a CooldownTracker with injectable clock and jitter functions.
func NewCooldownTracker(now func() time.Time, jitter func(max time.Duration) time.Duration) *CooldownTracker {
	if now == nil {
		now = time.Now
	}
	if jitter == nil {
		jitter = func(max time.Duration) time.Duration {
			if max <= 0 {
				return 0
			}
			if max > maxJitterBound {
				max = maxJitterBound
			}
			n, err := rand.Int(rand.Reader, big.NewInt(int64(max)+1))
			if err != nil {
				return 0
			}
			return time.Duration(n.Int64())
		}
	}
	return &CooldownTracker{
		state:  cooldownClosed,
		now:    now,
		jitter: jitter,
	}
}

// Acquire determines whether a caller may execute a request or recovery probe,
// or must skip the provider while suspended.
func (c *CooldownTracker) Acquire() CooldownDecision {
	c.mu.Lock()
	defer c.mu.Unlock()

	switch c.state {
	case cooldownClosed:
		return CooldownDecision{
			Allowed:    true,
			Generation: c.generation,
		}
	case cooldownOpen:
		now := c.now()
		if now.Before(c.until) {
			return CooldownDecision{
				Allowed:    false,
				SkipReason: c.reason,
				Until:      c.until,
			}
		}
		c.state = cooldownProbing
		c.probeToken++
		return CooldownDecision{
			Allowed:    true,
			IsProbe:    true,
			Generation: c.generation,
			ProbeToken: c.probeToken,
			Until:      c.until,
		}
	case cooldownProbing:
		return CooldownDecision{
			Allowed:    false,
			SkipReason: "recovery_probe_in_progress",
			Until:      c.until,
		}
	default:
		return CooldownDecision{
			Allowed:    true,
			Generation: c.generation,
		}
	}
}

// CompleteSuccess records a successful provider call. Only an active recovery probe
// with a matching ProbeToken AND unchanged Generation clears a suspension; if another
// request extended the cooldown while the probe was in flight, probe ownership is
// released back to cooldownOpen without erasing the newer suspension.
func (c *CooldownTracker) CompleteSuccess(d CooldownDecision) (recovered bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if !d.IsProbe {
		return false
	}
	if c.state != cooldownProbing || c.probeToken != d.ProbeToken {
		return false
	}
	if c.generation != d.Generation {
		c.state = cooldownOpen
		return false
	}
	c.state = cooldownClosed
	c.until = time.Time{}
	c.reason = ""
	c.generation++
	return true
}

// CompleteCancel releases probe ownership when the probing caller's context was
// cancelled, returning the tracker to cooldownOpen with its existing deadline so
// the next caller can probe immediately without wedging or penalizing the provider.
func (c *CooldownTracker) CompleteCancel(d CooldownDecision) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if d.IsProbe && c.state == cooldownProbing && c.probeToken == d.ProbeToken {
		c.state = cooldownOpen
	}
}

func saturatingAddDuration(a, b time.Duration) time.Duration {
	if a <= 0 {
		if b <= 0 {
			return 0
		}
		return b
	}
	if b <= 0 {
		return a
	}
	if a > time.Duration(math.MaxInt64)-b {
		return time.Duration(math.MaxInt64)
	}
	return a + b
}

func boundedDelay(base, maxJitter, floor time.Duration, jitterFn func(time.Duration) time.Duration) time.Duration {
	if base < 0 {
		base = 0
	}
	delay := base
	if maxJitter > 0 {
		if maxJitter > maxJitterBound {
			maxJitter = maxJitterBound
		}
		j := jitterFn(maxJitter)
		if j > 0 {
			delay = saturatingAddDuration(delay, j)
		}
	}
	if floor > delay {
		delay = floor
	}
	return delay
}

// RecordCooldown opens or extends a suspension window measured from now.
// It never shortens an existing longer cooldown, and always releases probe ownership
// on probe completion while preserving the maximum applicable deadline.
func (c *CooldownTracker) RecordCooldown(d CooldownDecision, base time.Duration, maxJitter time.Duration, floor time.Duration, reason string) (until time.Time, changed bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	delay := boundedDelay(base, maxJitter, floor, c.jitter)
	now := c.now()
	newUntil := now.Add(delay)

	if d.IsProbe {
		if c.state != cooldownProbing || c.probeToken != d.ProbeToken {
			return c.until, false
		}
		c.state = cooldownOpen
		if newUntil.After(c.until) {
			c.until = newUntil
			c.reason = reason
			c.generation++
			return c.until, true
		}
		// Keep the longer existing suspension established while the probe ran.
		return c.until, false
	}

	switch c.state {
	case cooldownClosed:
		c.state = cooldownOpen
		c.until = newUntil
		c.reason = reason
		c.generation++
		return c.until, true
	case cooldownOpen:
		if newUntil.After(c.until) {
			c.until = newUntil
			c.reason = reason
			c.generation++
			return c.until, true
		}
		return c.until, false
	case cooldownProbing:
		// Bump generation so the in-flight probe cannot erase this newer suspension.
		if newUntil.After(c.until) {
			c.until = newUntil
			c.reason = reason
			c.generation++
			return c.until, true
		}
		return c.until, false
	default:
		return c.until, false
	}
}
