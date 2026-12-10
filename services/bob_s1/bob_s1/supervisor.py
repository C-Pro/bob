from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from typing import Callable, Sequence
from urllib.request import ProxyHandler, build_opener

logger = logging.getLogger(__name__)


def _format_exit_status(code: int) -> str:
    if code < 0:
        sig_num = -code
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        return f"signal {sig_name} (exit {128 + sig_num})"
    return f"exit code {code}"


_DEFAULT_STOP_GRACE_SECONDS = 10.0


def _terminate_process_group(proc: subprocess.Popen[bytes] | None, pgid: int | None, grace_seconds: float) -> None:
    """Terminate the owned process group even if the direct child already exited with live workers."""
    if pgid is None:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        if proc is not None and proc.poll() is None:
            proc.terminate()

    deadline = time.monotonic() + max(0.05, grace_seconds)
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=min(0.1, max(0.01, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except OSError:
            return
        time.sleep(0.02)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        if proc is not None and proc.poll() is None:
            proc.kill()
    if proc is not None and proc.poll() is None:
        proc.wait()


def run_supervised(
    cmd: Sequence[str],
    *,
    max_restarts: int = 0,
    initial_backoff: float = 1.0,
    max_backoff: float = 30.0,
    healthy_reset_seconds: float = 60.0,
    stop_grace_seconds: float = _DEFAULT_STOP_GRACE_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    health_check: Callable[[], bool] | None = None,
    health_interval: float = 2.0,
    startup_timeout: float = 180.0,
    health_timeout: float = 10.0,
) -> int:
    """Run cmd in a supervised loop, restarting on non-zero exit until clean exit or signal stop."""
    if not cmd:
        raise ValueError("cmd must not be empty")
    if initial_backoff <= 0:
        initial_backoff = 0.1
    if max_backoff < initial_backoff:
        max_backoff = initial_backoff
    if stop_grace_seconds <= 0:
        stop_grace_seconds = 0.1

    stop_requested = False
    active_proc: subprocess.Popen[bytes] | None = None
    active_pgid: int | None = None

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("bob-s1 supervisor received signal %s; stopping child group", signum)
        if active_pgid is not None:
            try:
                os.killpg(active_pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except OSError:
                if active_proc is not None and active_proc.poll() is None:
                    active_proc.terminate()

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)

    restarts = 0
    backoff = initial_backoff

    try:
        while not stop_requested:
            started_at = time.monotonic()
            logger.info("Starting bob-s1 sidecar (restarts=%d): %s", restarts, " ".join(cmd))
            active_proc = subprocess.Popen(list(cmd), start_new_session=True)
            active_pgid = active_proc.pid
            exit_code: int | None = None
            next_health_check = started_at + health_interval
            last_healthy: float | None = None
            while not stop_requested:
                try:
                    exit_code = active_proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    if health_check is None or now < next_health_check:
                        continue
                    next_health_check = now + health_interval
                    if health_check():
                        last_healthy = now
                        continue
                    healthy_since = started_at if last_healthy is None else last_healthy
                    deadline = startup_timeout if last_healthy is None else health_timeout
                    if now - healthy_since >= deadline:
                        logger.warning("bob-s1 sidecar failed its health watchdog")
                        exit_code = 1
                        break
            uptime = time.monotonic() - started_at

            if stop_requested:
                _terminate_process_group(active_proc, active_pgid, stop_grace_seconds)
                active_proc = None
                active_pgid = None
                return 0
            assert exit_code is not None

            # Clean up any orphaned descendants in the child's process group before continuing or restarting.
            _terminate_process_group(active_proc, active_pgid, stop_grace_seconds)
            active_proc = None
            active_pgid = None

            if exit_code == 0:
                logger.info("bob-s1 sidecar exited cleanly (0)")
                return 0

            logger.warning(
                "bob-s1 sidecar crashed (%s) after %.1fs uptime",
                _format_exit_status(exit_code),
                uptime,
            )

            if max_restarts > 0 and restarts >= max_restarts:
                logger.error("Reached max_restarts=%d; stopping supervisor", max_restarts)
                return 128 + (-exit_code) if exit_code < 0 else exit_code

            if healthy_reset_seconds > 0 and uptime >= healthy_reset_seconds:
                backoff = initial_backoff

            restarts += 1
            wait_s = min(backoff, max_backoff)
            logger.info("Restarting bob-s1 sidecar in %.2fs (attempt %d)", wait_s, restarts)
            sleep_step = 0.05
            remaining = wait_s
            while remaining > 0 and not stop_requested:
                dt = min(sleep_step, remaining)
                sleep_fn(dt)
                remaining -= dt
            backoff = min(backoff * 2.0, max_backoff)

        return 0
    finally:
        if active_pgid is not None:
            _terminate_process_group(active_proc, active_pgid, stop_grace_seconds)
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def check_health(url: str, max_job_seconds: float) -> bool:
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(url, timeout=1.0) as response:
            health = json.loads(response.read(16384))
        return health["status"] == "ok" and float(health["active_job_seconds"]) < max_job_seconds
    except (OSError, ValueError, TypeError, KeyError):
        return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Supervised restart-on-failure runner for bob-s1 sidecar")
    parser.add_argument("--host", default=None, help="Bind host forwarded to bob_s1.app")
    parser.add_argument("--port", type=int, default=None, help="Bind port forwarded to bob_s1.app")
    parser.add_argument("--max-restarts", type=int, default=0, help="Max restarts before giving up (0 = unlimited)")
    parser.add_argument("--initial-backoff", type=float, default=1.0, help="Initial restart backoff in seconds")
    parser.add_argument("--max-backoff", type=float, default=30.0, help="Maximum restart backoff in seconds")
    parser.add_argument(
        "--healthy-reset-seconds",
        type=float,
        default=60.0,
        help="Reset backoff when child stays up at least this many seconds",
    )
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="Seconds allowed for model startup")
    parser.add_argument(
        "--max-job-seconds", type=float, default=120.0,
        help="Maximum active inference time before the health watchdog marks the sidecar unhealthy",
    )
    args = parser.parse_args(argv)
    if args.startup_timeout <= 0 or args.max_job_seconds <= 0:
        parser.error("watchdog time limits must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    cmd = [sys.executable, "-m", "bob_s1.app"]
    if args.host:
        cmd.extend(["--host", args.host])
    if args.port is not None:
        cmd.extend(["--port", str(args.port)])

    host = args.host or os.environ.get("BOB_S1_HOST") or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1" if host == "0.0.0.0" else "::1"
    if ":" in host:
        host = f"[{host}]"
    port = args.port or int(os.environ.get("BOB_S1_PORT", "8090"))
    health_url = f"http://{host}:{port}/healthz"

    exit_code = run_supervised(
        cmd,
        max_restarts=args.max_restarts,
        initial_backoff=args.initial_backoff,
        max_backoff=args.max_backoff,
        healthy_reset_seconds=args.healthy_reset_seconds,
        startup_timeout=args.startup_timeout,
        health_check=lambda: check_health(health_url, args.max_job_seconds),
    )
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
