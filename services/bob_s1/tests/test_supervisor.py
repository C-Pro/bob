from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from bob_s1.supervisor import run_supervised


def test_supervisor_restarts_after_rocm_crash_and_exits_cleanly() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        counter = Path(tmp) / "count.txt"
        script = Path(tmp) / "fake_sidecar.py"
        script.write_text(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import sys

                counter_path = Path({str(counter)!r})
                count = int(counter_path.read_text()) if counter_path.exists() else 0
                count += 1
                counter_path.write_text(str(count))
                if count == 1:
                    sys.exit(134)
                sys.exit(0)
                """
            )
        )

        delays: list[float] = []
        rc = run_supervised(
            [sys.executable, str(script)],
            initial_backoff=0.02,
            max_backoff=0.1,
            sleep_fn=delays.append,
        )
        assert rc == 0
        assert counter.read_text() == "2"
        assert delays


def test_supervisor_stops_at_max_restarts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        counter = Path(tmp) / "count.txt"
        script = Path(tmp) / "always_fail.py"
        script.write_text(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import sys

                counter_path = Path({str(counter)!r})
                count = int(counter_path.read_text()) if counter_path.exists() else 0
                count += 1
                counter_path.write_text(str(count))
                sys.exit(134)
                """
            )
        )

        rc = run_supervised(
            [sys.executable, str(script)],
            max_restarts=2,
            initial_backoff=0.01,
            max_backoff=0.02,
            sleep_fn=lambda _: None,
        )
        assert rc == 134
        # Initial run + 2 restarts = 3 launches
        assert counter.read_text() == "3"


def test_supervisor_forwards_sigterm_to_child() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pid_file = Path(tmp) / "child.pid"
        script = Path(tmp) / "sleeper.py"
        script.write_text(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import os, time

                Path({str(pid_file)!r}).write_text(str(os.getpid()))
                while True:
                    time.sleep(0.05)
                """
            )
        )

        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from bob_s1.supervisor import run_supervised; sys.exit(run_supervised(sys.argv[1:]))",
                sys.executable,
                str(script),
            ],
        )
        try:
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert pid_file.exists()
            child_pid = int(pid_file.read_text())

            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=5)
            assert rc == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

        time.sleep(0.05)
        try:
            os.kill(child_pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert not alive


def test_supervisor_escalates_to_sigkill_when_child_ignores_sigterm() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pid_file = Path(tmp) / "child.pid"
        script = Path(tmp) / "stubborn.py"
        script.write_text(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import os, signal, time

                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                Path({str(pid_file)!r}).write_text(str(os.getpid()))
                while True:
                    time.sleep(0.05)
                """
            )
        )

        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from bob_s1.supervisor import run_supervised; "
                "sys.exit(run_supervised(sys.argv[1:], stop_grace_seconds=0.3))",
                sys.executable,
                str(script),
            ],
        )
        try:
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert pid_file.exists()
            child_pid = int(pid_file.read_text())

            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=5)
            assert rc == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

        time.sleep(0.05)
        try:
            os.kill(child_pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert not alive


def test_supervisor_cleans_up_orphaned_descendant_worker() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        worker_pid_file = Path(tmp) / "worker.pid"
        worker_script = Path(tmp) / "worker.py"
        worker_script.write_text(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import os, time

                Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
                while True:
                    time.sleep(0.05)
                """
            )
        )
        parent_script = Path(tmp) / "parent.py"
        parent_script.write_text(
            textwrap.dedent(
                f"""
                import subprocess, sys, time
                from pathlib import Path

                subprocess.Popen([sys.executable, {str(worker_script)!r}])
                deadline = time.monotonic() + 5.0
                while not Path({str(worker_pid_file)!r}).exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                sys.exit(0)
                """
            )
        )

        rc = run_supervised(
            [sys.executable, str(parent_script)],
            stop_grace_seconds=0.3,
            sleep_fn=lambda _: None,
        )
        assert rc == 0
        assert worker_pid_file.exists()
        worker_pid = int(worker_pid_file.read_text())

        time.sleep(0.05)
        try:
            os.kill(worker_pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert not alive


def test_supervisor_restarts_a_live_unhealthy_child(tmp_path: Path) -> None:
    marker = tmp_path / "first-launch"
    script = (
        "import sys, time; from pathlib import Path; "
        "marker = Path(sys.argv[1]); already_ran = marker.exists(); marker.touch(); "
        "time.sleep(30 if not already_ran else 0)"
    )
    health_checks = iter([True, False, False, False])
    assert run_supervised(
        [sys.executable, "-c", script, str(marker)],
        max_restarts=1,
        initial_backoff=0.01,
        stop_grace_seconds=0.1,
        health_check=lambda: next(health_checks, True),
        health_interval=0.01,
        startup_timeout=5.0,
        health_timeout=0.1,
    ) == 0
    assert marker.exists()
