"""Harness transport: subprocess runner stdin, process-group termination.

The runner is the one place a probe feeds stdin to a child process, so its
argument handling is a correctness surface, not plumbing.
"""

from __future__ import annotations

import subprocess
import sys

from curator.harness import RunHandle, subprocess_runner


def test_subprocess_runner_feeds_stdin_text():
    # input= and stdin= are mutually exclusive in subprocess: the runner must
    # pick one, and a probe that feeds stdin must not raise.
    result = subprocess_runner(
        [sys.executable, "-c", "import sys; print(sys.stdin.read().strip())"],
        stdin_text="hello\n",
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "hello"


def test_subprocess_runner_closes_stdin_without_text():
    result = subprocess_runner([sys.executable, "-c", "import sys; print(sys.stdin.read())"])
    assert result.returncode == 0
    assert result.stdout.strip() == ""


def test_subprocess_runner_stdin_text_with_to_file():
    result = subprocess_runner(
        [sys.executable, "-c", "import sys; print(sys.stdin.read().strip())"],
        stdin_text="catalog",
        to_file=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "catalog"


def test_terminate_escalates_past_a_process_that_ignores_sigint():
    # A child that ignores SIGINT must still die: the group is escalated to
    # SIGTERM (and SIGKILL behind it) until the process is gone.
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "time.sleep(60)\n",
        ],
        start_new_session=True,
    )
    handle = RunHandle(proc)
    try:
        handle.terminate(grace_s=1.0)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:  # pragma: no cover - escalation failed
            proc.kill()
            proc.wait(timeout=5)
