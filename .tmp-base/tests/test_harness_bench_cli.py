"""Unit tests for the harness-bench CLI.

Hermetic by construction: the fake harness mirrors the HarnessClient/RunHandle
contract and never touches a real harness, a socket or the network.
"""

from __future__ import annotations

from pathlib import Path

import curator.harness_bench.__main__ as cli


class FakeHandle:
    def __init__(self, exit_code: int = 0):
        self._exit_code = exit_code

    def poll(self):
        return self._exit_code

    def wait(self, timeout=None):
        return self._exit_code

    def terminate(self):
        pass


class PassingHarness:
    """Simulates a worker that correctly fixes the task (copies reference in)."""

    def __init__(self, task: str):
        self.task = task

    def run(self, model, prompt, *, cwd, log_path=None, session_id=None):
        task_dir = Path("curator/harness_bench/tasks") / self.task
        for f in (task_dir / "reference").rglob("*"):
            if f.is_file():
                import shutil
                rel = f.relative_to(task_dir / "reference")
                dest = Path(cwd) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        return FakeHandle(0)

    def sessions_in_worktree(self, worktree, cwd=None):
        return []

    def session_detail(self, session_id, cwd=None):
        return None

    def last_message(self, session_id, cwd=None):
        return None


def test_paid_route_is_refused(capsys):
    rc = cli.main(["--harness", "opencode", "--model", "openrouter/openai/gpt-4",
                   "--task", "fix_bug_off_by_one", "--runs", "1"])
    assert rc == 2
    assert "paid route" in capsys.readouterr().err


def test_unknown_task_is_refused(capsys):
    rc = cli.main(["--harness", "opencode", "--model", "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b",
                   "--task", "does-not-exist", "--runs", "1"])
    assert rc == 2
    assert "unknown task" in capsys.readouterr().err


def test_free_route_prints_table(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_HARNESSES", {"opencode": lambda: PassingHarness("fix_bug_off_by_one")})
    rc = cli.main(["--harness", "opencode", "--model", "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b",
                   "--task", "fix_bug_off_by_one", "--runs", "2", "--time-limit", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "opencode" in out
    assert "passed" in out
    assert "fix_bug_off_by_one" in out


def test_no_harness_selected_refuses():
    rc = cli.main(["--harness", "opencode", "--model", "openrouter/openai/gpt-4",
                   "--task", "fix_bug_off_by_one", "--runs", "1"])
    assert rc == 2
