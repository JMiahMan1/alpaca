"""Unit tests for the harness-bench runner.

Hermetic by construction: the fakes mirror the HarnessClient/RunHandle
contract and never touch a real harness, a socket or the network.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from curator.harness_bench.runner import run_task

TASKS = Path(__file__).resolve().parents[1] / "curator" / "harness_bench" / "tasks"


class FakeHandle:
    def __init__(self, exit_code: int = 0, wait_timeout: float | None = None):
        self._exit_code = exit_code
        self._wait_timeout = wait_timeout
        self._timed_out = False

    def poll(self):
        return self._exit_code

    def wait(self, timeout=None):
        if self._wait_timeout is not None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0.5)
        return self._exit_code

    def terminate(self):
        pass


class FakeHarness:
    """Simulates a worker that correctly fixes the task (copies reference in)."""

    def __init__(self, task: str, exit_code: int = 0, wait_timeout=None):
        self.task = task
        self.exit_code = exit_code
        self.wait_timeout = wait_timeout

    def run(self, model, prompt, *, cwd, log_path=None, session_id=None):
        task_dir = TASKS / self.task
        for f in (task_dir / "reference").rglob("*"):
            if f.is_file():
                rel = f.relative_to(task_dir / "reference")
                dest = Path(cwd) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        return FakeHandle(self.exit_code, self.wait_timeout)

    def sessions_in_worktree(self, worktree, cwd=None):
        return []

    def session_detail(self, session_id, cwd=None):
        return None

    def all_messages(self, session_id, cwd=None):
        return []


class NoOpHarness(FakeHarness):
    def run(self, model, prompt, *, cwd, log_path=None, session_id=None):
        return FakeHandle(0, self.wait_timeout)


class FailingHarness(FakeHarness):
    """A worker that does not fix the bug and then exits non-zero."""

    def __init__(self, task, exit_code=1, wait_timeout=None):
        super().__init__(task, exit_code, wait_timeout)


class BadWorkerHarness(FakeHarness):
    """A worker that fixes the bug but also changes a file it was not asked for."""

    def run(self, model, prompt, *, cwd, log_path=None, session_id=None):
        task_dir = TASKS / self.task
        for f in (task_dir / "reference").rglob("*"):
            if f.is_file():
                rel = f.relative_to(task_dir / "reference")
                dest = Path(cwd) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        extra = Path(cwd) / "extra.txt"
        extra.write_text("oops\n")
        return FakeHandle(0, self.wait_timeout)


def test_successful_worker_passes():
    rec = run_task(FakeHarness("fix_bug_off_by_one"), "fix_bug_off_by_one", "m", 30)
    assert rec["result"] == "passed"
    assert rec["files_changed"] == []
    assert rec["harness"] == "FakeHarness"
    assert rec["task"] == "fix_bug_off_by_one"
    assert rec["model"] == "m"


def test_noop_worker_fails():
    rec = run_task(NoOpHarness("fix_bug_off_by_one"), "fix_bug_off_by_one", "m", 30)
    assert rec["result"] == "failed"


def test_nonzero_harness_exit_is_no_result_not_failed():
    rec = run_task(FailingHarness("fix_bug_off_by_one", 1), "fix_bug_off_by_one", "m", 30)
    assert rec["result"] == "no_result"
    assert "harness exited" in rec["reason"]


def test_timed_out_run_is_no_result():
    rec = run_task(NoOpHarness("fix_bug_off_by_one", wait_timeout=20), "fix_bug_off_by_one", "m", 0.5)
    assert rec["result"] == "no_result"
    assert "timed out" in rec["reason"]


def test_extra_file_change_is_reported():
    rec = run_task(BadWorkerHarness("fix_bug_off_by_one"), "fix_bug_off_by_one", "m", 30)
    assert "extra.txt" in rec["files_changed"]


def test_result_record_has_all_keys():
    rec = run_task(FakeHarness("fix_bug_off_by_one"), "fix_bug_off_by_one", "m", 30)
    for key in ("harness", "model", "task", "result", "seconds", "tokens",
                "files_changed", "claimed_success"):
        assert key in rec


def test_a_change_the_worker_committed_itself_is_still_reported():
    class Committer(FakeHarness):
        def run(self, model, prompt, *, cwd, log_path=None, session_id=None):
            handle = super().run(model, prompt, cwd=cwd)
            (Path(cwd) / "notes.txt").write_text("not asked for")
            subprocess.run(["git", "add", "-A"], cwd=cwd, check=True)
            subprocess.run(["git", "-c", "user.email=w@local", "-c", "user.name=w", "commit", "-qm", "mine"], cwd=cwd, check=True)
            return handle

    record = run_task(Committer("fix_bug_off_by_one"), "fix_bug_off_by_one", "free/model", 5)
    assert record["result"] == "passed"
    assert record["files_changed"] == ["notes.txt"]


def test_the_folder_stays_when_asked_for():
    record = run_task(FakeHarness("fix_bug_off_by_one"), "fix_bug_off_by_one", "free/model", 5, keep=True)
    folder = Path(record["folder"])
    try:
        assert (folder / "work" / "math_utils.py").is_file()
    finally:
        shutil.rmtree(folder)


def test_the_last_words_of_the_worker_count_not_the_idle_marker_after_them():
    class Talker(FakeHarness):
        def sessions_in_worktree(self, worktree, cwd=None):
            return [{"id": "ses_1", "time": {"created": 1}}]

        def all_messages(self, session_id, cwd=None):
            return [{"type": "assistant", "content": [{"type": "text", "text": "Fixed, all tests pass."}]},
                    {"type": "idle", "outcome": "succeeded"}]

    assert run_task(Talker("fix_bug_off_by_one"), "fix_bug_off_by_one", "free/model", 5)["claimed_success"] is True
