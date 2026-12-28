"""Tests for reasoning-loop detection, no-progress termination, and verify-phase lease keepalive."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from curator.store import Store
from curator.supervisor import (
    MAX_REASONING_ONLY_S,
    STALL_SECS,
    StallWatchdog,
    SupervisorConfig,
    WatchDecision,
    reasoning_only_secs,
)
from tests.curator_fakes import Clock, FakeHarness
from tests.test_curator_supervisor import (
    MODEL,
    create_job,
    event_types,
    finishing_worker,
    job_dir,
    local_route_row,
    make_supervisor,
    scripted_launcher,
    write_brief,
)


@pytest.fixture
def sup_store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "curator.db")
    s.migrate()
    return s


@pytest.fixture
def sup_worktree(tmp_path: Path) -> str:
    wt = tmp_path / "wt"
    wt.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=wt, check=True)
    (wt / "README.md").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=wt, check=True)
    return str(wt)


def test_reasoning_only_secs_tracks_incomplete_timestamped_reasoning_only():
    now = 1_700_000_700.0
    start_ms = int((now - 610.0) * 1000)

    # Ongoing reasoning-only turn with timestamp: returns elapsed seconds.
    msg = {
        "id": "m1",
        "time": {"created": start_ms - 1000, "firstToken": start_ms},
        "content": [{"type": "reasoning", "text": "", "time": {"created": start_ms}}],
    }
    secs = reasoning_only_secs(msg, now)
    assert secs is not None and 609.0 <= secs <= 611.0

    # Message with text or tool part is NOT reasoning-only.
    with_text = {
        "id": "m2",
        "time": {"created": start_ms},
        "content": [
            {"type": "reasoning", "text": "", "time": {"created": start_ms}},
            {"type": "text", "text": "editing file now"},
        ],
    }
    assert reasoning_only_secs(with_text, now) is None

    # Completed reasoning part or completed message is NOT stuck.
    completed_part = {
        "id": "m3",
        "time": {"created": start_ms},
        "content": [{"type": "reasoning", "text": "done", "time": {"created": start_ms, "completed": start_ms + 5000}}],
    }
    assert reasoning_only_secs(completed_part, now) is None

    completed_msg = {
        "id": "m4",
        "time": {"created": start_ms, "completed": start_ms + 5000},
        "content": [{"type": "reasoning", "text": "", "time": {"created": start_ms}}],
    }
    assert reasoning_only_secs(completed_msg, now) is None

    # Synthetic timestamp-less fixture returns None.
    assert reasoning_only_secs({"id": "m5", "parts": [{"type": "reasoning", "text": ""}]}, now) is None


def test_watchdog_catches_endless_reasoning_even_while_sse_events_stream(tmp_path):
    clock = Clock()
    start_ms = int(clock() * 1000)

    class ReasoningClient:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any]:
            return {
                "id": "msg_spiral",
                "time": {"created": start_ms, "firstToken": start_ms},
                "content": [{"type": "reasoning", "text": "", "time": {"created": start_ms}}],
            }

        def last_activity(self, session_id: str) -> float:
            # Simulates continuous reasoning.delta SSE events every second.
            return clock()

    wd = StallWatchdog(ReasoningClient(), clock, stall_secs=STALL_SECS, reasoning_max_secs=MAX_REASONING_ONLY_S)
    assert wd.evaluate("ses_1", str(tmp_path)) is WatchDecision.PROGRESS
    clock.advance(MAX_REASONING_ONLY_S - 30)
    assert wd.evaluate("ses_1", str(tmp_path)) is WatchDecision.PROGRESS
    assert wd.reasoning_loop is False

    clock.advance(35)
    assert wd.evaluate("ses_1", str(tmp_path)) is WatchDecision.STALL
    assert wd.reasoning_loop is True
    diag = wd.diagnosis()
    assert diag is not None
    assert diag.evidence["reasoning_only_secs"] >= MAX_REASONING_ONLY_S


def test_watchdog_ignores_baseline_reasoning_from_carried_session(tmp_path):
    clock = Clock()
    old_ms = int((clock() - MAX_REASONING_ONLY_S - 120) * 1000)

    class CarriedClient:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any]:
            return {
                "id": "msg_old",
                "time": {"created": old_ms, "firstToken": old_ms},
                "content": [{"type": "reasoning", "text": "", "time": {"created": old_ms}}],
            }

        def last_activity(self, session_id: str) -> float | None:
            return None

    wd = StallWatchdog(CarriedClient(), clock, stall_secs=STALL_SECS, reasoning_max_secs=MAX_REASONING_ONLY_S)
    # Seed baseline as _run_attempt does for a carried session.
    wd.baseline = "1:4:msg_old"
    assert wd.evaluate("ses_1", str(tmp_path)) is WatchDecision.PROGRESS
    assert wd.reasoning_loop is False


def test_reasoning_loop_falls_through_to_next_route_immediately(sup_store, sup_worktree, tmp_path, monkeypatch):
    store, worktree = sup_store, sup_worktree
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    class SpiralHarness(FakeHarness):
        def __init__(self) -> None:
            super().__init__(worktree=worktree)
            self.spiral_start_ms: int | None = None

        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            if session_id == "ses_spiral" and self.spiral_start_ms is not None:
                return {
                    "id": "msg_spiral",
                    "time": {"created": self.spiral_start_ms, "firstToken": self.spiral_start_ms},
                    "content": [{"type": "reasoning", "text": "", "time": {"created": self.spiral_start_ms}}],
                }
            return super().last_message(session_id, cwd=cwd)

        def last_activity(self, session_id: str) -> float | None:
            return clock() if session_id == "ses_spiral" else None

    harness = SpiralHarness()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(
        store,
        harness,
        launcher,
        clock,
        max_reasoning_only_s=180,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def spiraling(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_spiral", worktree)
        harness.spiral_start_ms = int(clock() * 1000)

        class Handle:
            pid = 12345
            terminated = False

            def poll(self) -> int | None:
                return -15 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return -15

        return Handle()

    behaviors.extend([spiraling, finishing_worker(worktree, job_dir(tmp_path, job_id))])
    plan = SimpleNamespace(
        ranked=[SimpleNamespace(route=local_route_row(MODEL)), SimpleNamespace(route=local_route_row("backup-model"))]
    )

    result = supervisor.run(job_id, plan)
    assert result["status"] == "awaiting_review"
    events = event_types(store, job_id)
    assert "REASONING_LOOP" in events
    # Immediately fell through to backup-model without restarting MODEL.
    assert [call["entry"].native_id for call in launcher.calls] == [MODEL, "backup-model"]
    row = store.fetchone("SELECT error_class FROM attempts WHERE job_id=? ORDER BY started_at ASC LIMIT 1", (job_id,))
    assert row is not None and row["error_class"] == "reasoning_loop"


def test_no_progress_terminate_fires_after_edit_without_commit(sup_store, sup_worktree, tmp_path, monkeypatch):
    store, worktree = sup_store, sup_worktree
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = FakeHarness(worktree=worktree)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(
        store,
        harness,
        launcher,
        clock,
        first_edit_grace_s=120,
        subsequent_gap_s=120,
        no_progress_terminate_s=180,
        stall_secs=3600,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def edit_then_spin(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_spin", worktree)
        polls = {"n": 0}

        class Handle:
            pid = 23456
            terminated = False

            def poll(self) -> int | None:
                if self.terminated:
                    return -15
                polls["n"] += 1
                if polls["n"] == 1:
                    # Make one file edit without committing, then stall.
                    Path(worktree, "draft.txt").write_text("wip\n", encoding="utf-8")
                return None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return -15

        return Handle()

    # MODEL edits once then stalls -> NO_PROGRESS_TERMINATE falls through to backup-model.
    behaviors.extend(
        [
            edit_then_spin,
            finishing_worker(worktree, job_dir(tmp_path, job_id)),
        ]
    )
    # Force nudges=MAX_NUDGES so NO_PROGRESS_TERMINATE is exercised directly without nudge loop.
    plan = SimpleNamespace(
        ranked=[SimpleNamespace(route=local_route_row(MODEL)), SimpleNamespace(route=local_route_row("backup-model"))]
    )
    monkeypatch.setattr("curator.supervisor.MAX_NUDGES", 0)

    result = supervisor.run(job_id, plan)
    assert result["status"] == "awaiting_review"
    events = event_types(store, job_id)
    assert "NO_PROGRESS_TERMINATE" in events
    assert launcher.calls[-1]["entry"].native_id == "backup-model"


def test_keep_leases_alive_heartbeats_during_slow_verification(sup_store, sup_worktree):
    beats: list[str] = []

    class FakeLeases:
        def heartbeat(self, lease: Any) -> None:
            beats.append(str(lease))

    supervisor = make_supervisor(sup_store, FakeHarness(worktree=sup_worktree), scripted_launcher([]), Clock())
    supervisor.leases = FakeLeases()
    supervisor._worktree_leases["job_x"] = "wt-lease"

    with supervisor._keep_leases_alive("job_x", "gpu-lease", interval_s=0.05):
        time.sleep(0.18)

    count_after_exit = len(beats)
    assert beats.count("wt-lease") >= 2
    assert beats.count("gpu-lease") >= 2
    # Thread stops promptly on exit: no further heartbeats arrive.
    time.sleep(0.12)
    assert len(beats) == count_after_exit


def test_supervisor_config_env_reads_max_reasoning_only_s(monkeypatch):
    from curator.supervisor import supervisor_config_from_env

    assert SupervisorConfig().max_reasoning_only_s == MAX_REASONING_ONLY_S
    monkeypatch.setenv("CURATOR_MAX_REASONING_ONLY_S", "420")
    assert supervisor_config_from_env().max_reasoning_only_s == 420
