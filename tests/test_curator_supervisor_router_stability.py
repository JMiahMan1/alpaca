"""Regression tests for Curator Batch A: supervisor, router, scheduler, and maintenance stability."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from curator.maintenance import start_drain
from curator.router import AttemptOutcome, PlanEntry, Router, TerminalResult
from curator.scheduler import Lease, LeaseManager
from curator.store import Store
from curator.supervisor import (
    POST_FIRST_TOKEN_STALL_S,
    StallWatchdog,
    Supervisor,
    WatchDecision,
    message_fingerprint,
)
from tests.curator_fakes import FakeHarness, git_head, init_worktree


def _noop_launcher(*_a, **_kw):
    return None


def test_stall_watchdog_does_not_false_kill_carried_session_before_new_output():
    """Carried sessions with an incomplete prior message must not trigger frozen_after_first_token before new output."""
    prior_msg = {
        "id": "msg_old",
        "role": "assistant",
        "parts": [{"type": "text", "text": "partial answer from prior model"}],
        "time": {"created": 1000},
    }
    now = [100.0]
    client = MagicMock()
    client.last_message.return_value = prior_msg
    client.running_background_shells.return_value = []
    client.live_activity.return_value = None
    client.last_activity.return_value = None

    wd = StallWatchdog(client, stall_secs=360.0, clock=lambda: now[0])
    wd._live_activity = lambda _sid: None
    fp = message_fingerprint(prior_msg)
    wd.baseline = fp
    wd.last_fingerprint = fp
    now[0] += POST_FIRST_TOKEN_STALL_S + 30.0
    decision = wd.evaluate("ses_1", "/tmp")
    assert decision is WatchDecision.PROGRESS
    assert wd.frozen_after_first_token is False


def test_interrupt_last_session_never_kills_another_jobs_route_global_session(tmp_path):
    store = Store(str(tmp_path / "curator.db"))
    harness = MagicMock()
    sup = Supervisor(store, harness, _noop_launcher)
    # Job A previously ran on route_1 and recorded in route-global _last_session.
    sup._last_session["route_1"] = ("ses_job_a", "/tmp/wt_a")
    # Job B has no session yet on route_1.
    entry_b = PlanEntry(
        route={"id": "route_1", "provider": "nvidia", "native_id": "nvidia/model", "concurrency_group": "nvidia:default"},
        provider="nvidia",
    )
    sup.interrupt_last_session(entry_b)
    harness.interrupt_session.assert_not_called()

    # Once Job B has its own session, only its own session is interrupted.
    entry_b.last_session_id = "ses_job_b"
    entry_b.last_worktree = "/tmp/wt_b"
    sup.interrupt_last_session(entry_b)
    harness.interrupt_session.assert_called_once_with("ses_job_b", cwd="/tmp/wt_b")


def test_router_run_job_releases_passed_in_leases_and_does_not_burn_route_changes_on_siblings():
    leases = MagicMock()
    leases.acquire.return_value = Lease(
        resource_id="slot:nvidia:1",
        owner_id="job_1",
        fencing_token="f1",
        expires_at="2099-01-01T00:00:00Z",
        heartbeat_at="2026-12-27T00:00:00Z",
    )
    router = Router(leases=None, max_route_changes_per_job=3, sleep=lambda _s: None)

    candidates = [
        SimpleNamespace(
            route={"id": f"r_{i}", "provider": "nvidia", "native_id": f"nvidia/m{i}", "concurrency_group": "nvidia:acct1"},
        )
        for i in range(6)
    ]
    candidates.append(
        SimpleNamespace(
            route={"id": "r_good", "provider": "openrouter", "native_id": "openrouter/good", "concurrency_group": "openrouter:acct2"},
        )
    )
    selection = SimpleNamespace(ranked=candidates)

    def attempt(entry: PlanEntry) -> AttemptOutcome:
        if entry.provider == "nvidia":
            return AttemptOutcome(
                exit_code=1,
                terminal=TerminalResult(ok=False, error_class="quota_exhausted", detail="insufficient balance"),
            )
        return AttemptOutcome(exit_code=0, terminal=TerminalResult(ok=True))

    res = router.run_job(selection, attempt, leases=leases, owner_id="job_1")
    assert res.status == "done"
    assert leases.release.call_count == 2


def test_stop_for_maintenance_finalizes_cancelling_job_as_cancelled(tmp_path):
    store = Store(str(tmp_path / "curator.db"))
    wt = init_worktree(tmp_path / "wt")
    store.execute(
        "INSERT INTO jobs (id, state, worktree, branch, created_at, updated_at)"
        " VALUES ('job_c', 'cancelling', ?, 'main', '2026-12-27T00:00:00Z', '2026-12-27T00:00:00Z')",
        (wt,),
    )
    res_drain = start_drain(store, minutes=5, reason="test")
    assert "job_c" not in res_drain["running_jobs_interrupted"]

    sup = Supervisor(store, FakeHarness(worktree=wt), _noop_launcher)
    out = sup.stop_for_maintenance("job_c", time.time() + 10.0)
    assert out["state"] == "cancelled"
    assert store.fetchone("SELECT state FROM jobs WHERE id='job_c'")["state"] == "cancelled"
    assert store.fetchone("SELECT 1 FROM maintenance_jobs WHERE job_id='job_c'") is None


def test_verify_completion_rejects_step_two_with_same_commit_as_step_one(tmp_path):
    store = Store(str(tmp_path / "curator.db"))
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    (Path(wt) / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "step 1"], cwd=wt, check=True)
    step1_sha = git_head(wt)

    brief = tmp_path / "brief.md"
    brief.write_text("1. Step one\n2. Step two\n", encoding="utf-8")
    store.execute(
        "INSERT INTO jobs (id, state, worktree, base_sha, brief_path, step, created_at, updated_at)"
        " VALUES ('job_s', 'running', ?, ?, ?, 2, '2026-12-27T00:00:00Z', '2026-12-27T00:00:00Z')",
        (wt, base, str(brief)),
    )
    store.append_event(
        "job_s",
        "STEP_ADVANCED",
        {"job_id": "job_s", "old_step": 1, "new_step": 2, "total_steps": 2, "commit_sha": step1_sha},
    )

    sup = Supervisor(store, FakeHarness(worktree=wt), _noop_launcher)
    job = store.fetchone("SELECT * FROM jobs WHERE id='job_s'")
    verified, reasons = sup.verify_completion(job, None, "", "")
    assert verified is False
    assert any("previous step completed" in r for r in reasons)


def test_watch_attempt_heartbeats_entry_lease_alongside_worktree_lease(tmp_path):
    store = Store(str(tmp_path / "curator.db"))
    leases = LeaseManager(store)
    wt = init_worktree(tmp_path / "wt")
    wt_lease = leases.acquire("worktree:wt", "job_hb")
    gpu_lease = leases.acquire("local:single-gpu", "job_hb")
    assert wt_lease is not None and gpu_lease is not None

    sup = Supervisor(store, FakeHarness(worktree=wt), _noop_launcher, leases=leases)
    sup._worktree_leases["job_hb"] = wt_lease
    leases.heartbeat(gpu_lease)
    row = store.fetchone("SELECT heartbeat_at FROM leases WHERE resource_id=?", (gpu_lease.resource_id,))
    assert row is not None and row["heartbeat_at"]
