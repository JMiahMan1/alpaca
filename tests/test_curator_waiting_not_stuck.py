"""Waiting for a free route is not being stuck.

A job that only waits for capacity stays queued: it is never moved to
needs_human, spends no recovery try, and does not count toward the requeue
loop limit. Only a job Curator never even tried to start - past the stuck
window, with the dispatcher no longer holding it - is kicked back in front
of the dispatcher. Every test here runs on a fake clock; the last one runs
the real app end to end.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.scheduler import LeaseManager
from curator.server import create_app
from curator.store import Store, epoch_to_iso
from tests.curator_fakes import (
    Clock,
    FakeHarness,
    route_row,
    scripted_launcher,
    seed_probe_ok,
    seed_route,
)
from tests.test_curator_stuck_job_guard import (
    create_job,
    event_types,
    make_supervisor,
    write_brief,
)

REQ = "provA/model-x"
BUSY_GROUP = "account:busy"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def worktree(tmp_path):
    from tests.curator_fakes import init_worktree

    return init_worktree(tmp_path / "wt")


@pytest.fixture
def harness(worktree):
    return FakeHarness(worktree=worktree)


def _queue_old_job(store: Store, supervisor: Any, worktree: str, tmp_path: Any, clock: Clock, age_s: float) -> str:
    """A queued job whose creation stamp is ``age_s`` seconds in the past."""
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    stamp = epoch_to_iso(clock.now - age_s)
    store.execute(
        "UPDATE jobs SET state='queued', created_at=?, updated_at=? WHERE id=?", (stamp, stamp, job_id)
    )
    return job_id


def test_a_job_waiting_for_capacity_never_becomes_needs_human(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=0)
    store.append_event(
        job_id,
        "CAPACITY_REQUEUE",
        {"job_id": job_id, "attempts": 0, "reason": "every eligible route is at capacity"},
    )

    # Two hours of waiting for a free route.
    clock.advance(7200)
    actions = supervisor.watchdog_tick()

    assert actions == []
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "queued"
    types = event_types(store, job_id)
    assert "JOB_NEEDS_HUMAN" not in types
    assert "JOB_WATCHDOG" not in types


def test_capacity_waits_do_not_count_toward_the_requeue_limit(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_REQUEUE_LOOPS", "2")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=7200)
    # Far more capacity waits than the loop limit would ever allow, each with
    # zero attempts: none of them is a loop.
    for i in range(8):
        store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 0, "n": i})

    actions = supervisor.watchdog_tick()

    assert actions == []
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "queued"
    assert "JOB_NEEDS_HUMAN" not in event_types(store, job_id)


def test_a_capacity_wait_after_real_requeues_still_stays_queued(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_REQUEUE_LOOPS", "2")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=7200)
    # Three real requeues (over the limit of two), then the job is simply
    # waiting for capacity. The wait is the last word: the job stays queued.
    store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 1})
    store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 1})
    store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 1})
    store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 0})

    actions = supervisor.watchdog_tick()

    assert actions == []
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "queued"
    assert "JOB_NEEDS_HUMAN" not in event_types(store, job_id)


def test_a_local_last_requeue_keeps_the_job_queued(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_REQUEUE_LOOPS", "2")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=7200)
    store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 0, "n": 0})
    store.append_event(
        job_id,
        "LOCAL_LAST_REQUEUE",
        {"job_id": job_id, "native_id": "local/model", "busy_skips": 1},
    )

    actions = supervisor.watchdog_tick()

    assert actions == []
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "queued"
    assert "JOB_NEEDS_HUMAN" not in event_types(store, job_id)


def test_a_queued_job_nobody_ever_tried_is_kicked_back(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=1900)
    # The dispatcher no longer holds the job: nothing would ever start it.
    supervisor.dispatcher_tracks = lambda _job_id: False

    actions = supervisor.watchdog_tick()

    kicks = [a for a in actions if a["job_id"] == job_id]
    assert len(kicks) == 1
    assert kicks[0]["action"] == "requeue_kicked"
    # A kick is never an escalation: the job stays queued.
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "queued"
    types = event_types(store, job_id)
    assert "JOB_REQUEUE_KICKED" in types
    assert "JOB_NEEDS_HUMAN" not in types
    assert "JOB_WATCHDOG" not in types

    # Once per stranding episode: the next tick does not double-report it.
    supervisor.watchdog_tick()
    kicked = [e for e in store.events(job_id) if e["type"] == "JOB_REQUEUE_KICKED"]
    assert len(kicked) == 1


def test_a_job_the_dispatcher_still_holds_is_never_kicked(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=1900)
    # The dispatcher holds the job: its gates wait for a free route and the
    # rescan starts it the moment one frees. That is waiting, not stuck.
    supervisor.dispatcher_tracks = lambda _job_id: True

    actions = supervisor.watchdog_tick()

    assert [a for a in actions if a["job_id"] == job_id] == []
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "queued"
    assert "JOB_REQUEUE_KICKED" not in event_types(store, job_id)


def test_a_job_lost_after_an_earlier_run_is_kicked_back_too(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=1900)
    store.append_event(job_id, "ATTEMPT_STARTED", {"attempt_id": "att_1"})
    supervisor.dispatcher_tracks = lambda _job_id: False

    actions = supervisor.watchdog_tick()

    assert [a["action"] for a in actions if a["job_id"] == job_id] == ["requeue_kicked"]


def test_a_job_that_ran_and_now_waits_for_hours_is_not_stopped(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=7200)
    store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 2})
    supervisor.dispatcher_tracks = lambda _job_id: True

    assert [a for a in supervisor.watchdog_tick() if a["job_id"] == job_id] == []
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "queued"


def test_without_a_tracking_hook_the_watchdog_never_kicks(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _queue_old_job(store, supervisor, worktree, tmp_path, clock, age_s=1900)
    # No hook wired (a bare supervisor): unknown is never kicked on a guess.
    assert supervisor.dispatcher_tracks is None

    actions = supervisor.watchdog_tick()

    assert [a for a in actions if a["job_id"] == job_id] == []
    assert "JOB_REQUEUE_KICKED" not in event_types(store, job_id)


def test_all_routes_busy_two_hours_then_a_route_frees_and_the_job_runs(
    store, tmp_path, monkeypatch
):
    """The real app: two hours behind a full route, then a run, zero recovery tries."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    # No periodic rescan: the lease release below is what wakes the queue, so
    # nothing in this test depends on a real-time timer.
    monkeypatch.setenv("CURATOR_DISPATCH_RESCAN_S", "0")
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    worktree = root / "repo"
    monkeypatch.chdir(tmp_path)

    clock = Clock()
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)), clock=clock)
    row = route_row(REQ, concurrency_group=BUSY_GROUP)
    seed_route(
        store,
        str(row["id"]),
        provider_id="provA",
        native_id=REQ,
        concurrency_group=BUSY_GROUP,
        free=1,
        tool_support=1,
        privacy_class="hosted",
        access_type="api",
        enabled=1,
        tombstoned=0,
        context_tokens=131072,
    )
    seed_probe_ok(store, str(row["id"]))
    # Every slot of the only fitting group is held by another job.
    assert isinstance(api.leases, LeaseManager)
    api.leases.set_capacity(BUSY_GROUP, 1)
    assert api.leases.acquire(BUSY_GROUP, "blocker") is not None

    seen: list[str] = []
    started = threading.Event()

    def runner(_curator: Any, _request: Any, job_id: str) -> None:
        seen.append(job_id)
        started.set()

    client = TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))
    resp = client.post(
        "/api/jobs",
        json={
            "title": "Waiting job",
            "worktree": str(worktree),
            "brief": "Fix the tests.",
            "privacy": "dev",
            "model": REQ,
        },
    )
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]

    # Two hours with every route busy: the job waits, and the watchdog never
    # touches it.
    time.sleep(0.3)
    assert not seen
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "queued"
    clock.advance(7200)
    for _ in range(3):
        client.app.state.watchdog_tick()
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "queued"
    types = event_types(store, job_id)
    for banned in ("JOB_NEEDS_HUMAN", "JOB_WATCHDOG", "RECOVERY_EXHAUSTED", "JOB_RECOVERED", "JOB_REQUEUE_KICKED"):
        assert banned not in types, banned
    assert not seen

    # A route frees: the waiting job starts, with zero recovery tries.
    api.leases.release_by_owner("blocker")
    assert started.wait(10), "the job never started after the route freed"
    assert seen == [job_id]
    types = event_types(store, job_id)
    for banned in ("JOB_NEEDS_HUMAN", "RECOVERY_EXHAUSTED", "JOB_RECOVERED", "JOB_WATCHDOG"):
        assert banned not in types, banned
