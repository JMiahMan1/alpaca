"""Scheduler: lanes, caps, focus mode, exact job-identity gating."""

from __future__ import annotations

import threading
import time

import pytest

from curator.scheduler import (
    DEFAULT_CAP,
    LANE_NAMES,
    PROVIDER_CAPS,
    RECHECK_S,
    JobDispatcher,
    JobView,
    LaneScheduler,
    LeaseManager,
    gate_key,
    gate_open,
    job_from_row,
    load_jobs,
)
from curator.store import Store
from tests.curator_fakes import route_row


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def job(job_id: str, worktree: str, lane: int = 3, priority: int = 3, state: str = "queued",
        generation: int = 1, kind: str = "backend_agentic") -> JobView:
    return JobView(id=job_id, worktree=worktree, branch=job_id, branch_generation=generation,
                   lane=lane, priority=priority, kind=kind, state=state)


def test_lanes_are_ordered_by_priority_and_run_one_job_at_a_time():
    scheduler = LaneScheduler()
    harness = job("fix-raven", "/w/raven", lane=1, state="running")
    ui = job("feat-ui", "/w/ui", lane=3, state="queued")
    docs = job("docs", "/w/docs", lane=4, state="queued")
    second_lane_one = job("fix-raven-2", "/w/raven2", lane=1, state="queued")
    assert scheduler.lane_busy(1, [harness, ui])
    ok, reason = scheduler.can_start(second_lane_one, [harness, ui])
    assert not ok and "busy" in reason
    ok, _ = scheduler.can_start(ui, [harness])
    assert ok
    assert [item.id for item in scheduler.ready_jobs([docs, ui, second_lane_one])] == ["fix-raven-2", "feat-ui", "docs"]
    assert scheduler.lane_name(1) == "harness_fix"
    assert set(LANE_NAMES.values()) == {"harness_fix", "ci_test_repair", "ui_feature", "docs_research"}


def test_exact_job_identity_gating_ignores_a_round_two_job():
    round_one = job("fix-x", "/w/1", lane=2)
    round_two = job("fix-x-round-2", "/w/1", lane=2, generation=2)
    assert gate_key(round_one) == ("fix-x", "/w/1", 1)
    assert gate_key(round_two) != gate_key(round_one)
    assert not gate_open(gate_key(round_one), [round_one])
    assert gate_open(gate_key(round_one), [round_two])


def test_one_job_per_worktree_is_a_hard_limit():
    scheduler = LaneScheduler()
    running = job("fix-x", "/w/1", lane=3, state="running")
    queued_same = job("fix-y", "/w/1", lane=4)
    queued_other = job("fix-z", "/w/2", lane=4)
    ok, reason = scheduler.can_start(queued_same, [running])
    assert not ok and "one job per worktree" in reason
    assert scheduler.can_start(queued_other, [running])[0]


def test_the_first_answering_candidate_starts_the_job():
    scheduler = LaneScheduler()
    candidates = [
        route_row("nvidia/moonshotai/kimi-k3.1-pro", concurrency_group="account:nvidia"),
        route_row("opencode/deepseek-v4.1-flash-free"),
    ]
    health = {
        str(candidates[0]["id"]): {"tool_state": "quota_exhausted"},
        str(candidates[1]["id"]): {"tool_state": "ok"},
    }
    picked = scheduler.pick_first_answering(job("fix-x", "/w/1"), candidates, health)
    assert picked["native_id"] == "opencode/deepseek-v4.1-flash-free"
    # Nothing waits on one model's limit: the whole list rechecks every 3 minutes.
    assert scheduler.recheck_due(None) and scheduler.recheck_s == RECHECK_S
    clock = 1000.0
    assert not scheduler.recheck_due(clock - 60, clock)
    assert scheduler.recheck_due(clock - RECHECK_S, clock)


def test_focus_mode_pauses_lower_lanes_when_strong_routes_are_scarce():
    scheduler = LaneScheduler()
    queued = [
        job("fix-raven", "/w/1", lane=1),
        job("ci-fix", "/w/2", lane=2),
        job("docs", "/w/3", lane=4),
    ]
    paused = scheduler.focus_pauses(queued, strong_routes=2)
    assert paused == ["docs"]
    assert scheduler.focus_mode_active(3, 2)
    assert not scheduler.focus_mode_active(2, 3)
    assert scheduler.focus_pauses(queued, strong_routes=4) == []


def test_provider_caps_are_measured_defaults(store):
    leases = LeaseManager(store)
    assert leases.capacity("account:nvidia") == PROVIDER_CAPS["nvidia"] == 2
    assert leases.capacity("account:opencode") == 2
    assert leases.capacity("account:openrouter") == 1
    assert leases.capacity("account:google") == 1
    assert leases.capacity("account:somewhere-new") == DEFAULT_CAP
    assert leases.capacity("local:single-gpu") == 1


def test_an_unparseable_expiry_is_an_expired_lease(store):
    # A corrupted expiry must not hold a slot forever: unparseable means gone.
    leases = LeaseManager(store, clock=lambda: 1_700_000_000.0)
    store.execute(
        "INSERT INTO leases (resource_id, owner_id, fencing_token, expires_at, heartbeat_at)"
        " VALUES ('slot:account:openrouter:1', 'job_gone', 'fence_x', 'not-a-time', 't')"
    )
    assert leases.live_leases("account:openrouter") == []
    lease = leases.acquire("account:openrouter", "job_new")
    assert lease is not None  # the corrupt row holds no slot


def test_a_stale_fencing_token_cannot_release_a_reclaimed_slot(store):
    leases = LeaseManager(store, clock=lambda: 1_700_000_000.0)
    first = leases.acquire("account:openrouter", "job_1")
    assert first is not None
    # The slot is reclaimed by someone else (expired, then re-acquired).
    store.execute("DELETE FROM leases WHERE resource_id=?", (first.resource_id,))
    second = leases.acquire("account:openrouter", "job_2")
    assert second is not None and second.fencing_token != first.fencing_token
    # The old owner releases late: it must not delete the new holder's lease.
    leases.release(first)
    assert leases.holders("account:openrouter") == ["job_2"]
    # The current holder releases its own lease with its own token.
    leases.release(second)
    assert leases.holders("account:openrouter") == []


def test_dispatcher_max_active_caps_parallel_jobs_even_on_free_groups(store):
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 3)
    release = threading.Event()
    started = [threading.Event() for _ in range(3)]
    dispatcher = JobDispatcher(leases=leases, rescan_s=0, max_active=2)
    try:
        for index in range(3):
            def run(i=index):
                started[i].set()
                release.wait(5)

            dispatcher.submit(
                run,
                job_id=f"job-{index}",
                worktree=f"/w/{index}",
                group="account:provA",
                groups=["account:provA"],
            )
        assert started[0].wait(5) and started[1].wait(5)
        time.sleep(0.1)
        assert not started[2].is_set(), "third job must wait for the global active-job cap"
        assert dispatcher.active_count() == 2 and dispatcher.pending_count() == 1
        release.set()
        assert started[2].wait(5)
    finally:
        release.set()
        dispatcher.shutdown(wait=True)


def test_local_job_waits_for_local_lease_held_by_online_fallback(store):
    leases = LeaseManager(store)
    leases.set_capacity("local:single-gpu", 1)
    holder = leases.acquire("local:single-gpu", "online-fallback-job")
    assert holder is not None
    started = threading.Event()
    dispatcher = JobDispatcher(leases=leases, local_cap=1, rescan_s=0.02)
    try:
        dispatcher.submit(
            started.set,
            job_id="local-job",
            worktree="/w/local",
            is_local=True,
            group="local:single-gpu",
            groups=["local:single-gpu"],
        )
        time.sleep(0.15)
        assert not started.is_set(), "local job must wait while an online job holds the local lease"
        leases.release(holder)
        assert started.wait(5)
    finally:
        dispatcher.shutdown(wait=True)


def test_jobs_load_as_scheduler_views(store):
    store.execute(
        "INSERT INTO jobs (id, worktree, branch, branch_generation, lane, priority, kind, state, created_at, updated_at)"
        " VALUES ('job_1', '/w/1', 'job_1', 1, 2, 2, 'tests_ci', 'queued', 't', 't')"
    )
    views = load_jobs(store)
    assert views[0].lane == 2 and views[0].kind == "tests_ci"
    row = {"id": "job_2", "worktree": "/w/2", "branch": "b", "branch_generation": 3, "lane": 1,
           "priority": 1, "kind": "frontend_ui", "state": "running"}
    assert job_from_row(row).branch_generation == 3
