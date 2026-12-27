"""Tests for priority-based slot allocation and capacity wake-up."""

from __future__ import annotations

import threading
import time

import pytest

from curator.scheduler import JobDispatcher, LeaseManager
from curator.store import Store


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def test_priority_job_gets_freed_slot_before_lower_priority(store):
    """When a slot frees, the highest priority waiting job that can use it gets it."""
    leases = LeaseManager(store, clock=FakeClock())
    leases.set_capacity("account:test", 1)

    started = {"job-A": False, "job-B": False, "job-C": False}
    done = {"job-A": threading.Event(), "job-B": threading.Event(), "job-C": threading.Event()}
    order = []

    def make_job(job_id: str, priority: int):
        def run():
            started[job_id] = True
            order.append(job_id)
            done[job_id].set()
            time.sleep(0.2)  # Hold the slot briefly
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=0.01, thread_name_prefix="test")

    try:
        # Submit job-A first (priority 3) - it gets the slot and starts
        dispatcher.submit(make_job("job-A", 3), job_id="job-A", worktree="/w/A", group="account:test", groups=["account:test"])
        # Submit job-B (priority 1) and job-C (priority 3) - they wait
        dispatcher.submit(make_job("job-B", 1), job_id="job-B", worktree="/w/B", group="account:test", groups=["account:test"])
        dispatcher.submit(make_job("job-C", 3), job_id="job-C", worktree="/w/C", group="account:test", groups=["account:test"])

        # job-A should start immediately
        assert done["job-A"].wait(2)
        assert started["job-A"]
        assert not started["job-B"]
        assert not started["job-C"]

        # Wait for job-A to finish and release its slot (it sleeps 0.2s in run)
        time.sleep(0.3)

        # job-B (priority 1) should get the slot before job-C (priority 3)
        assert done["job-B"].wait(2)
        assert started["job-B"]
        assert not started["job-C"]

    finally:
        dispatcher.shutdown(wait=True)


def test_capacity_backoff_ends_immediately_on_slot_release(store):
    """A job waiting only on capacity should start immediately when a slot frees, not wait for a timer."""
    leases = LeaseManager(store, clock=FakeClock())
    leases.set_capacity("account:test", 1)

    # Take the slot
    holder = leases.acquire("account:test", "holder-job")
    assert holder is not None

    started = {"waiting-job": False}
    done = {"waiting-job": threading.Event()}

    def run():
        started["waiting-job"] = True
        done["waiting-job"].set()

    dispatcher = JobDispatcher(leases=leases, rescan_s=0.01, thread_name_prefix="test")

    try:
        # Submit a job that will wait for capacity
        dispatcher.submit(run, job_id="waiting-job", worktree="/w/wait", group="account:test", groups=["account:test"])

        # Give the rescan loop a moment to see the job is blocked
        time.sleep(0.05)
        assert not started["waiting-job"]

        # Release the slot - the waiting job should start immediately
        leases.release(holder)

        assert done["waiting-job"].wait(2)
        assert started["waiting-job"]

    finally:
        dispatcher.shutdown(wait=True)


def test_age_boosts_priority_for_starvation_prevention(store):
    """Jobs that wait longer get a priority boost to prevent starvation."""
    leases = LeaseManager(store, clock=FakeClock())
    leases.set_capacity("account:test", 1)

    holder = leases.acquire("account:test", "holder-job")
    assert holder is not None

    started = {"old-job": False, "new-job": False}
    done = {"old-job": threading.Event(), "new-job": threading.Event()}

    def make_job(job_id: str):
        def run():
            started[job_id] = True
            done[job_id].set()
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=0.01, thread_name_prefix="test")

    try:
        # Submit old-job first (priority 3)
        dispatcher.submit(make_job("old-job"), job_id="old-job", worktree="/w/old", lane=3, priority=3, group="account:test", groups=["account:test"])
        # Advance clock so old-job has been waiting
        # Note: The dispatcher uses seq for ordering, not wall-clock age
        # This test will need the age-boost feature to be implemented
        time.sleep(0.01)
        # Submit new-job with same priority
        dispatcher.submit(make_job("new-job"), job_id="new-job", worktree="/w/new", lane=3, priority=3, group="account:test", groups=["account:test"])

        # Release slot
        leases.release(holder)

        # With age boost, old-job should go first
        # Without it, new-job might go first due to seq ordering
        assert done["old-job"].wait(2)
        assert started["old-job"]

    finally:
        dispatcher.shutdown(wait=True)


def test_high_priority_waits_for_strong_route(store):
    """Lane 0-1 or priority 1-2 jobs should prefer waiting for a strong route over starting on a weak one."""
    # This test will verify the "prefer strong route" behavior
    # Need to define what "strong route" means in scheduler context
    pass


def test_release_triggers_immediate_rescan(store):
    """Releasing a lease should trigger an immediate rescan of waiting jobs."""
    leases = LeaseManager(store, clock=FakeClock())
    leases.set_capacity("account:test", 1)

    # Manually acquire a lease to simulate a running job
    holder = leases.acquire("account:test", "holder-job")
    assert holder is not None

    started = {"job-1": False, "job-2": False}
    done = {"job-1": threading.Event(), "job-2": threading.Event()}

    def make_job(job_id: str):
        def run():
            started[job_id] = True
            done[job_id].set()
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=10.0, thread_name_prefix="test")  # Slow rescan

    try:
        dispatcher.submit(make_job("job-1"), job_id="job-1", worktree="/w/1", lane=1, priority=1, group="account:test", groups=["account:test"])
        dispatcher.submit(make_job("job-2"), job_id="job-2", worktree="/w/2", lane=3, priority=3, group="account:test", groups=["account:test"])

        time.sleep(0.05)
        assert not started["job-1"]
        assert not started["job-2"]

        # Release the slot - with immediate rescan trigger, job-1 should start
        # even though rescan_s is 10 seconds
        leases.release(holder)

        assert done["job-1"].wait(2)
        assert started["job-1"]
        assert not started["job-2"]

    finally:
        dispatcher.shutdown(wait=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
