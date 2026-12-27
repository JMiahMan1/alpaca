"""Scheduler: lanes, caps, focus mode, exact job-identity gating."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from curator.scheduler import (
    DEFAULT_CAP,
    LANE_NAMES,
    PROVIDER_CAPS,
    RECHECK_S,
    WAIT_NOTE_STALE_S,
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


class FakeClock:
    """Injectable wall clock: tests move time forward deterministically.

    Passed as ``clock`` to LeaseManager and as ``now_fn`` to JobDispatcher so
    ageing, lease expiry, and note staleness are exact, with no sleeping.
    """

    def __init__(self, start: float = 1_700_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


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


def test_urgent_waiter_wins_against_running_job(store):
    """The incident scenario: a running job that changes models must not take
    the freed slot while a more urgent job waits for it.

    Lower lane / lower priority number = more urgent. The running job (lane 4,
    priority 5) holds the only slot; the urgent job (lane 1, priority 1) has a
    waiting note. When the slot frees, the running job's next attempt is
    refused and the urgent waiter is promoted.
    """
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:testgroup", 1)
    # The running job holds the only slot of the group.
    holder = leases.acquire("account:testgroup", "running-job")
    assert holder is not None
    # The urgent job waits for a slot of this group: its note is recorded.
    assert leases.note_wait("urgent-job", "account:testgroup", 1, 1)
    # While the running job holds the slot, even the urgent waiter is not
    # granted: a slot a job already holds is never taken away.
    assert leases.acquire("account:testgroup", "urgent-job",
                          requester_lane=1, requester_priority=1) is None
    # The running job ends its attempt and changes models: it releases...
    assert leases.release(holder)
    # ...then asks for a slot for its next attempt. A less urgent requester
    # is refused while the more urgent waiter waits, and the refusal takes
    # nothing: the slot stays free.
    assert leases.acquire("account:testgroup", "running-job",
                          requester_lane=4, requester_priority=5) is None
    assert leases.holders("account:testgroup") == []
    # The urgent waiter wins the freed slot; its note is cleared (promotion).
    clock.advance(1.0)
    lease = leases.acquire("account:testgroup", "urgent-job",
                           requester_lane=1, requester_priority=1)
    assert lease is not None
    assert leases.holders("account:testgroup") == ["urgent-job"]
    note = store.fetchone(
        "SELECT expired FROM waiting_notes WHERE job_id='urgent-job' AND group_id='account:testgroup'")
    assert note is not None and note["expired"] == 1


def test_different_groups_do_not_affect_each_other(store):
    """A waiting note protects only its own group; other groups stay open."""
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:groupA", 1)
    leases.set_capacity("account:groupB", 1)
    holder_a = leases.acquire("account:groupA", "job-a", requester_lane=4, requester_priority=5)
    holder_b = leases.acquire("account:groupB", "job-b", requester_lane=4, requester_priority=5)
    assert holder_a is not None and holder_b is not None
    assert leases.holders("account:groupA") == ["job-a"]
    assert leases.holders("account:groupB") == ["job-b"]
    # An urgent job waits for a slot of group A only.
    assert leases.note_wait("urgent-job", "account:groupA", 1, 1)
    # Both attempts end and the slots free.
    assert leases.release(holder_a)
    assert leases.release(holder_b)
    # The less urgent group-A holder is refused its next attempt: the urgent
    # waiter for group A comes first, and the refusal takes no slot.
    assert leases.acquire("account:groupA", "job-a", requester_lane=4, requester_priority=5) is None
    assert leases.holders("account:groupA") == []
    # Group B has no urgent waiter: the less urgent job is granted there.
    lease_b = leases.acquire("account:groupB", "job-b", requester_lane=4, requester_priority=5)
    assert lease_b is not None
    assert leases.holders("account:groupB") == ["job-b"]
    # The urgent waiter takes group A's freed slot; its note is cleared.
    lease_a = leases.acquire("account:groupA", "urgent-job", requester_lane=1, requester_priority=1)
    assert lease_a is not None
    assert leases.holders("account:groupA") == ["urgent-job"]
    note = store.fetchone(
        "SELECT expired FROM waiting_notes WHERE job_id='urgent-job' AND group_id='account:groupA'")
    assert note is not None and note["expired"] == 1


def test_ageing_priority_boost(store):
    """Ageing raises a waiting job above fresh, less urgent arrivals.

    Effective priority is priority - age/AGE_BOOST_S (lower = more urgent).
    The test compares the effective priorities of two queued entries
    directly, then shows the order flip with an injected fake clock: a job
    that has waited one boost period sorts before a fresh arrival one
    priority level worse than its own.
    """
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:agegroup", 1)
    # An external holder keeps the group full so both jobs stay queued.
    holder = leases.acquire("account:agegroup", "external-holder")
    assert holder is not None
    dispatcher = JobDispatcher(leases=leases, rescan_s=0, now_fn=clock)
    try:
        old = dispatcher.submit(lambda: None, job_id="old-waiter", lane=3, priority=5,
                                worktree="/w/old", group="account:agegroup",
                                groups=["account:agegroup"], created_at=clock.now)
        fresh = dispatcher.submit(lambda: None, job_id="fresh-better", lane=3, priority=4,
                                  worktree="/w/new", group="account:agegroup",
                                  groups=["account:agegroup"], created_at=clock.now)
        assert old is not None and fresh is not None
        # At submission the better priority number sorts first, and the
        # effective priorities are the raw ones (no age yet).
        assert dispatcher.queued_ids() == ["fresh-better", "old-waiter"]
        eff_old_now = dispatcher._effective_priority(old, clock.now)
        eff_fresh_now = dispatcher._effective_priority(fresh, clock.now)
        assert eff_old_now == 5.0 and eff_fresh_now == 4.0
        assert eff_old_now > eff_fresh_now
        # One boost period later the old waiter's effective priority has
        # improved by one level...
        clock.advance(JobDispatcher.AGE_BOOST_S + 1.0)
        eff_old_later = dispatcher._effective_priority(old, clock.now)
        assert eff_old_later < eff_old_now
        assert eff_old_later == pytest.approx(
            5.0 - (JobDispatcher.AGE_BOOST_S + 1.0) / JobDispatcher.AGE_BOOST_S)
        # ...so it now sorts before a fresh arrival one level better than it:
        # ageing lets the old waiter leapfrog fresh arrivals.
        arrival = dispatcher.submit(lambda: None, job_id="fresh-arrival", lane=3, priority=4,
                                    worktree="/w/arrive", group="account:agegroup",
                                    groups=["account:agegroup"], created_at=clock.now)
        assert arrival is not None
        eff_arrival = dispatcher._effective_priority(arrival, clock.now)
        assert eff_arrival == 4.0
        assert eff_old_later < eff_arrival
        assert dispatcher.queued_ids() == ["fresh-better", "old-waiter", "fresh-arrival"]
    finally:
        dispatcher.shutdown(wait=True)


def test_waiting_note_expires_when_the_job_ends(store):
    """A note stops protecting the slot when the job it belongs to ends.

    Expiring the job's notes is what the supervisor does on every terminal
    state (done, failed, cancelled, ...), so the slot no longer waits for a
    job that will never come.
    """
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:endgroup", 1)
    # The urgent job waits for the free slot; its note protects it.
    assert leases.note_wait("waiting-job", "account:endgroup", 1, 1)
    # A less urgent job is refused while the note stands.
    assert leases.acquire("account:endgroup", "low-job",
                          requester_lane=4, requester_priority=5) is None
    # The waiting job ends: its notes are expired.
    assert leases.expire_job_notes("waiting-job") == 1
    # Now the less urgent job gets the slot.
    lease = leases.acquire("account:endgroup", "low-job",
                           requester_lane=4, requester_priority=5)
    assert lease is not None
    assert leases.holders("account:endgroup") == ["low-job"]
    # Expiring again is a no-op.
    assert leases.expire_job_notes("waiting-job") == 0


def test_waiting_note_expires_when_the_job_is_cancelled(store):
    """Cancelling a queued job expires its waiting note: it will never run."""
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:capgroup", 1)
    holder = leases.acquire("account:capgroup", "external-holder")
    assert holder is not None
    dispatcher = JobDispatcher(leases=leases, rescan_s=0, now_fn=clock)
    try:
        # The job is blocked by capacity: the rescan notes its wait.
        dispatcher.submit(lambda: None, job_id="doomed-job", lane=2, priority=2,
                          worktree="/w/doomed", group="account:capgroup",
                          groups=["account:capgroup"], created_at=clock.now)
        assert dispatcher.pending_count() == 1
        note = store.fetchone(
            "SELECT expired FROM waiting_notes WHERE job_id='doomed-job'"
            " AND group_id='account:capgroup'")
        assert note is not None and note["expired"] == 0
        # Free the slot without the release callback: the dispatcher would
        # otherwise start the queued job and conflate the two paths.
        store.execute("DELETE FROM leases WHERE owner_id='external-holder'")
        # While the note stands it protects the now-free slot.
        assert leases.acquire("account:capgroup", "low-job",
                              requester_lane=4, requester_priority=5) is None
        # Cancelling the queued job expires its note.
        assert dispatcher.cancel("doomed-job")
        note = store.fetchone("SELECT expired FROM waiting_notes WHERE job_id='doomed-job'")
        assert note is not None and note["expired"] == 1
        # The group is no longer protected: the less urgent job takes it.
        lease = leases.acquire("account:capgroup", "low-job",
                               requester_lane=4, requester_priority=5)
        assert lease is not None
        assert leases.holders("account:capgroup") == ["low-job"]
    finally:
        dispatcher.shutdown(wait=True)


def test_waiting_note_expires_after_two_minutes_without_renewal(store):
    """A note not renewed for WAIT_NOTE_STALE_S (2 min) stops protecting."""
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:stalegroup", 1)
    assert leases.note_wait("waiting-job", "account:stalegroup", 1, 1)
    # Just under the stale horizon the note still protects the free slot.
    clock.advance(WAIT_NOTE_STALE_S - 1.0)
    assert leases.acquire("account:stalegroup", "low-job",
                          requester_lane=4, requester_priority=5) is None
    # Past the horizon the note is stale: expired in the transaction, no
    # longer protecting, and the less urgent job is granted.
    clock.advance(2.0)
    lease = leases.acquire("account:stalegroup", "low-job",
                           requester_lane=4, requester_priority=5)
    assert lease is not None
    note = store.fetchone(
        "SELECT expired FROM waiting_notes WHERE job_id='waiting-job'"
        " AND group_id='account:stalegroup'")
    assert note is not None and note["expired"] == 1
    # A renewed note keeps protecting past the original horizon.
    assert leases.release(lease)
    clock.advance(1000.0)
    assert leases.note_wait("waiting-job", "account:stalegroup", 1, 1)
    clock.advance(100.0)
    assert leases.note_wait("waiting-job", "account:stalegroup", 1, 1)  # renewal
    clock.advance(WAIT_NOTE_STALE_S - 1.0)  # 119s after the renewal
    assert leases.acquire("account:stalegroup", "low2-job",
                          requester_lane=4, requester_priority=5) is None
    clock.advance(2.0)  # 121s after the renewal: stale again
    lease2 = leases.acquire("account:stalegroup", "low2-job",
                            requester_lane=4, requester_priority=5)
    assert lease2 is not None


def test_wait_survives_requeue_and_keeps_queue_position(store):
    """A requeued job keeps its first-waited time and its place in line.

    The note records when the job first waited and renewal preserves it; the
    dispatcher entry keeps the job's original created_at, so the requeued job
    starts before a fresh arrival instead of at the back of the queue.
    """
    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:requeuegroup", 1)
    holder = leases.acquire("account:requeuegroup", "external-holder")
    assert holder is not None
    dispatcher = JobDispatcher(leases=leases, rescan_s=0, now_fn=clock)
    j1_done = threading.Event()
    j1_leases: list = []
    try:
        # j1 waited before this requeue; the note records when it first waited.
        first_wait = clock.now - 900.0
        assert leases.note_wait("j1", "account:requeuegroup", 1, 1, now_epoch=first_wait)
        waited_before = store.fetchone(
            "SELECT waited_at FROM waiting_notes WHERE job_id='j1'")["waited_at"]

        def run_j1():
            # Hold the group so j2 cannot start on the same rescan pass.
            j1_leases.append(leases.acquire("account:requeuegroup", "j1"))
            j1_done.set()

        # j2 is submitted FIRST: if the requeue lost j1's age, j2 would win.
        dispatcher.submit(lambda: None, job_id="j2", lane=1, priority=1,
                          worktree="/w/j2", group="account:requeuegroup",
                          groups=["account:requeuegroup"], created_at=clock.now)
        # j1 is requeued with its original created_at.
        dispatcher.submit(run_j1, job_id="j1", lane=1, priority=1,
                          worktree="/w/j1", group="account:requeuegroup",
                          groups=["account:requeuegroup"], created_at=clock.now - 1000.0)
        # j1 keeps its place: its older age wins over j2's fresh submission.
        assert dispatcher.queued_ids() == ["j1", "j2"]
        # The wait survived the requeue: the note still holds the first-waited
        # time (the rescan renewed it without resetting waited_at).
        waited_after = store.fetchone(
            "SELECT waited_at, expired FROM waiting_notes WHERE job_id='j1'")
        assert waited_after["waited_at"] == waited_before
        assert waited_after["expired"] == 0
        # The holder's lease is released: j1 (the older wait) starts first and
        # its note is expired on start; j2 stays queued.
        assert leases.release(holder)
        assert j1_done.wait(5), "the older wait must start first"
        assert j1_leases and j1_leases[0] is not None, "j1 must take the freed slot"
        assert dispatcher.queued_ids() == ["j2"]
        note = store.fetchone("SELECT expired FROM waiting_notes WHERE job_id='j1'")
        assert note is not None and note["expired"] == 1
    finally:
        dispatcher.shutdown(wait=True)


def test_two_processes_concurrent_access(store, tmp_path):
    """Two OS processes racing for the last free slot: exactly one wins.

    The read of the live slots and the write of the new lease happen in one
    BEGIN IMMEDIATE transaction, so two processes cannot both take the last
    free slot of a group. Each round: the parent holds one slot of a
    capacity-2 group, then two child processes race for the free one.
    """
    repo_root = Path(__file__).resolve().parents[1]
    child = tmp_path / "race_child.py"
    child.write_text(
        "import sys\n"
        "from curator.scheduler import LeaseManager\n"
        "from curator.store import Store\n"
        "\n"
        "store = Store(sys.argv[1])\n"
        "lease = LeaseManager(store).acquire(sys.argv[2], sys.argv[3])\n"
        "outcome = 'WIN' if lease is not None else 'LOSE'\n"
        "print(sys.argv[3] + ':' + outcome)\n"
        "store.close()\n"
    )
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    group = "account:racegroup"
    for round_no in range(3):
        # One slot of the group is already taken; exactly one slot is free.
        store.execute("DELETE FROM leases WHERE resource_id LIKE 'slot:account:racegroup:%'")
        leases = LeaseManager(store)
        leases.set_capacity(group, 2)
        held = leases.acquire(group, "parent-holder")
        assert held is not None
        procs = [
            subprocess.Popen(
                [sys.executable, str(child), str(store.path), group, owner],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            for owner in ("proc-a", "proc-b")
        ]
        outcomes = []
        for proc in procs:
            out, err = proc.communicate(timeout=60)
            assert proc.returncode == 0, f"race child failed: {err}"
            outcomes.append(out.strip())
        winners = [o for o in outcomes if o.endswith(":WIN")]
        losers = [o for o in outcomes if o.endswith(":LOSE")]
        assert len(winners) == 1, f"round {round_no}: expected exactly one winner, got {outcomes}"
        assert len(losers) == 1, f"round {round_no}: expected exactly one loser, got {outcomes}"
        assert sorted(leases.holders(group)) == sorted(["parent-holder", winners[0].split(":")[0]])


def test_the_most_urgent_lane_and_priority_survive_being_saved():
    """0 is the most urgent; read back with ``or 4`` it became the least urgent."""
    from curator.scheduler import job_from_row

    job = job_from_row({"id": "j", "lane": 0, "priority": 0})
    assert (job.lane, job.priority) == (0, 0)
    job = job_from_row({"id": "j", "lane": None, "priority": None})
    assert (job.lane, job.priority) == (4, 3)
