"""Router: structured terminal results, transport retries, fallthrough, leases.

The runner examines the structured result and the exit code. It never greps a
successful log for words such as ``quota``.
"""

from __future__ import annotations

import time

import pytest

from curator.policy import Constraints, select, bootstrap_scores
from curator.router import AttemptOutcome, Directive, Router, TerminalResult
from curator.scheduler import LeaseManager
from curator.store import Store

from tests.curator_fakes import (
    local_route_row,
    probe_states_for,
    route_row,
    seed_route,
)

DS = "opencode/deepseek-v4.1-flash-free"
KIMI = "nvidia/moonshotai/kimi-k3.1-pro"
FLINT = "opencode/flint-40b-free"


def ok_outcome() -> AttemptOutcome:
    return AttemptOutcome(exit_code=0, terminal=TerminalResult(ok=True))


def failed_outcome(error_class: str, exit_code: int = 1, detail: str = "") -> AttemptOutcome:
    return AttemptOutcome(exit_code=exit_code, terminal=TerminalResult(ok=False, error_class=error_class, detail=detail))


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def routes(store):
    rows = [
        route_row(DS, family="deepseek-v4.1-flash"),
        route_row(KIMI, family="kimi-k3.1-pro", concurrency_group="account:nvidia"),
        route_row(FLINT, family="flint"),
        local_route_row(),
    ]
    for row in rows:
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]),
                   native_id=str(row["native_id"]), model_id=str(row["model_id"]))
    return rows


def selection_for(store, routes, *, kind="backend_agentic", privacy="dev"):
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    return select(
        store, Constraints(kind=kind, privacy=privacy), routes, states, scores, purpose="agent_job",
        free_routes_for_certificate=[route for route in routes if route["free"]],
    )


def test_a_success_log_containing_quota_runs_once(store, routes):
    router = Router(sleep=lambda _seconds: None)
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        # Exit zero, structured ok, and a log that mentions quota: not evidence.
        return AttemptOutcome(exit_code=0, terminal=TerminalResult(ok=True), log_tail="used the quota of tools fine")

    result = router.run_job(selection_for(store, routes), attempt)
    assert result.status == "done"
    assert len(calls) == 1
    assert result.fallthroughs == []


def test_transport_errors_retry_the_same_route_up_to_three_times(store, routes):
    router = Router(sleep=lambda _seconds: None)
    delays: list[float] = []
    router.sleep = delays.append
    selection = selection_for(store, routes, kind="frontend_ui")
    first = selection.ranked[0].route["native_id"]
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        if len(calls) < 3:
            return failed_outcome("transport_error")
        return ok_outcome()

    result = router.run_job(selection, attempt)
    assert result.status == "done"
    assert calls == [first, first, first]
    assert [round(delay) for delay in delays] == [21, 42]

def test_quota_and_capacity_failures_fall_through_with_evidence(store, routes):
    router = Router(sleep=lambda _seconds: None)
    events: list[tuple[str, dict]] = []
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        if entry.native_id == DS:
            return failed_outcome("quota_exhausted", detail="usage limit reached")
        if entry.native_id == KIMI:
            return failed_outcome("capacity_limited", detail="capacity limited, retry shortly")
        return ok_outcome()

    result = router.run_job(
        selection_for(store, routes, kind="frontend_ui"), attempt, on_event=lambda kind, payload: events.append((kind, payload))
    )
    assert result.status == "done"
    assert calls[:3] == [DS, KIMI, FLINT]
    classifications = [item["classification"] for item in result.fallthroughs]
    assert classifications[:2] == ["quota_exhausted", "capacity_limited"]
    assert result.fallthroughs[0]["detail"] == "usage limit reached"
    kinds = [kind for kind, _payload in events]
    assert kinds.count("ROUTE_FALLTHROUGH") == 2


def test_a_caller_error_stops_the_job_for_correction(store, routes):
    router = Router(sleep=lambda _seconds: None)
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        return failed_outcome("caller_error", detail="the brief is invalid")

    result = router.run_job(selection_for(store, routes), attempt)
    assert result.status == "stopped"
    assert len(calls) == 1  # no provider churn after a caller error


def test_a_transport_error_after_three_retries_falls_through(store, routes):
    router = Router(sleep=lambda _seconds: None)
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        return failed_outcome("transport_error")

    result = router.run_job(selection_for(store, routes, kind="frontend_ui"), attempt)
    assert result.status == "failed"
    assert calls.count(DS) == 4  # the first try plus three transport retries
    assert len(result.fallthroughs) == len(selection_for(store, routes, kind="frontend_ui").ranked)


def test_an_inverted_exit_code_with_success_text_is_classified_once(store, routes):
    router = Router(sleep=lambda _seconds: None)
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        # Exit nonzero but the structured result is a success: one classification.
        return AttemptOutcome(exit_code=3, terminal=TerminalResult(ok=True), log_tail="all done")

    result = router.run_job(selection_for(store, routes, kind="frontend_ui"), attempt)
    assert result.status == "failed"
    assert len(calls) == len(selection_for(store, routes, kind="frontend_ui").ranked)
    assert [item["classification"] for item in result.fallthroughs] == ["ok"] * len(calls)


def test_directive_retry_then_fallthrough_for_transport_errors():
    router = Router()
    entry = type("PlanEntry", (), {"transport_retries": 0})()
    outcome = failed_outcome("transport_error")
    assert router.directive(outcome, entry) is Directive.RETRY_SAME
    entry.transport_retries = 3
    assert router.directive(outcome, entry) is Directive.FALLTHROUGH


def test_per_provider_concurrency_lease_caps_parallel_jobs(store):
    leases = LeaseManager(store, clock=lambda: 1_700_000_000.0)
    assert leases.capacity("account:nvidia") == 2
    first = leases.acquire("account:nvidia", "job_1")
    second = leases.acquire("account:nvidia", "job_2")
    assert first is not None and second is not None
    assert leases.acquire("account:nvidia", "job_3") is None  # the cap is a hard limit
    leases.release(first)
    third = leases.acquire("account:nvidia", "job_3")
    assert third is not None
    # One owner never holds two slots of the same group.
    assert leases.acquire("account:nvidia", "job_2") is not None
    assert len(leases.holders("account:nvidia")) == 2


def test_a_fencing_token_rejects_an_older_attempt(store):
    leases = LeaseManager(store)
    lease = leases.acquire("account:nvidia", "job_1")
    assert lease is not None and leases.heartbeat(lease)
    stale = type("Lease", (), {"resource_id": lease.resource_id, "owner_id": "job_1",
                               "fencing_token": "fence_old", "expires_at": lease.expires_at,
                               "heartbeat_at": lease.heartbeat_at})()
    assert not leases.heartbeat(stale)
    leases.release(lease)


def test_a_429_lowers_a_cap_immediately_and_recovery_is_slow(store):
    leases = LeaseManager(store)
    assert leases.capacity("account:nvidia") == 2
    assert leases.lower_capacity("account:nvidia") == 1
    assert leases.capacity("account:nvidia") == 1
    assert leases.raise_capacity("account:nvidia") == 2


def test_an_expired_lease_slot_can_be_reclaimed(store):
    clock = type("Clock", (), {"now": 1000.0})()
    leases = LeaseManager(store, clock=lambda: clock.now)
    lease = leases.acquire("account:openrouter", "job_1", ttl_s=10)
    assert lease is not None
    assert leases.acquire("account:openrouter", "job_2") is None
    clock.now += 20
    assert leases.acquire("account:openrouter", "job_2") is not None


def test_worktree_lease_allows_one_job_per_worktree(store, tmp_path):
    leases = LeaseManager(store)
    worktree = str(tmp_path / "wt")
    assert leases.acquire_worktree(worktree, "job_1") is not None
    assert leases.acquire_worktree(worktree, "job_2") is None
    assert leases.acquire_worktree(str(tmp_path / "other"), "job_2") is not None
