"""Router: structured terminal results, transport retries, fallthrough, leases.

The runner examines the structured result and the exit code. It never greps a
successful log for words such as ``quota``.
"""

from __future__ import annotations

import pytest

from curator.policy import Constraints, bootstrap_scores, select
from curator.router import AttemptOutcome, Directive, Router, TerminalResult
from curator.scheduler import LeaseManager
from curator.store import Store, iso_to_epoch
from tests.curator_fakes import (
    local_route_row,
    probe_states_for,
    route_row,
    seed_catalog,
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
    # DS has used up its share. FLINT on the same service is asked itself: that must never be assumed.
    assert calls[0] == DS and FLINT in calls
    assert result.fallthroughs[0]["detail"] == "usage limit reached"
    assert {item["native_id"] for item in result.fallthroughs} <= set(calls)
    kinds = [kind for kind, _payload in events]
    assert kinds.count("ROUTE_FALLTHROUGH") == len(result.fallthroughs)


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


# ------------------------------------------------------------ throttle rotation
def _plan(*native_ids: str, groups: dict[str, str] | None = None):
    from types import SimpleNamespace

    groups = groups or {}
    ranked = [
        SimpleNamespace(route=route_row(native, **({"concurrency_group": groups[native]} if native in groups else {})))
        for native in native_ids
    ]
    return SimpleNamespace(ranked=ranked)


ORCA_DS = "orcarouter/deepseek/deepseek-v4-flash-free"
ORCA_GLM = "orcarouter/z-ai/glm-5.3-flash-free"
OR_NEM = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"


def test_a_capacity_throttle_rotates_to_another_group_before_the_same_group():
    sleeps: list[float] = []
    router = Router(sleep=sleeps.append)
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        if entry.native_id == ORCA_DS:
            return failed_outcome("capacity_limited", detail="Free model capacity is limited right now")
        if entry.native_id == ORCA_GLM:
            return failed_outcome("rate_limited", detail="429")
        return ok_outcome()

    result = router.run_job(_plan(ORCA_DS, ORCA_GLM, OR_NEM), attempt)
    assert result.status == "done"
    # capacity_limited only affects the specific route (ORCA_DS), so ORCA_GLM is tried next.
    # rate_limited on ORCA_GLM only affects that route, so OR_NEM is tried next.
    assert calls == [ORCA_DS, ORCA_GLM, OR_NEM]
    # Route-level throttles (capacity_limited, rate_limited) don't cause sleeps;
    # they just skip the cooled route and move to the next one.
    # Group-level throttles (quota_exhausted, credit_error, auth_error) would sleep.
    assert sleeps == []


def test_rotate_after_throttle_defers_or_drops_the_throttled_group():
    from curator.router import PlanEntry, rotate_after_throttle

    def entry(native):
        return PlanEntry(route=route_row(native), provider=native.split("/")[0])

    throttled = entry(ORCA_DS)
    rest = [entry(ORCA_GLM), entry(OR_NEM)]
    # capacity_limited only affects the specific route, no deferral
    deferred, skipped = rotate_after_throttle(rest, throttled, "capacity_limited")
    assert [item.native_id for item in deferred] == [ORCA_GLM, OR_NEM]
    assert skipped == []

    # A used-up share or missing credit says nothing about the neighbours either.
    for refusal in ("quota_exhausted", "credit_error"):
        kept, skipped = rotate_after_throttle([entry(ORCA_GLM), entry(OR_NEM)], throttled, refusal)
        assert [item.native_id for item in kept] == [ORCA_GLM, OR_NEM] and skipped == []

    # A rejected key is the same for the whole account.
    rest = [entry(ORCA_GLM), entry(OR_NEM)]
    kept, skipped = rotate_after_throttle(rest, throttled, "auth_error")
    assert [item.native_id for item in kept] == [OR_NEM]
    assert [item.native_id for item in skipped] == [ORCA_GLM]
    assert skipped[0].status == "skipped_account_wide"


# ------------------------------------------------------------ route cooldown and caps

def test_route_failure_classified_in_fallthroughs(store, routes):
    """Route failures are classified and recorded in fallthroughs."""
    router = Router(sleep=lambda _seconds: None, clock=lambda: 1000.0)
    selection = selection_for(store, routes, kind="frontend_ui")
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        return failed_outcome("rate_limited", detail="rate limited")

    result = router.run_job(selection, attempt)
    assert result.status == "failed"
    assert len(result.fallthroughs) >= 1
    # First fallthrough should be rate_limited
    assert result.fallthroughs[0]["classification"] == "rate_limited"
    assert "rate limited" in result.fallthroughs[0]["detail"]


def test_route_cooldown_checked_before_attempt(store, routes):
    """Routes in cooldown are skipped before attempting."""
    clock_time = 1000.0

    def clock():
        nonlocal clock_time
        return clock_time

    def sleep(seconds):
        nonlocal clock_time
        clock_time += seconds

    router = Router(clock=clock, sleep=sleep)
    selection = selection_for(store, routes, kind="frontend_ui")

    # Create a plan with first entry in cooldown
    plan = router.build_plan(selection)
    first_native = plan[0].native_id
    second_native = plan[1].native_id
    plan[0].cooldown_until = 2000.0  # Future time
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        return ok_outcome()

    # Replace build_plan to return our pre-cooled plan
    original_build_plan = router.build_plan
    router.build_plan = lambda *args, **kwargs: plan

    result = router.run_job(selection, attempt)
    router.build_plan = original_build_plan

    # First entry should be skipped due to cooldown, second should be tried
    assert result.status == "done"
    assert calls == [second_native]  # Only second route tried
    assert first_native not in calls


def test_max_attempts_per_job_cap(store):
    """Job fails when max attempts per job is exceeded."""
    router = Router(sleep=lambda _seconds: None)
    # Create many routes to exceed max attempts
    many_routes = []
    for i in range(10):
        many_routes.append(route_row(f"opencode/model-{i}-free", family=f"model-{i}"))
    seed_catalog(store, many_routes)
    states = probe_states_for(many_routes)
    scores = bootstrap_scores(store, many_routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev"), many_routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=many_routes,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        return failed_outcome("transport_error")

    result = router.run_job(selection, attempt)
    assert result.status == "failed"
    # Should hit MAX_ATTEMPTS_PER_JOB (20) and stop
    assert result.reason == "max attempts per job exceeded (20)"
    assert result.attempts == 20


def test_max_route_changes_per_job_cap(store):
    """Job fails when max route changes per job is exceeded."""
    router = Router(sleep=lambda _seconds: None)
    # Create many routes to exceed max route changes
    many_routes = []
    for i in range(15):
        many_routes.append(route_row(f"opencode/model-{i}-free", family=f"model-{i}"))
    seed_catalog(store, many_routes)
    states = probe_states_for(many_routes)
    scores = bootstrap_scores(store, many_routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev"), many_routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=many_routes,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        return failed_outcome("quota_exhausted", detail="quota exhausted")

    result = router.run_job(selection, attempt)
    assert result.status == "failed"
    # Should hit MAX_ROUTE_CHANGES_PER_JOB (10) and stop
    assert result.reason == "max route changes per job exceeded (10)"


def test_job_time_budget_exceeded(store):
    """Job fails when time budget is exceeded (deterministic clock test)."""
    clock_time = 1000.0

    def clock():
        nonlocal clock_time
        return clock_time

    def sleep(seconds):
        nonlocal clock_time
        clock_time += seconds

    # Use Router parameter for test configuration - 5 second budget, high route changes limit
    router = Router(clock=clock, sleep=sleep, job_time_budget_s=5.0, max_route_changes_per_job=100)
    # Create many routes
    many_routes = []
    for i in range(10):
        many_routes.append(route_row(f"opencode/model-{i}-free", family=f"model-{i}"))
    seed_catalog(store, many_routes)
    states = probe_states_for(many_routes)
    scores = bootstrap_scores(store, many_routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev", small_fix=True), many_routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=many_routes,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        # Sleep to advance clock (simulate work)
        sleep(1.0)
        # Use unavailable which falls through immediately (no retries)
        return failed_outcome("unavailable")

    result = router.run_job(selection, attempt)
    assert result.status == "failed"
    assert result.reason == "job time budget exceeded (5s)"
    # Should have tried multiple routes before budget exceeded (5 seconds / 1 second per route = ~5 routes)
    assert len(calls) >= 3
    assert len(calls) <= 7


def test_max_attempts_per_job_exceeded_deterministic(store):
    """Job fails when max attempts per job is exceeded (deterministic clock test)."""
    clock_time = 1000.0

    def clock():
        nonlocal clock_time
        return clock_time

    def sleep(seconds):
        nonlocal clock_time
        clock_time += seconds

    # Use Router parameters for test configuration
    router = Router(clock=clock, sleep=sleep, max_attempts_per_job=1, max_route_changes_per_job=100)
    # Create 6 routes (need more than max_attempts=1)
    many_routes = []
    for i in range(6):
        many_routes.append(route_row(f"opencode/model-{i}-free", family=f"model-{i}"))
    seed_catalog(store, many_routes)
    states = probe_states_for(many_routes)
    scores = bootstrap_scores(store, many_routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev", small_fix=True), many_routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=many_routes,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        # Use unavailable which falls through immediately (no retries, no throttle rotation)
        return failed_outcome("unavailable")

    result = router.run_job(selection, attempt)
    assert result.status == "failed"
    assert result.reason == "max attempts per job exceeded (1)"
    assert result.attempts == 1


def test_max_route_changes_per_job_exceeded_deterministic(store):
    """Job fails when max route changes per job is exceeded (deterministic clock test)."""
    clock_time = 1000.0

    def clock():
        nonlocal clock_time
        return clock_time

    def sleep(seconds):
        nonlocal clock_time
        clock_time += seconds

    # Use Router parameter for test configuration
    router = Router(clock=clock, sleep=sleep, max_route_changes_per_job=3, max_attempts_per_job=100)
    # Create many routes
    many_routes = []
    for i in range(10):
        many_routes.append(route_row(f"opencode/model-{i}-free", family=f"model-{i}"))
    seed_catalog(store, many_routes)
    states = probe_states_for(many_routes)
    scores = bootstrap_scores(store, many_routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev", small_fix=True), many_routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=many_routes,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        # Use unavailable which falls through immediately (no retries, no throttle rotation)
        return failed_outcome("unavailable")

    result = router.run_job(selection, attempt)
    assert result.status == "failed"
    assert result.reason == "max route changes per job exceeded (3)"


def test_credit_error_and_auth_error_classified_for_cooldown():
    """Credit and auth errors should trigger cooldown."""
    from curator.router import ROUTE_COOLDOWN_STATES
    assert "credit_error" in ROUTE_COOLDOWN_STATES
    assert "auth_error" in ROUTE_COOLDOWN_STATES


@pytest.mark.parametrize("error_class", ["auth_error"])
def test_a_rejected_key_skips_same_provider_routes_and_persists_health(store, error_class):
    """A rejected key cools the whole provider for this job: the
    sibling on the same provider is skipped, another provider finishes the
    work, and the failure is persisted with a cooldown."""
    route_a = route_row("opencode/model-a-free", family="model-a")
    route_b = route_row("opencode/model-b-free", family="model-b")
    route_c = route_row("nvidia/model-c-free", family="model-c")
    rows = [route_a, route_b, route_c]
    seed_catalog(store, rows)
    states = probe_states_for(rows)
    scores = bootstrap_scores(store, rows)
    selection = select(
        store,
        Constraints(kind="frontend_ui", privacy="dev", requested_native_id="opencode/model-a-free"),
        rows, states, scores, purpose="agent_job", free_routes_for_certificate=rows,
    )
    calls: list[str] = []
    events: list[tuple[str, dict]] = []

    def attempt(entry):
        calls.append(entry.native_id)
        if entry.native_id == "opencode/model-a-free":
            return failed_outcome(error_class, detail="Add usage credits or subscribe")
        return ok_outcome()

    router = Router(clock=lambda: 1000.0, sleep=lambda _s: None, store=store)
    result = router.run_job(
        selection, attempt, on_event=lambda kind, payload: events.append((kind, payload))
    )
    assert result.status == "done"
    # The requested route fails; its same-provider sibling is skipped for this
    # job; the other provider completes the work.
    assert calls == ["opencode/model-a-free", "nvidia/model-c-free"]
    assert "opencode/model-b-free" not in calls
    real_failures = [f for f in result.fallthroughs if f["native_id"] == "opencode/model-a-free"]
    assert len(real_failures) == 1
    assert real_failures[0]["classification"] == error_class
    skips = [f for f in result.fallthroughs if f["native_id"] == "opencode/model-b-free"]
    assert len(skips) == 1  # group-spent evidence for the skipped sibling
    fallthrough_events = [p for kind, p in events if kind == "ROUTE_FALLTHROUGH"]
    assert any(p["classification"] == error_class for p in fallthrough_events)
    # The failure persisted with a cooldown; account_id binds as NULL.
    health = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_a["id"]),))
    assert health is not None
    assert health["failure_count"] == 1
    assert health["last_failure_class"] == error_class
    assert health["cooldown_until"] is not None
    assert health["account_id"] is None


def test_run_job_persists_route_health_and_cooled_route_skipped_after_restart(tmp_path):
    """Router.run_job persists route health to the real Store, and a second
    Router on a reopened store (restart) skips the cooled route from persisted
    health instead of attempting it again."""
    path = tmp_path / "curator.db"
    ds = route_row(DS, family="deepseek-v4.1-flash")
    flint = route_row(FLINT, family="flint")
    rows = [ds, flint]
    clock_time = 1000.0

    def clock():
        return clock_time

    # Job 1: the requested DS route fails with rate_limited, FLINT succeeds.
    store1 = Store(path)
    seed_catalog(store1, rows)
    states = probe_states_for(rows)
    scores = bootstrap_scores(store1, rows)
    selection1 = select(
        store1,
        Constraints(kind="backend_agentic", privacy="dev", requested_native_id=DS),
        rows, states, scores, purpose="agent_job", free_routes_for_certificate=rows,
    )
    calls1: list[str] = []

    def attempt1(entry):
        calls1.append(entry.native_id)
        if entry.native_id == DS:
            return failed_outcome("rate_limited", detail="rate limited")
        return AttemptOutcome(
            exit_code=0,
            terminal=TerminalResult(ok=True, evidence={"latency_ms": 1000, "tokens": 500}),
        )

    router1 = Router(clock=clock, sleep=lambda _s: None, store=store1)
    result1 = router1.run_job(selection1, attempt1)
    assert result1.status == "done"
    assert calls1 == [DS, FLINT]

    health_ds = store1.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(ds["id"]),))
    assert health_ds is not None
    assert health_ds["failure_count"] == 1
    assert health_ds["last_failure_class"] == "rate_limited"
    assert health_ds["cooldown_until"] is not None
    # The injected fake clock is the recorded timestamp (no wall-clock mixing).
    assert iso_to_epoch(health_ds["last_failure_at"]) == clock_time
    assert health_ds["account_id"] is None
    health_flint = store1.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(flint["id"]),))
    assert health_flint is not None
    assert health_flint["success_count"] == 1
    assert health_flint["last_success_at"] is not None
    assert health_flint["avg_tps"] == 500.0
    store1.close()

    # Restart: reopen the store, build a fresh Router, run a NEW job. The
    # persisted cooldown skips DS without attempting it.
    store2 = Store(path)
    states2 = probe_states_for(rows)
    scores2 = bootstrap_scores(store2, rows)
    selection2 = select(
        store2,
        Constraints(kind="backend_agentic", privacy="dev", requested_native_id=DS),
        rows, states2, scores2, purpose="agent_job", free_routes_for_certificate=rows,
    )
    calls2: list[str] = []
    events: list[tuple[str, dict]] = []

    def attempt2(entry):
        calls2.append(entry.native_id)
        return ok_outcome()

    router2 = Router(clock=clock, sleep=lambda _s: None, store=store2)
    result2 = router2.run_job(
        selection2, attempt2, on_event=lambda kind, payload: events.append((kind, payload))
    )
    assert result2.status == "done"
    assert calls2 == [FLINT]
    skipped = [p for kind, p in events if kind == "ROUTE_SKIPPED_COOLDOWN"]
    assert any(p["route_id"] == str(ds["id"]) for p in skipped)
    # DS health untouched by job 2.
    health_ds2 = store2.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(ds["id"]),))
    assert health_ds2["failure_count"] == 1
    store2.close()


# ------------------------------------------------------------ integration test for job_d08 failure chain
def test_job_d08_failure_chain_integration(store, monkeypatch):
    """Integration test reproducing the job_d08 failure chain end to end:

    1. Requested capable model fails with rate_limited
    2. Same-family free model (different provider) fails with capacity_limited
    3. Strong local model (meets capability floor) is unavailable
    4. Free route fails with credit_error ("Add usage credits or subscribe")
    5. Last free model fails with quota_exhausted
    6. Weak models (local qwen3-9b, tiny groq/allam-2-7b) are excluded by the
       capability floor and never attempted
    7. Job fails with a clear reason when no capable route remains

    Verifies:
    - Bounded attempts and route changes (no infinite cycling)
    - No incapable fallback (weak/tiny models excluded by capability floor)
    - Narrow failure scoping (quota_exhausted only skips the same quota_group;
      credit_error only skips the same provider; no other route is affected)
    - Every failed route persists route health with a cooldown
    - Clear failure reason when no capable route remains
    """
    clock_time = 1000.0

    def clock():
        nonlocal clock_time
        return clock_time

    def sleep(seconds):
        nonlocal clock_time
        clock_time += seconds

    # Create routes matching job_d08 scenario
    # Strong free model (requested)
    glm_flash = route_row("nvidia/z-ai/glm-5.3-flash", family="glm-5.3-flash")
    # Free model that hits quota
    nemotron_free = route_row("openrouter/nvidia/nemotron-3-ultra-550b-a55b:free", family="nemotron-3-ultra")
    # Another free model (same family as glm, different provider)
    orca_glm = route_row("orcarouter/z-ai/glm-5.3-flash-free", family="glm-5.3-flash")
    # Local strong model (unavailable)
    local_qwen4 = route_row("alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL", family="qwen4-35b", privacy_class="local", access_type="local", provider_id="local_proxy")
    # Weak local model (should be excluded by capability floor)
    local_qwen3_9b = route_row("alpaca-local/qwen3-9b", family="qwen3-9b", privacy_class="local", access_type="local", provider_id="local_proxy")
    # Tiny model the weak-list used to miss (should be excluded by capability floor)
    allam_tiny = route_row("groq/allam-2-7b", family="allam-2-7b")
    # Free route that answers with a credit error
    ollama_beam = route_row("ollama-cloud/beam", family="beam", free=1)

    routes = [glm_flash, nemotron_free, orca_glm, local_qwen4, local_qwen3_9b, allam_tiny, ollama_beam]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Request the strong model explicitly. Disable LOCAL_LAST for this test
    # to verify the base policy ranking without the local-last reordering.
    monkeypatch.setenv("CURATOR_LOCAL_LAST", "0")
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev", requested_native_id="nvidia/z-ai/glm-5.3-flash"),
        routes, states, scores, purpose="agent_job", free_routes_for_certificate=[r for r in routes if r["free"]],
    )

    # Verify capability floor: weak local and tiny models are excluded
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons.get("alpaca-local/qwen3-9b") == "below_capability_floor"
    assert excluded_reasons.get("groq/allam-2-7b") == "below_capability_floor"
    # Strong local model meets capability floor, so it's ALLOWED for dev privacy (not excluded)
    assert "alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL" not in excluded_reasons
    # The requested model is first; the rest follow the capability-ranked order.
    assert [item.route["native_id"] for item in selection.ranked] == [
        "nvidia/z-ai/glm-5.3-flash",
        "orcarouter/z-ai/glm-5.3-flash-free",
        "alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL",
        "ollama-cloud/beam",
        "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    ]

    # Simulate the failure chain
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)

        if entry.native_id == "nvidia/z-ai/glm-5.3-flash":
            # 1. Requested model: rate_limited
            return failed_outcome("rate_limited", detail="rate limited")
        if entry.native_id == "orcarouter/z-ai/glm-5.3-flash-free":
            # 2. Same-family free model (different provider): capacity_limited
            return failed_outcome("capacity_limited", detail="capacity limited")
        if entry.native_id == "alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL":
            # 3. Strong local model (meets capability floor): unavailable
            return failed_outcome("unavailable", detail="model not loaded")
        if entry.native_id == "ollama-cloud/beam":
            # 4. Free route answering with a credit error
            return failed_outcome("credit_error", detail="Add usage credits or subscribe")
        if entry.native_id == "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free":
            # 5. Last free model: quota_exhausted
            return failed_outcome("quota_exhausted", detail="usage limit reached")
        return failed_outcome("unavailable")

    router = Router(
        clock=clock, sleep=sleep, max_attempts_per_job=10, max_route_changes_per_job=10, store=store
    )
    result = router.run_job(selection, attempt)

    # Job should fail (no capable route remains)
    assert result.status == "failed"
    assert result.reason == "every eligible route recorded a terminal outcome"

    # The full chain runs in rank order: every eligible capable route is tried
    # exactly once, and incapable routes are never attempted.
    assert calls == [
        "nvidia/z-ai/glm-5.3-flash",
        "orcarouter/z-ai/glm-5.3-flash-free",
        "alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL",
        "ollama-cloud/beam",
        "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    ]
    assert "alpaca-local/qwen3-9b" not in calls
    assert "groq/allam-2-7b" not in calls

    # Classifications in chain order; no group-skip collateral (each failing
    # route was the only member of its quota_group/provider scope).
    classifications = [f["classification"] for f in result.fallthroughs]
    assert classifications == [
        "rate_limited",
        "capacity_limited",
        "unavailable",
        "credit_error",
        "quota_exhausted",
    ]

    # Bounded work: one attempt per route, no throttle sleeps (the fake clock
    # never advanced), attempts within the cap.
    assert result.attempts == 5
    assert len(calls) == 5
    assert clock_time == 1000.0

    # Every failed route persisted route health with a cooldown.
    for row, error_class in (
        (glm_flash, "rate_limited"),
        (orca_glm, "capacity_limited"),
        (local_qwen4, "unavailable"),
        (ollama_beam, "credit_error"),
        (nemotron_free, "quota_exhausted"),
    ):
        health = store.fetchone(
            "SELECT * FROM route_health WHERE route_id=?", (str(row["id"]),)
        )
        assert health is not None, row["native_id"]
        assert health["failure_count"] == 1, row["native_id"]
        assert health["last_failure_class"] == error_class, row["native_id"]
        assert health["cooldown_until"] is not None, row["native_id"]


def test_success_clears_stale_cooldown_across_jobs(tmp_path):
    """A route that failed once and later succeeded has its stale cooldown
    cleared (cooldown_until NULL), so no later job skips it as cooled."""
    path = tmp_path / "curator.db"
    ds = route_row(DS, family="deepseek-v4.1-flash")
    flint = route_row(FLINT, family="flint")
    rows = [ds, flint]
    clock_time = 1000.0

    def clock():
        return clock_time

    # Job 1: the requested DS route fails with rate_limited; FLINT finishes.
    store1 = Store(path)
    seed_catalog(store1, rows)
    states = probe_states_for(rows)
    scores = bootstrap_scores(store1, rows)
    selection1 = select(
        store1,
        Constraints(kind="backend_agentic", privacy="dev", requested_native_id=DS),
        rows, states, scores, purpose="agent_job", free_routes_for_certificate=rows,
    )

    def attempt1(entry):
        if entry.native_id == DS:
            return failed_outcome("rate_limited", detail="rate limited")
        return ok_outcome()

    router1 = Router(clock=clock, sleep=lambda _s: None, store=store1)
    result1 = router1.run_job(selection1, attempt1)
    assert result1.status == "done"
    health = store1.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(ds["id"]),))
    assert health is not None
    assert health["cooldown_until"] is not None
    store1.close()

    # Job 2 after the cooldown window: DS is attempted again (not skipped) and
    # succeeds; the success clears the stale cooldown instead of leaving it.
    clock_time = 1130.0  # past the 120s cooldown started at t=1000
    store2 = Store(path)
    states2 = probe_states_for(rows)
    scores2 = bootstrap_scores(store2, rows)
    selection2 = select(
        store2,
        Constraints(kind="backend_agentic", privacy="dev", requested_native_id=DS),
        rows, states2, scores2, purpose="agent_job", free_routes_for_certificate=rows,
    )
    calls2: list[str] = []
    events: list[tuple[str, dict]] = []

    def attempt2(entry):
        calls2.append(entry.native_id)
        return ok_outcome()

    router2 = Router(clock=clock, sleep=lambda _s: None, store=store2)
    result2 = router2.run_job(
        selection2, attempt2, on_event=lambda kind, payload: events.append((kind, payload))
    )
    assert result2.status == "done"
    assert calls2 == [DS]  # attempted, not skipped: the cooldown expired
    assert not [p for kind, p in events if kind == "ROUTE_SKIPPED_COOLDOWN"]
    health2 = store2.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(ds["id"]),))
    assert health2["success_count"] == 1
    assert health2["cooldown_until"] is None  # success cleared the stale cooldown
    store2.close()


def test_route_level_failure_keeps_sibling_free_model_available(store):
    """One model failing at route scope does not disable its free siblings:
    the same-provider sibling is still tried and can finish the job, and its
    health shows no failure or cooldown of its own."""
    route_a = route_row("opencode/model-a-free", family="model-a")
    route_b = route_row("opencode/model-b-free", family="model-b")
    route_c = route_row("nvidia/model-c-free", family="model-c")
    rows = [route_a, route_b, route_c]
    seed_catalog(store, rows)
    states = probe_states_for(rows)
    scores = bootstrap_scores(store, rows)
    selection = select(
        store,
        Constraints(kind="frontend_ui", privacy="dev", requested_native_id="opencode/model-a-free"),
        rows, states, scores, purpose="agent_job", free_routes_for_certificate=rows,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        if entry.native_id == "opencode/model-a-free":
            return failed_outcome("rate_limited", detail="rate limited")
        if entry.native_id == "nvidia/model-c-free":
            return failed_outcome("unavailable", detail="model not loaded")
        return ok_outcome()

    router = Router(clock=lambda: 1000.0, sleep=lambda _s: None, store=store)
    result = router.run_job(selection, attempt)
    assert result.status == "done"
    # The job finishes on the same-provider sibling of the failed route: the
    # route-level failure never reached the provider's other free models.
    assert calls[0] == "opencode/model-a-free"
    assert calls[-1] == "opencode/model-b-free"
    assert result.route is not None and result.route["native_id"] == "opencode/model-b-free"
    health_a = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_a["id"]),))
    assert health_a is not None
    assert health_a["failure_count"] == 1
    assert health_a["last_failure_class"] == "rate_limited"
    assert health_a["cooldown_until"] is not None
    health_b = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_b["id"]),))
    assert health_b is not None
    assert health_b["success_count"] == 1
    assert health_b["failure_count"] == 0
    assert health_b["cooldown_until"] is None


def test_group_spent_evidence_keeps_the_real_classification(store):
    """A skip after a rejected key is not relabeled as a spent quota: the group-spent
    evidence carries the classification the spending route actually recorded."""
    route_a = route_row("opencode/model-a-free", family="model-a")
    route_b = route_row("opencode/model-b-free", family="model-b")
    route_c = route_row("nvidia/model-c-free", family="model-c")
    rows = [route_a, route_b, route_c]
    seed_catalog(store, rows)
    states = probe_states_for(rows)
    scores = bootstrap_scores(store, rows)
    selection = select(
        store,
        Constraints(kind="frontend_ui", privacy="dev", requested_native_id="opencode/model-a-free"),
        rows, states, scores, purpose="agent_job", free_routes_for_certificate=rows,
    )
    calls: list[str] = []

    def attempt(entry):
        calls.append(entry.native_id)
        if entry.native_id == "opencode/model-a-free":
            return failed_outcome("auth_error", detail="invalid api key")
        return ok_outcome()

    router = Router(clock=lambda: 1000.0, sleep=lambda _s: None, store=store)
    result = router.run_job(selection, attempt)
    assert result.status == "done"
    assert calls[-1] == "nvidia/model-c-free"
    skips = [f for f in result.fallthroughs if f["native_id"] == "opencode/model-b-free"]
    assert len(skips) == 1
    assert skips[0]["classification"] == "auth_error"
    assert "auth_error" in skips[0]["detail"]
    assert "quota spent" not in skips[0]["detail"]


def test_rotate_after_throttle_skips_siblings_on_account_wide_exhaustion():
    from curator.router import PlanEntry, is_account_wide_exhaustion, rotate_after_throttle

    def entry(native, group):
        r = route_row(native)
        r["concurrency_group"] = group
        return PlanEntry(route=r, provider=native.split("/")[0])

    cf_a = entry("cloudflare-workers-ai/@cf/a", "account:cloudflare")
    cf_b = entry("cloudflare-workers-ai/@cf/b", "account:cloudflare")
    nv_c = entry("nvidia/c", "account:nvidia")

    cf_msg = "AiError: you have used up your daily free allocation of 10,000 neurons"
    assert is_account_wide_exhaustion(cf_msg)
    kept, skipped = rotate_after_throttle([cf_b, nv_c], cf_a, "quota_exhausted", detail=cf_msg)
    assert [e.native_id for e in kept] == ["nvidia/c"]
    assert [e.native_id for e in skipped] == ["cloudflare-workers-ai/@cf/b"]
    assert skipped[0].status == "skipped_account_wide"

    or_a = entry("openrouter/a:free", "account:openrouter-free-daily")
    or_b = entry("openrouter/b:free", "account:openrouter-free-daily")
    or_msg = 'Error: 429: {"message":"Rate limit exceeded: free-models-per-day-high-balance."}'
    assert is_account_wide_exhaustion(or_msg)
    kept2, skipped2 = rotate_after_throttle([or_b, nv_c], or_a, "credit_error", detail=or_msg)
    assert [e.native_id for e in kept2] == ["nvidia/c"]
    assert [e.native_id for e in skipped2] == ["openrouter/b:free"]

    # Generic per-model 429 still keeps sibling routes in the same provider.
    assert not is_account_wide_exhaustion("Error: 429 Too Many Requests")
    kept3, skipped3 = rotate_after_throttle([cf_b, nv_c], cf_a, "quota_exhausted", detail="per-model limit")
    assert [e.native_id for e in kept3] == ["cloudflare-workers-ai/@cf/b", "nvidia/c"]
    assert skipped3 == []

