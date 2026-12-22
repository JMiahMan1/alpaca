"""Capacity-aware dispatch fallback and the full capable-model recheck.

A job must never sit in ``queued`` behind one provider/model group while any
other eligible free route (including a capable local model) has capacity. The
explicit ``requested_model`` is a preference, not a hard capacity pin. Before a
job is queued (or declared to have no available model), the curator performs
one bounded, throttled, observable recheck of all capable models.

Every test here injects route/catalog/probe/lease state; none touches the
network.
"""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from curator.api import CuratorAPI, RunRequest
from curator.catalog import Catalog, RefreshReport
from curator.policy import Constraints, bootstrap_scores, select
from curator.router import Router
from curator.scheduler import JobDispatcher, LeaseManager
from curator.server import create_app, eligible_groups
from curator.store import Store
from tests.curator_fakes import (
    Clock,
    FakeHandle,
    FakeHarness,
    commit_file,
    init_worktree,
    local_route_row,
    probe_states_for,
    route_row,
    scripted_launcher,
    seed_probe_ok,
    seed_route,
    write_worker_report,
)

REQ = "provA/model-x"
FALLBACK = "provB/model-y"
CAPABLE_LOCAL = "qwen3-30b--q4_k_m"
WEAK_LOCAL = "qwen3-7b--q4_k_m"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def api(store, tmp_path):
    return CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def selection_for(routes: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(ranked=[SimpleNamespace(route=route) for route in routes])


def make_request(tmp_path: Path, **overrides: Any) -> RunRequest:
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    defaults: dict[str, Any] = {
        "brief_path": str(brief),
        "worktree": str(worktree),
        "kind": "backend_agentic",
        "privacy": "dev",
    }
    defaults.update(overrides)
    return RunRequest(**defaults)


def finishing_worker(worktree: str, report_dir: Path) -> Any:
    """A scripted attempt that commits its fix and writes the worker report."""

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
        write_worker_report(report_dir, commit_sha=sha, ended_because="complete")
        return FakeHandle(exit_after=1, exit_code=0)

    return behavior


# ------------------------------------------------------- 1. fallback dispatch
def test_full_requested_group_does_not_strand_the_job_on_a_free_fallback_group(store):
    # The requested model's group is full, but another eligible hosted group
    # has capacity: the job starts on the fallback instead of waiting behind
    # the full group. The requested model stays the first preference.
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 1)
    leases.set_capacity("account:provB", 1)
    assert leases.acquire("account:provA", "other_job") is not None  # fill the requested group

    started = threading.Event()
    dispatcher = JobDispatcher(leases=leases, rescan_s=0)
    try:
        entry = dispatcher.submit(
            lambda: started.set(),
            job_id="job-fallback",
            worktree="",
            group="account:provA",
            groups=["account:provA", "account:provB"],
        )
        assert entry is not None
        assert started.wait(5), "job stranded behind a full group despite a free fallback group"
    finally:
        dispatcher.shutdown()

    # The requested model is ranked first when it is eligible (a preference).
    routes = [route_row(REQ), route_row(FALLBACK)]
    constraints = Constraints(kind="backend_agentic", privacy="dev", requested_native_id=REQ)
    chosen = select(store, constraints, routes, probe_states_for(routes), bootstrap_scores(store, routes))
    assert chosen.ranked[0].route["native_id"] == REQ


def test_requested_model_is_selected_first_when_its_group_is_free(store):
    routes = [route_row(REQ), route_row(FALLBACK)]
    constraints = Constraints(kind="backend_agentic", privacy="dev", requested_native_id=REQ)
    chosen = select(store, constraints, routes, probe_states_for(routes), bootstrap_scores(store, routes))
    assert chosen.ranked[0].route["native_id"] == REQ
    # With capacity free on the requested group the dispatcher starts it there.
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 1)
    started = threading.Event()
    dispatcher = JobDispatcher(leases=leases, rescan_s=0)
    try:
        dispatcher.submit(
            lambda: started.set(),
            job_id="job-preferred",
            worktree="",
            group="account:provA",
            groups=["account:provA", "account:provB"],
        )
        assert started.wait(5)
    finally:
        dispatcher.shutdown()


# --------------------------------------------------- 2. local fallback + floor
def test_all_remote_full_runs_on_capable_local_and_respects_gpu_cap1(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    remote_a = route_row(REQ, concurrency_group="account:provA")
    remote_b = route_row(FALLBACK, concurrency_group="account:provB")
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")
    weak = local_route_row(WEAK_LOCAL, concurrency_group="local:single-gpu")
    routes = [remote_a, remote_b, local, weak]

    # The capability floor excludes the weak local model for a substantive kind.
    constraints = Constraints(kind="backend_agentic", privacy="dev")
    chosen = select(store, constraints, routes, probe_states_for(routes), bootstrap_scores(store, routes))
    ranked_native = [candidate.route["native_id"] for candidate in chosen.ranked]
    assert CAPABLE_LOCAL in ranked_native
    assert WEAK_LOCAL not in ranked_native
    assert any(item.native_id == WEAK_LOCAL and item.reason == "below_capability_floor"
               for item in chosen.excluded)

    # Both remote groups are full; the capable local route is the free route.
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 1)
    leases.set_capacity("account:provB", 1)
    leases.set_capacity("local:single-gpu", 1)
    assert leases.acquire("account:provA", "other_a") is not None
    assert leases.acquire("account:provB", "other_b") is not None

    started = threading.Event()
    dispatcher = JobDispatcher(leases=leases, local_cap=1, rescan_s=0)
    try:
        dispatcher.submit(
            lambda: started.set(),
            job_id="job-local",
            worktree="",
            is_local=True,
            group="local:single-gpu",
            groups=["local:single-gpu"],
        )
        assert started.wait(5), "capable local route had capacity but the job stayed queued"
    finally:
        dispatcher.shutdown()


# ------------------------------------------------------- 3. privacy fallback
def test_private_privacy_never_uses_hosted_fallback_but_dev_may(store):
    hosted = route_row(REQ)
    local = local_route_row(CAPABLE_LOCAL)
    routes = [hosted, local]
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    private = select(
        store,
        Constraints(kind="backend_agentic", privacy="private"),
        routes,
        states,
        scores,
    )
    private_native = [candidate.route["native_id"] for candidate in private.ranked]
    assert REQ not in private_native, "private privacy must never fall back to a hosted route"
    assert CAPABLE_LOCAL in private_native

    dev = select(
        store,
        Constraints(kind="backend_agentic", privacy="dev"),
        routes,
        states,
        scores,
    )
    dev_native = [candidate.route["native_id"] for candidate in dev.ranked]
    assert REQ in dev_native, "dev privacy may use a hosted route"
    assert CAPABLE_LOCAL in dev_native, "dev privacy may use a local route"


# ------------------------------------------- 4. queued until a lease releases
def test_all_eligible_groups_full_stays_queued_until_a_lease_releases(api, store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_DISPATCH_RESCAN_S", "0.05")
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    native = "testprov/cap-model--q4_k_m"
    seed_route(store, route_id="r-queue", provider_id="testprov", native_id=native,
               concurrency_group="account:queuecap", privacy_class="hosted",
               free=1, tool_support=1, enabled=1, tombstoned=0)
    seed_probe_ok(store, "r-queue")
    api.leases.set_capacity("account:queuecap", 1)
    # The only eligible group is full: hold its single slot with another job.
    assert api.leases.acquire("account:queuecap", "holder_job") is not None

    release = threading.Event()
    first_started = threading.Event()

    def runner(curator, _request, job_id):
        curator.store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
        first_started.set()
        release.wait(5)

    client = TestClientFactory(api, tmp_path, runner)
    job = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo"), "brief": "one",
                                         "privacy": "dev", "model": native}).json()
    job_id = job["job_id"]
    time.sleep(0.3)
    assert client.get(f"/api/jobs/{job_id}").json()["state"] == "queued", "job must stay queued, not fail"
    assert not first_started.is_set()

    # Releasing the held lease lets the waiting job start (rescan tick).
    holder = next(lease for lease in api.leases.live_leases("account:queuecap")
                  if lease["owner_id"] == "holder_job")
    api.leases.release(holder["resource_id"], "holder_job")
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] == "running"), \
        "releasing a lease must start the waiting job"
    release.set()


def TestClientFactory(api, tmp_path, runner):
    from fastapi.testclient import TestClient

    return TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))


# ------------------------------------- 5. router capacity requeue, no leak
def test_router_all_candidates_skipped_capacity_returns_to_queued_without_leaks(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    launcher = scripted_launcher([])
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 1)
    assert leases.acquire("account:provA", "other_job") is not None  # fill the only group

    supervisor = SupervisorFor(store, harness, launcher, clock, leases)
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")

    route = route_row(REQ, concurrency_group="account:provA")
    result = supervisor.run(job_id, selection_for([route]))

    assert result["status"] == "requeued", "all-candidates skipped_capacity must requeue, not fail"
    assert supervisor.job(job_id)["state"] == "queued"
    types = [event["type"] for event in store.events(job_id)]
    assert "CAPACITY_REQUEUE" in types
    assert "ROUTE_SKIPPED_CAPACITY" in types
    # No leaked leases or attempt rows for this job.
    assert store.fetchall("SELECT * FROM leases WHERE owner_id=?", (job_id,)) == []
    assert store.fetchall("SELECT * FROM attempts WHERE job_id=?", (job_id,)) == []


def SupervisorFor(store, harness, launcher, clock, leases):
    from curator.supervisor import Supervisor, SupervisorConfig

    return Supervisor(
        store,
        harness,
        launcher,
        router=Router(sleep=lambda _seconds: None, leases=leases),
        leases=leases,
        clock=clock,
        sleep=lambda seconds: clock.advance(seconds),
        config=SupervisorConfig(poll_s=60),
    )


# ------------------------------------------------- 6. bounded capable recheck
def test_recheck_refreshes_once_and_records_the_outcome(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_NO_ONLINE", "1")
    calls = {"refresh": 0}

    def fake_refresh(self, **kwargs):
        calls["refresh"] += 1
        return RefreshReport(inserted=0, updated=0, tombstoned=0, routes=0)

    monkeypatch.setattr(Catalog, "refresh", fake_refresh)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    job_id = api.supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")

    # No routes at all: the recheck finds nothing capable and the job fails.
    request = RunRequest(brief_path=str(brief), worktree=str(worktree), kind="backend_agentic", privacy="dev")
    outcome = api.run_job(request, job_id=job_id)

    assert outcome.status == "failed"
    assert calls["refresh"] == 1, "the recheck must refresh the catalog exactly once"
    rechecks = [event for event in store.events(job_id) if event["type"] == "CAPABLE_MODEL_RECHECK"]
    assert len(rechecks) == 1, "exactly one CAPABLE_MODEL_RECHECK event per recheck"
    payload = rechecks[0]["payload"]
    assert payload["reason"] == "no_eligible_model"
    assert payload["found"] is False
    assert payload["capable_routes"] == []
    assert payload["catalog_refreshed"] is True


def test_recheck_finds_a_newly_capable_local_and_runs_it(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_NO_ONLINE", "1")
    calls = {"refresh": 0}

    def fake_refresh(self, **kwargs):
        calls["refresh"] += 1
        if calls["refresh"] == 1:
            # Discovery inside the recheck's refresh pass finds a capable
            # local route that the first selection never saw: the catalog
            # starts empty, so the run's first selection has nothing.
            local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")
            seed_route(store, str(local["id"]), provider_id="local_proxy", native_id=CAPABLE_LOCAL,
                       model_id=str(local["model_id"]), free=1, privacy_class="local",
                       access_type="local", context_tokens=131072, enabled=1, tombstoned=0)
            seed_probe_ok(store, str(local["id"]))
        return RefreshReport(inserted=0, updated=0, tombstoned=0, routes=0)

    monkeypatch.setattr(Catalog, "refresh", fake_refresh)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    job_id = api.supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")

    request = RunRequest(brief_path=str(brief), worktree=str(worktree), kind="backend_agentic",
                         privacy="dev", harness="opencode")
    api.supervisor.set_job_launcher(
        job_id,
        scripted_launcher([finishing_worker(worktree, tmp_path / "data" / "curator" / "jobs" / job_id)]),
    )
    outcome = api.run_job(request, job_id=job_id)

    assert calls["refresh"] == 1, "the recheck must refresh the catalog exactly once"
    rechecks = [event for event in store.events(job_id) if event["type"] == "CAPABLE_MODEL_RECHECK"]
    assert len(rechecks) == 1
    assert rechecks[0]["payload"]["found"] is True
    assert CAPABLE_LOCAL in rechecks[0]["payload"]["capable_routes"]
    assert outcome.status != "failed", "the recheck found a capable local route; the job must run on it"

# ------------------------------------------------- 7. eligible-group ordering
def test_eligible_groups_lists_the_requested_group_first_then_fallbacks(api, store, tmp_path):
    # The requested model's group leads the eligible-group list; every other
    # eligible group follows, so the dispatcher prefers the requested route
    # but can start on any of them when one has capacity.
    routes = [route_row(REQ), route_row(FALLBACK),
              local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")]
    for row in routes:
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]),
                   native_id=str(row["native_id"]), model_id=str(row["model_id"]),
                   concurrency_group=str(row["concurrency_group"]),
                   privacy_class=str(row["privacy_class"]), free=1, tool_support=1,
                   context_tokens=131072, enabled=1, tombstoned=0)
        seed_probe_ok(store, str(row["id"]))

    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    request = RunRequest(brief_path=str(brief), worktree=str(tmp_path), kind="backend_agentic",
                         privacy="dev", model=REQ)
    groups = eligible_groups(api, request)

    assert groups[0] == "account:provA", "the requested model's group is the first preference"
    assert "account:provB" in groups, "a free hosted fallback group is eligible"
    assert "local:single-gpu" in groups, "a capable local group is eligible"
    assert len(groups) == len(set(groups)), "groups are deduplicated, preference order kept"


# ------------------------------------------------- 8. recheck refresh cooldown
def test_recheck_refresh_is_cooldown_throttled(store, tmp_path, monkeypatch):
    # A burst of rechecks must not storm the providers with discovery passes:
    # the second recheck inside the cooldown window re-selects against the
    # catalog as it stands but skips the refresh, and says so in the event.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_NO_ONLINE", "1")
    calls = {"refresh": 0}

    def fake_refresh(self, **kwargs):
        calls["refresh"] += 1
        return RefreshReport(inserted=0, updated=0, tombstoned=0, routes=0)

    monkeypatch.setattr(Catalog, "refresh", fake_refresh)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    job_id = api.supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    request = RunRequest(brief_path=str(brief), worktree=str(worktree), kind="backend_agentic", privacy="dev")

    first = api.capable_model_recheck(job_id, request, reason="no_eligible_model")
    second = api.capable_model_recheck(job_id, request, reason="capacity_requeue")

    assert calls["refresh"] == 1, "the cooldown must throttle the second refresh inside the window"
    assert first.ranked == [] and second.ranked == []
    events = [event for event in store.events(job_id) if event["type"] == "CAPABLE_MODEL_RECHECK"]
    assert len(events) == 2, "both rechecks stay observable in the event log"
    assert events[0]["payload"]["catalog_refreshed"] is True
    assert events[0]["payload"]["refresh_throttled"] is False
    assert events[1]["payload"]["catalog_refreshed"] is False
    assert events[1]["payload"]["refresh_throttled"] is True


def test_active_jobs_reserve_only_preferred_group_so_fallback_capacity_stays_free(store):
    """Active jobs must not reserve every eligible provider group at once."""
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 2)
    leases.set_capacity("account:provB", 2)
    release = threading.Event()
    third_started = threading.Event()
    dispatcher = JobDispatcher(leases=leases, rescan_s=0)
    try:
        for job_id in ("job-a", "job-b"):
            dispatcher.submit(
                lambda: release.wait(5),
                job_id=job_id,
                group="account:provA",
                groups=["account:provA", "account:provB"],
            )
        assert wait_for(lambda: dispatcher.active_count() == 2)
        entry = dispatcher.submit(
            lambda: third_started.set(),
            job_id="job-c",
            group="account:provA",
            groups=["account:provA", "account:provB"],
        )
        assert entry is not None
        assert third_started.wait(5), "free fallback group must not be reserved by active jobs"
    finally:
        release.set()
        dispatcher.shutdown()


@pytest.mark.parametrize(
    ("remote_state", "local_runs"),
    [("full", False), ("cooling_1_min", False), ("cooling_6_h", True), ("local_ranked_first", False)],
)
def test_a_local_model_runs_only_when_every_remote_route_is_spent(
    store, tmp_path, monkeypatch, remote_state, local_runs
):
    """Busy is not exhausted: a full or shortly cooling remote route is waited for."""
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    worktree = init_worktree(tmp_path / "wt")
    launched: list[str] = []

    def launcher(*args, **kwargs):
        launched.append("run")
        raise RuntimeError("stop here: only the choice of route is under test")

    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 1)
    leases.set_capacity("local:single-gpu", 1)
    remote = route_row(REQ, concurrency_group="account:provA")
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")
    seed_route(store, remote["id"], native_id=REQ)
    seed_route(store, local["id"], native_id=CAPABLE_LOCAL)
    if remote_state in ("full", "local_ranked_first"):
        assert leases.acquire("account:provA", "other_job") is not None
    else:
        wait_s = 60 if remote_state == "cooling_1_min" else 6 * 3600
        monkeypatch.setattr(
            "curator.router.PlanEntry.is_cooling",
            lambda self, now: self.native_id == REQ and not setattr(self, "cooldown_until", now + wait_s),
        )
    supervisor = SupervisorFor(store, FakeHarness(worktree=worktree), launcher, clock, leases)
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    routes = [local, remote] if remote_state == "local_ranked_first" else [remote, local]
    with contextlib.suppress(RuntimeError):
        supervisor.run(job_id, selection_for(routes))
    started = [e for e in store.events(job_id) if e["type"] == "ATTEMPT_STARTED"]
    assert bool(launched or started) is local_runs
    if not local_runs:
        assert supervisor.job(job_id)["state"] == "queued"
    assert store.fetchall("SELECT * FROM leases WHERE owner_id=?", (job_id,)) == []


def test_a_job_whose_routes_all_cool_down_for_hours_waits_and_does_not_fail(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    worktree = init_worktree(tmp_path / "wt")
    leases = LeaseManager(store)
    monkeypatch.setattr(
        "curator.router.PlanEntry.is_cooling",
        lambda self, now: not setattr(self, "cooldown_until", now + 6 * 3600),
    )
    supervisor = SupervisorFor(store, FakeHarness(worktree=worktree), scripted_launcher([]), clock, leases)
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    result = supervisor.run(job_id, selection_for([route_row(REQ, concurrency_group="account:provA")]))
    assert result["status"] == "requeued" and result["retry_after_s"] > 0
    assert supervisor.job(job_id)["state"] == "queued"


def test_a_model_that_never_finishes_anything_gets_no_more_work(store):
    from curator.policy import HOPELESS_MIN_JOBS
    from curator.store import utc_now_iso

    good, bad = route_row(REQ), route_row(FALLBACK)
    tiny = route_row("provC/strong-nemotron-7b")
    for route in (good, bad, tiny):
        seed_route(store, route["id"], native_id=route["native_id"])
    now = utc_now_iso()
    for index in range(HOPELESS_MIN_JOBS):
        store.execute("INSERT INTO jobs (id, state, privacy, created_at, updated_at) VALUES (?,'failed','dev',?,?)",
                      (f"j{index}", now, now))
        store.execute(
            "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class)"
            " VALUES (?,?,?,1,?,?,'looping')", (f"a{index}", f"j{index}", bad["id"], now, now))
    routes = [good, bad, tiny]

    def names(kind):
        found = select(store, Constraints(kind=kind, privacy="dev"), routes, probe_states_for(routes),
                       bootstrap_scores(store, routes))
        return [candidate.route["native_id"] for candidate in found.ranked]

    assert names("frontend_ui") == [REQ]
    assert names("backend_agentic") == [REQ]
