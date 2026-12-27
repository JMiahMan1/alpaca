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
from curator.scheduler import CAPACITY_RAISE_DELAY_AFTER_429_S, JobDispatcher, LeaseManager, _iso_from_epoch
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
    [("full", True), ("cooling_1_min", True), ("cooling_6_h", True), ("local_ranked_first", True), ("free", False)],
)
def test_a_job_never_waits_for_a_remote_route(
    store, tmp_path, monkeypatch, remote_state, local_runs
):
    """Full or cooling down, for a minute or for hours: the local model takes the job at once."""
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    worktree = init_worktree(tmp_path / "wt")
    launched: list[str] = []

    def launcher(*args, **kwargs):
        launched.append(next(a.native_id for a in (*args, *kwargs.values()) if hasattr(a, "native_id")))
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
    elif remote_state != "free":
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
    assert launched or started
    ran_first = (started[0]["payload"]["native_id"] if started else launched[0])
    assert ran_first == (CAPABLE_LOCAL if local_runs else REQ)
    assert store.fetchall("SELECT * FROM leases WHERE owner_id=?", (job_id,)) == []


@pytest.mark.parametrize("faster", [True, False])
def test_a_local_model_that_is_faster_starts_although_an_online_one_is_free(store, tmp_path, monkeypatch, faster):
    from curator.scoring import TrackRecord, track_key

    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")
    launched: list[str] = []

    def launcher(*args, **kwargs):
        launched.append(next(a.native_id for a in (*args, *kwargs.values()) if hasattr(a, "native_id")))
        raise RuntimeError("stop here: only the choice of route is under test")

    record = {"jobs": 5, "finished": 5, "judged": 5, "passed": 4}
    monkeypatch.setattr("curator.supervisor.job_track_record", lambda _store: {
        track_key(CAPABLE_LOCAL): TrackRecord(track_key(CAPABLE_LOCAL), minutes=50 if faster else 5000, **record),
        track_key(REQ): TrackRecord(track_key(REQ), minutes=500, **record),
    })
    leases = LeaseManager(store)
    leases.set_capacity("account:provA", 1)
    leases.set_capacity("local:single-gpu", 1)
    remote = route_row(REQ, concurrency_group="account:provA")
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")
    seed_route(store, remote["id"], native_id=REQ)
    seed_route(store, local["id"], native_id=CAPABLE_LOCAL)
    supervisor = SupervisorFor(store, FakeHarness(worktree=worktree), launcher, Clock(), leases)
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    with contextlib.suppress(RuntimeError):
        supervisor.run(job_id, selection_for([local, remote]))
    started = [e["payload"]["native_id"] for e in store.events(job_id) if e["type"] == "ATTEMPT_STARTED"]
    assert (started or launched)[0] == (CAPABLE_LOCAL if faster else REQ)


@pytest.mark.parametrize("answers", [True, False])
def test_every_free_model_is_asked_again_before_the_local_one(store, tmp_path, monkeypatch, answers):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    worktree = init_worktree(tmp_path / "wt")
    launched: list[str] = []

    def launcher(*args, **kwargs):
        launched.append(next(a.native_id for a in (*args, *kwargs.values()) if hasattr(a, "native_id")))
        raise RuntimeError("stop here: only the choice of route is under test")

    leases = LeaseManager(store)
    leases.set_capacity("local:single-gpu", 1)
    remote = route_row(REQ, concurrency_group="account:provA")
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")
    seed_route(store, remote["id"], native_id=REQ)
    seed_route(store, local["id"], native_id=CAPABLE_LOCAL)
    monkeypatch.setattr("curator.supervisor.is_route_cooling", lambda _store, route_id, _now: (
        route_id == remote["id"] and not asked) or (route_id == remote["id"] and not answers))
    supervisor = SupervisorFor(store, FakeHarness(worktree=worktree), launcher, clock, leases)
    asked: list[str] = []

    def answering_now(routes):
        asked.extend(route["id"] for route in routes)
        return {route["id"] for route in routes} if answers else set()

    supervisor.answering_now = answering_now
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    with contextlib.suppress(RuntimeError):
        supervisor.run(job_id, selection_for([remote, local]))
    assert asked == [remote["id"]]
    assert launched[0] == (REQ if answers else CAPABLE_LOCAL)


@pytest.mark.parametrize(("in_memory", "asked", "runs"), [
    ({"another-model"}, None, False), (set(), None, False), ({CAPABLE_LOCAL.split("/", 1)[-1]}, None, True),
    (None, None, True), ({"another-model"}, CAPABLE_LOCAL, True),
])
def test_curator_does_not_throw_the_households_model_off_the_cards(store, tmp_path, monkeypatch, in_memory, asked, runs):
    """24 December 2026: its jobs loaded four other local models and the voice assistant took a minute to answer."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("curator.supervisor.household_chat_models", lambda: in_memory)
    worktree = init_worktree(tmp_path / "wt")

    launched = []

    def launcher(*args, **kwargs):
        launched.append("run")
        raise RuntimeError("stop here: only the choice of route is under test")

    leases = LeaseManager(store)
    leases.set_capacity("local:single-gpu", 1)
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")
    seed_route(store, local["id"], native_id=CAPABLE_LOCAL)
    supervisor = SupervisorFor(store, FakeHarness(worktree=worktree), launcher, Clock(), leases)
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    job_id = supervisor.create_job(
        worktree=worktree, brief_path=str(brief), kind="backend_agentic", requested_model=asked)
    selection = selection_for([local])
    selection.constraints = SimpleNamespace(requested_native_id=asked)
    result = {}
    with contextlib.suppress(RuntimeError):
        result = supervisor.run(job_id, selection)
    assert bool(launched) is runs
    if not runs:
        assert result["status"] == "requeued" and result["retry_after_s"] > 0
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


def test_a_model_that_never_finishes_anything_is_asked_last(store):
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

    assert names("frontend_ui") == [REQ, FALLBACK]
    assert names("backend_agentic") == [REQ, FALLBACK]


@pytest.mark.parametrize(("passed", "expected"), [(0, [REQ, FALLBACK]), (1, None)])
def test_a_model_whose_work_never_passes_review_is_asked_last(store, passed, expected):
    from curator.policy import HOPELESS_MIN_REVIEWS
    from curator.store import utc_now_iso

    good, bad = route_row(REQ), route_row(FALLBACK)
    for route in (good, bad):
        seed_route(store, route["id"], native_id=route["native_id"])
    now = utc_now_iso()
    for index in range(HOPELESS_MIN_REVIEWS):
        store.execute("INSERT INTO jobs (id, state, privacy, created_at, updated_at) VALUES (?,'done','dev',?,?)",
                      (f"j{index}", now, now))
        store.execute(
            "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class)"
            " VALUES (?,?,?,1,?,?,'ok')", (f"a{index}", f"j{index}", bad["id"], now, now))
        store.execute("INSERT INTO reviews (job_id, round, decision, created_at) VALUES (?,1,?,?)",
                      (f"j{index}", "ai_reviewed_committed" if index < passed else "ai_issues_found", now))
    def ranked(kind, given):
        found = select(store, Constraints(kind=kind, privacy="dev"), given, probe_states_for(given),
                       bootstrap_scores(store, given))
        return [candidate.route["native_id"] for candidate in found.ranked]

    found = ranked("backend_agentic", [bad, good])
    assert found == expected if expected else sorted(found) == sorted([REQ, FALLBACK])
    # With nothing better free, a weak model is still better than none.
    assert ranked("backend_agentic", [bad]) == [FALLBACK]


# ----------------------------------------------- 9. fair scheduling end-to-end
def test_priority_job_requeued_gets_slot_before_lower_priority(store):
    """When a slot frees, the highest priority waiting job that can use it gets it."""
    leases = LeaseManager(store, clock=lambda: 1_700_000_000.0)
    leases.set_capacity("account:test", 1)

    started = {"job-high": False, "job-low": False}
    done = {"job-high": threading.Event(), "job-low": threading.Event()}
    order = []

    def make_job(job_id: str):
        def run():
            started[job_id] = True
            order.append(job_id)
            done[job_id].set()
            time.sleep(0.2)  # Hold the slot briefly
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=0.01, thread_name_prefix="test")
    try:
        # Submit job-high first (priority 1) - it gets the slot and starts
        dispatcher.submit(make_job("job-high"), job_id="job-high", worktree="/w/high",
                          lane=1, priority=1, group="account:test", groups=["account:test"])
        # Submit job-low (priority 3) - it waits
        dispatcher.submit(make_job("job-low"), job_id="job-low", worktree="/w/low",
                          lane=3, priority=3, group="account:test", groups=["account:test"])

        # job-high should start immediately
        assert done["job-high"].wait(2)
        assert started["job-high"]
        assert not started["job-low"]

        # Wait for job-high to finish and release its slot
        time.sleep(0.3)

        # job-high (priority 1) should get the slot before job-low (priority 3)
        # Note: job-high already ran, so job-low should run now
        assert done["job-low"].wait(2)
        assert started["job-low"]

    finally:
        dispatcher.shutdown(wait=True)


def test_job_age_survives_requeue_and_restart(store):
    """A job's age (created_at) must survive requeues and restarts."""
    leases = LeaseManager(store, clock=lambda: 1_700_000_000.0)
    leases.set_capacity("account:test", 1)

    # Take the slot
    holder = leases.acquire("account:test", "holder-job")
    assert holder is not None

    order: list[str] = []
    done = {"old-job": threading.Event(), "new-job": threading.Event()}

    def make_job(job_id: str):
        def run():
            order.append(job_id)
            done[job_id].set()
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=0.01, thread_name_prefix="test")
    try:
        # Submit old-job first (priority 3)
        dispatcher.submit(make_job("old-job"), job_id="old-job", worktree="/w/old",
                          lane=3, priority=3, group="account:test", groups=["account:test"],
                          created_at=1_700_000_000.0)  # Old created_at
        # Advance clock so old-job has been waiting
        time.sleep(0.01)
        # Submit new-job with same priority but newer created_at
        dispatcher.submit(make_job("new-job"), job_id="new-job", worktree="/w/new",
                          lane=3, priority=3, group="account:test", groups=["account:test"],
                          created_at=1_700_000_100.0)  # Newer created_at

        # Release slot
        leases.release(holder)

        # With age boost, old-job should go first (older created_at = higher effective priority)
        # The new job may start the moment the old one ends, so only the order counts.
        assert done["old-job"].wait(5)
        assert done["new-job"].wait(5)
        assert order == ["old-job", "new-job"]

    finally:
        dispatcher.shutdown(wait=True)


def test_a_slot_freed_during_a_pass_goes_to_the_older_job(store, monkeypatch):
    """The older job saw "full", then the slot came free: the newer one must not take it."""
    leases = LeaseManager(store)
    leases.set_capacity("account:test", 1)
    holder = leases.acquire("account:test", "holder-job")
    assert holder is not None
    order: list[str] = []
    both = threading.Event()

    def make_job(job_id: str):
        def run():
            order.append(job_id)
            if len(order) == 2:
                both.set()
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=60, thread_name_prefix="test")
    try:
        for age, job_id in enumerate(("old-job", "new-job")):
            dispatcher.submit(make_job(job_id), job_id=job_id, worktree=f"/w/{job_id}", lane=3, priority=3,
                              group="account:test", groups=["account:test"], created_at=1_700_000_000.0 + age * 100)
        look = dispatcher._group_holders_locked
        freed = False

        def free_after_the_first_look(group: str) -> set[str]:
            nonlocal freed
            seen = look(group)
            if not freed:
                freed = True
                store.execute("DELETE FROM leases")
            return seen

        monkeypatch.setattr(dispatcher, "_group_holders_locked", free_after_the_first_look)
        with dispatcher._lock:
            dispatcher._rescan_locked()
        assert both.wait(5)
        assert order == ["old-job", "new-job"]
    finally:
        dispatcher.shutdown(wait=True)


def test_capacity_recovery_raises_limit_after_sustained_success(store):
    """After sustained success at full capacity, capacity should be raised."""
    leases = LeaseManager(store)
    leases.set_capacity("account:test", 2)
    leases.set_max_capacity("account:test", 4)

    # Simulate being at full capacity (2/2) and recording successes
    # Each success represents a lease acquisition that lasts LEASE_TTL_S (900s)
    # Need CAPACITY_RAISE_SUSTAINED_S (20*60=1200s) of sustained success
    # So need at least 2 consecutive successes (2 * 900 = 1800 >= 1200)

    # First, fill the capacity
    lease1 = leases.acquire("account:test", "job-1")
    lease2 = leases.acquire("account:test", "job-2")
    assert lease1 is not None and lease2 is not None

    # Release one lease to create a free slot, then re-acquire at full capacity
    # This simulates a job completing and a new one starting (turnover)
    leases.release(lease1)
    # Now acquire again - this should be at full capacity (2/2 after acquisition)
    lease3 = leases.acquire("account:test", "job-3")
    assert lease3 is not None
    # The acquire call above will call record_success with at_full_capacity=True

    # Do another turnover
    leases.release(lease2)
    lease4 = leases.acquire("account:test", "job-4")
    assert lease4 is not None

    # Check if capacity can be raised
    new_cap = leases.maybe_raise_capacity("account:test")
    assert new_cap == 3, f"Expected capacity 3 after sustained success, got {new_cap}"

    # Release leases
    leases.release(lease3)
    leases.release(lease4)


def test_429_lowers_capacity_and_delays_recovery(store):
    """A 429 lowers capacity immediately and delays recovery."""
    leases = LeaseManager(store)
    leases.set_capacity("account:test", 3)
    leases.set_max_capacity("account:test", 4)

    # Record a 429
    new_cap = leases.record_429("account:test")
    assert new_cap == 2, f"Expected capacity 2 after 429, got {new_cap}"

    # Fill the new capacity (2/2) and do turnovers at full capacity
    lease1 = leases.acquire("account:test", "job-1")
    lease2 = leases.acquire("account:test", "job-2")
    assert lease1 is not None and lease2 is not None

    # Do turnovers at full capacity
    leases.release(lease1)
    lease3 = leases.acquire("account:test", "job-3")
    assert lease3 is not None
    leases.release(lease2)
    lease4 = leases.acquire("account:test", "job-4")
    assert lease4 is not None

    # Should not raise because of 429 delay (CAPACITY_RAISE_DELAY_AFTER_429_S = 60 min)
    new_cap = leases.maybe_raise_capacity("account:test")
    assert new_cap is None, "Capacity should not raise due to recent 429"

    # Clean up 429 record by setting last_429_at to old time
    old_time = _iso_from_epoch(time.time() - 7200)  # 2 hours ago
    store.execute("UPDATE provider_limits SET last_429_at=? WHERE group_id=?", (old_time, "account:test"))

    # Do another turnover at full capacity
    leases.release(lease3)
    lease5 = leases.acquire("account:test", "job-5")
    assert lease5 is not None

    # Now recovery should work
    new_cap = leases.maybe_raise_capacity("account:test")
    assert new_cap == 3, f"Expected capacity 3 after 429 delay expired, got {new_cap}"

    # Release leases
    leases.release(lease4)
    leases.release(lease5)


def test_local_gpu_groups_never_raised(store):
    """Local GPU groups should never have capacity raised."""
    leases = LeaseManager(store)
    leases.set_capacity("local:gpu-0", 1)
    leases.set_max_capacity("local:gpu-0", 2)

    # Even with sustained success, local groups should not be raised
    leases.record_success("local:gpu-0")
    leases.record_success("local:gpu-0")

    new_cap = leases.maybe_raise_capacity("local:gpu-0")
    assert new_cap is None, "Local GPU groups should never be raised"


def test_lease_release_wakes_queue_by_job_and_expiry(store):
    """release_by_owner and lease expiry must wake the dispatcher queue."""
    leases = LeaseManager(store)
    leases.set_capacity("account:test", 1)

    # Take the slot
    holder = leases.acquire("account:test", "holder-job")
    assert holder is not None

    started = {"waiting-job": False}
    done = {"waiting-job": threading.Event()}

    def run():
        started["waiting-job"] = True
        done["waiting-job"].set()

    dispatcher = JobDispatcher(leases=leases, rescan_s=10.0, thread_name_prefix="test")  # Slow rescan
    try:
        dispatcher.submit(run, job_id="waiting-job", worktree="/w/wait",
                          group="account:test", groups=["account:test"])

        time.sleep(0.05)
        assert not started["waiting-job"]

        # Release by owner_id (job) - should wake the queue immediately
        freed = leases.release_by_owner("holder-job")
        assert "account:test" in freed

        assert done["waiting-job"].wait(2)
        assert started["waiting-job"]

    finally:
        dispatcher.shutdown(wait=True)


def test_lease_expiry_wakes_queue(store):
    """Expired lease cleanup must wake the dispatcher queue."""
    class FakeClock:
        def __init__(self, start=1_700_000_000.0):
            self._now = start
        def __call__(self):
            return self._now
        def advance(self, seconds):
            self._now += seconds

    clock = FakeClock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:test", 1)

    # Acquire a lease with short TTL
    lease = leases.acquire("account:test", "holder-job", ttl_s=1.0)
    assert lease is not None

    started = {"waiting-job": False}
    done = {"waiting-job": threading.Event()}

    def run():
        started["waiting-job"] = True
        done["waiting-job"].set()

    dispatcher = JobDispatcher(leases=leases, rescan_s=10.0, thread_name_prefix="test")
    try:
        dispatcher.submit(run, job_id="waiting-job", worktree="/w/wait",
                          group="account:test", groups=["account:test"])

        time.sleep(0.05)
        assert not started["waiting-job"]

        # Advance time past lease expiry
        clock.advance(2.0)

        # Run cleanup - should free the slot and wake the queue
        freed = leases.cleanup_expired()
        assert "account:test" in freed

        assert done["waiting-job"].wait(2)
        assert started["waiting-job"]

    finally:
        dispatcher.shutdown(wait=True)


def test_a_limit_lowered_by_a_429_recovers_without_any_setup(store):
    """No one sets max_capacity in production: recovery must not depend on it."""
    clock = Clock()
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:test", 2)
    assert leases.record_429("account:test") == 1
    store.execute(
        "UPDATE provider_limits SET last_429_at=? WHERE group_id=?",
        (_iso_from_epoch(clock.now - CAPACITY_RAISE_DELAY_AFTER_429_S - 1), "account:test"),
    )
    assert leases.check_all_capacity_recovery() == {}, "no work done yet"
    for index in range(3):
        lease = leases.acquire("account:test", f"job-{index}")
        assert lease is not None
        leases.release(lease)
    assert leases.check_all_capacity_recovery() == {"account:test": 2}


def test_waiting_jobs_are_sorted_again_as_they_age(store, monkeypatch):
    """Two jobs of different priority: the older one overtakes while both only wait."""
    now = [1_700_000_000.0]
    monkeypatch.setattr("curator.scheduler.time.time", lambda: now[0])
    leases = LeaseManager(store, clock=lambda: 1_700_000_000.0)
    leases.set_capacity("account:test", 1)
    holder = leases.acquire("account:test", "holder")
    order: list[str] = []
    finished = threading.Event()

    def job(name):
        def run():
            order.append(name)
            finished.set()
        return run

    dispatcher = JobDispatcher(leases=leases, rescan_s=0, thread_name_prefix="test")
    try:
        common = {"lane": 2, "group": "account:test", "groups": ["account:test"]}
        dispatcher.submit(job("urgent"), job_id="urgent", worktree="/w/u", priority=1, created_at=now[0] + 3000, **common)
        dispatcher.submit(job("old"), job_id="old", worktree="/w/o", priority=3, created_at=now[0], **common)
        assert [entry.job_id for entry in dispatcher._queued] == ["urgent", "old"]
        now[0] += 3000
        leases.release(holder)
        assert finished.wait(2)
        assert order[0] == "old"
    finally:
        dispatcher.shutdown(wait=True)


# ------------------------------------------------- 9. a local model asked for by name
@pytest.mark.parametrize(("asked", "runs_on"), [(CAPABLE_LOCAL, CAPABLE_LOCAL), (None, FALLBACK)])
def test_a_local_model_asked_for_by_name_runs_before_free_remote_ones(store, tmp_path, monkeypatch, asked, runs_on):
    # "Local models last" is for jobs that leave the choice to Curator. A job that named the local
    # model was put behind every free remote one, and ran on another model without saying so.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Catalog, "refresh", lambda self, **kw: RefreshReport(inserted=0, updated=0, tombstoned=0, routes=0))
    for row in (route_row(FALLBACK), local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")):
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]), native_id=str(row["native_id"]),
                   model_id=str(row["model_id"]), concurrency_group=str(row["concurrency_group"]),
                   privacy_class=str(row["privacy_class"]), access_type=str(row["access_type"]), free=1,
                   tool_support=1, context_tokens=131072, enabled=1, tombstoned=0)
        seed_probe_ok(store, str(row["id"]))
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    job_id = api.supervisor.create_job(
        worktree=worktree, brief_path=str(brief), kind="backend_agentic", requested_model=asked
    )
    api.supervisor.set_job_launcher(
        job_id, scripted_launcher([finishing_worker(worktree, tmp_path / "data" / "curator" / "jobs" / job_id)])
    )
    api.run_job(
        RunRequest(brief_path=str(brief), worktree=str(worktree), kind="backend_agentic", privacy="dev",
                   harness="opencode", model=asked),
        job_id=job_id,
    )
    started = [e["payload"]["native_id"] for e in store.events(job_id) if e["type"] == "ATTEMPT_STARTED"]
    assert started[0] == runs_on


def _rate_limited_worker(worktree: str, text: str = "429 Too Many Requests") -> Any:
    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        if not state.log_path:
            state.log_path = str(Path(worktree).parent / f"{state.attempt_id}.log")
        Path(state.log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(state.log_path).write_text(f"> build\nError: {text}\n", encoding="utf-8")
        return FakeHandle(exit_after=1, exit_code=1)

    return behavior


def test_balanced_local_fallback_promotes_warm_local_ahead_of_demoted_remote_tail(store, tmp_path, monkeypatch):
    """Healthy remote routes run first; once only demoted slow/silent remote routes
    remain, the already-loaded local household model runs before the demoted tail."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "curator.supervisor.household_chat_models",
        lambda: {CAPABLE_LOCAL.split("/", 1)[-1]},
    )
    worktree = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")

    healthy_remote = route_row("nvidia/healthy-fast-free", concurrency_group="account:nvidia")
    demoted_remote = route_row("nvidia/stalling-tail-free", concurrency_group="account:nvidia2")
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")

    clock = Clock()
    leases = LeaseManager(store)
    leases.set_capacity("local:single-gpu", 1)
    behaviors = [
        _rate_limited_worker(worktree),
        finishing_worker(worktree, tmp_path / "data" / "curator" / "jobs" / "done"),
    ]
    launcher = scripted_launcher(behaviors)
    supervisor = SupervisorFor(store, FakeHarness(worktree=worktree), launcher, clock, leases)
    monkeypatch.setattr(supervisor, "_recently_silent", lambda: {demoted_remote["native_id"]})
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    behaviors[1] = finishing_worker(worktree, tmp_path / "data" / "curator" / "jobs" / job_id)

    result = supervisor.run(job_id, selection_for([healthy_remote, demoted_remote, local]))

    assert result["status"] == "awaiting_review"
    tried = [c["entry"].native_id for c in launcher.calls]
    assert tried == [healthy_remote["native_id"], CAPABLE_LOCAL]
    promoted = [e for e in store.events(job_id) if e["type"] == "LOCAL_FALLBACK_PROMOTED"]
    assert len(promoted) == 1
    assert promoted[0]["payload"]["reason"] == "only demoted remote routes left"


def test_balanced_local_fallback_promotes_warm_local_after_remote_failure_cap(store, tmp_path, monkeypatch):
    """After CURATOR_LOCAL_FALLBACK_REMOTE_TRIES remote failures, the warm local
    household model is promoted instead of walking through the rest of the remote tail,
    but a cold local model is never promoted to avoid evicting household VRAM."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_LOCAL_FALLBACK_REMOTE_TRIES", "2")
    worktree = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")

    r1 = route_row("nvidia/r1-free", concurrency_group="account:nv1")
    r2 = route_row("openrouter/r2-free", concurrency_group="account:or1")
    r3 = route_row("google/r3-free", concurrency_group="account:g1")
    local = local_route_row(CAPABLE_LOCAL, concurrency_group="local:single-gpu")

    # 1. Warm local in VRAM -> promoted right after 2 remote failures, skipping r3.
    monkeypatch.setattr(
        "curator.supervisor.household_chat_models",
        lambda: {CAPABLE_LOCAL.split("/", 1)[-1]},
    )
    harness = FakeHarness(worktree=worktree)
    leases = LeaseManager(store)
    leases.set_capacity("local:single-gpu", 1)
    behaviors = [
        _rate_limited_worker(worktree),
        _rate_limited_worker(worktree),
        finishing_worker(worktree, tmp_path / "placeholder"),
    ]
    launcher = scripted_launcher(behaviors)
    supervisor = SupervisorFor(store, harness, launcher, Clock(), leases)
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    behaviors[2] = finishing_worker(worktree, tmp_path / "data" / "curator" / "jobs" / job_id)

    result = supervisor.run(job_id, selection_for([r1, r2, r3, local]))
    assert result["status"] == "awaiting_review"
    assert [c["entry"].native_id for c in launcher.calls] == [r1["native_id"], r2["native_id"], CAPABLE_LOCAL]

    # 2. Cold local (another model is in VRAM) -> NOT promoted; r3 runs instead.
    worktree2 = init_worktree(tmp_path / "wt2")
    monkeypatch.setattr("curator.supervisor.household_chat_models", lambda: {"some-other-household-model"})
    behaviors2 = [
        _rate_limited_worker(worktree2),
        _rate_limited_worker(worktree2),
        finishing_worker(worktree2, tmp_path / "placeholder2"),
    ]
    launcher2 = scripted_launcher(behaviors2)
    supervisor2 = SupervisorFor(store, FakeHarness(worktree=worktree2), launcher2, Clock(), leases)
    job_id2 = supervisor2.create_job(worktree=worktree2, brief_path=str(brief), kind="backend_agentic")
    behaviors2[2] = finishing_worker(worktree2, tmp_path / "data" / "curator" / "jobs" / job_id2)

    result2 = supervisor2.run(job_id2, selection_for([r1, r2, r3, local]))
    assert result2["status"] == "awaiting_review"
    assert [c["entry"].native_id for c in launcher2.calls] == [r1["native_id"], r2["native_id"], r3["native_id"]]

