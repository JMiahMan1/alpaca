"""Accounts that come back are noticed, and probing never blocks the service."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.probes import RECOVERY_CADENCE_S, RECOVERY_CADENCE_WAITING_S, ProbeOutcome
from curator.scheduler import JobDispatcher, LeaseManager
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_route


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def api(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_SWEEP_S", raising=False)
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    now = {"t": 1_800_000_000.0}
    api.clock = api.probes.clock = lambda: now["t"]
    api.now = now
    return api


def answer(api, monkeypatch, states):
    probed = []

    def fake(route, **_kw):
        probed.append(route["id"])
        outcome = ProbeOutcome(states.get(route["id"], "quota_exhausted"), "")
        api.probes.record(route["id"], "tool_call", outcome)
        return outcome

    monkeypatch.setattr(api.probes, "probe_tool_call", fake)
    return probed


def block(api, *route_ids, state="quota_exhausted", reset_at=None):
    for route_id in route_ids:
        api.probes.record(route_id, "tool_call", ProbeOutcome(state, "", "", reset_at))


def test_a_blocked_account_is_rechecked_and_reopens_its_siblings(api, store, monkeypatch):
    names = [f"m{i}" for i in range(5)]
    for name in names:
        seed_route(store, name, native_id=f"opencode/{name}-free", free=1)
    block(api, *names)
    probed = answer(api, monkeypatch, {name: "ok" for name in names})

    assert api.recover_accounts()["checked"] == {}, "not due yet"
    api.now["t"] += RECOVERY_CADENCE_S + 1
    assert sorted(api.recover_accounts()["reopened"]) == [f"opencode/{name}-free" for name in names]
    assert sorted(probed) == names


def test_a_still_blocked_account_costs_two_probes_and_every_model_gets_a_turn(api, store, monkeypatch):
    names = [f"m{i}" for i in range(5)]
    for name in names:
        seed_route(store, name, native_id=f"opencode/{name}-free", free=1)
    block(api, *names)
    probed = answer(api, monkeypatch, {})
    for turn in range(1, 6):
        api.now["t"] += RECOVERY_CADENCE_S + 1
        api.recover_accounts()
        assert len(probed) <= 2 * turn
    assert set(probed) == set(names)


def test_a_stated_reset_and_lasting_failures_are_left_alone(api, store, monkeypatch):
    seed_route(store, "daily", native_id="opencode/daily-free", free=1)
    seed_route(store, "gone", native_id="opencode/gone-free", free=1)
    block(api, "daily", reset_at=api.now["t"] + 5 * 3600)
    block(api, "gone", state="unavailable")
    probed = answer(api, monkeypatch, {})
    api.now["t"] += RECOVERY_CADENCE_S + 1
    api.recover_accounts()
    assert probed == []


def test_a_waiting_job_makes_the_recheck_sooner(api, store, monkeypatch):
    seed_route(store, "m", native_id="opencode/m-free", free=1)
    block(api, "m")
    probed = answer(api, monkeypatch, {})
    api.now["t"] += RECOVERY_CADENCE_WAITING_S + 1
    api.recover_accounts()
    assert probed == []
    store.execute(
        "INSERT INTO jobs (id, created_at, updated_at, requested_by, worktree, brief_path, kind, lane, priority,"
        " privacy, state) VALUES ('j', 'x', 'x', 't', '/w', 'b', 'backend_agentic', 3, 3, 'dev', 'queued')"
    )
    api.recover_accounts()
    assert probed == ["m"]


def test_a_waiting_job_starts_on_an_account_that_came_back(store):
    leases = LeaseManager(store)
    leases.set_capacity("account:full", 1)
    assert leases.acquire("account:full", "other") is not None
    ran = threading.Event()
    pool = JobDispatcher(leases, rescan_s=0)
    pool.submit(ran.set, job_id="j", group="account:full", groups=["account:full"])
    assert pool.queued_ids() == ["j"] and not ran.is_set()
    pool.update_groups("j", ["account:full", "account:back"])
    assert ran.wait(5)
    pool.shutdown(wait=True)


def test_the_api_answers_while_a_probe_hangs(api, store, tmp_path, monkeypatch):
    seed_route(store, "slow", native_id="opencode/slow-free", free=1)
    started, release = threading.Event(), threading.Event()

    def hang(route_id, tier="tool_call"):
        started.set()
        release.wait(20)
        return {"route_id": route_id, "tier": tier, "state": "ok", "error": ""}

    monkeypatch.setattr(api, "probe_route", hang)
    with TestClient(create_app(api, brief_dir=tmp_path / "briefs")) as client:
        done = []
        worker = threading.Thread(target=lambda: done.append(client.post("/api/routes/slow/probe", json={})))
        worker.start()
        try:
            assert started.wait(5)
            before = time.monotonic()
            assert client.get("/health").status_code == 200
            assert time.monotonic() - before < 5 and not done
        finally:
            release.set()
            worker.join(20)
        assert done[0].status_code == 200
