"""The Curator header shows the same saved total as /api/costs overall.

The amount must not depend on the jobs list window and must not fall when jobs
arrive or leave the list. It comes from the same totals as /api/costs (all jobs
since recording began).
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_probe_ok, seed_route


def _seed_route(store, route_id, provider_id, native_id, price_in=20000, price_out=60000):
    seed_route(
        store,
        route_id,
        provider_id=provider_id,
        native_id=native_id,
        free=0,
        price_in_microusd=price_in,
        price_out_microusd=price_out,
        price_cache_read_microusd=5000,
        price_cache_write_microusd=10000,
        price_observed_at="2025-06-01T00:00:00+00:00",
        tombstoned=0,
        display_name=native_id.split("/")[-1],
        context_tokens=131072,
        enabled=1,
    )
    seed_probe_ok(store, route_id)


def _seed_job(store, job_id, created_at, state="done"):
    store.execute(
        "INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        (job_id, "/tmp/wt", "backend_agentic", state, created_at, created_at),
    )


def _seed_attempt(store, attempt_id, job_id, route_id, started_at, session_id, tokens_in, tokens_out):
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (attempt_id, job_id, route_id, 1, session_id, started_at, 0, tokens_in, tokens_out, 0, 0, 0),
    )


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def api(store, tmp_path):
    return CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))


@pytest.fixture
def client(api, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    return TestClient(create_app(api))


def _seed_many_jobs(store, count, *, start=0):
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a")
    for i in range(start, start + count):
        job_id = f"job-{i:03d}"
        ts = f"2025-06-{(i % 28) + 1:02d}T{(i % 24):02d}:00:00+00:00"
        _seed_job(store, job_id, ts)
        _seed_attempt(store, f"att-{i:03d}", job_id, "route_a", ts, f"ses-{i:03d}", 1000 + i, 500)


def _clear_cost_cache(api):
    if hasattr(api, "_costs_overall_cache"):
        delattr(api, "_costs_overall_cache")


def _wait_for_overall(api, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        cached = getattr(api, "_costs_overall_cache", None)
        if cached is not None:
            return cached[1]
        # Trigger a refresh if none is in flight.
        api.costs_overall()
        time.sleep(0.05)
    raise AssertionError("costs_overall cache was not populated")


def test_saved_total_is_same_for_limit_1_50_200_and_equals_costs(store, api, client):
    _seed_many_jobs(store, 60)
    _clear_cost_cache(api)
    _wait_for_overall(api)

    costs = client.get("/api/costs")
    assert costs.status_code == 200
    overall = costs.json()["overall"]

    totals = []
    for limit in (1, 50, 200):
        response = client.get(f"/api/jobs?limit={limit}")
        assert response.status_code == 200
        body = response.json()
        cost = body["summary"]["cost"]
        totals.append(cost)
        assert cost["total_tokens"]["total"] == overall["tokens"]["total"]
        assert cost["total_would_have_cost_usd"] == overall["would_have_cost_usd"]

    assert totals[0]["total_tokens"] == totals[1]["total_tokens"] == totals[2]["total_tokens"]
    assert totals[0]["total_would_have_cost_usd"] == totals[1]["total_would_have_cost_usd"] == totals[2]["total_would_have_cost_usd"]


def test_saved_total_does_not_fall_when_jobs_arrive_or_leave_list(store, api, client):
    _seed_many_jobs(store, 5)
    _clear_cost_cache(api)
    _wait_for_overall(api)

    first = client.get("/api/jobs?limit=2")
    assert first.status_code == 200
    first_cost = first.json()["summary"]["cost"]
    assert first_cost["total_tokens"]["total"] > 0

    # Add more jobs (new work arrives). The overall total must not fall.
    _seed_route(store, "route_b", "openrouter", "openrouter/model-b")
    for i in range(5, 10):
        job_id = f"job-{i:03d}"
        ts = f"2025-07-{(i % 28) + 1:02d}T10:00:00+00:00"
        _seed_job(store, job_id, ts)
        _seed_attempt(store, f"att-{i:03d}", job_id, "route_b", ts, f"ses-{i:03d}", 2000, 1000)

    # Clear cache so we read the fresh overall (cache is allowed to be stale for
    # a few seconds, but it must never show a smaller number than before).
    _clear_cost_cache(api)
    _wait_for_overall(api)
    second = client.get("/api/jobs?limit=2")
    assert second.status_code == 200
    second_cost = second.json()["summary"]["cost"]

    assert second_cost["total_tokens"]["total"] >= first_cost["total_tokens"]["total"]
    assert second_cost["total_would_have_cost_usd"] >= first_cost["total_would_have_cost_usd"]

    # The limited list changed (only 2 rows returned) but total is the overall.
    assert second.json()["count"] == 2
    costs = client.get("/api/costs").json()["overall"]
    assert second_cost["total_tokens"]["total"] == costs["tokens"]["total"]
    assert second_cost["total_would_have_cost_usd"] == costs["would_have_cost_usd"]


def test_jobs_overview_uses_overall_cost_not_list_sum(store, api, client):
    _seed_many_jobs(store, 5)
    _clear_cost_cache(api)
    _wait_for_overall(api)

    overview = client.get("/api/jobs/overview?limit=1")
    assert overview.status_code == 200
    body = overview.json()
    assert body["count"] == 1

    costs = client.get("/api/costs").json()["overall"]
    cost = body["summary"]["cost"]
    assert cost["total_tokens"]["total"] == costs["tokens"]["total"]
    assert cost["total_would_have_cost_usd"] == costs["would_have_cost_usd"]
