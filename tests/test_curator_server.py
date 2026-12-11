"""The curator HTTP service: read endpoints, curate, and the token gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, local_route_row, seed_probe_ok, seed_route

LOCAL = "qwen3-30b--q4_k_m"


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


def seed_local_route(store: Store) -> dict:
    row = local_route_row(LOCAL)
    seed_route(store, str(row["id"]), provider_id="local_proxy", native_id=LOCAL,
               privacy_class="local", free=1, access_type="local", tool_support=1,
               concurrency_group="account:local_proxy", context_tokens=131072, enabled=1, tombstoned=0)
    seed_probe_ok(store, str(row["id"]))
    return row


def test_health_is_open_and_reports_the_service(client, store):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "alpaca-curator"
    assert body["auth"] is False
    assert body["db"] == str(store.path)


def test_routes_and_route_health_list_the_catalog(client, store):
    seed_local_route(store)
    routes = client.get("/api/routes").json()
    assert routes["count"] == 1
    assert routes["routes"][0]["native_id"] == LOCAL
    health = client.get("/api/route-health").json()
    assert health["count"] == 1
    row = health["routes"][0]
    assert row["native_id"] == LOCAL
    assert row["job_eligible"] is True


def test_curate_ranks_without_launching_anything(client, store, api):
    seed_local_route(store)
    response = client.post("/api/curate", json={"kind": "backend_agentic", "privacy": "private"})
    assert response.status_code == 200
    ranked = response.json()["ranked"]
    assert [item["native_id"] for item in ranked] == [LOCAL]
    assert client.get("/api/jobs").json()["count"] == 0


def test_curate_rejects_unknown_fields_and_bad_bodies(client):
    response = client.post("/api/curate", json={"kind": "backend_agentic", "spend": 10})
    assert response.status_code == 422
    assert "spend" in response.json()["detail"]
    assert client.post("/api/curate", json=["not", "an", "object"]).status_code == 422
    bad = client.post("/api/curate", content=b"{nope", headers={"Content-Type": "application/json"})
    assert bad.status_code == 422


def test_jobs_and_events_are_served_from_the_store(client, api, tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(brief))
    api.store.append_event(job_id, "JOB_STARTED", {"worktree": str(tmp_path)})
    api.store.append_event(job_id, "THROTTLE_ROTATE", {"native_id": "a", "classification": "capacity_limited"})

    jobs = client.get("/api/jobs").json()
    assert jobs["count"] == 1
    assert jobs["jobs"][0]["id"] == job_id
    assert client.get(f"/api/jobs/{job_id}").json()["id"] == job_id
    events = client.get(f"/api/jobs/{job_id}/events").json()
    assert [event["type"] for event in events["events"]] == ["JOB_STARTED", "THROTTLE_ROTATE"]
    first = events["events"][0]["sequence"]
    later = client.get(f"/api/jobs/{job_id}/events", params={"after": first}).json()
    assert [event["type"] for event in later["events"]] == ["THROTTLE_ROTATE"]


def test_missing_jobs_are_404(client):
    assert client.get("/api/jobs/job_missing").status_code == 404
    assert client.get("/api/jobs/job_missing/events").status_code == 404


def test_a_configured_token_guards_everything_but_health(api, monkeypatch):
    monkeypatch.setenv("CURATOR_TOKEN", "s3cret")
    client = TestClient(create_app(api))
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["auth"] is True
    assert client.get("/api/routes").status_code == 401
    assert client.get("/api/routes", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/routes", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_the_cli_has_a_serve_command(monkeypatch, tmp_path):
    from curator import __main__ as cli

    called: dict = {}

    def fake_serve(host, port, *, store):
        called.update(host=host, port=port, db=str(store.path))

    monkeypatch.setattr("curator.server.serve", fake_serve)
    db = tmp_path / "c.db"
    assert cli.main(["--db", str(db), "serve", "--host", "0.0.0.0", "--port", "11999"]) == 0
    assert called == {"host": "0.0.0.0", "port": 11999, "db": str(Path(db))}
