"""The curator HTTP service: read endpoints, curate, and the token gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.catalog import Catalog, RefreshReport
from curator.server import JobQueue, create_app
from curator.store import Store, epoch_to_iso, utc_now_iso
from tests.curator_fakes import FakeHarness, init_worktree, local_route_row, seed_probe_ok, seed_route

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


def test_refresh_catalog_forwards_opencode_config_dir_and_proxy_url(store, tmp_path, monkeypatch):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    captured: dict[str, object] = {}

    def fake_refresh(
        self,
        *,
        opencode_client=None,
        opencode_cwd=None,
        online_provider_factory=None,
        http_get=None,
        engines=None,
        opencode_config_dir=None,
        proxy_url=None,
    ):
        captured["opencode_config_dir"] = opencode_config_dir
        captured["proxy_url"] = proxy_url
        return RefreshReport(inserted=0, updated=0, tombstoned=0, routes=0)

    monkeypatch.setattr(Catalog, "refresh", fake_refresh)
    monkeypatch.setenv("PROXY_URL", "http://host.docker.internal:11434")
    api = CuratorAPI(store, harness=FakeHarness(), opencode_config_dir=str(config_dir))
    report = api.refresh_catalog()
    assert report.routes == 0
    assert captured["opencode_config_dir"] == str(config_dir)
    assert captured["proxy_url"] == "http://host.docker.internal:11434"


def test_refresh_catalog_without_opencode_config_dir_does_not_touch_home(store, monkeypatch):
    captured: dict[str, object] = {}

    def fake_refresh(
        self,
        *,
        opencode_client=None,
        opencode_cwd=None,
        online_provider_factory=None,
        http_get=None,
        engines=None,
        opencode_config_dir=None,
        proxy_url=None,
    ):
        captured["opencode_config_dir"] = opencode_config_dir
        captured["proxy_url"] = proxy_url
        return RefreshReport(inserted=0, updated=0, tombstoned=0, routes=0)

    monkeypatch.setattr(Catalog, "refresh", fake_refresh)
    monkeypatch.delenv("PROXY_URL", raising=False)
    # Hermetic: CuratorAPI(store) with no opencode_config_dir never touches
    # ~/.config/opencode on the host.
    api = CuratorAPI(store, harness=FakeHarness())
    assert api.opencode_config_dir is None
    api.refresh_catalog()
    assert captured["opencode_config_dir"] is None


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


def test_jobs_endpoints_expose_turned_back(client, api, tmp_path):
    """GET /api/jobs and GET /api/jobs/{id} carry the worktree turned-back count."""
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(brief))
    row = api.store.fetchone("SELECT created_at FROM jobs WHERE id=?", (job_id,))
    for i in range(4):
        api.store.execute(
            "INSERT INTO reviews (job_id, round, decision, created_at) VALUES (?, ?, ?, ?)",
            (job_id, i + 1, "ai_issues_found", row["created_at"]),
        )

    listed = client.get("/api/jobs").json()["jobs"][0]
    assert listed["id"] == job_id
    assert listed["turned_back"] == 4, listed
    single = client.get(f"/api/jobs/{job_id}").json()
    assert single["turned_back"] == 4, single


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


# --- POST /api/jobs: run a brief on free models --------------------------------

import threading  # noqa: E402
import time  # noqa: E402


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def worktree(tmp_path, monkeypatch):
    root = tmp_path / "worktrees"
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    wt = root / "repo"
    init_worktree(wt)
    return wt


def job_client(api, tmp_path, runner):
    return TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))


def test_job_submission_is_off_until_worktree_roots_are_set(api, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.delenv("CURATOR_WORKTREE_ROOTS", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(tmp_path), "brief": "do it"})
    assert resp.status_code == 403
    assert "CURATOR_WORKTREE_ROOTS" in resp.json()["detail"]


def test_a_brief_is_queued_and_run_on_free_models_only(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    seen = []
    done = threading.Event()

    def runner(curator, request, job_id):
        seen.append((request, job_id))
        done.set()

    monkeypatch.chdir(tmp_path)  # the service's default brief dir is relative to its cwd
    client = TestClient(create_app(api, job_runner=runner, brief_dir="data/curator/briefs"))
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "Fix the tests.", "privacy": "dev"})
    assert resp.status_code == 202
    body = resp.json()
    assert body["links"]["events"] == f"/api/jobs/{body['job_id']}/events"
    assert done.wait(5)
    request, job_id = seen[0]
    assert job_id == body["job_id"]
    assert request.free_only is True and request.max_cost_microusd == 0
    assert request.worktree == str(worktree.resolve())
    assert request.requested_by == "http"
    assert Path(request.brief_path).is_absolute()  # the agent runs in the worktree
    brief_text = Path(request.brief_path).read_text(encoding="utf-8")
    assert brief_text.startswith("# Test job\n\nFix the tests.")
    assert "You may write only inside this job's worktree folder." in brief_text
    assert ".venv or node_modules" in brief_text
    assert client.get(f"/api/jobs/{job_id}").json()["worktree"] == str(worktree.resolve())


def test_plan_item_is_taken_at_submission(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    done = threading.Event()

    def runner(curator, request, job_id):
        done.set()

    monkeypatch.chdir(tmp_path)
    client = TestClient(create_app(api, job_runner=runner, brief_dir="data/curator/briefs"))
    resp = client.post(
        "/api/jobs",
        json={"title": "Test job", "worktree": str(worktree), "brief": "Fix the tests.",
              "plan_item": "Bug fixes"},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert done.wait(5)
    assert api.store.fetchone("SELECT plan_item FROM jobs WHERE id=?", (job_id,))[
        "plan_item"] == "Bug fixes"
    # A non-string plan_item is refused, the same as the other job fields.
    bad = client.post(
        "/api/jobs",
        json={"title": "Test job", "worktree": str(worktree), "brief": "Fix it.",
              "plan_item": 5},
    )
    assert bad.status_code == 422
    assert "plan_item" in bad.json()["detail"]


def test_a_brief_path_must_be_a_file_inside_the_worktree(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    (worktree / "BRIEF.md").write_text("brief", encoding="utf-8")
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    ran = threading.Event()
    client = job_client(api, tmp_path, lambda *_a: ran.set())
    ok = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief_path": "BRIEF.md"})
    assert ok.status_code == 202 and ok.json()["brief_path"] == str((worktree / "BRIEF.md").resolve())
    assert ran.wait(5)
    for bad in ("../../outside.md", str(tmp_path / "outside.md"), "missing.md"):
        resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief_path": bad})
        assert resp.status_code == 422, bad


@pytest.mark.parametrize(
    ("patch", "status", "fragment"),
    [
        ({"allow_paid": True}, 422, "CLI-only"),
        ({"free_only": False}, 422, "CLI-only"),
        ({"max_cost_microusd": 5}, 422, "CLI-only"),
        ({"shell": "rm -rf /"}, 422, "unknown job fields"),
        ({"brief": None}, 422, "exactly one"),
        ({"brief_path": "x.md"}, 422, "exactly one"),
        ({"kind": "nope"}, 422, "kind must be"),
        ({"privacy": "public"}, 422, "privacy"),
        ({"lane": "fast"}, 422, "lane"),
        ({"small_fix": "yes"}, 422, "small_fix"),
    ],
)
def test_job_submissions_are_validated(api, tmp_path, worktree, monkeypatch, patch, status, fragment):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    body = {"title": "Test job", "worktree": str(worktree), "brief": "Fix the tests.", **patch}
    body = {k: v for k, v in body.items() if not (k == "brief" and v is None)}
    resp = client.post("/api/jobs", json=body)
    assert resp.status_code == status
    assert fragment in resp.json()["detail"]


def test_a_worktree_outside_the_roots_is_refused(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(tmp_path), "brief": "x"})
    assert resp.status_code == 403
    escape = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree / ".." / ".."), "brief": "x"})
    assert escape.status_code == 403


def test_jobs_run_one_at_a_time_in_order(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    release = threading.Event()
    order, running, peak = [], [0], [0]
    lock = threading.Lock()

    def runner(_curator, _request, job_id):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        order.append(job_id)
        release.wait(5)
        with lock:
            running[0] -= 1

    client = job_client(api, tmp_path, runner)
    first = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "one"}).json()
    second = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "two"}).json()
    assert second["jobs_ahead"] == 1
    release.set()
    assert wait_for(lambda: len(order) == 2)
    assert order == [first["job_id"], second["job_id"]]
    assert peak[0] == 1


def test_a_crashed_run_ends_failed_not_queued(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)

    def runner(*_a):
        raise RuntimeError("harness vanished")

    client = job_client(api, tmp_path, runner)
    job_id = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "x"}).json()["job_id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] == "failed")
    events = client.get(f"/api/jobs/{job_id}/events").json()["events"]
    assert events[-1]["type"] == "FAILED" and events[-1]["payload"]["reason"] == "crashed"


def test_the_default_runner_goes_through_policy_selection(api, tmp_path, worktree, monkeypatch):
    # No routes in the catalog: the real runner selects, finds nothing free,
    # and fails without launching anything.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))
    job_id = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "x"}).json()["job_id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] == "failed")
    types = [e["type"] for e in client.get(f"/api/jobs/{job_id}/events").json()["events"]]
    assert "SELECTION" in types and types[-1] == "FAILED"
    assert getattr(api.harness, "runs", []) == []  # nothing was launched


def test_job_submission_needs_the_token_when_one_is_set(api, tmp_path, worktree, monkeypatch):
    monkeypatch.setenv("CURATOR_TOKEN", "s3cret")
    client = job_client(api, tmp_path, lambda *_a: None)
    assert client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "x"}).status_code == 401
    ok = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "x"},
                     headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 202


def test_jobs_a_restart_cut_off_run_again(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    ids = {}
    for name in ("running", "requested", "done", "gone"):
        tree = worktree if name != "gone" else tmp_path / "missing"
        ids[name] = api.supervisor.create_job(
            worktree=str(tree), brief_path=str(brief), kind="backend_agentic",
            lane=3, priority=3, privacy="dev", requested_by="test",
        )
    store.execute("UPDATE jobs SET state='running' WHERE id IN (?, ?)", (ids["running"], ids["gone"]))
    store.execute("UPDATE jobs SET state='done' WHERE id=?", (ids["done"],))
    store.execute(
        "INSERT INTO leases (resource_id, owner_id, fencing_token, expires_at, heartbeat_at) VALUES (?, ?, ?, ?, ?)",
        ("slot:account:free:1", ids["running"], "t", "2999-01-01T00:00:00+00:00", "2999-01-01T00:00:00+00:00"),
    )
    ran: list[str] = []

    def runner(_api, request, job_id):
        assert request.worktree == str(worktree) and request.kind == "backend_agentic"
        ran.append(job_id)

    with TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs")):
        assert wait_for(lambda: len(ran) == 2)
    assert ran == [ids["running"], ids["requested"]]
    assert store.fetchall("SELECT * FROM leases") == []
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (ids["gone"],))["state"] == "failed"
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (ids["done"],))["state"] == "done"


def test_a_job_can_be_cancelled_over_http(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    queued = api.supervisor.create_job(
        worktree=str(worktree), brief_path=str(brief), kind="backend_agentic",
        lane=3, priority=3, privacy="dev", requested_by="test",
    )
    running = api.supervisor.create_job(
        worktree=str(worktree), brief_path=str(brief), kind="backend_agentic",
        lane=3, priority=3, privacy="dev", requested_by="test",
    )
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (running,))
    client = job_client(api, tmp_path, lambda *_a: None)
    assert client.post(f"/api/jobs/{queued}/cancel").json() == {"job_id": queued, "state": "cancelled"}
    # The run was never live (no attempt process, no lease), so the cancel
    # finishes the job right away instead of leaving it 'cancelling'.
    assert client.post(f"/api/jobs/{running}/cancel").json() == {"job_id": running, "state": "cancelled"}
    assert client.post("/api/jobs/job_nope/cancel").status_code == 404


def test_a_cancel_cut_off_by_a_restart_ends_cancelled(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = api.supervisor.create_job(
        worktree=str(worktree), brief_path=str(brief), kind="backend_agentic",
        lane=3, priority=3, privacy="dev", requested_by="test",
    )
    store.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (job_id,))
    ran: list[str] = []
    with TestClient(create_app(api, job_runner=lambda _a, _r, jid: ran.append(jid), brief_dir=tmp_path / "briefs")):
        time.sleep(0.2)
    assert ran == []
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "cancelled"
    # The restart records the same terminal evidence the reconcile path does.
    types = [event["type"] for event in store.events(job_id)]
    assert types[-1] == "CANCELLED"
    attempt = store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert attempt is None or attempt["ended_at"] is not None


# ------------------------------------------------ stale cancelling over HTTP
def _seed_detached_cancelling(api, store, worktree, brief):
    """A job the server set running, whose run was then killed outside it."""
    job_id = api.supervisor.create_job(
        worktree=str(worktree), brief_path=str(brief), kind="backend_agentic",
        lane=3, priority=3, privacy="dev", requested_by="test",
    )
    store.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (job_id,))
    return job_id


def test_cancel_of_an_orphaned_cancelling_job_ends_cancelled(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = _seed_detached_cancelling(api, store, worktree, brief)
    client = job_client(api, tmp_path, lambda *_a: None)

    assert client.post(f"/api/jobs/{job_id}/cancel").json() == {"job_id": job_id, "state": "cancelled"}
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "cancelled"
    types = [event["type"] for event in store.events(job_id)]
    assert types[-1] == "CANCELLED"


def test_cancel_of_a_live_cancelling_job_stays_cancelling(api, store, tmp_path, worktree, monkeypatch):
    # A live attempt process can still poll the cancel itself: the endpoint
    # must not cancel it prematurely, only the sweep for dead runs does.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = _seed_detached_cancelling(api, store, worktree, brief)
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, result_class, started_at, process_group)"
        " VALUES (?,?,1,'running',?,?)",
        ("att_live", job_id, utc_now_iso(), str(os.getpgrp())),
    )
    client = job_client(api, tmp_path, lambda *_a: None)

    assert client.post(f"/api/jobs/{job_id}/cancel").json() == {"job_id": job_id, "state": "cancelling"}
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "cancelling"
    assert "CANCELLED" not in [event["type"] for event in store.events(job_id)]


def test_a_job_read_reconciles_an_orphaned_cancelling_job(api, store, tmp_path, worktree, monkeypatch):
    # A dashboard poll alone is enough to clear a job whose run was killed
    # outside the server, without waiting for the sweep or a restart.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    one = _seed_detached_cancelling(api, store, worktree, brief)
    two = _seed_detached_cancelling(api, store, worktree, brief)
    client = job_client(api, tmp_path, lambda *_a: None)

    assert client.get(f"/api/jobs/{one}").json()["state"] == "cancelled"
    assert client.get("/api/jobs").json()["count"] >= 2
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (one,))["state"] == "cancelled"
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (two,))["state"] == "cancelled"
    assert "CANCELLED" in [event["type"] for event in store.events(one)]


def test_the_reconcile_cancelling_endpoint_reports_what_it_cancelled(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = _seed_detached_cancelling(api, store, worktree, brief)
    store.execute("UPDATE jobs SET state='done' WHERE id=?", (job_id,))
    stuck = _seed_detached_cancelling(api, store, worktree, brief)
    client = job_client(api, tmp_path, lambda *_a: None)

    body = client.post("/api/jobs/reconcile-cancelling").json()
    assert body == {"reconciled": [stuck]}
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (stuck,))["state"] == "cancelled"


def test_a_crash_cannot_flip_a_cancelling_job_to_failed(api, store, tmp_path, worktree, monkeypatch):
    # A run crashed while a cancel was pending: the job must finish as
    # cancelled, never failed, and never stay stuck in 'cancelling'.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = _seed_detached_cancelling(api, store, worktree, brief)

    def runner(*_a):
        raise RuntimeError("harness vanished")

    client = job_client(api, tmp_path, runner)
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] == "cancelled")
    types = [event["type"] for event in store.events(job_id)]
    assert "FAILED" not in types and types[-1] == "CANCELLED"


def test_a_resumed_job_asks_for_the_model_it_asked_for(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = api.supervisor.create_job(
        worktree=str(worktree), brief_path=str(brief), kind="backend_agentic",
        lane=3, priority=3, privacy="dev", requested_by="test", requested_model="nvidia/z-ai/glm-5.3-flash",
    )
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    models: list = []
    with TestClient(create_app(api, job_runner=lambda _a, request, _j: models.append(request.model),
                               brief_dir=tmp_path / "briefs")):
        assert wait_for(lambda: models)
    assert models == ["nvidia/z-ai/glm-5.3-flash"]


def test_a_rejected_submission_writes_no_orphan_brief(api, tmp_path, worktree, monkeypatch):
    # Validation happens before the inline brief is written: a rejected
    # submission must not leave a brief file nobody will ever run.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    briefs = tmp_path / "briefs"
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "Fix the tests.", "kind": "nope"})
    assert resp.status_code == 422
    assert not briefs.exists() or not list(briefs.iterdir())
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "x", "lane": "fast"})
    assert resp.status_code == 422
    assert not briefs.exists() or not list(briefs.iterdir())


def test_a_resumed_job_keeps_its_caller_constraints(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = api.supervisor.create_job(
        worktree=str(worktree), brief_path=str(brief), kind="vision_research",
        lane=2, priority=1, privacy="dev", requested_by="test",
        min_context=200_000, needs_vision=True, small_fix=True, owner_scope="agy",
    )
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    seen: list = []
    with TestClient(create_app(api, job_runner=lambda _a, request, _j: seen.append(request),
                               brief_dir=tmp_path / "briefs")):
        assert wait_for(lambda: seen)
    request = seen[0]
    # A resumed run asks for the same thing the interrupted one did.
    assert request.min_context == 200_000
    assert request.needs_vision is True
    assert request.small_fix is True
    assert request.owner_scope == "agy"


def test_run_seconds_of_a_running_job_uses_the_injected_clock(store):
    from curator.api import CuratorAPI
    from curator.store import epoch_to_iso

    started = 1_764_720_000.0  # an exact epoch: no microsecond rounding
    api = CuratorAPI(store, harness=FakeHarness(), clock=lambda: started + 150.5)
    job_id = api.supervisor.create_job(worktree="/w", brief_path="/b")
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, started_at) VALUES ('att_1', ?, 1, ?)",
        (job_id, epoch_to_iso(started)),
    )
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    job = api.job(job_id)
    assert job is not None
    # The wall clock would have reported the real elapsed seconds, not 150.
    assert job["run_seconds"] == 150


# --- Phase 2: provider health, on-demand probing, event windowing -------------

def test_health_reports_the_review_backlog(client, store, api, tmp_path):
    body = client.get("/health").json()
    assert body["awaiting_review_count"] == 0
    assert body["oldest_unreviewed_age_s"] is None

    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(brief))
    store.execute(
        "UPDATE jobs SET state='awaiting_review', updated_at=? WHERE id=?", (utc_now_iso(), job_id)
    )
    body = client.get("/health").json()
    assert body["awaiting_review_count"] == 1
    assert body["oldest_unreviewed_age_s"] is not None


def test_provider_status_summarizes_routes_states_and_caveats(client, store):
    seed_route(store, "r_oc", provider_id="opencode", native_id="opencode/flint-40b-free",
               free=1, vision=0, context_tokens=131072)
    seed_probe_ok(store, "r_oc")
    seed_route(store, "r_nv", provider_id="nvidia", native_id="nvidia/z-ai/glm-5.3-flash",
               free=1, vision=1, context_tokens=128000)
    body = client.get("/api/provider-status").json()
    assert body["count"] == 2
    by_provider = {row["provider"]: row for row in body["providers"]}

    opencode = by_provider["opencode"]
    assert opencode["label"] == "OpenCode"
    assert opencode["total_routes"] == 1
    assert opencode["free_routes"] == 1
    assert opencode["paid_routes"] == 0
    assert opencode["states"]["ok"] == 1
    assert opencode["status"] == "ok"
    assert opencode["vision_caveat"] is None
    assert opencode["earliest_reset_at"] is None
    assert opencode["accounts"] == []

    nvidia = by_provider["nvidia"]
    assert nvidia["label"] == "NVIDIA NIM"
    assert nvidia["status"] == "unprobed"
    assert nvidia["vision_caveat"] is not None
    assert "attachment" in nvidia["vision_caveat"]


def test_provider_status_marks_degraded_and_exhausted(client, store):
    from curator.probes import PROBE_VERSION
    from curator.store import new_id

    def probe(route_id: str, state: str, reset_at: str | None = None) -> None:
        store.execute(
            "INSERT INTO probes (id, route_id, tier, started_at, latency_ms, state, error_code,"
            " sanitized_error, reset_at, request_class, probe_version)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (new_id("probe"), route_id, "tool_call", utc_now_iso(), 5, state, None, None,
             reset_at, "one_line_text", PROBE_VERSION),
        )

    seed_route(store, "slow", provider_id="groq", native_id="groq/llama-x", free=1)
    probe("slow", "rate_limited", reset_at=utc_now_iso())
    seed_route(store, "spent_a", provider_id="cohere", native_id="cohere/x", free=1)
    seed_route(store, "spent_b", provider_id="cohere", native_id="cohere/y", free=1)
    probe("spent_a", "quota_exhausted")
    probe("spent_b", "paid_only")

    by_provider = {row["provider"]: row for row in client.get("/api/provider-status").json()["providers"]}
    groq = by_provider["groq"]
    assert groq["status"] == "degraded"
    assert groq["states"]["rate_limited"] == 1
    assert groq["earliest_reset_at"] is not None
    cohere = by_provider["cohere"]
    assert cohere["status"] == "exhausted"
    assert cohere["states"]["quota_exhausted"] == 1
    assert cohere["states"]["paid_only"] == 1


def test_provider_status_lists_redacted_accounts(client, store, api):
    import json

    api.registry.ensure_provider("openrouter")
    api.registry.register_account("openrouter", label="primary", secret="sk-live-should-not-appear")
    seed_route(store, "r_or", provider_id="openrouter", native_id="openrouter/flint:free", free=1)
    body = client.get("/api/provider-status").json()
    row = next(item for item in body["providers"] if item["provider"] == "openrouter")
    assert len(row["accounts"]) == 1
    account = row["accounts"][0]
    assert account["label"] == "primary"
    assert account["active"] is True
    # The secret and its hash never reach the response, only the redacted status.
    assert "sk-live-should-not-appear" not in json.dumps(body)
    assert "credential_hash" not in json.dumps(body)


def test_track_record_includes_local_chat_models(client, store):
    """Local chat models always appear in track-record, even with 0 finished jobs;
    non-chat image models are excluded."""
    from curator.policy import NOT_A_CHAT_MODEL

    # A local chat route that has never run a Curator job.
    seed_route(
        store, "r_local_inkling", provider_id="local_proxy",
        native_id="alpaca-local/inkling-2-mini:nvfp4", free=1, access_type="local",
        privacy_class="local", context_tokens=131072, enabled=1, tombstoned=0,
    )
    # A local chat route that matches an existing track record would be tagged
    # is_local=True; here we only have routes, no attempts, so both appear as
    # zero-job rows.
    seed_route(
        store, "r_local_qwen", provider_id="local_proxy",
        native_id="alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL", free=1, access_type="local",
        privacy_class="local", context_tokens=32768, enabled=1, tombstoned=0,
    )
    # An image-gen local route must be excluded (NOT_A_CHAT_MODEL).
    seed_route(
        store, "r_local_qwen_image", provider_id="local_proxy",
        native_id="alpaca-local/Qwen-Image", free=1, access_type="local",
        privacy_class="local", context_tokens=131072, enabled=1, tombstoned=0,
    )
    assert NOT_A_CHAT_MODEL.search("Qwen-Image") is not None
    assert NOT_A_CHAT_MODEL.search("inkling-2-mini:nvfp4") is None
    assert NOT_A_CHAT_MODEL.search("Qwen4-35B-A3B-UD-Q4_K_XL") is None

    body = client.get("/api/track-record").json()
    models = {row["model"]: row for row in body["models"]}

    # Both local chat models appear as zero-job rows.
    assert models["inkling-2-mini:nvfp4"]["is_local"] is True
    assert models["inkling-2-mini:nvfp4"]["provider"] == "local_proxy"
    assert models["inkling-2-mini:nvfp4"]["context_tokens"] == 131072
    assert models["inkling-2-mini:nvfp4"]["jobs"] == 0
    assert models["inkling-2-mini:nvfp4"]["finished"] == 0
    assert models["inkling-2-mini:nvfp4"]["points"] == 0.0
    assert models["inkling-2-mini:nvfp4"]["expected_minutes_per_finished_job"] is None

    assert models["qwen4-35b-a3b-ud-q4_k_xl"]["is_local"] is True
    assert models["qwen4-35b-a3b-ud-q4_k_xl"]["context_tokens"] == 32768

    # The image model is excluded.
    assert "qwen-image" not in models


def test_provider_status_counts_unknown_for_unprobed_routes(client, store):
    """Unprobed routes increment states['unknown'] so sum(states) == total_routes."""
    seed_route(store, "r_unprobed", provider_id="local_proxy",
               native_id="alpaca-local/inkling-2-mini:nvfp4", free=1,
               privacy_class="local", context_tokens=131072, enabled=1, tombstoned=0)
    seed_route(store, "r_unprobed2", provider_id="local_proxy",
               native_id="alpaca-local/qwen3-30b--q4_k_m", free=1,
               privacy_class="local", context_tokens=32768, enabled=1, tombstoned=0)
    body = client.get("/api/provider-status").json()
    by_provider = {row["provider"]: row for row in body["providers"]}
    local = by_provider["local_proxy"]
    assert local["total_routes"] == 2
    assert local["states"]["unknown"] == 2
    assert sum(local["states"].values()) == 2


def probe_client(store, tmp_path, monkeypatch):
    """An API whose probes run through the fake harness, never the CLI."""
    from curator.api import default_probe_executor

    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    harness = FakeHarness(worktree=str(tmp_path))
    api = CuratorAPI(store, harness=harness, probe_executor=default_probe_executor(harness))
    return TestClient(create_app(api)), harness


def test_route_probe_returns_the_refreshed_health_row(store, tmp_path, monkeypatch):
    client, harness = probe_client(store, tmp_path, monkeypatch)
    seed_route(store, "r1", provider_id="opencode", native_id="opencode/flint-40b-free", free=1)
    resp = client.post("/api/routes/r1/probe")
    assert resp.status_code == 200
    body = resp.json()
    assert body["route_id"] == "r1"
    assert body["native_id"] == "opencode/flint-40b-free"
    assert body["probe"]["tier"] == "tool_call"
    assert harness.probes, "the probe ran through the harness"

    text = client.post("/api/routes/r1/probe", json={"tier": "text"})
    assert text.status_code == 200
    assert text.json()["probe"]["state"] == "ok"
    assert text.json()["text_state"] == "ok"

    both = client.post("/api/routes/r1/probe", json={"tier": "both"})
    assert both.status_code == 200
    assert both.json()["probe"]["tier"] == "both"

    assert client.post("/api/routes/nope/probe").status_code == 404
    assert client.post("/api/routes/r1/probe", json={"tier": "nope"}).status_code == 422


def test_route_probe_is_503_without_a_probe_runner(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setattr("curator.api.shutil.which", lambda _name: None)
    seed_route(store, "r1", provider_id="opencode", native_id="opencode/flint-40b-free", free=1)
    bare = CuratorAPI(store, harness=None)
    client = TestClient(create_app(bare))
    assert client.post("/api/routes/r1/probe").status_code == 503
    assert client.post("/api/probes/run").status_code == 503


def test_probes_run_probes_a_bounded_batch(store, tmp_path, monkeypatch):
    client, harness = probe_client(store, tmp_path, monkeypatch)
    seed_route(store, "r1", provider_id="opencode", native_id="opencode/flint-40b-free", free=1)
    seed_route(store, "r2", provider_id="opencode", native_id="opencode/iceman-free", free=1)
    resp = client.post("/api/probes/run", json={"limit": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["probed"] == 2
    assert len(body["results"]) == 2
    assert body["skipped"] == 0
    assert len(harness.probes) == 2
    assert client.post("/api/probes/run", json={"tier": "nope"}).status_code == 422
    assert client.post("/api/probes/run", json={"limit": "x"}).status_code == 422


def test_run_probe_sweep_refuses_an_overlap(api, store):
    seed_route(store, "r1", provider_id="opencode", native_id="opencode/flint-40b-free", free=1)
    assert api._probe_sweep_lock.acquire(blocking=False)
    try:
        busy = api.run_probe_sweep(limit=5)
        assert busy["busy"] is True
        assert busy["probed"] == 0
    finally:
        api._probe_sweep_lock.release()
    result = api.run_probe_sweep(limit=5)
    assert result.get("busy") is not True
    assert result["probed"] == 1


def test_run_probe_sweep_skips_local_routes_by_default(api, store):
    # Sweeping must not unload the active local model: local routes are
    # skipped unless include_local is set.
    local_row = local_route_row(LOCAL)
    seed_route(
        store,
        str(local_row["id"]),
        provider_id="local_proxy",
        native_id=LOCAL,
        privacy_class="local",
        free=1,
        access_type="local",
        tool_support=1,
        concurrency_group="local:single-gpu",
        context_tokens=131072,
        enabled=1,
        tombstoned=0,
    )
    seed_route(store, "r_hosted", provider_id="opencode", native_id="opencode/flint-40b-free", free=1)

    api.probes.executor = lambda *_args: SimpleNamespace(returncode=0, stdout="tooltest\n", stderr="")
    result = api.run_probe_sweep(limit=10)
    probed_ids = {str(row["route_id"]) for row in result["results"]}
    assert str(local_row["id"]) not in probed_ids
    assert "r_hosted" in probed_ids
    assert result["probed"] == 1

    # Opting in probes the local route too (the hosted one is no longer unknown).
    result2 = api.run_probe_sweep(limit=10, include_local=True)
    probed2 = {str(row["route_id"]) for row in result2["results"]}
    assert str(local_row["id"]) in probed2
    assert result2["probed"] == 1


def test_concurrent_local_probe_returns_409_when_slot_busy(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    from curator.api import default_probe_executor

    harness = FakeHarness(worktree=str(tmp_path))
    api = CuratorAPI(store, harness=harness, probe_executor=default_probe_executor(harness))
    client = TestClient(create_app(api))

    local_row = local_route_row(LOCAL)
    seed_route(
        store,
        str(local_row["id"]),
        provider_id="local_proxy",
        native_id=LOCAL,
        privacy_class="local",
        free=1,
        access_type="local",
        tool_support=1,
        concurrency_group="local:single-gpu",
        context_tokens=131072,
        enabled=1,
        tombstoned=0,
    )
    seed_probe_ok(store, str(local_row["id"]))

    # Hold the single-gpu lock as if another local probe is already running.
    lock = api._probe_lock_for("local:single-gpu")
    assert lock.acquire(blocking=False)
    try:
        resp = client.post(f"/api/routes/{local_row['id']}/probe")
        assert resp.status_code == 409, resp.json()
        assert "local single-gpu slot busy" in resp.json()["detail"]
    finally:
        lock.release()

    # With the lock released, the on-demand local probe runs on demand.
    resp = client.post(f"/api/routes/{local_row['id']}/probe")
    assert resp.status_code == 200, resp.json()


def test_events_support_limit_hide_heartbeats_and_incremental_cursor(client, api, tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(brief))
    api.store.append_event(job_id, "JOB_STARTED", {"a": 1})
    api.store.append_event(job_id, "HEARTBEAT", {"at": "one"})
    api.store.append_event(job_id, "THROTTLE_ROTATE", {"native_id": "a"})
    api.store.append_event(job_id, "HEARTBEAT", {"at": "two"})

    full = client.get(f"/api/jobs/{job_id}/events").json()
    assert [event["type"] for event in full["events"]] == [
        "JOB_STARTED", "HEARTBEAT", "THROTTLE_ROTATE", "HEARTBEAT",
    ]
    assert full["total_events"] == 4
    assert full["omitted_heartbeats"] == 0
    assert full["next_after"] == 4

    hidden = client.get(f"/api/jobs/{job_id}/events", params={"hide_heartbeats": "true"}).json()
    assert [event["type"] for event in hidden["events"]] == ["JOB_STARTED", "THROTTLE_ROTATE"]
    assert hidden["omitted_heartbeats"] == 2

    limited = client.get(f"/api/jobs/{job_id}/events", params={"limit": 2}).json()
    assert [event["type"] for event in limited["events"]] == ["JOB_STARTED", "HEARTBEAT"]
    assert limited["next_after"] == limited["events"][-1]["sequence"]

    later = client.get(f"/api/jobs/{job_id}/events", params={"after": 2}).json()
    assert [event["type"] for event in later["events"]] == ["THROTTLE_ROTATE", "HEARTBEAT"]


def test_curate_echoes_lane_and_enriches_ranked_candidates(client, store):
    seed_local_route(store)
    resp = client.post("/api/curate", json={"kind": "backend_agentic", "privacy": "private", "lane": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["lane"] == 5
    ranked = body["ranked"]
    assert [item["native_id"] for item in ranked] == [LOCAL]
    assert ranked[0]["context_tokens"] == 131072
    assert ranked[0]["vision"] is False
    assert ranked[0]["vision_caveat"] is None
    assert client.post("/api/curate", json={"lane": "fast"}).status_code == 422


def test_is_noise_event_filters_only_routine_ticks():
    from curator.store import is_noise_event

    assert is_noise_event({"type": "HEARTBEAT", "payload": {}}) is True
    assert is_noise_event({"type": "STALL_CHECK", "payload": {"ok": True}}) is True
    assert is_noise_event({"type": "STALL_CHECK", "payload": {"stalled": False}}) is True
    assert is_noise_event({"type": "STALL_CHECK", "payload": {"evidence": {"status": "ok"}}}) is True
    assert is_noise_event({"type": "STALL_CHECK", "payload": {"evidence": {"status": "stalled"}}}) is False
    assert is_noise_event({"type": "STALL_CHECK", "payload": {}}) is False
    assert is_noise_event({"type": "STALLED", "payload": {}}) is False
    assert is_noise_event({"type": "THROTTLE_ROTATE", "payload": {}}) is False
    assert is_noise_event({"type": "DONE", "payload": {}}) is False


# ------------------------------------------------------------------ priority queue dispatch


def test_job_queue_runs_lower_priority_first():
    order = []
    jq = JobQueue()
    jq.submit(lambda: order.append(5), lane=0, priority=5)
    jq.submit(lambda: order.append(1), lane=0, priority=1)
    jq.submit(lambda: order.append(3), lane=0, priority=3)
    jq.shutdown(wait=True)
    assert order == [1, 3, 5]


def test_job_queue_orders_by_lane_then_priority():
    order = []
    jq = JobQueue()
    jq.submit(lambda: order.append("lane3-p1"), lane=3, priority=1)
    jq.submit(lambda: order.append("lane0-p9"), lane=0, priority=9)
    jq.submit(lambda: order.append("lane1-p0"), lane=1, priority=0)
    jq.shutdown(wait=True)
    assert order == ["lane0-p9", "lane1-p0", "lane3-p1"]


# ------------------------------------------------------------------ reconcile-pushed endpoint


def test_reconcile_pushed_endpoint(client, store, monkeypatch):
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, created_at, updated_at)"
        " VALUES (?, 'awaiting_review', 'base', '/tmp/wt', 'private', ?, ?)",
        ("job_p", utc_now_iso(), utc_now_iso()),
    )
    captured = {}

    def fake_reconcile(self):
        captured["called"] = True
        return {"reconciled": 1, "checked": 1, "jobs": [{"job_id": "job_p", "commit": "abc1234", "remote_ref": "origin/main", "decision": "committed_and_pushed"}]}

    import curator.api as api_mod
    orig = api_mod.CuratorAPI.reconcile_pushed_jobs
    api_mod.CuratorAPI.reconcile_pushed_jobs = fake_reconcile
    try:
        res = client.post("/api/jobs/reconcile-pushed", json={})
    finally:
        api_mod.CuratorAPI.reconcile_pushed_jobs = orig
    assert res.status_code == 200
    assert res.json()["reconciled"] == 1
    assert captured.get("called") is True


# ------------------------------------------------------------------ ai-review endpoint


def test_ai_review_endpoint(client, store, monkeypatch):
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, created_at, updated_at)"
        " VALUES (?, 'awaiting_review', 'base', '/tmp/wt', 'private', ?, ?)",
        ("job_ai", utc_now_iso(), utc_now_iso()),
    )
    captured = {}

    def fake_ai_review(self, job_id, *, auto_fixup=True, max_fixup_rounds=2, on_queue_fixup=None):
        captured["job_id"] = job_id
        captured["auto_fixup"] = auto_fixup
        return {"status": "approved", "reviewer_model": "reviewer-x", "summary": "ok"}

    import curator.api as api_mod
    orig = api_mod.CuratorAPI.ai_review_job
    api_mod.CuratorAPI.ai_review_job = fake_ai_review
    try:
        res = client.post("/api/jobs/job_ai/ai-review", json={"title": "Test job", "auto_fixup": True})
    finally:
        api_mod.CuratorAPI.ai_review_job = orig
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "approved"
    assert captured["job_id"] == "job_ai"
    assert captured["auto_fixup"] is True


def test_ai_review_endpoint_missing_job(client):
    res = client.post("/api/jobs/no_such_job/ai-review", json={"title": "Test job", "auto_fixup": True})
    assert res.status_code == 404


def test_ai_review_endpoint_empty_body_defaults_auto_fixup_true(client, store, monkeypatch):
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, created_at, updated_at)"
        " VALUES (?, 'awaiting_review', 'base', '/tmp/wt', 'private', ?, ?)",
        ("job_ai_empty", utc_now_iso(), utc_now_iso()),
    )
    captured = {}

    def fake_ai_review(self, job_id, *, auto_fixup=True, max_fixup_rounds=2, on_queue_fixup=None):
        captured["auto_fixup"] = auto_fixup
        return {"status": "approved", "reviewer_model": "reviewer-x"}

    import curator.api as api_mod
    orig = api_mod.CuratorAPI.ai_review_job
    api_mod.CuratorAPI.ai_review_job = fake_ai_review
    try:
        # No JSON body at all: must not 422.
        res = client.post("/api/jobs/job_ai_empty/ai-review")
    finally:
        api_mod.CuratorAPI.ai_review_job = orig
    assert res.status_code == 200, res.text
    assert captured["auto_fixup"] is True


def test_auto_ai_review_on_job_completion(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.setenv("CURATOR_AUTO_AI_REVIEW", "1")
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do it\n")
    api.supervisor.create_job(worktree=str(worktree), brief_path=str(brief))

    captured = {}

    def fake_ai_review(self, job_id, *, auto_fixup=True, max_fixup_rounds=2, on_queue_fixup=None):
        captured["called"] = True
        captured["auto_fixup"] = auto_fixup
        return {"status": "approved"}

    import curator.api as api_mod
    orig = api_mod.CuratorAPI.ai_review_job
    api_mod.CuratorAPI.ai_review_job = fake_ai_review
    try:
        def runner(curator, request, job_id):
            curator.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
        app = create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs")
        test_client = TestClient(app)
        resp = test_client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "x"})
        assert resp.status_code == 202
        assert wait_for(lambda: captured.get("called") is True)
        assert captured["auto_fixup"] is True
    finally:
        api_mod.CuratorAPI.ai_review_job = orig


def test_sweep_auto_reviews_committed_and_pushed_job(api, tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_AUTO_AI_REVIEW", "1")
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    store = api.store
    job_id = "job_sweep_pushed"
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, created_at, updated_at)"
        " VALUES (?, 'done', 'base', '/tmp/wt', 'private', ?, ?)",
        (job_id, utc_now_iso(), utc_now_iso()),
    )
    r = utc_now_iso()
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?, 1, 'committed_and_pushed', ?, ?)",
        (job_id, json.dumps({"note": "pushed"}), r),
    )

    captured = {}

    def fake_ai_review(self, job_id, *, auto_fixup=True, max_fixup_rounds=2, on_queue_fixup=None):
        captured["called"] = True
        return {"status": "approved"}

    import curator.api as api_mod
    import curator.server as server_mod
    orig_ai = api_mod.CuratorAPI.ai_review_job
    api_mod.CuratorAPI.ai_review_job = fake_ai_review
    orig_select = server_mod.select_reviewer_route
    server_mod.select_reviewer_route = lambda c, j: {"native_id": "reviewer-x--q4_k_m", "id": "reviewer-x--q4_k_m"}
    try:
        monkeypatch.setattr(api, "refresh_catalog", lambda **kw: RefreshReport(0, 0, 0, 0))
        app = create_app(api)
        app.state.sweep_once()
        assert captured.get("called") is True
    finally:
        api_mod.CuratorAPI.ai_review_job = orig_ai
        server_mod.select_reviewer_route = orig_select


# --- queued state and parallel online execution ---------------------------------


def test_a_submitted_job_is_queued_and_reports_queued_over_http(api, tmp_path, worktree, monkeypatch):
    # Job A holds the worktree; job B for the same worktree must wait in the
    # queue, and both the 202 response and GET /api/jobs report 'queued'.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    release = threading.Event()
    a_started = threading.Event()

    def runner(curator, _request, job_id):
        curator.store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
        a_started.set()
        release.wait(5)
        curator.store.execute("UPDATE jobs SET state='done' WHERE id=?", (job_id,))

    client = job_client(api, tmp_path, runner)
    first = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "one", "privacy": "dev"})
    assert first.status_code == 202
    assert a_started.wait(5)
    second = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "two", "privacy": "dev"})
    assert second.status_code == 202
    body = second.json()
    assert body["state"] == "queued"
    assert body["jobs_ahead"] == 1
    fetched = client.get(f"/api/jobs/{body['job_id']}").json()
    assert fetched["state"] == "queued"
    listing = {row["id"]: row for row in client.get("/api/jobs").json()["jobs"]}
    assert listing[body["job_id"]]["state"] == "queued"
    # A queued job holds no leases and makes no attempts: those start only
    # when execution begins.
    assert api.store.fetchall("SELECT * FROM leases WHERE owner_id=?", (body["job_id"],)) == []
    assert api.store.fetchall("SELECT * FROM attempts WHERE job_id=?", (body["job_id"],)) == []
    release.set()
    assert wait_for(lambda: client.get(f"/api/jobs/{body['job_id']}").json()["state"] == "done")


def test_cancelling_a_queued_job_removes_it_and_it_never_starts(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    release = threading.Event()
    a_started = threading.Event()
    ran: list[str] = []
    ran_lock = threading.Lock()

    def runner(curator, _request, job_id):
        with ran_lock:
            ran.append(job_id)
        curator.store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
        a_started.set()
        release.wait(5)

    client = job_client(api, tmp_path, runner)
    first = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "one", "privacy": "dev"})
    assert first.status_code == 202
    assert a_started.wait(5)
    second = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "two", "privacy": "dev"}).json()
    queued_id = second["job_id"]
    assert client.get(f"/api/jobs/{queued_id}").json()["state"] == "queued"
    cancelled = client.post(f"/api/jobs/{queued_id}/cancel").json()
    assert cancelled == {"job_id": queued_id, "state": "cancelled"}
    release.set()
    assert wait_for(lambda: len(ran) == 1)
    time.sleep(0.2)  # give a wrongly-started worker time to show up
    with ran_lock:
        assert queued_id not in ran
    assert client.get(f"/api/jobs/{queued_id}").json()["state"] == "cancelled"
    assert api.store.fetchall("SELECT * FROM attempts WHERE job_id=?", (queued_id,)) == []


def test_two_online_jobs_on_different_worktrees_run_in_parallel(api, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    (root / "repo2").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    barrier = threading.Barrier(2, timeout=5)
    finished: list[str] = []

    def runner(_curator, _request, job_id):
        barrier.wait()  # both jobs must be inside their runner at once
        finished.append(job_id)

    client = job_client(api, tmp_path, runner)
    one = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo"), "brief": "one", "privacy": "dev"}).json()
    two = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo2"), "brief": "two", "privacy": "dev"}).json()
    assert wait_for(lambda: len(finished) == 2)
    assert sorted(finished) == sorted([one["job_id"], two["job_id"]])


def test_curator_max_active_jobs_env_caps_parallel_jobs(api, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    (root / "repo2").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    monkeypatch.setenv("CURATOR_MAX_ACTIVE_JOBS", "1")
    release = threading.Event()
    first_started = threading.Event()
    seen: list[str] = []
    running, peak = [0], [0]
    lock = threading.Lock()

    def runner(_curator, _request, job_id):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            seen.append(job_id)
        first_started.set()
        release.wait(5)
        with lock:
            running[0] -= 1

    client = job_client(api, tmp_path, runner)
    one = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo"), "brief": "one", "privacy": "dev"}).json()
    assert first_started.wait(5)
    two = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo2"), "brief": "two", "privacy": "dev"}).json()
    assert two["state"] == "queued"
    assert len(seen) == 1
    release.set()
    assert wait_for(lambda: len(seen) == 2)
    assert peak[0] == 1 and sorted(seen) == sorted([one["job_id"], two["job_id"]])


def test_local_jobs_stay_serialized_even_on_different_worktrees(api, tmp_path, monkeypatch):
    # privacy 'private' means local-only routes (policy), so both jobs are
    # gated on the single local GPU slot.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    (root / "repo2").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    release = threading.Event()
    first_started = threading.Event()
    running, peak = [0], [0]
    lock = threading.Lock()
    order: list[str] = []

    def runner(_curator, _request, job_id):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            order.append(job_id)
        first_started.set()
        release.wait(5)
        with lock:
            running[0] -= 1

    client = job_client(api, tmp_path, runner)
    one = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo"), "brief": "one", "privacy": "private"}).json()
    assert first_started.wait(5)
    two = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo2"), "brief": "two", "privacy": "private"}).json()
    assert client.get(f"/api/jobs/{two['job_id']}").json()["state"] == "queued"
    release.set()
    assert wait_for(lambda: peak[0] >= 1 and len(order) == 2)
    assert order == [one["job_id"], two["job_id"]]
    assert peak[0] == 1


def test_provider_group_capacity_queues_the_extra_job(api, store, tmp_path, monkeypatch):
    # One job per provider-account slot: the second job on the same account
    # waits in the queue until the first finishes.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    (root / "repo2").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    native = "testprov/cap-model--q4_k_m"
    seed_route(store, route_id="r-cap", provider_id="testprov", native_id=native,
               concurrency_group="account:testcap", privacy_class="hosted",
               free=1, tool_support=1, enabled=1, tombstoned=0)
    seed_probe_ok(store, "r-cap")
    api.leases.set_capacity("account:testcap", 1)
    release = threading.Event()
    first_started = threading.Event()

    def runner(curator, _request, job_id):
        # Mirror the real runner: execution start flips queued -> running.
        curator.store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
        first_started.set()
        release.wait(5)

    client = job_client(api, tmp_path, runner)
    one = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo"), "brief": "one",
                                         "privacy": "dev", "model": native})
    assert one.status_code == 202
    assert first_started.wait(5)
    two = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo2"), "brief": "two",
                                         "privacy": "dev", "model": native}).json()
    assert two["state"] == "queued"
    assert client.get(f"/api/jobs/{two['job_id']}").json()["state"] == "queued"
    release.set()
    assert wait_for(lambda: client.get(f"/api/jobs/{two['job_id']}").json()["state"] == "running")


def test_an_expired_provider_lease_does_not_block_a_new_job(api, store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    native = "testprov/cap-model--q4_k_m"
    seed_route(store, route_id="r-cap2", provider_id="testprov", native_id=native,
               concurrency_group="account:testcap", privacy_class="hosted",
               free=1, tool_support=1, enabled=1, tombstoned=0)
    seed_probe_ok(store, "r-cap2")
    api.leases.set_capacity("account:testcap", 1)
    # A lease row from a dead run: expired, so it holds no slot.
    store.execute(
        "INSERT INTO leases (resource_id, owner_id, fencing_token, expires_at, heartbeat_at)"
        " VALUES (?, ?, ?, ?, ?)",
        ("slot:account:testcap:1", "job_dead", "t", "2000-01-01T00:00:00+00:00", "2000-01-01T00:00:00+00:00"),
    )
    started = threading.Event()

    def runner(curator, _request, job_id):
        curator.store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
        started.set()

    client = job_client(api, tmp_path, runner)
    job = client.post("/api/jobs", json={"title": "Test job", "worktree": str(root / "repo"), "brief": "x",
                                         "privacy": "dev", "model": native}).json()
    assert started.wait(5)
    assert client.get(f"/api/jobs/{job['job_id']}").json()["state"] == "running"


def test_resume_picks_up_queued_and_legacy_requested_rows(api, store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    tree = tmp_path / "worktrees" / "repo"
    tree.mkdir(parents=True)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    ids = {}
    for name, state in (("queued", "queued"), ("legacy", "requested"), ("done", "done")):
        ids[name] = api.supervisor.create_job(
            worktree=str(tree), brief_path=str(brief), kind="backend_agentic",
            lane=3, priority=3, privacy="dev", requested_by="test",
        )
        store.execute("UPDATE jobs SET state=? WHERE id=?", (state, ids[name]))
    ran: list[str] = []

    def runner(_api, _request, job_id):
        ran.append(job_id)

    with TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs")):
        assert wait_for(lambda: len(ran) == 2)
    assert sorted(ran) == sorted([ids["queued"], ids["legacy"]])
def _seed_overview_job(api, tmp_path, name: str = "brief.md") -> str:
    brief = tmp_path / name
    brief.write_text(f"# {name}\n", encoding="utf-8")
    return api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(brief))


def _set_state(api, job_id: str, state: str) -> None:
    api.store.execute(
        "UPDATE jobs SET state=?, updated_at=? WHERE id=?", (state, utc_now_iso(), job_id)
    )


def _write_report(tmp_path, job_id: str, payload: str) -> None:
    report_dir = tmp_path / ".curator-reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir / f"{job_id}.json").write_text(payload, encoding="utf-8")


def test_overview_lists_recent_jobs_with_the_operator_fields(client, api, tmp_path):
    job_id = _seed_overview_job(api, tmp_path)
    body = client.get("/api/jobs/overview").json()
    assert body["count"] == 1
    entry = body["jobs"][0]
    assert entry["id"] == job_id
    for key in (
        "id", "state", "model", "requested_by", "worktree", "brief",
        "created_at", "updated_at", "run_seconds", "attempts", "commits",
        "last_commit", "report_exists", "report_summary", "is_local_model", "log_tail",
    ):
        assert key in entry, key
    assert entry["brief"] == "brief.md"
    assert entry["report_exists"] is False
    assert entry["report_summary"] is None
    assert entry["is_local_model"] is False
    assert entry["log_tail"] == []


def test_overview_is_bounded_and_newest_activity_first(client, api, tmp_path):
    ids = [_seed_overview_job(api, tmp_path, f"brief{i}.md") for i in range(3)]
    _set_state(api, ids[0], "done")  # touched last: updated_at moves forward
    body = client.get("/api/jobs/overview", params={"limit": 2}).json()
    assert body["count"] == 2
    # ids[0] has the newest updated_at; ids[2] was created after ids[1].
    assert [job["id"] for job in body["jobs"]] == [ids[0], ids[2]]
    assert len(client.get("/api/jobs/overview").json()["jobs"]) == 3


def test_overview_filters_active_only_and_state(client, api, tmp_path):
    running = _seed_overview_job(api, tmp_path, "a.md")
    _set_state(api, running, "running")
    done = _seed_overview_job(api, tmp_path, "b.md")
    _set_state(api, done, "done")

    active = client.get("/api/jobs/overview", params={"active_only": "true"}).json()
    assert [job["id"] for job in active["jobs"]] == [running]
    only_done = client.get("/api/jobs/overview", params={"state": "done"}).json()
    assert [job["id"] for job in only_done["jobs"]] == [done]
    assert client.get("/api/jobs/overview", params={"state": "nope"}).json()["count"] == 0


def test_overview_summarises_the_worker_report(client, api, tmp_path):
    job_id = _seed_overview_job(api, tmp_path)
    _write_report(tmp_path, job_id, json.dumps({
        "commit_sha": "abc123",
        "test_counts": {"pytest": 7},
        "checklist": [{"item": "a", "status": "done", "evidence": "x"}],
        "files_changed": ["curator/api.py"],
        "remaining_issues": ["one left"],
        "ended_because": "complete",
    }))
    entry = client.get("/api/jobs/overview").json()["jobs"][0]
    assert entry["report_exists"] is True
    assert entry["report_summary"] == {
        "commit_sha": "abc123",
        "test_counts": {"pytest": 7},
        "files_changed": ["curator/api.py"],
        "remaining_issues": ["one left"],
        "ended_because": "complete",
    }
    # The per-job status carries the full report content, checklist included.
    status = client.get(f"/api/jobs/{job_id}/status").json()
    assert status["report"]["checklist"][0]["item"] == "a"
    assert status["report"]["commit_sha"] == "abc123"


def test_a_malformed_report_is_reported_not_a_server_error(client, api, tmp_path):
    job_id = _seed_overview_job(api, tmp_path)
    _write_report(tmp_path, job_id, "{not json")
    response = client.get("/api/jobs/overview")
    assert response.status_code == 200
    entry = response.json()["jobs"][0]
    assert entry["report_exists"] is True
    assert entry["report_summary"] is None
    assert client.get(f"/api/jobs/{job_id}/status").json()["report"] is None


def test_the_overview_creates_no_directories(client, api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _seed_overview_job(api, tmp_path)
    assert client.get("/api/jobs/overview").status_code == 200
    assert not (tmp_path / "data").exists()


def _insert_attempt(api, job_id: str, attempt_id: str, attempt_number: int) -> None:
    api.store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at)"
        " VALUES (?, ?, NULL, ?, ?, NULL)",
        (attempt_id, job_id, attempt_number, utc_now_iso()),
    )


def _write_attempt_log(tmp_path, job_id: str, attempt_id: str, text: str) -> None:
    attempts_dir = tmp_path / "data" / "curator" / "jobs" / job_id / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    (attempts_dir / f"{attempt_id}.log").write_text(text, encoding="utf-8")


def test_log_tail_is_bounded_and_redacted(client, api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    job_id = _seed_overview_job(api, tmp_path)
    lines = [f"line {i}" for i in range(249)]
    lines.append("Bearer abcdefgh123456789 token=sk-12345678901234567890")
    _insert_attempt(api, job_id, "attempt_one", 1)
    _write_attempt_log(tmp_path, job_id, "attempt_one", "\n".join(lines) + "\n")

    tail = client.get("/api/jobs/overview").json()["jobs"][0]["log_tail"]
    assert len(tail) == 20  # the default bound
    assert tail[0] == "line 230"
    assert tail[-2] == "line 248"

    capped = client.get("/api/jobs/overview", params={"log_lines": 500}).json()["jobs"][0]["log_tail"]
    assert len(capped) == 200  # LOG_TAIL_MAX caps even an oversized request

    secret = client.get("/api/jobs/overview", params={"log_lines": 200}).json()["jobs"][0]["log_tail"]
    assert secret[-1].count("[redacted]") == 2
    assert "abcdefgh123456789" not in secret[-1]
    assert "sk-12345678901234567890" not in secret[-1]


def test_log_tail_reads_only_the_newest_attempt(client, api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    job_id = _seed_overview_job(api, tmp_path)
    _insert_attempt(api, job_id, "attempt_old", 1)
    _write_attempt_log(tmp_path, job_id, "attempt_old", "old attempt\n")
    _insert_attempt(api, job_id, "attempt_new", 2)
    _write_attempt_log(tmp_path, job_id, "attempt_new", "new attempt\n")
    tail = client.get("/api/jobs/overview").json()["jobs"][0]["log_tail"]
    assert tail == ["new attempt"]


def test_is_local_model_flags_local_routes(client, api, tmp_path):
    job_id = _seed_overview_job(api, tmp_path)
    seed_route(api.store, "r_local", provider_id="local_proxy", native_id="alpaca-local/qwen3-30b--q4_k_m")
    seed_route(api.store, "r_free", provider_id="opencode", native_id="opencode/flint-40b-free")
    api.store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at)"
        " VALUES (?, ?, ?, 1, ?, NULL)",
        ("attempt_local", job_id, "r_local", utc_now_iso()),
    )
    entry = client.get("/api/jobs/overview").json()["jobs"][0]
    assert entry["model"] == "alpaca-local/qwen3-30b--q4_k_m"
    assert entry["is_local_model"] is True

    api.store.execute("UPDATE attempts SET route_id='r_free' WHERE id='attempt_local'")
    entry = client.get("/api/jobs/overview").json()["jobs"][0]
    assert entry["is_local_model"] is False


def test_status_of_an_unknown_job_is_404(client):
    assert client.get("/api/jobs/job_missing/status").status_code == 404


def test_the_monitoring_routes_require_the_token(api, monkeypatch):
    monkeypatch.setenv("CURATOR_TOKEN", "s3cret")
    client = TestClient(create_app(api))
    assert client.get("/api/jobs/overview").status_code == 401
    assert client.get("/api/jobs/job_x/status").status_code == 401
    ok = client.get("/api/jobs/overview", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert ok.json()["count"] == 0


def test_job_submission_accepts_explicit_title_with_plain_brief(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    seen = {}
    done = threading.Event()

    def runner(_curator, request, job_id):
        seen["request"] = request
        seen["job_id"] = job_id
        done.set()

    client = job_client(api, tmp_path, runner)
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "title": "Fix the widget", "brief": "Do the work.\n"})
    assert resp.status_code == 202
    body = resp.json()
    assert body["title"] == "Fix the widget"
    assert done.wait(5)
    request = seen["request"]
    brief_text = Path(request.brief_path).read_text(encoding="utf-8")
    assert brief_text.startswith("# Fix the widget\n\n")
    assert "Do the work." in brief_text
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["title"] == "Fix the widget"


def test_job_submission_accepts_heading_in_brief(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    done = threading.Event()
    client = job_client(api, tmp_path, lambda *_a: done.set())
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "# Headed brief\n\nDetails here.\n"})
    assert resp.status_code == 202
    body = resp.json()
    assert body["title"] == "Headed brief"
    assert done.wait(5)
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["title"] == "Headed brief"


def test_job_submission_rejects_missing_or_bad_title(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)

    resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "plain brief with no heading"})
    assert resp.status_code == 422
    assert "title" in resp.json()["detail"].lower()
    assert "# Heading" in resp.json()["detail"]

    resp = client.post("/api/jobs", json={"worktree": str(worktree), "title": "job_abc123def456", "brief": "Do it"})
    assert resp.status_code == 422
    assert "job_<hex>" in resp.json()["detail"]

    resp = client.post("/api/jobs", json={"worktree": str(worktree), "title": "ab", "brief": "Do it"})
    assert resp.status_code == 422
    assert "title" in resp.json()["detail"].lower()

    # brief_path with no heading and no title is also rejected
    (worktree / "PLAIN.md").write_text("no heading here\njust text\n", encoding="utf-8")
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief_path": "PLAIN.md"})
    assert resp.status_code == 422
    assert "title" in resp.json()["detail"].lower()


def test_job_submission_accepts_title_with_plain_brief_path(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    done = threading.Event()
    client = job_client(api, tmp_path, lambda *_a: done.set())
    (worktree / "PLAIN2.md").write_text("plain brief without heading\n", encoding="utf-8")
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "title": "Path supplied title", "brief_path": "PLAIN2.md"})
    assert resp.status_code == 202
    body = resp.json()
    assert body["title"] == "Path supplied title"
    assert done.wait(5)
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["title"] == "Path supplied title"


def test_explicit_title_wins_over_brief_heading(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)

    # brief text with its own heading plus an explicit title
    resp = client.post(
        "/api/jobs",
        json={"worktree": str(worktree), "title": "Explicit title", "brief": "# Existing Heading\n\nBody.\n"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["title"] == "Explicit title"
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["title"] == "Explicit title"

    # brief_path with its own heading plus an explicit title
    (worktree / "HEADED.md").write_text("# Existing Heading\n\nBody.\n", encoding="utf-8")
    resp = client.post(
        "/api/jobs",
        json={"worktree": str(worktree), "title": "Explicit path title", "brief_path": "HEADED.md"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["title"] == "Explicit path title"
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["title"] == "Explicit path title"


def test_multiline_explicit_title_is_collapsed(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    seen = {}
    done = threading.Event()

    def runner(_curator, request, job_id):
        seen["request"] = request
        done.set()

    client = job_client(api, tmp_path, runner)
    resp = client.post(
        "/api/jobs",
        json={"worktree": str(worktree), "title": "Fix\t the\n\n  widget ", "brief": "Do the work.\n"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["title"] == "Fix the widget"
    assert done.wait(5)
    brief_text = Path(seen["request"].brief_path).read_text(encoding="utf-8")
    assert brief_text.startswith("# Fix the widget\n\n")
    assert "\t" not in brief_text.split("\n", 1)[0]
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["title"] == "Fix the widget"


def test_queued_job_fallback_reports_worktree_busy(tmp_path):
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, title, brief_path, worktree, branch, harness, state, priority, lane, kind,"
        " branch_generation, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("job_running", "Running job", "/tmp/a.md", str(tmp_path / "wt"), "curator/a", "opencode", "running", 1, 1,
         "backend_agentic", 1, now, now),
    )
    store.execute(
        "INSERT INTO jobs (id, title, brief_path, worktree, branch, harness, state, priority, lane, kind,"
        " branch_generation, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("job_waiting", "Waiting job", "/tmp/b.md", str(tmp_path / "wt"), "curator/b", "opencode", "queued", 1, 1,
         "backend_agentic", 1, now, now),
    )
    rows = {row["id"]: row for row in api.jobs(limit=10)}
    waiting = rows["job_waiting"]
    assert waiting["wait_reason"] == "worktree busy"
    assert waiting["queued_reason"] == "worktree busy"
    assert waiting["queued_reason_code"] == "worktree_busy"
    assert waiting["queued_blocking_job_id"] == "job_running"
    assert waiting["queued_blocking_title"] == "Running job"
    assert waiting["queue_position"] == 1
    assert waiting["queued_details"]["worktree"] == str(tmp_path / "wt")
    assert waiting["queued_details"]["blocking_job_id"] == "job_running"
    store.close()


def test_non_queued_job_has_no_queued_reason_fields(tmp_path):
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, title, brief_path, worktree, branch, harness, state, priority, lane, kind,"
        " branch_generation, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("job_done", "Done job", "/tmp/a.md", str(tmp_path / "wt"), "curator/a", "opencode", "done", 1, 1,
         "backend_agentic", 1, now, now),
    )
    row = api.job("job_done")
    assert row is not None
    assert row["wait_reason"] is None
    assert row["queued_reason"] is None
    assert row["queued_reason_code"] is None
    assert row["queued_blocking_job_id"] is None
    assert row["queued_blocking_title"] is None
    assert row["queue_position"] is None
    assert row["queued_details"] is None
    store.close()


def test_dispatcher_reports_max_active_and_provider_capacity(tmp_path):
    from curator.scheduler import JobDispatcher, LeaseManager, QueueEntry

    store = Store(tmp_path / "curator.db")
    leases = LeaseManager(store)
    leases.set_capacity("account:openrouter", 1)
    dispatcher = JobDispatcher(leases=leases, local_cap=1, max_active=1, rescan_s=0)

    # Fake active entry to consume max_active.
    active = QueueEntry(job_id="job_active", fn=lambda: None, lane=1, priority=1, seq=999, is_local=False, group="account:openrouter", groups=("account:openrouter",))
    with dispatcher._lock:
        dispatcher._active[123] = active
        dispatcher._queued.append(QueueEntry(job_id="job_cap", fn=lambda: None, lane=1, priority=1, seq=1, is_local=False, group="account:openrouter", groups=("account:openrouter",)))
    reason = dispatcher.queued_reason("job_cap")
    assert reason is not None
    assert reason["code"] == "max_active_limit"
    assert reason["reason"] == "active job cap reached"
    assert reason["details"]["max_active"] == 1

    # Remove active cap pressure but make provider capacity full.
    with dispatcher._lock:
        dispatcher._active.clear()
        dispatcher._max_active = 0
        # Hold the only slot.
        leases.acquire("account:openrouter", "other_job")
    reason = dispatcher.queued_reason("job_cap")
    assert reason is not None
    assert reason["code"] == "provider_capacity"
    assert reason["reason"] == "provider capacity full"
    assert "account:openrouter" in reason["details"]["busy_groups"]
    store.close()


def test_backfill_attempt_tokens_does_not_double_provider_prefix(tmp_path):
    store = Store(tmp_path / "curator.db")

    class DetailHarness(FakeHarness):
        def session_detail(self, session_id, *, cwd):
            return {
                "tokens": {
                    "input": 10,
                    "output": 20,
                    "reasoning": 0,
                    "cache": {"read": 0, "write": 0},
                }
            }

    api = CuratorAPI(store, harness=DetailHarness(worktree=str(tmp_path)))
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, title, brief_path, worktree, branch, harness, state, priority, lane, kind,"
        " branch_generation, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("job1", "t", "/tmp/a.md", str(tmp_path), "curator/a", "opencode", "done", 1, 1,
         "backend_agentic", 1, now, now),
    )
    seed_route(
        store,
        "route_openrouter_qwen",
        provider_id="openrouter",
        native_id="openrouter/qwen/qwen3.6-plus:free",
        free=0,
        privacy_class="hosted_paid",
        access_type="paid_api",
        tool_support=1,
        enabled=1,
        tombstoned=0,
        price_in_microusd=1000,
        price_out_microusd=2000,
    )
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, session_id, result_class)"
        " VALUES (?,?,?,?,?,?,?)",
        ("att1", "job1", "route_openrouter_qwen", 1, now, "sess-1", "finished"),
    )

    result = api.backfill_attempt_tokens(limit=10)
    assert result["updated"] == 1
    row = store.fetchone("SELECT estimated_cost_source FROM attempts WHERE id='att1'")
    assert row is not None
    assert row["estimated_cost_source"] == "openrouter/qwen/qwen3.6-plus:free"
    assert not row["estimated_cost_source"].startswith("openrouter/openrouter/")
    store.close()


def test_a_job_parked_by_the_watchdog_runs_again_by_itself(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    briefs = []

    def runner(curator, request, job_id):
        briefs.append((request.requested_by, Path(request.brief_path).read_text(encoding="utf-8")))
        curator.store.execute("UPDATE jobs SET state='needs_human' WHERE id=?", (job_id,))
        curator.supervisor.emit(job_id, "JOB_NEEDS_HUMAN", {"job_id": job_id, "reason": "no progress for 1800s"})

    app = create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs")
    client = TestClient(app)
    job_id = client.post(
        "/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "Build all of it.", "privacy": "dev"}
    ).json()["job_id"]
    assert wait_for(lambda: len(briefs) == 1 and api.job(job_id)["state"] == "needs_human")
    real = api.clock
    monkeypatch.setattr(api, "clock", lambda: real() + 120)
    assert wait_for(lambda: app.state.self_recovery_once()["continued"] == [job_id])
    assert wait_for(lambda: len(briefs) == 2)
    who, text = briefs[1]
    assert who == "self-recovery"
    assert "Build all of it." in text and "no progress for 1800s" in text
    # Turned off, it leaves the job for a person.
    monkeypatch.setenv("CURATOR_SELF_RECOVERY", "0")
    monkeypatch.setattr(api, "clock", lambda: real() + 9000)
    assert app.state.self_recovery_once() == {"continued": [], "asked": [], "reviews": []}


def _stopped_job(store, tmp_path, job_id, reason, index):
    """Insert a failed job with a valid worktree and brief, stopped by the watchdog."""
    worktree = tmp_path / f"wt{index}"
    from tests.curator_fakes import init_worktree
    init_worktree(worktree)
    brief = tmp_path / f"brief{index}.md"
    brief.write_text(f"# Job {job_id}\n\nDo thing {index}.\n", encoding="utf-8")
    now_iso = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, worktree, kind, lane, priority, privacy, state, brief_path, created_at, updated_at)"
        " VALUES (?, ?, 'backend_agentic', 3, 2, 'dev', 'failed', ?, ?, ?)",
        (job_id, str(worktree), str(brief), now_iso, now_iso),
    )
    store.append_event(job_id, "FAILED", {"job_id": job_id, "reason": reason})


def test_self_recovery_batches_continued_jobs(api, tmp_path, monkeypatch):
    """A restart does not launch every historical time-limit failure at once."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    app = create_app(api, brief_dir=tmp_path / "briefs")
    real = api.clock
    monkeypatch.setattr(api, "clock", lambda: real() + 120)
    for i in range(5):
        _stopped_job(api.store, tmp_path, f"batch_job_{i}", "no progress for 1800s", i)
    # Default batch size is 3: only 3 of 5 eligible jobs are continued on the first pass.
    result = app.state.self_recovery_once()
    assert len(result["continued"]) == 3, result
    assert len(result["asked"]) == 0
    # The other 2 stay stopped; on the next pass they are continued.
    result2 = app.state.self_recovery_once()
    assert len(result2["continued"]) == 2, result2


def test_self_recovery_batch_size_env(api, tmp_path, monkeypatch):
    """CURATOR_RECOVERY_BATCH_SIZE bounds the continued jobs per pass."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_RECOVERY_BATCH_SIZE", "2")
    app = create_app(api, brief_dir=tmp_path / "briefs")
    real = api.clock
    monkeypatch.setattr(api, "clock", lambda: real() + 120)
    for i in range(4):
        _stopped_job(api.store, tmp_path, f"env_batch_job_{i}", "no progress for 1800s", i)
    result = app.state.self_recovery_once()
    assert len(result["continued"]) == 2, result


def test_self_recovery_batch_size_minimum_one(api, tmp_path, monkeypatch):
    """A bogus batch size falls back to 1: never zero, never unbounded."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_RECOVERY_BATCH_SIZE", "not-a-number")
    app = create_app(api, brief_dir=tmp_path / "briefs")
    real = api.clock
    monkeypatch.setattr(api, "clock", lambda: real() + 120)
    _stopped_job(api.store, tmp_path, "one_job", "no progress for 1800s", 0)
    result = app.state.self_recovery_once()
    assert len(result["continued"]) == 1, result


@pytest.mark.parametrize("retry_after_s", [30.0, 0.0])
def test_a_requeued_job_waits_out_its_retry_time(api, tmp_path, worktree, monkeypatch, retry_after_s):
    """Every route cooling down: running the job again at once would spin forever."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    timers: list[float] = []
    runs: list[str] = []
    ran_twice, timer_set = threading.Event(), threading.Event()

    class FakeTimer:
        daemon = False

        def __init__(self, seconds, _fn, args=()):
            timers.append(seconds)

        def start(self):
            timer_set.set()

    def runner(_curator, _request, job_id):
        runs.append(job_id)
        if len(runs) > 1:
            ran_twice.set()
            return SimpleNamespace(status="done", result={})
        return SimpleNamespace(status="requeued", result={"retry_after_s": retry_after_s})

    monkeypatch.setattr("curator.server.threading.Timer", FakeTimer)
    client = job_client(api, tmp_path, runner)
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree), "brief": "do it"})
    assert resp.status_code == 202
    if retry_after_s:
        assert timer_set.wait(5)
        assert not ran_twice.wait(0.3)
        assert timers == [30.0]
    else:
        assert ran_twice.wait(10)
        assert timers == []


# --- /api/costs and /api/costs.csv ----------------------------------------------

def _seed_attempts_with_costs(store: Store, job_id: str, route_id: str, base_time: float):
    """Helper to seed attempts with varying token counts for a session."""

    from curator.store import epoch_to_iso, new_id

    # Attempt 1: initial tokens
    t1 = base_time
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, route_id, 1, "sess_1", epoch_to_iso(t1),
         0, 1000, 500, 0, 0, 0)
    )
    # Attempt 2: growing tokens (same session)
    t2 = base_time + 3600
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, route_id, 2, "sess_1", epoch_to_iso(t2),
         0, 3000, 1500, 0, 0, 0)
    )
    # Attempt 3: another session
    t3 = base_time + 7200
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, route_id, 3, "sess_2", epoch_to_iso(t3),
         0, 500, 250, 0, 0, 0)
    )


def _seed_priced_route(store: Store, route_id: str, provider_id: str, native_id: str,
                       price_in: int, price_out: int) -> None:
    """Seed a route with pricing, including provider and model."""
    from tests.curator_fakes import seed_route
    seed_route(store, route_id, provider_id=provider_id, native_id=native_id,
               free=0, price_in_microusd=price_in, price_out_microusd=price_out,
               price_cache_read_microusd=5000, price_cache_write_microusd=10000,
               price_observed_at="2025-01-01T00:00:00+00:00", tombstoned=0,
               display_name=native_id.split("/")[-1], context_tokens=131072,
               context_provenance="card", tool_support=1, vision=0, modalities_json='["text"]',
               card_json="{}", last_seen_at="2025-01-01T00:00:00+00:00", enabled=1)


def test_costs_endpoint_overall(client, store, api):
    """GET /api/costs returns overall totals."""
    _seed_priced_route(store, "route_priced", "openrouter", "openrouter/qwen3-30b-a3b", 20000, 60000)
    job_id = "job_costs_1"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    base_time = 1735689600.0  # 2025-01-01
    _seed_attempts_with_costs(store, job_id, "route_priced", base_time)

    resp = client.get("/api/costs")
    assert resp.status_code == 200
    data = resp.json()
    assert "overall" in data
    assert "rows" in data
    assert "series" in data
    assert "coverage" in data

    overall = data["overall"]
    assert overall["paid_usd"] == 0.0
    assert overall["would_have_cost_usd"] > 0
    assert overall["saved_usd"] == overall["would_have_cost_usd"]
    assert overall["attempts"] == 3
    assert overall["jobs"] == 1


def test_costs_endpoint_group_by_model(client, store, api):
    """GET /api/costs?group=model returns per-model breakdown."""
    _seed_priced_route(store, "route_a", "openrouter", "openrouter/model-a", 20000, 60000)
    _seed_priced_route(store, "route_b", "openrouter", "openrouter/model-b", 30000, 90000)
    job_id = "job_costs_2"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    base_time = 1735689600.0
    _seed_attempts_with_costs(store, job_id, "route_a", base_time)
    from curator.store import epoch_to_iso, new_id
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_b", 4, "sess_3", epoch_to_iso(base_time + 10800),
         0, 1000, 500, 0, 0, 0)
    )

    resp = client.get("/api/costs", params={"group": "model"})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["rows"]) == 2
    assert data["rows"][0]["group"] in ("openrouter/model-a", "openrouter/model-b")
    assert data["rows"][1]["group"] in ("openrouter/model-a", "openrouter/model-b")


def test_costs_endpoint_group_by_day(client, store, api):
    """GET /api/costs?group=day returns daily breakdown sorted by date."""
    _seed_priced_route(store, "route_day", "openrouter", "openrouter/model-day", 20000, 60000)
    job_id = "job_costs_day"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    from curator.store import new_id
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_day", 1, "sess_1", "2025-01-01T10:00:00+00:00",
         0, 1000, 500, 0, 0, 0)
    )
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_day", 2, "sess_1", "2025-01-02T10:00:00+00:00",
         0, 2000, 1000, 0, 0, 0)
    )

    resp = client.get("/api/costs", params={"group": "day"})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["rows"]) == 2
    assert data["rows"][0]["group"] == "2025-01-01"
    assert data["rows"][1]["group"] == "2025-01-02"


def test_costs_endpoint_group_by_week(client, store, api):
    """GET /api/costs?group=week returns weekly breakdown (weeks start Monday)."""
    _seed_priced_route(store, "route_week", "openrouter", "openrouter/model-week", 20000, 60000)
    job_id = "job_costs_week"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    from curator.store import new_id
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_week", 1, "sess_1", "2025-01-01T10:00:00+00:00",
         0, 1000, 500, 0, 0, 0)
    )
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_week", 2, "sess_1", "2025-01-06T10:00:00+00:00",
         0, 2000, 1000, 0, 0, 0)
    )

    resp = client.get("/api/costs", params={"group": "week"})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["rows"]) == 2
    assert data["rows"][0]["group"] == "2024-12-30"
    assert data["rows"][1]["group"] == "2025-01-06"


def test_costs_endpoint_filters(client, store, api, tmp_path):
    """GET /api/costs with model, provider, project, from, to filters."""
    _seed_priced_route(store, "route_f1", "openrouter", "openrouter/model-f1", 20000, 60000)
    _seed_priced_route(store, "route_f2", "nvidia", "nvidia/model-f2", 20000, 60000)
    from curator.store import new_id
    from tests.curator_fakes import init_worktree

    wt1 = init_worktree(tmp_path / "repo1")
    wt2 = init_worktree(tmp_path / "repo2")

    job1 = "job_f1"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job1, wt1, "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job1, "route_f1", 1, "sess_1", "2025-01-01T10:00:00+00:00",
         0, 1000, 500, 0, 0, 0)
    )

    job2 = "job_f2"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job2, wt2, "backend_agentic", "done", "2025-01-02T00:00:00+00:00", "2025-01-02T00:00:00+00:00")
    )
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job2, "route_f2", 1, "sess_2", "2025-01-02T10:00:00+00:00",
         0, 2000, 1000, 0, 0, 0)
    )

    resp = client.get("/api/costs", params={"model": "openrouter/model-f1"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"]["attempts"] == 1

    resp = client.get("/api/costs", params={"provider": "nvidia"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"]["attempts"] == 1

    resp = client.get("/api/costs", params={"project": "repo1"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"]["attempts"] == 1

    resp = client.get("/api/costs", params={"from": "2025-01-02", "to": "2025-01-02"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"]["attempts"] == 1


def test_costs_endpoint_invalid_group(client, store, api):
    """GET /api/costs with invalid group returns 422."""
    resp = client.get("/api/costs", params={"group": "invalid"})
    assert resp.status_code == 422
    assert "group must be one of" in resp.json()["detail"]


def test_costs_csv_endpoint(client, store, api):
    """GET /api/costs.csv returns CSV with escaped formula cells."""
    _seed_priced_route(store, "route_csv", "openrouter", "openrouter/model-csv", 20000, 60000)
    job_id = "job_csv"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    from curator.store import new_id
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_csv", 1, "sess_1", "2025-01-01T10:00:00+00:00",
         0, 1000, 500, 0, 0, 0)
    )

    resp = client.get("/api/costs.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "text/csv; charset=utf-8"
    assert "attachment; filename=costs.csv" in resp.headers["content-disposition"]
    content = resp.text
    assert "overall" in content
    assert "paid_usd" in content
    assert "would_have_cost_usd" in content


def test_cost_microusd_is_zero_for_free_routes(client, store, api):
    """cost_microusd should be 0 for free routes (actual spend is $0)."""
    from curator.store import epoch_to_iso, new_id
    from tests.curator_fakes import seed_route

    seed_route(store, "route_free", provider_id="openrouter", native_id="openrouter/free-model",
               free=1, price_in_microusd=None, price_out_microusd=None,
               context_tokens=131072, enabled=1, tombstoned=0)
    seed_probe_ok(store, "route_free")

    job_id = "job_cost_microusd"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    base_time = 1735689600.0
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_free", 1, "sess_1", epoch_to_iso(base_time),
         0, 1000, 500, 0, 0, 0)
    )

    resp = client.get("/api/costs")
    assert resp.status_code == 200
    data = resp.json()
    # Free routes: actual paid cost should be 0
    assert data["overall"]["paid_usd"] == 0.0
    # Would-have cost may be 0/None if no commercial pricing is available for the model
    # (free routes without observed paid equivalents are "unpriced")
    # This test documents the current behavior
    assert data["overall"]["would_have_cost_usd"] >= 0


def test_cost_microusd_paid_route_schema_support(client, store, api):
    """Schema supports recording actual cost_microusd for paid routes."""
    from curator.store import epoch_to_iso, new_id
    from tests.curator_fakes import seed_route

    seed_route(store, "route_paid", provider_id="openrouter", native_id="openrouter/paid-model",
               free=0, price_in_microusd=20000, price_out_microusd=60000,
               price_cache_read_microusd=5000, price_cache_write_microusd=10000,
               context_tokens=131072, enabled=1, tombstoned=0)
    seed_probe_ok(store, "route_paid")

    job_id = "job_paid_cost"
    store.execute(
        """INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (job_id, "/tmp/wt", "backend_agentic", "done", "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00")
    )
    base_time = 1735689600.0
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (new_id("att"), job_id, "route_paid", 1, "sess_1", epoch_to_iso(base_time),
         50, 1000, 500, 0, 0, 0)
    )

    resp = client.get("/api/costs")
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"]["paid_usd"] == 0.00005
    assert data["overall"]["would_have_cost_usd"] > 0
    assert data["overall"]["saved_usd"] == data["overall"]["would_have_cost_usd"] - data["overall"]["paid_usd"]


def test_the_sweep_shrinks_old_choices_and_health_tells_the_size(api, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setattr(api, "refresh_catalog", lambda **kw: RefreshReport(0, 0, 0, 0))
    api.store.execute(
        "INSERT INTO selections (id, request_metadata_json, policy_version, scoring_version, ranked_json, excluded_json, created_at)"
        " VALUES ('old', '{}', 'p', 's', '[{\"route_id\": \"r\", \"native_id\": \"m\"}]', '[]', ?)",
        (utc_now_iso(),),
    )
    app = create_app(api)
    app.state.sweep_once()
    row = api.store.fetchone("SELECT ranked_json, shrunk_at FROM selections WHERE id='old'")
    assert json.loads(row["ranked_json"])["v"] == 2 and row["shrunk_at"]
    with TestClient(app) as client:
        assert client.get("/health").json()["database"]["size_bytes"] > 0
        assert client.get("/api/database").json()["largest_tables"]


def test_a_restart_closes_the_attempts_whose_process_died(api, store, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("do the thing", encoding="utf-8")
    job_id = _seed_detached_cancelling(api, store, worktree, brief)
    store.execute("UPDATE jobs SET state='done' WHERE id=?", (job_id,))
    store.execute("DELETE FROM job_events WHERE job_id=?", (job_id,))
    for number, start in ((1, "10:00"), (2, "12:00")):
        store.execute(
            "INSERT INTO attempts (id, job_id, attempt_number, result_class, started_at) VALUES (?,?,?,'running',?)",
            (f"att_{number}", job_id, number, f"2026-12-20T{start}:00+00:00"),
        )
    for number, moment in enumerate(("10:01", "10:40", "12:05"), start=1):
        store.execute(
            "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at) VALUES (?,?,'COMMIT','{}',?)",
            (job_id, number, f"2026-12-20T{moment}:00+00:00"),
        )

    job_client(api, tmp_path, lambda *_a: None).app.state.resume_interrupted()

    rows = store.fetchall("SELECT ended_at, result_class FROM attempts WHERE job_id=? ORDER BY attempt_number", (job_id,))
    assert [row["ended_at"][11:16] for row in rows] == ["10:40", "12:05"]
    assert {row["result_class"] for row in rows} == {"maintenance_stop"}


def test_a_start_frees_the_reviews_of_the_run_before_it(store, tmp_path):
    """Two finished jobs waited up to an hour for a reviewer that died with the restart (Dec 2026)."""
    now = "2026-12-24T10:00:00+00:00"
    store.execute("INSERT INTO jobs (id, state, created_at, updated_at) VALUES ('j','awaiting_review',?,?)", (now, now))
    assert store.acquire_review_lock("j", "review:of-the-old-process")
    api = CuratorAPI(store, harness=FakeHarness())
    with TestClient(create_app(api, brief_dir=tmp_path / "briefs")):
        assert store.is_review_locked("j") == (False, None)


def test_a_slow_review_holds_up_no_other(api, tmp_path, monkeypatch):
    """Five finished jobs waited behind one reviewer that took a quarter of an hour."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_AUTO_AI_REVIEW", "1")
    release, asked = threading.Event(), []

    def slow(job_id, **_options):
        asked.append(job_id)
        release.wait(20)
        return {"status": "reviewer_failed"}

    monkeypatch.setattr(api, "ai_review_job", slow)
    app = create_app(api, brief_dir=tmp_path / "briefs")
    old = epoch_to_iso(time.time() - 3600)
    for name in ("job_one", "job_two"):
        folder = tmp_path / name
        folder.mkdir()
        api.store.execute(
            "INSERT INTO jobs (id, state, worktree, privacy, brief_path, created_at, updated_at)"
            " VALUES (?, 'awaiting_review', ?, 'dev', '', ?, ?)", (name, str(folder), old, old))
        api.store.append_event(name, "ATTEMPT_STARTED", {})
    try:
        app.state.self_recovery_once()
        app.state.self_recovery_once()
        assert wait_for(lambda: sorted(asked) == ["job_one", "job_two"])
        assert app.state.self_recovery_once()["reviews"] == [], "nothing is reviewed twice"
    finally:
        release.set()


def test_send_back_from_landing_resets_watchdog_and_promotes_priority(api, store, tmp_path, worktree, monkeypatch):
    """A nearly-merged job sent back by landing CI gets a fresh watchdog budget and priority 1."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief = tmp_path / "brief.md"
    brief.write_text("# Feature\n\nOriginal brief.", encoding="utf-8")
    now_iso = utc_now_iso()
    job_id = "job_land_bounce"
    store.execute(
        "INSERT INTO jobs (id, worktree, kind, lane, priority, privacy, state, brief_path, created_at, updated_at)"
        " VALUES (?, ?, 'backend_agentic', 3, 2, 'dev', 'done', ?, ?, ?)",
        (job_id, str(worktree), str(brief), now_iso, now_iso),
    )
    store.append_event(job_id, "JOB_STARTED", {"worktree": str(worktree)})
    app = create_app(api, brief_dir=tmp_path / "briefs")
    submitted: list[tuple[int, int, str]] = []

    def fake_submit(_fn, *, lane, priority, job_id="", **_kw):
        submitted.append((lane, priority, job_id))

    monkeypatch.setattr(app.state.jobs_pool, "submit", fake_submit)
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    app.state.lander.send_back(job, "the checks failed twice", ["run npm run gen:theme-css"])

    updated = store.fetchone("SELECT state, priority FROM jobs WHERE id=?", (job_id,))
    assert updated["state"] == "queued"
    assert updated["priority"] == 1
    assert submitted == [(3, 1, job_id)]
    ev = store.fetchone(
        "SELECT type, payload_json FROM job_events WHERE job_id=? ORDER BY sequence DESC LIMIT 1",
        (job_id,),
    )
    assert ev["type"] == "LANDING_FIXUP_QUEUED"
    from curator.self_recovery import restart_sequence
    assert restart_sequence(store, job_id) > 0


def _seed_job(store, job_id, state="done"):
    now_iso = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, worktree, kind, lane, priority, privacy, state, brief_path, created_at, updated_at)"
        " VALUES (?, '', 'backend_agentic', 3, 2, 'dev', ?, '', ?, ?)",
        (job_id, state, now_iso, now_iso),
    )


def test_mechanical_plan_and_going_live_stops_never_ask_a_person(store, api, tmp_path, monkeypatch):
    """A plan item put aside and a deploy that never went live are mechanical records, never person questions."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    app = create_app(api, brief_dir=tmp_path / "briefs")
    _seed_job(store, "job_plan")
    _seed_job(store, "job_live")
    store.execute(
        "INSERT INTO landings (job_id, sha, state, repo, queued_at, updated_at) VALUES (?, ?, 'merged', ?, ?, ?)",
        ("job_live", "abc123", "someone/thing", utc_now_iso(), utc_now_iso()),
    )

    app.state.planner.tell(
        "job_plan", "The plan item \"thing\" did not move in 2 jobs; it is put aside until its text changes.")
    app.state.goer.tell("someone/thing", "abc123 could not be put live, 3 times: boom")

    for job_id in ("job_plan", "job_live"):
        types = [event["type"] for event in store.events(job_id)]
        assert "JOB_NEEDS_HUMAN" not in types
    aside = next(event for event in store.events("job_plan") if event["type"] == "PLAN_ITEM_ASIDE")
    assert aside["payload"]["needs_human"] is False
    stuck = next(event for event in store.events("job_live") if event["type"] == "GOING_LIVE_STUCK")
    assert stuck["payload"]["needs_human"] is False
    assert "JOB_NEEDS_HUMAN" not in [event["type"] for event in store.events("job_live")]
    # The job keeps its own state: a done job is not parked by a failed live check.
    assert store.fetchone("SELECT state FROM jobs WHERE id='job_live'")["state"] == "done"


def test_landing_genuine_approval_parks_the_job_but_mechanical_stop_recovers(store, api, tmp_path, monkeypatch):
    """Only the genuine safety/merge approvals ask a person; ordinary landing stops fail recoverably."""
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    app = create_app(api, brief_dir=tmp_path / "briefs")
    _seed_job(store, "job_genuine")
    _seed_job(store, "job_mechanical")

    app.state.lander.needs_person(
        "job_genuine",
        "Approved, but it cannot land by itself: it shares no history with the base: please look at it and merge it",
        True,
    )
    app.state.lander.needs_person(
        "job_mechanical",
        "Approved, but it cannot land by itself: its checks do not finish",
        False,
    )

    genuine = store.fetchone("SELECT state FROM jobs WHERE id='job_genuine'")
    assert genuine["state"] == "needs_human"
    ask = next(event for event in store.events("job_genuine") if event["type"] == "JOB_NEEDS_HUMAN")
    assert ask["payload"]["needs_human"] is True
    mechanical = store.fetchone("SELECT state FROM jobs WHERE id='job_mechanical'")
    assert mechanical["state"] == "failed"
    stop = next(event for event in store.events("job_mechanical") if event["type"] == "FAILED")
    assert stop["payload"]["needs_human"] is False
