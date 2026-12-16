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
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    return root / "repo"


def job_client(api, tmp_path, runner):
    return TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))


def test_job_submission_is_off_until_worktree_roots_are_set(api, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.delenv("CURATOR_WORKTREE_ROOTS", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post("/api/jobs", json={"worktree": str(tmp_path), "brief": "do it"})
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
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "Fix the tests.", "privacy": "dev"})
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
    assert Path(request.brief_path).read_text(encoding="utf-8") == "Fix the tests."
    assert client.get(f"/api/jobs/{job_id}").json()["worktree"] == str(worktree.resolve())


def test_a_brief_path_must_be_a_file_inside_the_worktree(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    (worktree / "BRIEF.md").write_text("brief", encoding="utf-8")
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    ran = threading.Event()
    client = job_client(api, tmp_path, lambda *_a: ran.set())
    ok = client.post("/api/jobs", json={"worktree": str(worktree), "brief_path": "BRIEF.md"})
    assert ok.status_code == 202 and ok.json()["brief_path"] == str((worktree / "BRIEF.md").resolve())
    assert ran.wait(5)
    for bad in ("../../outside.md", str(tmp_path / "outside.md"), "missing.md"):
        resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief_path": bad})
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
    body = {"worktree": str(worktree), "brief": "Fix the tests.", **patch}
    body = {k: v for k, v in body.items() if not (k == "brief" and v is None)}
    resp = client.post("/api/jobs", json=body)
    assert resp.status_code == status
    assert fragment in resp.json()["detail"]


def test_a_worktree_outside_the_roots_is_refused(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post("/api/jobs", json={"worktree": str(tmp_path), "brief": "x"})
    assert resp.status_code == 403
    escape = client.post("/api/jobs", json={"worktree": str(worktree / ".." / ".."), "brief": "x"})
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
    first = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "one"}).json()
    second = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "two"}).json()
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
    job_id = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "x"}).json()["job_id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] == "failed")
    events = client.get(f"/api/jobs/{job_id}/events").json()["events"]
    assert events[-1]["type"] == "FAILED" and events[-1]["payload"]["reason"] == "crashed"


def test_the_default_runner_goes_through_policy_selection(api, tmp_path, worktree, monkeypatch):
    # No routes in the catalog: the real runner selects, finds nothing free,
    # and fails without launching anything.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))
    job_id = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "x"}).json()["job_id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] == "failed")
    types = [e["type"] for e in client.get(f"/api/jobs/{job_id}/events").json()["events"]]
    assert "SELECTION" in types and types[-1] == "FAILED"
    assert getattr(api.harness, "runs", []) == []  # nothing was launched


def test_job_submission_needs_the_token_when_one_is_set(api, tmp_path, worktree, monkeypatch):
    monkeypatch.setenv("CURATOR_TOKEN", "s3cret")
    client = job_client(api, tmp_path, lambda *_a: None)
    assert client.post("/api/jobs", json={"worktree": str(worktree), "brief": "x"}).status_code == 401
    ok = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "x"},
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
    assert client.post(f"/api/jobs/{running}/cancel").json()["state"] == "cancelling"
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
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "Fix the tests.", "kind": "nope"})
    assert resp.status_code == 422
    assert not briefs.exists() or not list(briefs.iterdir())
    resp = client.post("/api/jobs", json={"worktree": str(worktree), "brief": "x", "lane": "fast"})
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
