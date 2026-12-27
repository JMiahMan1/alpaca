"""HTTP surface for session notifications: auth, CRUD, validation, and the
deterministic delivery hooks. Every route is bearer-protected when a token is
configured; the fake harness stands in for OpenCode so no CLI or socket is
touched.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store, epoch_to_iso
from tests.curator_fakes import FakeHarness

TOKEN = "test-curator-token"

NEW_ROUTES = [
    ("post", "/api/reminders"),
    ("get", "/api/reminders"),
    ("get", "/api/reminders/rem_missing"),
    ("delete", "/api/reminders/rem_missing"),
    ("post", "/api/jobs/job_missing/reminders"),
    ("post", "/api/subscriptions"),
    ("get", "/api/subscriptions"),
    ("get", "/api/subscriptions/sub_missing"),
    ("patch", "/api/subscriptions/sub_missing"),
    ("delete", "/api/subscriptions/sub_missing"),
]


@pytest.fixture()
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture()
def fake():
    return FakeHarness(worktree="/w")


@pytest.fixture()
def api(store, fake):
    return CuratorAPI(store, harness=fake)


@pytest.fixture()
def client(api, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    return TestClient(create_app(api))


def make_job_row(store: Store, job_id: str = "job_1") -> None:
    store.execute(
        "INSERT INTO jobs (id, created_at, updated_at, kind, state, worktree)"
        " VALUES (?,?,?,?,?,?)",
        (job_id, "2026-01-01T00:00:00.000000+00:00", "2026-01-01T00:00:00.000000+00:00",
         "fix", "running", "/w"),
    )


# ------------------------------------------------------------------- auth
def test_every_new_route_requires_a_token(api, monkeypatch):
    monkeypatch.setenv("CURATOR_TOKEN", TOKEN)
    client = TestClient(create_app(api))
    for method, path in NEW_ROUTES:
        kwargs = {"json": {}} if method in ("post", "patch") else {}
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 401, f"{method} {path} answered {response.status_code}"
    # With the token the same routes are reachable (validation errors aside).
    headers = {"Authorization": f"Bearer {TOKEN}"}
    assert client.get("/api/reminders", headers=headers).status_code == 200
    assert client.get("/api/subscriptions", headers=headers).status_code == 200
    response = client.post(
        "/api/reminders", headers=headers,
        json={"harness": "opencode", "session_id": "s", "text": "t"},
    )
    assert response.status_code == 201
    assert client.get("/health").status_code == 200  # health stays open


# -------------------------------------------------------------- reminders
def test_reminder_crud_over_http(client, store):
    response = client.post(
        "/api/reminders",
        json={"harness": "opencode", "session_id": "ses_main", "text": "ping", "cwd": "/w"},
    )
    assert response.status_code == 201
    created = response.json()
    reminder_id = created["id"]
    assert created["status"] == "pending" and created["delivery"] == "queue"
    assert created["resume"] == 1 and created["source"] == "api"

    listing = client.get("/api/reminders", params={"session_id": "ses_main"}).json()
    assert listing["count"] == 1 and listing["reminders"][0]["id"] == reminder_id

    fetched = client.get(f"/api/reminders/{reminder_id}")
    assert fetched.status_code == 200 and fetched.json()["text"] == "ping"
    assert client.get("/api/reminders/rem_missing").status_code == 404

    deleted = client.delete(f"/api/reminders/{reminder_id}")
    assert deleted.status_code == 200 and deleted.json()["status"] == "cancelled"
    # Cancelling again is idempotent.
    again = client.delete(f"/api/reminders/{reminder_id}")
    assert again.status_code == 200 and again.json()["status"] == "cancelled"
    assert client.delete("/api/reminders/rem_missing").status_code == 404


def test_delete_delivering_or_delivered_is_conflict(client, store):
    from curator.store import utc_now_iso

    response = client.post(
        "/api/reminders",
        json={"harness": "opencode", "session_id": "s", "text": "t", "due_at": utc_now_iso()},
    )
    reminder_id = response.json()["id"]
    store.claim_due_reminders(epoch_to_iso(time.time() + 60), 10)
    assert client.delete(f"/api/reminders/{reminder_id}").status_code == 409
    store.mark_reminder_delivered(reminder_id, utc_now_iso())
    assert client.delete(f"/api/reminders/{reminder_id}").status_code == 409


def test_idempotent_duplicate_post(client):
    body = {
        "harness": "opencode", "session_id": "s", "text": "t",
        "idempotency_key": "once-only",
    }
    first = client.post("/api/reminders", json=body)
    second = client.post("/api/reminders", json=body)
    assert first.status_code == 201 and second.status_code == 200
    assert first.json()["id"] == second.json()["id"]
    assert client.get("/api/reminders").json()["count"] == 1


def test_due_defaults_and_delay(client):
    immediate = client.post(
        "/api/reminders", json={"harness": "opencode", "session_id": "s", "text": "t"}
    ).json()
    later = client.post(
        "/api/reminders",
        json={"harness": "opencode", "session_id": "s", "text": "t", "delay_s": 120},
    ).json()
    from curator.store import iso_to_epoch

    assert abs(iso_to_epoch(immediate["due_at"]) - time.time()) < 30
    assert abs(iso_to_epoch(later["due_at"]) - time.time() - 120) < 30


def test_reminder_validation_rejects_bad_input(client):
    bad_bodies = [
        {},  # nothing required
        {"harness": "opencode", "text": "t"},  # no session_id
        {"harness": "opencode", "session_id": "s"},  # no text
        {"harness": "bogus", "session_id": "s", "text": "t"},
        {"harness": "opencode", "session_id": "s", "text": "t", "delivery": "telepathy"},
        {"harness": "opencode", "session_id": "s", "text": "t", "repeat_s": 5},
        {"harness": "opencode", "session_id": "s", "text": "t", "unexpected": 1},
        {"harness": "opencode", "session_id": "s", "text": "t", "metadata": "not-an-object"},
        {"harness": "opencode", "session_id": "s", "text": "x" * 4001},
        {"harness": "opencode", "session_id": "s", "text": "t", "due_at": "yesterday"},
        {"harness": "opencode", "session_id": "s", "text": "t", "delay_s": "soon"},
        {"harness": "opencode", "session_id": "s", "text": "t", "resume": "yes"},
    ]
    for body in bad_bodies:
        assert client.post("/api/reminders", json=body).status_code == 422, body
    # repeat_until must be after due_at.
    response = client.post(
        "/api/reminders",
        json={
            "harness": "opencode", "session_id": "s", "text": "t",
            "due_at": "2030-01-01T00:00:00+00:00", "repeat_until": "2029-01-01T00:00:00+00:00",
        },
    )
    assert response.status_code == 422
    # A non-object body is rejected by the shared JSON-body helper.
    assert client.post("/api/reminders", content="[1,2]",
                       headers={"Content-Type": "application/json"}).status_code == 422


def test_reminder_list_filters(client):
    client.post("/api/reminders", json={"harness": "opencode", "session_id": "a", "text": "t"})
    client.post("/api/reminders", json={"harness": "pi", "session_id": "b", "text": "t"})
    assert client.get("/api/reminders").json()["count"] == 2
    assert client.get("/api/reminders", params={"harness": "pi"}).json()["count"] == 1
    assert client.get("/api/reminders", params={"session_id": "a"}).json()["count"] == 1
    assert client.get("/api/reminders", params={"status": "pending"}).json()["count"] == 2
    assert client.get("/api/reminders", params={"limit": 1}).json()["count"] == 1


def test_job_scoped_reminder(client, store):
    make_job_row(store)
    response = client.post(
        "/api/jobs/job_1/reminders",
        json={"harness": "opencode", "session_id": "s", "text": "job ping"},
    )
    assert response.status_code == 201 and response.json()["job_id"] == "job_1"
    assert client.post(
        "/api/jobs/job_missing/reminders",
        json={"harness": "opencode", "session_id": "s", "text": "t"},
    ).status_code == 404


# ----------------------------------------------------------- subscriptions
def test_subscription_crud_over_http(client):
    response = client.post(
        "/api/subscriptions",
        json={"harness": "opencode", "session_id": "ses_main", "label": "main"},
    )
    assert response.status_code == 201
    sub = response.json()
    sub_id = sub["id"]
    assert sub["status"] == "active" and sub["events"] is None
    assert sub["delivery"] == "queue" and sub["urgent_delivery"] == "steer"
    assert sub["digest_interval_s"] == 600

    listing = client.get("/api/subscriptions").json()
    assert listing["count"] == 1 and listing["subscriptions"][0]["id"] == sub_id
    assert client.get("/api/subscriptions/sub_missing").status_code == 404

    paused = client.patch(f"/api/subscriptions/{sub_id}", json={"status": "paused"})
    assert paused.status_code == 200 and paused.json()["status"] == "paused"
    resumed = client.patch(f"/api/subscriptions/{sub_id}", json={"status": "active"})
    assert resumed.status_code == 200 and resumed.json()["status"] == "active"
    assert client.patch(f"/api/subscriptions/{sub_id}", json={"status": "deleted"}).status_code == 422

    deleted = client.delete(f"/api/subscriptions/{sub_id}")
    assert deleted.status_code == 200 and deleted.json()["status"] == "cancelled"
    # Idempotent, and unknown ids stay 404.
    assert client.delete(f"/api/subscriptions/{sub_id}").json()["status"] == "cancelled"
    assert client.delete("/api/subscriptions/sub_missing").status_code == 404


def test_reminders_and_subscriptions_can_be_created_without_cwd(client):
    # cwd is optional for OpenCode notifications: delivery is keyed by session
    # id, and the harness resolves a stable runtime directory at send time.
    reminder = client.post(
        "/api/reminders",
        json={"harness": "opencode", "session_id": "ses_main", "text": "ping"},
    )
    assert reminder.status_code == 201 and reminder.json()["cwd"] is None
    subscription = client.post(
        "/api/subscriptions",
        json={"harness": "opencode", "session_id": "ses_main"},
    )
    assert subscription.status_code == 201 and subscription.json()["cwd"] is None


def test_stale_cwd_is_accepted_as_informational_metadata(client):
    # A cwd that does not exist here (synthetic host path, moved worktree) is
    # accepted as-is: it is informational metadata, never a creation gate.
    stale = "/nonexistent/synthetic/host/path"
    reminder = client.post(
        "/api/reminders",
        json={"harness": "opencode", "session_id": "ses_main", "text": "ping", "cwd": stale},
    )
    assert reminder.status_code == 201 and reminder.json()["cwd"] == stale
    subscription = client.post(
        "/api/subscriptions",
        json={"harness": "opencode", "session_id": "ses_main", "cwd": stale},
    )
    assert subscription.status_code == 201 and subscription.json()["cwd"] == stale


def test_subscription_validation_rejects_bad_input(client):
    bad_bodies = [
        {"harness": "bogus", "session_id": "s"},
        {"harness": "opencode"},  # no session_id
        {"harness": "opencode", "session_id": "s", "events": ["NOT_AN_EVENT"]},
        {"harness": "opencode", "session_id": "s", "events": []},
        {"harness": "opencode", "session_id": "s", "events": "COMMIT"},
        {"harness": "opencode", "session_id": "s", "delivery": "follow_up"},
        {"harness": "opencode", "session_id": "s", "digest_interval_s": -5},
        {"harness": "opencode", "session_id": "s", "unexpected": 1},
    ]
    for body in bad_bodies:
        assert client.post("/api/subscriptions", json=body).status_code == 422, body
    # Known event names pass, including a custom list.
    response = client.post(
        "/api/subscriptions",
        json={"harness": "opencode", "session_id": "s", "events": ["COMMIT", "DONE"]},
    )
    assert response.status_code == 201 and response.json()["events"] == ["COMMIT", "DONE"]


# ------------------------------------------------------------- delivery hooks
def test_opencode_reminder_delivered_via_hook(client, api, fake):
    response = client.post(
        "/api/reminders",
        json={"harness": "opencode", "session_id": "ses_main", "text": "status report", "cwd": "/w"},
    )
    reminder_id = response.json()["id"]
    counts = client.app.state.process_reminders_once(time.time() + 5)
    assert counts == {"delivered": 1, "queued": 0, "failed": 0}
    assert len(fake.synthetic) == 1
    assert fake.synthetic[0]["text"] == "status report"
    fetched = client.get(f"/api/reminders/{reminder_id}").json()
    assert fetched["status"] == "delivered"


def test_pi_reminder_queued_via_hook(client, fake):
    client.post(
        "/api/reminders",
        json={"harness": "pi", "session_id": "pi-session", "text": "pi task", "cwd": "/w"},
    )
    counts = client.app.state.process_subscriptions_once  # exists and callable
    assert callable(counts)
    client.app.state.process_reminders_once(time.time() + 5)
    assert fake.synthetic == []  # PI never receives a live delivery
    listing = client.get("/api/reminders", params={"harness": "pi", "status": "queued"}).json()
    assert listing["count"] == 1 and listing["reminders"][0]["session_id"] == "pi-session"


def test_subscription_fanout_via_hook(client, api, store, fake):
    make_job_row(store, "job_1")
    client.post("/api/subscriptions", json={"harness": "opencode", "session_id": "ses_main", "cwd": "/w"})
    store.append_event("job_1", "DONE", {"job_id": "job_1"}, now="2026-01-01T00:00:00+00:00")
    enqueued = client.app.state.process_subscriptions_once(time.time() + 5)
    assert enqueued == 1
    listing = client.get("/api/reminders", params={"subscription_id": listing_sub_id(client)}).json()
    assert listing["count"] == 1
    row = listing["reminders"][0]
    assert row["source"] == "subscription" and "DONE" in row["text"]
    # A second pass never duplicates the notification.
    assert client.app.state.process_subscriptions_once(time.time() + 6) == 0
    assert client.get("/api/reminders").json()["count"] == 1


def listing_sub_id(client) -> str:
    return client.get("/api/subscriptions").json()["subscriptions"][0]["id"]


# ------------------------------------------------------- threads and lifecycle
def test_zero_poll_starts_no_thread(api, monkeypatch):
    monkeypatch.setenv("CURATOR_REMINDER_POLL_S", "0")
    app = create_app(api)
    assert app.state.notifier is None
    with TestClient(app) as client:
        assert not any(t.name == "curator-reminders" for t in threading.enumerate())
        with pytest.raises(RuntimeError):
            client.app.state.process_reminders_once()


def test_enabled_poll_starts_and_stops_the_thread(api, monkeypatch):
    monkeypatch.setenv("CURATOR_REMINDER_POLL_S", "3600")
    app = create_app(api)
    assert app.state.notifier is not None
    assert callable(app.state.process_reminders_once)
    assert callable(app.state.process_subscriptions_once)
    with TestClient(app):
        deadline = time.time() + 5
        while not any(t.name == "curator-reminders" for t in threading.enumerate()):
            assert time.time() < deadline, "reminder thread never started"
            time.sleep(0.01)
    assert not any(t.name == "curator-reminders" for t in threading.enumerate())


# ------------------------------------------------------- existing surface kept
def test_existing_endpoints_unaffected(client, store):
    make_job_row(store, "job_1")
    assert client.get("/health").status_code == 200
    assert client.get("/api/jobs").status_code == 200
    assert client.get("/api/jobs/job_1").status_code == 200
    assert client.get("/api/jobs/job_missing").status_code == 404
