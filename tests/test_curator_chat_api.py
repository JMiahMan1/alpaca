"""HTTP surface for the Curator page session chat backend (section 17).

Every route is bearer-protected like the rest of the service. A chat session
must resolve from Curator state (a job session or an active subscription),
history is read through the fake harness and redacted, and sending a message
creates a durable reminder the notifier delivers - no route reaches OpenCode
directly and no test opens a socket.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.chat import (
    CHAT_MAX_MESSAGE_CHARS,
    CHAT_PART_TEXT_MAX_CHARS,
    ChatRateLimiter,
    resolve_chat_target,
    sanitize_messages,
)
from curator.server import create_app
from curator.store import Store, utc_now_iso
from tests.curator_fakes import FakeHarness

TOKEN = "test-curator-token"

CHAT_ROUTES = [
    ("get", "/api/chat/sessions"),
    ("get", "/api/chat/sessions/ses_missing/messages"),
    ("post", "/api/chat/sessions/ses_missing/messages"),
    ("get", "/api/chat/sessions/ses_missing/events"),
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


def make_job(
    store: Store,
    job_id: str = "job_1",
    state: str = "running",
    worktree: str = "/w",
    harness: str = "opencode",
    kind: str = "fix",
) -> None:
    stamp = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, created_at, updated_at, kind, state, worktree, harness)"
        " VALUES (?,?,?,?,?,?,?)",
        (job_id, stamp, stamp, kind, state, worktree, harness),
    )


def make_job_session(
    store: Store,
    fake: FakeHarness | None,
    *,
    job_id: str = "job_1",
    session_id: str = "ses_job",
    harness: str = "opencode",
    directory: str = "/w",
    attempt_id: str | None = "att_1",
) -> None:
    stamp = utc_now_iso()
    if attempt_id is not None:
        store.execute(
            "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at)"
            " VALUES (?,?,?,?,?)",
            (attempt_id, job_id, 1, session_id, stamp),
        )
    store.execute(
        "INSERT OR REPLACE INTO sessions (id, attempt_id, harness, harness_session_id,"
        " directory, last_progress_at, progress_fingerprint, state, deleted_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (
            f"sess_{session_id}",
            attempt_id,
            harness,
            session_id,
            directory,
            stamp,
            "",
            "active",
            None,
        ),
    )
    if fake is not None:
        fake.add_session(session_id, directory=directory)


def make_subscription(
    store: Store,
    *,
    subscription_id: str = "sub_1",
    session_id: str = "ses_main",
    harness: str = "opencode",
    cwd: str | None = "/home/operator",
    label: str | None = "main session",
    job_id: str | None = None,
    status: str = "active",
) -> None:
    stamp = utc_now_iso()
    store.execute(
        "INSERT INTO job_subscriptions (id, harness, session_id, cwd, label, job_id, status,"
        " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (subscription_id, harness, session_id, cwd, label, job_id, status, stamp, stamp),
    )


# ------------------------------------------------------------------- auth
def test_chat_routes_require_a_token(api, monkeypatch):
    monkeypatch.setenv("CURATOR_TOKEN", TOKEN)
    client = TestClient(create_app(api))
    for method, path in CHAT_ROUTES:
        kwargs = {"json": {"text": "hi"}} if method == "post" else {}
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 401, f"{method} {path} answered {response.status_code}"
    headers = {"Authorization": f"Bearer {TOKEN}"}
    assert client.get("/api/chat/sessions", headers=headers).status_code == 200
    # With the token the same routes resolve to their real outcomes.
    assert client.get("/api/chat/sessions/ses_missing/messages", headers=headers).status_code == 404
    response = client.post(
        "/api/chat/sessions/ses_missing/messages", headers=headers, json={"text": "hi"}
    )
    assert response.status_code == 404
    assert client.get("/health").status_code == 200  # health stays open


# ------------------------------------------------------------------ listing
def test_list_chat_sessions_merges_jobs_and_subscriptions(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    make_subscription(store)
    # A cancelled subscription and a deleted job session stay out of the list.
    make_subscription(store, subscription_id="sub_gone", session_id="ses_gone", status="cancelled")
    make_job(store, job_id="job_2", worktree="/w2")
    make_job_session(
        store, None, job_id="job_2", session_id="ses_deleted", directory="/w2", attempt_id="att_2"
    )
    store.execute("UPDATE sessions SET deleted_at=? WHERE harness_session_id='ses_deleted'", (utc_now_iso(),))
    # An unregistered harness (PI here) is listed but cannot chat live.
    make_subscription(store, subscription_id="sub_pi", session_id="ses_pi", harness="pi", cwd="/pi")
    # A session that is both a job session and a subscription target merges.
    make_subscription(store, subscription_id="sub_merged", session_id="ses_job", cwd="/w")

    data = client.get("/api/chat/sessions").json()
    assert data["count"] == 3
    by_id = {row["session_id"]: row for row in data["sessions"]}
    assert "ses_gone" not in by_id and "ses_deleted" not in by_id

    job_row = by_id["ses_job"]
    assert job_row["sources"] == ["job", "subscription"]
    assert job_row["job_id"] == "job_1" and job_row["job_state"] == "running"
    assert job_row["job_kind"] == "fix" and job_row["cwd"] == "/w"
    assert job_row["subscription_id"] == "sub_merged" and job_row["label"] == "main session"
    assert job_row["can_chat"] is True

    sub_row = by_id["ses_main"]
    assert sub_row["sources"] == ["subscription"]
    assert sub_row["job_id"] is None and sub_row["cwd"] == "/home/operator"
    assert sub_row["can_chat"] is True

    pi_row = by_id["ses_pi"]
    assert pi_row["harness"] == "pi" and pi_row["can_chat"] is False


# ------------------------------------------------------------- history read
def test_read_messages_proxies_harness_and_redacts(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    fake.chat_history["ses_job"] = [
        {
            "id": "m1",
            "role": "user",
            "time": {"created": 1000},
            "parts": [{"type": "text", "text": "please run the tests"}],
        },
        {
            "id": "m2",
            "role": "assistant",
            "parts": [
                {"type": "reasoning", "text": "internal: api_key=supersecretvalue123"},
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "pytest"},
                        "output": "all good",
                    },
                },
                {"type": "text", "text": "done; token Bearer abcdefgh12345678 accepted"},
            ],
        },
    ]
    data = client.get("/api/chat/sessions/ses_job/messages").json()
    assert data["count"] == 2 and data["job_id"] == "job_1"
    first, second = data["messages"]
    assert first["role"] == "user" and first["time"] == {"created": 1000}
    assert first["parts"] == [{"type": "text", "text": "please run the tests"}]
    # Reasoning is dropped; the tool part is reduced to name and status.
    assert [part["type"] for part in second["parts"]] == ["tool", "text"]
    assert second["parts"][0] == {"type": "tool", "tool": "bash", "status": "completed"}
    text = second["parts"][1]["text"]
    assert "abcdefgh12345678" not in text and "[redacted]" in text
    # The read went through the harness with the session's own directory.
    assert fake.recent_message_calls[-1] == {"session_id": "ses_job", "cwd": "/w", "limit": 40}


def test_read_messages_unknown_and_malformed_sessions(client):
    # A well-formed but unknown id is a 404; a malformed id is a 422.
    assert client.get("/api/chat/sessions/ses_nope/messages").status_code == 404
    malformed = client.get("/api/chat/sessions/ses%24x/messages")
    assert malformed.status_code == 422 and "session_id" in malformed.json()["detail"]


def test_read_messages_empty_history_is_ok(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    data = client.get("/api/chat/sessions/ses_job/messages").json()
    assert data["count"] == 0 and data["messages"] == []


def test_read_messages_harness_unavailable_is_502(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    fake.fail_recent_messages = True
    response = client.get("/api/chat/sessions/ses_job/messages")
    assert response.status_code == 502 and "not reachable" in response.json()["detail"]


def test_read_messages_unregistered_harness_is_503(client, store):
    make_subscription(store, harness="pi", session_id="ses_pi", cwd="/pi")
    response = client.get("/api/chat/sessions/ses_pi/messages")
    assert response.status_code == 503 and "no harness client" in response.json()["detail"]


def test_read_messages_harness_filter_selects_one_match(client, store, fake):
    make_subscription(store, subscription_id="sub_oc", session_id="ses_both", harness="opencode", cwd="/w")
    make_subscription(store, subscription_id="sub_pi", session_id="ses_both", harness="pi", cwd="/pi")
    # Ambiguous without the filter.
    assert client.get("/api/chat/sessions/ses_both/messages").status_code == 409
    # With the filter the OpenCode match resolves (empty history is fine).
    response = client.get("/api/chat/sessions/ses_both/messages", params={"harness": "opencode"})
    assert response.status_code == 200 and response.json()["harness"] == "opencode"


# ---------------------------------------------------------------- sending
def test_send_message_creates_due_reminder_and_notifier_delivers(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    response = client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "what is the status?"}
    )
    assert response.status_code == 201
    body = response.json()
    reminder = body["reminder"]
    assert reminder["status"] == "pending"
    assert reminder["harness"] == "opencode" and reminder["session_id"] == "ses_job"
    assert reminder["cwd"] == "/w" and reminder["job_id"] == "job_1"
    assert reminder["delivery"] == "queue" and reminder["resume"] == 1
    assert reminder["metadata"]["channel"] == "chat" and reminder["metadata"]["origin"] == "http"
    assert reminder["source"] == "api" and reminder["created_by"] == "chat"
    assert reminder["description"] == "Curator chat message"
    assert body["session"]["cwd"] == "/w"
    assert body["delivery"]["via"] == "reminder thread"

    # The existing notifier thread delivers it through the harness.
    counts = client.app.state.process_reminders_once(time.time() + 5)
    assert counts["delivered"] == 1
    delivered = fake.synthetic[-1]
    assert delivered["text"] == "what is the status?"
    assert delivered["cwd"] == "/w"
    assert delivered["metadata"]["channel"] == "chat"
    assert delivered["metadata"]["job_id"] == "job_1"
    row = store.get_reminder(reminder["id"])
    assert row["status"] == "delivered"


def test_send_message_subscription_session_uses_subscription_cwd(client, store, fake):
    make_subscription(store)
    response = client.post(
        "/api/chat/sessions/ses_main/messages", json={"text": "hello", "delivery": "steer"}
    )
    assert response.status_code == 201
    reminder = response.json()["reminder"]
    assert reminder["cwd"] == "/home/operator" and reminder["job_id"] is None
    assert reminder["delivery"] == "steer"
    counts = client.app.state.process_reminders_once(time.time() + 5)
    assert counts["delivered"] == 1
    assert fake.synthetic[-1]["cwd"] == "/home/operator"


def test_send_message_idempotency_key_returns_existing(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    first = client.post(
        "/api/chat/sessions/ses_job/messages",
        json={"text": "retry me", "idempotency_key": "chat-1"},
    )
    assert first.status_code == 201
    second = client.post(
        "/api/chat/sessions/ses_job/messages",
        json={"text": "retry me", "idempotency_key": "chat-1"},
    )
    assert second.status_code == 200
    assert second.json()["reminder"]["id"] == first.json()["reminder"]["id"]
    listed = store.fetchall("SELECT id FROM reminders")
    assert len(listed) == 1


def test_send_message_validation(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    # Empty and oversized text are refused before anything is written.
    assert client.post("/api/chat/sessions/ses_job/messages", json={"text": "  "}).status_code == 422
    long_text = client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "x" * (CHAT_MAX_MESSAGE_CHARS + 1)}
    )
    assert long_text.status_code == 422 and "bounded" in long_text.json()["detail"]
    # An arbitrary cwd in the body is not a chat field: no caller-chosen paths.
    arbitrary = client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "hi", "cwd": "/tmp"}
    )
    assert arbitrary.status_code == 422 and "unknown chat message fields" in arbitrary.json()["detail"]
    unknown = client.post("/api/chat/sessions/ses_job/messages", json={"text": "hi", "model": "m"})
    assert unknown.status_code == 422
    assert client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "hi", "delivery": "explode"}
    ).status_code == 422
    assert client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "hi", "resume": "yes"}
    ).status_code == 422
    assert client.post(
        "/api/chat/sessions/ses_job/messages",
        json={"text": "hi", "description": "d" * 201},
    ).status_code == 422
    assert client.post(
        "/api/chat/sessions/ses_job/messages",
        json={"text": "hi", "harness": "bogus"},
    ).status_code == 422
    # follow_up is a reminder delivery; OpenCode maps it to queue at send time.
    follow_up = client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "hi", "delivery": "follow_up"}
    )
    assert follow_up.status_code == 201
    assert follow_up.json()["reminder"]["delivery"] == "follow_up"
    assert store.fetchone("SELECT COUNT(*) AS n FROM reminders WHERE status='pending'")["n"] == 1


def test_send_message_unknown_session_404(client):
    response = client.post("/api/chat/sessions/ses_nope/messages", json={"text": "hi"})
    assert response.status_code == 404 and "is known to the curator" in response.json()["detail"]


def test_send_message_ambiguous_sessions_and_harness_filter(client, store, fake):
    make_subscription(store, subscription_id="sub_oc", session_id="ses_both", harness="opencode", cwd="/w")
    make_subscription(store, subscription_id="sub_pi", session_id="ses_both", harness="pi", cwd="/pi")
    ambiguous = client.post("/api/chat/sessions/ses_both/messages", json={"text": "hi"})
    assert ambiguous.status_code == 409 and "harnesses" in ambiguous.json()["detail"]
    filtered = client.post(
        "/api/chat/sessions/ses_both/messages", json={"text": "hi", "harness": "pi"}
    )
    assert filtered.status_code == 201
    reminder = filtered.json()["reminder"]
    assert reminder["harness"] == "pi" and reminder["cwd"] == "/pi"
    # The same harness with two working directories is still ambiguous.
    make_subscription(store, subscription_id="sub_a", session_id="ses_two", cwd="/w")
    make_subscription(store, subscription_id="sub_b", session_id="ses_two", cwd="/other")
    conflict = client.post("/api/chat/sessions/ses_two/messages", json={"text": "hi"})
    assert conflict.status_code == 409 and "working directories" in conflict.json()["detail"]


def test_send_message_rate_limited(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    client.app.state.chat_rate_limiter.max_messages = 2
    assert client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "one"}
    ).status_code == 201
    assert client.post(
        "/api/chat/sessions/ses_job/messages", json={"text": "two"}
    ).status_code == 201
    limited = client.post("/api/chat/sessions/ses_job/messages", json={"text": "three"})
    assert limited.status_code == 429 and "rate limit" in limited.json()["detail"]
    # The refused message was not persisted.
    assert store.fetchone("SELECT COUNT(*) AS n FROM reminders")["n"] == 2


def test_send_message_pi_session_is_parked_not_delivered(client, store):
    make_job(store, job_id="job_pi", harness="pi", worktree="/piw")
    make_job_session(store, None, job_id="job_pi", session_id="ses_pi_job", harness="pi", directory="/piw")
    response = client.post(
        "/api/chat/sessions/ses_pi_job/messages", json={"text": "are you there?"}
    )
    assert response.status_code == 201
    counts = client.app.state.process_reminders_once(time.time() + 5)
    # PI has no live injection: the row parks as queued, never fails.
    assert counts == {"delivered": 0, "queued": 1, "failed": 0}
    row = store.get_reminder(response.json()["reminder"]["id"])
    assert row["status"] == "queued"


# ------------------------------------------------------------------ events
def test_events_endpoint_reports_job_events_without_heartbeats(client, store, fake):
    make_job(store)
    make_job_session(store, fake)
    store.append_event("job_1", "JOB_STARTED", {"job_id": "job_1"})
    store.append_event("job_1", "HEARTBEAT", {})
    store.append_event("job_1", "COMMIT", {"sha": "abc123", "subject": "a change"})
    data = client.get("/api/chat/sessions/ses_job/events").json()
    assert data["job_id"] == "job_1"
    assert [event["type"] for event in data["events"]] == ["JOB_STARTED", "COMMIT"]
    assert data["omitted_heartbeats"] == 1
    # The after cursor pages forward.
    page = client.get("/api/chat/sessions/ses_job/events", params={"after": 1}).json()
    assert [event["type"] for event in page["events"]] == ["COMMIT"]
    # A session without a job answers with an empty window and a note.
    make_subscription(store)
    unbound = client.get("/api/chat/sessions/ses_main/events").json()
    assert unbound["job_id"] is None and unbound["events"] == []
    assert "note" in unbound


def test_events_endpoint_unknown_session_404(client):
    assert client.get("/api/chat/sessions/ses_nope/events").status_code == 404


# ----------------------------------------------------------------- units
def test_rate_limiter_sliding_window():
    limiter = ChatRateLimiter(max_messages=2, window_s=60.0, clock=lambda: 0.0)
    assert limiter.allow("k", now=0.0)
    assert limiter.allow("k", now=1.0)
    assert not limiter.allow("k", now=2.0)
    # A denied attempt does not extend the window: the oldest hit still leaves
    # at 60s, so the retry hint counts down from there.
    assert limiter.retry_after_s("k", now=2.0) == pytest.approx(58.0)
    assert limiter.allow("k", now=60.5)  # the t=0.0 hit expired
    limiter.reset()
    assert limiter.allow("k", now=61.0)


def test_sanitize_truncates_long_text_and_skips_junk():
    long_text = "x" * (CHAT_PART_TEXT_MAX_CHARS + 1000)
    out = sanitize_messages(
        [
            {"id": "m1", "role": "user", "parts": [{"type": "text", "text": long_text}]},
            "not a dict",
            None,
        ]
    )
    assert len(out) == 1
    text = out[0]["parts"][0]["text"]
    assert len(text) == CHAT_PART_TEXT_MAX_CHARS + 3 and text.endswith("...")


def test_resolve_chat_target_prefers_recorded_directory(store, fake):
    make_job(store)
    make_job_session(store, fake, directory="/w")
    make_subscription(store, cwd="/elsewhere")
    target = resolve_chat_target(store, "ses_job")
    # The recorded session directory wins over the subscription cwd hint.
    assert target.cwd == "/w"
    assert target.job_id == "job_1" and target.sources == ["job"]
