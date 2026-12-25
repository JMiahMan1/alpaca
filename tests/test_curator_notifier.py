"""Session notifications: migration 009, the outbox store, the OpenCode
adapter, the reminder scheduler, and the subscription fan-out.

Everything runs on a temporary SQLite database with fake harnesses: no
network, no OpenCode CLI, no PI process, no session-file writes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time

import pytest

from curator import harness as harness_mod
from curator import store as store_mod
from curator.harness import CommandResult, OpenCodeClient, SessionUnavailableError
from curator.notifier import (
    DEFAULT_SUBSCRIPTION_EVENTS,
    Notifier,
    NotifierConfig,
    build_notifier,
    event_detail,
    subscription_message,
)
from curator.store import Store, epoch_to_iso, iso_to_epoch
from tests.curator_fakes import FakeHarness

NOW = "2026-12-18T00:00:00.000000+00:00"
NOW_EPOCH = 1_800_000_000.0  # 2027-01-15T08:00:00+00:00, a fixed injected clock


@pytest.fixture()
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def make_job(store: Store, job_id: str = "job_1", **overrides) -> dict:
    kind = overrides.get("kind", "fix")
    state = overrides.get("state", "running")
    worktree = overrides.get("worktree", "/w")
    store.execute(
        "INSERT INTO jobs (id, created_at, updated_at, kind, state, worktree)"
        " VALUES (?,?,?,?,?,?)",
        (job_id, NOW, NOW, kind, state, worktree),
    )
    return store.job(job_id) or {}


class RecordingRunner:
    """A CommandRunner that records argv and cwd, answering with canned JSON."""

    def __init__(self, stdout: str = "{}", returncode: int = 0, stderr: str = "") -> None:
        self.calls: list[list[str]] = []
        self.cwds: list[str | None] = []
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr

    def __call__(self, argv, *, cwd=None, timeout=None, **kwargs) -> CommandResult:
        self.calls.append(list(argv))
        self.cwds.append(cwd)
        return CommandResult(list(argv), self.returncode, self.stdout, self.stderr)


class ExplodingHarness:
    """A harness whose synthetic deliveries always fail."""

    def send_synthetic_message(self, *args, **kwargs):
        raise RuntimeError("session gone")


class PartialHarness:
    """Fails for one session id, succeeds for the others."""

    def __init__(self, bad_session: str) -> None:
        self.bad_session = bad_session
        self.sent: list[dict] = []

    def send_synthetic_message(self, session_id, **kwargs):
        if session_id == self.bad_session:
            raise RuntimeError("session no longer exists")
        self.sent.append({"session_id": session_id, **kwargs})
        return {"data": {}}


# --------------------------------------------------------- migrations 009/010
def test_migration_chain_upgrades_a_database_at_version_8(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    for migration in store_mod._MIGRATIONS[:8]:
        migration(conn)
        # Each migration sets its own version through the Store loop; emulate
        # it so the database looks exactly like a pre-009 curator database.
    conn.execute("PRAGMA user_version=8")
    conn.commit()
    conn.close()
    store = Store(path)
    # Opening the database runs every later migration.
    assert store.schema_version == len(store_mod._MIGRATIONS)
    tables = {row["name"] for row in store.fetchall("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"reminders", "job_subscriptions", "subscription_event_receipts"} <= tables
    indexes = {row["name"] for row in store.fetchall("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"reminders_due", "reminders_session", "reminders_job", "reminders_subscription"} <= indexes
    store.close()


def test_migrations_are_registered_in_the_order_of_their_numbers():
    numbers = [int(step.__name__.rpartition("_")[2]) for step in store_mod._MIGRATIONS]
    assert numbers == list(range(1, len(numbers) + 1))
    # Migration 009 is preserved untouched; 010+ are appended after it.
    assert store_mod._MIGRATIONS[8] is store_mod._migration_009
    # The first eight are untouched by phase two.
    assert store_mod._MIGRATIONS[:8] == (
        store_mod._migration_001,
        store_mod._migration_002,
        store_mod._migration_003,
        store_mod._migration_004,
        store_mod._migration_005,
        store_mod._migration_006,
        store_mod._migration_007,
        store_mod._migration_008,
    )


# ------------------------------------------------------------- reminder CRUD
def test_reminder_crud_and_idempotency(store):
    row, created = store.create_reminder(
        harness="opencode", session_id="ses1", text="check the build", due_at=NOW, cwd="/w"
    )
    assert created and row["status"] == "pending" and row["harness"] == "opencode"
    assert store.get_reminder(row["id"])["text"] == "check the build"

    again, created_again = store.create_reminder(
        harness="opencode", session_id="ses1", text="check the build", due_at=NOW,
        idempotency_key="key-1",
    )
    assert created_again
    duplicate, created_dup = store.create_reminder(
        harness="opencode", session_id="ses1", text="check the build", due_at=NOW,
        idempotency_key="key-1",
    )
    assert not created_dup and duplicate["id"] == again["id"]
    assert store.find_reminder_by_idempotency_key("key-1")["id"] == again["id"]

    listing = store.list_reminders(session_id="ses1")
    assert {item["id"] for item in listing} == {row["id"], again["id"]}

    cancelled = store.cancel_reminder(row["id"])
    assert cancelled["status"] == "cancelled"
    # Cancelling again is idempotent; an unknown id is None.
    assert store.cancel_reminder(row["id"])["status"] == "cancelled"
    assert store.cancel_reminder("rem_missing") is None


def test_reminder_bounds_and_enumerations(store):
    with pytest.raises(store_mod.StoreError):
        store.create_reminder(
            harness="opencode", session_id="s", text="x" * (store_mod.MAX_REMINDER_TEXT_CHARS + 1),
            due_at=NOW,
        )
    with pytest.raises(store_mod.StoreError):
        store.create_reminder(
            harness="opencode", session_id="s", text="ok", due_at=NOW,
            metadata={"blob": "y" * store_mod.MAX_REMINDER_METADATA_BYTES},
        )
    with pytest.raises(store_mod.StoreError):
        store.create_reminder(harness="bogus", session_id="s", text="t", due_at=NOW)
    with pytest.raises(store_mod.StoreError):
        store.create_reminder(harness="opencode", session_id="s", text="t", due_at=NOW, delivery="telepathy")
    with pytest.raises(store_mod.StoreError):
        store.create_reminder(harness="opencode", session_id=" ", text="t", due_at=NOW)
    with pytest.raises(store_mod.StoreError):
        store.create_reminder(harness="opencode", session_id="s", text="  ", due_at=NOW)


def test_claim_is_atomic_and_attempts_increment(store):
    row, _ = store.create_reminder(harness="opencode", session_id="s", text="t", due_at=NOW)
    later = epoch_to_iso(NOW_EPOCH + 60)
    first = store.claim_due_reminders(later, 10)
    assert [item["id"] for item in first] == [row["id"]]
    assert first[0]["status"] == "delivering" and first[0]["attempts"] == 1
    # A second claim never returns the same row, and a not-yet-due row waits.
    assert store.claim_due_reminders(later, 10) == []
    future, _ = store.create_reminder(
        harness="opencode", session_id="s", text="later", due_at=epoch_to_iso(NOW_EPOCH + 3600)
    )
    assert future["id"] != row["id"]
    assert store.claim_due_reminders(later, 10) == []
    # An expired reminder is skipped and cancelled by the sweep.
    expiring, _ = store.create_reminder(
        harness="opencode", session_id="s", text="gone", due_at=NOW, expires_at=epoch_to_iso(NOW_EPOCH - 1)
    )
    assert store.claim_due_reminders(later, 10) == []
    assert store.cancel_expired_reminders(later) == 1
    assert store.get_reminder(expiring["id"])["status"] == "cancelled"


def test_recurring_reminder_schedules_next_occurrence(store):
    due = epoch_to_iso(NOW_EPOCH - 60)
    row, _ = store.create_reminder(
        harness="opencode", session_id="s", text="hourly", due_at=due, repeat_s=3600
    )
    claimed = store.claim_due_reminders(epoch_to_iso(NOW_EPOCH), 10)
    assert [item["id"] for item in claimed] == [row["id"]]
    nxt = store.mark_reminder_delivered(
        row["id"], epoch_to_iso(NOW_EPOCH), now_epoch=NOW_EPOCH
    )
    assert nxt["status"] == "pending" and nxt["attempts"] == 0
    # One step forward, deterministic, and past the injected now.
    assert nxt["due_at"] == epoch_to_iso(NOW_EPOCH - 60 + 3600)
    # The delivery id of each occurrence is derived from id + due epoch.
    first_id = f"{row['id']}:{int(store_mod.iso_to_epoch(due))}"
    second_id = f"{row['id']}:{int(store_mod.iso_to_epoch(nxt['due_at']))}"
    assert first_id != second_id
    # A one-shot reminder simply becomes delivered.
    one_shot, _ = store.create_reminder(harness="opencode", session_id="s", text="once", due_at=NOW)
    store.claim_due_reminders(epoch_to_iso(NOW_EPOCH), 10)
    done = store.mark_reminder_delivered(one_shot["id"], epoch_to_iso(NOW_EPOCH), now_epoch=NOW_EPOCH)
    assert done["status"] == "delivered" and done["delivered_at"] is not None


def test_recurring_stops_after_repeat_until(store):
    due = epoch_to_iso(NOW_EPOCH - 60)
    # The next occurrence lands at NOW_EPOCH + 3540; one more fits before the
    # deadline, the one after it does not.
    until = epoch_to_iso(NOW_EPOCH + 4000)
    row, _ = store.create_reminder(
        harness="opencode", session_id="s", text="bounded", due_at=due,
        repeat_s=3600, repeat_until=until,
    )
    store.claim_due_reminders(epoch_to_iso(NOW_EPOCH), 10)
    nxt = store.mark_reminder_delivered(row["id"], epoch_to_iso(NOW_EPOCH), now_epoch=NOW_EPOCH)
    assert nxt["status"] == "pending"
    assert nxt["due_at"] == epoch_to_iso(NOW_EPOCH + 3540)
    store.claim_due_reminders(nxt["due_at"], 10)
    end = store.mark_reminder_delivered(row["id"], nxt["due_at"], now_epoch=NOW_EPOCH + 3540)
    assert end["status"] == "delivered"


def test_failure_backoff_then_failed(store):
    row, _ = store.create_reminder(harness="opencode", session_id="s", text="t", due_at=NOW)
    first = epoch_to_iso(NOW_EPOCH)
    store.claim_due_reminders(first, 10)
    backoff = store.mark_reminder_failed(row["id"], "boom", epoch_to_iso(NOW_EPOCH + 30))
    assert backoff["status"] == "pending" and backoff["last_error"] == "boom"
    # The row is not claimable until its next attempt time.
    assert store.claim_due_reminders(epoch_to_iso(NOW_EPOCH + 10), 10) == []
    claimed = store.claim_due_reminders(epoch_to_iso(NOW_EPOCH + 30), 10)
    assert claimed[0]["attempts"] == 2
    final = store.mark_reminder_failed(row["id"], "boom again", None)
    assert final["status"] == "failed" and final["last_error"] == "boom again"
    assert store.claim_due_reminders(epoch_to_iso(NOW_EPOCH + 3600), 10) == []


# ---------------------------------------------------------- subscription CRUD
def test_subscription_crud_and_cursor(store):
    make_job(store)
    store.append_event("job_1", "COMMIT", {"sha": "a" * 40}, now=NOW)
    history = store.events_since_rowid(0)
    assert len(history) == 1

    # A new subscription captures the current high-water mark as its starting
    # cursor in the same transaction, so it never replays historical events.
    sub = store.create_subscription(harness="opencode", session_id="ses-main", label="main")
    assert sub["status"] == "active" and sub["events"] is None
    assert sub["last_event_rowid"] == history[0]["rowid"]
    assert store.get_subscription(sub["id"])["id"] == sub["id"]
    assert store.list_subscriptions(session_id="ses-main")[0]["id"] == sub["id"]
    # Nothing already on the bus is visible from the fresh cursor.
    assert store.events_since_rowid(sub["last_event_rowid"]) == []

    # The cursor still advances forward and never moves backwards.
    store.append_event("job_1", "DONE", {"note": "ship"}, now=NOW)
    fresh = store.events_since_rowid(sub["last_event_rowid"])
    assert len(fresh) == 1
    store.advance_subscription_cursor(sub["id"], fresh[0]["rowid"], NOW)
    assert store.get_subscription(sub["id"])["last_event_rowid"] == fresh[0]["rowid"]
    # The cursor never moves backwards.
    store.advance_subscription_cursor(sub["id"], 1, NOW)
    assert store.get_subscription(sub["id"])["last_event_rowid"] == fresh[0]["rowid"]

    assert store.cancel_subscription(sub["id"])["status"] == "cancelled"
    assert store.cancel_subscription(sub["id"])["status"] == "cancelled"
    assert store.cancel_subscription("sub_missing") is None
    paused = store.set_subscription_status(sub["id"], "paused")
    assert paused["status"] == "paused"


def test_new_subscription_cursor_captures_high_water_atomically(store):
    # Historical events exist before the subscription is created.
    make_job(store)
    for index in range(3):
        store.append_event("job_1", "COMMIT", {"sha": f"{index}" * 40}, now=NOW)
    high_water = store.fetchone("SELECT MAX(rowid) AS m FROM job_events")["m"]

    sub = store.create_subscription(harness="opencode", session_id="ses-main")
    assert sub["last_event_rowid"] == high_water

    # A second subscription on the same bus captures the same high-water mark.
    twin = store.create_subscription(harness="opencode", session_id="ses-twin")
    assert twin["last_event_rowid"] == high_water


def test_subscription_validation(store):
    with pytest.raises(store_mod.StoreError):
        store.create_subscription(harness="bogus", session_id="s")
    with pytest.raises(store_mod.StoreError):
        store.create_subscription(harness="opencode", session_id="")
    with pytest.raises(store_mod.StoreError):
        store.create_subscription(harness="opencode", session_id="s", delivery="follow_up")
    with pytest.raises(store_mod.StoreError):
        store.create_subscription(harness="opencode", session_id="s", digest_interval_s=-1)
    with pytest.raises(store_mod.StoreError):
        store.create_subscription(harness="opencode", session_id="s", events="COMMIT")


# ------------------------------------------------------------ OpenCode client
def test_api_post_without_body_keeps_exact_legacy_argv():
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    client.api_post("/api/session/ses_1/interrupt", cwd="/w")
    assert runner.calls == [["opencode", "api", "POST", "/api/session/ses_1/interrupt"]]


def test_api_post_with_body_appends_one_compact_data_argv():
    runner = RecordingRunner(stdout='{"data": {"ok": true}}')
    client = OpenCodeClient(runner=runner, binary="opencode")
    body = {"id": "rem_1", "text": "hi there", "metadata": {"a": 1}, "resume": True}
    result = client.api_post("/api/session/ses_1/synthetic", cwd="/w", body=body)
    assert result == {"data": {"ok": True}}
    assert runner.calls == [
        [
            "opencode", "api", "POST", "/api/session/ses_1/synthetic",
            "--data", json.dumps(body, separators=(",", ":")),
        ]
    ]
    # One argv element: no shell splitting of spaces inside the JSON.
    assert " " in runner.calls[0][5]


def test_send_synthetic_message_payload_and_encoding():
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    client.send_synthetic_message(
        "ses/special id",
        cwd="/w",
        text="hello",
        message_id="rem_9:123",
        description="Curator reminder",
        metadata={"kind": "curator.reminder"},
        delivery="follow_up",
        resume=False,
    )
    argv = runner.calls[0]
    assert argv[:4] == ["opencode", "api", "POST", "/api/session/ses%2Fspecial%20id/synthetic"]
    body = json.loads(argv[5])
    assert body == {
        "id": harness_mod.opencode_message_id("rem_9:123"),  # OpenCode rejects ids without msg_
        "text": "hello",
        "description": "Curator reminder",
        "metadata": {"kind": "curator.reminder"},
        "delivery": "queue",  # follow_up maps to queue for OpenCode
        "resume": False,
    }


def test_send_synthetic_message_requires_only_a_session_id(tmp_path):
    # The session id is the only required field: a blank one fails cleanly
    # before spawning anything, but a missing or blank cwd resolves to a
    # stable existing runtime directory instead of raising.
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(ValueError):
        client.send_synthetic_message("", cwd="/w", text="t", message_id="m")
    assert runner.calls == []  # nothing spawned without a session id
    client.send_synthetic_message("ses_1", text="t", message_id="m")
    client.send_synthetic_message("ses_1", cwd="  ", text="t", message_id="m")
    assert len(runner.calls) == 2
    assert all(cwd and os.path.isdir(cwd) for cwd in runner.cwds)
    # A VALID supplied cwd passes through unchanged (no fallback rewrites
    # it): resolve_runtime_cwd returns it verbatim and the runner is invoked
    # with exactly that directory.
    valid = tmp_path / "valid"
    valid.mkdir()
    assert harness_mod.resolve_runtime_cwd(str(valid)) == str(valid)
    client.send_synthetic_message("ses_1", cwd=str(valid), text="t", message_id="m3")
    assert runner.cwds[-1] == str(valid)


def test_send_synthetic_message_falls_back_when_cwd_is_stale(tmp_path):
    # A cwd that does not exist (a host path absent in this container, a
    # worktree moved or deleted after the subscription was created) never
    # reaches Popen: the delivery runs from an existing runtime directory
    # instead of raising FileNotFoundError.
    stale = str(tmp_path / "gone")
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    result = client.send_synthetic_message("ses_1", cwd=stale, text="t", message_id="m")
    assert result == {}
    assert len(runner.calls) == 1
    used = runner.cwds[0]
    assert used != stale and os.path.isdir(used)


def test_send_synthetic_message_uses_a_temp_dir_when_process_cwd_is_gone(tmp_path, monkeypatch):
    # Even with no usable process cwd (deleted out from under the service),
    # the delivery resolves a stable existing temp directory and reuses it.
    fallback_dir = tmp_path / "stable"
    fallback_dir.mkdir()
    monkeypatch.setattr(harness_mod, "_current_process_cwd", lambda: "")
    monkeypatch.setattr(harness_mod, "_stable_temp_cwd", lambda: str(fallback_dir))
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    client.send_synthetic_message("ses_1", cwd=str(tmp_path / "gone"), text="t", message_id="m")
    client.send_synthetic_message("ses_1", text="t", message_id="m2")
    assert runner.cwds == [str(fallback_dir), str(fallback_dir)]


def test_stable_temp_cwd_is_reused_and_recreated(tmp_path, monkeypatch):
    created: list[str] = []

    def fake_mkdtemp(prefix: str) -> str:
        path = tmp_path / f"temp{len(created)}"
        path.mkdir()
        created.append(str(path))
        return str(path)

    monkeypatch.setattr(harness_mod.tempfile, "mkdtemp", fake_mkdtemp)
    harness_mod._TEMP_CWD = ""  # reset the module cache
    try:
        first = harness_mod._stable_temp_cwd()
        second = harness_mod._stable_temp_cwd()
        assert first == second and len(created) == 1  # reused, not leaked per call
        os.rmdir(first)
        third = harness_mod._stable_temp_cwd()  # gone: recreated on demand
        assert third != first and len(created) == 2 and os.path.isdir(third)
    finally:
        harness_mod._TEMP_CWD = ""


def test_stable_temp_cwd_raises_a_clear_error_when_the_temp_root_is_unusable(monkeypatch):
    # An unusable temp root (a synthetic path that does not exist, standing
    # in for a TMPDIR pointing at a nonexistent directory) must raise a clear
    # RuntimeError saying the runtime directory is unavailable, explicitly
    # NOT a cwd or reminder-directory error.
    monkeypatch.setattr(tempfile, "tempdir", "/nonexistent/synthetic/temp/root")
    monkeypatch.setattr(harness_mod, "_TEMP_CWD", "")
    try:
        with pytest.raises(RuntimeError) as excinfo:
            harness_mod._stable_temp_cwd()
        message = str(excinfo.value)
        assert "runtime temporary directory is unavailable" in message
        assert "not a cwd" in message and "reminder-directory problem" in message
    finally:
        harness_mod._TEMP_CWD = ""


def test_send_synthetic_message_raises_session_unavailable_when_session_is_gone():
    # A non-zero exit whose output says the session is gone is a session
    # error, clearly distinct from any directory problem.
    runner = RecordingRunner(returncode=1, stderr="error: session ses_gone not found")
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(SessionUnavailableError) as excinfo:
        client.send_synthetic_message("ses_gone", cwd="/w", text="t", message_id="m")
    assert excinfo.value.session_id == "ses_gone"
    assert "not available" in str(excinfo.value)
    assert "cwd" not in str(excinfo.value).lower()


def test_send_synthetic_message_generic_failure_is_not_a_session_error():
    # A non-zero exit without a session-gone signal is a transport failure:
    # a RuntimeError, not a SessionUnavailableError and not a cwd error.
    runner = RecordingRunner(returncode=2, stderr="connection refused")
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(RuntimeError) as excinfo:
        client.send_synthetic_message("ses_1", cwd="/w", text="t", message_id="m")
    assert not isinstance(excinfo.value, SessionUnavailableError)
    assert "exit 2" in str(excinfo.value)


def test_a_generic_transport_404_near_the_word_session_is_not_session_gone():
    # A bare 404 near the word "session" (a generic transport failure that
    # happens to mention sessions) is not a session-gone verdict: without
    # the session id and a not-found phrase it stays a transport failure.
    runner = RecordingRunner(
        returncode=1,
        stderr="error: GET /api/session returned 404 while listing sessions",
    )
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(RuntimeError) as excinfo:
        client.send_synthetic_message("ses_1", cwd="/w", text="t", message_id="m")
    assert not isinstance(excinfo.value, SessionUnavailableError)


def test_a_404_without_the_session_id_is_not_session_gone():
    # The 404 alone (even with a not-found phrase) is not a verdict: the
    # session id must be present in the output.
    runner = RecordingRunner(returncode=1, stderr="error: 404 not found")
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(RuntimeError) as excinfo:
        client.send_synthetic_message("ses_1", cwd="/w", text="t", message_id="m")
    assert not isinstance(excinfo.value, SessionUnavailableError)


def test_session_id_alone_without_a_not_found_signal_is_not_session_gone():
    # The session id present but no not-found phrase (and no tied 404) is
    # not a session-gone verdict.
    runner = RecordingRunner(
        returncode=1, stderr="error: session ses_1 is busy with another request"
    )
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(RuntimeError) as excinfo:
        client.send_synthetic_message("ses_1", cwd="/w", text="t", message_id="m")
    assert not isinstance(excinfo.value, SessionUnavailableError)


def test_a_404_on_the_same_line_as_the_session_id_is_session_gone():
    # A 404 clearly tied to the session id (same line) is a session-gone
    # verdict even without a not-found phrase.
    runner = RecordingRunner(returncode=1, stderr="error: 404 for session ses_404")
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(SessionUnavailableError):
        client.send_synthetic_message("ses_404", cwd="/w", text="t", message_id="m")


def test_send_synthetic_message_errors_propagate():
    def failing(argv, **kwargs):
        raise RuntimeError("cli missing")

    client = OpenCodeClient(runner=failing, binary="opencode")
    with pytest.raises(RuntimeError):
        client.send_synthetic_message("ses_1", cwd="/w", text="t", message_id="m")


# ----------------------------------------------------------------- scheduler
def make_notifier(store: Store, harnesses=None, **config) -> Notifier:
    return Notifier(store, harnesses or {}, config=NotifierConfig(**config))


def test_due_reminder_delivered_once_with_expected_fields(store):
    fake = FakeHarness(worktree="/w")
    notifier = make_notifier(store, {"opencode": fake})
    make_job(store)
    row, _ = store.create_reminder(
        harness="opencode", session_id="ses_main", text="report when done",
        due_at=epoch_to_iso(NOW_EPOCH - 5), job_id="job_1",
        description="Standup", metadata={"event_type": "DONE"},
    )
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 1, "queued": 0, "failed": 0}
    assert len(fake.synthetic) == 1
    sent = fake.synthetic[0]
    assert sent["session_id"] == "ses_main"
    assert sent["text"] == "report when done"
    assert sent["description"] == "Standup"
    assert sent["message_id"] == row["id"]  # one-shot: the reminder id itself
    assert sent["cwd"] == "/w"  # the job's worktree
    assert sent["metadata"]["kind"] == "curator.reminder"
    assert sent["metadata"]["reminder_id"] == row["id"]
    assert sent["metadata"]["job_id"] == "job_1"
    assert sent["metadata"]["event_type"] == "DONE"
    assert sent["metadata"]["subscription_id"] is None
    delivered = store.get_reminder(row["id"])
    assert delivered["status"] == "delivered" and delivered["delivered_at"] is not None
    # A second tick never redelivers.
    assert notifier.process_reminders_once(NOW_EPOCH + 60)["delivered"] == 0
    assert len(fake.synthetic) == 1


def test_recurring_occurrence_uses_distinct_delivery_ids(store):
    fake = FakeHarness(worktree="/w")
    notifier = make_notifier(store, {"opencode": fake})
    row, _ = store.create_reminder(
        harness="opencode", session_id="ses_main", text="hourly ping",
        due_at=epoch_to_iso(NOW_EPOCH - 60), repeat_s=3600, cwd="/w",
    )
    notifier.process_reminders_once(NOW_EPOCH)
    notifier.process_reminders_once(NOW_EPOCH + 3600)
    assert [item["message_id"] for item in fake.synthetic] == [
        f"{row['id']}:{int(NOW_EPOCH - 60)}",
        f"{row['id']}:{int(NOW_EPOCH - 60 + 3600)}",
    ]
    assert store.get_reminder(row["id"])["status"] == "pending"


def test_pi_reminders_are_queued_without_any_subprocess(store):
    # No live PI RPC session exists: the harness adapter reports no live
    # transport, so the reminder is parked as queued (not failed, not spawned).
    class NoLivePi:
        def send_synthetic_message(self, *args, **kwargs):
            raise RuntimeError("no live PI RPC session for 'pi-session'")

    notifier = make_notifier(store, {"opencode": FakeHarness(), "pi": NoLivePi()})
    row, _ = store.create_reminder(harness="pi", session_id="pi-session", text="pi task", due_at=NOW)
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 0, "queued": 1, "failed": 0}
    queued = store.get_reminder(row["id"])
    assert queued["status"] == "queued" and queued["last_error"] is None
    assert [item["id"] for item in store.list_queued_pi_reminders()] == [row["id"]]
    assert store.list_queued_pi_reminders(session_id="other") == []
    # Queued is terminal for delivery: later ticks neither redeliver nor fail.
    assert notifier.process_reminders_once(NOW_EPOCH + 3600)["queued"] == 0
    assert store.get_reminder(row["id"])["status"] == "queued"


def test_pi_reminder_with_a_stale_cwd_is_parked_before_any_cwd_resolution(store, monkeypatch):
    # Regression: PI parking happens before any cwd resolution. A stale or
    # nonexistent cwd on a PI reminder is never inspected or resolved: the
    # row parks as queued with zero subprocess calls, and neither cwd seam
    # (the notifier's own resolution nor the harness runtime resolution) runs.
    resolution_calls: list[str] = []

    def record_notifier_resolution(self, row):  # pragma: no cover - must not run
        resolution_calls.append("notifier")
        return row.get("cwd")

    def record_harness_resolution(*args, **kwargs):  # pragma: no cover - must not run
        resolution_calls.append("harness")
        return ""

    monkeypatch.setattr(Notifier, "_resolve_cwd", record_notifier_resolution)
    monkeypatch.setattr(harness_mod, "resolve_runtime_cwd", record_harness_resolution)
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    notifier = make_notifier(store, {"opencode": client})
    stale = "/nonexistent/synthetic/stale/cwd"
    row, _ = store.create_reminder(
        harness="pi", session_id="pi-session", text="pi task", due_at=NOW, cwd=stale
    )
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 0, "queued": 1, "failed": 0}
    queued = store.get_reminder(row["id"])
    assert queued["status"] == "queued" and queued["last_error"] is None
    assert queued["cwd"] == stale  # the stale cwd stays informational metadata
    assert resolution_calls == []  # no cwd resolution attempted at all
    assert runner.calls == []  # zero subprocess calls


def test_delivery_failure_backs_off_and_isolates_rows(store):
    harness = PartialHarness(bad_session="ses_bad")
    notifier = make_notifier(store, {"opencode": harness}, max_attempts=2)
    bad, _ = store.create_reminder(
        harness="opencode", session_id="ses_bad", text="t", due_at=NOW, cwd="/w"
    )
    good, _ = store.create_reminder(
        harness="opencode", session_id="ses_good", text="t", due_at=NOW, cwd="/w"
    )
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 1, "queued": 0, "failed": 1}
    assert [item["session_id"] for item in harness.sent] == ["ses_good"]
    assert store.get_reminder(good["id"])["status"] == "delivered"
    bad_row = store.get_reminder(bad["id"])
    assert bad_row["status"] == "pending" and "session no longer exists" in bad_row["last_error"]
    assert bad_row["next_attempt_at"] == epoch_to_iso(NOW_EPOCH + 30)
    # After the backoff the second attempt runs; the budget (max_attempts=2)
    # is exhausted, so the reminder finishes as failed.
    counts2 = notifier.process_reminders_once(NOW_EPOCH + 30)
    assert counts2 == {"delivered": 0, "queued": 0, "failed": 1}
    assert store.get_reminder(bad["id"])["status"] == "failed"
    assert store.get_reminder(bad["id"])["attempts"] == 2


def test_reminder_without_cwd_or_job_still_delivers(store):
    # Delivery is keyed by the session id: with neither a reminder cwd nor a
    # job worktree, the notifier passes no directory and the harness resolves
    # a stable existing runtime directory at send time. The row delivers.
    fake = FakeHarness()
    notifier = make_notifier(store, {"opencode": fake})
    row, _ = store.create_reminder(harness="opencode", session_id="ses", text="t", due_at=NOW)
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 1, "queued": 0, "failed": 0}
    assert len(fake.synthetic) == 1
    assert fake.synthetic[0]["session_id"] == "ses"
    assert fake.synthetic[0]["cwd"] is None  # the harness resolves the directory
    assert store.get_reminder(row["id"])["status"] == "delivered"


def test_session_unavailable_failure_is_recorded_as_a_session_error(store):
    # A vanished session surfaces as a clear session error in the row, never
    # misclassified as a directory/cwd failure.
    runner = RecordingRunner(returncode=1, stderr="error: session ses_gone not found")
    client = OpenCodeClient(runner=runner, binary="opencode")
    notifier = make_notifier(store, {"opencode": client})
    row, _ = store.create_reminder(
        harness="opencode", session_id="ses_gone", text="t", due_at=NOW, cwd="/w"
    )
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 0, "queued": 0, "failed": 1}
    stored = store.get_reminder(row["id"])
    assert stored["status"] == "pending"
    assert "not available" in stored["last_error"] and "session" in stored["last_error"]
    assert "cwd" not in stored["last_error"].lower()


def test_reminder_parked_after_three_failures_to_dead_session(store):
    """After 3 delivery attempts to a dead session, the reminder is parked permanently.

    The notifier catches SessionUnavailableError and tracks attempts. On the 3rd
    failure, it marks the reminder as failed with "session unavailable after 3 attempts"
    instead of requeueing for another retry. This prevents infinite retries for
    sessions that will never reappear.
    """
    class DeadSessionHarness:
        """Always raises SessionUnavailableError for the target session."""
        def send_synthetic_message(self, session_id, **kwargs):
            from curator.harness import SessionUnavailableError
            raise SessionUnavailableError(session_id)

    notifier = make_notifier(store, {"opencode": DeadSessionHarness()}, max_attempts=10)
    row, _ = store.create_reminder(
        harness="opencode", session_id="dead_session", text="t", due_at=NOW, cwd="/w"
    )
    later, _ = store.create_reminder(
        harness="opencode", session_id="dead_session", text="later", due_at="2099-01-01T00:00:00+00:00", cwd="/w"
    )
    dead = store.create_subscription(harness="opencode", session_id="dead_session")
    other = store.create_subscription(harness="opencode", session_id="living_session")

    # First attempt: fails, requeued with backoff
    counts1 = notifier.process_reminders_once(NOW_EPOCH)
    assert counts1 == {"delivered": 0, "queued": 0, "failed": 1}
    stored1 = store.get_reminder(row["id"])
    assert stored1["status"] == "pending"
    assert stored1["attempts"] == 1

    # Second attempt: after backoff, fails again
    next_attempt = iso_to_epoch(stored1["next_attempt_at"])
    counts2 = notifier.process_reminders_once(next_attempt)
    assert counts2 == {"delivered": 0, "queued": 0, "failed": 1}
    stored2 = store.get_reminder(row["id"])
    assert stored2["status"] == "pending"
    assert stored2["attempts"] == 2

    # Third attempt: after backoff, fails and is PARKED permanently
    next_attempt2 = iso_to_epoch(stored2["next_attempt_at"])
    counts3 = notifier.process_reminders_once(next_attempt2)
    assert counts3 == {"delivered": 0, "queued": 0, "failed": 1}
    stored3 = store.get_reminder(row["id"])
    assert stored3["status"] == "failed"
    assert stored3["attempts"] == 3
    assert "session unavailable after 3 attempts" in stored3["last_error"]
    assert stored3["next_attempt_at"] is None  # no more retries
    # Its subscriptions end with it, so no new reminders are written for nobody.
    assert store.get_subscription(dead["id"])["status"] == "cancelled"
    assert store.get_subscription(other["id"])["status"] == "active"
    assert store.get_reminder(later["id"])["status"] == "cancelled"

    # Fourth tick: should not attempt delivery again (already parked)
    counts4 = notifier.process_reminders_once(next_attempt2 + 60)
    assert counts4 == {"delivered": 0, "queued": 0, "failed": 0}
    assert store.get_reminder(row["id"])["status"] == "failed"


def test_thread_starts_and_stops_cleanly(store):
    notifier = make_notifier(store, {}, poll_s=0.01)
    assert notifier.start() is True
    deadline = time.time() + 5
    while not any(t.name == "curator-reminders" for t in threading.enumerate()) and time.time() < deadline:
        time.sleep(0.01)
    assert any(t.name == "curator-reminders" for t in threading.enumerate())
    notifier.stop(timeout=5.0)
    assert not any(t.name == "curator-reminders" for t in threading.enumerate())
    # Stopping twice is safe.
    notifier.stop(timeout=1.0)


def test_zero_poll_disables_the_thread(store, monkeypatch):
    monkeypatch.setenv("CURATOR_REMINDER_POLL_S", "0")
    assert build_notifier(store, {}) is None
    notifier = make_notifier(store, {}, poll_s=0.0)
    assert notifier.start() is False
    assert not any(t.name == "curator-reminders" for t in threading.enumerate())


def test_build_notifier_reads_env(store, monkeypatch):
    monkeypatch.setenv("CURATOR_REMINDER_POLL_S", "7")
    monkeypatch.setenv("CURATOR_REMINDER_BATCH", "5")
    monkeypatch.setenv("CURATOR_REMINDER_MAX_ATTEMPTS", "2")
    notifier = build_notifier(store, {})
    assert notifier is not None
    assert notifier.config.poll_s == 7.0
    assert notifier.config.batch == 5
    assert notifier.config.max_attempts == 2
    monkeypatch.setenv("CURATOR_REMINDER_POLL_S", "not-a-number")
    with pytest.raises(RuntimeError):
        build_notifier(store, {})


# ------------------------------------------------------- subscriptions outbox
def make_sub(store: Store, **overrides) -> dict:
    defaults = {"harness": "opencode", "session_id": "ses-main", "cwd": "/w"}
    defaults.update(overrides)
    return store.create_subscription(**defaults)


@pytest.mark.parametrize("mutation", ["deleted", "moved"])
def test_subscription_directory_deleted_or_moved_after_creation_still_delivers(
    store, tmp_path, mutation
):
    # The subscription was created with a real directory that is then deleted
    # (or moved away) before delivery. The real OpenCodeClient must never see
    # the stale path: it resolves an existing runtime directory at send time,
    # so the fan-out reminder delivers instead of failing with FileNotFoundError.
    original = tmp_path / "worktree"
    original.mkdir()
    make_job(store, worktree=str(original))
    sub = make_sub(store, cwd=str(original))
    store.append_event("job_1", "DONE", {}, now=NOW)
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    notifier = make_notifier(store, {"opencode": client})
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 1
    if mutation == "deleted":
        original.rmdir()
    else:
        original.rename(tmp_path / "moved")
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 1, "queued": 0, "failed": 0}
    assert len(runner.calls) == 1
    used = runner.cwds[0]
    assert used != str(original) and os.path.isdir(used)
    rows = store.list_reminders(subscription_id=sub["id"])
    assert rows and rows[0]["status"] == "delivered"


def test_meaningful_events_enqueue_and_noise_is_skipped(store):
    fake = FakeHarness(worktree="/w")
    notifier = make_notifier(store, {"opencode": fake})
    make_job(store)
    sub = make_sub(store)
    store.append_event("job_1", "HEARTBEAT", {}, now=NOW)
    store.append_event("job_1", "STALL_CHECK", {"ok": True}, now=NOW)
    store.append_event("job_1", "JOB_STARTED", {"worktree": "/w"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 1
    rows = store.list_reminders(subscription_id=sub["id"])
    assert len(rows) == 1
    assert "JOB_STARTED" in rows[0]["text"] and "job_1" in rows[0]["text"]
    # A healthy stall check is noise; a stalled one is not.
    store.append_event("job_1", "STALL_CHECK", {"stalled": False}, now=NOW)
    store.append_event("job_1", "STALLED", {"session_id": "s"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH + 1) == 1
    assert "STALLED" in store.list_reminders(subscription_id=sub["id"])[0]["text"]


def test_event_filter_and_job_scope(store):
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store, "job_1")
    make_job(store, "job_2")
    filtered = make_sub(store, events=["COMMIT"])
    scoped = make_sub(store, job_id="job_2")
    all_jobs = make_sub(store)
    store.append_event("job_1", "COMMIT", {"sha": "b" * 40, "subject": "one"}, now=NOW)
    store.append_event("job_1", "DONE", {}, now=NOW)
    store.append_event("job_2", "COMMIT", {"sha": "c" * 40, "subject": "two"}, now=NOW)
    store.append_event("job_2", "DONE", {}, now=NOW)
    # 2 commits (filtered) + 2 job_2 events (scoped) + 4 (all-jobs).
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 8
    # The events filter keeps only commits, for every job.
    filtered_rows = store.list_reminders(subscription_id=filtered["id"])
    assert len(filtered_rows) == 2
    assert {row["job_id"] for row in filtered_rows} == {"job_1", "job_2"}
    # A job-scoped subscription never sees the other job's events.
    scoped_rows = store.list_reminders(subscription_id=scoped["id"])
    assert len(scoped_rows) == 2
    assert {row["job_id"] for row in scoped_rows} == {"job_2"}
    # An all-jobs subscription (job_id None) sees both jobs' commits and done.
    all_rows = store.list_reminders(subscription_id=all_jobs["id"])
    assert len(all_rows) == 4
    # Restart simulation: a fresh notifier resumes from the durable cursors
    # and a rewound cursor plus idempotency keys still never duplicate.
    restarted = make_notifier(store, {"opencode": FakeHarness()})
    for sub in (filtered, scoped, all_jobs):
        store.advance_subscription_cursor(sub["id"], 0, NOW)
    assert restarted.process_subscriptions_once(NOW_EPOCH + 5) == 0
    assert len(store.list_reminders(subscription_id=all_jobs["id"])) == 4


def test_issue_and_terminal_delivery_semantics(store):
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store, delivery="queue", urgent_delivery="steer")
    store.append_event("job_1", "STALLED", {"session_id": "s"}, now=NOW)
    store.append_event("job_1", "DONE", {}, now=NOW)
    notifier.process_subscriptions_once(NOW_EPOCH)
    rows = {row["metadata"]["event_type"]: row for row in store.list_reminders(subscription_id=sub["id"])}
    assert rows["STALLED"]["delivery"] == "steer"  # urgent semantics for issues
    assert rows["DONE"]["delivery"] == "queue"  # the subscription delivery for terminals
    stalled = rows["STALLED"]
    assert stalled["text"].startswith("[Curator] job_1")
    assert "STALLED" in stalled["text"] and "running" in stalled["text"]
    assert stalled["metadata"]["subscription_id"] == sub["id"]
    assert stalled["metadata"]["job_id"] == "job_1"
    assert stalled["idempotency_key"] == f"sub:{sub['id']}:job_1:{stalled['metadata']['sequence']}"


def test_progress_coalesces_into_one_digest_and_terminal_flushes(store):
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store, digest_interval_s=600)
    base = NOW_EPOCH
    store.append_event("job_1", "JOB_STARTED", {}, now=NOW)
    store.append_event("job_1", "ATTEMPT_STARTED", {"attempt_id": "att_1"}, now=NOW)
    store.append_event("job_1", "COMMIT", {"sha": "d" * 40, "subject": "land it"}, now=NOW)
    notifier.process_subscriptions_once(base)
    digests = store.list_reminders(subscription_id=sub["id"], kind="digest")
    assert len(digests) == 1
    digest = digests[0]
    # One digest, not one message per event, due one interval out.
    assert digest["due_at"] == epoch_to_iso(base + 600)
    assert digest["text"].startswith("[Curator] job_1")
    assert "ATTEMPT_STARTED" in digest["text"] and "land it" in digest["text"]
    # More progress merges into the same open digest. NUDGED is not in the
    # default event set, so use a default progress event (a second commit).
    store.append_event("job_1", "COMMIT", {"sha": "e" * 40, "subject": "land it too"}, now=NOW)
    notifier.process_subscriptions_once(base + 10)
    digests = store.list_reminders(subscription_id=sub["id"], kind="digest")
    assert len(digests) == 1 and "land it too" in digests[0]["text"]
    # A terminal event flushes the digest: it is due immediately.
    store.append_event("job_1", "DONE", {}, now=NOW)
    notifier.process_subscriptions_once(base + 20)
    flushed = store.get_reminder(digest["id"])
    assert flushed["due_at"] == epoch_to_iso(base + 20)
    terminal = [r for r in store.list_reminders(subscription_id=sub["id"]) if r["kind"] == "reminder"]
    assert any("DONE" in row["text"] for row in terminal)


def test_digest_disabled_delivers_progress_immediately(store):
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    make_sub(store, digest_interval_s=0)
    store.append_event("job_1", "COMMIT", {"sha": "e" * 40, "subject": "solo"}, now=NOW)
    notifier.process_subscriptions_once(NOW_EPOCH)
    rows = store.list_reminders(kind="reminder")
    assert len(rows) == 1 and "solo" in rows[0]["text"]
    assert store.list_reminders(kind="digest") == []


def test_replayed_events_never_duplicate(store):
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store)
    store.append_event("job_1", "FAILED", {"reason": "boom"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 1
    # Replaying the very same events (cursor rewind) is a no-op.
    store.advance_subscription_cursor(sub["id"], 0, NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH + 1) == 0
    assert len(store.list_reminders(subscription_id=sub["id"])) == 1


def test_digest_text_respects_bounds(store):
    row, _ = store.create_reminder(
        harness="opencode", session_id="s", text="header", due_at=NOW, kind="digest"
    )
    for index in range(500):
        line = f"- EVENT_{index}: {'x' * 60}"
        store.append_to_digest(row["id"], line, NOW)
    text = store.get_reminder(row["id"])["text"]
    assert len(text) <= store_mod.MAX_REMINDER_TEXT_CHARS
    assert text.startswith("header")
    # The newest lines survive; the oldest are dropped.
    assert "EVENT_499" in text and "EVENT_0:" not in text


# ------------------------------------------------------------- message texts
def test_message_text_builders():
    job = {"id": "job_9", "kind": "backend_agentic", "state": "awaiting_review"}
    text = subscription_message(job, "FAILED", {"reason": "verification failed after 3 attempts"})
    assert text == "[Curator] job_9 (backend_agentic) FAILED (awaiting_review): verification failed after 3 attempts"
    commit = subscription_message(job, "COMMIT", {"sha": "f" * 40, "subject": "fix the router"})
    assert commit == f"[Curator] job_9 (backend_agentic) COMMIT (awaiting_review): {'f' * 12} fix the router"
    assert event_detail("DONE", {}) == ""
    assert subscription_message(None, "DONE", {}) == "[Curator] ? (job) DONE (?)"
    long_reason = "r" * 500
    assert len(event_detail("FAILED", {"reason": long_reason})) == 200


def test_default_subscription_events_cover_the_brief():
    # Starts, commits, issues, terminals, review findings/approval.
    for event in ("JOB_STARTED", "ATTEMPT_STARTED", "COMMIT", "STALLED", "FAILED",
                  "NEEDS_HUMAN", "AI_REVIEW_FINDINGS", "DONE", "REVIEWED",
                  "AI_REVIEW_APPROVED", "AI_REVIEW_FALLBACK", "CANCELLED"):
        assert event in DEFAULT_SUBSCRIPTION_EVENTS
    # Heartbeats are never in any subscription list.
    assert "HEARTBEAT" not in DEFAULT_SUBSCRIPTION_EVENTS
    assert "STALL_CHECK" not in DEFAULT_SUBSCRIPTION_EVENTS


# ------------------------------------------------- fixup regression tests
def test_new_subscription_does_not_replay_history(store):
    # FIX 1: a subscription created after events already exist must not replay
    # the historical events; it starts at the high-water mark.
    fake = FakeHarness(worktree="/w")
    notifier = make_notifier(store, {"opencode": fake})
    make_job(store)
    store.append_event("job_1", "JOB_STARTED", {"worktree": "/w"}, now=NOW)
    store.append_event("job_1", "COMMIT", {"sha": "a" * 40, "subject": "old work"}, now=NOW)
    store.append_event("job_1", "DONE", {}, now=NOW)
    sub = make_sub(store, digest_interval_s=0)
    # Processing delivers nothing: the whole backlog predates the subscription.
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 0
    assert store.list_reminders(subscription_id=sub["id"]) == []
    # An event appended after creation is delivered exactly once.
    store.append_event("job_1", "COMMIT", {"sha": "b" * 40, "subject": "the new commit"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH + 1) == 1
    rows = store.list_reminders(subscription_id=sub["id"])
    assert len(rows) == 1
    assert "the new commit" in rows[0]["text"] and "old work" not in rows[0]["text"]


def test_default_event_set_skips_non_default_and_unknown(store):
    # FIX 2: with events omitted, only the default set is delivered.
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store, digest_interval_s=0)
    # NUDGED and ROUTES_DEMOTED are progress events outside the default set;
    # an unknown type is not a subscription event at all.
    store.append_event("job_1", "NUDGED", {"nudge": 1}, now=NOW)
    store.append_event("job_1", "ROUTES_DEMOTED", {"route": "r1"}, now=NOW)
    store.append_event("job_1", "TOTALLY_UNKNOWN_EVENT", {}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 0
    assert store.list_reminders(subscription_id=sub["id"]) == []
    # A default-set event is delivered.
    store.append_event("job_1", "COMMIT", {"sha": "c" * 40, "subject": "kept"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH + 1) == 1
    rows = store.list_reminders(subscription_id=sub["id"])
    assert len(rows) == 1 and "kept" in rows[0]["text"]


def test_explicit_event_list_overrides_default(store):
    # FIX 2: an explicit list overrides the default set, even for a non-default
    # event such as ROUTES_DEMOTED.
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store, events=["ROUTES_DEMOTED"], digest_interval_s=0)
    store.append_event("job_1", "ROUTES_DEMOTED", {"route": "r1", "reason": "slow"}, now=NOW)
    # COMMIT is in the default set but not in this explicit list, so it is skipped.
    store.append_event("job_1", "COMMIT", {"sha": "d" * 40, "subject": "ignored"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 1
    rows = store.list_reminders(subscription_id=sub["id"])
    assert len(rows) == 1
    assert "ROUTES_DEMOTED" in rows[0]["text"] and "ignored" not in rows[0]["text"]


def test_noise_suppressed_even_when_explicitly_listed(store):
    # FIX 2: the noise filter runs before the event-list filter, so heartbeats
    # and healthy stall checks stay suppressed even when named explicitly.
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store, events=["HEARTBEAT", "STALL_CHECK", "COMMIT"], digest_interval_s=0)
    store.append_event("job_1", "HEARTBEAT", {}, now=NOW)
    store.append_event("job_1", "STALL_CHECK", {"ok": True}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH) == 0
    assert store.list_reminders(subscription_id=sub["id"]) == []
    store.append_event("job_1", "COMMIT", {"sha": "e" * 40, "subject": "loud"}, now=NOW)
    assert notifier.process_subscriptions_once(NOW_EPOCH + 1) == 1


def test_digest_truncation_keeps_newest_and_ellipses(store):
    # FIX 3: bounded construction keeps the header and the newest line, drops
    # the oldest first, and never exceeds the bound.
    header = "H" * 500
    body = [f"line-{i}: " + "y" * 200 for i in range(50)]
    newest = "NEWEST " + "z" * 100
    text = store_mod.bounded_digest_text(header, body, newest)
    assert len(text) <= store_mod.MAX_REMINDER_TEXT_CHARS
    assert text.startswith("H" * 500)  # the header is preserved verbatim
    assert text.endswith(newest)  # the newest line survives in full
    assert "line-0:" not in text  # the oldest body line is dropped
    # When the newest line alone exceeds the remaining budget it is truncated
    # with a trailing ellipsis so it stays present and readable.
    huge = "Q" * (store_mod.MAX_REMINDER_TEXT_CHARS + 100)
    out = store_mod.bounded_digest_text("hdr", [], huge)
    assert len(out) <= store_mod.MAX_REMINDER_TEXT_CHARS
    assert out.startswith("hdr\n")
    assert out.endswith("...")


def test_append_to_digest_long_header_keeps_newest(store):
    # FIX 3: a long header plus many long lines keeps the newest line and drops
    # the oldest, staying within the bound.
    long_header = "HEAD " + "h" * 600
    row, _ = store.create_reminder(
        harness="opencode", session_id="s", text=long_header, due_at=NOW, kind="digest"
    )
    for index in range(60):
        store.append_to_digest(row["id"], f"- EVENT_{index}: " + "x" * 120, NOW)
    text = store.get_reminder(row["id"])["text"]
    assert len(text) <= store_mod.MAX_REMINDER_TEXT_CHARS
    assert text.startswith(long_header)  # the long header is preserved
    assert "EVENT_59" in text  # the newest line survives
    assert "EVENT_0:" not in text  # the oldest line is dropped


def test_stale_claim_is_recovered_and_redelivered(store):
    # FIX 4: a 'delivering' row left behind by a crash is recovered and retried
    # while attempts remain.
    fake = FakeHarness(worktree="/w")
    notifier = make_notifier(store, {"opencode": fake}, stale_claim_s=300.0)
    make_job(store)
    row, _ = store.create_reminder(
        harness="opencode", session_id="ses-main", text="stale task",
        due_at=epoch_to_iso(NOW_EPOCH - 100), cwd="/w",
    )
    # Simulate a crash: the row is claimed (delivering) but the worker died.
    claimed = store.claim_due_reminders(epoch_to_iso(NOW_EPOCH - 50))
    assert len(claimed) == 1
    assert store.get_reminder(row["id"])["status"] == "delivering"
    # Backdate the claim timestamp so it looks older than the stale threshold.
    store.execute(
        "UPDATE reminders SET updated_at=? WHERE id=?",
        (epoch_to_iso(NOW_EPOCH - 1000), row["id"]),
    )
    # The next tick recovers the stale claim and delivers it.
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts["delivered"] == 1
    assert store.get_reminder(row["id"])["status"] == "delivered"
    assert any(s["text"] == "stale task" for s in fake.synthetic)


def test_stale_claim_exhausted_marks_failed(store):
    # FIX 4: a stale claim with the attempt budget exhausted is failed, not
    # retried forever.
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    row, _ = store.create_reminder(
        harness="opencode", session_id="ses-main", text="doomed",
        due_at=epoch_to_iso(NOW_EPOCH - 100), cwd="/w",
    )
    store.execute(
        "UPDATE reminders SET status='delivering', attempts=5, updated_at=? WHERE id=?",
        (epoch_to_iso(NOW_EPOCH - 1000), row["id"]),
    )
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts["delivered"] == 0
    failed = store.get_reminder(row["id"])
    assert failed["status"] == "failed"
    assert "attempt budget exhausted" in (failed["last_error"] or "")


def test_fresh_claim_not_recovered(store):
    # FIX 4: a claim made moments ago is not stale and must not be stolen.
    row, _ = store.create_reminder(
        harness="opencode", session_id="ses-main", text="fresh",
        due_at=epoch_to_iso(NOW_EPOCH - 10), cwd="/w",
    )
    claimed = store.claim_due_reminders(epoch_to_iso(NOW_EPOCH))
    assert len(claimed) == 1
    assert store.get_reminder(row["id"])["status"] == "delivering"
    result = store.recover_stale_claims(epoch_to_iso(NOW_EPOCH), older_than_s=300, max_attempts=5)
    assert result == {"recovered": 0, "failed": 0}
    assert store.get_reminder(row["id"])["status"] == "delivering"


def test_progress_digest_not_duplicated_on_replay(store):
    # FIX 5: a crash after the digest write but before the cursor advance must
    # not re-append the same event on replay; the event receipt dedupes it.
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    make_job(store)
    sub = make_sub(store, digest_interval_s=600)
    base = NOW_EPOCH
    store.append_event("job_1", "COMMIT", {"sha": "a" * 40, "subject": "dupcheck"}, now=NOW)
    assert notifier.process_subscriptions_once(base) == 1
    digests = store.list_reminders(subscription_id=sub["id"], kind="digest")
    assert len(digests) == 1
    assert digests[0]["text"].count("dupcheck") == 1
    # Simulate a crash before the cursor commit: rewind the cursor directly and
    # reprocess the very same event.
    store.execute("UPDATE job_subscriptions SET last_event_rowid=0 WHERE id=?", (sub["id"],))
    assert notifier.process_subscriptions_once(base + 10) == 0
    digests = store.list_reminders(subscription_id=sub["id"], kind="digest")
    assert len(digests) == 1
    # The replayed event did not append a duplicate digest line.
    assert store.get_reminder(digests[0]["id"])["text"].count("dupcheck") == 1


def test_migration_010_upgrades_a_database_at_version_9(tmp_path):
    # FIX 5: migration 010 runs on a database already at version 9 (009
    # applied) and creates the event receipt table.
    path = str(tmp_path / "v9.db")
    conn = sqlite3.connect(path)
    for migration in store_mod._MIGRATIONS[:9]:
        migration(conn)
    conn.execute("PRAGMA user_version=9")
    conn.commit()
    conn.close()
    store = Store(path)
    assert store.schema_version == len(store_mod._MIGRATIONS)
    tables = {row["name"] for row in store.fetchall("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "subscription_event_receipts" in tables
    cols = {row["name"] for row in store.fetchall("PRAGMA table_info(subscription_event_receipts)")}
    assert {"subscription_id", "job_id", "event_rowid", "created_at"} <= cols
    store.close()
