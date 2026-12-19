"""Session notifications: migration 009, the outbox store, the OpenCode
adapter, the reminder scheduler, and the subscription fan-out.

Everything runs on a temporary SQLite database with fake harnesses: no
network, no OpenCode CLI, no PI process, no session-file writes.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time

import pytest

from curator import store as store_mod
from curator.harness import CommandResult, OpenCodeClient
from curator.notifier import (
    DEFAULT_SUBSCRIPTION_EVENTS,
    Notifier,
    NotifierConfig,
    build_notifier,
    event_detail,
    subscription_message,
)
from curator.store import Store, epoch_to_iso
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
    """A CommandRunner that records argv and answers with canned JSON."""

    def __init__(self, stdout: str = "{}", returncode: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.stdout = stdout
        self.returncode = returncode

    def __call__(self, argv, *, cwd=None, timeout=None, **kwargs) -> CommandResult:
        self.calls.append(list(argv))
        return CommandResult(list(argv), self.returncode, self.stdout, "")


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


# ------------------------------------------------------------- migration 009
def test_migration_009_upgrades_a_database_at_version_8(tmp_path):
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
    assert store.schema_version == 9
    tables = {row["name"] for row in store.fetchall("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"reminders", "job_subscriptions"} <= tables
    indexes = {row["name"] for row in store.fetchall("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"reminders_due", "reminders_session", "reminders_job", "reminders_subscription"} <= indexes
    store.close()


def test_migrations_tuple_registers_009_last():
    assert len(store_mod._MIGRATIONS) == 9
    assert store_mod._MIGRATIONS[-1] is store_mod._migration_009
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
    sub = store.create_subscription(harness="opencode", session_id="ses-main", label="main")
    assert sub["status"] == "active" and sub["events"] is None and sub["last_event_rowid"] == 0
    assert store.get_subscription(sub["id"])["id"] == sub["id"]
    assert store.list_subscriptions(session_id="ses-main")[0]["id"] == sub["id"]

    make_job(store)
    store.append_event("job_1", "COMMIT", {"sha": "a" * 40}, now=NOW)
    events = store.events_since_rowid(0)
    assert len(events) == 1
    store.advance_subscription_cursor(sub["id"], events[0]["rowid"], NOW)
    assert store.get_subscription(sub["id"])["last_event_rowid"] == events[0]["rowid"]
    # The cursor never moves backwards.
    store.advance_subscription_cursor(sub["id"], 1, NOW)
    assert store.get_subscription(sub["id"])["last_event_rowid"] == events[0]["rowid"]
    assert store.events_since_rowid(events[0]["rowid"]) == []

    assert store.cancel_subscription(sub["id"])["status"] == "cancelled"
    assert store.cancel_subscription(sub["id"])["status"] == "cancelled"
    assert store.cancel_subscription("sub_missing") is None
    paused = store.set_subscription_status(sub["id"], "paused")
    assert paused["status"] == "paused"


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
        "id": "rem_9:123",
        "text": "hello",
        "description": "Curator reminder",
        "metadata": {"kind": "curator.reminder"},
        "delivery": "queue",  # follow_up maps to queue for OpenCode
        "resume": False,
    }


def test_send_synthetic_message_fails_cleanly_without_session_or_cwd():
    runner = RecordingRunner()
    client = OpenCodeClient(runner=runner, binary="opencode")
    with pytest.raises(ValueError):
        client.send_synthetic_message("", cwd="/w", text="t", message_id="m")
    with pytest.raises(ValueError):
        client.send_synthetic_message("ses_1", cwd="  ", text="t", message_id="m")
    assert runner.calls == []  # nothing spawned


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
    # The PI harness is never called; a raising stand-in proves it, and no
    # subprocess runner or session file is touched anywhere in the path.
    class NoPi:
        def send_synthetic_message(self, *args, **kwargs):
            raise AssertionError("PI must never receive a live delivery")

    notifier = make_notifier(store, {"opencode": FakeHarness(), "pi": NoPi()})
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


def test_reminder_without_cwd_or_job_fails_cleanly(store):
    notifier = make_notifier(store, {"opencode": FakeHarness()})
    row, _ = store.create_reminder(harness="opencode", session_id="ses", text="t", due_at=NOW)
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts["failed"] == 1
    stored = store.get_reminder(row["id"])
    assert stored["status"] == "pending" and "no cwd" in stored["last_error"]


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
    # More progress merges into the same open digest.
    store.append_event("job_1", "NUDGED", {"nudge": 1, "why": "quiet"}, now=NOW)
    notifier.process_subscriptions_once(base + 10)
    digests = store.list_reminders(subscription_id=sub["id"], kind="digest")
    assert len(digests) == 1 and "NUDGED" in digests[0]["text"]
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
