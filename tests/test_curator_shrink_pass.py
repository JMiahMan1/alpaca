"""The pass that rewrites old choices: started by the sweep, beside running jobs."""

from __future__ import annotations

import json

import pytest

from curator import shrink
from curator.store import Store, utc_now_iso


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "curator.db") as opened:
        yield opened


def add_job(store: Store, job_id: str, state: str) -> None:
    now = utc_now_iso()
    store.execute("INSERT INTO jobs (id, state, created_at, updated_at) VALUES (?,?,?,?)", (job_id, state, now, now))


def add_old_choices(store: Store, count: int) -> None:
    ranked = [{"route_id": f"r{i}", "native_id": f"m{i}", "score": 1.0, "reasons": ["x" * 200]} for i in range(60)]
    excluded = [{"route_id": f"e{i}", "native_id": f"n{i}", "reason": "no tools", "detail": "y" * 300} for i in range(90)]
    for i in range(count):
        store.execute(
            "INSERT INTO selections (id, request_metadata_json, policy_version, scoring_version, ranked_json, excluded_json, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (f"sel{i}", "{}", "p", "s", json.dumps(ranked), json.dumps(excluded), utc_now_iso()),
        )


def pending(store: Store) -> int:
    return store.fetchone("SELECT COUNT(*) AS n FROM selections WHERE shrunk_at IS NULL")["n"]


def test_one_pass_rewrites_more_than_one_batch_while_a_job_runs(store):
    add_job(store, "job_a", "running")
    add_old_choices(store, shrink.SELECTIONS_PER_CALL * 3 + 1)
    report = shrink.shrink_pass(store, pause_s=0)
    assert report["selections_rewritten"] == shrink.SELECTIONS_PER_CALL * 3 + 1
    assert pending(store) == 0
    row = store.fetchone("SELECT ranked_json, excluded_json FROM selections WHERE id='sel0'")
    assert json.loads(row["ranked_json"])["total"] == 60
    assert json.loads(row["excluded_json"])["by_reason"]["no tools"]["count"] == 90


@pytest.mark.parametrize(("state", "rebuilt"), [("running", False), ("queued", True), ("done", True)])
def test_the_file_is_rebuilt_only_when_no_job_is_running(store, monkeypatch, state, rebuilt):
    add_job(store, "job_a", state)
    calls = []
    monkeypatch.setattr(shrink, "reclaim_space", lambda s: calls.append(1))
    shrink.shrink_pass(store, pause_s=0)
    assert bool(calls) is rebuilt


def test_the_space_goes_back_to_the_disk(store):
    add_old_choices(store, 60)
    before = store.path.stat().st_size + store.database_size()["reclaimable_bytes"]
    while shrink.shrink_pending_selections(store):
        pass
    result = shrink.reclaim_space(store, min_reclaim_bytes=1)
    store.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert result is not None
    assert store.path.stat().st_size < before / 3
    assert store.fetchone("SELECT COUNT(*) AS n FROM selections")["n"] == 60


def test_a_pass_stops_at_its_time_limit_and_when_a_drain_starts(store):
    add_old_choices(store, 30)
    assert shrink.shrink_pass(store, seconds=0)["selections_rewritten"] == 0
    assert shrink.shrink_pass(store, stop=lambda: True)["selections_rewritten"] == 0
    assert pending(store) == 30


def test_too_little_free_space_is_said_and_nothing_is_changed(store, monkeypatch):
    add_old_choices(store, 3)
    monkeypatch.setattr(shrink, "_free_bytes", lambda s: 1)
    assert "not enough free disk space" in shrink.shrink_pass(store)["refused"]
    assert pending(store) == 3


def test_a_rebuild_keeps_each_subscriptions_place(store, monkeypatch):
    """SQLite may number the rows anew when it rebuilds the file; here it does."""
    add_job(store, "job_a", "done")
    for number in range(6):
        store.append_event("job_a", f"E{number}", {})
    store.execute("DELETE FROM job_events WHERE type IN ('E0', 'E1')")
    now = utc_now_iso()
    store.execute(
        "INSERT INTO job_subscriptions (id, harness, session_id, status, last_event_rowid, created_at, updated_at)"
        " VALUES ('s', 'opencode', 'ses', 'active', 4, ?, ?)", (now, now))
    real = store.execute

    def execute(sql, params=()):
        if sql == "VACUUM":
            return real("UPDATE job_events SET rowid = rowid - 2")
        return real(sql, params)

    monkeypatch.setattr(store, "execute", execute)
    shrink.reclaim_space(store, min_reclaim_bytes=0)
    cursor = store.fetchone("SELECT last_event_rowid AS n FROM job_subscriptions")["n"]
    assert [event["type"] for event in store.events_since_rowid(cursor)] == ["E4", "E5"]


def test_a_start_gives_the_space_back_whatever_the_job_rows_say(store):
    add_job(store, "busy", "running")
    add_old_choices(store, 60)
    assert shrink.reclaim_at_start(store) is None  # the file is full: nothing to gain
    while shrink.shrink_pending_selections(store):
        pass
    store.execute("CREATE TABLE filler (b BLOB)")
    store.execute("INSERT INTO filler VALUES (zeroblob(?))", (shrink.VACUUM_MIN_RECLAIM_BYTES * 2,))
    store.execute("DROP TABLE filler")

    result = shrink.reclaim_at_start(store)

    assert result is not None
    assert store.fetchone("SELECT COUNT(*) AS n FROM selections")["n"] == 60
    assert shrink.reclaim_at_start(store) is None
