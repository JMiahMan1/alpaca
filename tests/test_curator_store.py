"""SQLite core: migrations, transactions, event dedupe, retention."""

from __future__ import annotations

import time

import pytest

from curator import store as store_mod
from curator.store import Store


def test_migrations_apply_in_order_and_record_version(tmp_path):
    store = Store(tmp_path / "curator.db")
    assert store.schema_version == 7
    tables = {row["name"] for row in store.fetchall("SELECT name FROM sqlite_master WHERE type='table'")}
    for required in (
        "providers",
        "provider_accounts",
        "provider_status",
        "models",
        "routes",
        "probes",
        "provider_limits",
        "observations",
        "scores",
        "selections",
        "jobs",
        "attempts",
        "sessions",
        "job_events",
        "reviews",
        "approvals",
        "leases",
        "sweep_log",
    ):
        assert required in tables
    store.close()


def test_migrations_are_idempotent_on_reopen(tmp_path):
    path = tmp_path / "curator.db"
    first = Store(path)
    first.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_1', '/w', 'queued', 't', 't')"
    )
    first.close()
    second = Store(path)
    assert second.schema_version == 7
    # Migration 007: the harness column, defaulted for every pre-existing row.
    assert second.job("job_1")["worktree"] == "/w"
    assert second.job("job_1")["harness"] == "opencode"
    second.close()


def test_events_get_monotonic_sequences_and_dedupe(tmp_path):
    store = Store(tmp_path / "curator.db")
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_1', '/w', 'running', 't', 't')"
    )
    first = store.append_event("job_1", "HEARTBEAT", {"a": 1}, dedupe_key="beat:1")
    second = store.append_event("job_1", "COMMIT", {"sha": "abc"})
    third = store.append_event("job_1", "STALL_CHECK", {"b": 2}, dedupe_key="beat:1")
    assert first["sequence"] < second["sequence"]
    assert third["sequence"] == first["sequence"]  # a repeat dedupe key stores nothing new
    assert third["type"] == "HEARTBEAT"
    types = [event["type"] for event in store.events("job_1")]
    assert types == ["HEARTBEAT", "COMMIT"]
    store.close()


def test_transaction_rolls_back_on_error(tmp_path):
    store = Store(tmp_path / "curator.db")
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_1', '/w', 'running', 't', 't')"
    )
    with pytest.raises(RuntimeError), store.transaction():
        store.execute("INSERT INTO job_events (job_id, sequence, type, created_at) VALUES ('job_1', 1, 'X', 't')")
        raise RuntimeError("boom")
    assert store.fetchone("SELECT * FROM job_events WHERE job_id='job_1'") is None
    store.close()


def test_retention_sweep_deletes_only_old_rows(tmp_path):
    store = Store(tmp_path / "curator.db")
    now = time.time()
    old = store_mod.epoch_to_iso(now - 200 * 86400)
    recent = store_mod.utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at, brief_path) VALUES ('old', '/w', 'done', ?, ?, ?)",
        (old, old, "/b"),
    )
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at, brief_path)"
        " VALUES ('new', '/w', 'done', ?, ?, '/b')",
        (recent, recent),
    )
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('live', '/w', 'running', ?, ?)",
        (old, old),
    )
    counts = store.retention_sweep(now)
    assert counts["finished_jobs"] == 1
    assert store.job("old") is None
    assert store.job("new") is not None
    assert store.job("live") is not None  # a running job is never swept
    store.close()


def test_retention_sweep_deletes_reviews_and_approvals_with_the_job(tmp_path):
    # Foreign keys are on: a finished job with a review or an approval must
    # sweep cleanly, or every retention pass fails on the parent delete.
    store = Store(tmp_path / "curator.db")
    now = time.time()
    old = store_mod.epoch_to_iso(now - 200 * 86400)
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at, brief_path)"
        " VALUES ('old', '/w', 'done', ?, ?, ?)",
        (old, old, "/b"),
    )
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, created_at) VALUES ('old', 1, 'accepted', ?)",
        (old,),
    )
    store.execute("INSERT INTO approvals (id, job_id, kind) VALUES ('ap_1', 'old', 'paid_dispatch')")
    counts = store.retention_sweep(now)
    assert counts["finished_jobs"] == 1
    assert store.job("old") is None
    assert store.fetchone("SELECT * FROM reviews") is None
    assert store.fetchone("SELECT * FROM approvals") is None
    store.close()


def test_money_and_time_helpers_are_utc_iso(tmp_path):
    store = Store(tmp_path / "curator.db")
    stamp = store_mod.utc_now_iso()
    assert "+00:00" in stamp
    epoch = store_mod.iso_to_epoch(stamp)
    assert epoch is not None and abs(epoch - time.time()) < 5
    store.close()
