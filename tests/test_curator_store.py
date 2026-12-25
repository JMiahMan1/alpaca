"""SQLite core: migrations, transactions, event dedupe, retention."""

from __future__ import annotations

import time

import pytest

from curator import store as store_mod
from curator.store import _MIGRATIONS, Store


def test_migrations_apply_in_order_and_record_version(tmp_path):
    store = Store(tmp_path / "curator.db")
    assert store.schema_version == len(_MIGRATIONS)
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
        "route_health",
        "reminders",
        "job_subscriptions",
        "subscription_event_receipts",
        "review_comments",
        "task_files",
        "task_file_items",
    ):
        assert required in tables
    # Migration 021 adds the work-done tally columns; the tally itself is
    # computed on read, so no aggregate table is stored. Migration 022 adds
    # the project (repository) column a job saves at creation.
    job_columns = {row["name"] for row in store.fetchall("PRAGMA table_info(jobs)")}
    for column in (
        "commits_on_finish",
        "lines_added_on_finish",
        "lines_removed_on_finish",
        "files_changed_on_finish",
        "work_seconds_on_finish",
        "work_excluded_shas_json",
        "work_stats_backfilled",
        "plan_item",
        "project",
        "step",
        "step_size",
    ):
        assert column in job_columns
    store.close()


def test_migrations_are_idempotent_on_reopen(tmp_path):
    path = tmp_path / "curator.db"
    first = Store(path)
    first.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_1', '/w', 'queued', 't', 't')"
    )
    first.close()
    second = Store(path)
    assert second.schema_version == len(_MIGRATIONS)
    # Migration 007: the harness column, defaulted for every pre-existing row.
    assert second.job("job_1")["worktree"] == "/w"
    assert second.job("job_1")["harness"] == "opencode"
    # Migration 024: rejection tracking columns, NULL for pre-existing rows.
    assert second.job("job_1")["rejection_reason"] is None
    assert second.job("job_1")["follow_up_job_id"] is None
    assert second.job("job_1")["continues_job_id"] is None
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


def test_route_health_record_failure_and_success_real_store(tmp_path):
    """Integration test for route_health write helpers with real Store/migrations.

    Verifies that record_route_failure and record_route_success work correctly
    without the fatal SQL bug (routes table has no account_id column).
    """
    from curator.store import (
        get_cooling_routes,
        is_route_cooling,
        record_route_failure,
        record_route_success,
    )

    store = Store(tmp_path / "curator.db")

    # Seed minimal provider/model/route
    now = time.time()
    stamp = store_mod.epoch_to_iso(now)
    store.execute(
        "INSERT INTO providers (id, adapter, account_group, privacy_class, config_version, created_at)"
        " VALUES ('test_provider', 'test', 'account:test', 'hosted', 1, ?)",
        (stamp,),
    )
    store.execute(
        "INSERT INTO models (id, family, snapshot, created_at) VALUES ('test_model', 'test-family', '', ?)",
        (stamp,),
    )
    route_id = "test_route_1"
    store.execute(
        "INSERT INTO routes (id, provider_id, model_id, native_id, display_name, access_type, free,"
        " quota_group, concurrency_group, privacy_class, context_tokens, context_provenance,"
        " tool_support, vision, enabled, deny_reason, tombstoned, first_seen_at, last_seen_at)"
        " VALUES (?, 'test_provider', 'test_model', 'test/test-model', 'Test Model', 'api', 1,"
        " 'quota:test', 'account:test', 'hosted', 32768, 'reported', 1, 0, 1, NULL, 0, ?, ?)",
        (route_id, stamp, stamp),
    )

    # Record a failure - should not raise OperationalError about missing account_id column
    record_route_failure(
        store,
        route_id=route_id,
        model_id="test_model",
        provider_id="test_provider",
        account_id=None,  # routes table has no account_id
        error_class="rate_limited",
        now_epoch=now,
    )

    # Verify failure was recorded with cooldown
    health = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    assert health is not None
    assert health["failure_count"] == 1
    assert health["last_failure_class"] == "rate_limited"
    assert health["cooldown_until"] is not None
    assert is_route_cooling(store, route_id, now_epoch=now)

    # Record a success - should clear cooldown
    record_route_success(
        store,
        route_id=route_id,
        model_id="test_model",
        provider_id="test_provider",
        account_id=None,
        latency_ms=1000,
        tokens=500,
        now_epoch=now + 10,
    )

    # Verify success was recorded and cooldown cleared
    health = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    assert health["success_count"] == 1
    assert health["last_success_at"] is not None
    assert health["total_latency_ms"] == 1000
    assert health["total_tokens"] == 500
    assert health["avg_tps"] == 500.0  # 500 tokens / 1 second
    assert health["cooldown_until"] is None  # Cleared on success
    assert not is_route_cooling(store, route_id, now_epoch=now + 10)

    # Test get_cooling_routes
    cooling = get_cooling_routes(store, now_epoch=now + 10)
    assert route_id not in cooling

    # Record another failure with different error class that doesn't trigger cooldown
    record_route_failure(
        store,
        route_id=route_id,
        model_id="test_model",
        provider_id="test_provider",
        account_id=None,
        error_class="caller_error",  # Not in ROUTE_COOLDOWN_STATES
        now_epoch=now + 20,
    )

    health = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    assert health["failure_count"] == 2
    assert health["last_failure_class"] == "caller_error"
    assert health["cooldown_until"] is None  # No cooldown for caller_error

    store.close()


def test_route_health_cooldown_persists_across_store_instances(tmp_path):
    """Verify cooldown state persists across Store instances (simulates restart)."""
    from curator.store import (
        is_route_cooling,
        record_route_failure,
    )

    path = tmp_path / "curator.db"
    now = time.time()

    # First store instance - record failure
    store1 = Store(path)
    stamp = store_mod.epoch_to_iso(now)
    store1.execute(
        "INSERT INTO providers (id, adapter, account_group, privacy_class, config_version, created_at)"
        " VALUES ('test_provider', 'test', 'account:test', 'hosted', 1, ?)",
        (stamp,),
    )
    store1.execute(
        "INSERT INTO models (id, family, snapshot, created_at) VALUES ('test_model', 'test-family', '', ?)",
        (stamp,),
    )
    route_id = "test_route_2"
    store1.execute(
        "INSERT INTO routes (id, provider_id, model_id, native_id, display_name, access_type, free,"
        " quota_group, concurrency_group, privacy_class, context_tokens, context_provenance,"
        " tool_support, vision, enabled, deny_reason, tombstoned, first_seen_at, last_seen_at)"
        " VALUES (?, 'test_provider', 'test_model', 'test/test-model-2', 'Test Model 2', 'api', 1,"
        " 'quota:test', 'account:test', 'hosted', 32768, 'reported', 1, 0, 1, NULL, 0, ?, ?)",
        (route_id, stamp, stamp),
    )

    record_route_failure(
        store1,
        route_id=route_id,
        model_id="test_model",
        provider_id="test_provider",
        account_id=None,
        error_class="quota_exhausted",
        now_epoch=now,
    )
    store1.close()

    # Second store instance (simulates restart) - verify cooldown persists
    store2 = Store(path)
    assert is_route_cooling(store2, route_id, now_epoch=now + 10)
    assert is_route_cooling(store2, route_id, now_epoch=now + 50)
    # A spent quota with no stated reset expires after QUOTA_COOLDOWN_S (30 min)
    assert is_route_cooling(store2, route_id, now_epoch=now + 200)
    assert not is_route_cooling(store2, route_id, now_epoch=now + 1900)
    store2.close()


def test_route_health_non_cooldown_failure_preserves_active_cooldown(tmp_path):
    """A failure that does not trigger a cooldown must not erase an active one."""
    from curator.store import (
        epoch_to_iso,
        is_route_cooling,
        record_route_failure,
    )

    store = Store(tmp_path / "curator.db")
    stamp = store_mod.epoch_to_iso(time.time())
    store.execute(
        "INSERT INTO providers (id, adapter, account_group, privacy_class, config_version, created_at)"
        " VALUES ('test_provider', 'test', 'account:test', 'hosted', 1, ?)",
        (stamp,),
    )
    store.execute(
        "INSERT INTO models (id, family, snapshot, created_at) VALUES ('test_model', 'test-family', '', ?)",
        (stamp,),
    )
    route_id = "test_route_preserve"
    store.execute(
        "INSERT INTO routes (id, provider_id, model_id, native_id, display_name, access_type, free,"
        " quota_group, concurrency_group, privacy_class, context_tokens, context_provenance,"
        " tool_support, vision, enabled, deny_reason, tombstoned, first_seen_at, last_seen_at)"
        " VALUES (?, 'test_provider', 'test_model', 'test/test-model-3', 'Test Model 3', 'api', 1,"
        " 'quota:test', 'account:test', 'hosted', 32768, 'reported', 1, 0, 1, NULL, 0, ?, ?)",
        (route_id, stamp, stamp),
    )

    now = 1_700_000_000.0
    # A rate_limited failure starts a cooldown.
    record_route_failure(
        store,
        route_id=route_id,
        model_id="test_model",
        provider_id="test_provider",
        account_id=None,
        error_class="rate_limited",
        now_epoch=now,
    )
    health = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    cooldown_until = health["cooldown_until"]
    assert cooldown_until is not None
    assert cooldown_until == epoch_to_iso(now + 120)

    # A caller_error failure (not a cooldown class) lands in between but must
    # not clear the cooldown that the rate_limited failure started.
    record_route_failure(
        store,
        route_id=route_id,
        model_id="test_model",
        provider_id="test_provider",
        account_id=None,
        error_class="caller_error",
        now_epoch=now + 10,
    )
    health = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    assert health["failure_count"] == 2
    assert health["last_failure_class"] == "caller_error"
    assert health["cooldown_until"] == cooldown_until
    assert is_route_cooling(store, route_id, now_epoch=now + 50)

    # The cooldown still expires on schedule.
    assert not is_route_cooling(store, route_id, now_epoch=now + 200)
    store.close()
