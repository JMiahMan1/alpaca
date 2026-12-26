"""The no-work tally: routes that keep taking jobs and handing in no change.

Per route and kind of work, from real attempts of the last days. Provider
faults, limits, person stops, maintenance, restarts, and non-work jobs (test
runs, benchmarks) never count. Too few attempts say "unknown", never 0.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from curator.scoring import (
    NOWORK_MIN_TRIES,
    no_work_record,
)
from curator.store import Store

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)

JOB_KIND = "backend_agentic"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def seed_job(store: Store, job_id: str, kind: str = JOB_KIND) -> None:
    if store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, kind, state, created_at, updated_at)"
            " VALUES (?, 'local', '/tmp/w', '', 1, ?, 'done', ?, ?)",
            (job_id, kind, NOW.isoformat(), NOW.isoformat()),
        )


def attempt(store: Store, job_id: str, route_id: str, error_class: str | None,
            *, days_ago: float = 1.0, kind: str = JOB_KIND) -> None:
    seed_job(store, job_id, kind)
    start = NOW - timedelta(days=days_ago)
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class)"
        " VALUES (?, ?, ?, 1, ?, ?, ?)",
        (f"att_{job_id}_{route_id}_{len(str(days_ago))}_{error_class}", job_id, route_id,
         start.isoformat(), (start + timedelta(minutes=10)).isoformat(), error_class),
    )


def verification_failed_event(store: Store, job_id: str, *, days_ago: float = 0.9) -> None:
    """Emitted only when the model had committed work and that work failed verification."""
    store.execute(
        "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at)"
        " VALUES (?, 1, 'VERIFICATION_FAILED', '{}', ?)",
        (job_id, (NOW - timedelta(days=days_ago)).isoformat()),
    )


def test_no_progress_and_no_commit_verification_are_no_work(store):
    attempt(store, "j1", "r1", "no_progress")
    attempt(store, "j2", "r1", "verification_failed")  # exit zero, no commit: nothing handed in
    attempt(store, "j3", "r1", "ok")

    records = no_work_record(store, now_epoch=NOW.timestamp())

    record = records[("r1", JOB_KIND)]
    assert (record.tries, record.no_work) == (3, 2)
    assert record.rate == round(2 / 3, 4)
    assert record.last_ok is True  # its newest determinate try finished


def test_post_commit_verification_failure_is_not_no_work(store):
    attempt(store, "j1", "r1", "verification_failed")
    verification_failed_event(store, "j1")  # the model did commit; the checks failed

    records = no_work_record(store, now_epoch=NOW.timestamp())

    record = records[("r1", JOB_KIND)]
    assert (record.tries, record.no_work) == (1, 0)
    assert record.rate == "unknown"


def test_provider_faults_limits_person_stops_and_restarts_never_count(store):
    for job_id, error_class in (
        ("j1", "rate_limited"), ("j2", "capacity_limited"), ("j3", "quota_exhausted"),
        ("j4", "unavailable"), ("j5", "paid_only"), ("j6", "credit_error"), ("j7", "auth_error"),
        ("j8", "transport_error"), ("j9", "transport_error_exhausted"), ("j10", "cancelled"),
        ("j11", "maintenance_stop"), ("j12", "interrupted"), ("j13", "unknown"),
        ("j14", "too_large"), ("j15", "safety_blocked"), ("j16", "slow_first_word"),
        ("j17", "needs_human"),
    ):
        attempt(store, job_id, "r1", error_class)

    assert no_work_record(store, now_epoch=NOW.timestamp()) == {}


def test_stalled_looping_and_timeout_are_not_determinate_either_way(store):
    attempt(store, "j1", "r1", "stalled")
    attempt(store, "j2", "r1", "looping")
    attempt(store, "j3", "r1", "timeout")

    assert no_work_record(store, now_epoch=NOW.timestamp()) == {}


def test_benchmarks_and_test_runs_do_not_count(store):
    attempt(store, "j1", "r1", "no_progress", kind="benchmark")
    attempt(store, "j2", "r1", "no_progress", kind="test")
    attempt(store, "j3", "r1", "no_progress", kind="")

    assert no_work_record(store, now_epoch=NOW.timestamp()) == {}


def test_the_same_route_counts_once_per_kind(store):
    attempt(store, "j1", "r1", "no_progress", kind="backend_agentic")
    attempt(store, "j2", "r1", "no_progress", kind="writing")
    attempt(store, "j3", "r1", "ok", kind="writing")

    records = no_work_record(store, now_epoch=NOW.timestamp())

    assert (records[("r1", "backend_agentic")].tries,
            records[("r1", "backend_agentic")].no_work) == (1, 1)
    assert (records[("r1", "writing")].tries,
            records[("r1", "writing")].no_work) == (2, 1)


def test_old_attempts_fall_out_of_the_window(store):
    attempt(store, "j1", "r1", "no_progress", days_ago=NOWORK_MIN_TRIES * 3)
    attempt(store, "j2", "r1", "ok", days_ago=8.0)

    assert no_work_record(store, now_epoch=NOW.timestamp()) == {}
