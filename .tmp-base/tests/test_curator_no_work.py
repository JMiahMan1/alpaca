"""The no-work tally: routes that keep taking jobs and handing in no change.

Per route and kind of work, from real attempts of the last days. Provider
faults, limits, person stops, maintenance, restarts, and non-work jobs (test
runs, benchmarks) never count. Too few attempts say "unknown", never 0.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from curator.policy import Constraints, bootstrap_scores, select
from curator.scoring import (
    NOWORK_MIN_TRIES,
    no_work_record,
)
from curator.store import Store
from tests.curator_fakes import (
    probe_states_for,
    route_row,
    seed_route,
)

NOW = datetime.now(UTC)  # choosing a model looks at the real clock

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


# --------------------------------------------------------------- selection

DS = "opencode/deepseek-v4.1-flash-free"
KIMI = "nvidia/moonshotai/kimi-k3.1-pro"
FLINT = "opencode/flint-40b-free"
LAZY = "opencode/lazy-40b-free"


def _routes(store: Store):
    rows = [
        route_row(DS, family="deepseek-v4.1-flash"),
        route_row(KIMI, family="kimi-k3.1-pro", concurrency_group="account:nvidia"),
        route_row(LAZY, family="lazy-40b"),
    ]
    for row in rows:
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]),
                   native_id=str(row["native_id"]), model_id=str(row["model_id"]))
    return rows


def _selection(store: Store, routes, *, kind: str = "backend_agentic"):
    return select(
        store, Constraints(kind=kind, privacy="dev"), routes, probe_states_for(routes),
        bootstrap_scores(store, routes), purpose="agent_job",
        free_routes_for_certificate=[route for route in routes if route["free"]],
    )


def _seed_nowork(store: Store, route_id: str, *, kinds: tuple[str, ...] = ("backend_agentic",),
                 ok_last: bool = False) -> None:
    """Three determinate tries, all handing in nothing (rate 3/3)."""
    for kind in kinds:
        for number in range(3):
            last = number == 2
            if last and ok_last:
                attempt(store, f"j_{route_id}_{kind}_{number}", route_id, "ok", kind=kind,
                        days_ago=0.5)
            else:
                attempt(store, f"j_{route_id}_{kind}_{number}", route_id, "no_progress",
                        kind=kind, days_ago=1.0 + 0.1 * number)


def test_a_route_that_hands_in_no_work_goes_behind_every_capable_route(store):
    routes = _routes(store)
    _seed_nowork(store, "route_opencode_lazy-40b-free")
    for row in routes:
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]),
                   native_id=str(row["native_id"]), model_id=str(row["model_id"]))

    selection = _selection(store, routes)
    ranked = [candidate.route["native_id"] for candidate in selection.ranked]

    # Still on the roster, but behind every other free capable route.
    assert ranked[-1] == LAZY
    assert set(ranked) == {DS, KIMI, LAZY}
    reason = next(item for item in selection.reasons if LAZY in item)
    assert "hands in no work: 3 of 3 tries in the last 7 days" in reason


def test_the_no_work_route_alone_still_gets_the_job_at_once(store):
    routes = [route_row(LAZY, family="lazy-40b")]
    for row in routes:
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]),
                   native_id=str(row["native_id"]), model_id=str(row["model_id"]))
    _seed_nowork(store, "route_opencode_lazy-40b-free")

    selection = _selection(store, routes)

    # Never shut out: the only free route left is asked first, not excluded.
    assert [candidate.route["native_id"] for candidate in selection.ranked] == [LAZY]
    assert all(item.reason != "below_capability_floor" for item in selection.excluded)


def test_one_success_moves_the_route_back_up(store):
    routes = _routes(store)
    _seed_nowork(store, "route_opencode_lazy-40b-free", ok_last=True)
    for row in routes:
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]),
                   native_id=str(row["native_id"]), model_id=str(row["model_id"]))

    selection = _selection(store, routes)
    reasons = " | ".join(selection.reasons)
    assert "hands in no work" not in reasons


def test_an_old_success_does_not_cover_later_empty_tries(store):
    routes = _routes(store)
    attempt(store, "j_old", "route_opencode_lazy-40b-free", "ok", days_ago=5.0)
    _seed_nowork(store, "route_opencode_lazy-40b-free")

    selection = _selection(store, routes)

    assert [candidate.route["native_id"] for candidate in selection.ranked][-1] == LAZY
    assert "hands in no work: 3 of 4 tries" in " | ".join(selection.reasons)
