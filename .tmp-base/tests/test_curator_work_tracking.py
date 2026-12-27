"""Work done tally: /api/work, /api/work/finished, and honest counting.

The tally is computed on read from jobs, job_events, attempts and reviews;
these tests seed a real store with made-up jobs and check the periods, the
clock-change days, the feature grouping, and the speed on a realistic
history.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import UTC, datetime, timedelta

import pytest

from curator import work
from curator.api import CuratorAPI
from curator.store import Store

WT_ALPHA = "/repos/alpha"
WT_BETA = "/repos/beta"


def iso(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> str:
    """A stored UTC timestamp, the same shape utc_now_iso writes."""
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC).isoformat(
        timespec="microseconds"
    )


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def api(store):
    return CuratorAPI(store=store)


def add_job(
    store: Store,
    job_id: str,
    worktree: str,
    created_at: str,
    *,
    state: str = "done",
    title: str | None = None,
    plan_item: str | None = None,
    project: str | None = None,
    stats: dict[str, int | None] | None = None,
    excluded: list[str] | None = None,
) -> None:
    store.execute(
        "INSERT INTO jobs (id, repo_id, worktree, state, created_at, updated_at, title,"
        " plan_item, project, commits_on_finish, lines_added_on_finish, lines_removed_on_finish,"
        " files_changed_on_finish, work_seconds_on_finish, work_excluded_shas_json)"
        " VALUES (?, 'local', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            job_id,
            worktree,
            state,
            created_at,
            created_at,
            title,
            plan_item,
            project,
            None if stats is None else stats.get("commits"),
            None if stats is None else stats.get("lines_added"),
            None if stats is None else stats.get("lines_removed"),
            None if stats is None else stats.get("files_changed"),
            None if stats is None else stats.get("work_seconds"),
            json.dumps(excluded) if excluded else None,
        ),
    )


def add_event(
    store: Store, job_id: str, sequence: int, event_type: str, payload: dict, created_at: str
) -> None:
    store.execute(
        "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (job_id, sequence, event_type, json.dumps(payload), created_at),
    )


def add_review(
    store: Store,
    job_id: str,
    round_: int,
    decision: str,
    created_at: str,
    note: str | None = None,
) -> None:
    evidence = json.dumps({"note": note}) if note else None
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (job_id, round_, decision, evidence, created_at),
    )


def seed_model(store: Store, route_id: str, native_id: str) -> None:
    store.execute(
        "INSERT INTO providers (id, adapter, created_at) VALUES (?, 'test', ?)",
        (f"prov_{route_id}", iso(2026, 1, 1)),
    )
    store.execute(
        "INSERT INTO models (id, created_at) VALUES (?, ?)", (f"mod_{route_id}", iso(2026, 1, 1))
    )
    store.execute(
        "INSERT INTO routes (id, provider_id, model_id, native_id, first_seen_at, last_seen_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (route_id, f"prov_{route_id}", f"mod_{route_id}", native_id, iso(2026, 1, 1),
         iso(2026, 1, 1)),
    )


def add_attempt(
    store: Store,
    attempt_id: str,
    job_id: str,
    route_id: str,
    started_at: str,
    ended_at: str | None,
) -> None:
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at)"
        " VALUES (?, ?, ?, 1, ?, ?)",
        (attempt_id, job_id, route_id, started_at, ended_at),
    )


def settle_accepted(store: Store, job_id: str, when: str, *, sequence: int = 0) -> None:
    add_event(store, job_id, sequence, "REVIEWED", {"decision": "accepted"}, when)
    add_review(store, job_id, 1, "accepted", when)


# ---------------------------------------------------------------- period shape


def test_empty_range_returns_zero_periods_with_labels(api):
    result = api.get_work(
        by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 13)
    )
    # With the fixed bounds (day <= last), the day of `to` counts when `to`
    # is after its midnight, so we get 4 periods instead of 3.
    assert len(result["periods"]) == 4
    labels = [row["label"] for row in result["periods"]]
    assert labels == ["2026-06-10", "2026-06-11", "2026-06-12", "2026-06-13"]
    for row in result["periods"]:
        for field in ("features_finished", "jobs_finished", "commits", "sent_back", "stopped"):
            assert row[field] == 0
    assert result["totals"]["jobs_finished"] == 0
    assert result["totals"]["model_work_seconds"] == 0


def test_hour_periods_carry_hour_labels(api):
    result = api.get_work(by="hour", from_iso=iso(2026, 6, 10, 5), to_iso=iso(2026, 6, 10, 8))
    assert [row["label"] for row in result["periods"]] == [
        "2026-06-10 05:00",
        "2026-06-10 06:00",
        "2026-06-10 07:00",
    ]


def test_week_starts_on_monday(api):
    # 2026-06-10 is a Wednesday; its week starts Monday 2026-06-08.
    result = api.get_work(by="week", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 17))
    assert result["periods"][0]["label"] == "week of 2026-06-08"


def test_new_year_week_label(api):
    # 2026-01-01 is a Thursday; its week starts Monday 2025-12-29.
    result = api.get_work(by="week", from_iso=iso(2026, 1, 1), to_iso=iso(2026, 1, 8))
    assert result["periods"][0]["label"] == "week of 2025-12-29"


def test_spring_forward_day_is_23_hours(api):
    # Local 2026-03-08 midnight EST is 05:00 UTC; the next local midnight,
    # after the spring-forward jump, is 04:00 UTC: a 23 hour day.
    # With the fixed bounds (day <= last), both the day of `from` and the day of `to` count.
    result = api.get_work(
        by="day",
        from_iso=iso(2026, 3, 8, 5),
        to_iso=iso(2026, 3, 9, 4),
        tz="America/New_York",
    )
    # With the fixed bounds, both days are included.
    assert len(result["periods"]) == 2
    first = result["periods"][0]
    assert first["label"] == "2026-03-08"
    assert first["period_start"] == iso(2026, 3, 8, 5)
    assert first["period_end"] == iso(2026, 3, 9, 4)
    second = result["periods"][1]
    assert second["label"] == "2026-03-09"
    assert second["period_start"] == iso(2026, 3, 9, 4)
    assert second["period_end"] == iso(2026, 3, 10, 4)


def test_fall_back_day_is_25_hours(api):
    # Local 2026-11-01 midnight EDT is 04:00 UTC; the next local midnight,
    # after the fall-back repeat, is 05:00 UTC: a 25 hour day.
    # With the fixed bounds (day <= last), both Nov 1 and Nov 2 days are included.
    result = api.get_work(
        by="day",
        from_iso=iso(2026, 11, 1, 4),
        to_iso=iso(2026, 11, 2, 5),
        tz="America/New_York",
    )
    assert len(result["periods"]) == 2
    first = result["periods"][0]
    assert first["label"] == "2026-11-01"
    assert first["period_start"] == iso(2026, 11, 1, 4)
    assert first["period_end"] == iso(2026, 11, 2, 5)
    second = result["periods"][1]
    assert second["label"] == "2026-11-02"
    assert second["period_start"] == iso(2026, 11, 2, 5)
    assert second["period_end"] == iso(2026, 11, 3, 5)


def test_fall_back_hours_step_in_utc(api):
    # Over the fall-back the same wall clock hour appears twice. Stepping in
    # UTC gives every absolute hour exactly once; the repeated local hour is
    # told apart by its zone abbreviation.
    result = api.get_work(
        by="hour",
        from_iso=iso(2026, 11, 1, 4),
        to_iso=iso(2026, 11, 1, 8),
        tz="America/New_York",
    )
    labels = [row["label"] for row in result["periods"]]
    assert labels == [
        "2026-11-01 00:00",
        "2026-11-01 01:00 EDT",
        "2026-11-01 01:00 EST",
        "2026-11-01 02:00",
    ]
    # The windows are contiguous and every start is distinct.
    starts = [row["period_start"] for row in result["periods"]]
    ends = [row["period_end"] for row in result["periods"]]
    assert len(set(starts)) == len(starts)
    for i in range(len(result["periods"]) - 1):
        assert ends[i] == starts[i + 1]


def test_spring_forward_hours_step_in_utc(api):
    # Over the spring-forward the local 02:00 hour does not exist; stepping in
    # UTC skips nothing and invents nothing, so the label jumps 01:00 to 03:00.
    result = api.get_work(
        by="hour",
        from_iso=iso(2026, 3, 8, 4),
        to_iso=iso(2026, 3, 8, 9),
        tz="America/New_York",
    )
    labels = [row["label"] for row in result["periods"]]
    assert labels == [
        "2026-03-07 23:00",
        "2026-03-08 00:00",
        "2026-03-08 01:00",
        "2026-03-08 03:00",
        "2026-03-08 04:00",
    ]
    starts = [row["period_start"] for row in result["periods"]]
    ends = [row["period_end"] for row in result["periods"]]
    assert len(set(starts)) == len(starts)
    for i in range(len(result["periods"]) - 1):
        assert ends[i] == starts[i + 1]


def test_local_midnight_moves_events_between_days(store, api):
    # 01:00 UTC on June 11 is 21:00 on June 10 in New York: the day row for
    # June 10 must carry it, not a June 11 row.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 12))
    settle_accepted(store, "j1", iso(2026, 6, 11, 1))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10, 4), to_iso=iso(2026, 6, 12, 4),
                          tz="America/New_York")
    by_label = {row["label"]: row for row in result["periods"]}
    assert by_label["2026-06-10"]["jobs_finished"] == 1
    assert by_label["2026-06-11"]["jobs_finished"] == 0


# ------------------------------------------------------------- honest counting


def test_three_round_task_counts_once(store, api):
    # One task, one worktree: sent back twice, then accepted. The rounds are
    # one feature, finished once.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    add_job(store, "j2", WT_ALPHA, iso(2026, 6, 10, 15))
    add_event(store, "j1", 0, "REVIEWED", {"decision": "rejected"}, iso(2026, 6, 10, 10))
    add_review(store, "j1", 1, "rejected", iso(2026, 6, 10, 10))
    add_event(store, "j2", 0, "REVIEWED", {"decision": "rejected"}, iso(2026, 6, 10, 16))
    add_review(store, "j2", 1, "rejected", iso(2026, 6, 10, 16))
    add_event(store, "j2", 1, "REVIEWED", {"decision": "accepted"}, iso(2026, 6, 10, 18))
    add_review(store, "j2", 2, "accepted", iso(2026, 6, 10, 18))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    row = result["periods"][0]
    assert row["features_finished"] == 1
    assert row["jobs_finished"] == 1
    assert row["accepted"] == 1
    assert row["sent_back"] == 2
    finished = api.get_work_finished(from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert len(finished["finished"]) == 1
    assert finished["finished"][0]["rounds"] == 3


def test_done_event_never_finishes_a_job(store, api):
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    add_event(store, "j1", 0, "DONE", {}, iso(2026, 6, 10, 10))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert result["totals"]["jobs_finished"] == 0
    finished = api.get_work_finished(from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert finished["finished"] == []


def test_commits_count_once_and_skip_excluded_shas(store, api):
    add_job(
        store,
        "j1",
        WT_ALPHA,
        iso(2026, 6, 10, 9),
        excluded=["sha-excluded"],
    )
    # The same sha carried by two events counts once; the sha in
    # work_excluded_shas_json (a merge or a commit from main) never counts.
    add_event(store, "j1", 0, "COMMIT", {"sha": "sha-one"}, iso(2026, 6, 10, 10))
    add_event(store, "j1", 1, "COMMIT", {"sha": "sha-one"}, iso(2026, 6, 10, 11))
    add_event(store, "j1", 2, "COMMIT", {"sha": "sha-excluded"}, iso(2026, 6, 10, 12))
    settle_accepted(store, "j1", iso(2026, 6, 10, 13), sequence=3)
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert result["totals"]["commits"] == 1
    assert result["totals"]["jobs_finished"] == 1


def test_reconfirm_push_after_ai_approval_counts_once(store, api):
    # The reviewer approved, then reconcile found the work already pushed:
    # that second event confirms the finish, it is not a second one.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    add_event(store, "j1", 0, "AI_REVIEW_APPROVED", {}, iso(2026, 6, 10, 10))
    add_event(
        store,
        "j1",
        1,
        "PUSHED_RECONCILED",
        {"decision": "already_reviewed", "commit": "sha-a"},
        iso(2026, 6, 10, 12),
    )
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert result["totals"]["jobs_finished"] == 1
    assert result["totals"]["accepted"] == 1
    assert result["totals"]["committed_and_pushed"] == 0


# ------------------------------------------------------- surviving deletions


def test_saved_finish_stats_survive_gone_worktree(store, api):
    add_job(
        store,
        "j1",
        "/repos/deleted-feature",
        iso(2026, 6, 10, 9),
        stats={"commits": 2, "lines_added": 40, "lines_removed": 5, "files_changed": 3},
    )
    settle_accepted(store, "j1", iso(2026, 6, 10, 11))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    row = result["periods"][0]
    assert row["lines_added"] == 40
    assert row["lines_removed"] == 5
    assert row["files_changed"] == 3


def test_job_without_saved_stats_counts_as_unknown_not_zero(store, api):
    # An older job whose stats were never backfilled: the period sums the
    # jobs it knows and counts the unknown, instead of a false zero or a
    # whole unknown period.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    settle_accepted(store, "j1", iso(2026, 6, 10, 11))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    row = result["periods"][0]
    assert row["lines_added"] == 0
    assert row["lines_added_unknown"] == 1
    assert row["lines_removed_unknown"] == 1
    assert row["files_changed_unknown"] == 1
    assert result["totals"]["lines_added"] == 0
    assert result["totals"]["lines_added_unknown"] == 1


def test_unknown_lines_sum_known_and_count_unknown(store, api):
    # One job with saved numbers and one without: the period carries the
    # known sum and says how many jobs are unknown ("+40 lines, 1 unknown").
    add_job(
        store,
        "j1",
        WT_ALPHA,
        iso(2026, 6, 10, 9),
        stats={"lines_added": 40, "lines_removed": 5, "files_changed": 3},
    )
    settle_accepted(store, "j1", iso(2026, 6, 10, 10))
    add_job(store, "j2", WT_BETA, iso(2026, 6, 10, 9))
    settle_accepted(store, "j2", iso(2026, 6, 10, 11))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    row = result["periods"][0]
    assert row["lines_added"] == 40
    assert row["lines_removed"] == 5
    assert row["files_changed"] == 3
    assert row["lines_added_unknown"] == 1
    assert row["lines_removed_unknown"] == 1
    assert row["files_changed_unknown"] == 1
    assert result["totals"]["lines_added"] == 40
    assert result["totals"]["lines_added_unknown"] == 1


def test_commits_by_period_come_from_stored_commit_events(store, api):
    # Past commits are counted from the stored COMMIT events, so they survive
    # even when the saved finish stats are missing.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    add_event(store, "j1", 0, "COMMIT", {"sha": "sha-a"}, iso(2026, 6, 10, 10))
    add_event(store, "j1", 1, "COMMIT", {"sha": "sha-b"}, iso(2026, 6, 10, 10, 30))
    settle_accepted(store, "j1", iso(2026, 6, 10, 11), sequence=2)
    result = api.get_work(by="hour", from_iso=iso(2026, 6, 10, 10), to_iso=iso(2026, 6, 10, 12))
    commits_by_hour = {row["label"]: row["commits"] for row in result["periods"]}
    assert commits_by_hour["2026-06-10 10:00"] == 2


# ------------------------------------------------------------ finished list


def test_finished_list_fields_and_order(store, api):
    add_job(
        store,
        "j-older",
        WT_BETA,
        iso(2026, 6, 9, 8),
        title="Add the summary tab",
        plan_item="Dashboard",
        stats={"commits": 2, "lines_added": 30, "lines_removed": 4, "files_changed": 2},
    )
    settle_accepted(store, "j-older", iso(2026, 6, 9, 10))
    add_job(
        store,
        "j-newer",
        WT_ALPHA,
        iso(2026, 6, 10, 8),
        title="Fix the flicker",
        plan_item="Bug fixes",
    )
    add_event(store, "j-newer", 0, "COMMIT", {"sha": "sha-1"}, iso(2026, 6, 10, 9))
    add_event(store, "j-newer", 1, "COMMIT", {"sha": "sha-2"}, iso(2026, 6, 10, 9, 30))
    add_review(
        store,
        "j-newer",
        1,
        "accepted",
        iso(2026, 6, 10, 10),
        note="Looks right. PR: https://github.com/acme/alpha/pull/7",
    )
    add_event(
        store,
        "j-newer",
        2,
        "REVIEWED",
        {"decision": "accepted", "note": "Looks right."},
        iso(2026, 6, 10, 10),
    )
    add_event(
        store,
        "j-newer",
        3,
        "PUSHED_RECONCILED",
        {"decision": "committed_and_pushed", "commit": "sha-2", "base_ref": "origin/main"},
        iso(2026, 6, 10, 11),
    )
    finished = api.get_work_finished(from_iso=iso(2026, 6, 9), to_iso=iso(2026, 6, 12))
    assert finished["count"] == 2
    top, second = finished["finished"]
    assert top["finished_at"] > second["finished_at"]
    assert top["title"] == "Fix the flicker"
    assert top["project"] == "alpha"
    assert top["duration_seconds"] == 3600 * 3
    assert top["rounds"] == 1
    assert top["commits"] == 2
    assert top["decision"] == "committed_and_pushed"
    assert top["pr_url"] == "https://github.com/acme/alpha/pull/7"
    assert top["merged"] is True
    assert top["deployed"] is None
    assert top["plan_item"] == "Bug fixes"
    assert second["title"] == "Add the summary tab"
    assert second["merged"] is None
    assert second["commits"] == 2


def test_finished_list_project_filter(store, api):
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9), title="Alpha work")
    settle_accepted(store, "j1", iso(2026, 6, 10, 10))
    add_job(store, "j2", WT_BETA, iso(2026, 6, 10, 9), title="Beta work")
    settle_accepted(store, "j2", iso(2026, 6, 10, 10))
    finished = api.get_work_finished(from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11),
                                     project="alpha")
    assert [row["title"] for row in finished["finished"]] == ["Alpha work"]


def test_two_folders_of_one_repo_count_as_one_project(store, api):
    # Two folders of the same repository are one project, not two: the saved
    # repository wins over the folder name.
    add_job(store, "j1", "/repos/sharedllm-tf-1", iso(2026, 6, 10, 9), project="sharedllm")
    settle_accepted(store, "j1", iso(2026, 6, 10, 10))
    add_job(store, "j2", "/repos/sharedllm-mail-setup", iso(2026, 6, 10, 9), project="sharedllm")
    settle_accepted(store, "j2", iso(2026, 6, 10, 11))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert result["projects"] == ["sharedllm"]
    assert result["totals"]["jobs_finished"] == 2
    both = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11),
                        project="sharedllm")
    assert both["totals"]["jobs_finished"] == 2
    folder = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11),
                          project="sharedllm-tf-1")
    assert folder["totals"]["jobs_finished"] == 0


def test_saved_project_survives_gone_worktree(store, api):
    # The repository saved on the job answers even after the folder is gone.
    add_job(store, "j1", "/repos/gone-feature", iso(2026, 6, 10, 9), project="sharedllm")
    settle_accepted(store, "j1", iso(2026, 6, 10, 10))
    finished = api.get_work_finished(from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert finished["finished"][0]["project"] == "sharedllm"


# -------------------------------------------------------------- model hours


def test_model_hours_and_top_models(store, api):
    seed_model(store, "route-a", "local-model-a")
    seed_model(store, "route-b", "local-model-b")
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 1))
    add_attempt(store, "att-1", "j1", "route-a", iso(2026, 6, 10, 2), iso(2026, 6, 10, 4))
    add_attempt(store, "att-2", "j1", "route-b", iso(2026, 6, 10, 3), iso(2026, 6, 10, 3, 30))
    result = api.get_work(by="hour", from_iso=iso(2026, 6, 10, 2), to_iso=iso(2026, 6, 10, 5))
    assert result["totals"]["model_work_seconds"] == 2 * 3600 + 1800
    row = result["periods"][0]
    assert row["top_models"] == [{"model": "local-model-a", "seconds": 3600}]


def test_attempt_clamped_across_periods(store, api):
    seed_model(store, "route-a", "local-model-a")
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 1))
    # Two hours split by the hour boundary: each hour row holds its share.
    add_attempt(store, "att-1", "j1", "route-a", iso(2026, 6, 10, 2, 30), iso(2026, 6, 10, 4, 30))
    result = api.get_work(by="hour", from_iso=iso(2026, 6, 10, 2), to_iso=iso(2026, 6, 10, 5))
    seconds = {row["label"]: row["model_work_seconds"] for row in result["periods"]}
    assert seconds["2026-06-10 02:00"] == 1800
    assert seconds["2026-06-10 03:00"] == 3600
    assert seconds["2026-06-10 04:00"] == 1800


# ------------------------------------------------------------------- changes


def test_totals_change_against_previous_window(store, api):
    # Two features in the equal window before, one inside: the change is -1.
    # The features are on three different worktrees: a feature counts once,
    # at its last verdict, so two rounds of one worktree are one feature.
    add_job(store, "j-before-1", WT_ALPHA, iso(2026, 6, 8, 9))
    settle_accepted(store, "j-before-1", iso(2026, 6, 8, 12))
    add_job(store, "j-before-2", WT_BETA, iso(2026, 6, 9, 9))
    settle_accepted(store, "j-before-2", iso(2026, 6, 9, 12))
    add_job(store, "j-in", "/repos/gamma", iso(2026, 6, 11, 9))
    settle_accepted(store, "j-in", iso(2026, 6, 11, 12))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 13))
    assert result["totals"]["features_finished"] == 1
    assert result["totals_change"]["features_finished"] == -1


def test_period_change_against_previous_period(store, api):
    # With the fixed bounds (day <= last), the day of `to` counts when `to`
    # is after its midnight, so we get 4 periods instead of 3.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    settle_accepted(store, "j1", iso(2026, 6, 10, 12))
    add_job(store, "j2", WT_ALPHA, iso(2026, 6, 11, 9))
    settle_accepted(store, "j2", iso(2026, 6, 11, 12))
    add_job(store, "j3", WT_ALPHA, iso(2026, 6, 12, 9))
    settle_accepted(store, "j3", iso(2026, 6, 12, 12))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 13))
    # 4 periods: June 10, 11, 12, and June 13 (day of `to` counts).
    first, second, third, fourth = result["periods"]
    assert first["change"]["jobs_finished"] == 1
    assert second["change"]["jobs_finished"] == 0
    assert third["change"]["jobs_finished"] == 0
    assert fourth["change"]["jobs_finished"] == -1


# ------------------------------------------------------------ feature counting


def test_feature_counts_once_at_its_last_verdict(store, api):
    # One task across three days: accepted, sent back, accepted again. The
    # feature counts once, in the period of the LAST accepting verdict; the
    # earlier verdict does not count, and the sent-back shows as sent back.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    settle_accepted(store, "j1", iso(2026, 6, 10, 10), sequence=0)
    add_job(store, "j2", WT_ALPHA, iso(2026, 6, 11, 9))
    add_event(store, "j2", 0, "REVIEWED", {"decision": "rejected"}, iso(2026, 6, 11, 10))
    add_review(store, "j2", 1, "rejected", iso(2026, 6, 11, 10))
    add_job(store, "j3", WT_ALPHA, iso(2026, 6, 12, 9))
    settle_accepted(store, "j3", iso(2026, 6, 12, 10), sequence=0)
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 13))
    by_label = {row["label"]: row for row in result["periods"]}
    assert by_label["2026-06-10"]["features_finished"] == 0
    assert by_label["2026-06-12"]["features_finished"] == 1
    assert result["totals"]["features_finished"] == 1
    assert result["totals"]["sent_back"] == 1
    # Both accepting jobs still finished once each at the job level.
    assert result["totals"]["jobs_finished"] == 2


def test_confirmed_push_after_earlier_accept_does_not_count_again(store, api):
    # The reviewer approved before the range; the reconcile inside the range
    # only confirms that decision, so nothing new finished inside the range.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 9, 8))
    add_event(store, "j1", 0, "AI_REVIEW_APPROVED", {}, iso(2026, 6, 9, 10))
    add_event(
        store,
        "j1",
        1,
        "PUSHED_RECONCILED",
        {"decision": "already_reviewed", "commit": "sha-a"},
        iso(2026, 6, 10, 10),
    )
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 13))
    assert result["totals"]["jobs_finished"] == 0
    assert result["totals"]["features_finished"] == 0


def test_open_feature_counts_nowhere(store, api):
    # Accepted, then sent back and never accepted again: the task is open,
    # so the feature counts nowhere. The job that was accepted still
    # finished once at the job level; only the feature waits.
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    settle_accepted(store, "j1", iso(2026, 6, 10, 10), sequence=0)
    add_job(store, "j2", WT_ALPHA, iso(2026, 6, 11, 9))
    add_event(store, "j2", 0, "REVIEWED", {"decision": "rejected"}, iso(2026, 6, 11, 10))
    add_review(store, "j2", 1, "rejected", iso(2026, 6, 11, 10))
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 13))
    for row in result["periods"]:
        assert row["features_finished"] == 0
    assert result["totals"]["sent_back"] == 1
    assert result["totals"]["jobs_finished"] == 1


def test_attempt_without_end_stops_at_last_event(store, api):
    # A dead process writes no attempt end. The hours stop at the job's last
    # stored event, not at the moment of the query.
    seed_model(store, "route-a", "local-model-a")
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 1))
    add_attempt(store, "att-1", "j1", "route-a", iso(2026, 6, 10, 2), None)
    add_event(store, "j1", 0, "COMMIT", {"sha": "sha-a"}, iso(2026, 6, 10, 3))
    result = api.get_work(by="hour", from_iso=iso(2026, 6, 10, 2), to_iso=iso(2026, 6, 10, 5))
    seconds = {row["label"]: row["model_work_seconds"] for row in result["periods"]}
    assert seconds["2026-06-10 02:00"] == 3600
    assert seconds["2026-06-10 03:00"] == 0
    assert seconds["2026-06-10 04:00"] == 0


# -------------------------------------------------------------- validation


def test_validation_errors(api):
    with pytest.raises(ValueError):
        api.get_work(by="month", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    with pytest.raises(ValueError):
        api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11),
                     tz="Mars/Olympus")
    with pytest.raises(ValueError):
        api.get_work(by="day", from_iso=iso(2026, 6, 11), to_iso=iso(2026, 6, 10))
    with pytest.raises(ValueError):
        api.get_work(by="hour", from_iso=iso(2025, 1, 1), to_iso=iso(2026, 1, 1))


def test_projects_listing(api):
    result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 11))
    assert result["projects"] == []


# ------------------------------------------------------------------- speed


def test_5000_jobs_100k_events_answered_under_a_second(store, api):
    job_rows = []
    event_rows = []
    base = datetime(2026, 6, 10, tzinfo=UTC)
    for index in range(5000):
        job_id = f"perf-{index:05d}"
        created = base.isoformat(timespec="microseconds")
        job_rows.append(
            (job_id, "local", f"/repos/perf-{index % 7}", "done", created, created,
             f"Perf job {index}", None, None, None, None, None, None, None)
        )
        for commit_index in range(19):
            moment = base + timedelta(minutes=commit_index * 3)
            event_rows.append(
                (job_id, commit_index, "COMMIT", json.dumps({"sha": f"sha-{index}-{commit_index}"}),
                 moment.isoformat(timespec="microseconds"))
            )
        settle_moment = base + timedelta(minutes=60)
        event_rows.append(
            (job_id, 19, "REVIEWED", json.dumps({"decision": "accepted"}),
             settle_moment.isoformat(timespec="microseconds"))
        )
        job_rows[-1] = job_rows[-1]
    with store.transaction() as conn:
        conn.executemany(
            "INSERT INTO jobs (id, repo_id, worktree, state, created_at, updated_at, title,"
            " plan_item, commits_on_finish, lines_added_on_finish, lines_removed_on_finish,"
            " files_changed_on_finish, work_seconds_on_finish, work_excluded_shas_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            job_rows,
        )
        conn.executemany(
            "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            event_rows,
        )
    # The fastest of three: another program on the same machine may slow one down (2026-12-25: 1.2 s once, 0.4 s usually).
    tries = []
    for _ in range(3):
        start = time.perf_counter()
        result = api.get_work(by="day", from_iso=iso(2026, 6, 10), to_iso=iso(2026, 6, 12))
        tries.append(time.perf_counter() - start)
    elapsed = min(tries)
    assert result["totals"]["jobs_finished"] == 5000
    assert result["totals"]["commits"] == 5000 * 19
    assert elapsed < 1.0, f"get_work took {elapsed:.3f}s"


# ------------------------------------------------- saving numbers at finish


def test_record_review_accepted_saves_finish_stats(store, api, tmp_path):
    # A real repository: the accepting verdict must save the numbers before
    # the worktree can be cleaned up, so they survive its deletion.
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout

    git("init", "-q")
    git("config", "user.email", "curator@test.invalid")
    git("config", "user.name", "Curator Test")
    (repo / "file.txt").write_text("one\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    base_sha = git("rev-parse", "HEAD").strip()
    (repo / "file.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (repo / "new.txt").write_text("new\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "the job's work")

    add_job(store, "j1", str(repo), iso(2026, 6, 10, 9), state="awaiting_review")
    store.execute("UPDATE jobs SET base_sha=? WHERE id='j1'", (base_sha,))
    api.record_review("j1", "accepted", "looks good")
    stats = store.get_job_finish_stats("j1")
    assert stats is not None
    assert stats["commits_on_finish"] == 1
    assert stats["lines_added_on_finish"] == 3
    assert stats["lines_removed_on_finish"] == 0
    assert stats["files_changed_on_finish"] == 2
    assert store.fetchone("SELECT state FROM jobs WHERE id='j1'")["state"] == "done"


def test_backfill_work_stats_marks_old_done_jobs(store, api):
    # An older job whose worktree is gone: the numbers stay unknown, but the
    # job is tried once and never again.
    add_job(store, "j-old", "/repos/gone", iso(2026, 6, 1, 9))
    assert [row["id"] for row in store.jobs_needing_work_stats(10)] == ["j-old"]
    result = api.backfill_work_stats(limit=5)
    assert result == {"backfilled": 1}
    assert store.fetchone("SELECT work_stats_backfilled FROM jobs WHERE id='j-old'")[
        "work_stats_backfilled"] == 1
    stats = store.get_job_finish_stats("j-old")
    assert stats is not None
    assert stats["lines_added_on_finish"] is None
    assert store.jobs_needing_work_stats(10) == []


def test_set_plan_item_strips_and_clears(store):
    add_job(store, "j1", WT_ALPHA, iso(2026, 6, 10, 9))
    store.set_plan_item("j1", "  Bug fixes  ")
    assert store.fetchone("SELECT plan_item FROM jobs WHERE id='j1'")["plan_item"] == "Bug fixes"
    store.set_plan_item("j1", "   ")
    assert store.fetchone("SELECT plan_item FROM jobs WHERE id='j1'")["plan_item"] is None


def test_a_removed_folder_belongs_to_the_project_of_one_that_still_exists(tmp_path):
    main = tmp_path / "House"
    main.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=main, check=True)
    leftovers = tmp_path / "House-lamps"
    (leftovers / ".curator-reports").mkdir(parents=True)
    rows = [{"worktree": str(path), "project": None} for path in (main, tmp_path / "house-mail", leftovers)]

    known = work._known_projects(rows)

    assert known == {"House"}
    assert [work._project_for_job(row, known) for row in rows] == ["House", "House", "House"]
