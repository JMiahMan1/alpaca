"""Tests for work tracking, /api/work, /api/work/finished, and aggregates."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import pytest

from curator.store import Store
from curator.api import CuratorAPI


def test_work_tracking_api_and_store(tmp_path):
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store=store)

    # 1. Add finished feature
    now_iso = datetime.now(UTC).isoformat(timespec="microseconds")
    store.add_work_finished(
        job_id="job_123",
        title="Fix important bug",
        project="alpaca",
        finished_at=now_iso,
        duration_seconds=300,
        rounds=1,
        commits=2,
        verdict_note="Looks great",
        pr_url="https://github.com/org/repo/pull/1",
        merged_deployed=1,
        plan_item="Bug fixing",
        now_iso=now_iso,
    )

    finished_res = api.get_work_finished(project="alpaca")
    assert len(finished_res["finished"]) == 1
    feat = finished_res["finished"][0]
    assert feat["title"] == "Fix important bug"
    assert feat["project"] == "alpaca"
    assert feat["rounds"] == 1
    assert feat["commits"] == 2
    assert feat["merged_deployed"] == 1

    # 2. Test work periods aggregate
    start_iso = (datetime.now(UTC) - timedelta(days=2)).isoformat(timespec="microseconds")
    end_iso = (datetime.now(UTC) + timedelta(days=2)).isoformat(timespec="microseconds")

    # Insert a work period directly
    store.execute(
        """INSERT INTO work_periods (id, period_start, period_end, period_type, project,
            features_finished, jobs_finished, accepted, accepted_with_fixes, sent_back, stopped,
            commits, lines_added, lines_removed, files_changed, model_work_seconds,
            top_model_1, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            "wp_1",
            now_iso[:10] + "T00:00:00.000000",
            now_iso[:10] + "T23:59:59.000000",
            "day",
            "alpaca",
            1, 1, 1, 0, 0, 0,
            2, 50, 10, 3, 300,
            "qwen",
            now_iso,
        ),
    )

    work_res = api.get_work(by="day", from_iso=start_iso, to_iso=end_iso, project="alpaca")
    assert len(work_res["periods"]) >= 1
    totals = work_res["totals"]
    assert totals["features_finished"] == 1
    assert totals["commits"] == 2
    assert totals["lines_added"] == 50

    store.close()
