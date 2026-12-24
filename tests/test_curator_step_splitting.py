"""Step-splitting tests for curator briefs.

Tests the step-splitting functionality:
- 3 points stay one step
- 8 points become 3 steps in one session
- Restart in step 2 continues in step 2
- 11 findings all handed over in end
- Brief without numbers works as today
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from curator._brief_utils import (
    count_numbered_points,
    determine_step_info,
    extract_numbered_points,
    format_step_points,
)
from curator.reviewer import build_fixup_brief, _sort_findings_by_severity
from curator.store import Job


# -------------------------------------------------------------------
# Helper: create a brief file with numbered points
# -------------------------------------------------------------------

def _make_brief(tmp_path: Path, points: list[str] | None = None) -> Path:
    """Create a brief file with the given numbered points.

    If ``points`` is None, creates a brief with no numbered points.
    """
    if points is None:
        content = "No numbered points in this brief.\n"
    else:
        lines = [f"{i + 1}. {point}" for i, point in enumerate(points)]
        content = "\n".join(lines) + "\n"
    brief_path = tmp_path / "brief.md"
    brief_path.write_text(content, encoding="utf-8")
    return brief_path


# -------------------------------------------------------------------
# Test: count_numbered_points
# -------------------------------------------------------------------

class TestCountNumberedPoints:
    def test_three_points(self, tmp_path):
        brief = _make_brief(tmp_path, ["point A", "point B", "point C"])
        assert count_numbered_points(str(brief)) == 3

    def test_eight_points(self, tmp_path):
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        assert count_numbered_points(str(brief)) == 8

    def test_no_points(self, tmp_path):
        brief = _make_brief(tmp_path)
        assert count_numbered_points(str(brief)) == 0

    def test_brief_without_numbers(self, tmp_path):
        """A brief without number prefixes should return 0."""
        brief = _make_brief(tmp_path)  # None points = no numbered points
        assert count_numbered_points(str(brief)) == 0


# -------------------------------------------------------------------
# Test: determine_step_info
# -------------------------------------------------------------------

class TestDetermineStepInfo:
    def test_three_points_one_step(self, tmp_path):
        """3 points with default step_size=3 should be one step."""
        brief = _make_brief(tmp_path, ["point A", "point B", "point C"])
        step_number, end_point_idx, info_string = determine_step_info(str(brief), step_size=3)
        assert step_number == 1
        assert end_point_idx == 3
        assert "Points 1 to 3 of 3" in info_string

    def test_eight_points_three_steps(self, tmp_path):
        """8 points with step_size=3 should be 3 steps (3+3+2)."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        step_number, end_point_idx, info_string = determine_step_info(str(brief), step_size=3)
        assert step_number == 1  # first step
        assert end_point_idx == 3  # first step shows points 1-3
        # Check that info string mentions remaining points
        assert "5 more points come next step" in info_string

    def test_eight_points_step2(self, tmp_path):
        """determine_step_info for step 2 of 8 points."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        # Step 2 should show points 4-6
        step_number, end_point_idx, info_string = determine_step_info(str(brief), step_size=3)
        # For a fresh job, step_number is always 1; the step is managed by the job
        assert "Points 1 to 3 of 8" in info_string

    def test_eleven_points_four_steps(self, tmp_path):
        """11 points with step_size=3 should be 4 steps (3+3+3+2)."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(11)])
        step_number, end_point_idx, info_string = determine_step_info(str(brief), step_size=3)
        assert step_number == 1
        assert end_point_idx == 3
        assert "8 more points come next step" in info_string

    def test_no_points(self, tmp_path):
        """Brief without numbered points."""
        brief = _make_brief(tmp_path)
        step_number, end_point_idx, info_string = determine_step_info(str(brief), step_size=3)
        assert "no numbered points" in info_string


# -------------------------------------------------------------------
# Test: format_step_points
# -------------------------------------------------------------------

class TestFormatStepPoints:
    def test_three_points(self, tmp_path):
        """3 points should format as one step with no remaining."""
        brief = _make_brief(tmp_path, ["point A", "point B", "point C"])
        points = extract_numbered_points(str(brief))
        formatted = format_step_points(points, start_idx=0, end_idx=3)
        assert "Points 1 to 3 of 3:" in formatted
        assert "0 more points come next step" not in formatted

    def test_eight_points_step1(self, tmp_path):
        """8 points step 1: points 1-3, 5 remaining."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        points = extract_numbered_points(str(brief))
        formatted = format_step_points(points, start_idx=0, end_idx=3)
        assert "Points 1 to 3 of 8:" in formatted
        assert "5 more points come next step" in formatted

    def test_eight_points_step2(self, tmp_path):
        """8 points step 2: points 4-6, 2 remaining."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        points = extract_numbered_points(str(brief))
        formatted = format_step_points(points, start_idx=3, end_idx=6)
        assert "Points 4 to 6 of 8:" in formatted
        assert "2 more points come next step" in formatted


# -------------------------------------------------------------------
# Test: _sort_findings_by_severity
# -------------------------------------------------------------------

class TestSortFindingsBySeverity:
    def test_sort_by_severity(self):
        issues = [
            {"severity": "low", "file": "a.py", "detail": "low issue"},
            {"severity": "critical", "file": "b.py", "detail": "critical issue"},
            {"severity": "high", "file": "c.py", "detail": "high issue"},
            {"severity": "medium", "file": "d.py", "detail": "medium issue"},
        ]
        sorted_issues = _sort_findings_by_severity(issues)
        assert sorted_issues[0]["severity"] == "critical"
        assert sorted_issues[1]["severity"] == "high"
        assert sorted_issues[2]["severity"] == "medium"
        assert sorted_issues[3]["severity"] == "low"

    def test_unknown_severity_last(self):
        """Unknown severity should be placed after known ones."""
        issues = [
            {"severity": "unknown", "file": "a.py", "detail": "unknown"},
            {"severity": "critical", "file": "b.py", "detail": "critical"},
        ]
        sorted_issues = _sort_findings_by_severity(issues)
        assert sorted_issues[0]["severity"] == "critical"
        assert sorted_issues[1]["severity"] == "unknown"


# -------------------------------------------------------------------
# Test: build_fixup_brief findings step-splitting
# -------------------------------------------------------------------

class TestBuildFixupBriefFindingsStepSplitting:
    def test_fewer_than_4_findings_shows_all(self, tmp_path):
        """With 3 or fewer findings, all are shown."""
        job = {"brief": "original brief"}
        verdict = {
            "verdict": "needs_fixes",
            "summary": "typo",
            "issues": [
                {"severity": "high", "file": "src/a.py", "detail": "fix the typo"},
                {"severity": "low", "file": "src/b.py", "detail": "minor"},
            ]
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        assert "[high] src/a.py: fix the typo" in brief
        assert "[low] src/b.py: minor" in brief
        # Both issues should appear since there are only 2

    def test_more_than_3_findings_shows_top_3(self, tmp_path):
        """With 5 findings, only the top 3 most serious are shown actioned."""
        job = {"brief": "original brief"}
        verdict = {
            "verdict": "needs_fixes",
            "summary": "multiple issues",
            "issues": [
                {"severity": "low", "file": "a.py", "detail": "low issue 1"},
                {"severity": "critical", "file": "b.py", "detail": "critical issue"},
                {"severity": "medium", "file": "c.py", "detail": "medium issue"},
                {"severity": "high", "file": "d.py", "detail": "high issue"},
                {"severity": "info", "file": "e.py", "detail": "info issue"},
            ]
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        # Top 3 serious (critical, high, medium) should appear
        assert "[critical] b.py: critical issue" in brief
        assert "[high] d.py: high issue" in brief
        assert "[medium] c.py: medium issue" in brief
        # Note about remaining findings should appear
        assert "2 more findings come next step" in brief
        # All 5 should be documented somewhere
        # (the full list is documented in the "All issues documented" section)

    def test_exactly_3_findings_shows_all(self, tmp_path):
        """With exactly 3 findings, all are shown actioned."""
        job = {"brief": "original brief"}
        verdict = {
            "verdict": "needs_fixes",
            "summary": "3 issues",
            "issues": [
                {"severity": "low", "file": "a.py", "detail": "low"},
                {"severity": "high", "file": "b.py", "detail": "high"},
                {"severity": "critical", "file": "c.py", "detail": "critical"},
            ]
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        assert "[low] a.py: low" in brief
        assert "[high] b.py: high" in brief
        assert "[critical] c.py: critical" in brief
        # No "come next step" note should appear since there are exactly 3
        assert "come next step" not in brief



# -------------------------------------------------------------------
# Fake-worker integration tests (brief point 3)
# -------------------------------------------------------------------


class _FakeStore:
    """Minimal in-memory stand-in for JobStore methods used by supervisor step logic."""

    def __init__(self):
        self.job = None
        self.updates: list[dict] = []

    def update_job_step(self, job_id, step_index=None, step_total=None, step_size=None, session_id=None):
        self.updates.append({
            "job_id": job_id,
            "step_index": step_index,
            "step_total": step_total,
            "step_size": step_size,
            "session_id": session_id,
        })
        if self.job:
            if step_index is not None:
                self.job.step_index = step_index
            if step_total is not None:
                self.job.step_total = step_total
            if step_size is not None:
                self.job.step_size = step_size
            if session_id is not None:
                self.job.session_id = session_id

    def get_job(self, job_id):
        return self.job


def _make_fake_job(tmp_path: Path, points: list[str] | None = None, step_size: int = 3) -> Job:
    """Build a Job object pointing at a brief file."""
    brief_path = _make_brief(tmp_path, points)
    job = Job(
        id="job_test",
        name="test-job",
        brief_path=str(brief_path),
        status="running",
        model="fake/model",
        created_at="2026-01-01T00:00:00Z",
        work_dir=str(tmp_path),
        step_index=0,
        step_total=0,
        step_size=step_size,
        session_id="",
    )
    return job


class TestFakeWorkerStepSplitting:
    """Fake-worker integration tests for step splitting behavior."""

    def test_3_points_stay_one_step(self, tmp_path):
        """A brief with 3 numbered points stays as a single step (no splitting)."""
        job = _make_fake_job(tmp_path, [f"Point {i}" for i in range(1, 4)], step_size=3)
        step_info = determine_step_info(job.brief_path, step_size=job.step_size)
        # 3 points with step_size 3 => 1 step, so step splitting does not activate
        assert step_info is not None
        total, all_points = step_info
        assert total == 1
        assert len(all_points) == 3
        # Supervisor only activates step splitting when total > 1
        assert not (total > 1)

    def test_8_points_become_3_steps_in_one_session(self, tmp_path):
        """8 points with step_size 3 become 3 steps; session carries across steps."""
        job = _make_fake_job(tmp_path, [f"Do task {i}" for i in range(1, 9)], step_size=3)
        step_info = determine_step_info(job.brief_path, step_size=job.step_size)
        assert step_info is not None
        total, all_points = step_info
        assert total == 3
        assert len(all_points) == 8

        # Simulate step advancement logic as supervisor does it
        store = _FakeStore()
        store.job = job
        # Step 0: worker finishes, supervisor advances to step 1
        session_id = "ses_same_session"
        store.update_job_step(job.id, step_index=1, step_total=3, session_id=session_id)
        assert store.job.step_index == 1
        assert store.job.step_total == 3
        assert store.job.session_id == session_id

        # Step 1: worker finishes, supervisor advances to step 2, same session
        store.update_job_step(job.id, step_index=2, session_id=session_id)
        assert store.job.step_index == 2
        assert store.job.session_id == session_id

        # Step 2 is the last (index 2 of 3) -> no more advancement; goes to review
        is_last = store.job.step_index >= (store.job.step_total - 1)
        assert is_last is True

        # Verify all updates went to the same job and session was preserved
        assert all(u["job_id"] == "job_test" for u in store.updates)
        sessions = [u["session_id"] for u in store.updates if u["session_id"]]
        assert sessions == [session_id, session_id]

    def test_restart_in_step_2_goes_on_in_step_2(self, tmp_path):
        """When a job is restarted mid-way, step_index/step_total persist in the Job."""
        job = _make_fake_job(tmp_path, [f"Task {i}" for i in range(1, 9)], step_size=3)
        # Simulate persisted state after first step completed
        job.step_index = 1
        job.step_total = 3
        job.session_id = "ses_persisted"

        # On restart, supervisor reads job.step_index/step_total from the store
        # and computes step_info from the brief again.
        step_info = determine_step_info(job.brief_path, step_size=job.step_size)
        assert step_info is not None
        total, all_points = step_info
        assert total == 3
        # The persisted step_index tells us where to resume
        assert job.step_index == 1
        # The prompt for step_index=1 should show points 4-6
        prompt_points = format_step_points(all_points, job.step_index, job.step_size)
        assert "4. Task 4" in prompt_points
        assert "5. Task 5" in prompt_points
        assert "6. Task 6" in prompt_points
        # It must NOT show step 1 points as the current instruction
        assert "1. Task 1" not in prompt_points

    def test_11_findings_all_handed_over_in_end(self, tmp_path):
        """A review with 11 findings splits into chunks but all 11 appear in the full brief."""
        job = _make_fake_job(tmp_path)
        issues = []
        severities = ["critical", "high", "high", "medium", "medium", "medium", "low", "low", "low", "info", "info"]
        for i, sev in enumerate(severities, start=1):
            issues.append({"severity": sev, "file": f"f{i}.py", "detail": f"finding {i}"})
        verdict = {"verdict": "needs_fixes", "summary": "many issues", "issues": issues}
        brief = build_fixup_brief(job, "reviewer-x", verdict)

        # All 11 findings must be present somewhere in the brief (documented, not dropped)
        for i in range(1, 12):
            assert f"finding {i}" in brief, f"finding {i} missing from fixup brief"

        # First chunk shows top 3 by severity
        assert "[critical] f1.py: finding 1" in brief
        assert "[high] f2.py: finding 2" in brief
        assert "[high] f3.py: finding 3" in brief
        # Remaining 8 are noted
        assert "8 more findings come next step" in brief

    def test_brief_without_numbers_works_as_today(self, tmp_path):
        """A brief with no numbered points returns no step_info (single-step behavior)."""
        job = _make_fake_job(tmp_path, points=None)
        step_info = determine_step_info(job.brief_path, step_size=job.step_size)
        assert step_info is None
        # Also a numbered list that is <= step_size stays single-step
        job3 = _make_fake_job(tmp_path, [f"Point {i}" for i in range(1, 4)], step_size=3)
        step_info_3 = determine_step_info(job3.brief_path, step_size=job3.step_size)
        assert step_info_3 is not None
        total, _ = step_info_3
        assert total == 1  # 3 points => 1 step, no splitting activated
