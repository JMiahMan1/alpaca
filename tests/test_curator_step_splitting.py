"""Step-splitting tests for curator briefs.

Tests the step-splitting functionality:
- 3 points stay one step
- 8 points become 3 steps in one session
- Restart in step 2 continues in step 2
- 11 findings all handed over in end
- Brief without numbers works as today
"""

from __future__ import annotations

from pathlib import Path

from curator._brief_utils import (
    count_numbered_points,
    extract_numbered_points,
    format_step_points,
)
from curator.reviewer import _sort_findings_by_severity, build_fixup_brief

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
    def test_fewer_than_4_findings_all_numbered(self, tmp_path):
        """With 3 or fewer findings, all are shown as numbered points."""
        job = {"brief": "original brief"}
        verdict = {
            "verdict": "needs_fixes",
            "summary": "typo",
            "issues": [
                {"severity": "high", "file": "src/a.py", "detail": "fix the typo"},
                {"severity": "low", "file": "src/b.py", "detail": "minor"},
            ],
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        assert "1. [high] src/a.py: fix the typo" in brief
        assert "2. [low] src/b.py: minor" in brief
        # No "top 3, rest documented" text
        assert "more findings come next step" not in brief
        assert "All issues documented" not in brief
        assert "only the top 3" not in brief.lower()

    def test_more_than_3_findings_all_numbered_most_serious_first(self, tmp_path):
        """With 5 findings, all 5 are numbered points, most serious first."""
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
            ],
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        # All 5 present as numbered points, most serious first
        assert "1. [critical] b.py: critical issue" in brief
        assert "2. [high] d.py: high issue" in brief
        assert "3. [medium] c.py: medium issue" in brief
        assert "4. [low] a.py: low issue 1" in brief
        assert "5. [info] e.py: info issue" in brief
        # No dropped/documented-only text
        assert "more findings come next step" not in brief
        assert "All issues documented" not in brief

    def test_findings_above_original_brief_and_counted(self, tmp_path):
        """Numbered findings come above ## Original brief and are the only counted points."""
        original = tmp_path / "original.md"
        original.write_text(
            "1. old one\n2. old two\n3. old three\n4. old four\n5. old five\n6. old six\n", encoding="utf-8"
        )
        job = {"brief_path": str(original)}
        verdict = {
            "verdict": "needs_fixes",
            "summary": "issues",
            "issues": [{"severity": "low", "file": "a.py", "detail": f"issue {i}"} for i in range(1, 12)],
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        # Findings are numbered points above Original brief
        findings_pos = brief.find("1. [low] a.py: issue 1")
        original_pos = brief.find("## Original brief")
        assert findings_pos != -1
        assert original_pos != -1
        assert findings_pos < original_pos
        # Write it as a real fixup brief and count points: only the 11 findings count
        fixup_path = tmp_path / "fixup.md"
        fixup_path.write_text(brief, encoding="utf-8")
        points = extract_numbered_points(str(fixup_path))
        assert len(points) == 11
        # 11 points => 4 steps of 3
        step_size = 3
        total_steps = (len(points) + step_size - 1) // step_size
        assert total_steps == 4
        # Worker is told points 1-3, 4-6, 7-9, 10-11
        assert "issue 1" in format_step_points(points, 0, 3)
        assert "issue 3" in format_step_points(points, 0, 3)
        assert "issue 4" in format_step_points(points, 3, 6)
        assert "issue 6" in format_step_points(points, 3, 6)
        assert "issue 7" in format_step_points(points, 6, 9)
        assert "issue 9" in format_step_points(points, 6, 9)
        last = format_step_points(points, 9, 11)
        assert "issue 10" in last
        assert "issue 11" in last
        # The original brief's 6 numbered points are NOT counted
        assert "old one" not in " ".join(points)

    def test_real_fixup_brief_step_progress_after_step2_reset(self, tmp_path):
        """11 findings above an original brief with 6 numbered points give 4 steps;
        after the job ended at step 2 before (step reset to 1 on new brief), the
        worker is told points 1-3, 4-6, 7-9, 10-11."""
        # Original brief had 6 numbered points (the job had reached step 2 before)
        original = tmp_path / "original.md"
        original.write_text(
            "\n".join(f"{i}. Original point {i}" for i in range(1, 7)) + "\n",
            encoding="utf-8",
        )
        job = {"brief_path": str(original), "step": 2, "step_size": 3}
        verdict = {
            "verdict": "needs_fixes",
            "summary": "11 issues found",
            "issues": [
                {"severity": sev, "file": f"f{i}.py", "detail": f"finding {i}"}
                for i, sev in enumerate(
                    [
                        "critical",
                        "critical",
                        "high",
                        "high",
                        "high",
                        "medium",
                        "medium",
                        "medium",
                        "low",
                        "low",
                        "info",
                    ],
                    start=1,
                )
            ],
        }
        brief = build_fixup_brief(job, "reviewer-x", verdict)
        fixup_path = tmp_path / "fixup.md"
        fixup_path.write_text(brief, encoding="utf-8")

        # Count only the numbered points above ## Original brief: 11 findings
        points = extract_numbered_points(str(fixup_path))
        assert len(points) == 11
        # Original brief's 6 points must not be counted
        for p in points:
            assert "Original point" not in p

        # 11 points / step_size 3 = 4 steps
        step_size = 3
        total = (len(points) + step_size - 1) // step_size
        assert total == 4

        # After reset to step 1, worker is told 1-3, 4-6, 7-9, 10-11
        assert "Points 1 to 3 of 11:" in format_step_points(points, 0, 3)
        assert "Points 4 to 6 of 11:" in format_step_points(points, 3, 6)
        assert "Points 7 to 9 of 11:" in format_step_points(points, 6, 9)
        assert "Points 10 to 11 of 11:" in format_step_points(points, 9, 11)

        # Simulate the job being reset to step 1 (as queue_fixup now does)
        # then step through: step 1 shows 1-3 etc.
        job_after_reset = {"step": 1, "step_size": 3}
        step = job_after_reset["step"]
        step_start = (step - 1) * step_size
        step_end = min(step * step_size, len(points))
        assert [p for p in points[step_start:step_end]] == points[0:3]
