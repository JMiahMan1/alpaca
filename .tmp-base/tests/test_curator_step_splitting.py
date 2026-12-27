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
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from curator._brief_utils import (
    count_numbered_points,
    extract_numbered_points,
    format_step_points,
)
from curator.reviewer import _sort_findings_by_severity, build_fixup_brief
from curator.router import Router
from curator.store import Store
from curator.supervisor import (
    Supervisor,
    SupervisorConfig,
)
from tests.curator_fakes import (
    Clock,
    FakeHarness,
    commit_file,
    init_worktree,
    local_route_row,
    scripted_launcher,
    write_worker_report,
)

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
        formatted = format_step_points(points, step=1, total_steps=1, step_start=1, step_end=3)
        assert "Step 1 of 1" in formatted
        assert "points 1 to 3 of 3" in formatted
        assert "This is the last step." in formatted

    def test_eight_points_step1(self, tmp_path):
        """8 points step 1: points 1-3, 5 remaining."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        points = extract_numbered_points(str(brief))
        formatted = format_step_points(points, step=1, total_steps=3, step_start=1, step_end=3)
        assert "Step 1 of 3" in formatted
        assert "points 1 to 3 of 8" in formatted
        assert "5 more points come next step" in formatted

    def test_eight_points_step2(self, tmp_path):
        """8 points step 2: points 4-6, 2 remaining."""
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        points = extract_numbered_points(str(brief))
        formatted = format_step_points(points, step=2, total_steps=3, step_start=4, step_end=6)
        assert "Step 2 of 3" in formatted
        assert "points 4 to 6 of 8" in formatted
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
        step1 = format_step_points(points, step=1, total_steps=4, step_start=1, step_end=3)
        step2 = format_step_points(points, step=2, total_steps=4, step_start=4, step_end=6)
        step3 = format_step_points(points, step=3, total_steps=4, step_start=7, step_end=9)
        last = format_step_points(points, step=4, total_steps=4, step_start=10, step_end=11)
        assert "issue 1" in step1
        assert "issue 3" in step1
        assert "issue 4" in step2
        assert "issue 6" in step2
        assert "issue 7" in step3
        assert "issue 9" in step3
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
        assert "points 1 to 3 of 11" in format_step_points(points, step=1, total_steps=4, step_start=1, step_end=3)
        assert "points 4 to 6 of 11" in format_step_points(points, step=2, total_steps=4, step_start=4, step_end=6)
        assert "points 7 to 9 of 11" in format_step_points(points, step=3, total_steps=4, step_start=7, step_end=9)
        assert "points 10 to 11 of 11" in format_step_points(points, step=4, total_steps=4, step_start=10, step_end=11)

        # Simulate the job being reset to step 1 (as queue_fixup now does)
        # then step through: step 1 shows 1-3 etc.
        job_after_reset = {"step": 1, "step_size": 3}
        step = job_after_reset["step"]
        step_start = (step - 1) * step_size
        step_end = min(step * step_size, len(points))
        assert [p for p in points[step_start:step_end]] == points[0:3]


# -------------------------------------------------------------------
# Supervisor-level fake-worker end-to-end step-splitting tests
# -------------------------------------------------------------------


class ScriptedHandle:
    """A launched run driven by scripted poll callbacks (mirrors test_curator_supervisor)."""

    def __init__(self, on_poll, *, exit_code: int = 0) -> None:
        self.on_poll = on_poll
        self.exit_code = exit_code
        self.polls = 0
        self.terminated = False
        self._final: int | None = None

    def poll(self) -> int | None:
        if self._final is not None:
            return self._final
        self.polls += 1
        code = self.on_poll(self.polls)
        if code is not None:
            self._final = code
        return code

    def wait(self, timeout: float | None = None) -> int:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True


def make_supervisor(store, harness, clock, worktree, behaviors):
    launcher = scripted_launcher(behaviors)
    return Supervisor(
        store,
        harness,
        launcher,
        router=Router(sleep=lambda _seconds: None, leases=None),
        leases=None,
        clock=clock,
        sleep=lambda seconds: clock.advance(seconds),
        config=SupervisorConfig(poll_s=60),
    )


def make_finishing_behavior(worktree, report_dir, step: int = 1):
    """A scripted attempt that commits its fix and writes the worker report."""

    def behavior(entry, prompt, resume, state):
        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(
                worktree, f"fix_step_{step}.py", f"print('step {step}')\n", f"Curator: step {step}"
            )
            write_worker_report(report_dir, commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    return behavior


def test_step_size_works_without_any_setting(tmp_path, monkeypatch):
    """A fresh or just updated household has no such setting; its jobs run with the default."""
    from curator._brief_utils import DEFAULT_STEP_SIZE
    from curator.supervisor import _resolve_job_step_size, resolve_step_size

    monkeypatch.delenv("CURATOR_STEP_SIZE", raising=False)
    store = Store(tmp_path / "curator.db")
    assert resolve_step_size(store) == DEFAULT_STEP_SIZE
    assert _resolve_job_step_size({"id": "job_old", "step_size": None}) == DEFAULT_STEP_SIZE
    for unusable in ("", "0", "-2", "many"):
        store.maintenance_set("curator.step_size", unusable)
        assert resolve_step_size(store) == DEFAULT_STEP_SIZE
    monkeypatch.setenv("CURATOR_STEP_SIZE", "4")
    assert resolve_step_size(store) == 4
    store.maintenance_set("curator.step_size", "6")
    assert resolve_step_size(store) == 6
    store.close()


def selection(route):
    return SimpleNamespace(ranked=[SimpleNamespace(route=route)])


def step_prompts(launcher) -> list[str]:
    return [call["prompt"] for call in launcher.calls]


def job_step(store, job_id: str) -> int:
    row = store.fetchone("SELECT step FROM jobs WHERE id=?", (job_id,))
    return int(row["step"]) if row else -1


def job_step_size(store, job_id: str) -> int:
    row = store.fetchone("SELECT step_size FROM jobs WHERE id=?", (job_id,))
    return int(row["step_size"]) if row else -1


class TestStepSplittingSupervisor:
    def test_three_points_one_step(self, tmp_path, monkeypatch):
        """3 numbered points with step_size 3 stay one step; worker does all 3."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        harness = FakeHarness(worktree=str(tmp_path / "wt"))
        worktree = init_worktree(tmp_path / "wt")
        brief = _make_brief(tmp_path, ["point A", "point B", "point C"])
        job_id = "job_1"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "job_1", "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3,
            ),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        behaviors = [make_finishing_behavior(worktree, report_dir, step=1)]
        supervisor = make_supervisor(store, harness, clock, worktree, behaviors)
        result = supervisor.run("job_1", selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        # Step stays 1: 3 points fit one step
        assert job_step(store, "job_1") == 1
        # Only one attempt (one step)
        assert len(supervisor.launcher.calls) == 1
        # No step-splitting instruction: 3 points fit one step (total=1)
        prompt = supervisor.launcher.calls[0]["prompt"]
        assert "Step 1 of" not in prompt
        assert "Do points" not in prompt
        store.close()

    def test_eight_points_three_steps(self, tmp_path, monkeypatch):
        """8 numbered points with step_size 3 produce exactly 3 steps in one session."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        harness = FakeHarness(worktree=str(tmp_path / "wt"))
        worktree = init_worktree(tmp_path / "wt")
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        job_id = "job_1"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "job_1", "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3,
            ),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        behaviors = [
            make_finishing_behavior(worktree, report_dir, step=1),
            make_finishing_behavior(worktree, report_dir, step=2),
            make_finishing_behavior(worktree, report_dir, step=3),
        ]
        supervisor = make_supervisor(store, harness, clock, worktree, behaviors)
        result = supervisor.run("job_1", selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        # Step advanced to 3 (last step) and persisted
        assert job_step(store, "job_1") == 3
        # 3 attempts: one per step
        assert len(supervisor.launcher.calls) == 3
        # Step 1 prompt: points 1-3
        assert "Do points 1 to 3 of 8 now, only these" in supervisor.launcher.calls[0]["prompt"]
        assert "point 0" in supervisor.launcher.calls[0]["prompt"]
        assert "point 2" in supervisor.launcher.calls[0]["prompt"]
        assert "point 3" not in supervisor.launcher.calls[0]["prompt"]
        # Step 2 prompt: points 4-6
        assert "Do points 4 to 6 of 8 now, only these" in supervisor.launcher.calls[1]["prompt"]
        assert "point 3" in supervisor.launcher.calls[1]["prompt"]
        assert "point 5" in supervisor.launcher.calls[1]["prompt"]
        assert "point 6" not in supervisor.launcher.calls[1]["prompt"]
        # Step 3 prompt: points 7-8 (last step)
        assert "Do points 7 to 8 of 8 now, only these" in supervisor.launcher.calls[2]["prompt"]
        assert "point 6" in supervisor.launcher.calls[2]["prompt"]
        assert "point 7" in supervisor.launcher.calls[2]["prompt"]
        assert "This is the last step." in supervisor.launcher.calls[2]["prompt"]
        store.close()

    def test_restart_at_step_2_continues_at_step_2(self, tmp_path, monkeypatch):
        """A fresh supervisor on the same DB row resumes at step 2 and advances from there."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        harness = FakeHarness(worktree=str(tmp_path / "wt"))
        worktree = init_worktree(tmp_path / "wt")
        brief = _make_brief(tmp_path, [f"point {i}" for i in range(8)])
        # Job already at step 2 (persisted from a previous session)
        job_id = "job_1"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "job_1", "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 2, 3,
            ),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        behaviors = [
            make_finishing_behavior(worktree, report_dir, step=2),  # step 2 -> advances to 3
            make_finishing_behavior(worktree, report_dir, step=3),  # step 3 -> last step, awaiting_review
        ]
        supervisor = make_supervisor(store, harness, clock, worktree, behaviors)
        result = supervisor.run("job_1", selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        # Resumed at step 2, advanced to 3 (last step for 8 points/step_size 3)
        assert job_step(store, "job_1") == 3
        assert len(supervisor.launcher.calls) == 2
        # First attempt's prompt is step 2 (points 4-6)
        assert "Do points 4 to 6 of 8 now, only these" in supervisor.launcher.calls[0]["prompt"]
        # Second attempt's prompt is step 3 (points 7-8, last step)
        assert "Do points 7 to 8 of 8 now, only these" in supervisor.launcher.calls[1]["prompt"]
        assert "This is the last step." in supervisor.launcher.calls[1]["prompt"]
        store.close()

    def test_unnumbered_brief_single_step(self, tmp_path, monkeypatch):
        """A brief with no numbered points runs as a single unsplit step."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        harness = FakeHarness(worktree=str(tmp_path / "wt"))
        worktree = init_worktree(tmp_path / "wt")
        brief = tmp_path / "brief.md"
        brief.write_text("Just fix the parser and add tests.\n", encoding="utf-8")
        job_id = "job_1"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "job_1", "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3,
            ),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        behaviors = [make_finishing_behavior(worktree, report_dir, step=1)]
        supervisor = make_supervisor(store, harness, clock, worktree, behaviors)
        result = supervisor.run("job_1", selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        assert job_step(store, "job_1") == 1
        assert len(supervisor.launcher.calls) == 1
        # No step-splitting instruction in the prompt
        prompt = supervisor.launcher.calls[0]["prompt"]
        assert "Step 1 of" not in prompt
        assert "Do points" not in prompt
        store.close()

    def test_create_job_stores_passed_step_size_not_hardcoded(self, tmp_path, monkeypatch):
        """create_job INSERT stores resolved step/step_size (not hardcoded 1/3)."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CURATOR_STEP_SIZE", "7")
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        brief = _make_brief(tmp_path, ["a", "b", "c", "d"])
        supervisor = make_supervisor(store, FakeHarness(worktree=worktree), Clock(), worktree, [])
        job_id = supervisor.create_job(
            worktree=worktree,
            brief_path=str(brief),
            kind="backend_agentic",
            harness="opencode",
            step=1,
            step_size=None,
        )
        row = store.fetchone("SELECT step, step_size FROM jobs WHERE id=?", (job_id,))
        assert row["step"] == 1
        assert row["step_size"] == 7
        # explicit non-default also stored as given
        job_id2 = supervisor.create_job(
            worktree=worktree,
            brief_path=str(brief),
            kind="backend_agentic",
            harness="opencode",
            step=2,
            step_size=5,
        )
        row2 = store.fetchone("SELECT step, step_size FROM jobs WHERE id=?", (job_id2,))
        assert row2["step"] == 2
        assert row2["step_size"] == 5
        store.close()

    def test_api_creates_job_with_stored_step_size(self, tmp_path, monkeypatch):
        """CuratorAPI's shared create path stores step_size resolved from the setting."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CURATOR_STEP_SIZE", "5")
        store = Store(tmp_path / "curator.db")
        from curator.api import CuratorAPI, RunRequest

        api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
        request = RunRequest(
            brief_path=str(tmp_path / "brief.md"),
            worktree=str(tmp_path / "wt"),
            kind="backend_agentic",
            harness="opencode",
        )
        captured: dict[str, Any] = {}

        real_create_job = api.supervisor.create_job

        def spy_create_job(**kwargs: Any) -> str:
            captured.update(kwargs)
            return real_create_job(**kwargs)

        api.supervisor.create_job = spy_create_job  # type: ignore[method-assign]
        try:
            api.run_job(request)
        except Exception:
            pass  # no routes: the run may end before returning an outcome
        finally:
            api.supervisor.create_job = real_create_job  # type: ignore[method-assign]
        assert captured["step"] == 1
        assert captured["step_size"] == 5
        job_rows = store.fetchall("SELECT id, step, step_size FROM jobs")
        assert job_rows, "the API path must have stored the job row"
        for job_row in job_rows:
            assert int(job_row["step"]) == 1
            assert int(job_row["step_size"]) == 5
        store.close()

    def test_11_findings_all_handed_over_across_steps(self, tmp_path, monkeypatch):
        """11 findings produce 4 steps; all 11 handed to the worker across steps, none dropped."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        harness = FakeHarness(worktree=str(tmp_path / "wt"))
        worktree = init_worktree(tmp_path / "wt")
        # Fixup brief: 11 findings numbered 1-11 above ## Original brief
        brief_path = tmp_path / "fixup.md"
        brief_path.write_text(
            "# AI fixup brief\n\n"
            "Verdict: needs_fixes\n"
            "Summary: 11 issues found\n\n"
            "1. [critical] a.py: finding 1\n"
            "2. [critical] b.py: finding 2\n"
            "3. [high] c.py: finding 3\n"
            "4. [high] d.py: finding 4\n"
            "5. [high] e.py: finding 5\n"
            "6. [medium] f.py: finding 6\n"
            "7. [medium] g.py: finding 7\n"
            "8. [medium] h.py: finding 8\n"
            "9. [low] i.py: finding 9\n"
            "10. [low] j.py: finding 10\n"
            "11. [info] k.py: finding 11\n"
            "\n## Original brief\n\nfix the parser\n",
            encoding="utf-8",
        )
        job_id = "job_1"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "job_1", "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief_path), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3,
            ),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        behaviors = [
            make_finishing_behavior(worktree, report_dir, step=1),  # step 1: findings 1-3
            make_finishing_behavior(worktree, report_dir, step=2),  # step 2: findings 4-6
            make_finishing_behavior(worktree, report_dir, step=3),  # step 3: findings 7-9
            make_finishing_behavior(worktree, report_dir, step=4),  # step 4: findings 10-11
        ]
        supervisor = make_supervisor(store, harness, clock, worktree, behaviors)
        result = supervisor.run("job_1", selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        assert job_step(store, "job_1") == 4
        assert len(supervisor.launcher.calls) == 4
        # Step 1: findings 1-3
        p1 = supervisor.launcher.calls[0]["prompt"]
        assert "finding 1" in p1
        assert "finding 2" in p1
        assert "finding 3" in p1
        assert "finding 4" not in p1
        # Step 2: findings 4-6
        p2 = supervisor.launcher.calls[1]["prompt"]
        assert "finding 4" in p2
        assert "finding 5" in p2
        assert "finding 6" in p2
        assert "finding 7" not in p2
        # Step 3: findings 7-9
        p3 = supervisor.launcher.calls[2]["prompt"]
        assert "finding 7" in p3
        assert "finding 8" in p3
        assert "finding 9" in p3
        assert "finding 10" not in p3
        # Step 4: findings 10-11 (last step)
        p4 = supervisor.launcher.calls[3]["prompt"]
        assert "finding 10" in p4
        assert "finding 11" in p4
        assert "This is the last step." in p4
        # Persisted findings index records full handover across steps.
        row = store.fetchone("SELECT findings_json FROM jobs WHERE id=?", ("job_1",))
        import json as _json
        state = _json.loads(row["findings_json"])
        assert state == {"total": 11, "handled": 11}
        store.close()

    def test_fixup_brief_always_includes_all_findings_even_with_stale_index(self, tmp_path):
        """A new verdict is a new review of the current code, so every finding in
        it is still open. Even when the job carries a stale part-way index with the
        same total, the brief must contain ALL findings numbered from 1."""
        issues = [
            {"severity": "critical", "file": "a.py", "detail": "finding 1"},
            {"severity": "critical", "file": "b.py", "detail": "finding 2"},
            {"severity": "high", "file": "c.py", "detail": "finding 3"},
            {"severity": "high", "file": "d.py", "detail": "finding 4"},
            {"severity": "high", "file": "e.py", "detail": "finding 5"},
        ]
        verdict = {"verdict": "needs_fixes", "summary": "5 issues", "issues": issues}
        # Stored as 3 of 5 from a previous brief, but this is a new verdict with
        # 5 other findings (same count by chance).
        job = {
            "brief_path": "",
            "brief": "Original brief text",
            "findings_json": '{"total": 5, "handled": 3}',
        }
        brief = build_fixup_brief(job, "reviewer", verdict)
        rebuilt_path = tmp_path / "rebuilt.md"
        rebuilt_path.write_text(brief, encoding="utf-8")
        points = extract_numbered_points(str(rebuilt_path))
        assert points == [
            "[critical] a.py: finding 1",
            "[critical] b.py: finding 2",
            "[high] c.py: finding 3",
            "[high] d.py: finding 4",
            "[high] e.py: finding 5",
        ]
        assert "1. [critical] a.py: finding 1" in brief
        assert "2. [critical] b.py: finding 2" in brief
        assert "3. [high] c.py: finding 3" in brief
        assert "4. [high] d.py: finding 4" in brief
        assert "5. [high] e.py: finding 5" in brief

    def test_new_verdict_with_same_count_hands_over_all_findings(self, tmp_path, monkeypatch):
        """A job stored as 3 of 5, a new verdict with 5 other findings: the new
        brief contains all 5 (numbered from 1) and the supervisor hands over all 5.
        A new verdict is a new review of the current code, so none are left out."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        issues = [
            {"severity": "critical", "file": "x.py", "detail": "new finding A"},
            {"severity": "high", "file": "y.py", "detail": "new finding B"},
            {"severity": "medium", "file": "z.py", "detail": "new finding C"},
            {"severity": "medium", "file": "w.py", "detail": "new finding D"},
            {"severity": "low", "file": "v.py", "detail": "new finding E"},
        ]
        verdict = {"verdict": "needs_fixes", "summary": "5 issues", "issues": issues}
        # Simulate a stale part-way index from a previous brief (3 of 5).
        job = {
            "brief_path": "",
            "brief": "Original brief text",
            "findings_json": '{"total": 5, "handled": 3}',
        }
        brief = build_fixup_brief(job, "reviewer", verdict)
        brief_path = tmp_path / "fixup_new.md"
        brief_path.write_text(brief, encoding="utf-8")
        # All 5 are in the brief, numbered from 1 (most serious first).
        points = extract_numbered_points(str(brief_path))
        assert points == [
            "[critical] x.py: new finding A",
            "[high] y.py: new finding B",
            "[medium] w.py: new finding D",
            "[medium] z.py: new finding C",
            "[low] v.py: new finding E",
        ]

        # New brief is set: reset index to 0 of that total and step to 1.
        job_id = "job_new_verdict"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size, findings_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                job_id, "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief_path), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3, '{"total": 5, "handled": 0}',
            ),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        harness = FakeHarness(worktree=worktree)
        sup = make_supervisor(store, harness, clock, worktree, [
            make_finishing_behavior(worktree, report_dir, step=1),
            make_finishing_behavior(worktree, report_dir, step=2),
        ])
        result = sup.run(job_id, selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        assert len(sup.launcher.calls) == 2
        p1 = sup.launcher.calls[0]["prompt"]
        assert "new finding A" in p1
        assert "new finding B" in p1
        assert "new finding D" in p1
        assert "new finding C" not in p1
        p2 = sup.launcher.calls[1]["prompt"]
        assert "new finding C" in p2
        assert "new finding E" in p2
        assert "new finding A" not in p2
        row = store.fetchone("SELECT findings_json FROM jobs WHERE id=?", (job_id,))
        import json as _json
        state = _json.loads(row["findings_json"])
        assert state == {"total": 5, "handled": 5}
        store.close()

    def test_unnumbered_fixup_after_numbered_clears_stale_index(self, tmp_path, monkeypatch):
        """A new unnumbered brief after a numbered one must not be treated as a
        continuation of the old findings index."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        # New brief has no numbered points.
        brief = tmp_path / "fixup_unnumbered.md"
        brief.write_text(
            "# AI fixup brief\n\nNo numbered findings.\n\n## Original brief\n\nx\n",
            encoding="utf-8",
        )
        job_id = "job_unnumbered_after_numbered"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size, findings_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                job_id, "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3, '{"total": 6, "handled": 6}',
            ),
        )
        # Simulate queue_fixup reset for an unnumbered brief: clear stale index.
        from curator._brief_utils import count_numbered_points
        total_findings = count_numbered_points(str(brief))
        assert total_findings == 0
        store.execute(
            "UPDATE jobs SET step=1, findings_json=?, updated_at=? WHERE id=?",
            (None, "t", job_id),
        )
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id
        harness = FakeHarness(worktree=worktree)
        sup = make_supervisor(store, harness, clock, worktree, [
            make_finishing_behavior(worktree, report_dir, step=1),
        ])
        result = sup.run(job_id, selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        assert len(sup.launcher.calls) == 1
        prompt = sup.launcher.calls[0]["prompt"]
        assert "Step 1 of" not in prompt
        row = store.fetchone("SELECT findings_json FROM jobs WHERE id=?", (job_id,))
        import json as _json
        state = _json.loads(row["findings_json"])
        assert state == {"total": 0, "handled": 0}
        store.close()

    def test_null_step_size_row_backfills_and_runs(self, tmp_path, monkeypatch):
        """A legacy NULL step_size row is backfilled from config on resume and runs."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CURATOR_STEP_SIZE", "2")
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        harness = FakeHarness(worktree=worktree)
        brief = _make_brief(tmp_path, ["p1", "p2", "p3", "p4"])
        job_id = "job_null_step_size"
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                job_id, "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, None,
            ),
        )
        from curator.supervisor import worker_report_path
        job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        report_path = worker_report_path(job)

        def make_behavior(step_n: int):
            def behavior(entry, prompt, resume, state):
                if not any(s["id"] == "ses_null" for s in harness.sessions):
                    harness.add_session("ses_null", worktree, updated_epoch=clock.now)
                def on_poll(polls: int) -> int | None:
                    if polls < 2:
                        return None
                    sha = commit_file(worktree, f"fix_{step_n}.py", f"print('ok {step_n}')\n", f"Curator: fix {step_n}")
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    report_path.write_text(json.dumps({
                        "commit_sha": sha,
                        "test_counts": {"pytest": 1},
                        "checklist": [{"item": "fix", "status": "done"}],
                        "files_changed": [f"fix_{step_n}.py"],
                        "background_processes": [],
                        "remaining_issues": [],
                        "ended_because": "complete",
                    }), encoding="utf-8")
                    return 0
                return ScriptedHandle(on_poll)
            return behavior

        supervisor = make_supervisor(store, harness, clock, worktree, [make_behavior(1), make_behavior(2)])
        result = supervisor.run(job_id, selection(local_route_row("qwen3-30b--q4_k_m")))
        assert result["status"] == "awaiting_review"
        row = store.fetchone("SELECT step_size FROM jobs WHERE id=?", (job_id,))
        assert row["step_size"] == 2
        store.close()

    def test_fixup_prompt_carries_step_window(self, tmp_path, monkeypatch):
        """A fixup-reasons run prompt must carry the step window."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CURATOR_STEP_SIZE", "3")
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        harness = FakeHarness(worktree=worktree)
        brief = _make_brief(tmp_path, [f"finding {i}" for i in range(1, 6)])
        supervisor = make_supervisor(store, harness, clock, worktree, [])
        job_id = supervisor.create_job(
            worktree=worktree,
            brief_path=str(brief),
            kind="backend_agentic",
            harness="opencode",
        )
        job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        prompt = supervisor._prompt(
            str(brief),
            resume=False,
            report_path=str(tmp_path / "report.json"),
            fixup_reasons=["commit_sha missing"],
            fixup_in_session=True,
            job=job,
        )
        assert "Step 1 of 2" in prompt
        assert "points 1 to 3 of 5" in prompt
        assert "finding 1" in prompt
        assert "finding 3" in prompt
        assert "finding 4" not in prompt
        store.close()

    def test_step_advance_uses_same_session_and_records_window_handled(self, tmp_path, monkeypatch):
        """Fake-worker end-to-end: create -> run -> DONE across 2 steps.

        Fails if the second step uses a different session handle or if recorded
        findings handled differs from the window issued in the worker instruction.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CURATOR_STEP_SIZE", "2")
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        harness = FakeHarness(worktree=worktree)
        brief = _make_brief(tmp_path, ["p1", "p2", "p3", "p4"])
        supervisor = make_supervisor(store, harness, clock, worktree, [])
        job_id = supervisor.create_job(
            worktree=worktree,
            brief_path=str(brief),
            kind="backend_agentic",
            harness="opencode",
        )
        from curator.supervisor import worker_report_path
        job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        report_path = worker_report_path(job)

        seen = []

        def step_behavior(step_n: int):
            def behavior(entry, prompt, resume, state):
                # Make the session discoverable by the supervisor (created at
                # fake-clock time, so it passes the started_at freshness check).
                if not any(s["id"] == "ses_same" for s in harness.sessions):
                    harness.add_session("ses_same", worktree, updated_epoch=clock.now)

                def on_poll(polls: int) -> int | None:
                    if polls < 2:
                        return None
                    sha = commit_file(
                        worktree, f"step_{step_n}.py", f"print('step {step_n}')\n", f"Curator: step {step_n}"
                    )
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    report_path.write_text(json.dumps({
                        "commit_sha": sha,
                        "test_counts": {"pytest": 1},
                        "checklist": [{"item": f"step {step_n}", "status": "done"}],
                        "files_changed": [f"step_{step_n}.py"],
                        "background_processes": [],
                        "remaining_issues": [],
                        "ended_because": "complete",
                    }), encoding="utf-8")
                    return 0
                seen.append({"step": step_n, "prompt": prompt, "continue_session_id": state.continue_session_id})
                return ScriptedHandle(on_poll)
            return behavior

        supervisor.launcher = scripted_launcher([step_behavior(1), step_behavior(2)])
        result = supervisor.run(job_id, selection(local_route_row("qwen3-30b--q4_k_m")))

        assert result["status"] == "awaiting_review"
        calls = supervisor.launcher.calls
        assert len(calls) == 2

        first_prompt = calls[0]["prompt"]
        second_prompt = calls[1]["prompt"]
        assert "Step 1 of 2" in first_prompt
        assert "points 1 to 2 of 4" in first_prompt
        assert "Step 2 of 2" in second_prompt
        assert "points 3 to 4 of 4" in second_prompt

        # Same session handle reused for the second step.
        assert calls[0]["state"].continue_session_id == ""
        assert calls[1]["state"].continue_session_id == "ses_same"

        # Recorded findings handled matches the window issued in the instruction.
        row = store.fetchone("SELECT findings_json, step FROM jobs WHERE id=?", (job_id,))
        import json as _json
        state = _json.loads(row["findings_json"])
        assert row["step"] == 2
        assert state["total"] == 4
        # After step 2 the handled count must match the issued window end (4).
        assert state["handled"] == 4
        store.close()
