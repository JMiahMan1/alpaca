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

    def test_fixup_brief_resumes_from_persisted_findings_index(self, tmp_path):
        """A re-review rebuilds the fixup brief from persisted state: only remaining
        findings are listed, numbered from handled+1, none dropped or renumbered."""
        issues = [
            {"severity": "critical", "file": "a.py", "detail": "finding 1"},
            {"severity": "critical", "file": "b.py", "detail": "finding 2"},
            {"severity": "high", "file": "c.py", "detail": "finding 3"},
            {"severity": "high", "file": "d.py", "detail": "finding 4"},
            {"severity": "high", "file": "e.py", "detail": "finding 5"},
            {"severity": "medium", "file": "f.py", "detail": "finding 6"},
            {"severity": "medium", "file": "g.py", "detail": "finding 7"},
            {"severity": "medium", "file": "h.py", "detail": "finding 8"},
            {"severity": "low", "file": "i.py", "detail": "finding 9"},
            {"severity": "low", "file": "j.py", "detail": "finding 10"},
            {"severity": "info", "file": "k.py", "detail": "finding 11"},
        ]
        verdict = {"verdict": "needs_fixes", "summary": "11 issues", "issues": issues}
        # 6 findings already handed over in earlier rounds.
        job = {
            "brief_path": "",
            "brief": "Original brief text",
            "findings_json": '{"total": 11, "handled": 6}',
        }
        brief = build_fixup_brief(job, "reviewer", verdict)
        rebuilt_path = tmp_path / "rebuilt.md"
        rebuilt_path.write_text(brief, encoding="utf-8")
        points = extract_numbered_points(str(rebuilt_path))
        assert points == [
            "[medium] g.py: finding 7",
            "[medium] h.py: finding 8",
            "[low] i.py: finding 9",
            "[low] j.py: finding 10",
            "[info] k.py: finding 11",
        ]
        # Numbering continues from handled+1 (no renumber from 1).
        assert "1. [critical] a.py: finding 1" not in brief
        assert "6. [medium] f.py: finding 6" not in brief
        assert "7. [medium] g.py: finding 7" in brief
        assert "8. [medium] h.py: finding 8" in brief
        assert "9. [low] i.py: finding 9" in brief
        assert "10. [low] j.py: finding 10" in brief
        assert "11. [info] k.py: finding 11" in brief

    def test_11_findings_handed_over_across_successive_fixup_rounds(self, tmp_path, monkeypatch):
        """Across successive fixup rounds the persisted findings index continues:
        round 1 handles findings 1-6, round 2 (fresh supervisor, rebuilt brief,
        step reset to 1, findings_json preserved) hands over only 7-11, none
        dropped or renumbered, and the persisted index ends at handled=11."""
        monkeypatch.chdir(tmp_path)
        clock = Clock()
        store = Store(tmp_path / "curator.db")
        worktree = init_worktree(tmp_path / "wt")
        issues = [
            {"severity": "critical", "file": "a.py", "detail": "finding 1"},
            {"severity": "critical", "file": "b.py", "detail": "finding 2"},
            {"severity": "high", "file": "c.py", "detail": "finding 3"},
            {"severity": "high", "file": "d.py", "detail": "finding 4"},
            {"severity": "high", "file": "e.py", "detail": "finding 5"},
            {"severity": "medium", "file": "f.py", "detail": "finding 6"},
            {"severity": "medium", "file": "g.py", "detail": "finding 7"},
            {"severity": "medium", "file": "h.py", "detail": "finding 8"},
            {"severity": "low", "file": "i.py", "detail": "finding 9"},
            {"severity": "low", "file": "j.py", "detail": "finding 10"},
            {"severity": "info", "file": "k.py", "detail": "finding 11"},
        ]
        verdict = {"verdict": "needs_fixes", "summary": "11 issues", "issues": issues}

        job_id = "job_rounds"
        report_dir = tmp_path / "data" / "curator" / "jobs" / job_id

        # Round 1: handle steps 1-2 (findings 1-6) of a 6-finding brief.
        brief_6 = tmp_path / "fixup6.md"
        brief_6.write_text(
            "# AI fixup brief\n\n"
            "1. [critical] a.py: finding 1\n"
            "2. [critical] b.py: finding 2\n"
            "3. [high] c.py: finding 3\n"
            "4. [high] d.py: finding 4\n"
            "5. [high] e.py: finding 5\n"
            "6. [medium] f.py: finding 6\n"
            "\n## Original brief\n\nfix the parser\n",
            encoding="utf-8",
        )
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                job_id, "local", worktree, "", 1, "", "private", "backend_agentic", 3, 3, 0,
                "requested", str(brief_6), "", "cli", "t", "t", "0", "0", None, None, 0, 0,
                "", "opencode", None, None, "", 1, 3,
            ),
        )
        harness1 = FakeHarness(worktree=worktree)
        sup1 = make_supervisor(store, harness1, clock, worktree, [
            make_finishing_behavior(worktree, report_dir, step=1),
            make_finishing_behavior(worktree, report_dir, step=2),
        ])
        r1 = sup1.run(job_id, selection(local_route_row("qwen3-30b--q4_k_m")))
        assert r1["status"] == "awaiting_review"
        row = store.fetchone("SELECT findings_json, step FROM jobs WHERE id=?", (job_id,))
        import json as _json
        state1 = _json.loads(row["findings_json"])
        assert state1 == {"total": 6, "handled": 6}

        # Re-review returns the same 11 issues (fresh verdict). Persist the global
        # index as handled 6 of 11 and reset step to 1 (as queue_fixup does), then
        # rebuild the fixup brief from persisted state.
        store.execute(
            "UPDATE jobs SET findings_json=?, step=1, state='queued', updated_at=? WHERE id=?",
            (_json.dumps({"total": 11, "handled": 6}), "t", job_id),
        )
        job_row = dict(store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,)))
        rebuilt = build_fixup_brief(job_row, "reviewer", verdict)
        rebuilt_path = tmp_path / "fixup_round2.md"
        rebuilt_path.write_text(rebuilt, encoding="utf-8")
        # The rebuilt brief must contain only remaining findings, numbered 7-11
        # (the raw substring check is impossible: the original brief section
        # embeds the old numbered lines verbatim).
        points = extract_numbered_points(str(rebuilt_path))
        assert points == [
            "[medium] g.py: finding 7",
            "[medium] h.py: finding 8",
            "[low] i.py: finding 9",
            "[low] j.py: finding 10",
            "[info] k.py: finding 11",
        ]
        assert "7. [medium] g.py: finding 7" in rebuilt
        assert "11. [info] k.py: finding 11" in rebuilt

        # Round 2: fresh supervisor run on the rebuilt brief. Step reset to 1,
        # findings_json preserved. It must hand over only 7-11, none renumbered.
        # Steps 3 and 4 name distinct files: the worktree already holds the
        # round-1 commits fix_step_1.py and fix_step_2.py.
        store.execute("UPDATE jobs SET brief_path=? WHERE id=?", (str(rebuilt_path), job_id))
        harness2 = FakeHarness(worktree=worktree)
        sup2 = make_supervisor(store, harness2, clock, worktree, [
            make_finishing_behavior(worktree, report_dir, step=3),
            make_finishing_behavior(worktree, report_dir, step=4),
        ])
        r2 = sup2.run(job_id, selection(local_route_row("qwen3-30b--q4_k_m")))
        assert r2["status"] == "awaiting_review"
        assert len(sup2.launcher.calls) == 2
        p1 = sup2.launcher.calls[0]["prompt"]
        assert "finding 7" in p1
        assert "finding 8" in p1
        assert "finding 9" in p1
        assert "finding 4" not in p1
        assert "finding 6" not in p1
        assert "finding 10" not in p1
        p2 = sup2.launcher.calls[1]["prompt"]
        assert "finding 10" in p2
        assert "finding 11" in p2
        assert "finding 9" not in p2
        assert "finding 6" not in p2
        row2 = store.fetchone("SELECT findings_json FROM jobs WHERE id=?", (job_id,))
        state2 = _json.loads(row2["findings_json"])
        # Global index preserved across rounds: all 11 handed over, none dropped.
        assert state2 == {"total": 11, "handled": 11}
        store.close()
