"""Supervisor: stall diagnosis, fresh restarts, and completion verification.

Every rule here cost time or money in the manual runner: a stalled generation
restarts fresh on the same model, long reasoning and long shell tools are
healthy work that must not be killed, and exit zero is not done.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import curator.supervisor as supervisor_module
from curator.harness import subprocess_runner
from curator.router import Router
from curator.scheduler import LeaseManager
from curator.store import Store
from curator.supervisor import (
    MAX_RUNTIME_S,
    MAX_STALL_RESTARTS,
    NO_PROGRESS_S,
    STALL_SECS,
    TOOL_MAX_SECS,
    GitRepo,
    StallWatchdog,
    Supervisor,
    SupervisorConfig,
    WatchDecision,
    WorkerReport,
    detect_weak_model_artifacts,
    files_half_copied,
    package_fingerprint,
    supervisor_config_from_env,
)
from tests.curator_fakes import (
    Clock,
    FakeHandle,
    FakeHarness,
    StubbornHarness,
    commit_file,
    git_head,
    init_worktree,
    local_route_row,
    scripted_launcher,
    write_worker_report,
)

MODEL = "qwen3-30b--q4_k_m"


class ScriptedHandle:
    """A launched run driven by scripted poll callbacks.

    ``poll`` is idempotent once the process has exited: the supervisor polls a
    finished handle again when it reads the exit code.
    """

    def __init__(self, on_poll: Callable[[int], int | None], *, exit_code: int = 0) -> None:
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
        return self._final if self._final is not None else self.exit_code

    def terminate(self) -> None:
        self.terminated = True


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def worktree(tmp_path):
    return init_worktree(tmp_path / "wt")


@pytest.fixture
def harness(worktree):
    return FakeHarness(worktree=worktree)


def make_supervisor(
    store: Store,
    harness: FakeHarness,
    launcher: Any,
    clock: Clock,
    *,
    leases: LeaseManager | None = None,
    **overrides: Any,
) -> Supervisor:
    config = SupervisorConfig(poll_s=60, **overrides)
    return Supervisor(
        store,
        harness,
        launcher,
        router=Router(sleep=lambda _seconds: None, leases=leases),
        leases=leases,
        clock=clock,
        sleep=lambda seconds: clock.advance(seconds),
        config=config,
    )


def create_job(supervisor: Supervisor, worktree: str, brief: Path, *, base_sha: str | None = None) -> str:
    return supervisor.create_job(
        worktree=worktree,
        brief_path=str(brief),
        kind="backend_agentic",
        base_sha=base_sha,
    )


def selection(route: dict[str, Any]) -> Any:
    return SimpleNamespace(ranked=[SimpleNamespace(route=route)])


def job_dir(tmp_path: Path, job_id: str) -> Path:
    return tmp_path / "data" / "curator" / "jobs" / job_id


def event_types(store: Store, job_id: str) -> list[str]:
    return [event["type"] for event in store.events(job_id)]


def write_brief(tmp_path: Path) -> Path:
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    return brief


def finishing_worker(worktree: str, report_dir: Path, *, background_processes: list[str] | None = None,
                     ended_because: str = "complete", log_text: str = "") -> Callable[[Any], FakeHandle]:
    """A scripted attempt that commits its fix and writes the worker report."""

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(
                report_dir,
                commit_sha=sha,
                background_processes=background_processes,
                ended_because=ended_because,
            )
            if log_text and state.log_path:
                Path(state.log_path).write_text(log_text, encoding="utf-8")
            return 0

        return ScriptedHandle(on_poll)

    return behavior


def stalling_worker(harness: FakeHarness, worktree: str, parts: list[dict[str, Any]],
                    session_prefix: str, *, clock: Clock | None = None) -> Callable[[Any], FakeHandle]:
    """A scripted attempt whose generation never grows: a confirmed stall."""

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        session_id = state.continue_session_id or f"{session_prefix}_{entry.stall_restarts}"
        epoch = clock.now if clock is not None else None
        harness.add_session(session_id, worktree, updated_epoch=epoch)
        # Every try says something before it stops: a model that says nothing is a silent route.
        harness.set_message(session_id, [*parts, FakeHarness.text_part(f"try {entry.stall_restarts}")] if parts else [])
        return FakeHandle(exit_after=None)

    return behavior


STATIC_PARTS = [FakeHarness.text_part("half a thought")]


# --------------------------------------------------------------- stall rules
def test_a_stalled_generation_restarts_in_its_session_on_the_same_model(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    behaviors.append(stalling_worker(harness, worktree, STATIC_PARTS, "ses_stall", clock=clock))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    assert result["native_id"] == MODEL
    types = event_types(store, job_id)
    assert types.count("STALL_CHECK") == 1
    assert types.count("STALLED") == 1
    assert types.count("RESTARTED") == 1
    assert types[-1] == "DONE"
    # The stalled session is interrupted by ID before the fresh restart.
    assert harness.interrupted == ["ses_stall_0"]
    # The restart goes on in the same session, on the same model.
    calls = launcher.calls
    assert len(calls) == 2
    assert calls[0]["resume"] is False
    assert calls[1]["resume"] is True
    assert calls[1]["state"].continue_session_id == "ses_stall_0"
    assert "from where this session stopped" in calls[1]["prompt"]
    assert "git status" in calls[1]["prompt"]
    assert {call["entry"].native_id for call in calls} == {MODEL}
    restarted = next(event for event in store.events(job_id) if event["type"] == "RESTARTED")
    assert restarted["payload"]["restart"] == 1
    assert restarted["payload"]["native_id"] == MODEL
    lines = supervisor.lines
    assert any(line.startswith("STALLED ses_stall_0") for line in lines)
    assert any(line.startswith(f"RESTARTED {MODEL} in its session (1/2)") for line in lines)
    assert lines[-1] == f"DONE {job_id} on {MODEL}"


def test_two_restarts_then_fall_through_with_evidence(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.extend([stalling_worker(harness, worktree, STATIC_PARTS, "ses_stall", clock=clock)] * 3)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert types.count("STALLED") == 3
    assert types.count("RESTARTED") == 2
    assert types.count("FALLTHROUGH_AFTER_STALL") == 1
    assert harness.interrupted == ["ses_stall_0"] * 3
    fallthroughs = result["fallthroughs"]
    assert len(fallthroughs) == 1
    assert fallthroughs[0]["classification"] == "stalled_exhausted"


def test_long_reasoning_is_not_killed(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    class ReasoningHarness(FakeHarness):
        """A reasoning stream: every read shows more content."""

        def __init__(self) -> None:
            super().__init__(worktree=worktree)
            self.reads = 0

        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            self.reads += 1
            return {
                "id": "msg_reasoning",
                "parts": [{"type": "reasoning", "text": "r" * (4000 * self.reads)}],
            }

    harness = ReasoningHarness()
    job_id_holder: dict[str, str] = {}

    def attempt(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        harness.add_session("ses_reasoning", worktree)

        def on_poll(polls: int) -> int | None:
            if polls < 7:
                return None
            if polls == 7:
                # The streamed work lands as a commit while the run continues.
                sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
                write_worker_report(job_dir(tmp_path, job_id_holder["job_id"]), commit_sha=sha)
                return None
            return 0

        return ScriptedHandle(on_poll)

    supervisor = make_supervisor(store, harness, attempt, clock)
    job_id_holder["job_id"] = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id_holder["job_id"], selection(local_route_row(MODEL)))

    # Six plus minutes of simulated wall clock with 30,000+ characters of
    # streamed reasoning is progress, never a stall.
    assert harness.reads >= 7
    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id_holder["job_id"])
    assert "STALL_CHECK" not in types
    assert "STALLED" not in types
    assert harness.interrupted == []
    assert "COMMIT" in types
    assert types[-1] == "DONE"


def test_a_long_shell_tool_is_not_killed(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    def long_test_suite(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        # A real test suite has been running for 20 of its 45 allowed minutes.
        harness.add_session("ses_suite", worktree)
        harness.set_message(
            "ses_suite",
            [FakeHarness.text_part("running the suite"), FakeHarness.running_shell_tool(1200)],
        )

        def on_poll(polls: int) -> int | None:
            if polls < 8:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    supervisor = make_supervisor(store, harness, long_test_suite, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert "STALL_CHECK" not in types
    assert "STALLED" not in types
    assert "WATCH_NOTE" in types  # recorded as exempt, with the evidence
    assert harness.interrupted == []
    assert types[-1] == "DONE"


def test_a_shell_tool_over_the_ceiling_is_a_stall(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def over_the_ceiling(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        harness.add_session("ses_hung", worktree)
        harness.set_message(
            "ses_hung",
            [FakeHarness.text_part("stuck"), FakeHarness.running_shell_tool(TOOL_MAX_SECS + 600)],
        )
        return FakeHandle(exit_after=None)

    behaviors.append(over_the_ceiling)
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert types.count("STALLED") == 1
    assert types.count("RESTARTED") == 1
    stalled = next(event for event in store.events(job_id) if event["type"] == "STALLED")
    assert stalled["payload"]["evidence"]["running_shell_tool_secs"] >= TOOL_MAX_SECS


def test_a_stalled_subagent_is_a_stall_not_a_long_task(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def stuck_subagent(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        harness.add_session("ses_subagent", worktree)
        harness.set_message(
            "ses_subagent",
            [FakeHarness.text_part("dispatching"), FakeHarness.running_task_tool(400)],
        )
        return FakeHandle(exit_after=None)

    behaviors.append(stuck_subagent)
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert types.count("STALLED") == 1
    assert "WATCH_NOTE" not in types  # a subagent is never exempt
    stalled = next(event for event in store.events(job_id) if event["type"] == "STALLED")
    assert stalled["payload"]["evidence"]["running_task_age"] >= 300


# ------------------------------------------------- completion verification
def test_exit_zero_without_a_commit_is_rejected(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    assert store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))["state"] == "failed"
    attempt = store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert attempt["error_class"] == "verification_failed"
    assert event_types(store, job_id)[-1] == "FAILED"
    verified, reasons = supervisor.verify_completion(supervisor.job(job_id) or {}, None, "")
    assert not verified
    assert any("no new commit" in reason for reason in reasons)
    assert "no structured worker report" in reasons


def test_exit_zero_with_background_tests_is_rejected(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(finishing_worker(
        worktree, job_dir(tmp_path, job_id), background_processes=["pytest -q"]
    ))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    attempt = store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert attempt["error_class"] == "verification_failed"
    job = supervisor.job(job_id) or {}
    verified, _reasons = supervisor.verify_completion(job, None, "")
    assert not verified


def test_a_success_log_mentioning_quota_with_a_real_commit_runs_once(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    log_dir_holder: dict[str, Path] = {}

    def attempt(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        if state.log_path:
            Path(state.log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(state.log_path).write_text(
                "checked the quota of free requests, all fine\n", encoding="utf-8"
            )

        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(log_dir_holder["report_dir"], commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        state.log_path = str(log_dir_holder["log_dir"] / f"{state.attempt_id}.log")
        return attempt(entry, prompt, resume, state)

    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    log_dir_holder["log_dir"] = job_dir(tmp_path, job_id) / "attempts"
    log_dir_holder["report_dir"] = job_dir(tmp_path, job_id)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    assert result["attempts"] == 1
    attempts = store.fetchall("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert len(attempts) == 1
    assert attempts[0]["error_class"] == "ok"
    assert event_types(store, job_id).count("ATTEMPT_STARTED") == 1


def test_dirty_tree_and_max_context_block_done(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job = supervisor.job(job_id) or {}

    # A dirty tree with no new commit.
    Path(worktree, "uncommitted.txt").write_text("half an edit\n", encoding="utf-8")
    verified, reasons = supervisor.verify_completion(job, None, "")
    assert not verified
    assert any("worktree is not clean" in reason for reason in reasons)

    # A worker that stopped on a context limit.
    sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha, ended_because="max_context")
    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not verified
    assert any("max_context" in reason for reason in reasons)

    # A log tail that mentions a context limit.
    verified, reasons = supervisor.verify_completion(
        job, WorkerReport.load(report), "stopped: maximum context reached"
    )
    assert not verified
    assert any("context limit" in reason for reason in reasons)


def test_a_reported_commit_must_be_one_of_the_job(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job = supervisor.job(job_id) or {}
    job["base_sha"] = git_head(worktree)
    reported = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
    # Curator commits on top when it restarts; the report then names the commit before it.
    Path(worktree, "more.py").write_text("x = 1\n", encoding="utf-8")
    supervisor.git(worktree).commit("WIP: maintenance interrupt", "Curator")
    head = git_head(worktree)
    assert head != reported
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=reported)
    _verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not any("is not HEAD" in reason for reason in reasons)

    # A reported hash whose first 7 chars agree with HEAD is a typo, not a fault.
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=head[:7] + "0" * 33)
    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not any("is not HEAD" in reason for reason in reasons)

    # A reported hash that is not a real commit in this repository at all is not a fault.
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha="0" * 40)
    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not any("is not HEAD" in reason for reason in reasons)

    # base_sha is a real commit that HEAD contains: not a fault.
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=job["base_sha"])
    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not any("is not HEAD" in reason for reason in reasons)

    # A reported hash that IS another real commit which HEAD does not contain still stops it.
    subprocess.run(
        ["git", "checkout", "-qb", "foreign-branch", job["base_sha"]], cwd=worktree, check=True
    )
    foreign = commit_file(worktree, "foreign.py", "foreign\n", "foreign work")
    subprocess.run(["git", "checkout", "-q", "-"], cwd=worktree, check=True)
    assert git_head(worktree) == head
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=foreign)
    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not verified
    assert any("is not HEAD" in reason for reason in reasons)


# ------------------------------------------------------------- diff detectors
def test_weak_model_diff_artifacts_are_detected():
    line_numbers = "\n".join(
        [
            "diff --git a/parser.py b/parser.py",
            "--- a/parser.py",
            "+++ b/parser.py",
            "@@ -95,2 +95,2 @@",
            "+95: def parse(text):",
        ]
    )
    findings = detect_weak_model_artifacts(line_numbers)
    assert "read_tool_line_numbers_copied_into_code" in findings

    citations = "\n".join(["+++ b/docs.md", "+# source <co: 6:[0]>"])
    findings = detect_weak_model_artifacts(citations)
    assert "tool_citation_markup_left_in_diff" in findings

    half_block = "\n".join(["+++ b/docs.md", "+```python", "+print('cut off"])
    findings = detect_weak_model_artifacts(half_block)
    assert "half_copied_block_unbalanced_fence" in findings

    unbalanced = "\n".join(["+++ b/app.py", "+def broken(:"])
    findings = detect_weak_model_artifacts(unbalanced)
    assert "half_copied_block_unbalanced_brackets" in findings

    clean = "\n".join(["+++ b/app.py", "+def fixed():", "+    return 1"])
    assert detect_weak_model_artifacts(clean) == []


def test_a_report_that_only_ran_tests_claims_success():
    report = WorkerReport(test_counts={"pytest": 42}, checklist=[], files_changed=[])
    findings = detect_weak_model_artifacts("", report)
    assert "empty_report_claims_success_after_running_tests" in findings
    assert "no_files_changed_claims_complete" in findings

    # When the branch already has real committed changes vs base_sha, a follow-up
    # verification report with files_changed=[] must not be falsely rejected.
    clean_diff = "\n".join(["+++ b/app.py", "+def fixed():", "+    return 1"])
    assert detect_weak_model_artifacts(clean_diff, report) == []
    assert detect_weak_model_artifacts("", report, files={"app.py": ("x = 1\n", "x = 2\n")}) == []


def test_a_diff_with_line_numbers_blocks_completion(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def pastes_line_numbers(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        commit_file(worktree, "fix.py", "95: print('fixed')\n", "Curator: supervised fix")
        write_worker_report(job_dir(tmp_path, job_id), commit_sha=git_head(worktree))
        return FakeHandle(exit_after=1)

    behaviors.append(pastes_line_numbers)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    attempt = store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert attempt["error_class"] == "verification_failed"


# ------------------------------------------------------- commit a correct edit
def test_commit_a_correct_edit_commits_and_records_the_action(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job = supervisor.job(job_id) or {}

    # A tiny job churned between models while a correct edit sits in the tree.
    Path(worktree, "fix.py").write_text("print('fixed')\n", encoding="utf-8")
    result = supervisor.commit_a_correct_edit(job, review_note="worker bounced, edit is correct")

    assert result["committed"] is True
    assert result["commit"] == git_head(worktree)
    assert git_head(worktree) != job["base_sha"]
    actions = [event for event in store.events(job_id) if event["type"] == "supervisor_action"]
    assert actions and actions[-1]["payload"]["action"] == "commit_a_correct_edit"
    assert actions[-1]["payload"]["diff_sha"] == result["diff_sha"]
    assert "edit is correct" in actions[-1]["payload"]["rationale"]


def test_commit_a_correct_edit_refuses_weak_model_artifacts(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job = supervisor.job(job_id) or {}

    # A tracked file edited with a read-tool line number pasted into it.
    head_before = git_head(worktree)
    Path(worktree, "base.txt").write_text("95: print('fixed')\n", encoding="utf-8")
    result = supervisor.commit_a_correct_edit(job)

    assert result["committed"] is False
    assert "weak-model artifacts" in result["reason"]
    assert git_head(worktree) == head_before


# --------------------------------------------------------------- worktree gate
def test_a_second_writer_in_the_worktree_makes_the_job_wait(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = StubbornHarness(worktree=worktree)
    # A duplicate session from another run, active in the last 15 minutes,
    # whose interrupt fails: two writers cannot edit one worktree.
    harness.add_session("ses_duplicate", worktree, updated_epoch=clock.now - 60)
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "requeued" and result["retry_after_s"] > 0
    assert result["reason"] == "a writer is still active in the worktree after 300s wait"
    assert harness.interrupted == ["ses_duplicate"]
    assert supervisor.job(job_id)["state"] == "queued"
    assert store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job_id,)) is None
    # The next run looks again, and goes on once the other writer has ended.
    harness.sessions.clear()
    assert supervisor.run(job_id, selection(local_route_row(MODEL))).get("reason") != result["reason"]
    assert store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job_id,)) is not None


class TouchingHarness(FakeHarness):
    """OpenCode's behaviour: an interrupted session stays listed, just updated."""

    def __init__(self, *args, clock, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock = clock

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        self.interrupted.append(session_id)
        for session in self.sessions:
            if session["id"] == session_id:
                session["time"] = {"updated": int(self.clock.now * 1000)}
        return True


def test_a_session_the_preflight_stopped_does_not_block_the_job(store, worktree, tmp_path, monkeypatch):
    # A job run again after a restart: its earlier session is still in the
    # worktree. The pre-flight interrupts it, which marks it updated now; it is
    # stopped, so the job goes on instead of failing as a second writer.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = TouchingHarness(worktree=worktree, clock=clock)
    harness.add_session("ses_earlier_run", worktree, updated_epoch=clock.now - 60)
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert harness.interrupted[0] == "ses_earlier_run"
    assert result.get("reason") != "a writer is still active in the worktree"


def test_worktree_without_origin_remote_passes_preflight_and_starts(store, tmp_path, monkeypatch):
    # Bug 2: missing origin/merge-base must not kill the job. A worktree with a
    # resolvable HEAD but no origin remote should pass preflight and run checks
    # using the CURATOR_BASE_SHA fallback instead of failing immediately.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(supervisor_module, "run_checks_concurrently", lambda *a, **k: [])
    worktree_no_origin = tmp_path / "wt-no-origin"
    worktree_no_origin.mkdir()
    subprocess.run(["git", "init", "-q", str(worktree_no_origin)], check=True)
    subprocess.run(["git", "config", "user.email", "curator@example.invalid"], cwd=worktree_no_origin, check=True)
    subprocess.run(["git", "config", "user.name", "Curator Test"], cwd=worktree_no_origin, check=True)
    (worktree_no_origin / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=worktree_no_origin, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=worktree_no_origin, check=True)
    worktree_path = str(worktree_no_origin)

    clock = Clock()
    harness = FakeHarness(worktree=worktree_path)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)

    # Direct preflight: missing origin must not raise.
    supervisor._validate_worktree_preflight(worktree_path)

    # End-to-end: job should start (worker launched) and not fail preflight.
    job_id = create_job(supervisor, worktree_path, write_brief(tmp_path))
    report_dir = job_dir(tmp_path, job_id)
    behaviors.append(finishing_worker(worktree_path, report_dir))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert launcher.calls  # worker was launched, so preflight did not block start
    assert "worktree_preflight_failed" not in event_types(store, job_id)
    assert result["status"] == "awaiting_review"


def test_unresolvable_head_worktree_fails_preflight_clearly(store, tmp_path, monkeypatch):
    # Bug 2: only an unresolvable HEAD is fatal. A broken worktree whose HEAD
    # cannot be resolved must fail before any worker launches with a clear reason.
    monkeypatch.chdir(tmp_path)
    broken = tmp_path / "broken-wt"
    broken.mkdir()
    subprocess.run(["git", "init", "-q", str(broken)], check=True)
    subprocess.run(["git", "config", "user.email", "curator@example.invalid"], cwd=broken, check=True)
    subprocess.run(["git", "config", "user.name", "Curator Test"], cwd=broken, check=True)
    (broken / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=broken, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=broken, check=True)
    worktree_path = str(broken)

    clock = Clock()
    harness = FakeHarness(worktree=worktree_path)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree_path, write_brief(tmp_path))
    # Break the git link after job creation so base_sha is captured but HEAD is
    # no longer resolvable when the job runs.
    subprocess.run(["rm", "-rf", str(broken / ".git")], check=True)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    assert result["reason"] == (
        f"worktree {worktree_path} is not a real git worktree with resolvable HEAD: "
        "the job cannot start until the git link is restored"
    )
    events = store.events(job_id)
    failed = [event for event in events if event["type"] == "FAILED"]
    assert failed[-1]["payload"]["kind"] == "worktree_preflight_failed"
    assert launcher.calls == []


def test_the_jobs_own_session_is_recorded_on_the_attempt(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    def attempt(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        # The harness session this attempt owns, still finishing up.
        harness.add_session("ses_own", worktree)

        def on_poll(polls: int) -> int | None:
            if polls < 3:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    supervisor = make_supervisor(store, harness, attempt, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    attempts = store.fetchall("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert len(attempts) == 1
    assert attempts[0]["session_id"] == "ses_own"


# ------------------------------------------------------------ progress events
def test_commit_idle_and_heartbeat_lines_are_projected(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    def attempt(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls == 1:
                # Uncommitted work, then silence.
                path = Path(worktree, "wip.py")
                path.write_text("half an edit\n", encoding="utf-8")
                past = clock.now - 2000
                os.utime(path, (past, past))
            if polls == 3:
                commit_file(worktree, "wip.py", "done\n", "Curator: supervised fix")
                write_worker_report(job_dir(tmp_path, job_id), commit_sha=git_head(worktree),
                                    files_changed=["wip.py"])
            if polls < 4:
                return None
            return 0

        return ScriptedHandle(on_poll)

    supervisor = make_supervisor(store, harness, attempt, clock, idle_s=60, heartbeat_s=120)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    lines = supervisor.lines
    assert any(line.startswith("IDLE15m wt ") for line in lines)
    assert any(line.startswith("COMMIT wt: Curator: supervised fix") for line in lines)
    assert any(line.startswith("HEARTBEAT ") for line in lines)
    assert lines[-1] == f"DONE {job_id} on {MODEL}"
    # The compatibility lines are projections of persisted events, in order.
    types = event_types(store, job_id)
    assert types.index("IDLE15m") < types.index("COMMIT") < types.index("DONE")
    assert types.count("IDLE15m") == 1  # deduplicated for dashboards
    assert types.count("HEARTBEAT") >= 1
    beat = next(e for e in store.events(job_id) if e["type"] == "HEARTBEAT")
    assert beat["payload"]["last_activity_at"]  # the watchdog reads it


def test_a_failed_job_emits_the_failed_line(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    assert supervisor.lines[-1] == f"FAILED {job_id} every eligible route recorded a terminal outcome"


# ------------------------------------------------------------ leases and hash
def test_attempts_record_the_lease_fencing_token(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    def attempt(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    leases = LeaseManager(store, clock=clock)
    supervisor = make_supervisor(store, harness, attempt, clock, leases=leases)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    attempts = store.fetchall("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert len(attempts) == 1
    assert attempts[0]["fencing_token"]
    # The lease was released for the next job.
    assert store.fetchall("SELECT * FROM leases") == []


def test_the_job_records_the_immutable_package_hash(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    job = supervisor.job(job_id) or {}
    assert job["supervisor_hash"] == package_fingerprint()
    assert job["brief_sha"]


# ------------------------------------------------------------- watchdog units
def test_the_watchdog_measures_content_growth_not_time_updated(worktree):
    class Client:
        def __init__(self) -> None:
            self.size = 10

        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            self.size += 500
            return {"id": "m1", "parts": [{"type": "reasoning", "text": "r" * self.size}]}

    clock = Clock()
    watchdog = StallWatchdog(Client(), clock, stall_secs=300)
    decisions = []
    for _ in range(20):  # twenty simulated minutes of streaming
        clock.advance(60)
        decisions.append(watchdog.evaluate("ses_1", worktree))
    assert set(decisions) == {WatchDecision.PROGRESS}


def test_the_watchdog_checks_before_it_calls_a_stall(worktree):
    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            return {"id": "m1", "parts": [{"type": "text", "text": "static"}]}

    clock = Clock()
    watchdog = StallWatchdog(Client(), clock, stall_secs=300)
    first = watchdog.evaluate("ses_1", worktree)
    clock.advance(400)
    second = watchdog.evaluate("ses_1", worktree)
    clock.advance(400)
    third = watchdog.evaluate("ses_1", worktree)
    assert first is WatchDecision.PROGRESS
    assert second is WatchDecision.CHECK  # read the newest message first
    assert third is WatchDecision.STALL
    diagnosis = watchdog.diagnosis()
    assert diagnosis is not None
    assert diagnosis.quiet_s >= 300
    assert diagnosis.evidence["part_types"] == ["text"]


def _idle_waiting_client(job_age_s: float | None, clock: Clock) -> Any:
    """An OpenCode 2.x session whose worker ended its turn to wait for a
    background test run: the newest message never changes."""

    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            return {"id": "m_idle", "parts": []}

        def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
            if job_age_s is None:
                return []
            started_ms = (clock() - job_age_s) * 1000.0
            return [{"kind": "shell", "id": "job_1", "sessionID": session_id, "status": "running",
                     "time": {"started": started_ms}, "shellID": "sh_1", "command": "npx playwright test"}]

    return Client()


def test_a_worker_waiting_on_a_background_test_run_is_not_a_stall(worktree):
    clock = Clock()
    watchdog = StallWatchdog(_idle_waiting_client(600, clock), clock, stall_secs=300)
    watchdog.evaluate("ses_1", worktree)
    decisions = []
    for _ in range(4):
        clock.advance(400)
        decisions.append(watchdog.evaluate("ses_1", worktree))
    assert set(decisions) == {WatchDecision.EXEMPT_TOOL}
    assert watchdog.last_background_secs is not None


def test_a_background_job_over_the_ceiling_is_still_a_stall(worktree):
    clock = Clock()
    watchdog = StallWatchdog(_idle_waiting_client(TOOL_MAX_SECS + 600, clock), clock, stall_secs=300)
    watchdog.evaluate("ses_1", worktree)
    clock.advance(400)
    assert watchdog.evaluate("ses_1", worktree) is WatchDecision.CHECK
    clock.advance(400)
    assert watchdog.evaluate("ses_1", worktree) is WatchDecision.STALL
    diagnosis = watchdog.diagnosis()
    assert diagnosis is not None
    assert diagnosis.evidence["background_shell_secs"] >= TOOL_MAX_SECS


def test_an_idle_session_with_no_background_job_is_still_a_stall(worktree):
    clock = Clock()
    watchdog = StallWatchdog(_idle_waiting_client(None, clock), clock, stall_secs=300)
    watchdog.evaluate("ses_1", worktree)
    clock.advance(400)
    assert watchdog.evaluate("ses_1", worktree) is WatchDecision.CHECK
    clock.advance(400)
    assert watchdog.evaluate("ses_1", worktree) is WatchDecision.STALL


def test_the_client_reads_running_background_shells_and_survives_errors():
    from curator.harness import OpenCodeClient

    class Client(OpenCodeClient):
        def __init__(self, reply: Any) -> None:
            self.reply = reply
            self.paths: list[str] = []

        def api_get(self, path: str, *, cwd: str) -> Any:
            self.paths.append(path)
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply

    running = {"kind": "shell", "id": "job_1", "status": "running", "time": {"started": 1}}
    done = {"kind": "shell", "id": "job_2", "status": "completed", "time": {"started": 1}}
    client = Client({"data": [running, done]})
    assert client.running_background_shells("ses_1", cwd="/tmp") == [running]
    assert "sessionID=ses_1" in client.paths[0] and "status=running" in client.paths[0]
    assert Client(RuntimeError("404")).running_background_shells("ses_1", cwd="/tmp") == []
    assert Client("not json").running_background_shells("ses_1", cwd="/tmp") == []


# ------------------------------------------------------------ throttle rotation
def throttled_worker(harness: FakeHarness, worktree: str, session_id: str, message: str) -> Callable[..., Any]:
    """An attempt that does some work in a session, then its provider throttles it."""

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        harness.add_session(session_id, worktree)
        harness.set_message(session_id, [FakeHarness.text_part("working")])
        state.log_path = str(Path(worktree).parent / f"{state.attempt_id}.log")
        Path(state.log_path).write_text(f"> build\nError: {message}\n", encoding="utf-8")
        return FakeHandle(exit_after=2, exit_code=1)

    return behavior


def test_a_throttled_route_hands_its_session_to_the_next_group(store, worktree, harness, tmp_path, monkeypatch):
    from curator.router import THROTTLE_COOLDOWN_S
    from tests.curator_fakes import route_row

    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    # ORCA_DS fails with capacity_limited, ORCA_GLM (different model) succeeds
    behaviors.append(throttled_worker(harness, worktree, "ses_orca",
                                      "Free model capacity is limited right now. Retry shortly"))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    orca_ds = route_row("orcarouter/deepseek/deepseek-v4-flash-free")
    orca_glm = route_row("orcarouter/z-ai/glm-5.3-flash-free")
    nemotron = route_row("openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=r) for r in (orca_ds, orca_glm, nemotron)])

    result = supervisor.run(job_id, plan)

    assert result["status"] == "awaiting_review"
    calls = launcher.calls
    # capacity_limited only affects the specific route (ORCA_DS), so ORCA_GLM is tried next.
    assert [call["entry"].native_id for call in calls] == [orca_ds["native_id"], orca_glm["native_id"]]
    # The second model continues the throttled session instead of starting over.
    assert calls[0]["state"].continue_session_id == ""
    assert calls[1]["state"].continue_session_id == "ses_orca"
    assert calls[1]["resume"] is False
    assert "Continue carrying out" in calls[1]["prompt"]
    assert "throttled" in calls[1]["prompt"]
    rotate = next(e for e in store.events(job_id) if e["type"] == "THROTTLE_ROTATE")
    assert rotate["payload"]["classification"] == "capacity_limited"
    assert rotate["payload"]["session_id"] == "ses_orca"
    assert rotate["payload"]["next_native_id"] == orca_glm["native_id"]
    assert "THROTTLE_COOLDOWN" not in event_types(store, job_id)
    assert THROTTLE_COOLDOWN_S > 0


@pytest.mark.parametrize("why", ["not installed", "not signed in"])
def test_an_unavailable_harness_hands_the_job_to_another_harness(store, worktree, harness, tmp_path,
                                                                monkeypatch, why):
    """A launcher that refuses (CLI missing or signed out) must not crash the job."""
    from tests.curator_fakes import route_row

    monkeypatch.chdir(tmp_path)
    clock = Clock()
    calls: list[Any] = []
    behaviors: list[Any] = []
    refused_lease: list[Any] = []

    def held_slots() -> list[Any]:
        return store.fetchall(
            "SELECT resource_id, owner_id, fencing_token FROM leases"
            " WHERE resource_id LIKE ?",
            ("slot:account:opencode:%",),
        )

    def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        index = len(calls)
        calls.append({"entry": entry, "prompt": prompt, "resume": resume, "state": state})
        if index == 0:
            assert entry.lease is not None
            refused_lease.append(entry.lease)
            raise RuntimeError(why)
        # The refused attempt's slot must be free by the time the next harness
        # launches: this group's capacity is one, so a leaked lease would have
        # stopped the second route from being acquired at all and we would not
        # be here. Exactly one row (this attempt's) is the observable proof.
        rows = held_slots()
        assert len(rows) == 1, f"refused route still holds a lease: {rows}"
        assert entry.lease is not None and rows[0]["resource_id"] == entry.lease.resource_id
        # The refused route's lease row is absent from held_slots(): the held
        # slot belongs to this fallback attempt, not the refused one (same
        # resource_id may be reused at capacity 1, so check the lease identity).
        assert refused_lease
        refused = refused_lease[0]
        refused_row_present = any(
            row["resource_id"] == refused.resource_id and row["fencing_token"] == refused.fencing_token
            for row in rows
        )
        assert not refused_row_present, f"refused route lease still held: {rows}"
        assert rows[0]["fencing_token"] != refused.fencing_token
        return behaviors[0](entry, prompt, resume, state)

    # Capacity one on the shared opencode account group: the refused route and
    # the fallback route compete for the same slot, so a stranded lease from the
    # refusal shows up as a skipped route rather than a hand-off.
    leases = LeaseManager(store, clock=clock)
    leases.set_capacity("account:opencode", 1)
    supervisor = make_supervisor(store, harness, launcher, clock, leases=leases)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    first = route_row("opencode/deepseek-v4.1-flash-free")
    second = route_row("opencode/mimo-v2.6-flash-free")
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=r) for r in (first, second)])

    result = supervisor.run(job_id, plan)

    # The job survived the refusal and finished on the next harness.
    assert result["status"] == "awaiting_review"
    assert [c["entry"].native_id for c in calls] == [first["native_id"], second["native_id"]]
    unavailable = next(e for e in store.events(job_id) if e["type"] == "HARNESS_UNAVAILABLE")
    assert unavailable["payload"]["why"] == why
    assert unavailable["payload"]["native_id"] == first["native_id"]
    # No row is left behind for the refused route and the slot is acquirable
    # by a different owner, so the lease was actually handed back.
    assert held_slots() == [], f"a lease row survived the job: {held_slots()}"
    other = leases.acquire("account:opencode", "job_other_owner")
    assert other is not None, "another owner could not acquire the refused route's slot group"
    leases.release(other)
    # The job did not end as an error because one harness was unavailable.
    assert result["status"] != "failed"


def test_a_used_up_model_does_not_speak_for_its_neighbours(store, worktree, harness, tmp_path, monkeypatch):
    from tests.curator_fakes import route_row

    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(throttled_worker(harness, worktree, "ses_zen", "Free usage limit reached."))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    zen_ds = route_row("opencode/deepseek-v4.1-flash-free")
    zen_mimo = route_row("opencode/mimo-v2.6-flash-free")
    nemotron = route_row("openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=r) for r in (zen_ds, zen_mimo, nemotron)])

    result = supervisor.run(job_id, plan)

    assert result["status"] == "awaiting_review"
    assert [c["entry"].native_id for c in launcher.calls] == [zen_ds["native_id"], zen_mimo["native_id"]]
    assert launcher.calls[1]["state"].continue_session_id == "ses_zen"
    rotate = next(e for e in store.events(job_id) if e["type"] == "THROTTLE_ROTATE")
    assert rotate["payload"]["skipped"] == []


def test_the_harness_launcher_continues_a_carried_session(tmp_path):
    from curator.__main__ import make_harness_launcher

    harness = FakeHarness(worktree=str(tmp_path))
    launcher = make_harness_launcher(harness, worktree=str(tmp_path), log_dir=str(tmp_path / "logs"))
    entry = SimpleNamespace(native_id="openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    state = SimpleNamespace(attempt_id="att_1", log_path=None, session_id="", continue_session_id="ses_orca")
    launcher(entry, "continue", False, state)
    assert harness.runs[-1] == {"model": entry.native_id, "session_id": "ses_orca"}
    assert state.session_id == "ses_orca"

    fresh = SimpleNamespace(attempt_id="att_2", log_path=None, session_id="", continue_session_id="")
    launcher(entry, "start", False, fresh)
    assert harness.runs[-1]["session_id"] is None
    assert fresh.session_id == ""


def test_opencode_run_passes_the_session_and_the_whole_prompt(tmp_path):
    """A real child that starts slowly still reads every byte, and run() does not wait for it."""
    from curator.harness import OpenCodeClient

    fake = tmp_path / "opencode"
    fake.write_text(
        "#!/bin/sh\nsleep 0.5\ncat > prompt.txt\nprintf '%s\\n' \"$@\" > argv.txt\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    prompt = "read this\n" * 30_000  # far beyond one pipe buffer
    client = OpenCodeClient(binary=str(fake))
    log = tmp_path / "run.log"

    started = time.monotonic()
    handle = client.run("m/x", prompt, cwd=str(tmp_path), log_path=str(log), session_id="ses_1")
    assert time.monotonic() - started < 0.4
    assert handle.proc.wait(timeout=20) == 0
    assert (tmp_path / "prompt.txt").read_text(encoding="utf-8") == prompt
    assert (tmp_path / "argv.txt").read_text().split() == ["run", "--auto", "-m", "m/x", "-s", "ses_1"]

    handle = client.run("m/x", "go", cwd=str(tmp_path), log_path=str(log))
    assert handle.proc.wait(timeout=20) == 0
    assert (tmp_path / "prompt.txt").read_text(encoding="utf-8") == "go"
    assert (tmp_path / "argv.txt").read_text().split() == ["run", "--auto", "-m", "m/x"]


# ------------------------------------------------- rejected finishes, silence
def test_a_rewrite_that_moves_brackets_between_lines_is_not_half_copied():
    # A call split over lines: neither side balances alone, the file does.
    moved = "\n".join([
        "--- a/app.tsx",
        "+++ b/app.tsx",
        "-  return render(<Panel a={1} b={2} />);",
        "+  return render(",
        "+    <Panel a={1} b={2} />",
        "+  );",
        "-const x = [1,",
        "-  2];",
        "+const x = [",
        "+  1,",
        "+  2,",
        "+];",
    ])
    assert detect_weak_model_artifacts(moved) == []
    # Removing a closing bracket and not adding it back is still caught.
    cut = "\n".join(["--- a/app.py", "+++ b/app.py", "-print(f(x))", "+print(f(x)"])
    assert "half_copied_block_unbalanced_brackets" in detect_weak_model_artifacts(cut)


def test_a_route_that_never_answers_falls_through_without_restarts(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.extend([stalling_worker(harness, worktree, [], "ses_silent", clock=clock)] * 3)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert types.count("STALLED") == 1
    assert types.count("SILENT_ROUTE") == 1
    assert "RESTARTED" not in types
    assert result["fallthroughs"][0]["classification"] == "stalled_exhausted"


def test_a_rejected_finish_is_sent_back_with_its_reasons_in_the_same_session(
    store, worktree, harness, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=git_head(worktree))
    report_dir = job_dir(tmp_path, job_id)

    def sloppy(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        harness.add_session("ses_work", worktree)

        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(report_dir, commit_sha=sha, ended_because="All brief items are done and tested.")
            return 0

        return ScriptedHandle(on_poll)

    def fixes_the_report(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            write_worker_report(report_dir, commit_sha=git_head(worktree), ended_because="complete")
            return 0

        return ScriptedHandle(on_poll)

    behaviors.extend([sloppy, fixes_the_report])

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    assert event_types(store, job_id).count("VERIFY_FIXUP") == 1
    calls = launcher.calls
    assert len(calls) == 2
    # The model that did the work is told why, in its own session.
    assert calls[1]["state"].continue_session_id == "ses_work"
    assert "worker ended because of all brief items are done and tested." in calls[1]["prompt"]
    assert 'ended_because is exactly "complete"' in calls[1]["prompt"]


def test_the_next_route_starts_from_the_committed_work_and_the_reasons(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "10")
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=git_head(worktree))
    report_dir = job_dir(tmp_path, job_id)

    def never_fixes(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        harness.add_session(f"ses_{len(launcher.calls)}", worktree)

        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            if not (Path(worktree) / "fix.py").exists():
                commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(report_dir, commit_sha=git_head(worktree), ended_because="done, I think")
            return 0

        return ScriptedHandle(on_poll)

    behaviors.extend([never_fixes] * 3)
    second = local_route_row("other-model")
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=local_route_row(MODEL)), SimpleNamespace(route=second)])

    supervisor.run(job_id, plan)

    calls = launcher.calls
    # Two fix-up turns on the first route, then the second goes on in the same session.
    assert [call["entry"].native_id for call in calls[:3]] == [MODEL] * 3
    assert calls[3]["entry"].native_id == "other-model"
    assert "worker ended because of done, i think" in calls[3]["prompt"]
    assert calls[3]["state"].continue_session_id == calls[2]["state"].session_id != ""


def test_a_route_silent_on_a_recent_job_is_tried_last(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    earlier = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.emit(earlier, "SILENT_ROUTE", {"native_id": MODEL, "session_id": "ses_old"})
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=local_route_row(MODEL)),
                                   SimpleNamespace(route=local_route_row("other-model"))])

    result = supervisor.run(job_id, plan)

    assert result["status"] == "awaiting_review"
    assert launcher.calls[0]["entry"].native_id == "other-model"
    demoted = next(e for e in store.events(job_id) if e["type"] == "ROUTES_DEMOTED")
    assert demoted["payload"]["native_ids"] == [MODEL]



def test_a_requested_route_stays_first_even_if_it_went_silent(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    earlier = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.emit(earlier, "SILENT_ROUTE", {"native_id": MODEL, "session_id": "ses_old"})
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))
    plan = SimpleNamespace(
        ranked=[SimpleNamespace(route=local_route_row(MODEL)), SimpleNamespace(route=local_route_row("other-model"))],
        constraints=SimpleNamespace(requested_native_id=MODEL),
    )

    assert supervisor.run(job_id, plan)["status"] == "awaiting_review"
    assert launcher.calls[0]["entry"].native_id == MODEL
    assert "ROUTES_DEMOTED" not in event_types(store, job_id)

def test_a_route_that_finished_a_job_after_going_silent_is_not_demoted(store, worktree, harness, tmp_path,
                                                                      monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    earlier = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.emit(earlier, "SILENT_ROUTE", {"native_id": MODEL, "session_id": "ses_old"})
    later = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.emit(later, "DONE", {"job_id": later, "native_id": MODEL})
    assert supervisor._recently_silent() == set()
    # Silent again after that finish: demoted again.
    supervisor.emit(later, "SILENT_ROUTE", {"native_id": MODEL, "session_id": "ses_new"})
    assert supervisor._recently_silent() == {MODEL}
    # Another model finishing clears nothing.
    supervisor.emit(later, "DONE", {"job_id": later, "native_id": "other-model"})
    assert supervisor._recently_silent() == {MODEL}


def test_a_route_that_completed_a_step_or_ok_attempt_clears_recent_silence(
    store, worktree, harness, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    # A STEP_ADVANCED event for the same model clears a prior SILENT_ROUTE.
    supervisor.emit(job_id, "SILENT_ROUTE", {"native_id": MODEL, "session_id": "ses_1"})
    assert supervisor._recently_silent() == {MODEL}
    supervisor.emit(job_id, "STEP_ADVANCED", {"job_id": job_id, "native_id": MODEL, "new_step": 2})
    assert supervisor._recently_silent() == set()

    # An older SILENT_ROUTE is also cleared by a newer verified ok attempt
    # (covering historical steps emitted without native_id).
    other = "other-model"
    silent_ts = datetime.fromtimestamp(time.time() - 120, UTC).isoformat()
    ok_ts = datetime.fromtimestamp(time.time() - 60, UTC).isoformat()
    later_silent_ts = datetime.fromtimestamp(time.time() - 10, UTC).isoformat()

    supervisor.emit(job_id, "SILENT_ROUTE", {"native_id": other, "session_id": "ses_2"})
    store.execute(
        "UPDATE job_events SET created_at=? WHERE rowid=(SELECT MAX(rowid) FROM job_events)",
        (silent_ts,),
    )
    assert supervisor._recently_silent() == {other}

    route_id = f"route-{other}"
    store.execute(
        "INSERT OR IGNORE INTO providers (id, adapter, created_at) VALUES ('prov', 'openai', ?)",
        (silent_ts,),
    )
    store.execute(
        "INSERT OR IGNORE INTO models (id, created_at) VALUES (?, ?)",
        (other, silent_ts),
    )
    store.execute(
        "INSERT OR IGNORE INTO routes (id, provider_id, model_id, native_id, enabled, first_seen_at, last_seen_at) "
        "VALUES (?, 'prov', ?, ?, 1, ?, ?)",
        (route_id, other, other, silent_ts, silent_ts),
    )
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, exit_code, error_class, result_class) "
        "VALUES (?, ?, ?, 1, ?, ?, 0, 'ok', 'finished')",
        ("att-ok-1", job_id, route_id, silent_ts, ok_ts),
    )
    assert supervisor._recently_silent() == set()

    # Going silent again after that ok attempt re-demotes the model.
    supervisor.emit(job_id, "SILENT_ROUTE", {"native_id": other, "session_id": "ses_3"})
    store.execute(
        "UPDATE job_events SET created_at=? WHERE rowid=(SELECT MAX(rowid) FROM job_events)",
        (later_silent_ts,),
    )
    assert supervisor._recently_silent() == {other}


def test_a_model_that_lately_made_jobs_wait_is_tried_after_the_quick_ones(store, worktree, harness, tmp_path,
                                                                           monkeypatch):
    monkeypatch.chdir(tmp_path)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, Clock())
    earlier = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.emit(earlier, "SLOW_ROUTE", {"native_id": MODEL, "usual_wait_s": 60.6})
    # Finishing the job does not make it quick.
    supervisor.emit(earlier, "DONE", {"job_id": earlier, "native_id": MODEL})
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=local_route_row(MODEL)),
                                   SimpleNamespace(route=local_route_row("other-model"))])

    assert supervisor.run(job_id, plan)["status"] == "awaiting_review"
    assert launcher.calls[0]["entry"].native_id == "other-model"


def test_one_slow_hour_long_ago_is_forgotten_but_two_in_a_day_are_not(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.emit(job_id, "SLOW_ROUTE", {"native_id": MODEL})
    assert supervisor._recently_slow() == {MODEL}
    hours_ago = datetime.fromtimestamp(time.time() - 5 * 3600, UTC).isoformat()
    store.execute("UPDATE job_events SET created_at=? WHERE type='SLOW_ROUTE'", (hours_ago,))
    assert supervisor._recently_slow() == set()
    supervisor.emit(job_id, "SLOW_ROUTE", {"native_id": MODEL, "again": True})
    store.execute("UPDATE job_events SET created_at=? WHERE type='SLOW_ROUTE'", (hours_ago,))
    assert supervisor._recently_slow() == {MODEL}


# ------------------------------------------------------------ loop detection
from curator.harness import detect_tool_loop  # noqa: E402


def bash_part(command: str, output: str, start_s: float) -> dict[str, Any]:
    return {"type": "tool", "tool": "bash",
            "state": {"status": "completed", "input": {"command": command}, "output": output,
                      "time": {"start": int(start_s * 1000), "end": int(start_s * 1000) + 500}}}


def test_the_same_command_with_the_same_result_three_times_is_a_loop():
    npm = "npm ci --no-audit 2>&1 | tail -6"
    messages = [{"parts": [bash_part(npm, "npm ERR! network timeout", 100 + i)]} for i in range(3)]
    assert detect_tool_loop(messages) == (f"shell: {npm}", 3)
    # Tests run again after edits give a different result: not a loop.
    runs = [{"parts": [bash_part("pytest -q", f"{i} failed", 100 + i)]} for i in range(5)]
    assert detect_tool_loop(runs) is None
    # Checking git or where it is, however often, is not a loop.
    status = [{"parts": [bash_part("git status --short", "", 100 + i)]} for i in range(6)]
    assert detect_tool_loop(status) is None
    # Calls before the attempt started do not count.
    assert detect_tool_loop(messages, since=101.5) is None
    # OpenCode 2.x: tool "shell", the result as content parts, the time on the part.
    v2 = [{"content": [{"type": "tool", "name": "shell", "time": {"created": (200 + i) * 1000},
                        "state": {"status": "completed", "input": {"command": npm},
                                  "content": [{"type": "text", "text": "npm ERR! EACCES"}]}}]}
          for i in range(3)]
    assert detect_tool_loop(v2, since=150) == (f"shell: {npm}", 3)


class LoopingHarness(FakeHarness):
    """A harness whose session keeps repeating one command while ``looping`` is set."""

    def __init__(self, worktree: str, clock: Clock) -> None:
        super().__init__(worktree=worktree)
        self.clock = clock
        self.looping = True

    def recent_messages(self, session_id: str, *, cwd: str, limit: int = 40) -> list[dict[str, Any]]:
        if not self.looping:
            return []
        start = self.clock() - 30
        return [{"parts": [bash_part("npm ci", "npm ERR! EACCES", start + i)]} for i in range(4)]


def looping_worker(harness: LoopingHarness, worktree: str) -> Callable[..., FakeHandle]:
    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        session_id = state.continue_session_id or "ses_loop"
        harness.add_session(session_id, worktree)
        harness.grow_message(session_id, [FakeHarness.text_part(f"working {len(prompt)}")])
        return FakeHandle(exit_after=None)

    return behavior


def test_a_looping_worker_is_told_what_it_repeats_in_its_own_session(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = LoopingHarness(worktree, clock)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def stops_looping(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.looping = False
        return finish(entry, prompt, resume, state)

    behaviors.extend([looping_worker(harness, worktree), stops_looping])

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert types.count("LOOP_DETECTED") == 1
    assert types.count("LOOP_STEERED") == 1
    assert "STALLED" not in types
    assert harness.interrupted == ["ses_loop"]
    second = launcher.calls[1]
    assert second["state"].continue_session_id == "ses_loop"
    assert "shell: npm ci" in second["prompt"]
    assert "Do not run it again" in second["prompt"]


def test_a_worker_doing_the_same_thing_after_a_warning_gives_way_to_the_next_model(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = LoopingHarness(worktree, clock)
    behaviors: list[Any] = [looping_worker(harness, worktree)] * 3
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert types.count("LOOP_DETECTED") == 2
    assert types.count("LOOP_STEERED") == 1
    assert result["fallthroughs"][0]["classification"] == "looping"
    classes = [row["error_class"] for row in store.fetchall("SELECT error_class FROM attempts WHERE job_id=?", (job_id,))]
    assert classes and set(classes) == {"looping"}


def test_a_looping_session_is_not_carried_to_the_next_route(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = LoopingHarness(worktree, clock)
    launcher = scripted_launcher([])
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def stops_looping(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.looping = False
        return finish(entry, prompt, resume, state)

    launcher.calls.clear()
    behaviors = [looping_worker(harness, worktree), looping_worker(harness, worktree), stops_looping]
    # The two routes give the supervisor somewhere to hand the job after the
    # repeated loop is stopped; the next model must start fresh, not inherit
    # the looping session and repeat it all over again.
    plan = SimpleNamespace(ranked=[
        SimpleNamespace(route=local_route_row(MODEL)),
        SimpleNamespace(route=local_route_row("other-qwen")),
    ])
    calls = iter(behaviors)
    carried: list[str] = []

    def next_behavior(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        carried.append(state.continue_session_id)
        return next(calls)(entry, prompt, resume, state)

    supervisor._job_launchers[job_id] = next_behavior
    result = supervisor.run(job_id, plan)

    assert result["status"] == "awaiting_review"
    # First attempt starts fresh, the steering retry stays in the same session,
    # and the next route after the repeated loop starts a fresh session.
    assert carried == ["", "ses_loop", ""]
    assert types_count(store, job_id, "LOOP_STEERED") == 1
    assert types_count(store, job_id, "SESSION_NEW") >= 1


class CompactingLoopHarness(LoopingHarness):
    """A looping harness that can hand a compacted copy to the next model."""

    def __init__(self, worktree: str, clock: Clock) -> None:
        super().__init__(worktree, clock)
        self.compactions: list[tuple[str, str]] = []
        self.copy = "ses_compact"

    def session_tokens(self, session_id: str, *, cwd: str) -> int:
        return 1000

    def compacted_copy(self, session_id: str, model: str, *, cwd: str) -> str:
        self.compactions.append((session_id, model))
        self.add_session(self.copy, cwd)
        return self.copy


def test_a_looping_terminal_compacts_and_hands_a_copy_to_another_model(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = CompactingLoopHarness(worktree, clock)
    launcher = scripted_launcher([])
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def stops_looping(entry, prompt, resume, state):
        harness.looping = False
        return finish(entry, prompt, resume, state)

    launcher.calls.clear()
    behaviors = [looping_worker(harness, worktree), looping_worker(harness, worktree), stops_looping]
    plan = SimpleNamespace(ranked=[
        SimpleNamespace(route=local_route_row(MODEL)),
        SimpleNamespace(route=local_route_row("other-qwen")),
    ])
    calls = iter(behaviors)
    carried: list[str] = []
    native_ids: list[str] = []

    def next_behavior(entry, prompt, resume, state):
        carried.append(state.continue_session_id)
        native_ids.append(entry.native_id)
        return next(calls)(entry, prompt, resume, state)

    supervisor._job_launchers[job_id] = next_behavior
    result = supervisor.run(job_id, plan)

    assert result["status"] == "awaiting_review"
    assert carried == ["", "ses_loop", "ses_compact"]
    assert len(harness.compactions) == 1
    assert harness.compactions[0][0] == "ses_loop"
    assert native_ids[2] != native_ids[0]
    assert types_count(store, job_id, "SESSION_COMPACTED") == 1
    assert types_count(store, job_id, "SESSION_CARRIED") >= 1


def types_count(store: Store, job_id: str, name: str) -> int:
    return sum(1 for event in store.events(job_id) if event["type"] == name)


def test_a_second_warning_is_only_for_another_repeated_step(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    class NewLoopEachTime(LoopingHarness):
        def recent_messages(self, session_id: str, *, cwd: str, limit: int = 40) -> list[dict[str, Any]]:
            command = f"npm run build:{len(self.interrupted)}"
            start = self.clock() - 30
            return [{"parts": [bash_part(command, "failed", start + i)]} for i in range(4)]

    harness = NewLoopEachTime(worktree, clock)
    supervisor = make_supervisor(store, harness, scripted_launcher([looping_worker(harness, worktree)] * 3), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    supervisor.run(job_id, selection(local_route_row(MODEL)))
    assert event_types(store, job_id).count("LOOP_STEERED") == 2


def test_finished_work_is_not_sent_back_because_a_log_speaks_of_compression(
    store, worktree, harness, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job = {**(supervisor.job(job_id) or {}), "base_sha": GitRepo(worktree, subprocess_runner).head()}
    talk = "tests/test_images.py: checks that compression failed is reported"
    # Nothing committed yet: the same words still count.
    _, reasons = supervisor.verify_completion(job, None, talk)
    assert any("context limit" in reason for reason in reasons)
    sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
    report = WorkerReport.load(write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha))
    _, reasons = supervisor.verify_completion(job, report, talk)
    assert not any("context limit" in reason for reason in reasons)


# ------------------------------------------------------------ no-progress nudge
class ReadingHarness(FakeHarness):
    """A session that keeps streaming (so never stalls) but changes no file."""

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        self.next_message_id += 1
        return {"id": f"msg_{self.next_message_id}", "parts": [self.text_part("reading " * self.next_message_id)]}


def reading_worker(harness: FakeHarness, worktree: str) -> Callable[..., FakeHandle]:
    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        harness.add_session(state.continue_session_id or "ses_read", worktree)
        return FakeHandle(exit_after=None)

    return behavior


def test_a_worker_reading_without_writing_is_told_to_write_in_its_own_session(store, worktree, tmp_path,
                                                                              monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = ReadingHarness(worktree=worktree)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock, no_progress_s=600)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.extend([reading_worker(harness, worktree), finishing_worker(worktree, job_dir(tmp_path, job_id))])

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert types.count("NO_PROGRESS") == 1
    assert types.count("NUDGED") == 1
    assert "STALLED" not in types
    second = launcher.calls[1]
    assert second["state"].continue_session_id == "ses_read"
    assert "Stop exploring" in second["prompt"]


def test_a_running_test_suite_is_not_a_lack_of_progress(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = FakeHarness(worktree=worktree)
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock, no_progress_s=600)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def testing(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_test", worktree)
        harness.set_message("ses_test", [{"type": "tool", "tool": "bash", "state": {
            "status": "running", "input": {"command": "pytest -q"}, "time": {"start": int(clock() * 1000)}}}])
        inner = finish(entry, prompt, resume, state)
        inner_poll = inner.poll
        polls = {"n": 0}

        def poll() -> int | None:
            polls["n"] += 1
            return None if polls["n"] < 15 else inner_poll()

        inner.poll = poll
        return inner

    behaviors.append(testing)
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    assert "NO_PROGRESS" not in event_types(store, job_id)


def test_an_attempt_watches_its_own_session_not_the_one_just_interrupted(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = FakeHarness(worktree=worktree)
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def new_session(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        # The previous attempt's session stays listed (OpenCode keeps an
        # interrupted session), created long ago but with its update time
        # bumped by the interrupt that ended it, so it looks newest.
        harness.sessions.append({"id": "ses_old", "location": {"directory": worktree},
                                 "time": {"created": int((clock() - 900) * 1000),
                                          "updated": int((clock() + 30) * 1000)}})
        harness.sessions.append({"id": "ses_new", "location": {"directory": worktree},
                                 "time": {"created": int(clock() * 1000), "updated": int(clock() * 1000)}})
        return finish(entry, prompt, resume, state)

    behaviors.append(new_session)
    supervisor.run(job_id, selection(local_route_row(MODEL)))

    first = store.fetchone("SELECT session_id FROM attempts WHERE job_id=? ORDER BY started_at LIMIT 1", (job_id,))
    assert first["session_id"] == "ses_new"


def _thinking_client(clock: Clock, streaming: dict[str, bool]) -> Any:
    """A long reasoning step: OpenCode stores the part empty until the step
    ends, while the event stream carries every delta (Dec 2026)."""

    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            return {"id": "m_think", "parts": [{"type": "reasoning", "text": ""}]}

        def last_activity(self, session_id: str) -> float | None:
            return clock() if streaming["on"] else None

    return Client()


def test_a_model_still_streaming_reasoning_is_not_a_stall(worktree):
    clock = Clock()
    streaming = {"on": True}
    watchdog = StallWatchdog(_thinking_client(clock, streaming), clock, stall_secs=300)
    watchdog.evaluate("ses_1", worktree)
    decisions = []
    for _ in range(10):
        clock.advance(120)
        decisions.append(watchdog.evaluate("ses_1", worktree))
    assert set(decisions) == {WatchDecision.PROGRESS}
    assert watchdog.saw_output

    # When the deltas stop, the usual check then stall follows.
    streaming["on"] = False
    clock.advance(400)
    assert watchdog.evaluate("ses_1", worktree) is WatchDecision.CHECK
    clock.advance(400)
    assert watchdog.evaluate("ses_1", worktree) is WatchDecision.STALL


def test_event_activity_counts_output_events_only():
    from curator.harness import EventActivity, event_activity

    assert event_activity({"type": "session.reasoning.delta", "data": {"sessionID": "ses_a"}}) == "ses_a"
    assert event_activity({"type": "session.tool.success", "data": {"sessionID": "ses_a"}}) == "ses_a"
    # A step starting is not output: a provider that never streams starts steps too.
    assert event_activity({"type": "session.step.started", "data": {"sessionID": "ses_a"}}) is None
    assert event_activity({"type": "shell.created", "data": {"sessionID": "ses_a"}}) is None

    clock = Clock()
    events = EventActivity("opencode", clock)
    events.feed_line('data: {"type":"session.reasoning.delta","data":{"sessionID":"ses_b","delta":"x"}}')
    events.feed_line(": heartbeat")
    events.feed_line("data: not json")
    assert events._seen == {"ses_b": clock()}


class PlanningHarness(ReadingHarness):
    """A worker in one long planning step: the stored message never changes
    (OpenCode keeps the reasoning part empty until the step ends) while the
    event stream shows it streaming."""

    def __init__(self, clock: Clock, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.clock = clock

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        return {"id": "msg_plan", "parts": [{"type": "reasoning", "text": ""}]}

    def last_activity(self, session_id: str) -> float | None:
        return self.clock()


def _planning_run(store: Any, worktree: str, tmp_path: Any, polls: int) -> list[str]:
    clock = Clock()
    harness = PlanningHarness(clock, worktree=worktree)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    # Use first_edit_grace_s=600 (10 min) to match old no_progress_s behavior for tests.
    supervisor = make_supervisor(store, harness, launcher, clock, first_edit_grace_s=600)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def planning(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_plan", worktree)
        inner = finish(entry, prompt, resume, state)
        inner_poll = inner.poll
        count = {"n": 0}

        def poll() -> int | None:
            count["n"] += 1
            return None if count["n"] < polls else inner_poll()

        inner.poll = poll
        return inner

    behaviors.extend([planning, finish])
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))
    assert result["status"] == "awaiting_review"
    return event_types(store, job_id)


def test_a_worker_still_streaming_its_plan_is_not_nudged(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    types = _planning_run(store, worktree, tmp_path, polls=25)  # 25 minutes, past no_progress_s
    assert "NO_PROGRESS" not in types
    assert "STALLED" not in types


def test_a_worker_streaming_past_the_grace_is_nudged(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("curator.supervisor.NUDGE_STREAMING_GRACE_S", 5 * 60)
    types = _planning_run(store, worktree, tmp_path, polls=25)
    assert types.count("NO_PROGRESS") == 1


def test_a_job_resumed_after_a_restart_continues_its_own_session(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = FakeHarness(worktree=worktree)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    # The run a restart cut off: one attempt whose session is still in the worktree.
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at) VALUES (?,?,?,?,?)",
        ("att_before", job_id, 1, "ses_before", "2026-12-14T15:00:00+00:00"),
    )
    harness.add_session("ses_before", worktree)
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    first = launcher.calls[0]
    assert first["state"].continue_session_id == "ses_before"
    assert "the curator restarted" in first["prompt"]


def test_a_resumed_job_whose_session_is_gone_starts_fresh(store, worktree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = FakeHarness(worktree=worktree)
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at) VALUES (?,?,?,?,?)",
        ("att_before", job_id, 1, "ses_deleted", "2026-12-14T15:00:00+00:00"),
    )
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert launcher.calls[0]["state"].continue_session_id == ""


# ------------------------------------------------------------------ cancel
def test_cancelling_a_running_job_stops_its_attempt(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    handles: list[ScriptedHandle] = []

    def long_worker(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        harness.add_session("ses_long", worktree)
        harness.set_message("ses_long", [FakeHarness.reasoning_part("planning")])

        def on_poll(polls: int) -> int | None:
            harness.grow_message("ses_long", [FakeHarness.reasoning_part("planning" * (polls + 1))])
            if polls == 3:
                assert supervisor.cancel(job_id) == "cancelling"
            return None

        handles.append(ScriptedHandle(on_poll))
        return handles[-1]

    behaviors.append(long_worker)
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "cancelled"
    assert supervisor.job(job_id)["state"] == "cancelled"
    assert harness.interrupted == ["ses_long"]
    assert handles[0].terminated
    assert len(launcher.calls) == 1
    types = event_types(store, job_id)
    assert "CANCEL_REQUESTED" in types and types[-1] == "CANCELLED"


def test_a_job_cancelled_in_the_queue_never_launches(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launcher = scripted_launcher([])
    supervisor = make_supervisor(store, harness, launcher, Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    assert supervisor.cancel(job_id) == "cancelled"
    assert supervisor.run(job_id, selection(local_route_row(MODEL)))["status"] == "cancelled"
    assert launcher.calls == []
    assert supervisor.job(job_id)["state"] == "cancelled"


def test_cancel_leaves_a_finished_job_alone(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    # awaiting_review with no lock CAN be cancelled (new behavior)
    assert supervisor.cancel(job_id) == "cancelled"
    assert "CANCELLED" in event_types(store, job_id)


def test_cancel_blocks_awaiting_review_with_lock(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    # Add a review lock
    now = datetime.now(UTC).isoformat()
    store.execute(
        "INSERT INTO review_locks (job_id, owner, acquired_at, expires_at) VALUES (?, ?, ?, ?)",
        (job_id, "human_reviewer", now, "2099-01-01T00:00:00"),
    )
    # awaiting_review with active lock CANNOT be cancelled
    assert supervisor.cancel(job_id) == "awaiting_review"
    assert "CANCELLED" not in event_types(store, job_id)


def test_cancel_blocks_cancelling_state(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (job_id,))
    # Cancelling jobs stay cancelling (cannot be double-cancelled)
    assert supervisor.cancel(job_id) == "cancelling"
    assert "CANCELLED" not in event_types(store, job_id)




class BumpingHarness(FakeHarness):
    """Like OpenCode: an interrupted session stays listed and looks just updated."""

    def __init__(self, worktree: str, clock: Clock) -> None:
        super().__init__(worktree=worktree)
        self.clock = clock

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        self.interrupted.append(session_id)
        for session in self.sessions:
            if session["id"] == session_id:
                session["time"]["updated"] = int(self.clock() * 1000)
        return True


def test_a_session_the_preflight_stopped_does_not_fail_verification(store, worktree, tmp_path, monkeypatch):
    # A cancelled job left its session in the worktree; this job's pre-flight
    # interrupts it, and that interrupt must not count as a live writer when
    # the finished work is verified.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    harness = BumpingHarness(worktree, clock)
    harness.add_session("ses_cancelled_job", worktree, updated_epoch=clock())
    harness.set_message("ses_cancelled_job", [FakeHarness.text_part("half done")])
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    finish = finishing_worker(worktree, job_dir(tmp_path, job_id))

    def own_session_worker(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        # The worker opens its own session, as a real attempt does.
        harness.add_session("ses_worker", worktree, updated_epoch=clock() + 1)
        harness.set_message("ses_worker", [FakeHarness.text_part("working")])
        return finish(entry, prompt, resume, state)

    behaviors.append(own_session_worker)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    assert "ses_cancelled_job" in harness.interrupted
    assert "VERIFY_FIXUP" not in event_types(store, job_id)



# ------------------------------------------------------- whole-file brackets
def test_a_bracket_inside_a_string_is_not_a_half_copied_block():
    # The Dec 2026 false alarm: a test asserting on SQL text added a line
    # with an opening bracket inside a string.
    old = "def test_sql():\n    sql = build()\n"
    new = 'def test_sql():\n    sql = build()\n    assert "AND class IN (" in sql\n'
    diff = "\n".join(["--- a/t.py", "+++ b/t.py", '+    assert "AND class IN (" in sql'])
    # The diff-only check gets this wrong; the whole-file check does not.
    assert "half_copied_block_unbalanced_brackets" in detect_weak_model_artifacts(diff)
    assert detect_weak_model_artifacts(diff, files={"t.py": (old, new)}) == []
    ts_old = "export const a = 1;\n"
    ts_new = "export const a = 1;\nconst label = '(draft';  // a ( in a comment\n"
    assert files_half_copied({"a.ts": (ts_old, ts_new)}) == []


def test_a_python_file_left_unparseable_is_flagged():
    new = "def f(x):\n    return g(x\n"
    assert files_half_copied({"m.py": ("def f(x):\n    return g(x)\n", new)}) == ["m.py"]
    assert files_half_copied({"m.py": (None, "x = [1, 2]\n")}) == []


def test_a_script_file_whose_braces_no_longer_balance_is_flagged():
    old = "export function a() {\n  return [1, 2];\n}\n"
    cut = "export function a() {\n  return [1, 2];\n"
    moved = "export function a() {\n  return [\n    1,\n    2,\n  ];\n}\n"
    assert files_half_copied({"a.ts": (old, cut)}) == ["a.ts"]
    assert files_half_copied({"a.ts": (old, moved)}) == []
    assert files_half_copied({"gone.ts": (old, None)}) == []


def test_an_apostrophe_in_a_comment_is_no_open_string():
    """Two balanced files stopped a finished job for a person (Dec 2026)."""
    new = """/** The sender's display name (for 'them' messages in groups). */
export const name = (user: { name: string }) => user.name
"""
    assert files_half_copied({"a.tsx": (None, new)}) == []
    assert files_half_copied({"a.tsx": (None, new.partition("name: string")[0])}) == ["a.tsx"]


def test_git_gives_each_changed_file_before_and_after(worktree):
    base = git_head(worktree)
    commit_file(worktree, "fix.py", "print('fixed')\n", "add fix")
    from curator.harness import subprocess_runner
    from curator.supervisor import GitRepo

    texts = GitRepo(worktree, subprocess_runner).changed_file_texts(base)
    assert texts == {"fix.py": (None, "print('fixed')\n")}


# ------------------------------------------------------- completion honesty
def test_a_checklist_item_that_says_not_done_is_not_accounted_for():
    # A truthy status is not evidence: "not done", "pending" and the rest of
    # the not-done family must not count as accounted for.
    assert not WorkerReport(checklist=[{"item": "fix", "status": "not done"}]).checklist_accounted()
    assert not WorkerReport(checklist=[{"item": "fix", "status": "pending"}]).checklist_accounted()
    assert not WorkerReport(checklist=[{"item": "fix", "status": ""}]).checklist_accounted()
    assert WorkerReport(checklist=[{"item": "fix", "status": "done"}]).checklist_accounted()
    assert not WorkerReport(checklist=[]).checklist_accounted()


def test_a_healthy_log_mentioning_compression_does_not_block_done(store, worktree, harness, tmp_path, monkeypatch):
    # The context-limit check matches context failures precisely: a worker
    # that compressed something and carried on is not a context failure.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job = supervisor.job(job_id) or {}
    job["base_sha"] = git_head(worktree)
    sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)
    verified, reasons = supervisor.verify_completion(
        job, WorkerReport.load(report), "the worker compressed the diff and moved on"
    )
    assert verified, reasons


def test_transport_retries_count_each_attempt_once(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if state.log_path and not Path(state.log_path).exists():
                Path(state.log_path).write_text("fetch failed: connection reset\n", encoding="utf-8")
            return 1

        return ScriptedHandle(on_poll, exit_code=1)

    supervisor = make_supervisor(store, harness, behavior, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))
    assert result["status"] == "failed"
    # Four attempts on one route: the first try plus three transport retries.
    # The counter used to add the cumulative per-route total on every retry
    # and reported 10 for the same run.
    assert result["attempts"] == 4
    attempts = store.fetchall("SELECT * FROM attempts WHERE job_id=?", (job_id,))
    assert len(attempts) == 4
    assert all(row["error_class"] == "transport_error" for row in attempts)


def test_a_cancelling_job_that_never_ran_ends_cancelled(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (job_id,))
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))
    assert result["status"] == "cancelled"
    assert (supervisor.job(job_id) or {})["state"] == "cancelled"
    assert "CANCELLED" in event_types(store, job_id)


def test_a_job_fails_closed_when_another_run_holds_the_worktree_lease(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    leases = LeaseManager(store, clock=clock)
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock, leases=leases)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    holder = leases.acquire_worktree(worktree, "job_other")
    assert holder is not None
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))
    assert result["status"] == "failed"
    assert "worktree lease" in result["reason"]
    # The other job still holds its lease; this run released nothing.
    row = store.fetchone("SELECT * FROM leases WHERE resource_id=?", (holder.resource_id,))
    assert row is not None and row["owner_id"] == "job_other"


# ------------------------------------------------- stale cancelling reconcile
def _seed_cancelling(store: Store, supervisor: Supervisor, worktree: str, tmp_path: Any) -> str:
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (job_id,))
    return job_id


def test_an_orphaned_cancelling_row_reconciles_to_cancelled(store, worktree, harness, tmp_path, monkeypatch):
    # The observed live failure: a run killed outside the server leaves the
    # job in 'cancelling' forever, because nobody is left to poll the cancel.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    leases = LeaseManager(store, clock=clock)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock, leases=leases)
    job_id = _seed_cancelling(store, supervisor, worktree, tmp_path)
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, result_class, started_at, process_group)"
        " VALUES (?,?,1,'running',?,'999999999')",
        ("att_dead", job_id, "2026-01-01T00:00:00Z"),
    )

    assert supervisor.reconcile_stale_cancelling(job_id) == "cancelled"
    assert (supervisor.job(job_id) or {})["state"] == "cancelled"
    assert "CANCELLED" in event_types(store, job_id)
    attempt = store.fetchone("SELECT * FROM attempts WHERE id='att_dead'")
    assert attempt is not None
    assert attempt["ended_at"] and attempt["exit_code"] == -1
    assert attempt["error_class"] == "cancelled" and attempt["result_class"] == "finished"


def test_reconcile_leaves_a_cancelling_job_with_a_live_attempt_alone(store, worktree, harness, tmp_path, monkeypatch):
    # A live attempt process means the worker can still poll the cancel and
    # finish the job itself: the sweep must not cancel it prematurely.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = _seed_cancelling(store, supervisor, worktree, tmp_path)
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, result_class, started_at, process_group)"
        " VALUES (?,?,1,'running',?,?)",
        ("att_live", job_id, "2026-01-01T00:00:00Z", str(os.getpgrp())),
    )

    assert supervisor.reconcile_stale_cancelling(job_id) == "cancelling"
    assert (supervisor.job(job_id) or {})["state"] == "cancelling"
    assert "CANCELLED" not in event_types(store, job_id)
    attempt = store.fetchone("SELECT * FROM attempts WHERE id='att_live'")
    assert attempt is not None and attempt["ended_at"] is None


def test_reconcile_leaves_a_cancelling_job_with_a_live_lease_alone(store, worktree, harness, tmp_path, monkeypatch):
    # A live worker keeps its worktree lease heartbeated: an unexpired lease
    # owned by the job means the run is alive, so the sweep must wait.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    leases = LeaseManager(store, clock=clock)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock, leases=leases)
    job_id = _seed_cancelling(store, supervisor, worktree, tmp_path)
    holder = leases.acquire_worktree(worktree, job_id)
    assert holder is not None

    assert supervisor.reconcile_stale_cancelling(job_id) == "cancelling"
    assert (supervisor.job(job_id) or {})["state"] == "cancelling"
    assert "CANCELLED" not in event_types(store, job_id)


def test_reconcile_ignores_jobs_that_are_not_cancelling(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    assert supervisor.reconcile_stale_cancelling(job_id) == "requested"
    assert (supervisor.job(job_id) or {})["state"] == "requested"
    with pytest.raises(KeyError):
        supervisor.reconcile_stale_cancelling("job_missing")


def test_reconcile_is_idempotent_once_cancelled(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = _seed_cancelling(store, supervisor, worktree, tmp_path)

    assert supervisor.reconcile_stale_cancelling(job_id) == "cancelled"
    assert supervisor.reconcile_stale_cancelling(job_id) == "cancelled"
    cancelled = [row for row in store.events(job_id) if row["type"] == "CANCELLED"]
    assert len(cancelled) == 1


def test_mark_interrupted_ends_a_running_job_failed(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, result_class, started_at, process_group)"
        " VALUES (?,?,1,'running',?,'')",
        ("att_open", job_id, "2026-01-01T00:00:00Z"),
    )

    assert supervisor.mark_interrupted(job_id, "run terminated by signal 15") == "failed"
    assert (supervisor.job(job_id) or {})["state"] == "failed"
    types = event_types(store, job_id)
    assert types[-1] == "FAILED"
    attempt = store.fetchone("SELECT * FROM attempts WHERE id='att_open'")
    assert attempt is not None
    assert attempt["ended_at"] and attempt["error_class"] == "interrupted"


def test_mark_interrupted_finishes_a_cancelling_job_as_cancelled(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (job_id,))

    assert supervisor.mark_interrupted(job_id, "run terminated by signal 15") == "cancelled"
    assert (supervisor.job(job_id) or {})["state"] == "cancelled"
    assert event_types(store, job_id)[-1] == "CANCELLED"


def test_mark_interrupted_leaves_terminal_states_alone(store, worktree, harness, tmp_path):
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))

    assert supervisor.mark_interrupted(job_id, "run exited") == "awaiting_review"
    assert "FAILED" not in event_types(store, job_id)


def test_a_live_lease_answer_owner_holds_live_lease(store, worktree, harness, tmp_path):
    clock = Clock()
    leases = LeaseManager(store, clock=clock)
    holder = leases.acquire_worktree(worktree, "job_live")
    assert holder is not None
    assert leases.owner_holds_live_lease("job_live")
    assert not leases.owner_holds_live_lease("job_other")
    clock.advance(1000)
    assert not leases.owner_holds_live_lease("job_live")
    # An unparseable expiry counts as expired, never immortal.
    store.execute("UPDATE leases SET expires_at='not-a-date'")
    assert not leases.owner_holds_live_lease("job_live")


def test_dispatch_routes_persists_route_health_and_skips_cooled_route_across_jobs(
    store, worktree, harness, tmp_path, monkeypatch
):
    """The production dispatch loop persists route outcomes and consults them
    across jobs: a route cooled by job 1 is skipped in job 2 from persisted
    route_health, and the healthy sibling finishes the work instead."""
    from tests.curator_fakes import route_row, seed_catalog

    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)

    route_a = route_row("opencode/model-a-free")
    route_b = route_row("opencode/model-b-free")
    seed_catalog(store, [route_a, route_b])

    # Job 1: model-a is throttled (capacity_limited), model-b finishes.
    job1 = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(throttled_worker(harness, worktree, "ses_a",
                                      "Free model capacity is limited right now. Retry shortly"))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job1)))
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=r) for r in (route_a, route_b)])
    result1 = supervisor.run(job1, plan)

    assert result1["status"] == "awaiting_review"
    assert result1["native_id"] == route_b["native_id"]
    # The dispatch loop persisted both outcomes: model-a's failure carries a
    # cooldown, model-b's success is recorded with no cooldown of its own.
    health_a = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_a["id"]),))
    assert health_a is not None
    assert health_a["failure_count"] == 1
    assert health_a["last_failure_class"] == "capacity_limited"
    assert health_a["cooldown_until"] is not None
    health_b = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_b["id"]),))
    assert health_b is not None
    assert health_b["success_count"] == 1
    assert health_b["cooldown_until"] is None

    # Job 2 on the same store, clock still inside the cooldown window:
    # model-a is skipped from persisted health; model-b finishes again.
    job2 = create_job(supervisor, worktree, write_brief(tmp_path))

    def finishing_job2(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(worktree, "fix2.py", "print('fixed twice')\n",
                              "Curator: supervised fix (second job)")
            write_worker_report(job_dir(tmp_path, job2), commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    behaviors.append(finishing_job2)
    calls_before = len(launcher.calls)
    result2 = supervisor.run(job2, plan)

    assert result2["status"] == "awaiting_review"
    assert result2["native_id"] == route_b["native_id"]
    # Only model-b launched in job 2: model-a was skipped from persisted health.
    job2_calls = launcher.calls[calls_before:]
    assert [c["entry"].native_id for c in job2_calls] == [route_b["native_id"]]
    skipped = [e for e in store.events(job2) if e["type"] == "ROUTE_SKIPPED_COOLDOWN"]
    assert len(skipped) == 1
    assert skipped[0]["payload"]["native_id"] == route_a["native_id"]
    # Job 2 did not retry model-a: its health is untouched.
    health_a2 = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_a["id"]),))
    assert health_a2["failure_count"] == 1
    # Model-b's second success is recorded; it never carries a cooldown.
    health_b2 = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (str(route_b["id"]),))
    assert health_b2["success_count"] == 2
    assert health_b2["cooldown_until"] is None


def test_exclude_from_git_handles_task_brief_files(worktree, tmp_path):
    import subprocess

    from curator.supervisor import _exclude_from_git

    brief = Path(worktree, "task-brief.md")
    brief.write_text("instructions\n", encoding="utf-8")
    report_dir = Path(worktree, ".curator-reports")
    report_dir.mkdir()
    Path(report_dir, "report.json").write_text("{}\n", encoding="utf-8")

    _exclude_from_git(str(worktree), str(brief))
    _exclude_from_git(str(worktree), str(report_dir))
    _exclude_from_git(str(worktree), str(tmp_path / "outside-brief.md"))

    result = subprocess.run(
        ["git", "-C", str(worktree), "check-ignore", "task-brief.md",
         ".curator-reports/report.json"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "task-brief.md" in result.stdout
    assert ".curator-reports/report.json" in result.stdout


def test_commit_a_correct_edit_refuses_task_brief_files(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    base_sha = git_head(worktree)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=base_sha)
    job = supervisor.job(job_id) or {}
    Path(worktree, "leaked-brief.md").write_text("instructions\n", encoding="utf-8")

    result = supervisor.commit_a_correct_edit(job)

    assert result["committed"] is False
    assert "task brief" in result["reason"]
    assert git_head(worktree) == base_sha


def test_verify_completion_rejects_committed_task_brief_files(store, worktree, harness, tmp_path, monkeypatch):
    from curator.supervisor import WorkerReport

    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock)
    base_sha = git_head(worktree)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=base_sha)
    job = supervisor.job(job_id) or {}
    sha = commit_file(worktree, "leaked-brief.md", "instructions\n", "Curator: leak brief")
    report_path = write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)

    ok, reasons = supervisor.verify_completion(job, WorkerReport.load(report_path), "")

    assert ok is False
    assert any("task brief" in reason for reason in reasons)


def test_interrupted_leftover_session_settles_before_writer_check(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    calls = {"interrupt": 0, "verify": 0, "excludes": []}

    def fake_interrupt(client, wt, **kwargs):
        calls["interrupt"] += 1
        assert wt == worktree
        return ["ses_leftover"]

    def fake_verify(client, wt, *, now=None, window_s=900, cwd=None, exclude=()):
        calls["verify"] += 1
        calls["excludes"].append(list(exclude))
        # First check: the interrupted session still looks busy. Next poll: settled.
        return calls["verify"] >= 2

    monkeypatch.setattr("curator.supervisor.interrupt_active_in_worktree", fake_interrupt)
    monkeypatch.setattr("curator.supervisor.verify_no_writer", fake_verify)

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    assert calls["interrupt"] == 1
    assert calls["verify"] >= 2
    assert all("ses_leftover" in ex for ex in calls["excludes"])
    types = event_types(store, job_id)
    assert "FAILED" not in types
    assert "DONE" in types


def test_writer_still_active_after_settle_wait_fails(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    create_job(supervisor, worktree, write_brief(tmp_path))

    def fake_interrupt(client, wt, **kwargs):
        return ["ses_leftover"]

    def fake_verify(client, wt, *, now=None, window_s=900, cwd=None, exclude=()):
        # A genuinely active writer never settles.
        return False

    monkeypatch.setattr("curator.supervisor.interrupt_active_in_worktree", fake_interrupt)
    monkeypatch.setattr("curator.supervisor.verify_no_writer", fake_verify)
# ----------------------------------------------------------- watchdog progress
def test_active_file_and_log_activity_prevent_false_no_progress(store, worktree, harness, tmp_path, monkeypatch):
    # A worker that edits files and writes log chatter but does not commit yet
    # must not be killed as "no progress" even though last_commit_at is None.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock, first_edit_grace_s=60)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def busy_without_committing(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_busy", worktree)
        harness.set_message("ses_busy", [FakeHarness.text_part("working")])

        def on_poll(polls: int) -> int | None:
            if state.log_path is None:
                state.log_path = str(Path(worktree) / "attempt.log")
            # Real work: edit a file and append log chatter on every poll.
            Path(worktree, "scratch.txt").write_text(f"poll {polls}\n", encoding="utf-8")
            Path(state.log_path).write_text(f"chatter {polls}\n", encoding="utf-8")
            # Align file mtimes with the fake clock so newest_change_mtime()
            # agrees with now = self.clock() in the watchdog loop.
            os.utime(Path(worktree, "scratch.txt"), (clock.now, clock.now))
            os.utime(state.log_path, (clock.now, clock.now))
            if polls >= 5:
                sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
                write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)
                return 0
            return None

        return ScriptedHandle(on_poll)

    behaviors.append(busy_without_committing)
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert "NO_PROGRESS" not in types
    assert "STALLED" not in types
    assert types[-1] == "DONE"


def test_truly_idle_job_triggers_watchdog(store, worktree, harness, tmp_path, monkeypatch):
    # No commits, no file edits, no log updates: the watchdog still fires cleanly
    # and records JOB_WATCHDOG evidence with every progress timestamp unset.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(
        store, harness, scripted_launcher(behaviors), clock, stall_secs=60, max_stall_restarts=0
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    behaviors.append(stalling_worker(harness, worktree, STATIC_PARTS, "ses_idle", clock=clock))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    assert result["reason"] == "every eligible route recorded a terminal outcome"
    types = event_types(store, job_id)
    assert "FAILED" in types
    assert "DONE" not in types
    assert "STALLED" in types
    assert "RESTARTED" not in types
    assert "JOB_WATCHDOG" in types
    jw = next(e for e in store.events(job_id) if e["type"] == "JOB_WATCHDOG")
    assert jw["payload"]["action"] == "stall"
    assert jw["payload"]["last_commit_at"] is None
    assert jw["payload"]["last_worktree_edit_at"] is None
    assert jw["payload"]["last_log_at"] is None


def test_max_runtime_s_caps_runaway_job(store, worktree, harness, tmp_path, monkeypatch):
    # A runaway attempt that keeps writing log chatter but never exits or
    # commits is halted by the upper runtime cap instead of running forever.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(
        store,
        harness,
        scripted_launcher(behaviors),
        clock,
        max_runtime_s=60,
        stall_secs=60,
        max_stall_restarts=0,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def runaway(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_runaway", worktree)
        harness.set_message("ses_runaway", [FakeHarness.text_part("still going")])

        def on_poll(polls: int) -> int | None:
            if state.log_path is None:
                state.log_path = str(Path(worktree) / "runaway.log")
            Path(state.log_path).write_text(f"chatter {polls}\n", encoding="utf-8")
            return None

        return ScriptedHandle(on_poll)

    behaviors.append(runaway)
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert "JOB_WATCHDOG" in types
    cap = next(
        e
        for e in store.events(job_id)
        if e["type"] == "JOB_WATCHDOG" and e["payload"]["action"] == "runtime_cap"
    )
    assert cap is not None


@pytest.mark.parametrize(("works_until_s", "stopped_after_s"), [(10_000, 1800), (900, 900)])
def test_runtime_cap_leaves_a_model_that_is_still_working(
    store, worktree, harness, tmp_path, monkeypatch, works_until_s, stopped_after_s
):
    # Edits go to files inside a brand-new folder, which git status shows as one
    # line. While they come, the attempt gets three times the cap; once they
    # stop, the cap of 600 seconds applies as soon as the last edit is old.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(supervisor_module, "RUNTIME_PROGRESS_S", 120)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(
        store, harness, scripted_launcher(behaviors), clock,
        max_runtime_s=600, stall_secs=100_000, no_progress_s=100_000, max_stall_restarts=0,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    started = clock.now

    def worker(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_busy", worktree)
        harness.set_message("ses_busy", [FakeHarness.text_part("working")])

        def on_poll(polls: int) -> int | None:
            if clock.now - started < works_until_s:
                path = Path(worktree, "new_folder", "deep", "part.py")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"step = {polls}\n", encoding="utf-8")
                os.utime(path, (clock.now, clock.now))
            return None

        return ScriptedHandle(on_poll)

    behaviors.append(worker)
    supervisor.run(job_id, selection(local_route_row(MODEL)))
    cap = next(
        e for e in store.events(job_id)
        if e["type"] == "JOB_WATCHDOG" and e["payload"]["action"] == "runtime_cap"
    )
    assert stopped_after_s <= cap["payload"]["run_s"] <= stopped_after_s + 240


def test_an_edit_inside_a_new_folder_is_seen(worktree):
    git = GitRepo(worktree, subprocess_runner)
    path = Path(worktree, "new folder", "tief", "größe.py")
    path.parent.mkdir(parents=True)
    path.write_text("a = 1\n", encoding="utf-8")
    os.utime(path, (1000, 1000))
    first, before = git.newest_change_mtime(), git.worktree_fingerprint()
    path.write_text("a = 2\n", encoding="utf-8")
    os.utime(path, (2000, 2000))
    assert (first, git.newest_change_mtime()) == (1000, 2000)
    assert git.worktree_fingerprint() != before
    path.write_text("a = 1\n", encoding="utf-8")
    assert git.worktree_fingerprint() == before


def test_first_attempt_stall_rotates_before_needs_human(store, worktree, harness, tmp_path, monkeypatch):
    # A genuine stall on the first attempt rotates (max_stall_restarts=0) instead
    # of restarting forever or escalating to needs_human.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(
        store, harness, scripted_launcher(behaviors), clock, stall_secs=60, max_stall_restarts=0
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    behaviors.append(stalling_worker(harness, worktree, STATIC_PARTS, "ses_first", clock=clock))

    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert "STALLED" in types
    assert "RESTARTED" not in types
    assert "JOB_WATCHDOG" in types
    jw = next(e for e in store.events(job_id) if e["type"] == "JOB_WATCHDOG")
    assert jw["payload"]["action"] == "stall"
    assert "needs_human" not in types
    fallthroughs = result["fallthroughs"]
    assert len(fallthroughs) == 1
    assert fallthroughs[0]["classification"] == "stalled_exhausted"


def test_close_superseded_needs_human_on_same_worktree(store, worktree, harness, tmp_path, monkeypatch):
    # When a new job reaches DONE on a worktree, older needs_human jobs on that
    # worktree are closed so they do not clutter the needs-human queue.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock)
    base_sha = git_head(worktree)

    older = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=base_sha)
    store.execute("UPDATE jobs SET state='needs_human' WHERE id=?", (older,))

    newer = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=base_sha)
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, newer)))
    result = supervisor.run(newer, selection(local_route_row(MODEL)))
    assert result["status"] == "awaiting_review"

    # The DONE path closed the superseded needs_human job on the same worktree.
    assert (supervisor.job(older) or {})["state"] == "cancelled"
    cancelled = [e for e in store.events(older) if e["type"] == "CANCELLED"]
    assert len(cancelled) == 1
    assert "superseded" in cancelled[0]["payload"]["reason"]
    assert (supervisor.job(newer) or {})["state"] == "awaiting_review"


def test_watchdog_config_from_env_defaults_and_overrides(monkeypatch):
    for key in (
        "CURATOR_STALL_SECS",
        "CURATOR_NO_PROGRESS_S",
        "CURATOR_MAX_RUNTIME_S",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = supervisor_config_from_env()
    assert cfg.max_runtime_s == MAX_RUNTIME_S
    assert cfg.no_progress_s == NO_PROGRESS_S
    assert cfg.stall_secs == STALL_SECS
    assert cfg.max_stall_restarts == MAX_STALL_RESTARTS

    monkeypatch.setenv("CURATOR_MAX_RUNTIME_S", "900")
    cfg = supervisor_config_from_env()
    assert cfg.max_runtime_s == 900

    # Unparseable values keep the default, never disable the watchdog.
    monkeypatch.setenv("CURATOR_MAX_RUNTIME_S", "not-a-number")
    cfg = supervisor_config_from_env()
    assert cfg.max_runtime_s == MAX_RUNTIME_S

    # 0 or negative explicitly disables the cap.
    monkeypatch.setenv("CURATOR_MAX_RUNTIME_S", "0")
    cfg = supervisor_config_from_env()
    assert cfg.max_runtime_s is None
    monkeypatch.setenv("CURATOR_MAX_RUNTIME_S", "-1")
    cfg = supervisor_config_from_env()
    assert cfg.max_runtime_s is None


def test_novel_file_edits_prevent_premature_no_progress(store, worktree, harness, tmp_path, monkeypatch):
    # A worker that makes genuinely novel file edits (A -> B -> C) is making
    # real progress and must not be nudged as no-progress.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(store, harness, scripted_launcher(behaviors), clock, first_edit_grace_s=60)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def novel_edits(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_novel", worktree)
        harness.set_message("ses_novel", [FakeHarness.text_part("working")])

        def on_poll(polls: int) -> int | None:
            # Each poll writes different content: A -> B -> C (novel fingerprints).
            path = Path(worktree, "scratch.txt")
            path.write_text(f"novel content version {polls}\n", encoding="utf-8")
            os.utime(path, (clock.now, clock.now))
            if polls >= 5:
                sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
                write_worker_report(job_dir(tmp_path, job_id), commit_sha=sha)
                return 0
            return None

        return ScriptedHandle(on_poll)

    behaviors.append(novel_edits)
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "awaiting_review"
    types = event_types(store, job_id)
    assert "NO_PROGRESS" not in types
    assert "STALLED" not in types


def test_oscillating_edits_do_not_reset_no_progress(store, worktree, harness, tmp_path, monkeypatch):
    # An agent oscillating A -> B -> A -> B changes mtimes but not net state.
    # Once fingerprints repeat, last_progress must not advance and NO_PROGRESS
    # must fire. The first write is novel (empty -> content), so subsequent_gap_s applies.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(
        store,
        harness,
        scripted_launcher(behaviors),
        clock,
        first_edit_grace_s=60,
        subsequent_gap_s=60,  # Use 60s for subsequent gap too (test override)
        stall_secs=3600,  # Large value so stall watchdog doesn't interfere
        max_stall_restarts=0,
        max_runtime_s=600,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    attempt = {"n": 0}

    def oscillating(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        attempt["n"] += 1
        sid = f"ses_osc_{attempt['n']}"
        harness.add_session(sid, worktree)
        harness.set_message(sid, [FakeHarness.text_part("working")])

        def on_poll(polls: int) -> int | None:
            content = "state A\n" if polls % 2 == 0 else "state B\n"
            path = Path(worktree, "scratch.txt")
            path.write_text(content, encoding="utf-8")
            os.utime(path, (clock.now, clock.now))
            return None

        return ScriptedHandle(on_poll)

    # Enough behaviors for nudge restarts (MAX_NUDGES=2) plus initial attempt.
    # Need enough polls for the nudge to trigger: first novel edit at poll 1,
    # second novel at poll 2, then oscillating. Nudge triggers at 60s after last novel (poll 3).
    behaviors.extend([oscillating, oscillating, oscillating, oscillating])
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert "NO_PROGRESS" in types


def test_log_chatter_without_novel_edits_does_not_prevent_no_progress(
    store, worktree, harness, tmp_path, monkeypatch
):
    # Log chatter alone must not count as real progress. Without novel file
    # edits or commits, NO_PROGRESS must fire.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    supervisor = make_supervisor(
        store,
        harness,
        scripted_launcher(behaviors),
        clock,
        first_edit_grace_s=60,
        stall_secs=300,
        max_stall_restarts=0,
        max_runtime_s=600,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def log_only(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_logonly", worktree)
        harness.set_message("ses_logonly", [FakeHarness.text_part("working")])

        def on_poll(polls: int) -> int | None:
            if state.log_path is None:
                state.log_path = str(Path(worktree) / "attempt.log")
            Path(state.log_path).write_text(f"chatter {polls}\n", encoding="utf-8")
            os.utime(state.log_path, (clock.now, clock.now))
            return None

        return ScriptedHandle(on_poll)

    behaviors.extend([log_only, log_only, log_only, log_only])
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert "NO_PROGRESS" in types


def test_default_max_runtime_s_halts_runaway_attempt(store, worktree, harness, tmp_path, monkeypatch):
    # Default config sets a runtime cap so a runaway attempt cannot loop forever
    # even when it keeps making novel edits: those get three times the cap, no more.
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list[Any] = []
    # Use default config (no max_runtime_s override) to prove the default applies.
    supervisor = make_supervisor(
        store,
        harness,
        scripted_launcher(behaviors),
        clock,
        stall_secs=100_000,
        no_progress_s=100_000,
    )
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    def runaway_novel(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        harness.add_session("ses_runaway_default", worktree)
        harness.set_message("ses_runaway_default", [FakeHarness.text_part("working")])

        def on_poll(polls: int) -> int | None:
            path = Path(worktree, "scratch.txt")
            path.write_text(f"novel {polls}\n", encoding="utf-8")
            os.utime(path, (clock.now, clock.now))
            return None

        return ScriptedHandle(on_poll)

    behaviors.append(runaway_novel)
    result = supervisor.run(job_id, selection(local_route_row(MODEL)))

    assert SupervisorConfig().max_runtime_s == MAX_RUNTIME_S
    assert result["status"] == "failed"
    types = event_types(store, job_id)
    assert "JOB_WATCHDOG" in types
    cap = next(
        e
        for e in store.events(job_id)
        if e["type"] == "JOB_WATCHDOG" and e["payload"]["action"] == "runtime_cap"
    )
    assert MAX_RUNTIME_S * 3 <= cap["payload"]["run_s"] < MAX_RUNTIME_S * 3 + 300


def test_a_regular_expression_is_not_a_comment_that_hides_brackets():
    # The Dec 2026 false alarm: a finished job waited for a person because of this correct line.
    line = "if (/\\/api\\/telemetry\\//.test(p)) return fulfil({ json: { jobs: [] } });\n"
    assert files_half_copied({"a.spec.ts": ("", line)}) == []
    assert files_half_copied({"a.spec.ts": ("", "const x = p.replace(/[/(]+/g, '');\nconst y = (a / b) / (c);\n")}) == []
    # A block that really is cut off is still found, and the file is named.
    cut = {"a.ts": ("", "if (/x\\//.test(p)) {\n  run();\n")}
    assert files_half_copied(cut) == ["a.ts"]
    assert detect_weak_model_artifacts("", files=cut) == ["half_copied_block_unbalanced_brackets: a.ts"]


def test_a_correction_without_a_new_commit_is_not_done(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    start = subprocess.run(["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, check=True)
    job = {**(supervisor.job(job_id) or {}), "base_sha": start.stdout.strip()}
    judged = commit_file(worktree, "fix.py", "print('first')\n", "first try")
    report = str(write_worker_report(tmp_path / "one", commit_sha=judged))
    assert supervisor.verify_completion(job, WorkerReport.load(report), "") == (True, [])

    store.append_event(job_id, "AI_REVIEW_FINDINGS", {"commit_sha": judged, "issues": [{"detail": "wrong"}]})
    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert not verified
    assert "nothing was committed since the review found faults" in reasons[0]

    fixed = commit_file(worktree, "fix.py", "print('second')\n", "correct it")
    report = str(write_worker_report(tmp_path / "two", commit_sha=fixed))
    assert supervisor.verify_completion(job, WorkerReport.load(report), "") == (True, [])


def test_the_checks_of_this_project_can_be_read():
    from curator.checks import ChecksFile

    data = json.loads((Path(__file__).resolve().parents[1] / ".curator" / "checks.json").read_text(encoding="utf-8"))
    assert [check.name for check in ChecksFile.from_dict(data).checks] == ["lint", "no long dashes", "changed tests"]


def test_continue_session_is_reset_after_n_looped_carries(store, worktree, harness, tmp_path):
    """Bug 3 regression: after N looped carries of the same session on one job,
    the session is abandoned and a fresh session starts instead of looping for ever."""
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    session_id = "sess-loop"

    # Default limit is 3: the first three carries keep the session.
    for _ in range(3):
        assert supervisor._continue_session_bounded(job_id, session_id, "stuck loop") == session_id

    # The fourth carry exceeds the limit: the session is poisoned and reset.
    assert supervisor._continue_session_bounded(job_id, session_id, "stuck loop") == ""
    events = [event["type"] for event in store.events(job_id)]
    assert "CONTINUE_CYCLE_RESET" in events

    # After the reset the cycle count for that key is cleared: a new session
    # on the same job begins a fresh count instead of staying poisoned.
    assert supervisor._continue_session_bounded(job_id, "sess-fresh", "stuck loop") == "sess-fresh"
