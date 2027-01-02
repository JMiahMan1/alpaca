"""Stuck-job guards: verification circuit breaker and watchdog."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from curator.pi_client import PiClient
from curator.router import Router
from curator.sessions import verify_no_writer
from curator.store import Store, epoch_to_iso, iso_to_epoch
from curator.supervisor import (
    JobCancelled,
    Supervisor,
    SupervisorConfig,
    WorkerReport,
    max_verification_failures,
    watchdog_config_from_env,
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

MODEL_A = "model-a--free"
MODEL_B = "model-b--free"


class ScriptedHandle:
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


def make_supervisor(store: Store, harness: FakeHarness, launcher: Any, clock: Clock, **overrides: Any) -> Supervisor:
    config = SupervisorConfig(poll_s=60, **overrides)
    return Supervisor(
        store,
        harness,
        launcher,
        router=Router(sleep=lambda _seconds: None),
        clock=clock,
        sleep=lambda seconds: clock.advance(seconds),
        config=config,
    )


def create_job(supervisor: Supervisor, worktree: str, brief: Path, *, base_sha: str | None = None) -> str:
    return supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic", base_sha=base_sha)


def selection(*routes: dict[str, Any]) -> Any:
    return SimpleNamespace(ranked=[SimpleNamespace(route=route) for route in routes])


def job_dir(tmp_path: Path, job_id: str) -> Path:
    return tmp_path / "data" / "curator" / "jobs" / job_id


def event_types(store: Store, job_id: str) -> list[str]:
    return [event["type"] for event in store.events(job_id)]


def write_brief(tmp_path: Path, name: str = "brief.md") -> Path:
    brief = tmp_path / name
    brief.write_text("fix the parser\n", encoding="utf-8")
    return brief


def post_commit_no_report_worker(worktree: str) -> Any:
    """Commits real work but never writes a report: post-commit verification fails."""

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            return 0

        return ScriptedHandle(on_poll)

    return behavior


def _git(worktree: str, *args: str) -> str:
    import subprocess

    result = subprocess.run(["git", *args], cwd=worktree, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def test_worker_reset_to_base_records_no_commit_then_real_commit_detected(store, worktree, harness, tmp_path, monkeypatch):
    """A reset to base is not a commit; the next real commit is still detected."""
    monkeypatch.chdir(tmp_path)
    base_sha = _git(worktree, "rev-parse", "HEAD")
    clock = Clock()
    job_id_holder: dict[str, str] = {}

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls == 2:
                commit_file(worktree, "wip.py", "print('wip')\n", "Curator: wip")
                return None
            if polls == 3:
                # Worker resets back to the job's own base commit: HEAD changes
                # but nothing was committed by the job just now.
                _git(worktree, "reset", "--hard", base_sha)
                return None
            if polls == 4:
                commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
                return None
            if polls == 5:
                sha = _git(worktree, "rev-parse", "HEAD")
                write_worker_report(job_dir(tmp_path, job_id_holder["id"]), commit_sha=sha)
                return 0
            return None

        return ScriptedHandle(on_poll)

    supervisor = make_supervisor(store, harness, scripted_launcher([behavior]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=base_sha)
    job_id_holder["id"] = job_id
    result = supervisor.run(job_id, selection(local_route_row(MODEL_A)))

    assert result["status"] == "awaiting_review"
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "awaiting_review"
    commit_events = [e for e in store.events(job_id) if e["type"] == "COMMIT"]
    commit_shas = [e["payload"]["sha"] for e in commit_events]
    assert base_sha not in commit_shas, "a reset to base must not be recorded as a job commit"
    head_sha = _git(worktree, "rev-parse", "HEAD")
    assert head_sha in commit_shas, "the real commit after the reset must be recorded"
    assert not any(
        e["type"] == "FAILED" and e["payload"].get("kind") == "base_sha_self_referencing"
        for e in store.events(job_id)
    )


def test_stale_commit_event_naming_valid_base_does_not_fail_recovery(store, worktree, harness, tmp_path, monkeypatch):
    """A stale/duplicate COMMIT event naming base must not condemn a valid ancestor base."""
    monkeypatch.chdir(tmp_path)
    base_sha = _git(worktree, "rev-parse", "HEAD")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=base_sha)
    # Prior attempt committed real work on top of base, then the (now fixed)
    # emit site recorded a duplicate COMMIT for the base itself on a reset.
    ahead_sha = commit_file(worktree, "wip.py", "print('wip')\n", "Curator: wip")
    _git(worktree, "reset", "--hard", base_sha)
    store.append_event(job_id, "COMMIT", {"worktree": worktree, "sha": ahead_sha, "subject": "Curator: wip"})
    store.append_event(job_id, "COMMIT", {"worktree": worktree, "sha": base_sha, "subject": "base"})
    job_id_holder: dict[str, str] = {"id": job_id}

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls == 2:
                sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
                write_worker_report(job_dir(tmp_path, job_id_holder["id"]), commit_sha=sha)
                return 0
            return None

        return ScriptedHandle(on_poll)

    supervisor.launcher = scripted_launcher([behavior])
    result = supervisor.run(job_id, selection(local_route_row(MODEL_A)))

    assert result["status"] == "awaiting_review"
    assert not any(
        e["type"] == "FAILED" and e["payload"].get("kind") == "base_sha_self_referencing"
        for e in store.events(job_id)
    )


def test_self_referencing_base_commit_still_rejected(store, worktree, harness, tmp_path, monkeypatch):
    """A recorded base that is the job's own commit with no pre-worker base still fails."""
    monkeypatch.chdir(tmp_path)
    _git(worktree, "rev-parse", "HEAD")
    own_commit = commit_file(worktree, "worker.py", "print('worker')\n", "Curator: worker commit")
    # Corrupt row: the recorded base IS the worker commit, with nothing before it.
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=own_commit)
    store.append_event(job_id, "COMMIT", {"worktree": worktree, "sha": own_commit, "subject": "Curator: worker commit"})

    result = supervisor.run(job_id, selection(local_route_row(MODEL_A)))

    assert result["status"] == "failed"
    failed = [e for e in store.events(job_id) if e["type"] == "FAILED"]
    assert failed
    assert failed[-1]["payload"]["kind"] == "base_sha_self_referencing"


def test_missing_base_captured_from_own_commit_still_rejected(store, worktree, harness, tmp_path, monkeypatch):
    """An empty legacy base captured from HEAD that is the job's own commit still fails."""
    monkeypatch.chdir(tmp_path)
    own_commit = commit_file(worktree, "worker.py", "print('worker')\n", "Curator: worker commit")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path), base_sha=None)
    store.execute("UPDATE jobs SET base_sha='' WHERE id=?", (job_id,))
    store.append_event(job_id, "COMMIT", {"worktree": worktree, "sha": own_commit, "subject": "Curator: worker commit"})

    result = supervisor.run(job_id, selection(local_route_row(MODEL_A)))

    assert result["status"] == "failed"
    failed = [e for e in store.events(job_id) if e["type"] == "FAILED"]
    assert failed
    assert failed[-1]["payload"]["kind"] == "base_sha_self_referencing"


def test_verification_circuit_breaker_stops_after_threshold(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "1")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))

    # Two routes would both fail post-commit verification; the breaker must stop
    # after the first failure for the same commit and not route to the second.
    supervisor.launcher = scripted_launcher([
        post_commit_no_report_worker(worktree),
        post_commit_no_report_worker(worktree),
    ])
    result = supervisor.run(job_id, selection(local_route_row(MODEL_A), local_route_row(MODEL_B)))

    assert result["status"] == "failed"
    assert "verification failed" in result["reason"].lower()
    assert result["verification_reasons"]
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "failed"
    # Only one route was actually attempted (the breaker stopped rerouting).
    attempts = store.fetchall("SELECT * FROM attempts WHERE job_id=? ORDER BY started_at", (job_id,))
    assert len(attempts) == 1
    types = event_types(store, job_id)
    assert "VERIFICATION_FAILED" in types
    assert "VERIFICATION_CIRCUIT_BREAKER" in types
    breaker = next(e for e in store.events(job_id) if e["type"] == "VERIFICATION_CIRCUIT_BREAKER")
    assert breaker["payload"]["reasons"]
    assert breaker["payload"]["commit"]
    assert breaker["payload"]["count"] == 1
    assert breaker["payload"]["limit"] == 1


def test_verification_circuit_breaker_env_parsing(monkeypatch):
    monkeypatch.delenv("CURATOR_MAX_VERIFICATION_FAILURES", raising=False)
    assert max_verification_failures() == 5
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "1")
    assert max_verification_failures() == 1
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "0")
    assert max_verification_failures() == 1
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "bogus")
    assert max_verification_failures() == 5


def test_normal_success_unaffected_by_circuit_breaker(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "1")
    clock = Clock()
    job_id_holder: dict[str, str] = {}

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> ScriptedHandle:
        def on_poll(polls: int) -> int | None:
            if polls < 2:
                return None
            sha = commit_file(worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
            write_worker_report(job_dir(tmp_path, job_id_holder["id"]), commit_sha=sha)
            return 0

        return ScriptedHandle(on_poll)

    supervisor = make_supervisor(store, harness, scripted_launcher([behavior]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    job_id_holder["id"] = job_id
    result = supervisor.run(job_id, selection(local_route_row(MODEL_A)))

    assert result["status"] == "awaiting_review"
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "awaiting_review"
    assert "VERIFICATION_CIRCUIT_BREAKER" not in event_types(store, job_id)


def test_watchdog_marks_stuck_running_job_needs_human(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_NO_PROGRESS_S", "60")
    monkeypatch.setenv("CURATOR_JOB_MAX_RUNTIME_S", "120")
    monkeypatch.setenv("CURATOR_JOB_MAX_FALLTHROUGHS", "2")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    # Simulate a running job that has been idle with no progress.
    store.execute("UPDATE jobs SET state='running', updated_at='2000-01-01T00:00:00+00:00', created_at='2000-01-01T00:00:00+00:00' WHERE id=?", (job_id,))
    store.append_event(job_id, "ATTEMPT_STARTED", {"attempt_id": "att_1"})

    actions = supervisor.watchdog_tick()

    assert actions
    assert actions[0]["job_id"] == job_id
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "needs_human"
    types = event_types(store, job_id)
    assert "JOB_WATCHDOG" in types
    assert "FAILED" in types
    watchdog_event = next(e for e in store.events(job_id) if e["type"] == "JOB_WATCHDOG")
    assert watchdog_event["payload"]["reason"]
    assert watchdog_event["payload"]["reasons"]


def test_watchdog_catches_requeue_loop(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_REQUEUE_LOOPS", "2")
    monkeypatch.setenv("CURATOR_JOB_STUCK_QUEUED_S", "60")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='queued', updated_at='2000-01-01T00:00:00+00:00', created_at='2000-01-01T00:00:00+00:00' WHERE id=?", (job_id,))
    for i in range(3):
        store.append_event(job_id, "CAPACITY_REQUEUE", {"n": i})

    actions = supervisor.watchdog_tick()

    assert any(a["job_id"] == job_id for a in actions)
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "needs_human"
    reasons = next(e for e in store.events(job_id) if e["type"] == "FAILED")["payload"]["reasons"]
    assert any("requeued" in r for r in reasons)


def test_watchdog_does_not_touch_just_completed_job(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='done', updated_at='2000-01-01T00:00:00+00:00' WHERE id=?", (job_id,))

    actions = supervisor.watchdog_tick()

    assert actions == []
    job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job["state"] == "done"


def test_watchdog_config_env_parsing(monkeypatch):
    monkeypatch.delenv("CURATOR_JOB_MAX_RUNTIME_S", raising=False)
    cfg = watchdog_config_from_env()
    assert cfg["max_runtime_s"] == 3600
    monkeypatch.setenv("CURATOR_JOB_MAX_RUNTIME_S", "120")
    monkeypatch.setenv("CURATOR_JOB_NO_PROGRESS_S", "90")
    monkeypatch.setenv("CURATOR_JOB_MAX_FALLTHROUGHS", "5")
    monkeypatch.setenv("CURATOR_JOB_MAX_ATTEMPTS_TOTAL", "7")
    monkeypatch.setenv("CURATOR_JOB_MAX_REQUEUE_LOOPS", "3")
    monkeypatch.setenv("CURATOR_JOB_STUCK_QUEUED_S", "61")
    cfg = watchdog_config_from_env()
    assert cfg["max_runtime_s"] == 120
    assert cfg["no_progress_s"] == 90
    assert cfg["max_fallthroughs"] == 5
    assert cfg["max_attempts"] == 7
    assert cfg["max_requeue_loops"] == 3
    assert cfg["stuck_queued_s"] == 61


def test_pi_session_normalization_and_verify_no_writer_excludes_own(tmp_path):
    sessions_dir = tmp_path / "sessions"
    proj = sessions_dir / "proj"
    proj.mkdir(parents=True)
    session_file = proj / "2026-01-01_ses123.jsonl"
    header = {
        "type": "session",
        "id": "ses123",
        "timestamp": "2026-01-01T00:00:00Z",
        "cwd": str(tmp_path / "worktree"),
    }
    session_file.write_text(json.dumps(header) + "\n", encoding="utf-8")

    client = PiClient(sessions_dir=sessions_dir)
    rows = client.list_sessions(cwd=str(tmp_path / "worktree"))
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == "ses123"
    assert row["location"]["directory"] == str(tmp_path / "worktree")
    assert row["time"]["updated"] > 0
    assert row["time"]["created"] > 0

    # verify_no_writer excludes the job's own session id.
    # Simulate a recent session (mtime is "now") that belongs to this worktree.
    worktree = str(tmp_path / "worktree")
    os.makedirs(worktree, exist_ok=True)
    # The session's cwd matches the worktree, so without exclusion it is a writer.
    assert verify_no_writer(client, worktree, now=session_file.stat().st_mtime + 10, exclude=["ses123"]) is True
    # A different (non-owned) active session in the same worktree is a writer.
    assert verify_no_writer(client, worktree, now=session_file.stat().st_mtime + 10, exclude=[]) is False


def test_verify_no_writer_excludes_owned_session_with_missing_updated(tmp_path):
    # A session record missing updated/created should not be treated as an active
    # writer when excluded by id; normalization must keep ids stable.
    sessions_dir = tmp_path / "sessions"
    proj = sessions_dir / "proj"
    proj.mkdir(parents=True)
    session_file = proj / "2026-01-01_ses456.jsonl"
    session_file.write_text(json.dumps({"type": "session", "id": "ses456", "cwd": str(tmp_path / "wt")}) + "\n", encoding="utf-8")
    client = PiClient(sessions_dir=sessions_dir)
    rows = client.list_sessions(cwd=str(tmp_path / "wt"))
    assert rows[0]["id"] == "ses456"
    # directory is normalized from header cwd
    assert rows[0]["location"]["directory"] == str(tmp_path / "wt")
    # updated falls back to file mtime
    assert rows[0]["time"]["updated"] > 0


def _running_job(store, supervisor, worktree, tmp_path):
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    store.append_event(job_id, "JOB_STARTED", {})
    old = store.fetchone("SELECT created_at FROM job_events WHERE job_id=? AND type='JOB_STARTED'", (job_id,))
    return job_id, iso_to_epoch(old["created_at"])


@pytest.mark.parametrize(("active_after_s", "stopped"), [(1700, False), (100, True)])
def test_a_worker_that_is_active_is_not_stopped_for_being_quiet(
    store, worktree, harness, tmp_path, monkeypatch, active_after_s, stopped
):
    """Reading and testing makes no event; only the heartbeat shows it."""
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start + active_after_s)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 1950, watchdog_config_from_env())

    assert bool(action) is stopped
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == (
        "needs_human" if stopped else "running"
    )


def test_a_model_that_rarely_finishes_is_tried_last(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    failed = {"classification": "verification_failed"}
    for model, ends in ((MODEL_A, "DFFFF"), (MODEL_B, "DDDDDFFF")):
        for end in ends:
            if end == "D":
                store.append_event(job_id, "DONE", {"native_id": model})
            else:
                store.append_event(job_id, "ROUTE_FALLTHROUGH", {"native_id": model, **failed})
    plan = [SimpleNamespace(native_id=MODEL_A), SimpleNamespace(native_id=MODEL_B)]

    assert supervisor._rarely_finishing() == {MODEL_A}  # B finishes most of its jobs
    assert [e.native_id for e in supervisor._demote_silent_routes(job_id, plan)] == [MODEL_B, MODEL_A]
    # The model a job asked for by name stays where it is.
    assert supervisor._demote_silent_routes(job_id, plan, keep=MODEL_A) == plan
    store.append_event(job_id, "DONE", {"native_id": MODEL_A})
    assert supervisor._rarely_finishing() == set()


@pytest.mark.parametrize(("working", "stopped"), [(MODEL_B, False), (MODEL_A, True)])
def test_watchdog_judges_a_model_by_its_own_failures(store, worktree, harness, tmp_path, monkeypatch, working, stopped):
    """Two bad reports of one model stopped the stronger model that had just taken over (Dec 2026)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_MAX_VERIFICATION_FAILURES", "2")
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    failure = {"reasons": ["brief checklist items are not all accounted for"], "native_id": MODEL_A}
    for _ in range(2):
        store.append_event(job_id, "VERIFICATION_FAILED", failure)
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": working})

    supervisor.watchdog_tick()

    state = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"]
    assert state == ("needs_human" if stopped else "running")


def test_a_refused_report_names_the_points_that_are_still_open():
    done = {"item": "1. Count the cards", "status": "done"}
    second = {"item": "2. Show the sizes", "status": "not done"}
    third = {"item": "3. Write the docs", "status": "pending"}
    before = WorkerReport(checklist=[done, second, third]).open_items_text()
    after = WorkerReport(checklist=[done, {**second, "status": "done"}, third]).open_items_text()

    assert "2. Show the sizes" in before and "3. Write the docs" in before and "Count the cards" not in before
    assert after != before, "finishing a point must not look like the same failure again"
    assert "no checklist" in WorkerReport(checklist=[]).open_items_text()


def test_changed_file_texts_handles_files_over_1mb_without_false_lost_code(worktree, monkeypatch):
    from curator.harness import subprocess_runner
    from curator.lost_code import lost_code
    from curator.supervisor import GitRepo

    git = GitRepo(worktree, subprocess_runner)
    big_content = "".join(f"def fn_{i}():\n    return {i}\n" for i in range(45_000))
    assert len(big_content.encode("utf-8")) > 1_000_000
    base_sha = commit_file(worktree, "big_gateway.py", big_content, "Add large gateway file")

    # Add a small feature to the >1 MB file; lost_code must NOT report it went to 0 lines.
    commit_file(worktree, "big_gateway.py", big_content + "\ndef added():\n    return 1\n", "Add helper")
    texts = git.changed_file_texts(base_sha)
    assert "big_gateway.py" in texts
    assert texts["big_gateway.py"][1] is not None
    assert lost_code(texts, brief="add helper") == []

    # Even if a file exceeds MAX_CHANGED_FILE_BYTES, skip it on both sides rather than pairing (old, None).
    monkeypatch.setattr(GitRepo, "MAX_CHANGED_FILE_BYTES", 100_000)
    skipped = git.changed_file_texts(base_sha)
    assert "big_gateway.py" not in skipped
    assert lost_code(skipped, brief="add helper") == []


def test_watchdog_stops_job_exceeding_total_runtime_even_with_commits(store, worktree, harness, tmp_path, monkeypatch):
    from curator import self_recovery as sr

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_TOTAL_RUNTIME_S", "600")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    # Job has recent commits and heartbeats, plus a later restart JOB_STARTED,
    # yet total runtime since first start exceeds the hard cap.
    store.append_event(job_id, "COMMIT", {"sha": "deadbeef"})
    store.append_event(job_id, "JOB_STARTED", {})
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start + 650)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 700, watchdog_config_from_env())

    assert action is not None
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "needs_human"
    assert "total limit" in action["reason"]
    # Self-recovery stays autonomous (continues after cooldown) and immediately activates rethink mode.
    updated = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    decision = sr.decide(store, updated, start + 1000, alive=lambda _j: False)
    assert decision.action == "continue"
    brief_text = sr.continue_brief(updated, action["reason"], tries=0)
    assert "contradicts a passing" in brief_text


def test_watchdog_stops_job_after_total_verification_failures_across_commits_and_models(
    store, worktree, harness, tmp_path, monkeypatch
):
    from curator import self_recovery as sr

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_VERIFICATION_FAILURES_TOTAL", "4")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_A, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFICATION_FAILED", {"native_id": MODEL_A, "commit": "c1", "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_B, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFICATION_FAILED", {"native_id": MODEL_B, "commit": "c2", "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": MODEL_B})
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start + 100)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 120, watchdog_config_from_env())

    assert action is not None
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "needs_human"
    assert "across commits/models" in action["reason"]
    updated = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    decision = sr.decide(store, updated, start + 500, alive=lambda _j: False)
    assert decision.action == "continue"
    brief_text = sr.continue_brief(updated, action["reason"], tries=0)
    assert "contradicts a passing" in brief_text


def test_worker_state_guard_preserves_watchdog_needs_human(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    supervisor = make_supervisor(store, harness, scripted_launcher([]), clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='failed' WHERE id=?", (job_id,))

    assert supervisor._set_state(job_id, "queued", only_from=("running",)) is False
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "failed"

    result = supervisor._wait_for_the_old_writer(job_id, "a writer is still active in the worktree after an interrupt")
    assert result["status"] == "failed"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "failed"
    assert "CAPACITY_REQUEUE" not in event_types(store, job_id)

    restarted = supervisor._run(job_id, selection())
    assert restarted == {"status": "failed"}
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "failed"
    assert "JOB_STARTED" not in event_types(store, job_id)

    assert supervisor._set_state(job_id, "queued", only_from=("failed",)) is True
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "queued"

def test_watchdog_retires_job_at_hard_wall_age_even_after_auto_restarts(
    store, worktree, harness, tmp_path, monkeypatch
):
    from curator import self_recovery as sr

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_WALL_AGE_S", "600")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    store.append_event(job_id, "AI_FIXUP_QUEUED", {"fixup_round": 1})
    store.append_event(job_id, "JOB_RECOVERED", {})
    store.execute(
        "UPDATE job_events SET created_at=? WHERE job_id=? AND type='JOB_STARTED'",
        (epoch_to_iso(start - 700), job_id),
    )
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 10, watchdog_config_from_env())

    assert action is not None and action["action"] == "failed"
    updated = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    assert updated["state"] == "failed"
    assert "age limit" in action["reason"]
    status = sr.stop_status(store, updated, start + 20, alive=lambda _j: False)
    assert status["asks_person"] is False


def test_verification_limit_does_not_retrip_after_recovery(
    store, worktree, harness, tmp_path, monkeypatch
):
    """Pre-recovery verification failures must not re-stop a recovered job.

    A job that ever hit the total verification cap used to be re-stopped a
    minute after every JOB_RECOVERED, because the lifetime count tripped again
    with zero new failures. The accounting is scoped to the current restart
    phase now, so the fresh phase gets a fresh budget.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_VERIFICATION_FAILURES_TOTAL", "4")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_A, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFICATION_FAILED", {"native_id": MODEL_A, "commit": "c1", "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_B, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFICATION_FAILED", {"native_id": MODEL_B, "commit": "c2", "reasons": ["ui-browser failed"]})
    # The job is recovered with a fresh budget, and no new verification has
    # failed since: the watchdog must leave it alone.
    store.append_event(job_id, "JOB_RECOVERED", {"attempt_try": 3})
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": MODEL_B})
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 120, watchdog_config_from_env())

    assert action is None
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "running"


def test_verification_limit_still_trips_within_the_new_phase(
    store, worktree, harness, tmp_path, monkeypatch
):
    """Failures accumulated after JOB_RECOVERED still hit the phase limit."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_VERIFICATION_FAILURES_TOTAL", "4")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    # Old-phase failures do not count, but four failures in the new phase do.
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_A, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "JOB_RECOVERED", {"attempt_try": 1})
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_A, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFICATION_FAILED", {"native_id": MODEL_A, "commit": "c1", "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFY_FIXUP", {"native_id": MODEL_B, "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "VERIFICATION_FAILED", {"native_id": MODEL_B, "commit": "c2", "reasons": ["ui-browser failed"]})
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": MODEL_B})
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 120, watchdog_config_from_env())

    assert action is not None
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "needs_human"
    assert "across commits/models" in action["reason"]

def test_watchdog_hard_failure_stops_worker_route_loop(
    store, worktree, harness, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_WALL_AGE_S", "600")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    store.execute(
        "UPDATE job_events SET created_at=? WHERE job_id=? AND type='JOB_STARTED'",
        (epoch_to_iso(start - 700), job_id),
    )
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 10, watchdog_config_from_env())

    assert action is not None and action["action"] == "failed"
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "failed"
    assert supervisor._cancel_requested(job_id) is True
    with pytest.raises(JobCancelled):
        supervisor._raise_if_stopped(job_id)

def test_watchdog_landing_fixup_does_not_count_idle_time_as_wall_age(
    store, worktree, harness, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_WALL_AGE_S", "600")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id, start = _running_job(store, supervisor, worktree, tmp_path)
    # Original work finished hours ago; landing created a fresh fixup phase.
    store.execute(
        "UPDATE job_events SET created_at=? WHERE job_id=? AND type IN ('JOB_STARTED', 'ATTEMPT_STARTED')",
        (epoch_to_iso(start - 20000), job_id),
    )
    store.append_event(job_id, "DONE", {})
    store.append_event(job_id, "LANDING", {"detail": "clashes with newest main"})
    store.append_event(job_id, "LANDING_FIXUP_QUEUED", {"brief": "landing brief"})
    store.append_event(job_id, "JOB_STARTED", {})
    store.append_event(job_id, "ATTEMPT_STARTED", {})
    store.append_event(job_id, "HEARTBEAT", {"last_activity_at": epoch_to_iso(start)})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    action = supervisor._watchdog_check_job(job, start + 10, watchdog_config_from_env())

    assert action is None or "age limit" not in action.get("reason", "")


def test_watchdog_attempt_work_counts_only_current_phase(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_AGE_S", "300")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    T = 1_700_000_000.0
    store.append_event(job_id, "JOB_STARTED", {}, now=epoch_to_iso(T))
    # Old phase: a lot of work before any restart -- it must not count now.
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, started_at, ended_at) VALUES (?, ?, ?, ?, ?)",
        ("att_old", job_id, 1, epoch_to_iso(T - 1000), epoch_to_iso(T - 500)),  # 500 s
    )
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, started_at, ended_at) VALUES (?, ?, ?, ?, ?)",
        ("att_old2", job_id, 2, epoch_to_iso(T - 400), epoch_to_iso(T - 100)),  # 300 s
    )
    # New phase begins here.
    store.append_event(job_id, "JOB_RECOVERED", {}, now=epoch_to_iso(T))
    store.append_event(job_id, "ATTEMPT_STARTED", {"attempt_id": "att_new"}, now=epoch_to_iso(T + 10))
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, started_at, ended_at) VALUES (?, ?, ?, ?, NULL)",
        ("att_new", job_id, 3, epoch_to_iso(T + 10),),
    )
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    # Open attempt worked 90 s in the new phase (now = T + 100); old 800 s ignored.
    action = supervisor._watchdog_check_job(job, T + 100, watchdog_config_from_env())
    assert action is None
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "running"


def test_watchdog_stops_on_current_phase_attempt_time_limit(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CURATOR_JOB_MAX_AGE_S", "300")
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    T = 1_700_000_000.0
    store.append_event(job_id, "JOB_STARTED", {}, now=epoch_to_iso(T))
    store.append_event(job_id, "JOB_RECOVERED", {}, now=epoch_to_iso(T))
    store.append_event(job_id, "ATTEMPT_STARTED", {"attempt_id": "att_new"}, now=epoch_to_iso(T + 10))
    store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, started_at, ended_at) VALUES (?, ?, ?, ?, NULL)",
        ("att_new", job_id, 1, epoch_to_iso(T + 10),),
    )
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    # Current-phase work (400 s) exceeds the 300 s budget.
    action = supervisor._watchdog_check_job(job, T + 410, watchdog_config_from_env())
    assert action is not None
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "failed"
    assert "attempt time limit" in action["reason"]
