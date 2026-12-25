"""CLI: ``python -m curator run`` and ``python -m curator watch`` end to end.

The run command is an API client over a fake harness and a seeded local
catalog: no test here opens a socket or shells out to the real ``opencode``.
"""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from typing import Any

import pytest

import curator.__main__ as curator_main
from curator.store import Store
from curator.supervisor import Supervisor
from tests.curator_fakes import (
    FakeHarness,
    commit_file,
    init_worktree,
    local_route_row,
    seed_probe_ok,
    seed_route,
    write_worker_report,
)


class WorkerHandle:
    """The fake worker: commits its fix, writes its report, exits zero."""

    def __init__(self, worktree: str, report_dir: Path) -> None:
        self.worktree = worktree
        self.report_dir = report_dir
        self.polls = 0
        self.terminated = False
        self._final: int | None = None

    def poll(self) -> int | None:
        if self._final is not None:
            return self._final
        self.polls += 1
        sha = commit_file(self.worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
        write_worker_report(self.report_dir, commit_sha=sha)
        self._final = 0
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        self.terminated = True


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A real git worktree, a brief, and a fake harness behind the CLI."""
    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    return {"worktree": worktree, "brief": brief}


def patch_cli(monkeypatch: pytest.MonkeyPatch, worktree: str) -> FakeHarness:
    harness = FakeHarness(worktree=worktree)

    def fake_make_harness_launcher(harness_client: Any, *, worktree: str, log_dir: str) -> Any:
        report_dir = Path(log_dir).parent

        def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> WorkerHandle:
            state.log_path = str(Path(log_dir) / f"{state.attempt_id}.log")
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            Path(state.log_path).write_text("worker started\n", encoding="utf-8")
            return WorkerHandle(worktree, report_dir)

        return launcher

    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: harness)
    monkeypatch.setattr(curator_main, "make_harness_launcher", fake_make_harness_launcher)
    return harness


def seed_local_route(store: Store) -> dict[str, Any]:
    route = local_route_row()
    seed_route(
        store,
        str(route["id"]),
        provider_id=str(route["provider_id"]),
        native_id=str(route["native_id"]),
        model_id=str(route["model_id"]),
        privacy_class="local",
        free=1,
        access_type="local",
    )
    seed_probe_ok(store, str(route["id"]))
    return route


def json_lines(output: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in output.splitlines() if line.startswith('{"event"')]


def test_probe_single_route_accepts_direct_tiers(store, monkeypatch, capsys):
    """``python -m curator probe --route X --tier direct_text`` runs the direct
    tier through CuratorAPI.probe_route instead of failing with
    'unknown probe tier'."""
    from curator.probes import ProbeOutcome

    route = seed_local_route(store)
    monkeypatch.setattr(
        "curator.probes.ProbeRunner.probe_direct_text",
        lambda self, route_row: ProbeOutcome("ok", "", "", latency_ms=12),
    )
    rc = curator_main.main(["probe", "--route", str(route["id"]), "--tier", "direct_text"], store=store)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert rc == 0
    assert lines[-1]["event"] == "PROBE"
    assert lines[-1]["tier"] == "direct_text"
    assert lines[-1]["state"] == "ok"
    assert lines[-1]["latency_ms"] == 12

    monkeypatch.setattr(
        "curator.probes.ProbeRunner.probe_direct_tool_call",
        lambda self, route_row: ProbeOutcome("probe_failed", "no_endpoint", "provider endpoint not configured"),
    )
    rc = curator_main.main(["probe", "--route", str(route["id"]), "--tier", "direct_tool_call"], store=store)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert rc == 0
    assert lines[-1]["tier"] == "direct_tool_call"
    assert lines[-1]["state"] == "probe_failed"


def test_run_supervises_a_brief_to_awaiting_review(tmp_path, store, env, monkeypatch, capsys):
    route = seed_local_route(store)
    patch_cli(monkeypatch, env["worktree"])

    code = curator_main.main(
        ["run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 0
    out = capsys.readouterr().out
    # Compatibility lines for the old monitoring habits.
    lines = [line for line in out.splitlines() if not line.startswith('{"event"')]
    assert lines[-1].startswith("JOB job_") and lines[-1].endswith("awaiting_review")
    assert any(line.startswith("DONE job_") for line in lines)
    # Structured JSON events are the source of truth.
    events = json_lines(out)
    assert events[0]["event"] == "SELECTION"
    selection = events[0]
    # Compact shape: the payload itself is the compact object
    assert selection["v"] == 2
    assert selection["plan_total"] == 1
    assert selection["plan"][0][1] == route["native_id"]
    types = [event["event"] for event in events]
    assert types.index("JOB_STARTED") < types.index("ATTEMPT_STARTED") < types.index("DONE")
    # A private job runs on the local route and never leaves the box.
    job = store.fetchone("SELECT * FROM jobs ORDER BY created_at DESC")
    assert job["state"] == "awaiting_review"
    assert job["privacy"] == "private"
    attempts = store.fetchall("SELECT * FROM attempts WHERE job_id=?", (job["id"],))
    assert len(attempts) == 1
    assert attempts[0]["route_id"] == route["id"]


def test_run_json_mode_prints_only_structured_events(tmp_path, store, env, monkeypatch, capsys):
    seed_local_route(store)
    patch_cli(monkeypatch, env["worktree"])

    code = curator_main.main(
        ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 0
    out = capsys.readouterr().out
    events = json_lines(out)
    assert events and all(line.startswith('{"event"') for line in out.splitlines() if line)
    assert "DONE" in [event["event"] for event in events]


def test_watch_replays_the_persisted_events_of_a_job(tmp_path, store, env, monkeypatch, capsys):
    seed_local_route(store)
    patch_cli(monkeypatch, env["worktree"])

    assert curator_main.main(
        ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    ) == 0
    capsys.readouterr()
    job_id = store.fetchone("SELECT id FROM jobs ORDER BY created_at DESC")["id"]

    code = curator_main.main(["watch", job_id, "--once"], store=store)

    assert code == 0
    out = capsys.readouterr().out
    events = json_lines(out)
    types = [event["event"] for event in events]
    assert types[0] == "SELECTION"
    assert "JOB_STARTED" in types
    assert "DONE" in types
    assert all(event["job_id"] == job_id for event in events)
    sequences = [event["sequence"] for event in events]
    assert sequences == sorted(sequences)


def test_run_without_an_eligible_route_fails_closed(tmp_path, store, env, monkeypatch, capsys):
    # An empty catalog: nothing is eligible, and the job never starts.
    patch_cli(monkeypatch, env["worktree"])

    code = curator_main.main(
        ["run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 1
    out = capsys.readouterr().out
    events = json_lines(out)
    assert events[-1]["event"] == "FAILED"
    assert events[-1]["reason"] == "no_eligible_model"
    job = store.fetchone("SELECT * FROM jobs ORDER BY created_at DESC")
    assert job["state"] == "failed"


def test_a_private_job_never_selects_a_hosted_route(tmp_path, store, env, monkeypatch, capsys):
    from tests.curator_fakes import route_row

    hosted = route_row("opencode/deepseek-v4.1-flash-free")
    seed_route(
        store,
        str(hosted["id"]),
        provider_id="opencode",
        native_id=str(hosted["native_id"]),
        model_id=str(hosted["model_id"]),
    )
    seed_probe_ok(store, str(hosted["id"]))
    patch_cli(monkeypatch, env["worktree"])

    code = curator_main.main(
        ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 1
    events = json_lines(capsys.readouterr().out)
    selection = events[0]
    # Compact shape: the payload itself is the compact object
    assert selection["v"] == 2
    assert selection["plan_total"] == 0
    assert selection["plan"] == []
    # Compact shape: excluded is an object with by_reason map
    assert selection["excluded"]["v"] == 2
    assert selection["excluded"]["total"] == 1
    reasons = selection["excluded"]["by_reason"]
    assert "privacy_ineligible" in reasons
    assert reasons["privacy_ineligible"]["count"] == 1
    assert reasons["privacy_ineligible"]["examples"][0]["native_id"] == "opencode/deepseek-v4.1-flash-free"


def test_the_sweep_command_runs_without_a_job(tmp_path, store, monkeypatch, capsys):
    # A standalone sweep has no job to attach to: it must not crash on the
    # job_events foreign key, and it is logged in sweep_log. Every registered
    # harness is swept, so one run logs one sweep_log row per harness.
    harness = FakeHarness()
    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: harness)
    # Keep the PI sweep hermetic: an empty agent directory, never the real home.
    monkeypatch.setenv("CURATOR_PI_HOME", str(tmp_path / "pi-agent"))

    assert curator_main.main(["sweep"], store=store) == 0
    out = capsys.readouterr().out
    payloads = [json.loads(line) for line in out.strip().splitlines()]
    assert [payload["event"] for payload in payloads] == ["SWEEP", "SWEEP", "SWEEP"]
    assert [payload["harness"] for payload in payloads] == ["cline", "opencode", "pi"]
    rows = store.fetchall("SELECT * FROM sweep_log ORDER BY created_at, id")
    assert len(rows) == 3
    assert all(row["job_id"] is None and row["dry_run"] == 0 for row in rows)

    assert curator_main.main(["sweep", "--dry-run"], store=store) == 0
    capsys.readouterr()
    rows = store.fetchall("SELECT * FROM sweep_log")
    assert len(rows) == 6
    assert sum(1 for row in rows if row["dry_run"] == 1) == 3


def test_watch_ends_on_a_cancelled_job(store):
    from curator.api import CuratorAPI

    api = CuratorAPI(store)
    job_id = api.supervisor.create_job(worktree="/w", brief_path="/b")
    api.supervisor.emit(job_id, "CANCELLED", {"job_id": job_id, "was": "running"})
    events = list(api.watch(job_id, poll_s=0.0, sleep=lambda _s: None))
    types = [event["type"] for event in events]
    assert "CANCELLED" in types


def test_watch_of_a_missing_job_raises(store):
    from curator.api import CuratorAPI

    api = CuratorAPI(store)
    # A watch on a job that does not exist must not poll an empty list forever.
    with pytest.raises(KeyError):
        list(api.watch("job_nope", poll_s=0.0, sleep=lambda _s: None))


# ------------------------------------------------- run interrupted by signals
def _last_job(store: Store) -> dict[str, Any]:
    return store.fetchone("SELECT * FROM jobs ORDER BY created_at DESC")


class KilledWorker:
    """A worker whose first poll sends the CLI process a signal."""

    def __init__(self, store: Store, pid: int, signum: int, *, cancel_first: bool) -> None:
        self._store = store
        self._pid = pid
        self._signum = signum
        self._cancel_first = cancel_first

    def poll(self) -> int | None:
        if self._cancel_first:
            # The cancel lands through a second supervisor, as the server's
            # POST /api/jobs/{id}/cancel handler would do it.
            job = self._store.fetchone("SELECT id FROM jobs ORDER BY created_at DESC")
            Supervisor(self._store, FakeHarness(), lambda *_a, **_k: None).cancel(job["id"])
        os.kill(self._pid, self._signum)
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        return None


def test_sigterm_mid_run_marks_the_job_failed_and_exits_143(tmp_path, store, env, monkeypatch, capsys):
    # The detached run is killed outside the server (systemctl stop, a stuck
    # job's owner, a laptop lid): it must still mark its job and attempt
    # terminal instead of leaving a live row behind for nobody to finish.
    seed_local_route(store)

    def fake_make_harness_launcher(harness_client: Any, *, worktree: str, log_dir: str) -> Any:
        def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> KilledWorker:
            return KilledWorker(store, os.getpid(), signal.SIGTERM, cancel_first=False)

        return launcher

    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: FakeHarness(worktree=str(env["worktree"])))
    monkeypatch.setattr(curator_main, "make_harness_launcher", fake_make_harness_launcher)

    code = curator_main.main(
        ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 143
    job = _last_job(store)
    assert job["state"] == "failed"
    events = [row["type"] for row in store.events(job["id"])]
    assert events[-1] == "FAILED"
    attempt = store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job["id"],))
    assert attempt is not None and attempt["ended_at"] is not None
    assert attempt["error_class"] == "interrupted"


def test_a_cancelling_run_killed_by_sigterm_ends_cancelled(tmp_path, store, env, monkeypatch, capsys):
    # A cancel was requested first, then the run died: the job still finishes
    # as cancelled, because a cancellation was requested before the signal.
    seed_local_route(store)
    patch_cli(monkeypatch, env["worktree"])

    def fake_make_harness_launcher(harness_client: Any, *, worktree: str, log_dir: str) -> Any:
        def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> KilledWorker:
            return KilledWorker(store, os.getpid(), signal.SIGTERM, cancel_first=True)

        return launcher

    monkeypatch.setattr(curator_main, "make_harness_launcher", fake_make_harness_launcher)

    code = curator_main.main(
        ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 143
    job = _last_job(store)
    assert job["state"] == "cancelled"
    events = [row["type"] for row in store.events(job["id"])]
    assert events[-1] == "CANCELLED"
    assert "CANCEL_REQUESTED" in events
    # The signal lands mid-poll, so the run never reaches its own cancel
    # check; the CLI's signal handler still finishes the cancel in the store.


def test_ctrl_c_mid_run_marks_the_job_interrupted(tmp_path, store, env, monkeypatch, capsys):
    seed_local_route(store)

    class CtrlCWorker(WorkerHandle):
        def poll(self) -> int | None:
            raise KeyboardInterrupt

    def fake_make_harness_launcher(harness_client: Any, *, worktree: str, log_dir: str) -> Any:
        def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> CtrlCWorker:
            return CtrlCWorker(worktree, Path(log_dir).parent)

        return launcher

    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: FakeHarness(worktree=str(env["worktree"])))
    monkeypatch.setattr(curator_main, "make_harness_launcher", fake_make_harness_launcher)

    code = curator_main.main(
        ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
        store=store,
    )

    assert code == 130
    job = _last_job(store)
    assert job["state"] == "failed"
    events = [row["type"] for row in store.events(job["id"])]
    assert events[-1] == "FAILED"


def test_an_unexpected_crash_still_leaves_a_terminal_job(tmp_path, store, env, monkeypatch, capsys):
    # The safety net: whatever exception a run dies of, its job row must end
    # terminal, never open.
    seed_local_route(store)

    class CrashingWorker(WorkerHandle):
        def poll(self) -> int | None:
            raise RuntimeError("harness vanished")

    def fake_make_harness_launcher(harness_client: Any, *, worktree: str, log_dir: str) -> Any:
        def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> CrashingWorker:
            return CrashingWorker(worktree, Path(log_dir).parent)

        return launcher

    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: FakeHarness(worktree=str(env["worktree"])))
    monkeypatch.setattr(curator_main, "make_harness_launcher", fake_make_harness_launcher)

    with pytest.raises(RuntimeError):
        curator_main.main(
            ["--json", "run", "--brief", str(env["brief"]), "--worktree", env["worktree"]],
            store=store,
        )

    job = _last_job(store)
    assert job["state"] == "failed"
    attempt = store.fetchone("SELECT * FROM attempts WHERE job_id=?", (job["id"],))
    assert attempt is not None and attempt["ended_at"] is not None
