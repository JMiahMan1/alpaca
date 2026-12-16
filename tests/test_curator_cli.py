"""CLI: ``python -m curator run`` and ``python -m curator watch`` end to end.

The run command is an API client over a fake harness and a seeded local
catalog: no test here opens a socket or shells out to the real ``opencode``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import curator.__main__ as curator_main
from curator.store import Store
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
    assert selection["ranked"] == [route["native_id"]]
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
    assert selection["ranked"] == []
    excluded = {item["native_id"]: item["reason"] for item in selection["excluded"]}
    assert excluded["opencode/deepseek-v4.1-flash-free"] == "privacy_ineligible"


def test_the_sweep_command_runs_without_a_job(tmp_path, store, monkeypatch, capsys):
    # A standalone sweep has no job to attach to: it must not crash on the
    # job_events foreign key, and it is logged in sweep_log.
    harness = FakeHarness()
    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: harness)

    assert curator_main.main(["sweep"], store=store) == 0
    out = capsys.readouterr().out
    payload = json.loads(out.strip().splitlines()[-1])
    assert payload["event"] == "SWEEP"
    rows = store.fetchall("SELECT * FROM sweep_log")
    assert len(rows) == 1
    first_id = rows[0]["id"]
    assert rows[0]["job_id"] is None
    assert rows[0]["dry_run"] == 0

    assert curator_main.main(["sweep", "--dry-run"], store=store) == 0
    capsys.readouterr()
    rows = store.fetchall("SELECT * FROM sweep_log")
    assert len(rows) == 2
    dry = [row for row in rows if row["id"] != first_id]
    assert dry and dry[0]["dry_run"] == 1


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
