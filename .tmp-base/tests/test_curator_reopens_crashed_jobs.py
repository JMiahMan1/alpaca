"""What ended only because the curator itself broke goes on after the next start."""

import json
import time
from pathlib import Path

import pytest

from curator.api import CuratorAPI
from curator.server import CRASHED_TRIES, create_app
from curator.store import Store, epoch_to_iso
from tests.curator_fakes import FakeHarness, init_worktree


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def failed_job(store: Store, tmp_path: Path, name: str, reasons: list[str], *, hours_ago: float = 1.0) -> str:
    worktree = init_worktree(tmp_path / "worktrees" / name)
    brief = tmp_path / f"{name}.md"
    brief.write_text("# Fix the widget\n\nMake it stop.", encoding="utf-8")
    api = CuratorAPI(store, harness=FakeHarness(worktree=worktree))
    job_id = api.supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic", title=name)
    for reason in reasons:
        api.supervisor.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason})
    store.execute(
        "UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (epoch_to_iso(time.time() - hours_ago * 3600), job_id)
    )
    return job_id


def start(store: Store, tmp_path: Path, monkeypatch) -> list[str]:
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(tmp_path / "worktrees"))
    app = create_app(CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path))), brief_dir=tmp_path / "briefs",
                     job_runner=lambda *_args: None)
    app.state.resume_interrupted()  # what a start of the server does first
    rows = store.fetchall("SELECT job_id, payload_json FROM job_events WHERE type='CRASHED_JOB_REOPENED'")
    assert all(json.loads(row["payload_json"])["crashes"] < CRASHED_TRIES for row in rows)
    return [str(row["job_id"]) for row in rows]


def test_a_job_the_curator_broke_goes_on(store, tmp_path, monkeypatch):
    broken = failed_job(store, tmp_path, "broken", ["crashed"])
    failed_job(store, tmp_path, "its-own-fault", ["max_attempts"])
    failed_job(store, tmp_path, "crashed-long-ago", ["crashed"], hours_ago=30)
    failed_job(store, tmp_path, "crashes-each-time", ["crashed"] * CRASHED_TRIES)
    assert start(store, tmp_path, monkeypatch) == [broken]
    assert store.fetchone("SELECT 1 AS x FROM job_events WHERE job_id=? AND type='RESUMED'", (broken,))


def test_not_when_a_newer_job_has_the_worktree(store, tmp_path, monkeypatch):
    broken = failed_job(store, tmp_path, "shared", ["crashed"])
    store.execute("UPDATE jobs SET created_at='2026-01-01T00:00:00+00:00' WHERE id=?", (broken,))
    row = store.fetchone("SELECT worktree, brief_path FROM jobs WHERE id=?", (broken,))
    api = CuratorAPI(store, harness=FakeHarness(worktree=row["worktree"]))
    newer = api.supervisor.create_job(worktree=row["worktree"], brief_path=row["brief_path"], kind="backend_agentic", title="n")
    store.execute("UPDATE jobs SET state='done' WHERE id=?", (newer,))
    assert start(store, tmp_path, monkeypatch) == []
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (broken,))["state"] == "failed"
