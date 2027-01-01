"""A stopped job with automatic tries left never looks like it asks a person.

The recovery fields (continues_at, recovery_try, asks_person) come from the
same rule the self-recovery loop decides with, on every read endpoint. A
stopped job is listed for a person only when it truly asks one, or when it
finished work without a verdict. Every test here runs on a fake clock.
"""

from __future__ import annotations

import shutil
import subprocess
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from curator import self_recovery as sr
from curator.api import CuratorAPI
from curator.notifier import Notifier
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, commit_file, init_worktree

NOW = 1_800_000_000.0


def iso(at: float) -> str:
    return datetime.fromtimestamp(at, tz=UTC).isoformat()


@pytest.fixture()
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture()
def world(tmp_path):
    store = Store(tmp_path / "curator.db")
    tree = tmp_path / "tree"
    tree.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    brief = tmp_path / "brief.md"
    brief.write_text("# Build the thing\n\nEvery word matters.\n")

    def job(job_id="job_a", state="needs_human", created=NOW - 9000, updated=NOW - 5000):
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, privacy, kind, priority, lane,"
            " state, brief_path, requested_by, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job_id, "local", str(tree), "b", 1, "dev", "backend_agentic", 3, 3, state, str(brief), "t",
             iso(created), iso(updated)),
        )
        return store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    def event(kind, at, job_id="job_a", **payload):
        store.append_event(job_id, kind, payload)
        store.execute(
            "UPDATE job_events SET created_at=? WHERE job_id=? AND sequence="
            "(SELECT MAX(sequence) FROM job_events WHERE job_id=?)", (iso(at), job_id, job_id))

    return store, job, event, tree, brief


# ----------------------------------------------------- the one rule, shared
def test_continues_at_is_exactly_the_delay_decide_waits_out(world):
    store, job, event, *_ = world
    row = job()
    event("JOB_NEEDS_HUMAN", NOW - 120, reason="running for 3605s without a commit (limit 3600s)")

    status = sr.stop_status(store, row, NOW, alive=lambda _j: False)

    assert status["asks_person"] is False
    assert status["recovery_try"] == 0
    assert status["continues_at"] == NOW - 120 + sr.next_delay(0)
    # decide itself crosses the line at that same moment: no second copy.
    assert sr.decide(store, row, status["continues_at"] - 1, alive=lambda _j: False).action == "wait"
    assert sr.decide(store, row, status["continues_at"], alive=lambda _j: False).action == "continue"


def test_the_next_try_delay_follows_the_ladder(world):
    assert [sr.next_delay(tries) for tries in range(5)] == [1.0, 2.0, 5.0, 5.0, 5.0]


def test_after_the_last_try_it_asks_a_person(world):
    store, job, event, *_ = world
    row = job()
    for index in range(sr.max_recoveries()):
        event("JOB_RECOVERED", NOW - 4000 + index, index=index)
    event("FAILED", NOW - 300, reason="every eligible route recorded a terminal outcome")

    status = sr.stop_status(store, row, NOW, alive=lambda _j: False)

    assert status["asks_person"] is True
    assert status["continues_at"] is None
    assert status["recovery_try"] == sr.max_recoveries()


def test_jobs_that_are_not_stopped_never_ask(world):
    store, job, event, *_ = world
    row = job(state="queued")
    event("CAPACITY_REQUEUE", NOW - 60, attempts=0)

    status = sr.stop_status(store, row, NOW, alive=lambda _j: False)

    assert status == {"recovery_try": 0, "continues_at": None, "asks_person": False}


def test_a_job_outside_the_recovery_window_recovers_in_seconds(world):
    """Old failures outside the old 48h window now recover immediately with seconds-scale delay."""
    store, job, event, *_ = world
    row = job()
    # Stop was many hours ago: still recoverable (new behavior removes 48h window for old failures)
    event("JOB_NEEDS_HUMAN", NOW - 49 * 3600, reason="running for 3605s without a commit (limit 3600s)")

    status = sr.stop_status(store, row, NOW, alive=lambda _j: False)

    # Old jobs now recover after seconds delay, not ask a person
    assert status["asks_person"] is False
    assert status["continues_at"] is not None
    assert status["continues_at"] <= NOW + 1  # due within 1 second, not 60s
    assert status["recovery_try"] == 0


def test_a_job_whose_worktree_is_gone_asks_a_person(world):
    store, job, event, tree, _brief = world
    row = job()
    shutil.rmtree(tree)
    event("JOB_NEEDS_HUMAN", NOW - 120, reason="no progress for 1800s (limit 1800s)")

    status = sr.stop_status(store, row, NOW, alive=lambda _j: False)

    assert status["asks_person"] is True


# --------------------------------------------------------- the job row API
def _stopped_world(tmp_path):
    tree = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("# Build the thing\n")
    return tree, brief


def _insert_job(store: Store, tree: Any, brief: Any, job_id: str, state: str) -> None:
    store.execute(
        "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, privacy, kind, priority, lane,"
        " state, brief_path, requested_by, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (job_id, "local", str(tree), "b", 1, "dev", "backend_agentic", 3, 3, state, str(brief), "t",
         iso(NOW - 9000), iso(NOW - 5000)),
    )


def _stop_event(store: Store, job_id: str, at: float) -> None:
    store.append_event(job_id, "JOB_NEEDS_HUMAN", {"reason": "no progress for 1800s (limit 1800s)"})
    store.execute(
        "UPDATE job_events SET created_at=? WHERE job_id=? AND sequence="
        "(SELECT MAX(sequence) FROM job_events WHERE job_id=?)", (iso(at), job_id, job_id))


def test_job_rows_say_when_the_job_goes_on_and_never_ask_early(store, tmp_path):
    tree, brief = _stopped_world(tmp_path)
    _insert_job(store, tree, brief, "job_wait", "needs_human")
    _stop_event(store, "job_wait", NOW - 120)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)), clock=lambda: NOW)

    row = api.job("job_wait")
    assert row is not None
    assert row["asks_person"] is False
    assert row["recovery_try"] == 0
    assert row["continues_at"] == iso(NOW - 120 + sr.next_delay(0))

    listed = api.jobs()
    assert listed[0]["continues_at"] == row["continues_at"]
    overview = api.jobs_overview()
    assert overview[0]["asks_person"] is False


def test_an_exhausted_job_row_asks_the_person(store, tmp_path):
    tree, brief = _stopped_world(tmp_path)
    _insert_job(store, tree, brief, "job_ask", "needs_human")
    _stop_event(store, "job_ask", NOW - 300)
    for index in range(sr.max_recoveries()):
        store.append_event("job_ask", "JOB_RECOVERED", {"try": index + 1})
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)), clock=lambda: NOW)

    row = api.job("job_ask")
    assert row is not None
    assert row["asks_person"] is True
    assert row["continues_at"] is None
    assert row["recovery_try"] == sr.max_recoveries()


def test_the_http_job_endpoints_carry_the_fields(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    tree, brief = _stopped_world(tmp_path)
    _insert_job(store, tree, brief, "job_http", "needs_human")
    _stop_event(store, "job_http", NOW - 120)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)), clock=lambda: NOW)
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))

    listed = client.get("/api/jobs").json()["jobs"]
    assert listed[0]["asks_person"] is False and listed[0]["continues_at"]
    single = client.get("/api/jobs/job_http").json()
    assert single["asks_person"] is False
    assert single["continues_at"] == iso(NOW - 120 + sr.next_delay(0))
    assert "try" not in single["continues_at"]
    overview = client.get("/api/jobs/overview").json()["jobs"]
    assert overview[0]["recovery_try"] == 0


# ------------------------------------------------------------- the reviews
def test_reviews_list_a_stopped_job_only_when_it_asks_or_finished_unverdicted(
    store, tmp_path, monkeypatch
):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    tree, brief = _stopped_world(tmp_path)
    # Continues by itself in a while: not a person's business yet.
    _insert_job(store, tree, brief, "job_wait", "needs_human")
    _stop_event(store, "job_wait", NOW - 120)
    # Used every try up: this one asks a person.
    _insert_job(store, tree, brief, "job_ask", "needs_human")
    _stop_event(store, "job_ask", NOW - 300)
    for index in range(sr.max_recoveries()):
        store.append_event("job_ask", "JOB_RECOVERED", {"try": index + 1})
    # Finished work without a verdict: a person decides this.
    _insert_job(store, tree, brief, "job_done", "awaiting_review")
    commit_file(str(tree), "fix.py", "print('fixed')\n", "Curator: the fix")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)), clock=lambda: NOW)
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))

    body = client.get("/api/reviews").json()
    ids = [row["job_id"] for row in body["reviews"]]

    assert "job_wait" not in ids
    assert "job_ask" in ids
    assert "job_done" in ids
    asked = next(row for row in body["reviews"] if row["job_id"] == "job_ask")
    assert asked["asks_person"] is True
    assert asked["continues_at"] is None
    assert asked["recovery_try"] == sr.max_recoveries()


def test_reviews_still_offer_the_full_history_with_state_all(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    tree, brief = _stopped_world(tmp_path)
    _insert_job(store, tree, brief, "job_wait", "needs_human")
    _stop_event(store, "job_wait", NOW - 120)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)), clock=lambda: NOW)
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))

    body = client.get("/api/reviews", params={"state": "all"}).json()
    ids = [row["job_id"] for row in body["reviews"]]

    # A stopped job that goes on by itself is not a review item in any mode.
    assert "job_wait" not in ids


# ---------------------------------------------------------------- the pings
def test_a_stop_with_tries_left_joins_the_digest_never_pings_a_person(store, tmp_path):
    tree, brief = _stopped_world(tmp_path)
    _insert_job(store, tree, brief, "job_1", "needs_human")
    sub = store.create_subscription(harness="opencode", session_id="ses-main", digest_interval_s=60)
    assert sub["id"]
    _stop_event(store, "job_1", NOW - 10)
    notifier = Notifier(store, harnesses={}, clock=lambda: NOW)

    notifier.process_subscriptions_once(NOW)

    rows = store.fetchall("SELECT * FROM reminders")
    assert rows, "the stop must not be dropped, only digested"
    assert all(row["kind"] == "digest" for row in rows)

    # The moment a person is genuinely asked, the ping goes out at once.
    store.append_event("job_1", "RECOVERY_EXHAUSTED", {"job_id": "job_1", "tries": sr.max_recoveries()})
    notifier.process_subscriptions_once(NOW)

    kinds = sorted(str(row["kind"] or "") for row in store.fetchall("SELECT * FROM reminders"))
    assert "digest" in kinds
    assert any(kind != "digest" for kind in kinds)


def test_an_exhausted_stop_pings_the_person_at_once(store, tmp_path):
    tree, brief = _stopped_world(tmp_path)
    _insert_job(store, tree, brief, "job_1", "needs_human")
    store.create_subscription(harness="opencode", session_id="ses-main", digest_interval_s=60)
    _stop_event(store, "job_1", NOW - 300)
    for index in range(sr.max_recoveries()):
        store.append_event("job_1", "JOB_RECOVERED", {"try": index + 1})
    notifier = Notifier(store, harnesses={}, clock=lambda: NOW)

    notifier.process_subscriptions_once(NOW)

    rows = store.fetchall("SELECT * FROM reminders")
    assert rows
    assert all(row["kind"] != "digest" for row in rows)
    assert any("JOB_NEEDS_HUMAN" in str(row["text"]) for row in rows)
