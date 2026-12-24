"""Sessions: enumeration, interrupt by ID, and the cleanup sweep rules."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from curator.harness import OpenCodeClient, canonical
from curator.sessions import (
    IDLE_DELETE_MIN,
    KEEP_NEWEST_MIN,
    SweepResult,
    active_in_worktree,
    cleanup_sweep,
    interrupt_active_in_worktree,
    interrupt_leftovers,
    is_job_dir,
    list_sessions,
    normalize_session,
    verify_no_writer,
)
from curator.store import Store
from tests.curator_fakes import FakeHarness

WORKTREE = "/repo/.worktrees/fix-raven"
OTHER = "/repo/.worktrees/feat-ui"
HOME = "/Users/someone"


@pytest.fixture
def harness():
    return FakeHarness(worktree=WORKTREE)


def test_the_session_list_is_never_sorted_or_truncated(harness):
    for name in ("a", "b", "c", "d", "e"):
        harness.add_session(f"ses_{name}", WORKTREE, updated_epoch=1000.0 + ord(name))
    sessions = list_sessions(harness, cwd=WORKTREE)
    assert [session.id for session in sessions] == ["ses_a", "ses_b", "ses_c", "ses_d", "ses_e"]
    assert all(session.directory == WORKTREE for session in sessions)


def test_interrupt_by_session_id_for_sessions_active_in_the_window(harness):
    now = 2000.0
    harness.add_session("ses_recent", WORKTREE, updated_epoch=now - 60)
    harness.add_session("ses_stale", WORKTREE, updated_epoch=now - 4000)
    harness.add_session("ses_other", OTHER, updated_epoch=now - 60)
    interrupted = interrupt_active_in_worktree(harness, WORKTREE, now=now, window_s=900)
    assert interrupted == ["ses_recent"]
    assert harness.interrupted == ["ses_recent"]
    # The other worktree and the stale session are untouched.
    remaining = {session.id for session in list_sessions(harness, cwd=WORKTREE)}
    assert remaining == {"ses_stale", "ses_other"}


def test_five_duplicate_sessions_in_one_worktree_are_all_interrupted(harness):
    now = 2000.0
    for index in range(5):
        harness.add_session(f"ses_dup_{index}", WORKTREE, updated_epoch=now - 10 * index)
    interrupted = interrupt_active_in_worktree(harness, WORKTREE, now=now, window_s=900)
    assert interrupted == [f"ses_dup_{index}" for index in range(5)]
    assert len(harness.interrupted) == 5
    assert verify_no_writer(harness, WORKTREE, now=now)


def test_a_writer_in_another_worktree_does_not_block_this_job(harness):
    now = 2000.0
    harness.add_session("ses_elsewhere", OTHER, updated_epoch=now - 5)
    assert verify_no_writer(harness, WORKTREE, now=now)


def test_a_finished_attempt_session_is_not_a_writer(harness):
    now = 2000.0
    harness.add_session("ses_done", WORKTREE, updated_epoch=now - 30)
    assert not verify_no_writer(harness, WORKTREE, now=now)
    assert verify_no_writer(harness, WORKTREE, now=now, exclude=["ses_done"])


def test_the_cleanup_sweep_deletes_idle_job_sessions_and_keeps_the_newest(harness):
    now = 2000.0
    harness.add_session("ses_old", WORKTREE, updated_epoch=now - IDLE_DELETE_MIN * 60 - 60)
    harness.add_session("ses_fresh", WORKTREE, updated_epoch=now - 60)
    harness.add_session("ses_second", WORKTREE, updated_epoch=now - 100 * 60)
    harness.add_session("ses_newest_other", OTHER, updated_epoch=now - 30)
    harness.add_session("ses_home", HOME, updated_epoch=now - 600 * 60)
    result = cleanup_sweep(harness, job_dirs=[WORKTREE], now=now)
    assert set(result.deleted) == {"ses_old", "ses_second"}
    assert "ses_fresh" in result.kept and "ses_newest_other" in result.kept
    assert result.skipped_user == 1
    assert "deleted 2" in result.summary()


def test_the_newest_session_of_a_worktree_is_kept_until_three_hours(harness):
    now = 2000.0
    harness.add_session("ses_only", WORKTREE, updated_epoch=now - (KEEP_NEWEST_MIN - 10) * 60)
    result = cleanup_sweep(harness, job_dirs=[WORKTREE], now=now)
    assert result.deleted == []
    assert result.kept == ["ses_only"]
    harness.sessions[0]["time"]["updated"] = int((now - (KEEP_NEWEST_MIN + 10) * 60) * 1000)
    result = cleanup_sweep(harness, job_dirs=[WORKTREE], now=now)
    assert result.deleted == ["ses_only"]


def test_owner_sessions_are_never_touched(harness):
    now = 2000.0
    harness.add_session("ses_home", HOME, updated_epoch=now - 600 * 60)
    harness.add_session("ses_repo_root", "/repo", updated_epoch=now - 600 * 60)
    result = cleanup_sweep(harness, job_dirs=[WORKTREE], now=now)
    assert result.deleted == []
    assert result.skipped_user == 2
    assert harness.deleted == []


def test_probe_directories_count_as_ours(harness):
    probe_dir = "/tmp/scratchpad/emptydir"
    assert is_job_dir(WORKTREE)
    assert is_job_dir(probe_dir, [probe_dir])
    assert not is_job_dir(HOME)
    assert not is_job_dir("/repo")


def test_a_dry_run_reports_without_deleting(harness):
    now = 2000.0
    harness.add_session("ses_old", WORKTREE, updated_epoch=now - 5000)
    harness.add_session("ses_newest", WORKTREE, updated_epoch=now - 30)
    result = cleanup_sweep(harness, job_dirs=[WORKTREE], now=now, dry_run=True)
    assert result.deleted == ["ses_old"]
    assert harness.deleted == []
    assert "would delete 1" in result.summary(True)


def test_a_sweep_is_persisted_as_a_supervisor_action(tmp_path):
    store = Store(tmp_path / "curator.db")
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_1', '/w', 'done', 't', 't')"
    )
    harness = FakeHarness(worktree="/w")
    harness.add_session("ses_old", "/w", updated_epoch=time.time() - 5000)
    result = cleanup_sweep(harness, job_dirs=["/w"])
    from curator.sessions import record_sweep

    record_sweep(store, result, job_id="job_1")
    events = store.events("job_1")
    assert events and events[-1]["type"] == "supervisor_action"
    assert events[-1]["payload"]["action"] == "session_cleanup_sweep"
    store.close()


def test_a_configured_job_dir_is_ours_even_without_the_worktree_marker(harness):
    # A job worktree outside /.worktrees/ is still a job directory when the
    # sweep is told about it; user directories never are.
    plain = "/repo/plain-worktree"
    assert not is_job_dir(plain)
    assert is_job_dir(plain, job_dirs=[plain])
    now = 2000.0
    harness.add_session("ses_idle", plain, updated_epoch=now - 5000)
    harness.add_session("ses_fresh", plain, updated_epoch=now - 60)
    result = cleanup_sweep(harness, job_dirs=[plain], now=now)
    assert result.deleted == ["ses_idle"]
    assert result.kept == ["ses_fresh"]


def test_a_standalone_sweep_is_logged_without_a_job(tmp_path):
    # The CLI sweep has no job to attach to: job_events names a real job
    # through a foreign key, so a standalone sweep lands in sweep_log.
    import json

    from curator.sessions import SweepResult, record_sweep

    store = Store(tmp_path / "curator.db")
    result = SweepResult(deleted=["ses_a"], kept=["ses_b"], skipped_user=1)
    action_id = record_sweep(store, result, dry_run=True)
    row = store.fetchone("SELECT * FROM sweep_log WHERE id=?", (action_id,))
    assert row is not None
    assert row["job_id"] is None
    assert row["skipped_user"] == 1
    assert row["dry_run"] == 1
    assert json.loads(row["deleted_json"]) == ["ses_a"]
    assert store.fetchall("SELECT * FROM job_events") == []
    store.close()


def test_active_in_worktree_uses_the_window():
    now = 2000.0
    session = normalize_session({"id": "s", "location": {"directory": WORKTREE}, "time": {"updated": (now - 100) * 1000}})
    assert active_in_worktree([session], WORKTREE, now, window_s=900)
    assert not active_in_worktree([session], WORKTREE, now, window_s=50)


def test_sweep_result_summary_matches_the_reference_script():
    result = SweepResult(deleted=["a"], kept=["b", "c"], skipped_user=5)
    assert result.summary() == "deleted 1, kept 2 (active or newest), left 5 user sessions untouched"


def _client_answering(monkeypatch, answers):
    from curator import harness

    monkeypatch.setattr(harness, "SESSION_LIST_WAIT_S", 0.0)
    client = harness.OpenCodeClient()
    left = list(answers)
    monkeypatch.setattr(client, "api_get", lambda _path, *, cwd: left.pop(0))
    return client


def test_an_empty_answer_is_asked_again(monkeypatch):
    client = _client_answering(monkeypatch, [None, {"data": None}, {"data": [{"id": "ses_1"}]}])
    assert client.list_sessions(cwd="/tmp") == [{"id": "ses_1"}]


def test_no_list_at_all_is_an_error_and_never_no_writer(monkeypatch):
    from curator.sessions import verify_no_writer

    client = _client_answering(monkeypatch, [None, None, None])
    with pytest.raises(RuntimeError, match="no session list"):
        verify_no_writer(client, "/tmp/wt")


def test_an_empty_list_is_a_real_answer(monkeypatch):
    client = _client_answering(monkeypatch, [{"data": []}])
    assert client.list_sessions(cwd="/tmp") == []


def test_a_review_that_ran_out_of_time_does_not_go_on_in_the_service():
    """Only the client was stopped; the service asked a local model again every five minutes for hours."""
    client, interrupted = OpenCodeClient(), []

    def out_of_time(argv, **_kwargs):
        raise subprocess.TimeoutExpired(argv, 1)

    client.runner = out_of_time
    client.interrupt_session = lambda session, *, cwd: interrupted.append(session) or True
    now = time.time()
    client.sessions_in_worktree = lambda _cwd: [
        {"id": "ses_mine", "time": {"created": now * 1000 + 50}},
        {"id": "ses_earlier", "time": {"created": (now - 600) * 1000}},
    ]
    with pytest.raises(subprocess.TimeoutExpired):
        client.probe("m", "review this", cwd=WORKTREE, timeout=1)
    assert interrupted == ["ses_mine"]
    with pytest.raises(subprocess.TimeoutExpired):
        client.probe("m", "go on", cwd=WORKTREE, timeout=1, session_id="ses_taken")
    assert interrupted == ["ses_mine", "ses_taken"]


def test_a_start_ends_what_the_last_curator_left_running(harness):
    now = time.time()
    review = canonical(str(Path(tempfile.gettempdir()) / "curator-review-job_1"))
    rows = {
        "ses_review": (review, now - 3600), "ses_new": (review, now + 5), "ses_kept": (review, now - 3600),
        "ses_job": (WORKTREE, now - 3600), "ses_owner": (HOME, now - 3600), "ses_old": (review, now - 90000),
    }
    for name, (folder, created) in rows.items():
        harness.add_session(name, folder, updated_epoch=created)
    for row in harness.list_sessions(cwd=HOME):
        row["time"]["created"] = rows[row["id"]][1] * 1000
    assert interrupt_leftovers(harness, begun=now, keep={"ses_kept"}, cwd=HOME) == ["ses_review"]


def test_a_machine_without_opencode_has_nothing_left_over(tmp_path, caplog):
    from curator.api import CuratorAPI
    from curator.server import create_app

    client = OpenCodeClient(binary=str(tmp_path / "no-opencode"))
    app = create_app(CuratorAPI(Store(tmp_path / "curator.db"), harness=client), brief_dir=tmp_path)
    assert app.state.end_leftover_sessions() == [] and "abandoned" not in caplog.text
