"""Regression tests for Curator Batch C: landing, going_live, checks, and lost_code hardening."""

from __future__ import annotations

from curator.checks import detect_test_failure_in_report
from curator.going_live import judge
from curator.landing import Landing, _repository
from curator.lost_code import _brief_asks_for_it
from curator.store import Store


def test_repository_returns_empty_string_on_missing_or_corrupt_git_dir(tmp_path):
    assert _repository(str(tmp_path)) == ""


def test_landing_approve_splits_in_flight_checks_batch_and_clears_stale_merge_fields(tmp_path):
    store = Store(str(tmp_path / "curator.db"))
    for jid in ("j1", "j2"):
        store.execute(
            "INSERT INTO jobs (id, state, worktree, created_at, updated_at)"
            " VALUES (?, 'done', '', '2026-12-27T00:00:00Z', '2026-12-27T00:00:00Z')",
            (jid,),
        )
    store.execute(
        "INSERT INTO landings (job_id, sha, state, repo, base, base_sha, merged_sha, pushed_at, looked_at, queued_at, updated_at)"
        " VALUES ('j1', 'sha_old', 'checks', 'org/repo', 'main', 'base1', 'merged1', 100.0, 100.0, '2026-12-27T00:00:00Z', '2026-12-27T00:00:00Z')"
    )
    store.execute(
        "INSERT INTO landings (job_id, sha, state, repo, base, base_sha, merged_sha, pushed_at, looked_at, queued_at, updated_at)"
        " VALUES ('j2', 'sha_2', 'checks', 'org/repo', 'main', 'base1', 'merged1', 100.0, 100.0, '2026-12-27T00:00:01Z', '2026-12-27T00:00:01Z')"
    )
    landing = Landing(store, lambda *_a: None, lambda *_a: None)
    removed = []
    landing._remove_branch = lambda row, folder: removed.append(row["job_id"])

    landing.approve("j1", "sha_new")

    r1 = store.fetchone("SELECT * FROM landings WHERE job_id='j1'")
    r2 = store.fetchone("SELECT * FROM landings WHERE job_id='j2'")
    assert removed == ["j1"]
    assert r1["sha"] == "sha_new"
    assert r1["state"] == "waiting"
    assert r1["merged_sha"] is None
    assert r1["base_sha"] is None
    assert r2["state"] == "waiting"


def test_going_live_judge_skips_workflow_dispatch_and_older_cancelled_runs_and_treats_stale_red():
    runs = [
        {"name": "Test", "event": "push", "head_branch": "main", "head_sha": "head1", "conclusion": "success", "created_at": "2026-12-27T02:00:00Z"},
        # Manual dispatch failure must not block deploy of head1
        {"name": "Manual", "event": "workflow_dispatch", "head_branch": "main", "head_sha": "head1", "conclusion": "failure", "created_at": "2026-12-27T02:01:00Z"},
        # Path-filtered workflow had a newer cancelled run on an older commit, and a green run before that
        {"name": "Docs", "event": "push", "head_branch": "main", "head_sha": "old2", "conclusion": "cancelled", "created_at": "2026-12-27T01:50:00Z"},
        {"name": "Docs", "event": "push", "head_branch": "main", "head_sha": "old1", "conclusion": "success", "created_at": "2026-12-27T01:40:00Z"},
    ]
    state, red = judge(runs, "main", "head1")
    assert state == "green"
    assert red == []

    stale_runs = [
        {"name": "Test", "event": "push", "head_branch": "main", "head_sha": "head1", "conclusion": "stale", "created_at": "2026-12-27T02:00:00Z"},
    ]
    state2, red2 = judge(stale_runs, "main", "head1")
    assert state2 == "red"
    assert len(red2) == 1


def test_detect_test_failure_in_report_handles_malformed_types_and_zero_failed():
    assert detect_test_failure_in_report({"test_counts": ["not-a-dict"], "remaining_issues": "all good"}) == []
    assert detect_test_failure_in_report({"test_counts": {"pytest_failed": 0, "pytest": 12}}) == []
    assert detect_test_failure_in_report({"test_counts": {"pytest": 0}}) == ["test_counts.pytest: 0 passed"]


def test_brief_asks_for_it_allows_negation_after_removal_clause():
    assert _brief_asks_for_it(
        "curator/cline_client.py",
        "Remove all Cline integrations without touching OpenCode or Pi.",
    ) is True
    assert _brief_asks_for_it(
        "curator/cline_client.py",
        "Never remove Cline integrations.",
    ) is False


def test_read_github_uses_curator_gh_cmd_with_ssh_quoting(monkeypatch):
    import subprocess as sp

    from curator import landing as landing_mod

    seen = []

    def fake_run(cmd, **_kw):
        seen.append(cmd)
        return sp.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    monkeypatch.setenv("CURATOR_GH_CMD", "ssh -o BatchMode=yes user@host gh")
    monkeypatch.setattr(landing_mod.subprocess, "run", fake_run)
    result = landing_mod.read_github("/repos/JMiahMan1/alpaca/actions/runs?per_page=30")
    assert result == {"ok": True}
    assert seen == [["ssh", "-o", "BatchMode=yes", "user@host", "gh", "api", "'/repos/JMiahMan1/alpaca/actions/runs?per_page=30'"]]


def test_read_github_uses_local_gh_when_available(monkeypatch):
    import subprocess as sp

    from curator import landing as landing_mod

    seen = []

    def fake_run(cmd, **_kw):
        seen.append(cmd)
        return sp.CompletedProcess(cmd, 0, stdout='{"workflow_runs": []}', stderr="")

    monkeypatch.delenv("CURATOR_GH_CMD", raising=False)
    monkeypatch.setattr(landing_mod.shutil, "which", lambda name: "/usr/local/bin/gh" if name == "gh" else None)
    monkeypatch.setattr(landing_mod.subprocess, "run", fake_run)
    result = landing_mod.read_github("/repos/JMiahMan1/alpaca/actions/runs?per_page=5")
    assert result == {"workflow_runs": []}
    assert seen == [["/usr/local/bin/gh", "api", "/repos/JMiahMan1/alpaca/actions/runs?per_page=5"]]
