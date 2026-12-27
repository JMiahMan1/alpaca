"""Conservative merged-worktree cleanup (hermetic, local git repos only)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store, iso_to_epoch, utc_now_iso
from curator.worktree_cleanup import (
    DEFAULT_CANCELLED_GRACE_S,
    cleanup_cancelled_worktrees,
    cleanup_merged_worktrees,
)
from tests.curator_fakes import FakeHarness


def git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )


def init_repo(path: Path, *, branch: str = "main") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-b", branch)
    git(path, "config", "user.email", "test@example.com")
    git(path, "config", "user.name", "Test User")
    (path / "README.md").write_text("base\n", encoding="utf-8")
    git(path, "add", "README.md")
    git(path, "commit", "-m", "init")
    return path


def add_worktree(repo: Path, worktree: Path, branch: str) -> Path:
    git(repo, "worktree", "add", "-b", branch, str(worktree))
    return worktree


def commit_file(repo: Path, name: str, content: str, message: str) -> str:
    (repo / name).write_text(content, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def make_job(store: Store, *, worktree: str, state: str, updated_at: str, title: str = "job") -> str:
    job_id = f"job_{abs(hash((worktree, state, updated_at, title))) & 0xFFFFFFFF:x}"
    store.execute(
        "INSERT INTO jobs (id, title, brief_path, worktree, branch, harness, state, priority, lane, kind,"
        " branch_generation, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            job_id,
            title,
            "/tmp/brief.md",
            worktree,
            "curator/test",
            "opencode",
            state,
            3,
            3,
            "backend_agentic",
            1,
            updated_at,
            updated_at,
        ),
    )
    return job_id


def seed_review(store: Store, job_id: str, decision: str) -> None:
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at) VALUES (?,?,?,?,?)",
        (job_id, 1, decision, json.dumps({"note": "ok"}), utc_now_iso()),
    )


def test_cleanup_removes_merged_worktree_and_curator_branch(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-merged", "curator/merged")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/merged", "-m", "merge curator branch")
    job_id = make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")
    seed_review(store, job_id, "accepted")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    assert any(r["path"] == str(wt.resolve()) or r["path"] == str(wt) for r in result["removed"])
    assert not wt.exists()
    branches = git(repo, "branch", "--list", "curator/merged").stdout.strip()
    assert branches == ""
    store.close()


def test_cleanup_dry_run_does_not_remove(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-dry", "curator/dry")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/dry", "-m", "merge curator branch")
    job_id = make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")
    seed_review(store, job_id, "accepted_with_fixes")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0, dry_run=True)

    assert result["dry_run"] is True
    assert any(r["path"] in {str(wt), str(wt.resolve())} for r in result["removed"])
    assert wt.exists()
    branches = git(repo, "branch", "--list", "curator/dry").stdout.strip()
    assert "curator/dry" in branches
    store.close()


def test_cleanup_skips_dirty_worktree(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-dirty", "curator/dirty")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/dirty", "-m", "merge curator branch")
    (wt / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    job_id = make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")
    seed_review(store, job_id, "accepted")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    assert wt.exists()
    assert any(s["path"] in {str(wt), str(wt.resolve())} and "dirty" in s["reason"] for s in result["skipped"])
    store.close()


def test_cleanup_skips_unmerged_worktree(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-unmerged", "curator/unmerged")
    commit_file(wt, "x.txt", "x\n", "unmerged change")
    job_id = make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")
    seed_review(store, job_id, "accepted")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    assert wt.exists()
    assert any(s["path"] in {str(wt), str(wt.resolve())} and "not merged" in s["reason"].lower() for s in result["skipped"])
    store.close()


def test_cleanup_skips_active_and_needs_human_worktrees(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt_active = add_worktree(repo, tmp_path / "repo-wt-active", "curator/active")
    commit_file(wt_active, "a.txt", "a\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/active", "-m", "merge active")
    make_job(store, worktree=str(wt_active), state="running", updated_at="2000-01-01T00:00:00+00:00")

    wt_human = add_worktree(repo, tmp_path / "repo-wt-human", "curator/human")
    commit_file(wt_human, "b.txt", "b\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/human", "-m", "merge human")
    make_job(store, worktree=str(wt_human), state="needs_human", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    assert wt_active.exists()
    assert wt_human.exists()
    reasons = {s["path"]: s["reason"] for s in result["skipped"]}
    assert str(wt_active) in reasons or str(wt_active.resolve()) in reasons
    assert str(wt_human) in reasons or str(wt_human.resolve()) in reasons
    store.close()


def test_cleanup_skips_when_other_worktree_gitdir_points_into_candidate(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-parent", "curator/parent")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/parent", "-m", "merge parent")
    job_id = make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")
    seed_review(store, job_id, "committed_and_pushed")

    # Simulate another worktree whose .git file points into the candidate directory.
    other = tmp_path / "repo-wt-child"
    other.mkdir()
    target_gitdir = wt / "fake-gitdir-inside-candidate"
    target_gitdir.mkdir(parents=True, exist_ok=True)
    (other / ".git").write_text(f"gitdir: {target_gitdir}\n", encoding="utf-8")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    assert wt.exists()
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "referenced by other worktree" in s["reason"]
        for s in result["skipped"]
    )
    store.close()


def test_cleanup_never_deletes_protected_branch_name(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo", branch="main")
    # Create a linked worktree on a non-curator branch name (simulate odd case) by hand.
    wt = tmp_path / "repo-wt-mainlike"
    # Make a real linked worktree but then force branch name check via protected list logic.
    add_worktree(repo, wt, "curator/tmp-branch")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/tmp-branch", "-m", "merge tmp")
    # Rename branch to a protected name? Easier: create a worktree on 'main' is impossible since main is checked out.
    # Instead verify protected logic by calling helper directly.
    from curator.worktree_cleanup import _delete_branch_if_safe

    for name in ("main", "master", "microservices"):
        deleted, reason = _delete_branch_if_safe(repo, name)
        assert deleted is False
        assert "protected" in reason
    store.close()


def test_cleanup_endpoint_dry_run(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-endpoint", "curator/endpoint")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/endpoint", "-m", "merge endpoint")
    job_id = make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")
    seed_review(store, job_id, "accepted")

    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    client = TestClient(create_app(api))

    response = client.post("/api/worktrees/cleanup", json={"dry_run": True, "roots": [str(tmp_path)]})

    assert response.status_code == 200
    body = response.json()
    assert body["dry_run"] is True
    assert any(r["path"] in {str(wt), str(wt.resolve())} for r in body["removed"])
    assert wt.exists()
    store.close()


def test_cleanup_saves_uncommitted_rejected_work_on_a_keep_branch(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-keep", "curator/rejected-work")
    commit_file(wt, "x.txt", "x\n", "rejected change")
    (wt / "dirty.txt").write_text("never committed\n", encoding="utf-8")
    job_id = make_job(store, worktree=str(wt), state="rejected", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    # The uncommitted work is never deleted: it lives on a keep/ branch now.
    keep_branch = f"keep/rejected-{job_id}"
    branches = git(repo, "branch", "--list", keep_branch).stdout.strip()
    assert keep_branch in branches
    saved = git(repo, "show", f"{keep_branch}:dirty.txt").stdout
    assert saved == "never committed\n"
    # The worktree is back on its own branch, clean; the save is recorded.
    assert not (wt / "dirty.txt").exists()
    head_branch = git(wt, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    assert head_branch == "curator/rejected-work"
    # The rejected job's worktree is never removed while the job stands.
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "rejected" in s["reason"]
        for s in result["skipped"]
    )
    events = [e["type"] for e in store.events(job_id)]
    assert "KEEP_SAVED" in events
    row = store.fetchone("SELECT work_kept_json FROM jobs WHERE id=?", (job_id,))
    snapshot = json.loads(str(row["work_kept_json"]))
    assert snapshot["saved_on"] == keep_branch
    assert snapshot["uncommitted"] == []
    store.close()


def test_cleanup_dry_run_reports_the_keep_save_without_doing_it(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-keep-dry", "curator/rejected-dry")
    commit_file(wt, "x.txt", "x\n", "rejected change")
    (wt / "dirty.txt").write_text("never committed\n", encoding="utf-8")
    job_id = make_job(store, worktree=str(wt), state="rejected", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0, dry_run=True)

    assert (wt / "dirty.txt").exists()
    branches = git(repo, "branch", "--list", f"keep/rejected-{job_id}").stdout.strip()
    assert branches == ""
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "keep/ branch" in s["reason"]
        for s in result["skipped"]
    )
    store.close()


def test_cleanup_keeps_uncommitted_rejected_work_when_the_worktree_stays(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-keep-stays", "curator/rejected-stays")
    commit_file(wt, "x.txt", "x\n", "unmerged rejected change")
    (wt / "dirty.txt").write_text("never committed\n", encoding="utf-8")
    job_id = make_job(store, worktree=str(wt), state="rejected", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    # Unmerged: the worktree stays, but the uncommitted work is saved anyway.
    assert wt.exists()
    keep_branch = f"keep/rejected-{job_id}"
    branches = git(repo, "branch", "--list", keep_branch).stdout.strip()
    assert keep_branch in branches
    saved = git(repo, "show", f"{keep_branch}:dirty.txt").stdout
    assert saved == "never committed\n"
    assert not (wt / "dirty.txt").exists()
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "rejected" in s["reason"]
        for s in result["skipped"]
    )
    store.close()


def test_cleanup_does_not_save_for_a_non_rejected_dirty_worktree(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-nokeep", "curator/no-keep")
    commit_file(wt, "x.txt", "x\n", "merged change")
    git(repo, "merge", "--no-ff", "curator/no-keep", "-m", "merge no keep")
    (wt / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    make_job(store, worktree=str(wt), state="done", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_merged_worktrees(store, [tmp_path], grace_s=0)

    assert (wt / "dirty.txt").exists()
    keep_branches = git(repo, "branch", "--list", "keep/*").stdout.strip()
    assert keep_branches == ""
    assert any(s["path"] in {str(wt), str(wt.resolve())} and "dirty" in s["reason"] for s in result["skipped"])
    store.close()


def test_cleanup_cancelled_puts_folder_away_and_keeps_work_via_ref(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-cancelled", "curator/cancelled-folder")
    commit_file(wt, "tracked.txt", "tracked\n", "initial")
    (wt / "untracked.txt").write_text("never committed\n", encoding="utf-8")
    (wt / "tracked.txt").write_text("modified\n", encoding="utf-8")
    job_id = make_job(store, worktree=str(wt), state="cancelled", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=0)

    assert any(r["path"] in {str(wt), str(wt.resolve())} for r in result["removed"])
    # Folder and branch are gone.
    assert not wt.exists()
    branches = git(repo, "branch", "--list", "curator/cancelled-folder").stdout.strip()
    assert branches == ""
    # refs/keep/<folder name> points at a commit holding all the work.
    keep_ref = f"refs/keep/{wt.name}"
    assert git(repo, "rev-parse", "--verify", "--quiet", keep_ref).returncode == 0
    # The work is found again through the ref.
    recovery = tmp_path / "recovery"
    git(repo, "worktree", "add", str(recovery), keep_ref)
    assert (recovery / "untracked.txt").read_text(encoding="utf-8") == "never committed\n"
    assert (recovery / "tracked.txt").read_text(encoding="utf-8") == "modified\n"
    git(repo, "worktree", "remove", "--force", str(recovery))
    git(repo, "worktree", "prune")
    # Event recorded on the job with the ref.
    events = [e["type"] for e in store.events(job_id)]
    assert "WORKTREE_PUT_AWAY" in events
    row = store.fetchone(
        "SELECT payload_json FROM job_events WHERE job_id=? AND type='WORKTREE_PUT_AWAY'", (job_id,)
    )
    payload = json.loads(str(row["payload_json"]))
    assert payload["keep_ref"] == keep_ref
    assert payload["commit_sha"] == git(repo, "rev-parse", keep_ref).stdout.strip()
    assert payload["folder"] == wt.name
    store.close()


def test_cleanup_cancelled_skips_too_young(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-young", "curator/young")
    commit_file(wt, "x.txt", "x\n", "initial")
    job_id = make_job(store, worktree=str(wt), state="cancelled", updated_at="2026-12-25T00:00:00+00:00")
    # Newest ended one hour ago; the three-day grace has not elapsed.
    updated = iso_to_epoch("2026-12-25T00:00:00+00:00")
    assert updated is not None
    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=DEFAULT_CANCELLED_GRACE_S, now=updated + 3600)

    assert wt.exists()
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "grace" in s["reason"]
        for s in result["skipped"]
    )
    events = [e["type"] for e in store.events(job_id)]
    assert "WORKTREE_PUT_AWAY" not in events
    store.close()


def test_cleanup_cancelled_skips_active_job_beside_cancelled(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-mixed", "curator/mixed")
    commit_file(wt, "x.txt", "x\n", "initial")
    make_job(store, worktree=str(wt), state="cancelled", updated_at="2000-01-01T00:00:00+00:00")
    make_job(store, worktree=str(wt), state="running", updated_at="2000-01-01T00:00:00+00:00")

    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=0)

    assert wt.exists()
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "not every job cancelled" in s["reason"]
        for s in result["skipped"]
    )
    store.close()


def test_cleanup_cancelled_skips_when_keep_ref_cannot_be_written(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-noref", "curator/noref")
    commit_file(wt, "x.txt", "x\n", "initial")
    job_id = make_job(store, worktree=str(wt), state="cancelled", updated_at="2000-01-01T00:00:00+00:00")
    # refs/keep as a plain file cannot hold refs/keep/<name>.
    (repo / ".git" / "refs" / "keep").write_text("not a directory\n", encoding="utf-8")

    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=0)

    assert wt.exists()
    assert any(
        s["path"] in {str(wt), str(wt.resolve())} and "keep ref write failed" in s["reason"]
        for s in result["skipped"]
    )
    # No put-away event was recorded since nothing was put away.
    events = [e["type"] for e in store.events(job_id)]
    assert "WORKTREE_PUT_AWAY" not in events
    store.close()


def test_cleanup_cancelled_numbers_a_taken_keep_name_and_never_moves_older(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-taken", "curator/taken")
    commit_file(wt, "x.txt", "x\n", "initial")
    job_id = make_job(store, worktree=str(wt), state="cancelled", updated_at="2000-01-01T00:00:00+00:00")
    keep_ref = f"refs/keep/{wt.name}"
    other_sha = commit_file(repo, "other.txt", "other\n", "other commit")
    git(repo, "update-ref", keep_ref, other_sha)

    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=0)

    assert any(r["path"] in {str(wt), str(wt.resolve())} for r in result["removed"])
    assert not wt.exists()
    # Older ref never moved.
    assert git(repo, "rev-parse", keep_ref).stdout.strip() == other_sha
    # New ref gets a number.
    numbered = f"refs/keep/{wt.name}-2"
    assert git(repo, "rev-parse", "--verify", "--quiet", numbered).returncode == 0
    events = [e["type"] for e in store.events(job_id)]
    assert "WORKTREE_PUT_AWAY" in events
    store.close()


def test_cleanup_cancelled_reuses_existing_keep_ref_when_head_matches(tmp_path: Path):
    # A keep ref that already points at the worktree's HEAD (e.g. left behind by
    # a previous failed removal) must be reused, not renumbered, so retries do
    # not allocate a new ref each sweep.
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-reuse", "curator/reuse")
    commit_file(wt, "x.txt", "x\n", "initial")
    head = git(wt, "rev-parse", "HEAD").stdout.strip()
    job_id = make_job(store, worktree=str(wt), state="cancelled", updated_at="2000-01-01T00:00:00+00:00")
    keep_ref = f"refs/keep/{wt.name}"
    git(repo, "update-ref", keep_ref, head)

    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=0)

    assert any(r["path"] in {str(wt), str(wt.resolve())} for r in result["removed"])
    assert not wt.exists()
    # The existing ref was reused (never moved) and no numbered ref was added.
    assert git(repo, "rev-parse", keep_ref).stdout.strip() == head
    numbered = f"refs/keep/{wt.name}-2"
    ref_check = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", numbered],
        capture_output=True,
        text=True,
    )
    assert ref_check.returncode != 0
    events = [e["type"] for e in store.events(job_id)]
    assert "WORKTREE_PUT_AWAY" in events
    payload = json.loads(
        str(
            store.fetchone(
                "SELECT payload_json FROM job_events WHERE job_id=? AND type='WORKTREE_PUT_AWAY'",
                (job_id,),
            )["payload_json"]
        )
    )
    assert payload["keep_ref"] == keep_ref
    assert payload["commit_sha"] == head
    store.close()


def test_cleanup_cancelled_dry_run_changes_nothing(tmp_path: Path):
    store = Store(tmp_path / "curator.db")
    repo = init_repo(tmp_path / "repo")
    wt = add_worktree(repo, tmp_path / "repo-wt-dry-cancelled", "curator/dry-cancelled")
    commit_file(wt, "x.txt", "x\n", "initial")
    (wt / "dirty.txt").write_text("never committed\n", encoding="utf-8")
    job_id = make_job(store, worktree=str(wt), state="cancelled", updated_at="2000-01-01T00:00:00+00:00")
    head_before = git(wt, "rev-parse", "HEAD").stdout.strip()

    result = cleanup_cancelled_worktrees(store, [tmp_path], grace_s=0, dry_run=True)

    assert result["dry_run"] is True
    assert wt.exists()
    assert (wt / "dirty.txt").exists()
    # No commit was made: HEAD is unchanged.
    assert git(wt, "rev-parse", "HEAD").stdout.strip() == head_before
    keep_ref = f"refs/keep/{wt.name}"
    ref_check = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", keep_ref],
        capture_output=True,
        text=True,
    )
    assert ref_check.returncode != 0
    branches = git(repo, "branch", "--list", "curator/dry-cancelled").stdout.strip()
    assert "curator/dry-cancelled" in branches
    events = [e["type"] for e in store.events(job_id)]
    assert "WORKTREE_PUT_AWAY" not in events
    store.close()
