"""A job is judged by its own changes, not by what it merged in. Real git, no mocks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from curator.harness import subprocess_runner
from curator.reviewer import collect_review_context
from curator.supervisor import GitRepo


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=folder, capture_output=True, text=True, check=True,
    ).stdout.strip()


def _commit(folder: Path, name: str, text: str = "x\n") -> str:
    (folder / name).write_text(text)
    _git(folder, "add", "-A")
    _git(folder, "commit", "-qm", f"add {name}")
    return _git(folder, "rev-parse", "HEAD")


class Repo:
    """A main repository called ``trunk`` and a job's clone of it."""

    def __init__(self, root: Path, remote_head: bool) -> None:
        self.origin, self.job = root / "origin", root / "job"
        _git(root, "init", "-q", "-b", "trunk", str(self.origin))
        self.start = _commit(self.origin, "start.txt")
        # Another job's branch: near, but never the branch this work goes to.
        _git(self.origin, "branch", "curator/other")
        _git(root, "clone", "-q", str(self.origin), str(self.job))
        if not remote_head:
            _git(self.job, "remote", "set-head", "origin", "-d")
        _git(self.job, "checkout", "-q", "--no-track", "-b", "curator/mine")

    def main_moves(self, name: str, text: str = "x\n") -> None:
        _commit(self.origin, name, text)
        _git(self.job, "fetch", "-q")

    def merge_main(self) -> None:
        _git(self.job, "merge", "-q", "--no-edit", "origin/trunk")

    def seen(self, base: str) -> list[str]:
        return GitRepo(str(self.job), subprocess_runner).changed_paths(base)

    def commits(self, base: str) -> int:
        return len(GitRepo(str(self.job), subprocess_runner).commits_since(base))


@pytest.fixture(params=[True, False], ids=["remote-head", "no-remote-head"])
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Repo:
    return Repo(tmp_path, request.param)


def test_nothing_merged_shows_the_job(repo: Repo) -> None:
    _commit(repo.job, "mine.txt")
    repo.main_moves("theirs.txt")
    assert (repo.seen(repo.start), repo.commits(repo.start)) == (["mine.txt"], 1)


def test_merged_main_is_not_the_jobs(repo: Repo) -> None:
    _commit(repo.job, "mine.txt")
    repo.main_moves("theirs.txt")
    repo.merge_main()
    repo.main_moves("later.txt")
    assert (repo.seen(repo.start), repo.commits(repo.start)) == (["mine.txt"], 1)


def test_continued_job_that_merges_main(repo: Repo) -> None:
    """The start commit is on the job's own branch, not on main."""
    base = _commit(repo.job, "earlier.txt")
    repo.main_moves("theirs.txt")
    repo.merge_main()
    _commit(repo.job, "mine.txt")
    assert (repo.seen(base), repo.commits(base)) == (["mine.txt"], 1)


def test_only_a_merge_is_no_work_of_its_own(repo: Repo) -> None:
    base = _commit(repo.job, "earlier.txt")
    repo.main_moves("theirs.txt")
    repo.merge_main()
    assert (repo.seen(base), repo.commits(base)) == ([], 0)


def test_continued_job_with_a_conflict_never_shows_main(repo: Repo) -> None:
    base = _commit(repo.job, "both.txt", "ours\n")
    repo.main_moves("both.txt", "theirs\n")
    repo.main_moves("theirs.txt")
    subprocess.run(["git", "merge", "-q", "origin/trunk"], cwd=repo.job, capture_output=True, check=False)
    _commit(repo.job, "both.txt", "settled\n")
    assert repo.seen(base) == ["both.txt"]


def test_rebased_job(repo: Repo) -> None:
    base = _commit(repo.job, "earlier.txt")
    _commit(repo.job, "mine.txt")
    repo.main_moves("theirs.txt")
    _git(repo.job, "rebase", "-q", "origin/trunk")
    assert "theirs.txt" not in repo.seen(base)
    assert "mine.txt" in repo.seen(base)


def test_work_already_on_main_still_shows(repo: Repo) -> None:
    _commit(repo.job, "mine.txt")
    _git(repo.origin, "pull", "-q", "--no-edit", str(repo.job), "curator/mine")
    _git(repo.job, "fetch", "-q")
    assert (repo.seen(repo.start), repo.commits(repo.start)) == (["mine.txt"], 1)


def test_no_remote(tmp_path: Path) -> None:
    repo = Repo(tmp_path, True)
    _git(repo.job, "remote", "remove", "origin")
    _commit(repo.job, "mine.txt")
    assert (repo.seen(repo.start), repo.commits(repo.start)) == (["mine.txt"], 1)


def test_the_reviewer_reads_only_the_jobs_changes(repo: Repo, tmp_path: Path) -> None:
    base = _commit(repo.job, "earlier.txt")
    repo.main_moves("theirs.txt")
    repo.merge_main()
    head = _commit(repo.job, "mine.txt")
    context = collect_review_context(str(repo.job), base, str(tmp_path / "none.md"), commit_sha=head)
    assert "mine.txt" in context["diff"]
    assert "theirs.txt" not in context["diff"] + context["log"]
    assert "add mine.txt" in context["log"]
