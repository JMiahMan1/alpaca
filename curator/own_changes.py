"""What a job changed itself, without what it merged in from the main branch.

A job is compared with the commit it started from. When it merges the main
branch on the way, a plain diff from that commit also holds everybody else's
work, and the job was blamed for it (Dec 2026: "half_copied_block" for code
that was already merged). The comparison point here is the start commit plus
whatever came in from the main branch.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

#: Runs one git command; the output, or None when git failed.
Git = Callable[..., "str | None"]


_TRUNK_BRANCHES = (
    "origin/main",
    "origin/master",
    "origin/microservices",
    "origin/develop",
    "origin/dev",
)
_NON_TRUNK_PREFIXES = (
    "origin/curator/",
    "origin/feat/",
    "origin/fix/",
    "origin/docs/",
    "origin/chore/",
    "origin/refactor/",
    "origin/test/",
)


def upstream_branch(git: Git, head: str) -> str | None:
    """The remote branch this work goes to: the remote's default, else the nearest trunk branch."""
    default = (git("symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD") or "").strip()
    if default and git("rev-parse", "--verify", "--quiet", f"{default}^{{commit}}"):
        return default
    own = (git("rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    listed = (git("for-each-ref", "--format=%(refname:short)", f"--no-contains={head}", "refs/remotes/origin/") or "").split()

    def _nearest(candidates: list[str]) -> str | None:
        nearest: tuple[int, str] | None = None
        for branch in candidates:
            count = (git("rev-list", "--count", f"{branch}..{head}") or "").strip()
            if count.isdigit() and (nearest is None or (int(count), branch) < nearest):
                nearest = (int(count), branch)
        return nearest[1] if nearest else None

    skip_self = {"origin", f"origin/{own}"}
    trunks = [b for b in listed if b in _TRUNK_BRANCHES and b not in skip_self]
    if trunks:
        return _nearest(trunks)
    # No well-known trunk branch found: avoid picking other jobs' or feature branches.
    others = [b for b in listed if b not in skip_self and not b.startswith(_NON_TRUNK_PREFIXES)]
    if others:
        return _nearest(others)
    legacy = [b for b in listed if b not in skip_self and not b.startswith("origin/curator/")]
    return _nearest(legacy)


def comparison_point(git: Git, base_sha: str, target: str = "HEAD") -> str:
    """A commit or tree to diff against, so that only the job's own changes show."""
    head = (git("rev-parse", "--verify", "--quiet", f"{target}^{{commit}}") or "").strip()
    if not base_sha or not head:
        return base_sha
    branch = upstream_branch(git, head)
    merged = (git("merge-base", branch, head) or "").strip() if branch else ""
    if not merged or merged == head:
        return base_sha  # no main branch, or it already holds this work
    if git("merge-base", "--is-ancestor", merged, base_sha) is not None:
        return base_sha  # nothing came in since the start
    if git("merge-base", "--is-ancestor", base_sha, merged) is not None:
        return merged
    if git("merge-base", "--is-ancestor", base_sha, head) is None:
        return merged  # rebased: the start commit is no longer in the history
    # A continued job: its start commit is on its own branch, so neither side
    # holds the other. The two together are the point to compare with.
    tree = (git("merge-tree", "--write-tree", base_sha, merged) or "").split()
    return tree[0] if tree else merged


def own_commits(git: Git, base_sha: str, target: str = "HEAD") -> list[str]:
    """The job's own commits, newest first: no merges, nothing from the main branch."""
    head = (git("rev-parse", "--verify", "--quiet", f"{target}^{{commit}}") or "").strip()
    if not base_sha or not head:
        return []
    args = ["rev-list", "--no-merges", head, f"^{base_sha}"]
    branch = upstream_branch(git, head)
    if branch and git("merge-base", "--is-ancestor", head, branch) is None:
        args.append(f"^{branch}")
    return (git(*args) or "").split()


def branch_has_own_commits_vs_base(git: Git, target: str = "HEAD") -> bool:
    """True when ``target`` has commits compared with the upstream base branch.

    Used for a job that merged a branch instead of making its own commits on
    top of ``base_sha``: the work exists, just not as non-merge commits since
    ``base_sha``.
    """
    head = (git("rev-parse", "--verify", "--quiet", f"{target}^{{commit}}") or "").strip()
    if not head:
        return False
    base = upstream_branch(git, head)
    if not base:
        return False
    count = (git("rev-list", "--count", f"{base}..{target}") or "").strip()
    return count.isdigit() and int(count) > 0


def project_from_worktree(worktree: str) -> str | None:
    """The repository name a worktree belongs to, or None when unknown.

    Two worktrees of one repository share its git common directory, so
    ``SharedLLM-tf-1`` and ``SharedLLM-mail-setup`` both resolve to the
    project they came from instead of being two projects by folder name.
    Runs its own git because callers here (job creation) hold no git runner.
    """
    if not worktree:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", worktree, "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True, errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    common = result.stdout.strip()
    if not common:
        return None
    path = Path(common)
    if not path.is_absolute():
        path = (Path(worktree) / path).resolve()
    name = path.parent.name if path.name == ".git" else path.name
    return name or None
