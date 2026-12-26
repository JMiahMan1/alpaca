"""Automatic cleanup of merged Curator worktrees and their curator/* branches.

This is conservative: a worktree is removed only when every safety check
passes, so dirty or unmerged work is never lost and active jobs are never
disturbed. Used by the periodic sweep and the manual cleanup endpoint.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .harness import canonical
from .store import Store, iso_to_epoch

log = logging.getLogger("curator.worktree_cleanup")

DEFAULT_GRACE_S = 300
GRACE_ENV = "CURATOR_WORKTREE_CLEANUP_GRACE_S"

# A cancelled job's folder is put away once every job on it is cancelled and
# the newest one ended more than this long ago (three days by default).
DEFAULT_CANCELLED_GRACE_S = 3 * 24 * 60 * 60
CANCELLED_GRACE_ENV = "CURATOR_CANCELLED_WORKTREE_GRACE_S"

# States that mean a job is still occupying or waiting on its worktree.
ACTIVE_JOB_STATES = frozenset({"queued", "running", "cancelling", "awaiting_review", "needs_human"})

# Review decisions that count as "accepted" for the superseded/cherry-picked path.
ACCEPTED_REVIEW_DECISIONS = frozenset({"accepted", "accepted_with_fixes", "committed_and_pushed"})

# Branches that must never be deleted automatically.
PROTECTED_BRANCHES = frozenset({"main", "master", "microservices"})


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str


def _run_git(args: list[str], *, cwd: str | Path | None = None, timeout: float = 30.0) -> CmdResult:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True, errors="replace",
            timeout=timeout,
            check=False,
        )
        return CmdResult(proc.returncode, proc.stdout or "", proc.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return CmdResult(1, "", str(exc))


def cleanup_grace_s() -> int:
    raw = os.environ.get(GRACE_ENV, "").strip()
    if not raw:
        return DEFAULT_GRACE_S
    try:
        value = int(raw)
    except ValueError:
        log.warning("%s=%r is not an integer; using %s", GRACE_ENV, raw, DEFAULT_GRACE_S)
        return DEFAULT_GRACE_S
    return max(0, value)


def cancelled_grace_s() -> int:
    """Grace in seconds before a fully-cancelled folder is put away.

    Same style as :func:`cleanup_grace_s`: ``CURATOR_CANCELLED_WORKTREE_GRACE_S``
    overrides the three-day default; anything that is not an integer falls back
    to the default.
    """
    raw = os.environ.get(CANCELLED_GRACE_ENV, "").strip()
    if not raw:
        return DEFAULT_CANCELLED_GRACE_S
    try:
        value = int(raw)
    except ValueError:
        log.warning("%s=%r is not an integer; using %s", CANCELLED_GRACE_ENV, raw, DEFAULT_CANCELLED_GRACE_S)
        return DEFAULT_CANCELLED_GRACE_S
    return max(0, value)


def _is_linked_worktree(path: Path) -> bool:
    """True only for a git linked worktree (a .git file), never a base repo."""
    git_entry = path / ".git"
    # A linked worktree has .git as a file pointing at the main repo's
    # worktrees metadata. A base repo has .git as a directory.
    return git_entry.is_file()


def _is_git_dir(path: Path) -> bool:
    git_entry = path / ".git"
    return git_entry.is_dir() or git_entry.is_file()


def discover_candidate_worktrees(roots: list[Path]) -> list[Path]:
    """Child linked worktrees under roots, skipping hidden/non-git/base repos."""
    found: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        try:
            root = root.resolve()
        except OSError:
            continue
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            name = child.name
            if name.startswith("."):
                continue
            try:
                if not child.is_dir():
                    continue
            except OSError:
                continue
            if not _is_linked_worktree(child):
                # Skips base repos (.git directory), non-git dirs, and anything else.
                continue
            key = canonical(str(child))
            if key in seen:
                continue
            seen.add(key)
            found.append(child)
    return found


def _base_repo_for_worktree(worktree: Path) -> Path | None:
    """Resolve the base repository that owns this linked worktree."""
    common = _run_git(["-C", str(worktree), "rev-parse", "--git-common-dir"])
    if common.returncode != 0:
        return None
    raw = common.stdout.strip()
    if not raw:
        return None
    common_path = Path(raw)
    common_path = (worktree / common_path).resolve() if not common_path.is_absolute() else common_path.resolve()
    # common dir is usually <base>/.git; the base repo is its parent.
    if common_path.name == ".git":
        return common_path.parent
    # In some layouts (bare-ish or unusual), fall back to --show-toplevel of common.
    return common_path.parent


def _worktree_branch(worktree: Path) -> str | None:
    res = _run_git(["-C", str(worktree), "rev-parse", "--abbrev-ref", "HEAD"])
    if res.returncode != 0:
        return None
    branch = res.stdout.strip()
    if not branch or branch == "HEAD":
        return None
    return branch


def _head_sha(worktree: Path) -> str | None:
    res = _run_git(["-C", str(worktree), "rev-parse", "HEAD"])
    if res.returncode != 0:
        return None
    sha = res.stdout.strip()
    return sha or None


def _is_dirty(worktree: Path) -> bool:
    res = _run_git(["-C", str(worktree), "status", "--porcelain"])
    if res.returncode != 0:
        # Unknown status is unsafe to delete.
        return True
    return bool(res.stdout.strip())


def _jobs_for_worktree(store: Store, worktree: Path) -> list[dict[str, Any]]:
    target = canonical(str(worktree))
    rows = store.fetchall(
        "SELECT id, worktree, state, updated_at, created_at, kind, brief_path FROM jobs ORDER BY updated_at DESC"
    )
    matched: list[dict[str, Any]] = []
    for row in rows:
        wt = row.get("worktree") or ""
        if wt and canonical(str(wt)) == target:
            matched.append(dict(row))
    return matched


def _newest_job(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not jobs:
        return None
    # rows already ordered by updated_at DESC, but be explicit/robust.
    def key(row: dict[str, Any]) -> str:
        return str(row.get("updated_at") or row.get("created_at") or "")
    return max(jobs, key=key)


def _job_updated_epoch(job: dict[str, Any]) -> float | None:
    for key in ("updated_at", "created_at"):
        raw = job.get(key)
        if not raw:
            continue
        ts = iso_to_epoch(str(raw))
        if ts is not None:
            return ts
    return None


def _grace_elapsed(newest: dict[str, Any] | None, grace_s: int, *, now: float | None = None) -> bool:
    if grace_s <= 0:
        return True
    if newest is None:
        return True
    updated = _job_updated_epoch(newest)
    if updated is None:
        # Unknown age is unsafe to delete.
        return False
    now_ts = time.time() if now is None else now
    return (now_ts - updated) >= grace_s


def _list_worktrees(base_repo: Path) -> list[dict[str, str]]:
    res = _run_git(["-C", str(base_repo), "worktree", "list", "--porcelain"])
    if res.returncode != 0:
        return []
    entries: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if not line.strip():
            if current:
                entries.append(current)
                current = {}
            continue
        if line.startswith("worktree "):
            current["worktree"] = line[len("worktree "):].strip()
        elif line.startswith("HEAD "):
            current["head"] = line[len("HEAD "):].strip()
        elif line.startswith("branch "):
            current["branch"] = line[len("branch "):].strip()
        elif line == "detached":
            current["detached"] = "1"
    if current:
        entries.append(current)
    return entries


def _gitdir_points_into(candidate: Path, other_worktree: Path) -> bool:
    """True if other_worktree's .git gitdir reference resolves inside candidate."""
    git_entry = other_worktree / ".git"
    try:
        if not git_entry.is_file():
            return False
        raw = git_entry.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if not raw.lower().startswith("gitdir:"):
        return False
    target = raw.split(":", 1)[1].strip()
    if not target:
        return False
    target_path = Path(target)
    target_path = (other_worktree / target_path).resolve() if not target_path.is_absolute() else target_path.resolve()
    try:
        cand = candidate.resolve()
    except OSError:
        cand = candidate
    try:
        target_path.relative_to(cand)
        return True
    except ValueError:
        return False


def _other_worktree_references(candidate: Path, base_repo: Path) -> str | None:
    """Reason string if any other worktree's .git gitdir points into candidate."""
    try:
        cand = candidate.resolve()
    except OSError:
        cand = candidate
    for entry in _list_worktrees(base_repo):
        other = entry.get("worktree")
        if not other:
            continue
        try:
            other_path = Path(other).resolve()
        except OSError:
            other_path = Path(other)
        if other_path == cand:
            continue
        if _gitdir_points_into(candidate, other_path):
            return f"referenced by other worktree {other}"
    # Fallback: scan common sibling dirs for .git files pointing into candidate.
    # This catches worktrees not registered in the base repo's list but still linked.
    for root in [candidate.parent, base_repo.parent]:
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if not child.is_dir():
                    continue
                other_path = child.resolve()
            except OSError:
                continue
            if other_path == cand:
                continue
            git_entry = child / ".git"
            if not git_entry.exists() or not git_entry.is_file():
                continue
            if _gitdir_points_into(candidate, child):
                return f"referenced by other worktree {child}"
    return None


def _default_refs(base_repo: Path) -> list[str]:
    refs: list[str] = []
    # Preferred explicit refs in order.
    for name in ("origin/microservices", "origin/main", "microservices", "main"):
        res = _run_git(["-C", str(base_repo), "rev-parse", "--verify", "--quiet", name])
        if res.returncode == 0 and res.stdout.strip():
            refs.append(name)
    # Base repo HEAD as fallback (resolved to SHA so it is unambiguous when
    # evaluated from inside another worktree).
    head = _run_git(["-C", str(base_repo), "rev-parse", "--verify", "--quiet", "HEAD"])
    if head.returncode == 0 and head.stdout.strip():
        refs.append(head.stdout.strip())
    # Deduplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for ref in refs:
        if ref in seen:
            continue
        seen.add(ref)
        out.append(ref)
    return out


def _is_ancestor(worktree: Path, ref: str) -> bool:
    res = _run_git(["-C", str(worktree), "merge-base", "--is-ancestor", "HEAD", ref])
    return res.returncode == 0


def _commit_subjects(repo: Path, rev_range: str, *, limit: int = 400) -> list[str]:
    res = _run_git(["-C", str(repo), "log", "--format=%s", f"--max-count={limit}", rev_range])
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _subjects_present_in_ref(worktree: Path, ref: str, base_repo: Path) -> bool:
    # All commits in <ref>..HEAD present in <ref> by matching commit subject (last 400 commits).
    subjects = _commit_subjects(worktree, f"{ref}..HEAD", limit=400)
    if not subjects:
        # No commits ahead means nothing to verify as superseded; treat as not "superseded by subjects".
        return False
    ref_subjects = set(_commit_subjects(base_repo, ref, limit=400))
    if not ref_subjects:
        return False
    return all(subject in ref_subjects for subject in subjects)


def _latest_job_review_accepted(store: Store, job_id: str) -> bool:
    row = store.fetchone(
        "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC, created_at DESC LIMIT 1",
        (job_id,),
    )
    if row is None:
        return False
    return str(row.get("decision") or "") in ACCEPTED_REVIEW_DECISIONS


def _is_merged_or_superseded(worktree: Path, base_repo: Path, store: Store, jobs: list[dict[str, Any]]) -> tuple[bool, str]:
    refs = _default_refs(base_repo)
    if not refs:
        return False, "no base ref found"
    for ref in refs:
        if _is_ancestor(worktree, ref):
            return True, f"merged into {ref}"
    # Superseded/cherry-picked path.
    newest = _newest_job(jobs)
    if newest is None:
        return False, "no jobs for worktree"
    if str(newest.get("state") or "") != "done":
        return False, f"latest job state is {newest.get('state')!r}"
    if not _latest_job_review_accepted(store, str(newest.get("id") or "")):
        return False, "latest job review not accepted"
    for ref in refs:
        if _subjects_present_in_ref(worktree, ref, base_repo):
            return True, f"superseded into {ref} (subjects matched)"
    return False, "not merged or superseded into base ref"


def _remove_worktree(base_repo: Path, worktree: Path) -> tuple[bool, str]:
    res = _run_git(["-C", str(base_repo), "worktree", "remove", "--force", str(worktree)])
    if res.returncode != 0:
        # Fallback: try plain remove without --force (should already be clean), then prune.
        res2 = _run_git(["-C", str(base_repo), "worktree", "remove", str(worktree)])
        if res2.returncode != 0:
            return False, (res.stderr or res.stdout or res2.stderr or res2.stdout).strip() or "worktree remove failed"
    _run_git(["-C", str(base_repo), "worktree", "prune"])
    # If directory still exists (metadata removed but dir left), remove only if it's not a git dir.
    if worktree.exists() and not _is_git_dir(worktree):
        try:
            import shutil
            shutil.rmtree(worktree)
        except OSError:
            pass
    return True, "removed"


def _delete_branch_if_safe(base_repo: Path, branch: str | None) -> tuple[bool, str]:
    if not branch:
        return False, "no branch"
    if branch in PROTECTED_BRANCHES:
        return False, f"protected branch {branch}"
    if not branch.startswith("curator/"):
        return False, f"non-curator branch {branch}"
    # Never delete if it's currently checked out anywhere.
    for entry in _list_worktrees(base_repo):
        b = str(entry.get("branch") or "")
        if b.startswith("refs/heads/"):
            b = b[len("refs/heads/"):]
        if b == branch:
            return False, f"branch checked out at {entry.get('worktree')}"
    res = _run_git(["-C", str(base_repo), "branch", "-D", branch])
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip() or "branch delete failed"
    return True, "deleted"


def _candidate_base_repos(store: Store, roots: list[Path]) -> list[Path]:
    """Base repos that may know a job branch: from live worktrees and roots."""
    found: list[Path] = []
    seen: set[str] = set()

    def add(path: Path | None) -> None:
        if path is None:
            return
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen or not path.is_dir():
            return
        seen.add(key)
        found.append(path)

    # From any job worktree that still exists.
    rows = store.fetchall(
        "SELECT worktree FROM jobs WHERE worktree IS NOT NULL AND worktree<>''"
    )
    for row in rows:
        wt = Path(str(row["worktree"] or ""))
        if wt.is_dir():
            add(_base_repo_for_worktree(wt))

    # From roots themselves (a root may be a base repo) and their children.
    for root in roots:
        try:
            root = root.resolve()
        except OSError:
            continue
        if _is_git_dir(root):
            add(root)
            add(_base_repo_for_worktree(root))
        if not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            children = []
        for child in children:
            if not _is_git_dir(child):
                continue
            add(child)
            add(_base_repo_for_worktree(child))
    return found


def recreate_worktree_from_branch(
    worktree: Path,
    branch: str,
    *,
    store: Store,
    roots: list[Path],
) -> tuple[bool, str]:
    """Recreate a missing worktree from an existing local branch.

    Returns (ok, reason). Never deletes anything. Refuses when the worktree
    already exists, the branch is missing, or no base repo knows the branch.
    """
    worktree = Path(canonical(str(worktree)))
    if worktree.is_dir():
        return True, "worktree exists"
    name = (branch or "").strip()
    if not name:
        return False, "no branch recorded for this job, so the worktree cannot be recreated"

    for base in _candidate_base_repos(store, roots):
        ref = _run_git(["rev-parse", "--verify", f"refs/heads/{name}"], cwd=base)
        if ref.returncode != 0:
            continue
        # Clear stale worktree registrations (e.g. dir was removed by hand).
        _run_git(["worktree", "prune"], cwd=base)
        worktree.parent.mkdir(parents=True, exist_ok=True)
        add = _run_git(["worktree", "add", str(worktree), name], cwd=base)
        if add.returncode == 0 and worktree.is_dir():
            return True, f"recreated worktree from branch {name}"
        detail = (add.stderr or add.stdout or "").strip()
        return False, (
            f"branch {name} exists but the worktree could not be recreated: "
            f"{detail or 'git worktree add failed'}"
        )

    return False, (
        f"branch {name} was not found in any known repo, so the worktree cannot be recreated"
    )


#: Branches that hold rejected work cleanup must never delete.
KEEP_BRANCH_PREFIX = "keep/"
#: Author of the save commit, the same identity the maintenance WIP save uses.
KEEP_COMMIT_AUTHOR = "Curator <curator@localhost>"


def _free_keep_branch(base_repo: Path, job_id: str) -> str | None:
    """A keep/ branch name for the saved work of one job that does not exist yet."""
    name = f"{KEEP_BRANCH_PREFIX}rejected-{job_id}"
    candidate = name
    for n in range(2, 102):
        res = _run_git(["-C", str(base_repo), "rev-parse", "--verify", f"refs/heads/{candidate}"])
        if res.returncode != 0:
            return candidate
        candidate = f"{name}-{n}"
    return None


def _save_rejected_uncommitted(
    store: Store, worktree: Path, rejected_jobs: list[dict[str, Any]]
) -> tuple[bool, str]:
    """Commit a rejected job's uncommitted work on a keep/ branch.

    The only copy of rejected work is never deleted: before cleanup removes
    anything from a dirty worktree that holds rejected work, the uncommitted
    files are committed on a keep/ branch (which cleanup never deletes) and
    the worktree returns to its committed state. The save is recorded as a
    KEEP_SAVED event and in the job's work_kept snapshot, so the follow-up
    job can find the code again.
    """
    newest = max(
        rejected_jobs,
        key=lambda j: str(j.get("updated_at") or j.get("created_at") or ""),
    )
    job_id = str(newest.get("id") or "")
    base_repo = _base_repo_for_worktree(worktree)
    if base_repo is None or not base_repo.exists():
        return False, "base repo not found"
    branch = _worktree_branch(worktree)
    head = _head_sha(worktree)
    name = _free_keep_branch(base_repo, job_id)
    if name is None:
        return False, "no free keep/ branch name"
    res = _run_git(["-C", str(worktree), "checkout", "-b", name])
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip() or "checkout -b failed"
    res = _run_git(["-C", str(worktree), "add", "-A"])
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip() or "git add failed"
    name_part, _, email_part = KEEP_COMMIT_AUTHOR.partition("<")
    res = _run_git(
        [
            "-C", str(worktree),
            "-c", f"user.name={name_part.strip()}",
            "-c", f"user.email={email_part.rstrip('> ')}",
            "commit",
            "-m", f"keep: uncommitted work of rejected job {job_id}",
        ]
    )
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip() or "git commit failed"
    saved_sha = _head_sha(worktree) or ""
    # Return the worktree to the state the job left it in; the saved work now
    # lives only on the keep/ branch.
    restore_ref = branch or head
    if restore_ref:
        res = _run_git(["-C", str(worktree), "checkout", restore_ref])
        if res.returncode != 0:
            return False, (res.stderr or res.stdout).strip() or "restore checkout failed"
    _record_keep_saved(store, job_id, name, saved_sha, branch, head)
    return True, f"saved on branch {name}"


def _record_keep_saved(
    store: Store,
    job_id: str,
    keep_branch: str,
    saved_sha: str,
    branch: str | None,
    head: str | None,
) -> None:
    """Record a keep/ save on the rejected job: an event and the work_kept row."""
    store.append_event(
        job_id,
        "KEEP_SAVED",
        {"keep_branch": keep_branch, "commit_sha": saved_sha, "branch": branch, "head_sha": head},
    )
    row = store.fetchone("SELECT worktree, work_kept_json FROM jobs WHERE id=?", (job_id,))
    snapshot: dict[str, Any] = {}
    if row is not None and row.get("work_kept_json"):
        try:
            parsed = json.loads(str(row["work_kept_json"]))
            if isinstance(parsed, dict):
                snapshot = parsed
        except (TypeError, ValueError):
            snapshot = {}
    snapshot.setdefault("worktree", str((row or {}).get("worktree") or "") if row is not None else "")
    snapshot.setdefault("branch", branch or "")
    snapshot.setdefault("head_sha", head)
    snapshot.setdefault("commits", [])
    snapshot["uncommitted"] = []
    snapshot["saved_on"] = keep_branch
    snapshot["saved_commit"] = saved_sha
    store.execute(
        "UPDATE jobs SET work_kept_json=? WHERE id=?", (json.dumps(snapshot), job_id)
    )


def _is_locked_worktree(worktree: Path) -> bool:
    """True if the worktree is locked (git worktree lock)."""
    try:
        git_dir = worktree / ".git"
        if not git_dir.is_file():
            return False
        content = git_dir.read_text(encoding="utf-8", errors="replace").strip()
        if not content.lower().startswith("gitdir:"):
            return False
        # A locked worktree has a 'locked' file in its gitdir.
        gitdir_path = content.split(":", 1)[1].strip()
        if not Path(gitdir_path).is_absolute():
            gitdir_path = str((worktree / gitdir_path).resolve())
        else:
            gitdir_path = str(Path(gitdir_path).resolve())
        locked_file = Path(gitdir_path) / "locked"
        return locked_file.exists()
    except OSError:
        return False


def _store_under_data_dir(store: Store) -> bool:
    """True if the store's database file lives under /app/data."""
    try:
        store_path = store.path.resolve()
        data_dir = Path("/app/data").resolve()
        store_path.relative_to(data_dir)
        return True
    except (OSError, ValueError):
        return False


def cleanup_merged_worktrees(
    store: Store,
    roots: list[Path],
    *,
    grace_s: int | None = None,
    dry_run: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Remove merged/superseded curator worktrees under roots.

    Returns {"removed": [...], "skipped": [{"path": ..., "reason": ...}], "dry_run": bool}.
    """
    grace = cleanup_grace_s() if grace_s is None else max(0, int(grace_s))
    removed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    # If the store's database is NOT under /app/data, filter out the default
    # roots (/app/data and /app/data/curator/worktrees) so that a temporary
    # store (e.g. in tests) never cleans up production worktrees.
    store_under_data = _store_under_data_dir(store)
    if not store_under_data:
        data_dir = Path("/app/data").resolve()
        curator_worktrees_dir = Path("/app/data/curator/worktrees").resolve()
        filtered_roots: list[Path] = []
        for root in roots:
            try:
                resolved = root.resolve()
            except OSError:
                resolved = root
            # Skip roots that are under /app/data when store is not under /app/data
            try:
                resolved.relative_to(data_dir)
                # Root is under /app/data - skip it
                continue
            except ValueError:
                pass
            try:
                resolved.relative_to(curator_worktrees_dir)
                # Root is under /app/data/curator/worktrees - skip it
                continue
            except ValueError:
                pass
            filtered_roots.append(root)
        roots = filtered_roots

    for worktree in discover_candidate_worktrees(roots):
        wt_path = str(worktree)
        try:
            jobs = _jobs_for_worktree(store, worktree)
            # 0. Worktree with no job record in THIS store is never removed.
            if not jobs:
                skipped.append({"path": wt_path, "reason": "no job record in this store"})
                continue
            # 0b. Locked worktree (git worktree lock) is skipped.
            if _is_locked_worktree(worktree):
                skipped.append({"path": wt_path, "reason": "worktree is locked"})
                continue
            # 1. No active/occupying job.
            active = [j for j in jobs if str(j.get("state") or "") in ACTIVE_JOB_STATES]
            if active:
                skipped.append({"path": wt_path, "reason": f"active jobs: {sorted({str(j.get('state')) for j in active})}"})
                continue
            # 2. Grace period elapsed.
            newest = _newest_job(jobs)
            if not _grace_elapsed(newest, grace, now=now):
                skipped.append({"path": wt_path, "reason": "grace period not elapsed"})
                continue
            # 3. Clean working tree. Uncommitted work of a rejected job is
            #    saved on a keep/ branch first, so the only copy of rejected
            #    work is never deleted with the worktree.
            if _is_dirty(worktree):
                rejected = [j for j in jobs if str(j.get("state") or "") == "rejected"]
                if rejected and dry_run:
                    skipped.append(
                        {
                            "path": wt_path,
                            "reason": "dirty working tree; uncommitted rejected work would be saved on a keep/ branch",
                        }
                    )
                    continue
                if rejected:
                    ok, msg = _save_rejected_uncommitted(store, worktree, rejected)
                    if not ok:
                        skipped.append(
                            {"path": wt_path, "reason": f"dirty working tree; saving rejected work failed: {msg}"}
                        )
                        continue
                else:
                    skipped.append({"path": wt_path, "reason": "dirty working tree"})
                    continue
            # Resolve base repo (needed for checks 4,5 and removal).
            base_repo = _base_repo_for_worktree(worktree)
            if base_repo is None or not base_repo.exists():
                skipped.append({"path": wt_path, "reason": "base repo not found"})
                continue
            # 4. No other worktree's .git gitdir file points into this directory.
            ref_reason = _other_worktree_references(worktree, base_repo)
            if ref_reason:
                skipped.append({"path": wt_path, "reason": ref_reason})
                continue
            # 5. Verified merged/superseded.
            merged, reason = _is_merged_or_superseded(worktree, base_repo, store, jobs)
            if not merged:
                skipped.append({"path": wt_path, "reason": reason})
                continue
            branch = _worktree_branch(worktree)
            if dry_run:
                removed.append({"path": wt_path, "branch": branch, "reason": reason, "dry_run": True})
                continue
            ok, msg = _remove_worktree(base_repo, worktree)
            if not ok:
                skipped.append({"path": wt_path, "reason": f"remove failed: {msg}"})
                continue
            branch_deleted, branch_msg = _delete_branch_if_safe(base_repo, branch)
            removed.append(
                {
                    "path": wt_path,
                    "branch": branch,
                    "reason": reason,
                    "branch_deleted": branch_deleted,
                    "branch_note": branch_msg,
                }
            )
        except Exception as exc:
            log.warning("worktree cleanup skipped %s: %s", wt_path, exc)
            skipped.append({"path": wt_path, "reason": f"error: {exc}"})
    return {"removed": removed, "skipped": skipped, "dry_run": bool(dry_run)}


def _free_keep_ref(
    base_repo: Path, folder_name: str, head: str | None = None
) -> str | None:
    """A ``refs/keep/<folder name>`` ref that does not exist yet.

    A name already in use under refs/keep gets a number (``-2``, ``-3`` ...);
    an older ref is never moved. When ``head`` is given and ``refs/keep/<name>``
    already points at it (a retry after a failed removal), that name is reused
    instead of allocating a new numbered one. Returns None when no free name is
    found.
    """
    name = f"keep/{folder_name}"
    # Reuse an existing ref that already points at this HEAD so a retry after a
    # failed removal keeps the same ref instead of allocating a new numbered one.
    if head is not None:
        res = _run_git(
            ["-C", str(base_repo), "rev-parse", "--verify", "--quiet", f"refs/{name}"]
        )
        if res.returncode == 0 and res.stdout.strip() == head:
            return name
    candidate = name
    for n in range(2, 102):
        res = _run_git(
            ["-C", str(base_repo), "rev-parse", "--verify", "--quiet", f"refs/{candidate}"]
        )
        if res.returncode != 0:
            return candidate
        candidate = f"{name}-{n}"
    return None


def _commit_uncommitted(worktree: Path) -> tuple[bool, str]:
    """Stage and commit the worktree's uncommitted (incl. untracked) changes.

    Returns (ok, detail). When there is nothing to commit the tree is already
    clean and that is fine: the caller proceeds with the current HEAD.
    """
    add = _run_git(["-C", str(worktree), "add", "-A"])
    if add.returncode != 0:
        return False, (add.stderr or add.stdout).strip() or "git add failed"
    staged = _run_git(["-C", str(worktree), "diff", "--cached", "--quiet"])
    if staged.returncode == 0:
        return True, "nothing to commit"
    name_part, _, email_part = KEEP_COMMIT_AUTHOR.partition("<")
    res = _run_git(
        [
            "-C",
            str(worktree),
            "-c",
            f"user.name={name_part.strip()}",
            "-c",
            f"user.email={email_part.rstrip('> ')}",
            "commit",
            "-m",
            f"keep: uncommitted work of cancelled worktree {worktree.name}",
        ]
    )
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip() or "git commit failed"
    return True, "committed"


def cleanup_cancelled_worktrees(
    store: Store,
    roots: list[Path],
    *,
    grace_s: int | None = None,
    dry_run: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Put away folders whose jobs are all cancelled and past grace.

    For each candidate worktree under roots, when every job recorded for it is
    ``cancelled`` and the newest one ended more than ``grace_s`` seconds ago,
    commit what is uncommitted, point ``refs/keep/<folder name>`` at the last
    commit, read the ref back and compare it, and only then remove the folder
    and its branch.

    Every step that can fail leaves the folder in place with the reason in
    ``skipped``. A name already in use under refs/keep gets a number and an
    older ref is never moved. All the present safety checks still apply:
    locked folders, folders without a job record, folders other folders point
    into, and protected branches. Rejected jobs keep their present path
    (``_save_rejected_uncommitted``); a folder with any rejected job is not
    treated as fully cancelled.

    Returns {"removed": [...], "skipped": [{"path", "reason"}], "dry_run": bool}.
    A dry run changes nothing.
    """
    grace = cancelled_grace_s() if grace_s is None else max(0, int(grace_s))
    removed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    # If the store's database is NOT under /app/data, filter out the default
    # roots (/app/data and /app/data/curator/worktrees) so that a temporary
    # store (e.g. in tests) never cleans up production worktrees.
    store_under_data = _store_under_data_dir(store)
    if not store_under_data:
        data_dir = Path("/app/data").resolve()
        curator_worktrees_dir = Path("/app/data/curator/worktrees").resolve()
        filtered_roots: list[Path] = []
        for root in roots:
            try:
                resolved = root.resolve()
            except OSError:
                resolved = root
            try:
                resolved.relative_to(data_dir)
                continue
            except ValueError:
                pass
            try:
                resolved.relative_to(curator_worktrees_dir)
                continue
            except ValueError:
                pass
            filtered_roots.append(root)
        roots = filtered_roots

    for worktree in discover_candidate_worktrees(roots):
        wt_path = str(worktree)
        try:
            jobs = _jobs_for_worktree(store, worktree)
            # 0. Worktree with no job record in THIS store is never removed.
            if not jobs:
                skipped.append({"path": wt_path, "reason": "no job record in this store"})
                continue
            # 0b. Locked worktree (git worktree lock) is skipped.
            if _is_locked_worktree(worktree):
                skipped.append({"path": wt_path, "reason": "worktree is locked"})
                continue
            # 1. Every job must be cancelled; anything else keeps the folder.
            states = [str(j.get("state") or "") for j in jobs]
            if any(state != "cancelled" for state in states):
                skipped.append(
                    {"path": wt_path, "reason": f"not every job cancelled: {sorted(set(states))}"}
                )
                continue
            # 2. Grace period elapsed since the newest job ended.
            newest = _newest_job(jobs)
            if not _grace_elapsed(newest, grace, now=now):
                skipped.append({"path": wt_path, "reason": "grace period not elapsed"})
                continue
            # Resolve base repo (needed for checks and removal).
            base_repo = _base_repo_for_worktree(worktree)
            if base_repo is None or not base_repo.exists():
                skipped.append({"path": wt_path, "reason": "base repo not found"})
                continue
            # 3. No other worktree's .git gitdir file points into this directory.
            ref_reason = _other_worktree_references(worktree, base_repo)
            if ref_reason:
                skipped.append({"path": wt_path, "reason": ref_reason})
                continue
            folder_name = worktree.name
            # Current HEAD (read-only): what refs/keep/<folder name> would point at.
            head = _head_sha(worktree)
            if not head:
                skipped.append({"path": wt_path, "reason": "no HEAD"})
                continue
            # A dry run changes nothing: report what would be put away and stop.
            if dry_run:
                removed.append(
                    {
                        "path": wt_path,
                        "branch": _worktree_branch(worktree),
                        "keep_ref": f"refs/keep/{folder_name}",
                        "commit_sha": head,
                        "reason": "cancelled and past grace",
                        "dry_run": True,
                    }
                )
                continue
            # Commit what is uncommitted.
            commit_ok, commit_msg = _commit_uncommitted(worktree)
            if not commit_ok:
                skipped.append({"path": wt_path, "reason": f"commit failed: {commit_msg}"})
                continue
            head = _head_sha(worktree)
            if not head:
                skipped.append({"path": wt_path, "reason": "no HEAD after commit"})
                continue
            # Find (or reuse) the keep ref. On retry after a failed removal,
            # refs/keep/<folder name> may already point at this same HEAD; reuse
            # it instead of allocating a new numbered name.
            keep_ref = _free_keep_ref(base_repo, folder_name, head=head)
            if keep_ref is None:
                skipped.append({"path": wt_path, "reason": "no free refs/keep name"})
                continue
            # Point refs/keep/<folder name> at the last commit.
            res = _run_git(["-C", str(base_repo), "update-ref", f"refs/{keep_ref}", head])
            if res.returncode != 0:
                detail = (res.stderr or res.stdout).strip() or "update-ref failed"
                skipped.append({"path": wt_path, "reason": f"keep ref write failed: {detail}"})
                continue
            # Read the ref back and compare it to the commit we intended.
            back = _run_git(
                ["-C", str(base_repo), "rev-parse", "--verify", "--quiet", f"refs/{keep_ref}"]
            )
            if back.returncode != 0 or back.stdout.strip() != head:
                skipped.append({"path": wt_path, "reason": "keep ref read-back did not match"})
                continue
            # Record the branch while the worktree still exists (needed to
            # delete it after removal).
            branch = _worktree_branch(worktree)
            # Only now remove the folder and its branch.
            ok, msg = _remove_worktree(base_repo, worktree)
            if not ok:
                skipped.append({"path": wt_path, "reason": f"remove failed: {msg}"})
                continue
            # Removal succeeded: record the put-away event and delete the branch.
            ref_full = f"refs/{keep_ref}"
            for job in jobs:
                store.append_event(
                    str(job.get("id") or ""),
                    "WORKTREE_PUT_AWAY",
                    {
                        "keep_ref": ref_full,
                        "commit_sha": head,
                        "folder": folder_name,
                        "branch": branch,
                    },
                )
            branch_deleted, branch_msg = _delete_branch_if_safe(base_repo, branch)
            removed.append(
                {
                    "path": wt_path,
                    "branch": branch,
                    "keep_ref": ref_full,
                    "commit_sha": head,
                    "reason": "cancelled and past grace",
                    "branch_deleted": branch_deleted,
                    "branch_note": branch_msg,
                }
            )
        except Exception as exc:
            log.warning("cancelled worktree cleanup skipped %s: %s", wt_path, exc)
            skipped.append({"path": wt_path, "reason": f"error: {exc}"})
    return {"removed": removed, "skipped": skipped, "dry_run": bool(dry_run)}
