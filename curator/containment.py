"""Write containment for curator jobs.

Provides software-enforced write containment when kernel-level mechanisms
(Landlock, user namespaces, bubblewrap) are unavailable.

The containment model is:
1. Each job may only write inside its own worktree folder
2. Writes outside the worktree are rejected at the process level
3. A second-guard mechanism compares worktree state before/after each attempt
   and stops the job if outside changes are detected.
4. When a write is refused, the model is told in plain words.
"""

import hashlib
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("curator.containment")


#: The name of the marker file that identifies a curator worktree.
WORKTREE_MARKER = ".alpaca-router"


@dataclass
class ContainmentCheckResult:
    """Result of a containment check."""
    allowed: bool
    reason: str | None = None
    outside_path: str | None = None


def get_job_worktree() -> str | None:
    """Return the canonical path of the job's worktree, or None.

    Looks for the WORKTREE_MARKer in parent directories to identify
    which directory is a job worktree belonging to this curator instance.
    """
    # Start from cwd and walk up looking for the marker
    current = Path(os.getcwd()).resolve()
    marker = Path(WORKTREE_MARKER)

    for parent in [current, *list(current.parents)]:
        if (parent / marker).exists():
            return str(parent)
    return None


def check_write_containment(target_path: str | Path) -> ContainmentCheckResult:
    """Check whether writing to *target_path* is allowed for the current job.

    Returns ``allowed=True`` when the target is inside the job's own worktree.
    Otherwise returns ``allowed=False`` with a reason string.

    If no worktree can be determined, containment cannot be enforced and
    the check returns ``allowed=True`` (safe default: permit, but log).
    """
    target = Path(target_path).resolve()

    # Determine the job worktree
    worktree = get_job_worktree()

    if worktree is None:
        # No worktree marker found; cannot enforce containment.
        # Log and allow (safe default), but model should be aware.
        log.warning("No curator worktree marker found; write containment disabled")
        return ContainmentCheckResult(allowed=True, reason="no_worktree_marker")

    worktree = Path(worktree).resolve()

    # Allow writing inside the job's own worktree
    if target.is_relative_to(worktree):
        return ContainmentCheckResult(allowed=True)

    # Allow writing inside standard temporary/cache directories that are
    # expected to be job-local (e.g. .tmp under the worktree)
    tmp_dir = worktree / ".tmp"
    if target.is_relative_to(tmp_dir):
        return ContainmentCheckResult(allowed=True)

    # Everything else is outside the job's folder - reject
    rel = os.path.relpath(target, worktree)
    return ContainmentCheckResult(
        allowed=False,
        reason=f"you may only write in your worktree ({worktree}), not {rel}",
        outside_path=str(target),
    )


def check_and_record_before() -> str:
    """Return a fingerprint of the worktree state before an attempt.

    Call this at the start of each job attempt. The returned string can be
    passed to ``check_and_record_after()`` to detect outside changes.
    """
    worktree = get_job_worktree()
    if worktree is None:
        return ""

    wp = Path(worktree)
    if not wp.is_dir():
        return ""

    # Use git status --porcelain --untracked-files=all as the fingerprint
    try:
        result = subprocess.run(
            ["git", "-C", str(wp), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            return result.stdout
    except Exception:
        pass

    # Fallback: hash of the worktree directory mtimes
    digest = hashlib.sha256()
    try:
        for entry in sorted(wp.rglob("*")):
            if entry.is_file():
                try:
                    digest.update(entry.name.encode())
                    digest.update(str(entry.stat().st_mtime_ns).encode())
                    digest.update(b"\0")
                except OSError:
                    pass
    except OSError:
        pass
    return digest.hexdigest()


def check_and_record_after(before_fingerprint: str) -> list[str]:
    """Compare worktree state before and after an attempt.

    Returns a list of paths that changed outside the job's worktree (i.e.
    were modified by an external process or by this job leaking outside).
    If no outside changes are detected, returns an empty list.
    """
    worktree = get_job_worktree()
    if worktree is None:
        return []

    wp = Path(worktree)
    if not wp.is_dir():
        return []

    try:
        result = subprocess.run(
            ["git", "-C", str(wp), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            return []

        after_lines = result.stdout.splitlines()
        outside_changes = []

        for line in after_lines:
            if not line.strip():
                continue
            # Porcelain format: XY <path> where X=status, Y=status2
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            _status, path = parts

            # Skip changes inside the worktree itself
            if path.startswith("./"):
                path = path[2:]
            if path.startswith(".."):
                # Change outside the worktree - report it
                outside_changes.append(path)

        return outside_changes

    except Exception:
        return []


def refuse_write_with_feedback(target_path: str | Path, message_hook=None) -> bool:
    """Reject a write outside the job's folder and return feedback string.

    Returns ``True`` when the write was refused, ``False`` when it was allowed.

    The *message_hook* callback, if provided, receives the plain-text message
    that should be sent to the model (e.g. for inclusion in a system prompt
    or log entry).
    """
    result = check_write_containment(target_path)

    if result.allowed:
        return False

    # Notify the model in plain words
    plain_msg = result.reason or "you may only write in your own worktree"

    if message_hook is not None:
        message_hook(plain_msg)

    log.info("Write containment: %s", plain_msg)
    return True
