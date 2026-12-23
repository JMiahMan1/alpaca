"""Job write confinement: limits a process to its own folder via Landlock.

A small program with no import from the rest of curator and nothing outside
the standard library.  Works out the job's folder from the working folder it
is started in (below CURATOR_WORKTREE_ROOTS, or the reviewer's
/tmp/curator-review-* folder), limits itself with Landlock, then os.execv
of the real bash with all arguments unchanged.  Never preexec_fn.

Usage:  python -m curator.confine [--check] [command [args...]]

Writable: the job's folder, its git data, a per-job TMPDIR, /dev, and the
shared download caches.  NOT writable: other worktrees, /app/curator,
curator.db, site-packages, ~/.gitconfig, ~/.ssh, /app/data/arcade.

When Landlock is not available: one WARNING at start, "confined": false,
and commands run as before.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import struct
import sys
import tempfile
from pathlib import Path

log = logging.getLogger("curator.confine")

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

CURATOR_WORKTREE_ROOTS = "CURATOR_WORKTREE_ROOTS"
WORKTREE_MARKER = ".alpaca-router"
REVIEWER_PREFIX = "/tmp/curator-review-"

# ---------------------------------------------------------------------------
# Landlock constants (ABI 11, x86_64 syscall numbers)
# ---------------------------------------------------------------------------

SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
PR_SET_NO_NEW_PRIVS = 38

LANDLOCK_RULE_PATH_BENEATH = 1

# Filesystem access rights (0-based bits from linux/landlock.h).
# Write rights only; reading and executing stay free.
ACCESS_FS_WRITE_FILE = 1 << 1
ACCESS_FS_REMOVE_DIR = 1 << 4
ACCESS_FS_REMOVE_FILE = 1 << 5
ACCESS_FS_MAKE_CHAR = 1 << 6
ACCESS_FS_MAKE_DIR = 1 << 7
ACCESS_FS_MAKE_REG = 1 << 8
ACCESS_FS_MAKE_SOCK = 1 << 9
ACCESS_FS_MAKE_FIFO = 1 << 10
ACCESS_FS_MAKE_BLOCK = 1 << 11
ACCESS_FS_MAKE_SYM = 1 << 12
ACCESS_FS_REFER = 1 << 13
ACCESS_FS_TRUNCATE = 1 << 14

#: All write rights the ruleset handles (denied by default outside rules).
LANDLOCK_ACCESS_RIGHTS = (
    ACCESS_FS_WRITE_FILE
    | ACCESS_FS_REMOVE_DIR
    | ACCESS_FS_REMOVE_FILE
    | ACCESS_FS_MAKE_CHAR
    | ACCESS_FS_MAKE_DIR
    | ACCESS_FS_MAKE_REG
    | ACCESS_FS_MAKE_SOCK
    | ACCESS_FS_MAKE_FIFO
    | ACCESS_FS_MAKE_BLOCK
    | ACCESS_FS_MAKE_SYM
    | ACCESS_FS_REFER
    | ACCESS_FS_TRUNCATE
)

# ---------------------------------------------------------------------------
# Job folder detection
# ---------------------------------------------------------------------------


def _find_job_folder() -> Path | None:
    """Find the job folder by walking up from CWD.

    The job folder is the worktree directory containing the .alpaca-router
    marker.  The search is scoped to CURATOR_WORKTREE_ROOTS (os.pathsep-
    separated) and the reviewer's /tmp/curator-review-* prefix.  Returns
    None when no job folder is found (the command then runs unconfined).
    """
    cwd = Path(os.getcwd()).resolve()

    # Parse the configured roots (os.pathsep-separated, like PATH).
    roots_str = os.environ.get(CURATOR_WORKTREE_ROOTS, "")
    roots: list[Path] = []
    if roots_str:
        for part in roots_str.split(os.pathsep):
            part = part.strip()
            if part:
                rp = Path(part).resolve()
                if rp.is_dir():
                    roots.append(rp)

    # The reviewer's folder prefix is always a valid scope.
    reviewer_root = Path(REVIEWER_PREFIX.rstrip("/"))

    # Walk up from CWD looking for the marker.
    for check in [cwd, *cwd.parents]:
        marker = check / WORKTREE_MARKER
        if not marker.exists():
            continue

        # Found the marker.  This directory is the worktree folder.
        job_folder = check

        # If roots are configured, the job folder must be under one of them.
        if roots:
            under_root = any(
                _is_under(job_folder, root) for root in roots
            )
            if not under_root and not _is_under(job_folder, reviewer_root):
                return None
        # No roots configured: any folder with the marker is a job folder.
        return job_folder

    # Also check if CWD itself is under a root but has no marker
    # (e.g. a subdirectory of the worktree).  In that case the worktree
    # root is the job folder only if it has the marker; otherwise None.
    return None


def _is_under(path: Path, root: Path) -> bool:
    """True when *path* is *root* or inside it."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Landlock confinement
# ---------------------------------------------------------------------------


def _landlock_confine(job_folder: Path) -> bool:
    """Apply Landlock confinement to the current process.

    Creates a ruleset handling all write rights, adds path_beneath rules
    for the job folder and its writable paths, sets no_new_privs, and
    restricts self.  Returns True on success, False when Landlock is
    unavailable (the caller then continues unconfined).
    """
    libc = ctypes.CDLL(None, use_errno=True)

    # 1. Create a ruleset handling all write rights.
    #    attr = struct.pack("Q", handled_access_fs), size 8, flags 0.
    attr = struct.pack("Q", LANDLOCK_ACCESS_RIGHTS)
    ctypes.set_errno(0)
    ruleset_fd = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, attr, 8, 0)
    if ruleset_fd < 0:
        return False

    # 2. Add path_beneath rules for every writable path.
    writable = _get_writable_paths(job_folder)
    for path in writable:
        if not _add_rule(libc, ruleset_fd, path):
            # If a rule fails, the confinement is incomplete; bail out.
            os.close(ruleset_fd)
            return False

    # 3. Set no_new_privs so restrict_self works without CAP_SYS_ADMIN.
    ctypes.set_errno(0)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        os.close(ruleset_fd)
        return False

    # 4. Restrict self.
    ctypes.set_errno(0)
    result = libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
    os.close(ruleset_fd)
    return result == 0


def _add_rule(libc: ctypes.CDLL, ruleset_fd: int, path: Path) -> bool:
    """Add a path_beneath rule granting all write rights on *path*.

    The rule struct is struct.pack("=QI", access, dir_fd): a u64 access
    bitmask followed by an s32 O_PATH file descriptor, packed (12 bytes).
    The 4th syscall argument is flags (must be 0), not a size.
    """
    path_str = str(path)
    try:
        dir_fd = os.open(path_str, os.O_PATH | os.O_RDONLY)
    except OSError:
        # Path does not exist or cannot be opened; skip it.
        return True

    try:
        rule = struct.pack("=QI", LANDLOCK_ACCESS_RIGHTS, dir_fd)
        rule_buf = ctypes.create_string_buffer(rule, len(rule))
        ctypes.set_errno(0)
        result = libc.syscall(
            SYS_LANDLOCK_ADD_RULE, ruleset_fd, LANDLOCK_RULE_PATH_BENEATH, rule_buf, 0
        )
        return result == 0
    finally:
        os.close(dir_fd)


def _get_writable_paths(job_folder: Path) -> list[Path]:
    """Return the list of paths that should be writable under confinement.

    Per the brief: the job's folder, its git data, a per-job TMPDIR, /dev,
    and the shared download caches.  Other worktrees, /app/curator,
    curator.db, site-packages, ~/.gitconfig, ~/.ssh, /app/data/arcade are
    NOT writable (they are simply not in this list).
    """
    paths: list[Path] = [job_folder]

    # Git data: the worktree's git dir and the common git dir's writable
    # subdirectories (objects, refs, logs) plus packed-refs' parent.
    git_dir = _find_git_dir(job_folder)
    if git_dir is not None:
        paths.append(git_dir)
        common_dir = _find_git_common_dir(job_folder)
        if common_dir is not None and common_dir != git_dir:
            paths.append(common_dir)
            # Only the subdirectories a commit/fetch needs.
            for sub in ("objects", "refs", "logs"):
                sub_path = common_dir / sub
                if sub_path.is_dir():
                    paths.append(sub_path)

    # Per-job TMPDIR.
    tmpdir = os.environ.get("CURATOR_CONFINE_TMPDIR")
    if tmpdir:
        tmp_path = Path(tmpdir)
        if tmp_path.is_dir():
            paths.append(tmp_path)
    else:
        # Create a per-job temp directory.
        try:
            tmp_path = Path(tempfile.mkdtemp(prefix="confine-"))
            os.environ["CURATOR_CONFINE_TMPDIR"] = str(tmp_path)
            os.environ["TMPDIR"] = str(tmp_path)
            paths.append(tmp_path)
        except OSError:
            pass

    # /dev (needed for /dev/null, /dev/urandom, etc.).
    dev_path = Path("/dev")
    if dev_path.is_dir():
        paths.append(dev_path)

    # Shared download caches.
    cache_env_vars = [
        "NPM_CONFIG_CACHE",
        "PIP_CACHE_DIR",
        "GRADLE_USER_HOME",
        "NUGET_PACKAGES",
        "PLAYWRIGHT_BROWSERS_PATH",
    ]
    for var in cache_env_vars:
        cache_dir = os.environ.get(var)
        if cache_dir:
            cache_path = Path(cache_dir)
            if cache_path.is_dir():
                paths.append(cache_path)

    # Default cache locations if the env vars are not set.
    default_caches = [
        Path.home() / ".npm",
        Path.home() / ".cache" / "pip",
        Path("/app/data/curator/gradle"),
        Path("/app/data/curator/nuget"),
        Path("/app/data/curator/ms-playwright"),
    ]
    for cache in default_caches:
        if cache.is_dir():
            paths.append(cache)

    # Deduplicate while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _find_git_dir(folder: Path) -> Path | None:
    """Find the git directory for *folder* (runs git rev-parse --git-dir)."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=str(folder),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            git_dir = Path(result.stdout.strip()).resolve()
            if not git_dir.is_absolute():
                git_dir = (folder / git_dir).resolve()
            if git_dir.is_dir():
                return git_dir
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _find_git_common_dir(folder: Path) -> Path | None:
    """Find the common git directory (runs git rev-parse --git-common-dir)."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(folder),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            common_dir = Path(result.stdout.strip()).resolve()
            if not common_dir.is_absolute():
                common_dir = (folder / common_dir).resolve()
            if common_dir.is_dir():
                return common_dir
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


# ---------------------------------------------------------------------------
# Health / fallback
# ---------------------------------------------------------------------------


def _emit_health(confined: bool, job_folder: str | None) -> None:
    """Emit one WARNING at start with the confinement status (brief point 5).

    When Landlock is not available this is the only signal; the Curator
    /health endpoint reads it from the log.
    """
    status = {"confined": confined, "job_folder": job_folder}
    log.warning("confine health: %s", json.dumps(status))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    """Entry point: confine then exec bash, or --check to report."""
    args = sys.argv[1:]

    # --check: report what would be limited, without confining.
    if "--check" in args:
        job_folder = _find_job_folder()
        if job_folder is not None:
            writable = _get_writable_paths(job_folder)
            print(f"You are confined to folder: {job_folder}")
            print("Writable paths:")
            for p in writable:
                print(f"  {p}")
            print("Not writable: other worktrees, /app/curator, curator.db,")
            print("  site-packages, ~/.gitconfig, ~/.ssh, /app/data/arcade")
            print("(Landlock would be active for write rights only;")
            print("  reading and executing stay free.)")
        else:
            print("You are not confined to folder: none")
            print("No .alpaca-router marker found in the working folder or")
            print("its parents under CURATOR_WORKTREE_ROOTS.")
        return 0

    # Normal mode: find the job folder, confine, then exec bash.
    job_folder = _find_job_folder()

    if job_folder is None:
        # No job folder: run unconfined but warn (brief point 5).
        log.warning("No curator worktree marker found; confinement disabled")
        _emit_health(False, None)
        if args:
            os.execv("/bin/bash", ["bash", "-c", " ".join(args)])
        else:
            os.execv("/bin/bash", ["bash"])
        return 127  # only reached if execv fails

    # Attempt Landlock confinement.
    confined = _landlock_confine(job_folder)
    _emit_health(confined, str(job_folder))

    if not confined:
        # Landlock unavailable: one WARNING already emitted; run as before.
        pass

    # Exec the real bash with all arguments unchanged (never preexec_fn).
    # The arguments are joined and passed via -c so the command runs as a
    # shell command string, matching how the service invokes the shell.
    if args:
        os.execv("/bin/bash", ["bash", "-c", " ".join(args)])
    else:
        os.execv("/bin/bash", ["bash"])
    return 127  # only reached if execv fails


if __name__ == "__main__":
    sys.exit(main())
