"""Job write confinement: limits a process to its own folder via Landlock.

A small program with no import from the rest of curator and nothing outside
the standard library.  Works out the job's folder from the working folder it
is started in (below CURATOR_WORKTREE_ROOTS, or the reviewer's
/tmp/curator-review-* folder), limits itself with Landlock, then os.execv
of the real bash with all arguments unchanged.  Never preexec_fn.

Usage:  python -m curator.confine [--check] [command [args...]]

Writable: the job's folder, its git data, /tmp, /dev, and the
shared download caches.  NOT writable: other worktrees, /app/curator,
curator.db, site-packages, ~/.gitconfig, ~/.ssh, /app/data/arcade.

When Landlock is not available: one WARNING at start, "confined": false,
and commands run as before.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys
from pathlib import Path

_log = None


def _get_log():
    global _log
    if _log is None:
        import logging
        _log = logging.getLogger("curator.confine")
    return _log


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
    """Work out the job folder for the current process.

    Three independent accept scopes, checked in order:

    1. Marker walk: the nearest ancestor of CWD (or CWD itself) carrying a
       ``.alpaca-router`` marker (file or directory) is the job folder.
       The marker is authoritative and the walk is fail closed: a marked
       folder is confined even when it sits outside every configured root.
    2. Root placement: when CWD sits under a configured root
       (CURATOR_WORKTREE_ROOTS, os.pathsep-separated), the job folder is the
       direct child of that root containing CWD.  Job worktrees are created
       there by the Curator, so placement alone identifies them; no marker
       file needs to exist (and none is committed to any repository).
    3. Reviewer placement: a CWD under the reviewer's ``/tmp/curator-review-*``
       folder is confined to that folder.

    Returns None when CWD is outside every scope: a non-job command then runs
    unconfined (the brief allows unlimited runs only for non-jobs).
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

    # 1. Marker walk (authoritative, fail closed).
    for check in [cwd, *cwd.parents]:
        if (check / WORKTREE_MARKER).exists():
            return check

    # 2. Root placement: the direct child of a configured root.
    for root in roots:
        if _is_under(cwd, root) and cwd != root:
            node = cwd
            while node.parent != root and _is_under(node.parent, root):
                node = node.parent
            return node

    # 3. Reviewer placement: /tmp/curator-review-<name>.
    cwd_str = str(cwd)
    if cwd_str.startswith(REVIEWER_PREFIX):
        rest = cwd_str[len(REVIEWER_PREFIX):]
        name = rest.split("/", 1)[0]
        if name:
            return Path(REVIEWER_PREFIX + name)

    # Outside every scope: not a job, runs unconfined.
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

    Per the brief: the job's folder, its git data, /tmp, /dev,
    and the shared download caches.  Other worktrees, /app/curator,
    curator.db, site-packages, ~/.gitconfig, ~/.ssh, /app/data/arcade are
    NOT writable (they are simply not in this list).
    """
    paths: list[Path] = [job_folder]

    # Git data: the worktree's own git dir, and in the common git dir only
    # what a commit/fetch needs (objects, refs, logs, packed-refs + lock).
    # hooks and config must stay read only.
    git_dir = _find_git_dir(job_folder)
    common_dir = _find_git_common_dir(job_folder)
    if git_dir is not None:
        paths.append(git_dir)
    if common_dir is not None and common_dir != git_dir:
        for sub in ("objects", "refs", "logs"):
            sub_path = common_dir / sub
            if sub_path.is_dir():
                paths.append(sub_path)
        # Files in common dir that commit/fetch may update.  We grant only
        # known files (not the whole common dir) so hooks/config stay read-only.
        for name in (
            "packed-refs",
            "packed-refs.lock",
            "FETCH_HEAD",
            "ORIG_HEAD",
            "MERGE_HEAD",
        ):
            p = common_dir / name
            if p.exists():
                paths.append(p)
    elif common_dir is not None and common_dir == git_dir:
        # Non-worktree repo: git_dir is the common dir; already added.
        pass

    # /tmp: shared temp space so files a command writes there survive to
    # the next command (the old per-command mkdtemp folder is gone).
    tmp_path = Path("/tmp")
    if tmp_path.is_dir():
        paths.append(tmp_path)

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
            # git prints a relative git dir (".git") relative to the job
            # folder, so join with it before resolving.  Resolving first
            # would resolve against confine's own working directory.
            raw = result.stdout.strip()
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = folder / candidate
            git_dir = candidate.resolve()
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
            # Join a relative common dir with the job folder before
            # resolving (see _find_git_dir).
            raw = result.stdout.strip()
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = folder / candidate
            common_dir = candidate.resolve()
            if common_dir.is_dir():
                return common_dir
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


# ---------------------------------------------------------------------------
# Health / fallback
# ---------------------------------------------------------------------------

_CONFINEMENT_PROBE: dict[str, object] | None = None


def confinement_status() -> dict[str, object]:
    """Report whether Landlock confinement is available on this system.

    Used by the Curator /health endpoint (brief point 5).  The result is
    cached for the process lifetime.  This probes availability only; it
    does not confine the calling process.
    """
    global _CONFINEMENT_PROBE
    if _CONFINEMENT_PROBE is not None:
        return dict(_CONFINEMENT_PROBE)

    available = False
    reason = "unknown"
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        attr = struct.pack("Q", LANDLOCK_ACCESS_RIGHTS)
        ctypes.set_errno(0)
        ruleset_fd = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, attr, 8, 0)
        if ruleset_fd >= 0:
            os.close(ruleset_fd)
            available = True
            reason = "landlock available"
        else:
            err = ctypes.get_errno()
            reason = f"landlock unavailable (errno {err})"
    except Exception as exc:
        reason = f"landlock unavailable ({exc})"

    _CONFINEMENT_PROBE = {"available": available, "reason": reason}
    return dict(_CONFINEMENT_PROBE)


def _emit_health(confined: bool, job_folder: str | None) -> None:
    """Emit one WARNING at start with the confinement status (brief point 5).

    When Landlock is not available this is the only signal; the Curator
    /health endpoint also exposes the confinement status.
    """
    import json as _json

    status = {"confined": confined, "job_folder": job_folder}
    _get_log().warning("confine health: %s", _json.dumps(status))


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
            print("This working folder is outside every job scope: no")
            print(".alpaca-router marker in it or its parents, not under")
            print("CURATOR_WORKTREE_ROOTS, and not under /tmp/curator-review-.")
            print("A non-job command runs unconfined.")
        return 0

    # Normal mode: find the job folder, confine, then exec bash.
    job_folder = _find_job_folder()

    if job_folder is None:
        # No job folder: run unconfined but warn (brief point 5).
        _get_log().warning("No job folder found for this working folder; confinement disabled")
        _emit_health(False, None)
        if args:
            os.execv("/bin/bash", ["/bin/bash", *args])
        else:
            os.execv("/bin/bash", ["/bin/bash"])
        return 127  # only reached if execv fails

    # Attempt Landlock confinement.
    confined = _landlock_confine(job_folder)
    _emit_health(confined, str(job_folder))

    if not confined:
        # Landlock unavailable: one WARNING already emitted; run as before.
        pass

    # Exec the real bash with all arguments unchanged (never preexec_fn).
    # The service invokes the shell as: bash -c <command>, so args are
    # already in the form ["-c", "<command>"] (or similar).  Pass them
    # through verbatim; never join/re-split.
    if args:
        os.execv("/bin/bash", ["/bin/bash", *args])
    else:
        os.execv("/bin/bash", ["/bin/bash"])
    return 127  # only reached if execv fails


if __name__ == "__main__":
    sys.exit(main())
