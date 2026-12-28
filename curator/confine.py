"""Job write confinement: limits a process to its own folder via Landlock.

A small program with no import from the rest of curator and nothing outside
the standard library.  Works out the job's folder from the working folder it
is started in (below CURATOR_WORKTREE_ROOTS, or the reviewer's
/tmp/curator-review-* folder), limits itself with Landlock, then os.execv
of the real bash with all arguments unchanged.  Never preexec_fn.

Usage:  python3 -I /app/curator/confine.py [--check] [command [args...]]

Started by its path and isolated (-I): with ``-m`` Python looks in the job's own
folder first, so an Alpaca job would run (or replace) its own copy of this file.

Writable: the job's folder, its git data, /tmp, /dev, and the
shared download caches.  NOT writable: other worktrees, /app/curator,
curator.db, site-packages, ~/.gitconfig, ~/.ssh, /app/data/arcade.

When Landlock is not available, commands run as before and /health says so. A
folder that should be limited and is not gets a line on stderr; nothing else is
printed, because all of it would land in the output of every command.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys
import zlib
from pathlib import Path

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

#: The rights that exist for a single file; the kernel refuses a rule for a file with others.
FILE_ACCESS_RIGHTS = ACCESS_FS_WRITE_FILE | ACCESS_FS_TRUNCATE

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

    1. Root placement: when CWD sits under a configured root
       (CURATOR_WORKTREE_ROOTS, os.pathsep-separated), the job folder is the
       direct child of that root containing CWD.  First, because a marker in a
       folder above the root would otherwise open every job's folder.
    2. Marker walk: the nearest ancestor of CWD (or CWD itself) carrying a
       ``.alpaca-router`` marker (file or directory).  A marked folder is
       confined even when it sits outside every configured root.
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

    # 1. Root placement: the direct child of a configured root.
    for root in roots:
        if _is_under(cwd, root) and cwd != root:
            node = cwd
            while node.parent != root and _is_under(node.parent, root):
                node = node.parent
            return node

    # 2. Marker walk (fail closed).
    for check in [cwd, *cwd.parents]:
        if (check / WORKTREE_MARKER).exists():
            return check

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
    # Pi makes a lock folder beside its keys before it reads them. Folders only: no file there can be
    # written, replaced or added.
    if os.environ.get("CURATOR_PI_SESSIONS"):
        _add_rule(libc, ruleset_fd, Path(os.environ["CURATOR_PI_SESSIONS"]).parent, rights=FOLDER_RIGHTS)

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


FOLDER_RIGHTS = (1 << 4) | (1 << 7)  # LANDLOCK_ACCESS_FS_REMOVE_DIR, LANDLOCK_ACCESS_FS_MAKE_DIR


def _add_rule(libc: ctypes.CDLL, ruleset_fd: int, path: Path, rights: int = 0) -> bool:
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
        rights = rights or (LANDLOCK_ACCESS_RIGHTS if path.is_dir() else FILE_ACCESS_RIGHTS)
        rule = struct.pack("=QI", rights, dir_fd)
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

    # Git data: the worktree's own git dir, and in the common git dir only what a
    # commit or fetch needs. hooks and config stay read only, and with them the
    # folder itself, so git cannot rewrite packed-refs there; new refs are files in refs.
    git_dir, common_dir = _find_git_dirs(job_folder)
    if git_dir is not None:
        paths.append(git_dir)
    if common_dir is not None and common_dir != git_dir:
        paths.extend(common_dir / sub for sub in ("objects", "refs", "logs") if (common_dir / sub).is_dir())

    # /tmp: shared temp space so files a command writes there survive to
    # the next command (the old per-command mkdtemp folder is gone).
    tmp_path = Path("/tmp")
    if tmp_path.is_dir():
        paths.append(tmp_path)

    # /dev (needed for /dev/null, /dev/urandom, etc.).
    dev_path = Path("/dev")
    if dev_path.is_dir():
        paths.append(dev_path)

    # Pi runs in here as a whole and keeps its sessions; its keys and settings stay read only.
    if os.environ.get("CURATOR_PI_SESSIONS"):
        paths.append(Path(os.environ["CURATOR_PI_SESSIONS"]))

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


def _find_git_dirs(folder: Path) -> tuple[Path | None, Path | None]:
    """The folder's own git dir and the one it shares with other worktrees."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--git-dir", "--git-common-dir"],
            cwd=str(folder), capture_output=True, text=True, errors="replace", timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    lines = result.stdout.splitlines()
    if result.returncode != 0 or len(lines) != 2:
        return None, None
    # git may print them relative to the job folder; joining an absolute path keeps it.
    own, common = ((folder / line).resolve() for line in lines)
    return own if own.is_dir() else None, common if common.is_dir() else None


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _note_program(job_folder: Path) -> str:
    """Write down that this process (soon the shell) belongs to the job; return the folder of these notes.

    A confined command may not look into the folder or environment of other programs, so whose a program is
    has to be known by its number: what a noted shell started belongs to the job.
    """
    import hashlib
    import time

    notes = Path("/tmp/curator-programs") / hashlib.sha256(str(job_folder).encode()).hexdigest()[:20]
    try:
        notes.mkdir(parents=True, exist_ok=True)
        (notes / str(os.getpid())).touch()
        for note in notes.iterdir():
            if time.time() - note.stat().st_mtime > 86400:
                note.unlink()
    except OSError:
        pass
    return str(notes)


def own_test_port(job_folder: Path) -> str:
    """The port of this job's browser tests, always the same one for a folder.

    With one port for all, a job tested the page another job was serving there, or cleared the port and
    ended the other's server. Below the ports that Linux hands out by itself.
    """
    return str(20000 + zlib.crc32(str(job_folder).encode()) % 12000)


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

    job_folder = _find_job_folder()
    if job_folder is not None and not _landlock_confine(job_folder) and confinement_status()["available"]:
        print(f"curator: writing outside {job_folder} could not be blocked for this command", file=sys.stderr)

    if job_folder is not None:
        # A job on Curator runs Curator's tests, and those must never steer the service that runs the jobs:
        # they interrupted every review at work (Dec 2026). Here for the folders whose tests do not know yet.
        os.environ["OPENCODE_BIN"] = "/nonexistent/opencode"
        os.environ["CURATOR_CONFINE_SHELL"] = "/tmp/curator-confine-of-a-job"
        os.environ.setdefault("HERMETIC_PORT", own_test_port(job_folder))
        # pgrep and pkill see this job's programs only, see own_programs/pgrep.
        os.environ["CURATOR_JOB_PROGRAMS"] = _note_program(job_folder)
        own = str(Path(__file__).resolve().with_name("own_programs"))
        os.environ["PATH"] = own + os.pathsep + os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")

    # The real bash with all arguments unchanged ("-c", "<command>"); never joined or split again.
    os.execv("/bin/bash", ["/bin/bash", *args])


if __name__ == "__main__":
    sys.exit(main())
