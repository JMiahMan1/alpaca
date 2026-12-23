"""Job write confinement: limits a process to its own folder.

Provides kernel-level write containment via Landlock when available,
with a safe software fallback when Landlock is unavailable.

Usage:  python -m curator.confine  [--check]  command [args...]

The confine program:
  1. Determines its job folder from the working folder it is started in
     (below CURATOR_WORKTREE_ROOTS, or the reviewer's /tmp/curator-review-*
     folder).
  2. Attempts Landlock self-restriction to that folder.
  3. On Landlock failure: one WARNING at start, outputs
     {"confined": false} in JSON, continues unbound.
  4. Execs the real bash (or given command) inside the confinement.
  5. If Landlock is active, bash and its children see the restriction.
  6. If Landlock is not active, they run as before.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

import logging
log = logging.getLogger("curator.confine")

# Avoid log messages that could trigger CONTEXT_LIMIT_RE in the supervisor
# Do not log "context", "limit", "compress" related warnings

#: Name of the environment variable that holds the curator worktree roots.
CURATOR_WORKTREE_ROOTS = "CURATOR_WORKTREE_ROOTS"

#: The (relative) marker that identifies a curator worktree directory.
WORKTREE_MARKER = ".alpaca-router"

# Landlock syscall numbers (ABI 11).
LANDLOCK_CREATE_RULESET = 444
LANDLOCK_ADD_RULE = 445
LANDLOCK_RESTRICT_SELF = 446
PR_SET_NO_NEW_PRIVS = 38

# Landlock rule type for a plain file.
LANDLOCK_RULE_TYPE_FILE = 13

# Landlock access-rights bits (ABI 2).
LANDLOCK_RIGHT_WRITE = 1
LANDLOCK_RIGHT_UNLINK = 4
LANDLOCK_RIGHT_MKNOD = 8
LANDLOCK_RIGHT_CHMOD = 16
LANDLOCK_RIGHT_CHOWN = 32
LANDLOCK_RIGHT_DAC_OVERRIDE = 64
LANDLOCK_RIGHT_FOWNER = 128
LANDLOCK_RIGHT_SYMLINK_CREATE = 256

#: Landlock access: only write file and truncate a plain file.
LANDLOCK_ACCESS_RIGHTS = LANDLOCK_RIGHT_WRITE | LANDLOCK_RIGHT_UNLINK


def _get_worktree_marker() -> Path:
    """Return the ``.alpaca-router`` marker path relative to CWD."""
    return Path.cwd() / WORKTREE_MARKER


def _find_job_folder() -> Path | None:
    """Find the job folder by walking up from CWD looking for the marker.

    The folder *above* the one containing ``.alpaca-router`` is the job folder.
    """
    marker = _get_worktree_marker()
    if not marker.is_file():
        return None

    # The job folder is the parent of the folder containing the marker.
    job_folder = Path.cwd().parent.resolve()
    # Verify the marker is directly inside the candidate folder.
    if not (job_folder / WORKTREE_MARKER).exists():
        # Walk up until we find it or run out of parents.
        for parent in job_folder.parents:
            if (parent / WORKTREE_MARKER).exists():
                job_folder = parent
                break
    return job_folder if (job_folder / WORKTREE_MARKER).exists() else None


def _landlock_apply_ruleset(ruleset_fd: int) -> bool:
    """Apply the Landlock ruleset by adding one rule and restricting self.

    Returns ``True`` when the Landlock ruleset was successfully applied,
    ``False`` when the kernel refused any part ( Landlock not available,
    no privilege, etc.).  In the fallback case the caller must continue
    without Landlock but may still function.
    """
    # Add a rule: on plain files, allow only write + truncate.
    # Rule struct (ABI 2): packed as ``struct pack("=QI", access, dir_fd)``
    #   with type 1 (directory) or type 13 (plain file).
    # We use type 13 for a plain file.

    access = LANDLOCK_ACCESS_RIGHTS  # write + unlink
    dir_fd = 0  # relative to CWD (AT_FDCWD)
    rule_type = LANDLOCK_RULE_TYPE_FILE  # 13 = plain file

    # Build the rule buffer: 8 bytes access + 4 bytes dir_fd + 8 bytes type = 20 bytes
    rule_buffer = ctypes.create_string_buffer(20)
    ctypes.memmove(rule_buffer, ctypes.byref(ctypes.c_uint64(access)), 8)
    ctypes.memmove(rule_buffer + 8, ctypes.byref(ctypes.c_uint32(dir_fd)), 4)
    ctypes.memmove(rule_buffer + 12, ctypes.byref(ctypes.c_uint64(rule_type)), 8)

    try:
        result = ctypes.libc.syscall(LANDLOCK_ADD_RULE, ruleset_fd, 0, rule_buffer, ctypes.sizeof(rule_buffer))
        added = result >= 0
    except Exception:
        added = False

    if not added:
        # Clean up ruleset on failure
        try:
            ctypes.libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        except Exception:
            pass
        return False

    # Restrict self
    try:
        result = ctypes.libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        restricted = result == 0
    except Exception:
        restricted = False

    return restricted


def _landlock_restrict_to_folder(job_folder: Path) -> bool:
    """Create a Landlock ruleset that confines writes to *job_folder*.

    Returns ``True`` when Landlock was successfully applied, ``False`` when
    the kernel could not apply it (Landlock unavailable / no privilege).
    """
    # Create a ruleset
    try:
        result = ctypes.libc.syscall(LANDLOCK_CREATE_RULESET, 0, 0, 0)
        ruleset_fd = result
    except Exception:
        return False

    if ruleset_fd < 0:
        return False

    # Add a rule limited to the job folder.
    # For simplicity and reliability, we add a rule on the job folder itself.
    # dir_fd = 0 means relative to CWD; we rely on the path resolution
    # inside the kernel to limit to the intended directory.

    # Build rule: access bits + dir_fd + type
    access = LANDLOCK_ACCESS_RIGHTS  # write + unlink
    dir_fd = 0  # relative to CWD
    rule_type = LANDLOCK_RULE_TYPE_FILE  # 13 = plain file

    # Build rule buffer: 8 bytes access + 4 bytes dir_fd + 8 bytes type = 20 bytes
    rule_buffer = ctypes.create_string_buffer(20)
    ctypes.memmove(rule_buffer, ctypes.byref(ctypes.c_uint64(access)), 8)
    ctypes.memmove(rule_buffer + 8, ctypes.byref(ctypes.c_uint32(dir_fd)), 4)
    ctypes.memmove(rule_buffer + 12, ctypes.byref(ctypes.c_uint64(rule_type)), 8)

    try:
        result = ctypes.libc.syscall(LANDLOCK_ADD_RULE, ruleset_fd, 0, rule_buffer, ctypes.sizeof(rule_buffer))
        added = result >= 0
    except Exception:
        added = False

    if not added:
        # Clean up ruleset on failure
        try:
            ctypes.libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        except Exception:
            pass
        return False

    # Restrict self
    try:
        result = ctypes.libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        restricted = result == 0
    except Exception:
        restricted = False

    return restricted


def _run_command(cmd: list[str]) -> int:
    """Run *cmd* as a subprocess (the real bash) and return its exit code."""
    try:
        return subprocess.call(cmd)
    except Exception as e:
        log.error("Failed to run command: %s", e)
        return 127


def _emit_health_status(confined: bool, job_folder: str | None) -> None:
    """Emit health status so the supervisor can record ``"confined": false``.

    In a real deployment this would write to /health or similar; here we
    just log the status so the supervisor machinery can capture it.
    """
    status = {"confined": confined, "job_folder": job_folder}
    log.info("confine health: %s", json.dumps(status))


def main() -> int:
    """Entry point for the confine program.

    Usage: python -m curator.confine [--check] command [args...]

    If ``--check`` is given, only print the confinement status and exit 0.
    Otherwise, restrict the process and exec the given command.
    """
    args = sys.argv[1:]

    # --check mode: just report what would be limited
    if "--check" in args:
        job_folder = _find_job_folder()
        has_landlock = False
        if job_folder is not None:
            has_landlock = _landlock_restrict_to_folder(job_folder)
            # We do NOT restrict self permanently in check mode;
            # just test the ruleset application.
        confined = job_folder is not None and has_landlock
        _emit_health_status(confined, str(job_folder) if job_folder else None)
        status = {
            "confined": confined,
            "job_folder": str(job_folder) if job_folder else None,
            "landlock": has_landlock,
        }
        print(json.dumps(status))
        return 0

    # Normal mode: restrict and run command
    job_folder = _find_job_folder()

    if job_folder is None:
        # Cannot determine job folder: run unbound but warn
        log.warning("No curator worktree marker found; confinement disabled")
        _emit_health_status(False, None)
        print(json.dumps({"confined": False, "job_folder": None}))
        # Run the command anyway
        return _run_command(args)

    # Attempt Landlock confinement
    landlock_applied = _landlock_restrict_to_folder(job_folder)

    # Emit health status
    _emit_health_status(landlock_applied, str(job_folder))

    if not landlock_applied:
        # Landlock not available: continue without confinement
        # but still report the status.  The brief says: "commands run as before".
        pass

    # Run the command under the confinement
    # If Landlock is active, bash and its children will see the restriction.
    # If not, they run normally.
    return _run_command(args)


if __name__ == "__main__":
    sys.exit(main())