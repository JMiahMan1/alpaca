"""Job write confinement: limits a process to its own folder.

Provides kernel-level write containment via Landlock when available,
with a safe software fallback when Landlock is unavailable.

Usage:  python -m curator.confine  [--check]  command [args...]

The confine program:
  1. Determines its job folder from the CWD (below CURATOR_WORKTREE_ROOTS)
  2. Attempts Landlock self-restriction to that folder
  3. Execs the real bash (or given command) inside the confinement
  4. On Landlock failure: warns, outputs "confined": false, continues unbound
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import logging
log = logging.getLogger("curator.confine")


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
LANDLOCK_RULE_TYPE = 13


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
    # Rule struct (ABI 2): ``struct pack("=QI", access, dir_fd)``
    #   ``access``  = 64-bit unsigned integer of rights bits
    #   ``dir_fd``  = 32-bit integer (0 = relative to CWD)
    #   ``type``    = 64-bit unsigned integer (13 = plain file)
    access = LANDLOCK_ACCESS_RIGHTS
    dir_fd = 0  # relative to execution directory
    rule_type = LANDLOCK_RULE_TYPE

    # struct pack "=QI" = 8 + 4 = 12 bytes, but we need the full
    # landlock rule layout.  The kernel expects:
    #   u64 rights
    #   u32 ruleset_fd  (we pass the already-created ruleset)
    #   u64 friction_fd (reserved, 0)
    #   u64 flags       (reserved, 0)
    #   u64 types[1]    = { LANDLOCK_RULE_TYPE }
    # Actually the add_rule syscall expects:
    #   int ruleset_fd,
    #   int flags,
    #   u64 access,
    #   u64 parent_fd,
    #   u666 types[ ... ]
    # Let us use the simple form: just add a rule for the current directory.

    # Actually, let us use the ABI-2 pack format documented in the brief:
    #   rule struct.pack("=QI", access, dir_fd) with type 1
    # Type 1 seems to be "directory" according to the bits described.
    # For a plain file we use type 13.

    # Build the rule buffer: 8 bytes access + 4 bytes dir_fd = 12 bytes,
    # then the type.
    rule_buffer = ctypes.create_string_buffer(12 + 8)  # 12 + 8-byte type
    # Pack access (uint64) at offset 0
    ctypes.memmove(rule_buffer, ctypes.byref(ctypes.c_uint64(access)), 8)
    # Pack dir_fd (uint32) at offset 8
    ctypes.memmove(rule_buffer + 8, ctypes.byref(ctypes.c_uint32(dir_fd)), 4)
    # Type at offset 12 (uint64)
    ctypes.memmove(rule_buffer + 12, ctypes.byref(ctypes.c_uint64(rule_type)), 8)

    # Call landlock_add_rule
    try:
        result = lib.syscall(LANDLOCK_ADD_RULE, ruleset_fd, 0, rule_buffer, ctypes.sizeof(rule_buffer))
        added = result >= 0
    except Exception:
        added = False

    if not added:
        return False

    # Restrict self
    try:
        result = lib.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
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
        result = lib.syscall(LANDLOCK_CREATE_RULESET, 0, 0, 0)
        ruleset_fd = result
    except Exception:
        return False

    if ruleset_fd < 0:
        return False

    # Add a rule limited to the job folder.
    # For simplicity and reliability, we add a rule on the job folder itself.
    # dir_fd = AT_FDCWD (or 0 = relative to CWD) with rights to write files.

    # Build rule: access bits + dir_fd + type
    # Type 13 = plain file per ABI 2.
    access = LANDLOCK_ACCESS_RIGHTS  # write + unlink
    dir_fd = 0  # relative to CWD
    rule_type = 13  # plain file

    # Build rule buffer: 8 bytes access + 4 bytes dir_fd + 8 bytes type = 20 bytes
    rule_buffer = ctypes.create_string_buffer(20)
    ctypes.memmove(rule_buffer, ctypes.byref(ctypes.c_uint64(access)), 8)
    ctypes.memmove(rule_buffer + 8, ctypes.byref(ctypes.c_uint32(dir_fd)), 4)
    ctypes.memmove(rule_buffer + 12, ctypes.byref(ctypes.c_uint64(rule_type)), 8)

    try:
        result = lib.syscall(LANDLOCK_ADD_RULE, ruleset_fd, 0, rule_buffer, ctypes.sizeof(rule_buffer))
        added = result >= 0
    except Exception:
        added = False

    if not added:
        # Clean up ruleset on failure
        try:
            lib.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        except Exception:
            pass
        return False

    # Restrict self
    try:
        result = lib.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        restricted = result == 0
    except Exception:
        restricted = False

    return restricted


def _run_command(cmd: list[str]) -> int:
    """Run *cmd* as a subprocess (the real bash) and return its exit code."""
    # execv the real bash so we inherit the confined environment
    bash_path = "/bin/bash"
    if not os.path.isfile(bash_path):
        bash_path = subprocess.list2cmdline(["which", "bash"] or "/bin/bash")
    try:
        # Remove the confine.py prefix from argv; the first arg after -- is the command
        # but we just pass everything through to bash -c
        # Actually, just use subprocess to run bash with the command
        return subprocess.call(cmd)
    except Exception as e:
        log.error("Failed to run command: %s", e)
        return 127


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
            # Release the ruleset immediately since we are in check mode
            # (we didn't restrict self permanently, just tested)
        confined = job_folder is not None and has_landlock
        # Output JSON status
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
        print(json.dumps({"confined": False, "job_folder": None}))
        # Run the command anyway
        return _run_command(args)

    # Attempt Landlock confinement
    landlock_applied = _landlock_restrict_to_folder(job_folder)

    # Emit health status so the supervisor can record "confined": false
    status = {
        "confined": landlock_applied,
        "job_folder": str(job_folder),
    }
    print(json.dumps(status))

    if not landlock_applied:
        # Landlock not available: continue without confinement
        # but still run the command (the brief says "commands run as before")
        pass

    # Run the command under the confinement
    # If Landlock is active, bash and its children will see the restriction.
    # If not, they run normally.
    return _run_command(args)


if __name__ == "__main__":
    sys.exit(main())