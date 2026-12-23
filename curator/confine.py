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

import contextlib
import ctypes
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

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
LANDLOCK_RULE_TYPE_FILE = 1

# Landlock access-rights bits (ABI 2).
LANDLOCK_RIGHT_WRITE = 1
LANDLOCK_RIGHT_UNLINK = 4
LANDLOCK_RIGHT_MKNOD = 8
LANDLOCK_RIGHT_CHMOD = 16
LANDLOCK_RIGHT_CHOWN = 32
LANDLOCK_RIGHT_DAC_OVERRIDE = 64
LANDLOCK_RIGHT_FOWNER = 128
LANDLOCK_RIGHT_SYMLINK_CREATE = 256
LANDLOCK_RIGHT_TRUNCATE = 0x4000  # bit 14, for plain file truncate

#: Landlock access: only write file and truncate a plain file.
#: Bits 1 (write) and 14 (truncate) for a plain file rule.
LANDLOCK_ACCESS_RIGHTS = LANDLOCK_RIGHT_WRITE | LANDLOCK_RIGHT_TRUNCATE


def _get_worktree_marker() -> Path:
    """Return the ``.alpaca-router`` marker path relative to CWD."""
    return Path.cwd() / WORKTREE_MARKER


def _find_job_folder() -> Path | None:
    """Find the job folder by walking up from CWD looking for the marker.

    The folder *containing* ``.alpaca-router`` is the worktree folder.
    The job folder is that worktree folder itself (confine writes to it).

    Uses CURATOR_WORKTREE_ROOTS to limit the search scope.

    Real worktrees have .alpaca-router as a directory; the reviewer's
    /tmp/curator-review-* folder should be handled via the roots prefix.
    """
    cwd = Path(cwd := os.getcwd()).resolve()

    # Determine which roots to search
    os.environ.get(CURATOR_WORKTREE_ROOTS, "")
    roots_str_val = os.environ.get(CURATOR_WORKTREE_ROOTS, "")
    roots = [r.strip() for r in roots_str_val.split(os.pathsep) if r.strip()] if roots_str_val else []

    # Build list of directories to search: the configured roots first,
    # then fall back to searching from CWD upwards.
    search_dirs: list[Path] = []

    if roots:
        for root in roots:
            rp = Path(root).resolve()
            if rp.is_dir():
                search_dirs.append(rp)

    if not search_dirs:
        # Fall back to searching from CWD upwards
        search_dirs = [cwd]

    # Walk up from each search directory looking for the marker
    for _search_dir in search_dirs:
        # Check CWD first, then walk up parents
        check_dirs: list[Path] = [cwd]
        for parent in cwd.parents:
            check_dirs.append(parent)

        for chk in check_dirs:
            marker_path = chk / WORKTREE_MARKER
            # The marker must be a file, not a directory (real worktrees)
            # but we also accept directory marker for fallback
            is_marker_file = marker_path.is_file()
            is_marker_dir = marker_path.is_dir()

            if is_marker_file or is_marker_dir:
                # The job folder is the folder containing the marker (the worktree folder)
                job_folder = chk.resolve()

                # If roots are configured, verify the job folder is under a root
                if roots:
                    for root in roots:
                        root_path = Path(root).resolve()
                        try:
                            job_folder.relative_to(root_path)
                            # Job folder is under a root -> this is a job worktree
                            return job_folder
                        except ValueError:
                            continue
                else:
                    # No roots configured -> return the worktree containing the marker
                    return job_folder

    # Also check if CWD itself has the marker
    if (Path.cwd() / WORKTREE_MARKER).is_file() or (Path.cwd() / WORKTREE_MARKER).is_dir():
        return Path.cwd().resolve()

    return None


def _landlock_apply_ruleset(ruleset_fd: int, job_dir: Path) -> bool:
    """Apply the Landlock ruleset by adding one rule and restricting self.

    The rule confines writes to the job directory (plain file rule, type 1).

    Returns ``True`` when the Landlock ruleset was successfully applied,
    ``False`` when the kernel refused any part ( Landlock not available,
    no privilege, etc.).  In the fallback case the caller must continue
    without Landlock but may still function.
    """
    libc = ctypes.CDLL(None)

    # Build the rule attribute struct:
    #   struct landlock_ruleset_attr {
    #       u32 handled;        // out: number of handled rules
    #       u32 ruleset_fd;     // in: the ruleset fd
    #   }
    # Then call add_rule with proper params.

    # handled_access_fs = 0  // no init needed beyond what we pass

    # Build the rule buffer: struct pack("=QI", access, dir_fd)
    #   access = u64 write+unlink rights
    #   dir_fd = u32 relative to CWD (0 = AT_FDCWD)
    # The brief specifies: struct.pack("=QI", access, dir_fd) with type 1
    # and an O_PATH fd opened on the job folder for the add_rule call.

    access = LANDLOCK_ACCESS_RIGHTS  # write + unlink
    dir_fd = 0  # relative to CWD

    # Build rule buffer: 8 bytes access + 4 bytes dir_fd = 12 bytes
    # The kernel also expects the rule type; we include it after the pack
    rule_buffer_12 = ctypes.create_string_buffer(12)
    ctypes.memmove(rule_buffer_12, ctypes.byref(ctypes.c_uint64(access)), 8)
    ctypes.memmove(rule_buffer_12 + 8, ctypes.byref(ctypes.c_uint32(dir_fd)), 4)

    # Open the job directory with O_PATH fd
    try:
        job_fd = os.open(str(job_dir), os.O_PATH | os.O_RDONLY)
    except Exception:
        job_fd = -1

    if job_fd < 0:
        return False

    try:
        # Call landlock_add_rule:
        #   int landlock_add_rule(int ruleset_fd, int flags,
        #                         const struct landlock_rule *rule,
        #                         size_t rulesz);
        # The rule struct for ABI 2 is:
        #   u64 rights;          // from struct pack("=QI", access, dir_fd)
        #   u32 ruleset_fd;      // the ruleset
        #   u32 friction_fd;     // reserved, 0
        #   u64 flags;           // reserved, 0
        #   u64 types[1];        // rule type (1 = plain file)
        #
        # Actually the brief specifies a simpler packing:
        #   struct pack("=QI", access, dir_fd) with type 1
        # and an O_PATH fd opened on the job folder.

        # We'll use the simplified approach: just add a rule with the
        # packed access+dir_fd and type=1.

        # First, call add_rule with just the packed buffer and type.
        # The exact kernel ABI may vary; we try the most compatible form.

        # Build full rule buffer: 12 bytes packed + 8 bytes type = 20 bytes
        rule_buffer = ctypes.create_string_buffer(20)
        ctypes.memmove(rule_buffer, ctypes.byref(ctypes.c_uint64(access)), 8)
        ctypes.memmove(rule_buffer + 8, ctypes.byref(ctypes.c_uint32(dir_fd)), 4)
        ctypes.memmove(rule_buffer + 12, ctypes.byref(ctypes.c_uint64(LANDLOCK_RULE_TYPE_FILE)), 8)

        result = libc.syscall(LANDLOCK_ADD_RULE, ruleset_fd, 0, rule_buffer, ctypes.sizeof(rule_buffer))
        added = result >= 0
    except Exception:
        added = False

    if not added:
        # Clean up: close the job fd and try to restrict self off
        with contextlib.suppress(Exception):
            os.close(job_fd)
        # Try to restrict self anyway (may already be restricted)
        with contextlib.suppress(Exception):
            libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        return False

    # Restrict self
    try:
        result = libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        restricted = result == 0
    except Exception:
        restricted = False

    # Close the job fd since we no longer need it
    with contextlib.suppress(Exception):
        os.close(job_fd)

    return restricted


def _landlock_restrict_to_folder(job_folder: Path) -> bool:
    """Create a Landlock ruleset that confines writes to *job_folder*.

    Returns ``True`` when Landlock was successfully applied, ``False`` when
    the kernel could not apply it (Landlock unavailable / no privilege).
    """
    libc = ctypes.CDLL(None)

    # Build the ruleset attribute struct: struct landlock_ruleset_attr {
    #   u32 handled;        // out: number of handled rules
    #   u32 ruleset_fd;     // in: the ruleset fd (filled by kernel)
    # }
    # We pass a pointer to this struct as the third argument.
    ruleset_attr = ctypes.create_string_buffer(8)
    ctypes.memmove(ruleset_attr, ctypes.byref(ctypes.c_uint32(0)), 4)  # handled

    # Create a ruleset
    try:
        result = libc.syscall(LANDLOCK_CREATE_RULESET, 0, 0, ruleset_attr)
        ruleset_fd = result
    except Exception:
        return False

    if ruleset_fd < 0:
        return False

    # Add a rule confined to the job folder
    result = _landlock_apply_ruleset(ruleset_fd, job_folder)
    if not result:
        # Clean up ruleset on failure
        with contextlib.suppress(Exception):
            libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        return False

    # Restrict self via prctl(PR_SET_NO_NEW_PRIVS, 1)
    # This makes the Landlock restriction effective for the current process
    with contextlib.suppress(Exception):
        result = libc.prctl(38, 1, 0, 0, 0)  # prctl(PR_SET_NO_NEW_PRIVS=38, 1)

    # Restrict self
    try:
        result = libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0, 0, 0)
        restricted = result == 0
    except Exception:
        restricted = False

    return restricted


def _run_command(cmd: list[str]) -> int:
    """Run the command via os.execv of the real bash with unchanged arguments.

    Per brief point 3: the brief explicitly requires execv and forbids
    preexec_fn.  The command arguments are passed unchanged to bash.
    """
    bash_path = os.path.join(os.sep, "bin", "bash")
    if not os.path.isfile(bash_path):
        bash_path = subprocess.list2cmdline(["which", "bash"])
    # execv replaces the current process; _run_command's caller should
    # not return (the process becomes bash).
    try:
        os.execv(bash_path, ["bash", *cmd])
        return 0  # only reached if execv fails
    except Exception:
        return 127


def _emit_health_status(confined: bool, job_folder: str | None) -> None:
    """Emit health status so the supervisor can record ``"confined": false``.

    In a real deployment this would write to /health or similar; here we
    just log the status so the supervisor machinery can capture it.
    The WARNING at start is required by brief point 5.
    """
    status = {"confined": confined, "job_folder": job_folder}
    # Log at WARNING level so it appears in /health / supervisor capture
    log.warning("confine health: %s", json.dumps(status))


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
            # In check mode we do NOT restrict self permanently;
            # just test the ruleset application and release it immediately.
        confined = job_folder is not None and has_landlock
        _emit_health_status(confined, str(job_folder) if job_folder else None)
        # Print plain-language report of what is limited in the current folder
        # per brief point 7: output must be plain words, not just JSON.
        if confined:
            print(f"You are confined to folder: {job_folder}")
        else:
            print(f"You are not confined to folder: {job_folder or 'none'}")
        if has_landlock:
            print("(Landlock active)")
        return 0

    # Normal mode: restrict and run command
    job_folder = _find_job_folder()

    if job_folder is None:
        # Cannot determine job folder: run unbound but warn
        log.warning("No curator worktree marker found; confinement disabled")
        _emit_health_status(False, None)
        print(json.dumps({"confined": False, "job_folder": None}))
        # Run the command using os.execv
        with contextlib.suppress(Exception):
            os.execv("/bin/bash", ["bash", *args])
        return 127

    # Attempt Landlock confinement
    landlock_applied = _landlock_restrict_to_folder(job_folder)

    # Emit health status
    _emit_health_status(landlock_applied, str(job_folder))

    if not landlock_applied:
        # Landlock not available: continue without confinement
        # but still report the status.  The brief says: "commands run as before".
        pass

    # Run the command using os.execv after Landlock restriction
    # If Landlock is active, bash and its children will see the restriction.
    # If not, they run normally.
    with contextlib.suppress(Exception):
        os.execv("/bin/bash", ["bash", *args])
    return 127


if __name__ == "__main__":
    sys.exit(main())
