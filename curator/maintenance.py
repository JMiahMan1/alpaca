"""Maintenance mode logic for drain, clean stop, and recovery.

Shared by the HTTP service, CLI, supervisor, and lifespan.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

from .harness import subprocess_runner
from .store import Store, epoch_to_iso, iso_to_epoch, utc_now_iso
from .supervisor import GitRepo


def start_drain(
    store: Store,
    *,
    minutes: int,
    reason: str,
    after_restart: Literal["resume", "stay"] = "resume",
) -> dict[str, Any]:
    """Enter maintenance drain mode.

    No new job or review starts. Submissions are still accepted and wait.
    Running workers get the given minutes to commit and stop; then their
    uncommitted work is saved as a clearly marked WIP commit on the job's
    branch and the session id is stored. The status lists what still runs
    and says when it is safe to shut down.
    """
    now_iso = utc_now_iso()
    existing = store.maintenance_get("drain_active")
    if existing == "1":
        deadline = store.maintenance_get("drain_deadline")
        return {"active": True, "deadline": deadline, "reason": store.maintenance_get("drain_reason")}

    # Calculate deadline
    deadline_epoch = time.time() + minutes * 60
    deadline_iso = epoch_to_iso(deadline_epoch)

    # Set drain state
    store.maintenance_set("drain_active", "1", now_iso)
    store.maintenance_set("drain_deadline", deadline_iso, now_iso)
    store.maintenance_set("drain_reason", reason, now_iso)
    store.maintenance_set("drain_started_at", now_iso, now_iso)
    store.maintenance_set("drain_after_restart", after_restart, now_iso)

    # Interrupt running jobs: they will see the drain state and commit/stop
    running_jobs = []
    for job in store.fetchall(
        "SELECT id, worktree, branch FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
    ):
        job_id = str(job["id"])
        worktree = str(job["worktree"] or "")
        branch = str(job["branch"] or "")
        if not worktree or not Path(worktree).is_dir():
            continue
        running_jobs.append({"job_id": job_id, "worktree": worktree, "branch": branch})
        store.maintenance_job_add(
            job_id=job_id,
            worktree=worktree,
            branch=branch,
            state_at_drain=store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"],
            now=now_iso,
        )

    return {
        "active": True,
        "deadline": deadline_iso,
        "reason": reason,
        "after_restart": after_restart,
        "running_jobs_interrupted": [j["job_id"] for j in running_jobs],
        "message": f"Drain started. {len(running_jobs)} running job(s) signaled to stop.",
    }


def cancel_drain(store: Store) -> dict[str, Any]:
    """Cancel maintenance drain mode.

    New jobs can start again. Interrupted jobs that were marked for drain
    remain in the queue and will resume when their gates open.
    """
    was_active = store.maintenance_get("drain_active") == "1"
    store.maintenance_clear("drain_active")
    store.maintenance_clear("drain_deadline")
    store.maintenance_clear("drain_reason")
    store.maintenance_clear("drain_started_at")
    store.maintenance_clear("drain_after_restart")

    return {
        "was_active": was_active,
        "message": "Maintenance drain cancelled. New jobs can start.",
    }


def drain_status(store: Store) -> dict[str, Any]:
    """Get current maintenance state with live running jobs and recovery status."""
    active = store.maintenance_get("drain_active") == "1"
    deadline = store.maintenance_get("drain_deadline")
    reason = store.maintenance_get("drain_reason")
    started_at = store.maintenance_get("drain_started_at")
    after_restart = store.maintenance_get("drain_after_restart") or "resume"

    # Run startup recovery to get current issues (PRAGMA quick_check etc.)
    from .server import startup_recovery

    recovery = startup_recovery(store)

    running_still = []
    if active:
        for row in store.maintenance_job_list():
            job_id = row["job_id"]
            job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            current_state = str(job["state"]) if job else "unknown"
            if current_state in ("running", "cancelling", "paused_checking", "starting"):
                running_still.append({
                    "job_id": job_id,
                    "worktree": row["worktree"],
                    "branch": row["branch"],
                    "state": current_state,
                    "wip_commit_sha": row["wip_commit_sha"],
                    "session_id": row["session_id"],
                })

    # Also check for jobs that started just before the drain and aren't in maintenance_jobs
    if active:
        for job in store.fetchall(
            "SELECT id, worktree, branch FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
        ):
            job_id = str(job["id"])
            if not any(r["job_id"] == job_id for r in running_still):
                running_still.append({
                    "job_id": job_id,
                    "worktree": str(job["worktree"] or ""),
                    "branch": str(job["branch"] or ""),
                    "state": str(job["state"]),
                    "wip_commit_sha": None,
                    "session_id": None,
                })

    # Safe to shut down when nothing runs and nothing is uncommitted
    uncommitted_jobs = []
    for job in running_still:
        wt = job.get("worktree")
        if wt and Path(wt).is_dir():
            try:
                result = subprocess_runner(["git", "status", "--porcelain"], cwd=wt, timeout=10)
                if result.returncode == 0 and result.stdout.strip():
                    uncommitted_jobs.append(job["job_id"])
            except Exception:
                pass

    safe_to_shutdown = active and not running_still and not uncommitted_jobs

    return {
        "active": active,
        "deadline": deadline,
        "reason": reason,
        "after_restart": after_restart,
        "started_at": started_at,
        "running_jobs": running_still,
        "uncommitted_jobs": uncommitted_jobs,
        "safe_to_shutdown": safe_to_shutdown,
        "recovery_issues": recovery.get("issues", []),
        "recovery_repaired": recovery.get("repaired", []),
    }


def complete_drain_on_startup(store: Store) -> dict[str, Any]:
    """Handle maintenance drain state on startup.

    If a drain was active when the service stopped, complete it:
    - Force-stop any still-running jobs with WIP commits
    - Clear the drain state so new jobs can start (respecting after_restart setting)
    """
    drain_active = store.maintenance_get("drain_active")
    if drain_active != "1":
        return {"was_draining": False}

    deadline_str = store.maintenance_get("drain_deadline")
    deadline_epoch = iso_to_epoch(deadline_str) if deadline_str else 0
    now = time.time()

    # Check after_restart setting
    after_restart = store.maintenance_get("drain_after_restart") or "resume"

    # If deadline hasn't passed and after_restart is "stay", keep draining
    if deadline_epoch and now < deadline_epoch and after_restart == "stay":
        return {"was_draining": True, "deadline": deadline_str, "message": "Drain still in progress from previous run", "after_restart": "stay"}

    # Deadline passed or after_restart is "resume": force-stop remaining jobs
    stopped = []
    for row in store.maintenance_job_list():
        job_id = row["job_id"]
        worktree = row["worktree"]
        branch = row["branch"]
        job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
        current_state = str(job["state"]) if job else "unknown"
        if current_state in ("running", "cancelling", "paused_checking", "starting"):
            # Try to commit WIP
            wip_sha = None
            if worktree and Path(worktree).is_dir():
                try:
                    result = subprocess_runner(["git", "status", "--porcelain"], cwd=worktree, timeout=30)
                    if result.returncode == 0 and result.stdout.strip():
                        git = GitRepo(worktree, subprocess_runner)
                        wip_sha = git.commit(
                            "WIP: maintenance drain checkpoint (startup recovery)",
                            "Curator <curator@localhost>"
                        )
                except Exception:
                    pass
            # Update maintenance job record
            store.maintenance_job_add(
                job_id=job_id,
                worktree=worktree,
                branch=branch,
                state_at_drain=current_state,
                wip_commit_sha=wip_sha,
                session_id=row["session_id"],
            )
            # Mark job as queued with interrupted mark (not cancelled!)
            store.execute(
                "UPDATE jobs SET state='queued', updated_at=? WHERE id=? AND state IN ('running','cancelling','paused_checking','starting')",
                (utc_now_iso(), job_id)
            )
            # Add a mark that this was interrupted by maintenance
            store.append_event(
                job_id, "MAINTENANCE_INTERRUPTED",
                {"job_id": job_id, "reason": "maintenance drain", "wip_commit_sha": wip_sha},
                dedupe_key=f"maintenance_interrupted:{job_id}"
            )
            stopped.append({"job_id": job_id, "wip_commit_sha": wip_sha})

    # Clear drain state only if after_restart is "resume" (SIGTERM is always "resume")
    if after_restart == "resume":
        store.maintenance_clear("drain_active")
        store.maintenance_clear("drain_deadline")
        store.maintenance_clear("drain_reason")
        store.maintenance_clear("drain_started_at")
        store.maintenance_clear("drain_after_restart")

    return {"was_draining": True, "stopped": stopped, "message": "Completed drain from previous run", "after_restart": after_restart}


def is_drain_active(store: Store) -> bool:
    """Check if a maintenance drain is currently active."""
    return store.maintenance_get("drain_active") == "1"


def get_drain_deadline(store: Store) -> float | None:
    """Get the drain deadline as epoch seconds, or None if not set."""
    deadline_str = store.maintenance_get("drain_deadline")
    if not deadline_str:
        return None
    return iso_to_epoch(deadline_str)


def backup_database(store: Store, destination: str | os.PathLike[str]) -> None:
    """Create a backup of the database using SQLite's backup API.

    This creates a consistent snapshot without locking the database for long.
    Writes to a temporary name and renames atomically.
    """

    dest_path = Path(destination)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to temp name first
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    # Use the main thread's connection for the backup
    source_conn = store.conn
    with sqlite3.connect(str(temp_path)) as dest_conn:
        source_conn.backup(dest_conn)
    # Atomic rename
    temp_path.replace(dest_path)

    # Keep only limited number of backups (setting: CURATOR_MAX_BACKUPS, default 10)
    max_backups = int(os.environ.get("CURATOR_MAX_BACKUPS", "10"))
    backup_dir = dest_path.parent
    backups = sorted(backup_dir.glob("curator-*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_backup in backups[max_backups:]:
        with contextlib.suppress(OSError):
            old_backup.unlink()


def list_backups() -> list[dict[str, Any]]:
    """List available database backups."""
    backup_dir = Path("data/curator/backups")
    if not backup_dir.is_dir():
        return []
    backups = sorted(backup_dir.glob("curator-*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "file": str(b),
            "size": b.stat().st_size,
            "mtime": b.stat().st_mtime,
        }
        for b in backups
    ]


def restore_database(store: Store, source: str | os.PathLike[str]) -> None:
    """Restore the database from a backup using SQLite's backup API.

    This replaces the current database with the backup. The connection is
    reopened after the restore. Uses SQLite's backup API into a closed
    database, then removes -wal and -shm files.
    """
    source_path = Path(source)
    if not source_path.is_file():
        raise RuntimeError(f"backup file not found: {source_path}")

    # Verify backup integrity first
    with sqlite3.connect(str(source_path)) as src_conn:
        result = src_conn.execute("PRAGMA quick_check").fetchone()
        if result and result[0] != "ok":
            raise RuntimeError(f"backup quick_check failed: {result[0]}")

    # Close current connection
    store.close()

    target_path = store.path
    # Use SQLite's backup API to restore into a closed database
    with sqlite3.connect(str(target_path)) as tgt_conn, sqlite3.connect(str(source_path)) as src_conn:
        src_conn.backup(tgt_conn)

    # Remove any WAL/SHM files from the target (already cleaned up by backup API)
    for suffix in ["-wal", "-shm"]:
        wal_path = target_path.with_suffix(target_path.suffix + suffix)
        if wal_path.exists():
            with contextlib.suppress(OSError):
                wal_path.unlink()

    # Reopen connection (will happen on next access)
