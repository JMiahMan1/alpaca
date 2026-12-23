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
from .supervisor import process_group_alive


def start_drain(
    store: Store,
    *,
    minutes: int,
    reason: str,
    after_restart: Literal["resume", "stay"] = "resume",
    supervisor: Any | None = None,
) -> dict[str, Any]:
    """Enter maintenance drain mode.

    No new job or review starts. Submissions are still accepted and wait.
    Running workers go on until the deadline; at the deadline the
    maintenance loop stops them through Supervisor.stop_for_maintenance.
    """
    now_iso = utc_now_iso()
    existing = store.maintenance_get("drain_active")
    if existing == "1":
        deadline = store.maintenance_get("drain_deadline")
        return {"active": True, "deadline": deadline, "reason": store.maintenance_get("drain_reason")}

    # Fresh drain: clear the list from the previous one (problem 6).
    store.execute("DELETE FROM maintenance_jobs")

    override_s = os.environ.get("CURATOR_DRAIN_SECONDS", "").strip()
    if override_s:
        try:
            deadline_epoch = time.time() + max(0, int(override_s))
        except ValueError:
            deadline_epoch = time.time() + max(0, int(minutes)) * 60
    else:
        deadline_epoch = time.time() + max(0, int(minutes)) * 60
    deadline_iso = epoch_to_iso(deadline_epoch)

    store.maintenance_set("drain_active", "1", now_iso)
    store.maintenance_set("drain_deadline", deadline_iso, now_iso)
    store.maintenance_set("drain_reason", reason, now_iso)
    store.maintenance_set("drain_started_at", now_iso, now_iso)
    store.maintenance_set("drain_after_restart", after_restart, now_iso)

    running_jobs: list[str] = []
    for job in store.fetchall(
        "SELECT id, worktree, branch, state FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
    ):
        job_id = str(job["id"])
        running_jobs.append(job_id)
        store.maintenance_job_add(
            job_id=job_id,
            worktree=str(job["worktree"] or ""),
            branch=str(job["branch"] or ""),
            state_at_drain=str(job["state"] or ""),
            now=now_iso,
        )

    return {
        "active": True,
        "deadline": deadline_iso,
        "reason": reason,
        "after_restart": after_restart,
        "running_jobs_interrupted": running_jobs,
        "message": f"Drain started. {len(running_jobs)} running job(s) will be stopped at the deadline.",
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
    # The drain is over; clear the per-drain job list (problem 6).
    store.execute("DELETE FROM maintenance_jobs")

    return {
        "was_active": was_active,
        "message": "Maintenance drain cancelled. New jobs can start.",
    }


def drain_status(store: Store, supervisor: Any | None = None) -> dict[str, Any]:
    """Get current maintenance state. Fast: no full recovery scan."""
    active = store.maintenance_get("drain_active") == "1"
    deadline = store.maintenance_get("drain_deadline")
    reason = store.maintenance_get("drain_reason")
    started_at = store.maintenance_get("drain_started_at")
    after_restart = store.maintenance_get("drain_after_restart") or "resume"

    # Running jobs read live from DB/supervisor state.
    running_still: list[dict[str, Any]] = []
    running_rows = store.fetchall(
        "SELECT id, worktree, branch, state FROM jobs"
        " WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting', 'stopping_maintenance')"
        " ORDER BY updated_at ASC"
    )
    for job in running_rows:
        job_id = str(job["id"])
        attempt = store.fetchone(
            "SELECT process_group, session_id FROM attempts WHERE job_id=? AND ended_at IS NULL ORDER BY attempt_number DESC LIMIT 1",
            (job_id,),
        )
        pgid = str(attempt["process_group"]) if attempt and attempt.get("process_group") else None
        session_id = str(attempt["session_id"]) if attempt and attempt.get("session_id") else None
        maint = store.maintenance_job_get(job_id) or {}
        running_still.append(
            {
                "job_id": job_id,
                "worktree": str(job["worktree"] or ""),
                "branch": str(job["branch"] or ""),
                "state": str(job["state"] or ""),
                "wip_commit_sha": maint.get("wip_commit_sha"),
                "session_id": session_id or maint.get("session_id"),
                "process_alive": bool(pgid and process_group_alive(pgid)),
            }
        )

    # Running reviews read live (from supervisor if exposed, else DB).
    running_reviews: list[dict[str, Any]] = []
    if supervisor is not None and hasattr(supervisor, "running_reviews"):
        try:
            running_reviews = list(supervisor.running_reviews())
        except Exception:
            running_reviews = []
    if not running_reviews:
        for row in store.fetchall(
            "SELECT job_events.job_id AS job_id FROM job_events"
            " WHERE job_events.type='AI_REVIEW_STARTED'"
            " AND job_events.sequence > COALESCE(("
            "   SELECT e2.sequence FROM job_events e2"
            "   WHERE e2.job_id=job_events.job_id AND e2.type IN ('AI_REVIEW_COMPLETED','AI_REVIEW_FAILED')"
            "   ORDER BY e2.sequence DESC LIMIT 1), 0)"
        ):
            running_reviews.append({"job_id": str(row["job_id"])})

    safe_to_shutdown = bool(active) and not running_still and not running_reviews

    return {
        "active": active,
        "deadline": deadline,
        "reason": reason,
        "after_restart": after_restart,
        "started_at": started_at,
        "running_jobs": running_still,
        "running_reviews": running_reviews,
        "uncommitted_jobs": [],
        "safe_to_shutdown": safe_to_shutdown,
        "recovery_issues": [],
        "recovery_repaired": [],
    }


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


def maybe_backup_before_migrations(store: Store) -> None:
    """Create a backup before running migrations, if not disabled."""
    if os.environ.get("CURATOR_SKIP_BACKUP_BEFORE_MIGRATIONS", "").strip().lower() in {"1", "true", "yes"}:
        return
    backup_dir = Path("data/curator/backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    backup_path = backup_dir / f"curator-pre-migration-{timestamp}.db"
    backup_database(store, backup_path)


def maybe_backup_on_clean_stop(store: Store) -> None:
    """Create a backup on clean stop, if not disabled."""
    if os.environ.get("CURATOR_SKIP_BACKUP_ON_STOP", "").strip().lower() in {"1", "true", "yes"}:
        return
    backup_dir = Path("data/curator/backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    backup_path = backup_dir / f"curator-pre-stop-{timestamp}.db"
    backup_database(store, backup_path)


def is_review_running(store: Store, job_id: str) -> bool:
    """Check if an AI review is currently running for a job."""
    # Check ai_review_in_progress in the server - we can't access it directly from here
    # but we can check for recent AI_REVIEW_STARTED events without corresponding completion
    row = store.fetchone(
        "SELECT 1 FROM job_events WHERE job_id=? AND type='AI_REVIEW_STARTED' AND sequence > "
        "COALESCE((SELECT sequence FROM job_events WHERE job_id=? AND type IN ('AI_REVIEW_COMPLETED', 'AI_REVIEW_FAILED') ORDER BY sequence DESC LIMIT 1), 0)",
        (job_id, job_id)
    )
    return row is not None


def should_block_new_work(store: Store) -> bool:
    """Check if new work (jobs, reviews, probes, recovery, requeue) should be blocked due to maintenance drain."""
    return store.maintenance_get("drain_active") == "1"


def check_database_health(store: Store) -> dict[str, Any]:
    """Run PRAGMA quick_check and return database health status."""
    issues = []
    try:
        result = store.conn.execute("PRAGMA quick_check").fetchone()
        if result and result[0] != "ok":
            issues.append({"type": "database_corrupt", "detail": result[0]})
    except Exception as e:
        issues.append({"type": "database_check_failed", "detail": str(e)})

    # Check for missing or broken worktrees
    for job in store.fetchall("SELECT id, worktree, branch, state FROM jobs WHERE worktree IS NOT NULL AND worktree != ''"):
        job_id = str(job["id"])
        worktree = str(job["worktree"] or "")
        state = str(job["state"])
        if not worktree:
            continue
        wt_path = Path(worktree)
        if not wt_path.is_dir():
            # Finished jobs whose worktree was cleaned up are normal - don't list as issue
            if state in ("done", "failed", "cancelled", "awaiting_review"):
                continue
            issues.append({"type": "missing_worktree", "job_id": job_id, "worktree": worktree, "state": state})
            continue
        # Check if it's a valid git worktree
        try:
            result = subprocess_runner(["git", "rev-parse", "--git-dir"], cwd=worktree, timeout=10)
            if result.returncode != 0:
                if state in ("done", "failed", "cancelled", "awaiting_review"):
                    continue
                issues.append({"type": "broken_worktree", "job_id": job_id, "worktree": worktree, "state": state, "error": result.stderr})
                continue
        except (OSError, subprocess_runner.SubprocessError) as e:
            if state in ("done", "failed", "cancelled", "awaiting_review"):
                continue
            issues.append({"type": "broken_worktree", "job_id": job_id, "worktree": worktree, "state": state, "error": str(e)})
            continue

    return {"issues": issues, "repaired": []}


def check_orphaned_processes(store: Store) -> list[dict[str, Any]]:
    """Check for leftover processes Curator started (via attempt process_group).

    A process group id can be reused after a reboot: compare the start time
    or the command before calling it Curator's own.
    """
    issues = []
    for attempt in store.fetchall("SELECT id, job_id, process_group, started_at FROM attempts WHERE ended_at IS NULL AND process_group IS NOT NULL AND process_group != ''"):
        pgid_text = str(attempt["process_group"])
        try:
            pgid = int(pgid_text)
            # Check if process group exists
            os.killpg(pgid, 0)
            # Process exists but attempt is not ended - could be stale
            job_id = str(attempt["job_id"])
            job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            job_state = str(job["state"]) if job else "unknown"
            if job_state in ("done", "failed", "cancelled", "awaiting_review"):
                # Check if this process is actually ours by looking at the command
                # This is a best-effort check; we can't reliably identify Curator's processes
                # without more metadata. For now, flag as potential orphan.
                issues.append({"type": "orphaned_process", "attempt_id": attempt["id"], "job_id": job_id, "pgid": pgid, "job_state": job_state})
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            # Process doesn't exist or can't check - not an issue
            pass
    return issues
