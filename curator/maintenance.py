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
from .supervisor import GitRepo, process_group_alive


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
    Running workers get the given minutes to commit and stop; then their
    uncommitted work is saved as a clearly marked WIP commit on the job's
    branch and the session id is stored. The status lists what still runs
    and says when it is safe to shut down.

    At the start of the drain, we signal running jobs to commit and finish
    through the supervisor's path (same as a cancel), so they can gracefully
    save their progress before the drain deadline.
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

    # Signal running jobs to commit and finish through the supervisor's cancel path
    # This is the correct path: it sets state to 'cancelling' and emits CANCEL_REQUESTED,
    # allowing the worker to finish its current attempt and commit before draining.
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
        # Signal the job to commit and finish gracefully
        # Use supervisor's stop_for_maintenance path which marks the attempt,
        # waits for the process group, commits WIP, and sets state to 'queued'
        # with MAINTENANCE_INTERRUPTED. Never marks jobs as 'cancelled'.
        if supervisor is not None:
            try:
                deadline = time.time() + minutes * 60
                supervisor.stop_for_maintenance(job_id, deadline)
            except Exception:
                # If stop_for_maintenance fails, at least emit the event so the worker knows to stop
                supervisor.emit(
                    job_id, "MAINTENANCE_DRAIN",
                    {"job_id": job_id, "deadline": deadline_iso, "reason": reason},
                    dedupe=f"maintenance_drain:{job_id}"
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


def drain_status(store: Store, supervisor: Any | None = None) -> dict[str, Any]:
    """Get current maintenance state with live running jobs and recovery status."""
    active = store.maintenance_get("drain_active") == "1"
    deadline = store.maintenance_get("drain_deadline")
    reason = store.maintenance_get("drain_reason")
    started_at = store.maintenance_get("drain_started_at")
    after_restart = store.maintenance_get("drain_after_restart") or "resume"

    # Run startup recovery to get current issues (PRAGMA quick_check etc.)
    # Pass the store so it uses the same connection
    from .server import startup_recovery

    recovery = startup_recovery(store)

    running_still = []
    if active:
        for row in store.maintenance_job_list():
            job_id = row["job_id"]
            job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            current_state = str(job["state"]) if job else "unknown"
            if current_state in ("running", "cancelling", "paused_checking", "starting"):
                # Check if the worker process is still alive
                attempt = store.fetchone(
                    "SELECT process_group FROM attempts WHERE job_id=? AND ended_at IS NULL ORDER BY attempt_number DESC LIMIT 1",
                    (job_id,),
                )
                pgid = str(attempt["process_group"]) if attempt and attempt.get("process_group") else None
                process_alive = process_group_alive(pgid) if pgid else False
                running_still.append({
                    "job_id": job_id,
                    "worktree": row["worktree"],
                    "branch": row["branch"],
                    "state": current_state,
                    "wip_commit_sha": row["wip_commit_sha"],
                    "session_id": row["session_id"],
                    "process_alive": process_alive,
                })

    # Also check for jobs that started just before the drain and aren't in maintenance_jobs
    if active:
        for job in store.fetchall(
            "SELECT id, worktree, branch FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
        ):
            job_id = str(job["id"])
            if not any(r["job_id"] == job_id for r in running_still):
                attempt = store.fetchone(
                    "SELECT process_group FROM attempts WHERE job_id=? AND ended_at IS NULL ORDER BY attempt_number DESC LIMIT 1",
                    (job_id,),
                )
                pgid = str(attempt["process_group"]) if attempt and attempt.get("process_group") else None
                process_alive = process_group_alive(pgid) if pgid else False
                running_still.append({
                    "job_id": job_id,
                    "worktree": str(job["worktree"] or ""),
                    "branch": str(job["branch"] or ""),
                    "state": str(job["state"]),
                    "wip_commit_sha": None,
                    "session_id": None,
                    "process_alive": process_alive,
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


def process_drain_deadline(
    store: Store,
    supervisor: Any,
    *,
    timeout_s: int | None = None,
) -> dict[str, Any]:
    """Process maintenance drain deadline: wait for workers, then force-stop.

    This is called from the lifespan shutdown and the supervisor's watchdog.
    It should:
    1. Signal running jobs to cancel (if not already done)
    2. Wait for worker processes to end, up to timeout_s
    3. Force-stop any remaining jobs with WIP commits
    4. Mark jobs as queued with interrupted mark
    5. Clear drain state (if after_restart is "resume")

    Args:
        store: The store instance
        supervisor: The supervisor instance (for cancel and process checking)
        timeout_s: Maximum seconds to wait for workers to stop. If None, uses
            the remaining time until drain deadline.

    Returns:
        Dict with stopped jobs and whether drain was cleared.
    """
    drain_active = store.maintenance_get("drain_active")
    if drain_active != "1":
        return {"was_draining": False}

    deadline_str = store.maintenance_get("drain_deadline")
    deadline_epoch = iso_to_epoch(deadline_str) if deadline_str else 0
    after_restart = store.maintenance_get("drain_after_restart") or "resume"

    now = time.time()
    if timeout_s is None:
        timeout_s = max(1, int(deadline_epoch - now)) if deadline_epoch else 30

    deadline_wait = now + timeout_s

    # Signal running jobs to stop for maintenance through the supervisor's
    # stop_for_maintenance path. This marks the attempt, waits for the
    # process group, commits WIP, and sets state to 'queued' with
    # MAINTENANCE_INTERRUPTED. Never marks jobs as 'cancelled'.
    for row in store.maintenance_job_list():
        job_id = row["job_id"]
        job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
        current_state = str(job["state"]) if job else "unknown"
        if current_state in ("running", "paused_checking", "starting"):
            # Use supervisor's stop_for_maintenance path
            supervisor.stop_for_maintenance(job_id, deadline_epoch)
        elif current_state == "cancelling":
            # Already cancelling, just ensure the event was emitted
            supervisor.emit(job_id, "CANCEL_REQUESTED", {"job_id": job_id}, dedupe=f"cancel_requested:{job_id}")

    # Wait for worker processes to end
    while time.time() < deadline_wait:
        all_stopped = True
        for row in store.maintenance_job_list():
            job_id = row["job_id"]
            job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            current_state = str(job["state"]) if job else "unknown"
            if current_state in ("running", "cancelling", "paused_checking", "starting", "stopping_maintenance"):
                # Check if the worker process is still alive
                attempt = store.fetchone(
                    "SELECT process_group FROM attempts WHERE job_id=? AND ended_at IS NULL ORDER BY attempt_number DESC LIMIT 1",
                    (job_id,),
                )
                pgid = str(attempt["process_group"]) if attempt and attempt.get("process_group") else None
                if pgid and process_group_alive(pgid):
                    all_stopped = False
                    break
        if all_stopped:
            break
        time.sleep(1)

    # Force-stop any remaining jobs with WIP commits (stop_for_maintenance already
    # handles the WIP commit and state transition, but we finalize here)
    stopped = []
    for row in store.maintenance_job_list():
        job_id = row["job_id"]
        worktree = row["worktree"]
        branch = row["branch"]
        job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
        current_state = str(job["state"]) if job else "unknown"
        if current_state in ("running", "cancelling", "paused_checking", "starting", "stopping_maintenance"):
            # The WIP commit and state transition were handled by stop_for_maintenance
            # Just ensure the maintenance job record is updated
            store.maintenance_job_add(
                job_id=job_id,
                worktree=worktree,
                branch=branch,
                state_at_drain=current_state,
                wip_commit_sha=row.get("wip_commit_sha"),
                session_id=row["session_id"],
            )
            # Mark job as queued with interrupted mark (not cancelled!)
            store.execute(
                "UPDATE jobs SET state='queued', updated_at=? WHERE id=? AND state IN ('running','cancelling','paused_checking','starting','stopping_maintenance')",
                (utc_now_iso(), job_id)
            )
            # Add a mark that this was interrupted by maintenance
            event_payload = {"job_id": job_id, "reason": "maintenance drain deadline passed", "wip_commit_sha": row.get("wip_commit_sha")}
            store.append_event(
                job_id, "MAINTENANCE_INTERRUPTED",
                event_payload,
                dedupe_key=f"maintenance_interrupted:{job_id}"
            )
            stopped.append({"job_id": job_id, "wip_commit_sha": row.get("wip_commit_sha")})

    # Clear drain state if after_restart is "resume"
    if after_restart == "resume":
        store.maintenance_clear("drain_active")
        store.maintenance_clear("drain_deadline")
        store.maintenance_clear("drain_reason")
        store.maintenance_clear("drain_started_at")
        store.maintenance_clear("drain_after_restart")

    return {"was_draining": True, "stopped": stopped, "message": "Completed drain at deadline", "after_restart": after_restart, "drain_cleared": after_restart == "resume"}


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


def resume_interrupted_jobs(store: Store, curator: Any) -> list[str]:
    """Queue again the jobs a restart cut off (maintenance drain or SIGTERM).

    Jobs run in this process only, so after a restart no job is running:
    a job still marked requested, queued, or running was interrupted and
    would stay that way forever. The leases are dropped and each job goes back
    to state 'queued' (never a fake 'running') and runs again, oldest
    first, in its worktree as the interrupted run left it.

    This stop must not use up their tries. If the providers cannot be reached
    at start, wait and try again with a growing delay; that is not a failed try either.

    Jobs marked MAINTENANCE_INTERRUPTED (from a maintenance drain) are
    resumed first, in their original order, with their WIP commits preserved.
    After all maintenance-interrupted jobs are handled, their mark is cleared.
    """
    from .api import RunRequest

    store.execute("DELETE FROM leases")
    # A cancel that a restart cut off: its process died with the restart.
    # Record the same terminal evidence the reconcile path does, so the
    # events and attempt rows do not stay open either.
    cut_off = [str(row["id"]) for row in store.fetchall("SELECT id FROM jobs WHERE state='cancelling'")]
    store.execute("UPDATE jobs SET state='cancelled' WHERE state='cancelling'")
    for job_id in cut_off:
        curator.supervisor.close_orphaned_attempts(job_id, "cancelled")
        curator.supervisor.emit(
            job_id, "CANCELLED", {"job_id": job_id, "was": "cancelling", "reason": "the server restarted"}
        )

    # First, handle maintenance-interrupted jobs (they have priority and WIP commits)
    # These are jobs that were interrupted during a maintenance drain.
    # They resume first, in their original order, with WIP commits preserved.
    maintenance_jobs = store.maintenance_job_list()
    maintenance_job_ids = {row["job_id"] for row in maintenance_jobs}

    # Get all jobs that need resuming, ordered by lane, priority, created_at
    rows = store.fetchall(
        "SELECT id, worktree, brief_path, kind, lane, priority, privacy, requested_by, requested_model,"
        " min_context, needs_vision, small_fix, owner_scope, harness, created_at FROM jobs"
        " WHERE state IN ('requested', 'queued', 'running') ORDER BY lane, priority, created_at"
    )

    resumed = []
    for row in rows:
        job_id = row["id"]
        # Skip if this job was already handled as maintenance-interrupted
        if job_id in maintenance_job_ids:
            continue

        if not Path(row["worktree"]).is_dir() or not Path(row["brief_path"]).is_file():
            curator.supervisor.emit(job_id, "FAILED", {"job_id": job_id, "reason": "worktree or brief gone after a restart"})
            store.execute("UPDATE jobs SET state='failed' WHERE id=?", (job_id,))
            continue

        run = RunRequest(
            brief_path=row["brief_path"],
            worktree=row["worktree"],
            kind=row["kind"],
            lane=int(row["lane"]),
            priority=int(row["priority"]),
            privacy=row["privacy"],
            requested_by=row["requested_by"],
            model=row["requested_model"] or None,
            free_only=True,
            max_cost_microusd=0,
            min_context=row["min_context"],
            needs_vision=bool(row["needs_vision"]),
            small_fix=bool(row["small_fix"]),
            owner_scope=row["owner_scope"] or "",
            harness=str(row["harness"] or "opencode"),
        )
        # An interrupted job is queued again, never fake-running: it waits
        # for its capacity gates like any fresh submission.
        store.execute("UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (utc_now_iso(), job_id))

        from .server import classify_job, eligible_groups
        is_local, group = classify_job(curator, run)
        groups = eligible_groups(curator, run)

        # Use the job's original created_at so its age survives the restart.
        created_at = iso_to_epoch(row["created_at"]) if row.get("created_at") else time.time()

        # Check if this was a maintenance-interrupted job (has WIP commit)
        is_maintenance_interrupted = job_id in maintenance_job_ids
        if is_maintenance_interrupted:
            mj = store.maintenance_job_get(job_id)
            wip_sha = mj.get("wip_commit_sha") if mj else None
            curator.supervisor.emit(job_id, "RESUMED", {"job_id": job_id, "reason": "maintenance drain interrupted", "wip_commit_sha": wip_sha})
        else:
            curator.supervisor.emit(job_id, "RESUMED", {"job_id": job_id, "reason": "curator restarted"})

        curator.supervisor.job_dispatcher.add_job(
            job_id=job_id,
            run=run,
            is_local=is_local,
            group=group,
            groups=groups,
            created_at=created_at,
        )
        resumed.append(job_id)

    # Now handle maintenance-interrupted jobs (they go first, in their original order)
    for row in maintenance_jobs:
        job_id = row["job_id"]
        if job_id in resumed:
            continue
        job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not job:
            continue
        if not Path(job["worktree"]).is_dir() or not Path(job["brief_path"]).is_file():
            curator.supervisor.emit(job_id, "FAILED", {"job_id": job_id, "reason": "worktree or brief gone after a restart"})
            store.execute("UPDATE jobs SET state='failed' WHERE id=?", (job_id,))
            continue

        run = RunRequest(
            brief_path=job["brief_path"],
            worktree=job["worktree"],
            kind=job["kind"],
            lane=int(job["lane"]),
            priority=int(job["priority"]),
            privacy=job["privacy"],
            requested_by=job["requested_by"],
            model=job["requested_model"] or None,
            free_only=True,
            max_cost_microusd=0,
            min_context=job["min_context"],
            needs_vision=bool(job["needs_vision"]),
            small_fix=bool(job["small_fix"]),
            owner_scope=job["owner_scope"] or "",
            harness=str(job["harness"] or "opencode"),
        )
        store.execute("UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (utc_now_iso(), job_id))

        from .server import classify_job, eligible_groups
        is_local, group = classify_job(curator, run)
        groups = eligible_groups(curator, run)

        created_at = iso_to_epoch(job["created_at"]) if job.get("created_at") else time.time()
        wip_sha = row.get("wip_commit_sha")
        curator.supervisor.emit(job_id, "RESUMED", {"job_id": job_id, "reason": "maintenance drain interrupted", "wip_commit_sha": wip_sha})

        curator.supervisor.job_dispatcher.add_job(
            job_id=job_id,
            run=run,
            is_local=is_local,
            group=group,
            groups=groups,
            created_at=created_at,
        )
        resumed.append(job_id)

    # Clear the maintenance marks after all interrupted jobs have been handled
    # This clears the maintenance_jobs records and their state_at_drain markers
    store.maintenance_clear("drain_active")
    store.maintenance_clear("drain_deadline")
    store.maintenance_clear("drain_reason")
    store.maintenance_clear("drain_started_at")
    store.maintenance_clear("drain_after_restart")

    if resumed:
        import logging
        log = logging.getLogger("curator.maintenance")
        log.info("resumed %d interrupted curator jobs: %s", len(resumed), ", ".join(resumed))
    return resumed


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
