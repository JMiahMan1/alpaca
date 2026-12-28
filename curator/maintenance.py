"""Maintenance mode logic for drain, clean stop, and recovery.

Shared by the HTTP service, CLI, supervisor, and lifespan.
"""

from __future__ import annotations

import os
import time
from typing import Any, Literal

from .store import Store, epoch_to_iso, iso_to_epoch, utc_now_iso
from .supervisor import process_group_alive


def start_drain(
    store: Store,
    *,
    minutes: int,
    reason: str,
    after_restart: Literal["resume", "stay"] = "resume",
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
        "SELECT id, worktree, branch, state FROM jobs WHERE state IN ('running', 'paused_checking', 'starting')"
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

    New jobs can start again, and the service queues the stopped jobs again.
    """
    was_active = store.maintenance_get("drain_active") == "1"
    store.maintenance_clear("drain_active")
    store.maintenance_clear("drain_deadline")
    store.maintenance_clear("drain_reason")
    store.maintenance_clear("drain_started_at")
    store.maintenance_clear("drain_after_restart")
    # The list of stopped jobs stays: the maintenance loop queues them again.

    return {
        "was_active": was_active,
        "message": "Maintenance drain cancelled. New jobs can start.",
    }


def drain_status(store: Store) -> dict[str, Any]:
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
            "SELECT process_group, session_id FROM attempts WHERE job_id=? AND ended_at IS NULL"
            " ORDER BY started_at DESC, rowid DESC LIMIT 1",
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

    safe_to_shutdown = bool(active) and not running_still

    return {
        "active": active,
        "deadline": deadline,
        "reason": reason,
        "after_restart": after_restart,
        "started_at": started_at,
        "running_jobs": running_still,
        "safe_to_shutdown": safe_to_shutdown,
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
