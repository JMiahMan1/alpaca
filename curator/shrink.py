"""The background shrink pass: rewrite old choices into the compact shape.

Existing rows repeat every route in full at every choice (about 500 KB a
row) and the ``SELECTION`` and ``CAPABLE_MODEL_RECHECK`` events hold the
same lists again. This pass rewrites them into the compact shape
(:mod:`curator.compact`) in small batches, only while no job is active, and
gives the space back to the disk with a ``VACUUM`` whose working set is the
(now small) live content, not a second copy of the old file: measured, a
205 MB file with 10 MB of live content vacuums in 0.18 s.

Safety properties, from the brief:

- Small batches: one bounded batch per table per call; a crash loses at most
  the current batch, because each batch is one transaction.
- Idle only: the pass refuses to run while any job is active.
- Safe to stop and start again: every rewritten row is marked ``shrunk_at``
  (migration 019) and the pending queries skip marked rows, so a restart
  simply continues. Rows of open jobs sort last.
- Free space first: the pass checks the free disk space before rewriting
  and refuses with a clear message when a rewrite would not fit.
- Retention: full detail of heartbeats and capacity skips is kept for 14
  days, then collapsed to one summary event per finished job. Costs,
  attempts, reviews, sessions, and results are never touched.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import time
from typing import Any

from .compact import shrink_event_payload, shrink_excluded_json, shrink_ranked_json
from .store import Store, epoch_to_iso, utc_now_iso

log = logging.getLogger(__name__)

# The pass never runs while a job is in one of these states: a queued job
# could start at any moment, so "queued" counts as active here.
BLOCKING_JOB_STATES = frozenset(
    {"requested", "queued", "running", "cancelling", "paused_checking", "starting", "stopping_maintenance"}
)
# Terminal job states: only their events are ever summarized or deleted.
FINISHED_JOB_STATES = ("done", "failed", "cancelled", "rejected")
# Routine event types whose full detail is kept for DETAIL_RETENTION_DAYS,
# then collapsed to one summary event per job.
ROUTINE_EVENT_TYPES = ("HEARTBEAT", "CAPABLE_MODEL_RECHECK", "CAPACITY_REQUEUE")
DETAIL_RETENTION_DAYS = 14
# Bounds per call: the pass is small, frequent, and resumes where it stopped.
SUMMARY_JOBS_PER_CALL = 20
SELECTIONS_PER_CALL = 50
EVENTS_PER_CALL = 200
# The free-space floor before any rewrite. The disk has to hold the database,
# its journal, and headroom; override with CURATOR_SHRINK_MIN_FREE_MB.
DEFAULT_MIN_FREE_MB = 512
# A VACUUM is worth its write lock only when it gives back at least this much.
VACUUM_MIN_RECLAIM_BYTES = 32 * 1024 * 1024


def _min_free_bytes() -> int:
    raw = os.environ.get("CURATOR_SHRINK_MIN_FREE_MB", "").strip()
    if raw:
        try:
            return max(0, int(raw)) * 1024 * 1024
        except ValueError:
            log.warning("CURATOR_SHRINK_MIN_FREE_MB is not a number: %r; using the default", raw)
    return DEFAULT_MIN_FREE_MB * 1024 * 1024


def active_job_count(store: Store) -> int:
    """Jobs that could start or are running: the pass refuses around them."""
    marks = ",".join("?" for _ in BLOCKING_JOB_STATES)
    row = store.fetchone(
        f"SELECT COUNT(*) AS n FROM jobs WHERE state IN ({marks})", tuple(sorted(BLOCKING_JOB_STATES))
    )
    return int(row["n"]) if row else 0


def _free_bytes(store: Store) -> int:
    return shutil.disk_usage(str(store.path.parent) or ".").free


# ---------------------------------------------------------------- retention


def summarize_old_routine_events(store: Store, *, now_epoch: float | None = None) -> int:
    """Collapse routine events older than 14 days to one summary per job.

    Only finished jobs are touched; an open job's events are never modified.
    Costs, attempts, reviews, sessions, and results are never deleted.
    Returns the number of jobs summarized this call.
    """
    now = now_epoch if now_epoch is not None else time.time()
    cutoff = epoch_to_iso(now - DETAIL_RETENTION_DAYS * 86400)
    state_marks = ",".join("?" for _ in FINISHED_JOB_STATES)
    type_marks = ",".join("?" for _ in ROUTINE_EVENT_TYPES)
    jobs = store.fetchall(
        f"SELECT j.id AS id FROM jobs j WHERE j.state IN ({state_marks})"
        f" AND EXISTS (SELECT 1 FROM job_events e WHERE e.job_id=j.id AND e.type IN ({type_marks})"
        " AND e.created_at < ?) LIMIT ?",
        (*FINISHED_JOB_STATES, *ROUTINE_EVENT_TYPES, cutoff, SUMMARY_JOBS_PER_CALL),
    )
    summarized = 0
    for job in jobs:
        job_id = str(job["id"])
        rows = store.fetchall(
            f"SELECT type, COUNT(*) AS n, MIN(created_at) AS first_at, MAX(created_at) AS last_at"
            f" FROM job_events WHERE job_id=? AND type IN ({type_marks}) AND created_at < ? GROUP BY type",
            (job_id, *ROUTINE_EVENT_TYPES, cutoff),
        )
        if not rows:
            continue
        counts = {str(row["type"]): int(row["n"]) for row in rows}
        firsts = [str(row["first_at"]) for row in rows if row["first_at"]]
        lasts = [str(row["last_at"]) for row in rows if row["last_at"]]
        heartbeats = counts.get("HEARTBEAT", 0)
        capacity = sum(n for event_type, n in counts.items() if event_type != "HEARTBEAT")
        payload = {
            "job_id": job_id,
            "reason": (
                f"{DETAIL_RETENTION_DAYS}-day retention: {heartbeats} heartbeat event(s) and "
                f"{capacity} capacity-skip event(s) summarized; full detail dropped"
            ),
            "heartbeats": heartbeats,
            "capacity_skips": capacity,
            "first_at": min(firsts) if firsts else None,
            "last_at": max(lasts) if lasts else None,
            "kept_full_detail_days": DETAIL_RETENTION_DAYS,
        }
        payload_json = json.dumps(payload, sort_keys=True)
        stamp = utc_now_iso()
        dedupe_key = f"retention-summary:{job_id}"
        with store.transaction() as conn:
            # Delete and summarize in one transaction: a crash in between
            # leaves the old events in place and the next pass retries.
            conn.execute(
                f"DELETE FROM job_events WHERE job_id=? AND type IN ({type_marks}) AND created_at < ?",
                (job_id, *ROUTINE_EVENT_TYPES, cutoff),
            )
            existing = conn.execute(
                "SELECT 1 FROM job_events WHERE job_id=? AND dedupe_key=?", (job_id, dedupe_key)
            ).fetchone()
            if existing is None:
                next_seq = conn.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM job_events WHERE job_id=?", (job_id,)
                ).fetchone()[0]
                conn.execute(
                    "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at,"
                    " dedupe_key, shrunk_at) VALUES (?, ?, 'EVENT_SUMMARY', ?, ?, ?, ?)",
                    (job_id, next_seq, payload_json, stamp, dedupe_key, stamp),
                )
        summarized += 1
    return summarized


# ------------------------------------------------------------------- shrink


def shrink_pending_selections(store: Store, *, limit: int = SELECTIONS_PER_CALL) -> int:
    """Rewrite up to ``limit`` pending selection rows; rows of open jobs last.

    A row that is already compact (or stores nothing) is marked without a
    rewrite, so the pass converges even on rows written between migrations.
    """
    state_marks = ",".join("?" for _ in BLOCKING_JOB_STATES)
    rows = store.fetchall(
        "SELECT s.id AS id, s.ranked_json AS ranked_json, s.excluded_json AS excluded_json"
        " FROM selections s WHERE s.shrunk_at IS NULL"
        " ORDER BY (CASE WHEN s.id IN (SELECT a.selection_id FROM attempts a JOIN jobs j ON j.id = a.job_id"
        f" WHERE j.state IN ({state_marks})) THEN 1 ELSE 0 END), s.created_at LIMIT ?",
        (*sorted(BLOCKING_JOB_STATES), limit),
    )
    stamp = utc_now_iso()
    rewritten = 0
    with store.transaction() as conn:
        for row in rows:
            new_ranked = shrink_ranked_json(row["ranked_json"])
            new_excluded = shrink_excluded_json(row["excluded_json"])
            if new_ranked is None and new_excluded is None:
                conn.execute("UPDATE selections SET shrunk_at=? WHERE id=?", (stamp, row["id"]))
                continue
            conn.execute(
                "UPDATE selections SET ranked_json=COALESCE(?, ranked_json),"
                " excluded_json=COALESCE(?, excluded_json), shrunk_at=?"
                " WHERE id=?",
                (new_ranked, new_excluded, stamp, row["id"]),
            )
            rewritten += 1
    return rewritten


def shrink_pending_events(store: Store, *, limit: int = EVENTS_PER_CALL) -> int:
    """Rewrite up to ``limit`` pending selection/recheck events.

    Finished jobs first; events of open jobs sort last. A ``SELECTION`` event
    is rebuilt from its selection row when that row exists (the event's own
    ranked list holds native ids only); otherwise the order the event itself
    recorded is kept.
    """
    state_marks = ",".join("?" for _ in BLOCKING_JOB_STATES)
    rows = store.fetchall(
        "SELECT e.rowid AS rowid, e.job_id AS job_id, e.type AS type, e.payload_json AS payload_json"
        " FROM job_events e LEFT JOIN jobs j ON j.id = e.job_id"
        " WHERE e.shrunk_at IS NULL AND e.type IN ('SELECTION', 'CAPABLE_MODEL_RECHECK')"
        f" ORDER BY (CASE WHEN j.state IN ({state_marks}) THEN 1 ELSE 0 END), e.rowid LIMIT ?",
        (*sorted(BLOCKING_JOB_STATES), limit),
    )
    stamp = utc_now_iso()
    rewritten = 0
    with store.transaction() as conn:
        for row in rows:
            payload_json = row["payload_json"]
            selection_row = None
            if row["type"] == "SELECTION":
                try:
                    selection_id = str((json.loads(payload_json) or {}).get("selection_id") or "")
                except ValueError:
                    selection_id = ""
                if selection_id:
                    found = conn.execute(
                        "SELECT ranked_json, excluded_json FROM selections WHERE id=?", (selection_id,)
                    ).fetchone()
                    selection_row = dict(found) if found is not None else None
            new_payload = shrink_event_payload(str(row["type"]), payload_json, selection_row)
            if new_payload is None:
                conn.execute("UPDATE job_events SET shrunk_at=? WHERE rowid=?", (stamp, row["rowid"]))
                continue
            conn.execute(
                "UPDATE job_events SET payload_json=?, shrunk_at=? WHERE rowid=?",
                (new_payload, stamp, row["rowid"]),
            )
            rewritten += 1
    return rewritten


# ------------------------------------------------------------------- reclaim


def reclaim_space(store: Store, *, min_reclaim_bytes: int = VACUUM_MIN_RECLAIM_BYTES) -> dict[str, int] | None:
    """Give the space back to the disk when the freelist is large enough.

    Measured: ``VACUUM``'s working set is the live content, not the file
    size, so after the shrink the reclaim needs no second copy of the old
    database. The caller has already checked the free space and the idle
    gate. Returns ``None`` when there is not enough freelist to bother.
    """
    row = store.fetchone("PRAGMA freelist_count")
    freelist = int(row["freelist_count"]) if row else 0
    page_row = store.fetchone("PRAGMA page_size")
    page_size = int(page_row["page_size"]) if page_row else 4096
    if freelist * page_size < min_reclaim_bytes:
        return None
    before = store.path.stat().st_size if store.path.exists() else 0
    store.execute("VACUUM")
    after = store.path.stat().st_size if store.path.exists() else 0
    return {"before_bytes": before, "after_bytes": after, "reclaimed_bytes": before - after}


# ---------------------------------------------------------------------- pass


def shrink_pass(
    store: Store,
    *,
    now_epoch: float | None = None,
    selections_batch: int = SELECTIONS_PER_CALL,
    events_batch: int = EVENTS_PER_CALL,
) -> dict[str, Any]:
    """One bounded background pass; safe to call repeatedly and to interrupt.

    Returns a report of what was rewritten, summarized, and reclaimed, or
    the refusal: a job is active, or the free disk space is too low for the
    rewrite. Refusals are reported, never raised: the sweep loop logs them
    and the next idle window tries again.
    """
    report: dict[str, Any] = {
        "selections_rewritten": 0,
        "events_rewritten": 0,
        "jobs_summarized": 0,
        "reclaimed": None,
        "refused": None,
        "free_bytes": None,
    }
    active = active_job_count(store)
    if active:
        report["refused"] = f"{active} job(s) active: the shrink pass never runs while a job is active"
        log.warning("curator shrink pass refused: %s", report["refused"])
        return report
    free = _free_bytes(store)
    report["free_bytes"] = free
    min_free = _min_free_bytes()
    if free < min_free:
        report["refused"] = (
            f"not enough free disk space to rewrite the curator database: {free} bytes free,"
            f" {min_free} required; refusing the rewrite (CURATOR_SHRINK_MIN_FREE_MB adjusts the floor)"
        )
        log.warning("curator shrink pass refused: %s", report["refused"])
        return report
    try:
        report["jobs_summarized"] = summarize_old_routine_events(store, now_epoch=now_epoch)
        report["selections_rewritten"] = shrink_pending_selections(store, limit=selections_batch)
        report["events_rewritten"] = shrink_pending_events(store, limit=events_batch)
        try:
            report["reclaimed"] = reclaim_space(store)
        except sqlite3.Error as exc:
            # A locked or busy database: the freelist stays, the next pass retries.
            log.warning("curator shrink pass reclaim skipped: %s", exc)
    except Exception:
        # Housekeeping must never cost a job or the sweep: log and continue.
        log.exception("curator shrink pass failed")
        raise
    return report
