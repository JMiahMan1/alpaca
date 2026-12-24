"""The background shrink pass: rewrite old choices into the compact shape.

Existing rows repeat every route in full at every choice (about 500 KB a
row) and the ``SELECTION`` and ``CAPABLE_MODEL_RECHECK`` events hold the
same lists again. This pass rewrites them into the compact shape
(:mod:`curator.compact`) in small batches beside the running jobs, and
gives the space back to the disk with a ``VACUUM`` whose working set is the
(now small) live content, not a second copy of the old file: measured, a
205 MB file with 10 MB of live content vacuums in 0.18 s.

Safety properties, from the brief:

- Small batches with pauses: a job's write waits a fraction of a second; a crash loses at most
  the current batch, because each batch is one transaction.
- The ``VACUUM`` alone waits until no job is running, or for the next start.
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
from collections.abc import Callable
from typing import Any

from .compact import shrink_event_payload, shrink_excluded_json, shrink_ranked_json
from .store import Store, epoch_to_iso, utc_now_iso

log = logging.getLogger(__name__)

# Open jobs: their rows are rewritten last.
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
SELECTIONS_PER_CALL = 10
EVENTS_PER_CALL = 40
# One pass works this long at most, with a pause after each batch.
PASS_SECONDS = 60.0
PAUSE_S = 0.05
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


def running_job_count(store: Store) -> int:
    """Jobs at work now: the database is not rebuilt under them."""
    row = store.fetchone("SELECT COUNT(*) AS n FROM jobs WHERE state IN ('running', 'cancelling', 'starting')")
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
    # Ids first, from the index alone: sorting whole rows would read every old
    # choice (gigabytes) again for each batch.
    picked = store.fetchall(
        "SELECT s.id AS id FROM selections s WHERE s.shrunk_at IS NULL"
        " ORDER BY (CASE WHEN s.id IN (SELECT a.selection_id FROM attempts a JOIN jobs j ON j.id = a.job_id"
        f" WHERE j.state IN ({state_marks})) THEN 1 ELSE 0 END), s.id LIMIT ?",
        (*sorted(BLOCKING_JOB_STATES), limit),
    )
    rows = [
        row
        for item in picked
        if (row := store.fetchone("SELECT id, ranked_json, excluded_json FROM selections WHERE id=?", (item["id"],)))
    ]
    stamp = utc_now_iso()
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
    return len(rows)


def shrink_pending_events(store: Store, *, limit: int = EVENTS_PER_CALL) -> int:
    """Rewrite up to ``limit`` pending selection/recheck events.

    Finished jobs first; events of open jobs sort last. A ``SELECTION`` event
    is rebuilt from its selection row when that row exists (the event's own
    ranked list holds native ids only); otherwise the order the event itself
    recorded is kept.
    """
    state_marks = ",".join("?" for _ in BLOCKING_JOB_STATES)
    picked = store.fetchall(
        "SELECT e.rowid AS rowid FROM job_events e LEFT JOIN jobs j ON j.id = e.job_id"
        " WHERE e.shrunk_at IS NULL AND e.type IN ('SELECTION', 'CAPABLE_MODEL_RECHECK')"
        f" ORDER BY (CASE WHEN j.state IN ({state_marks}) THEN 1 ELSE 0 END), e.rowid LIMIT ?",
        (*sorted(BLOCKING_JOB_STATES), limit),
    )
    rows = [
        row
        for item in picked
        if (
            row := store.fetchone(
                "SELECT rowid AS rowid, job_id, type, payload_json FROM job_events WHERE rowid=?", (item["rowid"],)
            )
        )
    ]
    stamp = utc_now_iso()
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
    return len(rows)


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
    # Subscriptions remember the number of the last event they told. SQLite may renumber rows
    # here (their order stays), so find each one's place again by counting.
    places = {
        row["id"]: store.fetchone(
            "SELECT COUNT(*) AS n FROM job_events WHERE rowid <= ?", (row["last_event_rowid"],)
        )["n"]
        for row in store.fetchall("SELECT id, last_event_rowid FROM job_subscriptions WHERE last_event_rowid > 0")
    }
    store.execute("VACUUM")
    for subscription_id, place in places.items():
        store.execute(
            "UPDATE job_subscriptions SET last_event_rowid=COALESCE("
            "(SELECT rowid FROM job_events ORDER BY rowid LIMIT 1 OFFSET ?), 0) WHERE id=?",
            (max(0, place - 1), subscription_id),
        )
    after = store.path.stat().st_size if store.path.exists() else 0
    return {"before_bytes": before, "after_bytes": after, "reclaimed_bytes": before - after}


def reclaim_at_start(store: Store) -> dict[str, int] | None:
    """Give the space back before any job is started again.

    A busy Curator never has a moment without a running job, so the pass never
    reached its ``VACUUM``: 2.8 of 3.1 GB stayed empty for a day (Dec 2026).
    At start nothing works yet, whatever the job rows still say. Only when most
    of the file is empty, so that starting stays quick.
    """
    pages = int((store.fetchone("PRAGMA page_count") or {"page_count": 0})["page_count"])
    empty = int((store.fetchone("PRAGMA freelist_count") or {"freelist_count": 0})["freelist_count"])
    page_size = int((store.fetchone("PRAGMA page_size") or {"page_size": 4096})["page_size"])
    if empty * 2 < pages or _free_bytes(store) < _min_free_bytes() + (pages - empty) * page_size:
        return None
    try:
        return reclaim_space(store)
    except sqlite3.Error as exc:
        log.warning("curator database was not shrunk at start: %s", exc)
        return None


# ---------------------------------------------------------------------- pass


def shrink_pass(
    store: Store,
    *,
    now_epoch: float | None = None,
    seconds: float = PASS_SECONDS,
    pause_s: float = PAUSE_S,
    stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """One background pass of at most ``seconds``; safe to repeat and to interrupt.

    Rewriting happens beside running jobs: a batch holds the write lock for a
    fraction of a second, and the pause between batches lets the jobs write.
    Only the ``VACUUM`` waits until no job is running. Too little free disk
    space is reported in ``refused``, never raised.
    """
    report: dict[str, Any] = {
        "selections_rewritten": 0,
        "events_rewritten": 0,
        "jobs_summarized": 0,
        "reclaimed": None,
        "refused": None,
        "free_bytes": _free_bytes(store),
    }
    min_free = _min_free_bytes()
    if report["free_bytes"] < min_free:
        report["refused"] = (
            f"not enough free disk space to rewrite the curator database: {report['free_bytes']} bytes free,"
            f" {min_free} required (CURATOR_SHRINK_MIN_FREE_MB adjusts the floor)"
        )
        log.warning("curator shrink pass refused: %s", report["refused"])
        return report
    deadline = time.monotonic() + seconds
    steps: tuple[tuple[str, Callable[[], int]], ...] = (
        ("jobs_summarized", lambda: summarize_old_routine_events(store, now_epoch=now_epoch)),
        ("selections_rewritten", lambda: shrink_pending_selections(store)),
        ("events_rewritten", lambda: shrink_pending_events(store)),
    )
    for name, step in steps:
        while time.monotonic() < deadline and not (stop is not None and stop()):
            handled = step()
            if not handled:
                break
            report[name] += handled
            time.sleep(pause_s)
    if not running_job_count(store):
        try:
            report["reclaimed"] = reclaim_space(store)
        except sqlite3.Error as exc:
            # A locked or busy database: the free pages stay, the next pass retries.
            log.warning("curator shrink pass reclaim skipped: %s", exc)
    return report
