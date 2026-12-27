"""Session notifications: scheduled reminders and durable job-event outbox.

The notifier is a small daemon thread beside the six-hour sweep (its own
``CURATOR_SWEEP_S`` interval is untouched). Each tick it

1. delivers due reminders to their harness session (claim -> deliver -> mark
   delivered, recurring, queued, or failed with a bounded backoff), and
2. fans new job events out to active subscriptions as durable outbox rows,
   resuming from a per-subscription ``job_events.rowid`` cursor so a restart
   never replays and never misses.

Delivery semantics (docs/MODEL_CURATOR.md section 16):

* Delivery is keyed by the session id, never by a directory: the reminder or
  subscription ``cwd`` is informational, and the OpenCode harness resolves a
  stable existing runtime directory at send time, so a stale, moved, or
  missing cwd never fails an OpenCode delivery.
* ``steer`` interrupts the session's current turn, ``queue`` waits for the
  next turn, ``follow_up`` is accepted and mapped to ``queue`` for OpenCode.
* ``resume`` decides whether the session continues its prior context.
* PI has no live injection today (its client is one-shot): PI reminders are
  parked as ``queued`` rows for a future RPC transport, never delivered by
  spawning a process or appending to session files.

Event selection: heartbeats and healthy stall checks are always skipped (see
:func:`curator.store.is_noise_event`). Issues deliver immediately with the
subscription's ``urgent_delivery``, terminals immediately with its
``delivery``, and progress events coalesce into one bounded digest row per
subscription and job, flushed early when a terminal event arrives.

Every row carries an idempotency key (``sub:<subscription>:<job>:<sequence>``)
so a replayed event or a retried POST enqueues at most one notification, and
each reminder is isolated: one broken delivery records an error and backs off
without stopping the scheduler.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import self_recovery
from .store import (
    Store,
    bounded_digest_text,
    epoch_to_iso,
    is_noise_event,
    iso_to_epoch,
)

log = logging.getLogger("curator.notifier")

# Event categories. The names mirror what the supervisor, the API, and the
# server actually emit; an event outside every category is only delivered when
# a subscription names it explicitly.
ISSUE_EVENTS = frozenset(
    {
        "STALLED",
        "FAILED",
        "NEEDS_HUMAN",
        "JOB_NEEDS_HUMAN",
        "RECOVERY_EXHAUSTED",
        "AI_REVIEW_FINDINGS",
        "NO_PROGRESS",
        "ROUTE_HEALTH_PERSIST_FAILED",
        "SILENT_ROUTE",
        "CANCELLED",
        "CANCEL_REQUESTED",
    }
)
# Stopped-but-maybe-not-for-a-person events: they ping a person only when the
# job truly asks for one (see _asks_person); otherwise they join the digest.
ASK_PERSON_EVENTS = frozenset({"JOB_NEEDS_HUMAN"})
TERMINAL_EVENTS = frozenset(
    {
        "DONE",
        "FAILED",
        "CANCELLED",
        "NEEDS_HUMAN",
        "REVIEWED",
        "AI_REVIEW_APPROVED",
        "AI_REVIEW_FALLBACK",
    }
)
PROGRESS_EVENTS = frozenset(
    {
        "JOB_STARTED",
        "ATTEMPT_STARTED",
        "COMMIT",
        "LOOP_STEERED",
        "NUDGED",
        "RESTARTED",
        "RESUMED",
        "FALLTHROUGH_AFTER_STALL",
        "IDLE15m",
        "ROUTES_DEMOTED",
        "TRANSPORT_RETRY",
        "LOOP_DETECTED",
        "VERIFY_FIXUP",
        "CAPABLE_MODEL_RECHECK",
        "CAPACITY_REQUEUE",
        "LOCAL_FALLBACK_PROMOTED",
    }
)
# Routine ticks, never notified (store.is_noise_event decides the stall check).
NOISE_EVENTS = frozenset({"HEARTBEAT", "STALL_CHECK"})
# Every event name a subscription may ask for by name.
KNOWN_EVENT_NAMES = frozenset(ISSUE_EVENTS | TERMINAL_EVENTS | PROGRESS_EVENTS | NOISE_EVENTS)
# The default subscription set: starts, commits, issues, terminals, and the
# review findings/approval events.
DEFAULT_SUBSCRIPTION_EVENTS = tuple(
    sorted({"JOB_STARTED", "ATTEMPT_STARTED", "COMMIT"} | ISSUE_EVENTS | TERMINAL_EVENTS)
)

# How many new events one subscription scan reads per tick; the remainder
# waits for the next tick (the cursor is durable, so nothing is lost).
EVENT_SCAN_LIMIT = 500
# Delivery backoff: base * 2^(attempt-1), capped, then the reminder fails.
BACKOFF_CAP_S = 600.0


def _short(text: Any, limit: int = 200) -> str:
    """One bounded line of plain text, for message details."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def event_detail(event_type: str, payload: Mapping[str, Any]) -> str:
    """The short detail a notification carries, never logs or secrets."""
    if event_type == "COMMIT":
        sha = str(payload.get("sha") or "")[:12]
        subject = _short(payload.get("subject") or "", 120)
        return f"{sha} {subject}".strip()
    for key in ("reason", "detail", "error", "why", "call", "note", "decision"):
        value = payload.get(key)
        if value:
            return _short(value)
    return ""


def subscription_message(job: Mapping[str, Any] | None, event_type: str, payload: Mapping[str, Any]) -> str:
    """The concise text of one immediate job-event notification."""
    job_id = str((job or {}).get("id") or "?")
    kind = str((job or {}).get("kind") or "job")
    state = str((job or {}).get("state") or "?")
    line = f"[Curator] {job_id} ({kind}) {event_type} ({state})"
    detail = event_detail(event_type, payload)
    return f"{line}: {detail}" if detail else line


def digest_header(job: Mapping[str, Any] | None) -> str:
    job_id = str((job or {}).get("id") or "?")
    kind = str((job or {}).get("kind") or "job")
    return f"[Curator] {job_id} ({kind}) progress digest"


def digest_line(event_type: str, payload: Mapping[str, Any]) -> str:
    detail = event_detail(event_type, payload)
    return f"- {event_type}: {detail}" if detail else f"- {event_type}"


def _is_no_live_pi_session(exc: BaseException) -> bool:
    """True when delivery failed only because no live PI RPC session exists."""
    msg = str(exc or "").lower()
    return "no live pi rpc session" in msg or "no live pi session" in msg


@dataclass
class NotifierConfig:
    """Notifier tuning; the service reads these from the environment."""

    poll_s: float = 5.0
    batch: int = 20
    max_attempts: int = 5
    backoff_s: float = 30.0
    # A 'delivering' claim older than this (and older than the delivery
    # timeout) is treated as orphaned by a crash and recovered. Must stay
    # comfortably above the harness send timeout so a live claim is never
    # stolen.
    stale_claim_s: float = 300.0


class Notifier:
    """Delivers reminders and fans job events out to subscriptions.

    The thread is a daemon and stops cleanly: ``stop()`` sets the stop event
    and joins with a bound, so a service shutdown never waits on a delivery.
    ``process_reminders_once`` and ``process_subscriptions_once`` are the
    deterministic test hooks: they accept an injected ``now`` and touch no
    clock of their own.
    """

    def __init__(
        self,
        store: Store,
        harnesses: Mapping[str, Any] | None = None,
        *,
        config: NotifierConfig | None = None,
        clock: Any = time.time,
    ) -> None:
        self.store = store
        self.harnesses: dict[str, Any] = dict(harnesses or {})
        self.config = config or NotifierConfig()
        self.clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> bool:
        """Start the daemon thread; False when polling is disabled."""
        if self.config.poll_s <= 0:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="curator-reminders", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # the scheduler survives any single tick
                log.exception("reminder tick failed; continuing")
            if self._stop.wait(self.config.poll_s):
                break

    def tick(self, now: float | None = None) -> None:
        """One pass: due reminders first, then subscription fan-out."""
        self.process_reminders_once(now)
        self.process_subscriptions_once(now)

    # -------------------------------------------------------------- reminders
    def process_reminders_once(self, now: float | None = None) -> dict[str, int]:
        """Deliver every due reminder once; returns per-outcome counts."""
        now_epoch = float(now) if now is not None else float(self.clock())
        now_iso = epoch_to_iso(now_epoch)
        self.store.cancel_expired_reminders(now_iso)
        # Recover rows a crash left in 'delivering': a claim older than the
        # stale threshold returns to pending for retry, or fails once the
        # attempt budget is exhausted. Runs before claiming so a recovered row
        # is eligible this tick.
        self.store.recover_stale_claims(
            now_iso,
            older_than_s=self.config.stale_claim_s,
            max_attempts=self.config.max_attempts,
        )
        claimed = self.store.claim_due_reminders(now_iso, self.config.batch)
        counts = {"delivered": 0, "queued": 0, "failed": 0}
        for row in claimed:
            reminder_id = str(row.get("id"))
            try:
                counts[self._deliver_reminder(row, now_epoch, now_iso)] += 1
            except Exception as exc:
                # Per-reminder isolation: record, back off, keep the loop up.
                log.warning("reminder %s delivery failed: %s", reminder_id, exc)
                self._record_failure(row, exc, now_epoch)
                counts["failed"] += 1
        return counts

    def _deliver_reminder(self, row: dict[str, Any], now_epoch: float, now_iso: str) -> str:
        harness_name = str(row["harness"])
        harness = self.harnesses.get(harness_name)
        if harness is None:
            if harness_name == "pi":
                self.store.mark_reminder_queued(str(row["id"]), now_iso)
                return "queued"
            raise RuntimeError(f"no harness client registered for {harness_name!r}")
        send = getattr(harness, "send_synthetic_message", None)
        if not callable(send):
            if harness_name == "pi":
                self.store.mark_reminder_queued(str(row["id"]), now_iso)
                return "queued"
            raise RuntimeError(f"harness {harness_name!r} cannot deliver messages")

        # PI: queue when there is no live RPC session/transport. Do this before
        # resolving cwd so a parked reminder does not fail on missing cwd.
        if harness_name == "pi":
            live_for = getattr(harness, "live_rpc_for_session", None)
            has_live = False
            if callable(live_for):
                try:
                    has_live = live_for(str(row.get("session_id") or "")) is not None
                except Exception:
                    has_live = False
            if not has_live:
                self.store.mark_reminder_queued(str(row["id"]), now_iso)
                return "queued"

        cwd = self._resolve_cwd(row)
        due_epoch = iso_to_epoch(row["due_at"])
        if row.get("repeat_s") and due_epoch is not None:
            # Deterministic per occurrence: a retry of this occurrence carries
            # the same delivery id, so the harness dedupes it.
            message_id = f"{row['id']}:{int(due_epoch)}"
        else:
            message_id = str(row["id"])
        metadata = dict(row.get("metadata") or {})
        metadata.setdefault("event_type", None)
        metadata.update(
            {
                "kind": "curator.reminder",
                "reminder_id": row["id"],
                "job_id": row.get("job_id"),
                "subscription_id": row.get("subscription_id"),
            }
        )
        try:
            send(
                str(row["session_id"]),
                cwd=cwd,
                text=str(row["text"]),
                message_id=message_id,
                description=str(row.get("description") or "Curator reminder"),
                metadata=metadata,
                delivery=str(row.get("delivery") or "queue"),
                resume=bool(row.get("resume", 1)),
            )
        except Exception as exc:
            if harness_name == "pi" and _is_no_live_pi_session(exc):
                # No live RPC transport for this PI session: park for later.
                self.store.mark_reminder_queued(str(row["id"]), now_iso)
                return "queued"
            # SessionUnavailableError means the session does not exist on the
            # server. After 3 delivery attempts, park the reminder permanently
            # instead of retrying forever. The session will not reappear.
            from curator.harness import SessionUnavailableError
            if isinstance(exc, SessionUnavailableError):
                attempts = int(row.get("attempts") or 0)
                if attempts >= 3:
                    self.store.mark_reminder_failed(str(row["id"]), f"session unavailable after 3 attempts: {exc}", None)
                    # Nothing more is written for a session that is gone: a new one subscribes itself.
                    ended = self.store.end_session_subscriptions(harness_name, str(row["session_id"]))
                    if ended:
                        log.warning("ended %d subscription(s) of the missing session %s", ended, row["session_id"])
                    log.warning("reminder %s parked permanently: session %s unavailable after 3 attempts", row["id"], exc.session_id)
                    return "failed"
            raise
        self.store.mark_reminder_delivered(str(row["id"]), now_iso, now_epoch=now_epoch)
        return "delivered"

    def _resolve_cwd(self, row: dict[str, Any]) -> str | None:
        """The reminder's cwd, else the targeted job's worktree, else None.

        Delivery is keyed by the session id, never by a directory: None means
        "no directory is known", and the OpenCode harness resolves a stable
        existing runtime directory at send time, so a missing or stale cwd
        never fails the delivery. PI parking happens before this is called.
        """
        cwd = row.get("cwd")
        if cwd and str(cwd).strip():
            return str(cwd)
        job_id = row.get("job_id")
        if job_id:
            job = self.store.job(str(job_id))
            if job and str(job.get("worktree") or "").strip():
                return str(job["worktree"])
        return None

    def _record_failure(self, row: dict[str, Any], exc: BaseException, now_epoch: float) -> None:
        reminder_id = str(row.get("id"))
        attempts = int(row.get("attempts") or 0)
        try:
            if attempts >= self.config.max_attempts:
                self.store.mark_reminder_failed(reminder_id, str(exc), None)
            else:
                backoff = min(BACKOFF_CAP_S, self.config.backoff_s * (2 ** max(0, attempts - 1)))
                self.store.mark_reminder_failed(
                    reminder_id, str(exc), epoch_to_iso(now_epoch + backoff)
                )
        except Exception:
            log.exception("could not record failure for reminder %s", reminder_id)

    # ---------------------------------------------------------- subscriptions
    def process_subscriptions_once(self, now: float | None = None) -> int:
        """Fan new job events out to active subscriptions; returns enqueued."""
        now_epoch = float(now) if now is not None else float(self.clock())
        now_iso = epoch_to_iso(now_epoch)
        subs = self.store.list_subscriptions(status="active", limit=200)
        enqueued = 0
        for sub in subs:
            try:
                enqueued += self._process_subscription(sub, now_epoch, now_iso)
            except Exception:
                # The cursor is durable: the next tick resumes where this one
                # stopped, and idempotency keys make any replay a no-op.
                log.exception(
                    "subscription %s processing failed; resuming from its cursor", sub.get("id")
                )
        return enqueued

    def _process_subscription(
        self, sub: dict[str, Any], now_epoch: float, now_iso: str
    ) -> int:
        sub_id = str(sub["id"])
        cursor = int(sub.get("last_event_rowid") or 0)
        events = self.store.events_since_rowid(cursor, limit=EVENT_SCAN_LIMIT)
        wanted = sub.get("events")
        # An omitted (None) or empty event list selects the default set; an
        # explicit list of known event names overrides it. The noise filter
        # below still runs first, so heartbeats and healthy stall checks stay
        # suppressed even if a subscription names them explicitly.
        selected = wanted if wanted else DEFAULT_SUBSCRIPTION_EVENTS
        sub_job = sub.get("job_id")
        max_rowid = cursor
        enqueued = 0
        for event in events:
            rowid = int(event["rowid"])
            max_rowid = max(max_rowid, rowid)
            job_id = str(event["job_id"])
            if sub_job and job_id != str(sub_job):
                continue
            event_type = str(event["type"])
            if is_noise_event(event):
                continue
            if event_type not in selected:
                continue
            if event_type in PROGRESS_EVENTS and event_type not in ISSUE_EVENTS:
                enqueued += self._coalesce_progress(sub, job_id, event, now_epoch, now_iso)
                continue
            if event_type in ASK_PERSON_EVENTS and not self._asks_person(job_id, now_epoch):
                # A stop with automatic tries left goes on by itself: it is
                # part of the digest, never a ping for a person.
                enqueued += self._coalesce_progress(sub, job_id, event, now_epoch, now_iso)
                continue
            enqueued += self._enqueue_immediate(sub, job_id, event, now_iso)
        if max_rowid > cursor:
            self.store.advance_subscription_cursor(sub_id, max_rowid, now_iso)
        return enqueued

    def _asks_person(self, job_id: str, now_epoch: float) -> bool:
        """True only when this job truly waits for a person right now.

        A stop whose automatic tries are not used up continues by itself, so
        it must not look like it asks a person: it joins the digest instead.
        The check is the same rule the self-recovery loop decides with, never
        a second copy. The moment a person is genuinely asked (RECOVERY_
        EXHAUSTED) is an issue event and delivers immediately regardless.
        """
        job = self.store.job(job_id)
        if job is None:
            return False
        try:
            status = self_recovery.stop_status(self.store, job, now_epoch, alive=lambda _job: False)
        except Exception:  # a broken check must never fake an urgent ask
            log.exception("asks-person check failed for job %s", job_id)
            return False
        return bool(status["asks_person"])

    def _enqueue_immediate(
        self, sub: dict[str, Any], job_id: str, event: dict[str, Any], now_iso: str
    ) -> int:
        """One issue, terminal, or explicitly listed event: deliver now."""
        sub_id = str(sub["id"])
        event_type = str(event["type"])
        job = self.store.job(job_id)
        payload = event.get("payload") or {}
        delivery = (
            str(sub.get("urgent_delivery") or "steer")
            if event_type in ISSUE_EVENTS
            else str(sub.get("delivery") or "queue")
        )
        spec = {
            "harness": sub["harness"],
            "session_id": sub["session_id"],
            "cwd": sub.get("cwd"),
            "job_id": job_id,
            "subscription_id": sub_id,
            "text": subscription_message(job, event_type, payload),
            "description": f"Curator job event: {event_type}",
            "metadata": {
                "subscription_id": sub_id,
                "job_id": job_id,
                "event_type": event_type,
                "sequence": int(event["sequence"]),
            },
            "delivery": delivery,
            "resume": bool(sub.get("resume", 1)),
            "due_at": now_iso,
            "idempotency_key": f"sub:{sub_id}:{job_id}:{event['sequence']}",
            "source": "subscription",
            "now": now_iso,
        }
        inserted = self.store.create_reminders_bulk([spec])
        if inserted and event_type in TERMINAL_EVENTS:
            self._flush_digest(sub_id, job_id, now_iso)
        return inserted

    def _coalesce_progress(
        self, sub: dict[str, Any], job_id: str, event: dict[str, Any], now_epoch: float, now_iso: str
    ) -> int:
        """A progress event: merge into the open digest, or open one.

        The digest mutation and the event receipt commit in one transaction, so
        a crash between the two cannot re-append the same line on replay: the
        receipt (keyed by subscription, job, and event rowid) makes any
        reprocessed event a no-op.
        """
        sub_id = str(sub["id"])
        event_type = str(event["type"])
        payload = event.get("payload") or {}
        interval = int(sub.get("digest_interval_s") or 0)
        if interval <= 0:
            # Digesting disabled: the progress event is delivered on its own.
            # That path is already idempotent via the outbox idempotency key.
            return self._enqueue_immediate(sub, job_id, event, now_iso)
        event_rowid = int(event["rowid"])
        # Fast path: an event already folded into the digest is skipped without
        # opening a transaction (the replay case after a cursor rewind).
        if self.store.event_receipt_exists(sub_id, job_id, event_rowid):
            return 0
        with self.store.transaction():
            # Re-check inside the transaction: a concurrent writer may have
            # recorded the receipt between the fast path and this commit.
            if self.store.event_receipt_exists(sub_id, job_id, event_rowid):
                return 0
            self.store.record_event_receipt(sub_id, job_id, event_rowid, now_iso)
            job = self.store.job(job_id)
            line = digest_line(event_type, payload)
            digest = self.store.find_pending_digest(sub_id, job_id)
            if digest is None:
                text = bounded_digest_text(digest_header(job), [], line)
                self.store.create_reminder(
                    harness=str(sub["harness"]),
                    session_id=str(sub["session_id"]),
                    cwd=sub.get("cwd"),
                    job_id=job_id,
                    subscription_id=sub_id,
                    text=text,
                    description="Curator progress digest",
                    metadata={"subscription_id": sub_id, "job_id": job_id},
                    delivery=str(sub.get("delivery") or "queue"),
                    resume=bool(sub.get("resume", 1)),
                    due_at=epoch_to_iso(now_epoch + interval),
                    kind="digest",
                    source="subscription",
                    now=now_iso,
                )
                return 1
            self.store.append_to_digest(str(digest["id"]), line, now_iso)
            return 0

    def _flush_digest(self, sub_id: str, job_id: str, now_iso: str) -> None:
        """A terminal event flushes the open digest: it is due now."""
        digest = self.store.find_pending_digest(sub_id, job_id)
        if digest is None:
            return
        due_epoch = iso_to_epoch(str(digest["due_at"]))
        now_epoch = iso_to_epoch(now_iso)
        if due_epoch is None or now_epoch is None or due_epoch > now_epoch:
            self.store.flush_digest(str(digest["id"]), now_iso)


def _env_int(name: str, default: int, *, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc
    if not low <= value <= high:
        raise RuntimeError(f"{name} must be between {low} and {high}, got {value}")
    return value


def build_notifier(store: Store, harnesses: Mapping[str, Any] | None = None) -> Notifier | None:
    """The service notifier, or None when reminder polling is disabled.

    Environment (docs/MODEL_CURATOR.md section 16): ``CURATOR_REMINDER_POLL_S``
    (default 5, 0 disables the thread), ``CURATOR_REMINDER_BATCH`` (default
    20), ``CURATOR_REMINDER_MAX_ATTEMPTS`` (default 5),
    ``CURATOR_REMINDER_STALE_CLAIM_S`` (default 300, the age after which a
    'delivering' claim is treated as orphaned and recovered; must stay above
    the harness send timeout so a live claim is never stolen).
    """
    poll_s = _env_int("CURATOR_REMINDER_POLL_S", 5, low=0, high=3600)
    batch = _env_int("CURATOR_REMINDER_BATCH", 20, low=1, high=500)
    max_attempts = _env_int("CURATOR_REMINDER_MAX_ATTEMPTS", 5, low=1, high=100)
    stale_claim_s = _env_int("CURATOR_REMINDER_STALE_CLAIM_S", 300, low=121, high=86400)
    if poll_s <= 0:
        return None
    return Notifier(
        store,
        harnesses,
        config=NotifierConfig(
            poll_s=float(poll_s),
            batch=batch,
            max_attempts=max_attempts,
            stale_claim_s=float(stale_claim_s),
        ),
    )
