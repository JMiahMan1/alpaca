"""Priority lanes, provider leases, focus mode, and exact job-identity gating.

Replaces ``queue_run.sh`` and ``lane.sh`` with durable state instead of process
polling. Defaults are measured, not aspirational: NVIDIA NIM starts at two
concurrent jobs, the OpenCode shared allowance at two, OpenRouter, OrcaRouter,
and Google at one, and every other provider at one until evidence supports more.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any

from .store import Store, new_id, utc_now_iso

log = logging.getLogger(__name__)

# Initial per-provider caps (section 3.5). A 429 lowers a cap immediately;
# recovery is a conservative additive increase after sustained success.
PROVIDER_CAPS: dict[str, int] = {"nvidia": 2, "opencode": 2, "openrouter": 1, "orcarouter": 1, "google": 1}
# Maximum capacity per account (configurable, nvidia default 8).
PROVIDER_MAX_CAPS: dict[str, int] = {"nvidia": 8}
DEFAULT_MAX_CAP = 4
DEFAULT_CAP = 1
LOCAL_GPU_CAP = 1

# The whole candidate list is rechecked on this cadence: nothing waits on one
# model's limit.
RECHECK_S = 180
LEASE_TTL_S = 900

# A waiting job's note is renewed while the job keeps waiting. A note that
# has not been renewed for this long is stale (its job is gone, stuck, or the
# wait ended without the note being cleared): acquire expires it and no
# longer protects the slot for it.
WAIT_NOTE_STALE_S = 120.0

# How often the dispatcher re-evaluates the gates of queued entries. Leases
# release and capacity changes happen outside the dispatcher (another process,
# an expired lease, a recovery raise); without this tick a waiting job would
# only be looked at again on the next submission or completion.
DISPATCH_RESCAN_S = 5.0

# Capacity recovery settings:
# - Sustained success period at full capacity before raising (default 20 minutes)
CAPACITY_RAISE_SUSTAINED_S = 20 * 60
# - Delay after 429 before allowing another raise attempt (default 60 minutes)
CAPACITY_RAISE_DELAY_AFTER_429_S = 60 * 60
# - How often to check for capacity recovery (default 5 minutes)
CAPACITY_RECOVERY_CHECK_S = 5 * 60

# Lanes ordered by priority. Each lane runs one job at a time; lane order
# decides who receives scarce strong capacity.
LANE_NAMES: dict[int, str] = {
    1: "harness_fix",
    2: "ci_test_repair",
    3: "ui_feature",
    4: "docs_research",
}


@dataclass
class Lease:
    resource_id: str
    owner_id: str
    fencing_token: str
    expires_at: str
    heartbeat_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "owner_id": self.owner_id,
            "fencing_token": self.fencing_token,
            "expires_at": self.expires_at,
            "heartbeat_at": self.heartbeat_at,
        }


def urgency(value: Any, default: int = 3) -> int:
    """A saved lane or priority. 0 is the most urgent one, not a missing value."""
    return default if value is None else int(value)


class LeaseManager:
    """Durable leases with fencing tokens and per-group capacity.

    Each capacity slot is its own lease row, so a group with capacity N holds at
    most N owners. An expired lease can be reclaimed only by stealing the slot,
    and the fencing token rejects events from an older attempt.
    """

    def __init__(
        self,
        store: Store,
        clock: Callable[[], float] = time.time,
        on_release: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store
        self.clock = clock
        self._on_release = on_release

    # ------------------------------------------------------------- capacity
    def capacity(self, group: str) -> int:
        row = self.store.fetchone("SELECT limit_value FROM provider_limits WHERE group_id=?", (group,))
        if row is None:
            if group.startswith("account:nvidia") or group == "account:nvidia":
                return PROVIDER_CAPS["nvidia"]
            if group.startswith("account:opencode"):
                return PROVIDER_CAPS["opencode"]
            for provider, cap in PROVIDER_CAPS.items():
                if group == f"account:{provider}":
                    return cap
            if group.startswith("local:"):
                return LOCAL_GPU_CAP
            return DEFAULT_CAP
        return int(row["limit_value"])

    def set_capacity(self, group: str, value: int, *, evidence_probe_id: str = "", recovery_state: str = "") -> None:
        self.store.execute(
            "INSERT INTO provider_limits (group_id, limit_value, learned_at, evidence_probe_id, recovery_state)"
            " VALUES (?,?,?,?,?)"
            " ON CONFLICT(group_id) DO UPDATE SET limit_value=excluded.limit_value, learned_at=excluded.learned_at,"
            " evidence_probe_id=excluded.evidence_probe_id, recovery_state=excluded.recovery_state",
            (group, max(1, int(value)), utc_now_iso(), evidence_probe_id or None, recovery_state or None),
        )

    def lower_capacity(self, group: str, *, evidence_probe_id: str = "") -> int:
        """A 429 can reduce the limit immediately."""
        value = max(1, self.capacity(group) - 1)
        self.set_capacity(group, value, evidence_probe_id=evidence_probe_id, recovery_state="lowered")
        return value

    def raise_capacity(self, group: str, *, evidence_probe_id: str = "") -> int:
        """Recovery is a slow additive increase after sustained success."""
        value = self.capacity(group) + 1
        now = utc_now_iso()
        self.store.execute(
            "INSERT INTO provider_limits (group_id, limit_value, learned_at, evidence_probe_id, recovery_state, last_raise_at)"
            " VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(group_id) DO UPDATE SET limit_value=excluded.limit_value, learned_at=excluded.learned_at,"
            " evidence_probe_id=excluded.evidence_probe_id, recovery_state=excluded.recovery_state, last_raise_at=excluded.last_raise_at",
            (group, max(1, int(value)), now, evidence_probe_id or None, "raised", now),
        )
        return value

    def max_capacity(self, group: str) -> int:
        """Get the configured maximum capacity for a group."""
        row = self.store.fetchone("SELECT max_capacity FROM provider_limits WHERE group_id=?", (group,))
        if row is not None and row["max_capacity"] is not None:
            return int(row["max_capacity"])
        # Default max capacities
        if group.startswith("account:nvidia") or group == "account:nvidia":
            return PROVIDER_MAX_CAPS.get("nvidia", DEFAULT_MAX_CAP)
        for provider, cap in PROVIDER_MAX_CAPS.items():
            if group == f"account:{provider}":
                return cap
        if group.startswith("local:"):
            # Local GPU groups never have capacity raised
            return LOCAL_GPU_CAP
        return DEFAULT_MAX_CAP

    def set_max_capacity(self, group: str, value: int) -> None:
        """Set the maximum capacity for a group."""
        self.store.execute(
            "UPDATE provider_limits SET max_capacity=? WHERE group_id=?",
            (max(1, int(value)), group),
        )

    def record_429(self, group: str, *, evidence_probe_id: str = "") -> int:
        """Record a 429 rate limit: lower capacity immediately and record the time.

        This prevents capacity recovery for CAPACITY_RAISE_DELAY_AFTER_429_S seconds.
        """
        now = utc_now_iso()
        # Lower the capacity
        new_cap = self.lower_capacity(group, evidence_probe_id=evidence_probe_id)
        # Record the 429 time and reset consecutive success
        self.store.execute(
            "UPDATE provider_limits SET last_429_at=?, consecutive_success=0 WHERE group_id=?",
            (now, group),
        )
        return new_cap

    def record_success(self, group: str, *, at_full_capacity: bool = False) -> None:
        """Record a successful acquisition for recovery tracking.

        Increments consecutive_success only when at full capacity (all slots in use).
        Does NOT update last_raise_at here; that is updated only when capacity is
        actually raised (in raise_capacity), so the sustained-success check works.
        """
        if at_full_capacity:
            self.store.execute(
                "UPDATE provider_limits SET consecutive_success=consecutive_success+1 WHERE group_id=?",
                (group,),
            )
        else:
            # Not at full capacity - reset consecutive success
            self.store.execute(
                "UPDATE provider_limits SET consecutive_success=0 WHERE group_id=?",
                (group,),
            )

    def maybe_raise_capacity(self, group: str) -> int | None:
        """Check if capacity should be raised based on sustained success.

        Returns the new capacity if raised, None otherwise.
        Conditions:
        - Not a local GPU group (they never get raised)
        - Below max capacity (current < max)
        - No recent 429 (last_429_at older than CAPACITY_RAISE_DELAY_AFTER_429_S)
        - Sustained success period met (consecutive_success * LEASE_TTL_S >= CAPACITY_RAISE_SUSTAINED_S)
        - Not already raised recently (last_raise_at older than CAPACITY_RAISE_SUSTAINED_S)
        """
        # Local GPU groups never get capacity raised
        if group.startswith("local:"):
            return None

        row = self.store.fetchone(
            "SELECT limit_value, max_capacity, last_429_at, last_raise_at, consecutive_success FROM provider_limits WHERE group_id=?",
            (group,),
        )
        if row is None:
            return None

        cap = int(row["limit_value"])
        max_cap = row["max_capacity"]
        if max_cap is None:
            max_cap = self.max_capacity(group)
        max_cap = int(max_cap)

        # Already at max
        if cap >= max_cap:
            return None

        now = self.clock()

        # Check 429 delay
        last_429 = row["last_429_at"]
        if last_429:
            last_429_epoch = _iso_epoch(last_429)
            if last_429_epoch and now - last_429_epoch < CAPACITY_RAISE_DELAY_AFTER_429_S:
                return None

        # Check sustained success: need enough consecutive successes at full capacity
        # Each success represents a lease acquisition at full capacity, which lasts LEASE_TTL_S
        consecutive = int(row["consecutive_success"] or 0)
        sustained_s = consecutive * LEASE_TTL_S
        if sustained_s < CAPACITY_RAISE_SUSTAINED_S:
            return None

        # Check not raised too recently
        last_raise = row["last_raise_at"]
        if last_raise:
            last_raise_epoch = _iso_epoch(last_raise)
            if last_raise_epoch and now - last_raise_epoch < CAPACITY_RAISE_SUSTAINED_S:
                return None

        # All conditions met - raise capacity
        return self.raise_capacity(group)

    def check_all_capacity_recovery(self) -> dict[str, int]:
        """Check all provider limits for capacity recovery.

        Returns a dict of group -> new capacity for each group that was raised.
        """
        rows = self.store.fetchall(
            "SELECT group_id FROM provider_limits WHERE group_id NOT LIKE 'local:%'"
        )
        raised = {}
        for row in rows:
            group = row["group_id"]
            new_cap = self.maybe_raise_capacity(group)
            if new_cap is not None:
                raised[group] = new_cap
        return raised

    # ------------------------------------------------------------- leases
    def live_leases(self, group: str, now_epoch: float | None = None) -> list[dict[str, Any]]:
        now = now_epoch if now_epoch is not None else self.clock()
        rows = self.store.fetchall("SELECT * FROM leases WHERE resource_id LIKE ?", (f"slot:{group}:%",))
        live = []
        for row in rows:
            # An unparseable or missing expiry is an expired lease, never an
            # immortal one: a corrupted row must not hold a slot forever.
            expires = _iso_epoch(row["expires_at"])
            if expires is not None and expires > now:
                live.append(row)
        return live

    def owner_holds_live_lease(self, owner_id: str, now_epoch: float | None = None) -> bool:
        """True when this owner still holds at least one unexpired lease.

        Used to tell a live worker from an orphaned job row: a run killed
        outside the server stops heartbeating, so its lease expires, while a
        live worker keeps it. An unparseable or missing expiry counts as
        expired, never as an immortal lease.
        """
        now = now_epoch if now_epoch is not None else self.clock()
        rows = self.store.fetchall("SELECT expires_at FROM leases WHERE owner_id=?", (owner_id,))
        for row in rows:
            expires = _iso_epoch(row["expires_at"])
            if expires is not None and expires > now:
                return True
        return False

    def acquire(self, group: str, owner_id: str, ttl_s: float = LEASE_TTL_S, now_epoch: float | None = None,
                requester_lane: int | None = None, requester_priority: int | None = None) -> Lease | None:
        """Acquire one slot of a group, or None when the group is at capacity.

        The read of the live slots and the write of the new one happen in one
        BEGIN IMMEDIATE transaction: two processes reading free slots at the
        same instant must not both take them.

        Waiting notes are checked and cleared in the same transaction:
        - A waiting note is recorded per job per group while the job waits for a
          slot of this group (lane, priority, time since it first waited).
        - A slot is never granted to a requester when a strictly more urgent job
          that can use this group is waiting (lower lane, or same lane but lower
          priority). The most urgent waiter wins the freed slot; the comparison
          uses the requester's own lane/priority when provided.
        - When the requester IS the waiter (it holds a note for this group) and no
          strictly more urgent job waits, the slot is granted to it and its note is
          cleared (promotion). A slot a job already holds is never taken away, and
          no attempt is interrupted.
        - A note that has not been renewed for ``WAIT_NOTE_STALE_S`` (2 minutes) is
          stale: it is expired here and no longer protects the slot.
        """
        now = now_epoch if now_epoch is not None else self.clock()
        limit = self.capacity(group)
        with self.store.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM leases WHERE resource_id LIKE ?", (f"slot:{group}:%",)
            ).fetchall()
            live = []
            for row in rows:
                expires = _iso_epoch(row["expires_at"])
                if expires is not None and expires > now:
                    live.append(row)
            for row in live:
                # One owner never holds two slots of the same group: it keeps its own.
                if row["owner_id"] == owner_id:
                    return Lease(row["resource_id"], row["owner_id"], row["fencing_token"],
                                 row["expires_at"], row["heartbeat_at"])
            # Expire stale notes (not renewed within the TTL) before comparing:
            # a stale note no longer protects the slot.
            self._expire_stale_notes_locked(conn, group, now)
            waiting_rows = conn.execute(
                "SELECT id, job_id, lane, priority, waited_at FROM waiting_notes "
                "WHERE group_id=? AND expired=0",
                (group,),
            ).fetchall()
            own_note = None
            if waiting_rows:
                # Most urgent waiter: lowest lane, then lowest priority.
                waiting_rows.sort(key=lambda r: (r["lane"], r["priority"]))
                most_urgent = waiting_rows[0]
                # The requester is the waiter itself when it holds a note here.
                own_note = next((r for r in waiting_rows if r["job_id"] == owner_id), None)
                # Urgency to compare against the most urgent waiter: the waiter's
                # own note when the requester is the waiter, else the requester's
                # declared lane/priority. Without either there is nothing to
                # compare (callers that pass no lane/priority keep the old
                # grant behaviour rather than being refused blindly).
                if own_note is not None:
                    cmp_lane, cmp_priority = int(own_note["lane"]), int(own_note["priority"])
                elif requester_lane is not None and requester_priority is not None:
                    cmp_lane, cmp_priority = int(requester_lane), int(requester_priority)
                else:
                    cmp_lane = cmp_priority = None
                if cmp_lane is not None:
                    # Refuse only when a strictly more urgent waiter exists.
                    # A tie (equal lane+priority) is not strictly more urgent.
                    strictly_more_urgent = (
                        cmp_lane > most_urgent["lane"]
                        or (cmp_lane == most_urgent["lane"]
                            and cmp_priority > most_urgent["priority"])
                    )
                    if strictly_more_urgent:
                        # A more urgent job waits for this group: do not take its slot.
                        return None
            # Find the first free slot BEFORE clearing the note: a grant that
            # fails (group full) must leave the waiter's note intact so it keeps
            # protecting the group for the waiter.
            taken = {row["resource_id"] for row in live}
            free_slot = None
            for slot in range(1, limit + 1):
                if f"slot:{group}:{slot}" not in taken:
                    free_slot = slot
                    break
            if free_slot is None:
                return None
            if own_note is not None:
                # Promotion: the waiter that waited gets the slot; clear its note.
                conn.execute(
                    "UPDATE waiting_notes SET expired=1, updated_at=? WHERE id=?",
                    (_iso_from_epoch(now), own_note["id"]),
                )
            resource_id = f"slot:{group}:{free_slot}"
            token = new_id("fence")
            expires_at = _iso_from_epoch(now + ttl_s)
            heartbeat_at = utc_now_iso()
            conn.execute(
                "INSERT OR REPLACE INTO leases (resource_id, owner_id, fencing_token, expires_at, heartbeat_at)"
                " VALUES (?,?,?,?,?)",
                (resource_id, owner_id, token, expires_at, heartbeat_at),
            )
            # Record success for capacity recovery tracking (provider groups only, not worktree)
            # at_full_capacity is true when this acquisition filled the last free slot
            if not group.startswith("worktree:"):
                at_full_capacity = (len(live) + 1) >= limit
                self.record_success(group, at_full_capacity=at_full_capacity)
            return Lease(resource_id, owner_id, token, expires_at, heartbeat_at)
        return None

    def note_wait(self, job_id: str, group: str, lane: int, priority: int,
                  now_epoch: float | None = None) -> bool:
        """Record (or renew) the waiting note for ``job_id`` waiting on ``group``.

        Creates the note when absent, refreshing its lane/priority/updated_at when
        present so a long wait keeps its first-waited time. Returns True when a
        note was written. Notes are only meaningful for a real job with a group;
        an empty job_id or group is a no-op (the caller's job is simply not noted).
        """
        job_id = str(job_id or "")
        group = str(group or "")
        if not job_id or not group:
            return False
        now = now_epoch if now_epoch is not None else self.clock()
        now_iso = _iso_from_epoch(now)
        existing = self.store.fetchone(
            "SELECT id FROM waiting_notes WHERE job_id=? AND group_id=?", (job_id, group)
        )
        if existing:
            self.store.execute(
                "UPDATE waiting_notes SET lane=?, priority=?, updated_at=?, expired=0 WHERE id=?",
                (int(lane), int(priority), now_iso, existing["id"]),
            )
            return True
        self.store.execute(
            "INSERT INTO waiting_notes (id, job_id, group_id, lane, priority, waited_at, expired, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,0,?,?)",
            (new_id("wait"), job_id, group, int(lane), int(priority), now_iso, now_iso, now_iso),
        )
        return True

    def expire_job_notes(self, job_id: str) -> int:
        """Expire every waiting note of ``job_id`` (job ended or was cancelled).

        Returns the number of notes expired. Idempotent.
        """
        job_id = str(job_id or "")
        if not job_id:
            return 0
        cursor = self.store.execute(
            "UPDATE waiting_notes SET expired=1, updated_at=? WHERE job_id=? AND expired=0",
            (utc_now_iso(), job_id),
        )
        return cursor.rowcount

    def _expire_stale_notes_locked(self, conn, group: str, now: float) -> None:
        """Expire this group's notes not renewed within ``WAIT_NOTE_STALE_S``."""
        cutoff = _iso_from_epoch(now - WAIT_NOTE_STALE_S)
        conn.execute(
            "UPDATE waiting_notes SET expired=1 WHERE group_id=? AND expired=0 AND updated_at<?",
            (group, cutoff),
        )

    def acquire_worktree(self, worktree: str, owner_id: str, ttl_s: float = LEASE_TTL_S) -> Lease | None:
        """One job per worktree is a hard limit separate from provider caps."""
        from .harness import canonical

        return self.acquire(f"worktree:{canonical(worktree)}", owner_id, ttl_s)

    def heartbeat(self, lease: Lease, ttl_s: float = LEASE_TTL_S, now_epoch: float | None = None) -> bool:
        """Refresh a lease only when the fencing token still matches.

        One conditional UPDATE: the row may have been reclaimed between the
        caller's last read and this refresh, and only the write's own row count
        says whether the refresh landed.
        """
        now = now_epoch if now_epoch is not None else self.clock()
        cursor = self.store.execute(
            "UPDATE leases SET heartbeat_at=?, expires_at=?"
            " WHERE resource_id=? AND fencing_token=? AND owner_id=?",
            (utc_now_iso(), _iso_from_epoch(now + ttl_s), lease.resource_id, lease.fencing_token, lease.owner_id),
        )
        return cursor.rowcount > 0

    def release(self, lease: Lease | str, owner_id: str | None = None) -> bool:
        """Release a lease, returning True if a row was actually deleted.

        Only calls the on_release callback when a row was deleted, and only
        when the group is a provider slot group (not worktree). This avoids
        spurious wake-ups and lock-order issues with the dispatcher.
        """
        if isinstance(lease, Lease):
            # Fencing: an older attempt whose slot was reclaimed must not
            # delete the new holder's lease.
            # Extract group from resource_id: "slot:{group}:{slot_num}"
            # Group may contain colons (e.g., "account:test"), so split and rejoin.
            group = ""
            if lease.resource_id.startswith("slot:"):
                parts = lease.resource_id.split(":")
                if len(parts) >= 3:
                    group = ":".join(parts[1:-1])
            cursor = self.store.execute(
                "DELETE FROM leases WHERE resource_id=? AND owner_id=? AND fencing_token=?",
                (lease.resource_id, lease.owner_id, lease.fencing_token),
            )
            deleted = cursor.rowcount > 0
            if deleted and group and self._on_release:
                # Only call on_release for provider slot groups, not worktree.
                # Call it outside any store transaction to avoid lock-order deadlock
                # with the dispatcher's lock.
                self._on_release(group)
            return deleted
        if owner_id is None:
            cursor = self.store.execute("DELETE FROM leases WHERE resource_id=?", (lease,))
            return cursor.rowcount > 0
        cursor = self.store.execute(
            "DELETE FROM leases WHERE resource_id=? AND owner_id=?", (lease, owner_id)
        )
        return cursor.rowcount > 0

    def release_by_owner(self, owner_id: str) -> list[str]:
        """Release all leases held by an owner (job), returning groups that had a deletion.

        This wakes the dispatcher queue for any provider slot groups that were freed.
        """
        rows = self.store.fetchall(
            "SELECT resource_id FROM leases WHERE owner_id=?", (owner_id,)
        )
        freed_groups = []
        for row in rows:
            resource_id = row["resource_id"]
            group = ""
            if resource_id.startswith("slot:"):
                parts = resource_id.split(":")
                if len(parts) >= 3:
                    group = ":".join(parts[1:-1])
            cursor = self.store.execute(
                "DELETE FROM leases WHERE resource_id=? AND owner_id=?",
                (resource_id, owner_id),
            )
            if cursor.rowcount > 0 and group and group not in freed_groups:
                freed_groups.append(group)
        for group in freed_groups:
            if self._on_release:
                self._on_release(group)
        return freed_groups

    def cleanup_expired(self) -> list[str]:
        """Remove expired leases and return groups that had a deletion.

        This wakes the dispatcher queue for any provider slot groups that were freed.
        """
        now = self.clock()
        rows = self.store.fetchall("SELECT resource_id, expires_at FROM leases")
        freed_groups = []
        for row in rows:
            expires = _iso_epoch(row["expires_at"])
            if expires is not None and expires <= now:
                resource_id = row["resource_id"]
                group = ""
                if resource_id.startswith("slot:"):
                    parts = resource_id.split(":")
                    if len(parts) >= 3:
                        group = ":".join(parts[1:-1])
                cursor = self.store.execute(
                    "DELETE FROM leases WHERE resource_id=? AND expires_at=?",
                    (resource_id, row["expires_at"]),
                )
                if cursor.rowcount > 0 and group and group not in freed_groups:
                    freed_groups.append(group)
        for group in freed_groups:
            if self._on_release:
                self._on_release(group)
        return freed_groups

    def holders(self, group: str) -> list[str]:
        return [str(row["owner_id"]) for row in self.live_leases(group)]


@dataclass
class QueueEntry:
    """One submitted job waiting for (or holding) execution capacity."""

    job_id: str
    fn: Callable[[], None]
    lane: int
    priority: int
    seq: int
    worktree: str = ""
    wt_key: str = ""
    is_local: bool = False
    group: str = ""
    # Every capacity group the job is eligible to run on, preferred first.
    # A job starts when ANY of these groups has a free lease slot; ``group``
    # alone (the requested model's group) is only the first preference, never
    # a hard pin. Empty means no group gate: the run's own router decides.
    groups: tuple[str, ...] = ()
    thread: threading.Thread | None = field(default=None, repr=False)
    # When this entry was queued (wall-clock epoch seconds), for age-based priority boost.
    # Uses the job's created_at so age survives requeues and restarts.
    queued_at: float = 0.0
    # A job maintenance stopped mid-work goes before anything that was still waiting.
    resumed: bool = False


class JobDispatcher:
    """Runs queued jobs in parallel, bounded by capacity gates.

    The old single-worker queue serialized every job behind every other. This
    dispatcher starts each job as soon as its gates pass, in lane/priority/
    submission order:

    * one job per worktree (a worktree holds one checkout, full stop);
    * at most ``max_active`` jobs run at once when configured (0 = unlimited);
    * local (GPU) jobs run at most ``local_cap`` at a time, and still respect
      a local-group lease held by an online job using a local fallback;
    * online jobs respect the capacity of every provider account group they
      are eligible for, counted across lease holders (durable, cross-process)
      and entries this dispatcher is actively running. A job starts when ANY
      eligible group has a free slot; the requested model's group is only the
      first preference, never a hard pin, so one full group can never strand a
      job that could run somewhere else.

    Queued entries hold no leases and make no attempts: leases and attempts
    start only when execution begins. A blocked entry stays queued while later
    entries that pass the gates still start (work-conserving scan), so a
    capacity-starved job can never freeze the whole queue. Running jobs never
    wait on the queue: per-attempt provider leases skip or rotate on
    contention, which is what makes the scan deadlock-free.
    """

    # Age boost: after this many seconds, priority improves by 1 (lower is better).
    # Default: 300 seconds (5 minutes) per priority level.
    AGE_BOOST_S = 300.0

    def __init__(
        self,
        leases: LeaseManager | None = None,
        local_cap: int = LOCAL_GPU_CAP,
        thread_name_prefix: str = "curator-job",
        rescan_s: float = DISPATCH_RESCAN_S,
        max_active: int = 0,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self._leases = leases
        # Clock for queue ordering and age-based priority. Tests inject a fake
        # clock so ageing and note expiry are deterministic; production uses
        # the wall clock.
        self._now_fn = now_fn if now_fn is not None else time.time
        self._local_cap = max(1, int(local_cap))
        self._max_active = max(0, int(max_active))
        self._thread_name_prefix = thread_name_prefix
        self._lock = threading.RLock()
        self._queued: list[QueueEntry] = []
        self._active: dict[int, QueueEntry] = {}
        self._seq = itertools.count()
        self._thread_n = itertools.count(1)
        self._closed = False
        self._rescan_s = max(0.0, float(rescan_s))
        self._rescan_stop = threading.Event()
        # Wire up lease release callback for immediate wake-up
        if self._leases is not None:
            self._leases._on_release = self._on_lease_released
        if self._rescan_s > 0:
            # A queued job waits on capacity that changes outside the
            # dispatcher: another run releases its lease, a recovery raises a
            # cap, an expired lease stops counting. This tick re-evaluates the
            # gates so a waiting job starts without another submission.
            threading.Thread(
                target=self._rescan_loop,
                name=f"{self._thread_name_prefix}-rescan",
                daemon=True,
            ).start()
        # Capacity recovery checker: periodically checks if provider limits
        # should be raised based on sustained success at full capacity.
        self._capacity_recovery_stop = threading.Event()
        if self._leases is not None:
            threading.Thread(
                target=self._capacity_recovery_loop,
                name=f"{self._thread_name_prefix}-capacity-recovery",
                daemon=True,
            ).start()

    # ------------------------------------------------------------- submitting
    def submit(
        self,
        fn: Callable[[], None],
        *,
        lane: int = 0,
        priority: int = 0,
        job_id: str = "",
        worktree: str = "",
        is_local: bool = False,
        group: str = "",
        groups: Sequence[str] = (),
        created_at: float = 0.0,
        resumed: bool = False,
    ) -> QueueEntry | None:
        """Queue ``fn`` and start it now if its gates pass, else wait in line.

        ``groups`` lists every capacity group the job may run on, preferred
        first (the requested model's group leads when one was set). The job
        starts as soon as ANY of them has a free slot.

        ``created_at`` is the job's original creation time (wall-clock epoch
        seconds). When provided, it is used for age-based priority so that
        a job's age survives requeues and restarts. If not provided, the
        current wall-clock time is used.

        ``resumed`` marks a job maintenance stopped mid-work: it starts before
        every job that was still waiting, whatever their lane or age.

        Returns the entry, or None when the dispatcher is shut down (the job
        stays queued in the database and the next startup resumes it).
        """
        with self._lock:
            if self._closed:
                log.warning("dispatcher closed; job %s stays queued for the next start", job_id or "?")
                return None
            ordered_groups: list[str] = []
            for candidate in (str(group or ""), *(str(g or "") for g in groups)):
                if candidate and candidate not in ordered_groups:
                    ordered_groups.append(candidate)
            # Use the dispatcher clock for age; created_at is epoch seconds.
            # If not provided, use the current time.
            queued_at = created_at if created_at > 0 else self._now_fn()
            entry = QueueEntry(
                job_id=str(job_id or ""),
                fn=fn,
                lane=int(lane),
                priority=int(priority),
                seq=next(self._seq),
                worktree=str(worktree or ""),
                wt_key=self._canonical_worktree(str(worktree or "")),
                is_local=bool(is_local),
                group=str(group or ""),
                groups=tuple(ordered_groups),
                queued_at=queued_at,
                resumed=resumed,
            )
            # Synchronous bookkeeping: the entry counts as active before
            # submit returns, so a second submission for the same worktree or
            # group sees it and cannot slip past the gate.
            self._queued.append(entry)
            self._sort_queued_locked()
            self._rescan_locked()
            return entry

    def cancel(self, job_id: str) -> bool:
        """Drop a queued job so it never starts. True when an entry was removed.

        Only queued entries can be removed; a running job is cancelled through
        the supervisor, which interrupts its session and reconciles the state.
        A cancelled job's waiting notes are expired: it will never run, so it
        must not keep protecting a slot.
        """
        job_id = str(job_id or "")
        with self._lock:
            before = len(self._queued)
            self._queued = [e for e in self._queued if e.job_id != job_id]
            removed = len(self._queued) < before
        if removed and self._leases is not None:
            self._leases.expire_job_notes(job_id)
        return removed

    def queued_ids(self) -> list[str]:
        with self._lock:
            return [entry.job_id for entry in self._queued]

    def tracks(self, job_id: str) -> bool:
        """True while the dispatcher holds this job, queued or running.

        The watchdog uses this to tell a job that waits on capacity gates
        (tracked: the rescan starts it when a route frees) from one whose
        queue entry was lost (nobody will ever start it).
        """
        job_id = str(job_id or "")
        with self._lock:
            if any(entry.job_id == job_id for entry in self._queued):
                return True
            return any(entry.job_id == job_id for entry in self._active.values())

    def update_groups(self, job_id: str, groups: Sequence[str]) -> None:
        """Replace the groups a waiting job may run on, and check its gates.

        Groups are worked out at submission; a provider that comes back later
        would otherwise never start a job that was already waiting.
        """
        with self._lock:
            for entry in self._queued:
                if entry.job_id == job_id and groups:
                    entry.groups = tuple(dict.fromkeys(str(group) for group in groups if group))
            self._sort_queued_locked()
            self._rescan_locked()

    def _effective_priority(self, entry: QueueEntry, now: float) -> float:
        """Compute effective priority with age boost.

        Lower is better. Age boost reduces priority by 1 every AGE_BOOST_S seconds.
        ``now`` and ``entry.queued_at`` are wall-clock epoch seconds.
        """
        age = now - entry.queued_at
        if age < 0:
            age = 0.0
        boost = age / self.AGE_BOOST_S
        return entry.priority - boost

    def _sort_queued_locked(self) -> None:
        """Resumed jobs first, in the order they were created, then by (lane, effective_priority, queued_at)."""
        now = self._now_fn()
        self._queued.sort(key=lambda e: (0, 0, 0.0, e.queued_at) if e.resumed
                          else (1, e.lane, self._effective_priority(e, now), e.queued_at))

    def _on_lease_released(self, group: str) -> None:
        """Called when a lease is released; triggers immediate rescan for waiting jobs."""
        # Only rescan if there are jobs waiting for this group
        with self._lock:
            for entry in self._queued:
                if group in entry.groups:
                    self._rescan_locked()
                    break

    def shutdown(self, wait: bool = False, cancel_futures: bool = True, timeout: float | None = None) -> None:
        with self._lock:
            self._closed = True
            if cancel_futures:
                # Queued entries stay queued in the database state; the next
                # startup's resume_interrupted() picks them up.
                self._queued.clear()
        self._rescan_stop.set()
        self._capacity_recovery_stop.set()
        if not wait:
            return
        deadline = time.time() + timeout if timeout is not None else None
        while True:
            with self._lock:
                threads = [e.thread for e in self._active.values() if e.thread is not None]
            if not threads:
                return
            for thread in threads:
                # Join outside the lock: a finishing worker needs it to exit.
                join_timeout = None
                if deadline is not None:
                    join_timeout = max(0, deadline - time.time())
                    if join_timeout <= 0:
                        return
                thread.join(timeout=join_timeout)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queued)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    # ------------------------------------------------------------- internals
    def _rescan_locked(self) -> None:
        """Start every queued entry whose gates pass, in order.

        Work-conserving: a blocked entry stays queued and later entries are
        still evaluated, so one capacity-starved job cannot freeze the rest.
        """
        # A slot can be freed by another thread in the middle of a pass, after an
        # older job was told "full" and before a newer one is looked at. The
        # older job is then asked again first. Bounded: the next rescan follows.
        for _ in range(5):
            if not self._rescan_pass_locked():
                return

    def _rescan_pass_locked(self) -> bool:
        """One pass over the queue. True when a slot was freed under it."""
        if self._closed:
            return False
        # Respect maintenance drain: no new jobs start while draining
        if self._maintenance_drain_active():
            return False
        self._sort_queued_locked()
        full: set[str] = set()  # groups an earlier entry of this pass found full
        for entry in list(self._queued):
            code, _reason, _job, busy_groups = self._blocked_info_locked(entry)
            full.update(busy_groups)
            if code == "queued":
                groups = entry.groups or ((entry.group,) if entry.group else ())
                if groups and full.issuperset(groups):
                    return True
                # The job is starting: its wait is over. Expire any waiting note
                # it left behind so a running job never protects a slot it is no
                # longer waiting for.
                self._expire_job_notes(entry.job_id)
                self._queued.remove(entry)
                self._active[entry.seq] = entry
                thread = threading.Thread(
                    target=self._run_entry,
                    args=(entry,),
                    name=f"{self._thread_name_prefix}-{next(self._thread_n)}",
                    daemon=True,
                )
                entry.thread = thread
                thread.start()
            elif code == "provider_capacity":
                # The job waits for a slot of a provider group: note the wait so
                # acquire protects the group for it. Renewed on every pass while
                # it keeps waiting (the note's first-waited time is preserved).
                if self._leases is not None and entry.group and entry.job_id:
                    try:
                        self._leases.note_wait(
                            entry.job_id, entry.group, entry.lane, entry.priority,
                            now_epoch=self._now_fn(),
                        )
                    except Exception:
                        log.exception("waiting note for job %s group %s failed", entry.job_id, entry.group)
                # Stay queued: do not remove or start this entry.
                continue
            else:
                # Some other block (worktree, max_active, local GPU, ...): the job
                # is not waiting for a provider slot, so expire any stale waiting
                # note to avoid blocking lower-priority jobs in a spin loop.
                self._expire_job_notes(entry.job_id)
                continue
        return False

    def _expire_job_notes(self, job_id: str) -> None:
        """Expire the waiting notes of ``job_id``; never fatal to dispatching."""
        if self._leases is None or not job_id:
            return
        try:
            self._leases.expire_job_notes(job_id)
        except Exception:
            log.exception("expiring waiting notes for job %s failed", job_id)

    def _maintenance_drain_active(self) -> bool:
        """Check if maintenance drain is active."""
        if self._leases is not None and hasattr(self._leases, 'store'):
            store = self._leases.store
            if hasattr(store, 'maintenance_get'):
                return store.maintenance_get("drain_active") == "1"
        return False

    def _rescan_loop(self) -> None:
        """Periodic gate re-evaluation for queued entries (daemon thread).

        Bounded and cheap: one pass over the waiting entries every
        ``rescan_s`` seconds, no provider calls. A released lease, a raised
        capacity, or an expired lease starts a waiting job on the next tick.
        """
        while not self._rescan_stop.wait(self._rescan_s):
            if self._closed:
                return
            with self._lock:
                self._rescan_locked()

    def _capacity_recovery_loop(self) -> None:
        """Periodic capacity recovery check for provider limits.

        Checks if any provider limit should be raised based on sustained
        success at full capacity. Runs every CAPACITY_RECOVERY_CHECK_S seconds.
        """
        while not self._capacity_recovery_stop.wait(CAPACITY_RECOVERY_CHECK_S):
            if self._closed:
                return
            if self._leases is not None:
                try:
                    raised = self._leases.check_all_capacity_recovery()
                    if raised:
                        log.info("Capacity raised for groups: %s", raised)
                        # Wake up the dispatcher for any groups that were raised
                        for group in raised:
                            self._on_lease_released(group)
                except Exception:
                    log.exception("Capacity recovery check failed")

    def wait_reason(self, job_id: str) -> str | None:
        """Why this queued job has not started yet, or None if not queued.

        Returns a short human-readable reason (e.g. "worktree busy") for a
        job that is still waiting in the dispatcher queue. Returns None when
        the job is not queued (it is active, finished, or never submitted),
        which callers render as "no wait reason".
        """
        info = self.queued_reason(job_id)
        if info is None:
            return None
        return str(info.get("reason") or "waiting for capacity")

    def queued_reasons(self) -> dict[str, dict[str, Any]]:
        """Structured wait reasons for every queued job, keyed by job_id."""
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for index, entry in enumerate(self._queued, start=1):
                out[entry.job_id] = self._queued_reason_locked(entry, queue_position=index)
            return out

    def queued_reason(self, job_id: str) -> dict[str, Any] | None:
        """Structured wait reason for one queued job, or None if not queued."""
        job_id = str(job_id or "")
        with self._lock:
            for index, entry in enumerate(self._queued, start=1):
                if entry.job_id == job_id:
                    return self._queued_reason_locked(entry, queue_position=index)
            return None

    def _queued_reason_locked(self, entry: QueueEntry, *, queue_position: int) -> dict[str, Any]:
        code, reason, blocking_job_id, busy_groups = self._blocked_info_locked(entry)
        return {
            "code": code,
            "reason": reason,
            "blocking_job_id": blocking_job_id,
            "queue_position": queue_position,
            "details": {
                "worktree": entry.worktree or None,
                "blocking_job_id": blocking_job_id,
                "active_jobs": len(self._active),
                "max_active": self._max_active,
                "busy_groups": busy_groups,
                "queue_position": queue_position,
            },
        }

    def _blocked_info_locked(self, entry: QueueEntry) -> tuple[str, str, str | None, list[str]]:
        """(code, reason, blocking_job_id, busy_groups) for a queued entry."""
        if entry.wt_key:
            for active in self._active.values():
                if active.wt_key and active.wt_key == entry.wt_key:
                    return ("worktree_busy", "worktree busy", active.job_id or None, [])
        if self._max_active > 0 and len(self._active) >= self._max_active:
            return ("max_active_limit", "active job cap reached", None, [])
        if entry.is_local:
            active_local = sum(1 for active in self._active.values() if active.is_local)
            if active_local >= self._local_cap:
                return ("local_gpu_busy", "local GPU slot busy", None, [])
        if self._leases is not None:
            groups = entry.groups or ((entry.group,) if entry.group else ())
            if entry.is_local:
                groups = tuple(name for name in groups if name.startswith("local:"))
            if groups:
                busy_groups = [
                    name
                    for name in groups
                    if len(self._group_holders_locked(name)) >= self._leases.capacity(name)
                ]
                if len(busy_groups) < len(groups):
                    # At least one eligible group has room; not blocked by capacity.
                    return ("queued", "waiting for capacity", None, [])
                return ("provider_capacity", "provider capacity full", None, busy_groups)
        return ("queued", "waiting for capacity", None, [])

    def _gates_open_locked(self, entry: QueueEntry) -> bool:
        return self._blocked_reason_locked(entry) is None

    def _blocked_reason_locked(self, entry: QueueEntry) -> str | None:
        """The first closed gate blocking this entry, as a short label.

        Mirrors ``_gates_open_locked`` gate for gate so the operator-facing
        wait reason always matches the gate that actually holds the job back.
        """
        code, reason, _blocking_job_id, _busy_groups = self._blocked_info_locked(entry)
        if code == "queued":
            # "queued" means no blocking gate was found (waiting for capacity / ready).
            return None
        return reason

    def _group_holders_locked(self, group: str) -> set[str]:
        """Who holds a slot of this group right now.

        Durable lease holders (owner_id is the job id, set by the router when
        an attempt starts) always count against their actual leased group. An
        active entry that has not acquired a provider lease yet reserves only
        its first preferred group until the router picks a real route; it does
        not count against every eligible fallback group, otherwise one running
        job would make every provider look full and strand queued work.
        """
        assert self._leases is not None
        holders = set(self._leases.holders(group))
        for active in self._active.values():
            if not active.job_id:
                continue
            groups = active.groups or ((active.group,) if active.group else ())
            if not groups:
                continue
            if any(active.job_id in self._leases.holders(name) for name in groups):
                continue
            if groups[0] == group:
                holders.add(active.job_id)
        return holders

    def _run_entry(self, entry: QueueEntry) -> None:
        try:
            entry.fn()
        except Exception:
            log.exception("dispatched job %s crashed", entry.job_id or "?")
        finally:
            with self._lock:
                self._active.pop(entry.seq, None)
                self._rescan_locked()

    @staticmethod
    def _canonical_worktree(worktree: str) -> str:
        if not worktree:
            return ""
        try:
            from .harness import canonical

            return str(canonical(worktree))
        except Exception:
            return worktree


@dataclass
class JobView:
    """The scheduler's read-only view of a job."""

    id: str
    worktree: str
    branch: str = ""
    branch_generation: int = 1
    lane: int = 4
    priority: int = 3
    kind: str = "backend_agentic"
    state: str = "queued"

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "worktree": self.worktree,
            "branch": self.branch,
            "branch_generation": self.branch_generation,
            "lane": self.lane,
            "priority": self.priority,
            "kind": self.kind,
            "state": self.state,
        }


def gate_key(job: JobView) -> tuple[str, str, int]:
    """Exact job identity: immutable job ID, worktree, and branch generation.

    A lane waiting for job ``fix-x`` must not be blocked by ``fix-x-round-2``:
    a filename pattern or a process command line matched both.
    """
    return (job.id, job.worktree, int(job.branch_generation))


def gate_open(required: tuple[str, str, int] | None, active: Iterable[JobView]) -> bool:
    """True when no active job holds the exact identity being waited for."""
    if required is None:
        return True
    active_keys = {gate_key(job) for job in active}
    return required not in active_keys


class LaneScheduler:
    """Priority lanes with exact identity gating and focus mode."""

    def __init__(self, recheck_s: int = RECHECK_S, lanes: dict[int, str] | None = None) -> None:
        self.recheck_s = recheck_s
        self.lanes = lanes or dict(LANE_NAMES)

    def lane_name(self, lane: int) -> str:
        return self.lanes.get(lane, f"lane_{lane}")

    def active_jobs(self, jobs: Iterable[JobView]) -> list[JobView]:
        return [job for job in jobs if job.state in {"running", "paused_checking", "starting"}]

    def lane_busy(self, lane: int, jobs: Iterable[JobView]) -> bool:
        """No lane runs a second job while its current job is active."""
        return any(job.lane == lane and job.state in {"running", "starting"} for job in jobs)

    def can_start(self, job: JobView, jobs: Iterable[JobView]) -> tuple[bool, str]:
        """Lane occupancy, exact identity gating, and one job per worktree."""
        if self.lane_busy(job.lane, jobs):
            return False, f"lane {self.lane_name(job.lane)} is busy"
        if not gate_open(gate_key(job), self.active_jobs(jobs)):
            return False, "exact job identity gate is closed"
        for other in self.active_jobs(jobs):
            if other.worktree == job.worktree and other.id != job.id:
                return False, "one job per worktree"
        return True, "ok"

    def ready_jobs(self, jobs: Iterable[JobView]) -> list[JobView]:
        """Queued jobs in lane order, then priority, then job ID (stable)."""
        queued = [job for job in jobs if job.state == "queued"]
        queued.sort(key=lambda job: (job.lane, job.priority, job.id))
        return queued

    def answering(
        self,
        candidates: Sequence[dict[str, Any]],
        health: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """The candidates that answer right now, in the given strength order.

        A route at its limit or with a known terminal probe state is skipped for
        this pass; the whole list is rechecked every three minutes.
        """
        answering = []
        for route in candidates:
            state = _route_health(health, route)
            if state in {"quota_exhausted", "capacity_limited", "safety_blocked", "too_large", "unavailable",
                         "paid_only", "tool_incompatible", "rate_limited"}:
                continue
            answering.append(route)
        return answering

    def pick_first_answering(
        self,
        job: JobView,
        candidates: Sequence[dict[str, Any]],
        health: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Start on the first candidate that answers now, never the strongest
        candidate that might return later."""
        answering = self.answering(candidates, health)
        return answering[0] if answering else None

    def focus_mode_active(self, lanes_active: int, strong_routes: int) -> bool:
        """Focus mode runs when answering strong routes are scarcer than lanes."""
        return strong_routes < lanes_active

    def focus_pauses(
        self,
        queued: Sequence[JobView],
        *,
        strong_routes: int,
        active_lanes: Iterable[int] | None = None,
    ) -> list[str]:
        """Lower lanes pause at a safe checkpoint when capacity is short.

        A paused job keeps its worktree, branch, and history; it never triggers
        paid spend and resumes when capacity returns.
        """
        lanes_active = set(active_lanes) if active_lanes is not None else {job.lane for job in queued}
        if not self.focus_mode_active(len(lanes_active), strong_routes):
            return []
        paused: list[str] = []
        top_lanes = sorted(lanes_active)[: max(1, min(strong_routes, len(lanes_active)))]
        for job in queued:
            if job.lane not in top_lanes:
                paused.append(job.id)
        return paused

    def recheck_due(self, last_check_at: float | None, now: float | None = None) -> bool:
        if last_check_at is None:
            return True
        moment = now if now is not None else time.time()
        return (moment - last_check_at) >= self.recheck_s


def _route_health(health: dict[str, Any], route: dict[str, Any]) -> str:
    route_id = str(route.get("id") or "")
    state = health.get(route_id)
    if isinstance(state, dict):
        state = state.get("tool_state") or state.get("text_state") or "unknown"
    return str(state or "unknown")


def _iso_epoch(value: str | None) -> float | None:
    from datetime import datetime

    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _iso_from_epoch(epoch: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(epoch, tz=UTC).isoformat(timespec="microseconds")


def job_from_row(row: dict[str, Any]) -> JobView:
    return JobView(
        id=str(row.get("id") or ""),
        worktree=str(row.get("worktree") or ""),
        branch=str(row.get("branch") or ""),
        branch_generation=int(row.get("branch_generation") or 1),
        lane=urgency(row.get("lane"), 4),
        priority=urgency(row.get("priority")),
        kind=str(row.get("kind") or "backend_agentic"),
        state=str(row.get("state") or "queued"),
    )


def load_jobs(store: Store) -> list[JobView]:
    return [job_from_row(row) for row in store.fetchall("SELECT * FROM jobs ORDER BY created_at")]
