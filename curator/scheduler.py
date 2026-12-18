"""Priority lanes, provider leases, focus mode, and exact job-identity gating.

Replaces ``queue_run.sh`` and ``lane.sh`` with durable state instead of process
polling. Defaults are measured, not aspirational: NVIDIA NIM starts at two
concurrent jobs, the OpenCode shared allowance at two, OpenRouter, OrcaRouter,
and Google at one, and every other provider at one until evidence supports more.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC
from typing import Any

from .store import Store, new_id, utc_now_iso

# Initial per-provider caps (section 3.5). A 429 lowers a cap immediately;
# recovery is a conservative additive increase after sustained success.
PROVIDER_CAPS: dict[str, int] = {"nvidia": 2, "opencode": 2, "openrouter": 1, "orcarouter": 1, "google": 1}
DEFAULT_CAP = 1
LOCAL_GPU_CAP = 1

# The whole candidate list is rechecked on this cadence: nothing waits on one
# model's limit.
RECHECK_S = 180
LEASE_TTL_S = 900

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


class LeaseManager:
    """Durable leases with fencing tokens and per-group capacity.

    Each capacity slot is its own lease row, so a group with capacity N holds at
    most N owners. An expired lease can be reclaimed only by stealing the slot,
    and the fencing token rejects events from an older attempt.
    """

    def __init__(self, store: Store, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.clock = clock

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
        self.set_capacity(group, value, evidence_probe_id=evidence_probe_id, recovery_state="raised")
        return value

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

    def acquire(self, group: str, owner_id: str, ttl_s: float = LEASE_TTL_S, now_epoch: float | None = None) -> Lease | None:
        """Acquire one slot of a group, or None when the group is at capacity.

        The read of the live slots and the write of the new one happen in one
        BEGIN IMMEDIATE transaction: two processes reading free slots at the
        same instant must not both take them.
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
            if len(live) >= limit:
                return None
            taken = {row["resource_id"] for row in live}
            for slot in range(1, limit + 1):
                resource_id = f"slot:{group}:{slot}"
                if resource_id in taken:
                    continue
                token = new_id("fence")
                expires_at = _iso_from_epoch(now + ttl_s)
                heartbeat_at = utc_now_iso()
                conn.execute(
                    "INSERT OR REPLACE INTO leases (resource_id, owner_id, fencing_token, expires_at, heartbeat_at)"
                    " VALUES (?,?,?,?,?)",
                    (resource_id, owner_id, token, expires_at, heartbeat_at),
                )
                return Lease(resource_id, owner_id, token, expires_at, heartbeat_at)
        return None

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

    def release(self, lease: Lease | str, owner_id: str | None = None) -> None:
        if isinstance(lease, Lease):
            # Fencing: an older attempt whose slot was reclaimed must not
            # delete the new holder's lease.
            self.store.execute(
                "DELETE FROM leases WHERE resource_id=? AND owner_id=? AND fencing_token=?",
                (lease.resource_id, lease.owner_id, lease.fencing_token),
            )
            return
        if owner_id is None:
            self.store.execute("DELETE FROM leases WHERE resource_id=?", (lease,))
            return
        self.store.execute(
            "DELETE FROM leases WHERE resource_id=? AND owner_id=?", (lease, owner_id)
        )

    def holders(self, group: str) -> list[str]:
        return [str(row["owner_id"]) for row in self.live_leases(group)]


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
        lane=int(row.get("lane") or 4),
        priority=int(row.get("priority") or 3),
        kind=str(row.get("kind") or "backend_agentic"),
        state=str(row.get("state") or "queued"),
    )


def load_jobs(store: Store) -> list[JobView]:
    return [job_from_row(row) for row in store.fetchall("SELECT * FROM jobs ORDER BY created_at")]
