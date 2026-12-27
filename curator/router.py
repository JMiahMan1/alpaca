"""Per-call and per-job attempts, same-route transport retries, and fallthrough.

Each attempt has one structured terminal result. The router examines that
result and the exit code; it never greps a successful log for words such as
``quota``, so a success log that mentions quota runs once and stops.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .probes import TERMINAL_FOR_REQUEST
from .provider_status import parse_reset
from .scheduler import Lease, LeaseManager
from .store import utc_now_iso

TRANSPORT_RETRIES = 3
TRANSPORT_BACKOFF_S = 20.0
BACKOFF_JITTER_S = 5.0

# Fall through to the next eligible route on these terminal classes.
FALLTHROUGH_STATES = frozenset(TERMINAL_FOR_REQUEST) | {"transport_error_exhausted", "verification_failed", "unknown", "no_progress"}
# Retry the same route on these, before any fallthrough.
TRANSPORT_STATES = frozenset({"transport_error"})
# Stop the job for correction instead of churning providers.
STOP_STATES = frozenset({"caller_error", "invalid_brief"})
# A provider throttle: the route answered "not now", not "cannot do it". The
# job rotates to another account group, carries the harness session over, and
# comes back to the throttled group last, after a cooldown.
THROTTLE_STATES = frozenset({"rate_limited", "capacity_limited", "quota_exhausted"})
# A quota is spent for the whole account group, so its other routes are skipped
# for this request; capacity and rate limits only defer them.
GROUP_SPENT_STATES = frozenset({"quota_exhausted"})
THROTTLE_COOLDOWN_S = 60.0

# States that apply narrowest-scope throttling after a fallthrough: the
# provider throttle states plus account-level credit/auth failures, which are
# scoped to the whole provider (the narrowest proven scope for those classes).
THROTTLE_SCOPE_STATES = THROTTLE_STATES | frozenset({"credit_error", "auth_error"})

# Classify failure types for route health tracking and cooldown.
# These are terminal states that should trigger cooldown before retrying.
ROUTE_COOLDOWN_STATES = frozenset({
    "rate_limited", "capacity_limited", "quota_exhausted",
    "unavailable", "paid_only", "transport_error_exhausted",
    "credit_error", "auth_error",
})
# Maximum total route changes (fallthroughs) per job.
MAX_ROUTE_CHANGES_PER_JOB = 10
# Maximum total attempts per job (across all routes).
MAX_ATTEMPTS_PER_JOB = 20
# Time budget per job in seconds before giving up.
JOB_TIME_BUDGET_S = 900.0
# The longest any model is left alone, whatever the reason and whatever time its provider
# names: after this it is asked again, just in case.
MAX_COOLDOWN_S = 15 * 60.0
# Per-route cooldown seconds after a failure in ROUTE_COOLDOWN_STATES.
ROUTE_COOLDOWN_S = 120.0
# A spent quota or an account without credit does not come back in two minutes.
# Used when the provider names no reset time of its own.
QUOTA_COOLDOWN_S = MAX_COOLDOWN_S
ACCOUNT_COOLDOWN_S = MAX_COOLDOWN_S
NO_MODEL_ACCESS = re.compile(r"does not have access to model|no longer available", re.IGNORECASE)
NO_MODEL_ACCESS_COOLDOWN_S = MAX_COOLDOWN_S
# NVIDIA takes a hosted model down and puts it back within the hour. Asked again every two minutes it
# cost 57 attempts in one day.
MODEL_AWAY = re.compile(r"not found for account", re.IGNORECASE)
MODEL_AWAY_COOLDOWN_S = MAX_COOLDOWN_S


# "Quota exceeded ... model: gemini-3.8-flash", "limit exceeded for model gemini-3.8-flash (limit: 20 ...)"
NAMED_MODEL = re.compile(r"\bmodel(?:\s*[:=]\s*|\s+)[\"'`]?((?:[\w~.-]+/)*[\w.:-]*\d[\w.:-]*)", re.IGNORECASE)


def named_model(detail: str) -> str:
    """The model a refusal is about, without its maker, or "" when it names none."""
    found = NAMED_MODEL.search(detail or "")
    return found.group(1).rstrip(".:-").rsplit("/", 1)[-1].lower() if found else ""


def cooldown_seconds(error_class: str, detail: str = "", now: float | None = None) -> float:
    """How long a route stays out after ``error_class``, or 0 for no cooldown.

    The provider's own reset time wins ("retry in 2h", "resets at UTC
    midnight"); otherwise the class decides.
    """
    if error_class not in ROUTE_COOLDOWN_STATES:
        return 0.0
    if MODEL_AWAY.search(detail):
        return MODEL_AWAY_COOLDOWN_S
    if NO_MODEL_ACCESS.search(detail):
        # The key is fine, this one model is not part of it. Only a person
        # changes that, so do not ask again every two minutes.
        return NO_MODEL_ACCESS_COOLDOWN_S
    if error_class in THROTTLE_SCOPE_STATES and detail:
        stamp = time.time() if now is None else now
        reset_at = parse_reset(detail, stamp)
        if reset_at is not None and reset_at > stamp:
            return min(MAX_COOLDOWN_S, max(ROUTE_COOLDOWN_S, reset_at - stamp))
    if error_class == "quota_exhausted":
        return QUOTA_COOLDOWN_S
    if error_class in {"credit_error", "auth_error"}:
        return ACCOUNT_COOLDOWN_S
    return ROUTE_COOLDOWN_S


def account_scope(entry: PlanEntry) -> str:
    """The account a credit or auth failure applies to.

    ``opencode`` is a harness in front of several accounts, so its provider id
    is too wide a scope: one empty account would rule out all the others.
    """
    if entry.provider == "opencode":
        return str(entry.route.get("quota_group") or entry.concurrency_group)
    return entry.provider


class Directive(Enum):
    DONE = "done"
    RETRY_SAME = "retry_same"
    FALLTHROUGH = "fallthrough"
    STOP = "stop"
    RECHECK = "recheck"


@dataclass
class TerminalResult:
    """The structured terminal result of one attempt."""

    ok: bool
    error_class: str | None = None
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "error_class": self.error_class, "detail": self.detail, "evidence": self.evidence}


@dataclass
class AttemptOutcome:
    """What the runner observed for one attempt."""

    exit_code: int
    terminal: TerminalResult
    log_tail: str = ""

    @property
    def succeeded(self) -> bool:
        return self.terminal.ok and self.exit_code == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "terminal": self.terminal.as_dict(),
            "log_tail": self.log_tail[-500:],
        }


@dataclass
class PlanEntry:
    """One candidate route in a dispatch plan, with its retry bookkeeping."""

    route: dict[str, Any]
    provider: str
    lease: Lease | None = None
    transport_retries: int = 0
    stall_restarts: int = 0
    status: str = "pending"  # pending | leased | skipped_capacity | done | fallthrough | stopped
    attempt_numbers: int = 0
    loop_steers: int = 0
    looping_call: str = ""  #: what it was last warned about
    nudges: int = 0
    # Route health tracking for cooldown and failure classification.
    cooldown_until: float = 0.0
    failure_count: int = 0
    last_failure_class: str = ""
    # Per-entry session tracking so concurrent jobs sharing a route_id never
    # quiesce or inherit each other's sessions.
    last_session_id: str = ""
    last_worktree: str = ""

    @property
    def route_id(self) -> str:
        return str(self.route.get("id") or "")

    @property
    def native_id(self) -> str:
        return str(self.route.get("native_id") or "")

    @property
    def concurrency_group(self) -> str:
        return str(self.route.get("concurrency_group") or f"account:{self.provider}")

    def is_cooling(self, now: float) -> bool:
        """Check if this route is in cooldown."""
        return self.cooldown_until > now

    def record_failure(self, error_class: str, now: float, detail: str = "") -> None:
        """Record a failure and set cooldown."""
        self.failure_count += 1
        self.last_failure_class = error_class
        if error_class in ROUTE_COOLDOWN_STATES:
            self.cooldown_until = now + cooldown_seconds(error_class, detail, now)


@dataclass
class JobResult:
    """Final routing outcome for a job."""

    status: str  # done | failed | stopped
    route: dict[str, Any] | None = None
    attempts: int = 0
    fallthroughs: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "native_id": (self.route or {}).get("native_id"),
            "route_id": (self.route or {}).get("id"),
            "attempts": self.attempts,
            "fallthroughs": list(self.fallthroughs),
            "reason": self.reason,
        }


ACCOUNT_EXHAUSTION_MARKERS: tuple[str, ...] = (
    "free-models-per-day",
    "daily free allocation",
    "10,000 neurons",
    "trial key, which is limited",
    "1000 api calls / month",
    "credit balance is too low",
    "insufficient balance",
    "insufficient credit",
    "insufficient_quota",
)


def is_account_wide_exhaustion(detail: str) -> bool:
    """True when the provider message proves the whole account group is spent."""
    low = (detail or "").lower()
    return any(marker in low for marker in ACCOUNT_EXHAUSTION_MARKERS)


def rotate_after_throttle(
    remaining: Sequence[PlanEntry],
    throttled: PlanEntry,
    error_class: str,
    detail: str = "",
) -> tuple[list[PlanEntry], list[PlanEntry]]:
    """Reorder the rest of a plan after a provider throttle.

    A refusal says something about the model that gave it and nothing about its neighbours: one model's
    share can be used up while the next one on the same service still works, so every model is asked itself.
    When the provider message proves an account-wide daily or balance cap (for example OpenRouter
    free-models-per-day or Cloudflare daily neurons), or on a rejected key (auth_error), sibling routes
    sharing that account group are skipped immediately so jobs do not re-test every dead sibling model.
    Returns ``(new_remaining, skipped)``.
    """
    if error_class in {"quota_exhausted", "credit_error"} and is_account_wide_exhaustion(detail):
        group = throttled.concurrency_group
        same = [entry for entry in remaining if entry.concurrency_group == group]
        other = [entry for entry in remaining if entry.concurrency_group != group]
        for entry in same:
            entry.status = "skipped_account_wide"
        return other, same
    if error_class in {"rate_limited", "capacity_limited", "quota_exhausted", "credit_error"}:
        same = [entry for entry in remaining if entry.route_id == throttled.route_id]
        other = [entry for entry in remaining if entry.route_id != throttled.route_id]
        return other + same, []
    elif error_class == "auth_error":
        # Account/provider scope: all routes from the same provider/account
        scope = account_scope(throttled)
        same = [entry for entry in remaining if account_scope(entry) == scope]
        other = [entry for entry in remaining if account_scope(entry) != scope]
        for entry in same:
            entry.status = "skipped_account_wide"
        return other, same
    else:
        # Default to concurrency group (account) for backward compatibility
        group = throttled.concurrency_group
        same = [entry for entry in remaining if entry.concurrency_group == group]
        other = [entry for entry in remaining if entry.concurrency_group != group]
        if error_class in GROUP_SPENT_STATES:
            for entry in same:
                entry.status = "skipped_group_spent"
            return other, same
        return other + same, []


class Router:
    """Drives attempts across candidates with leases and retries."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        transport_retries: int = TRANSPORT_RETRIES,
        backoff_s: float = TRANSPORT_BACKOFF_S,
        interrupt: Callable[[PlanEntry], None] | None = None,
        leases: LeaseManager | None = None,
        store: Any | None = None,
        max_attempts_per_job: int = MAX_ATTEMPTS_PER_JOB,
        max_route_changes_per_job: int = MAX_ROUTE_CHANGES_PER_JOB,
        job_time_budget_s: float = JOB_TIME_BUDGET_S,
    ) -> None:
        self.clock = clock
        self.sleep = sleep
        self.transport_retries = transport_retries
        self.backoff_s = backoff_s
        self.interrupt = interrupt
        self.leases = leases
        self.store = store
        self.max_attempts_per_job = max_attempts_per_job
        self.max_route_changes_per_job = max_route_changes_per_job
        self.job_time_budget_s = job_time_budget_s

    # ------------------------------------------------------------------ plan
    def build_plan(
        self,
        selection: Any,
        leases: LeaseManager | None = None,
        owner_id: str = "",
    ) -> list[PlanEntry]:
        """Strength-ordered plan from a selection; capacity is acquired lazily."""
        entries: list[PlanEntry] = []
        for candidate in selection.ranked:
            route = candidate.route
            entries.append(PlanEntry(route=route, provider=str(route.get("provider_id") or route.get("provider") or "")))
        return entries

    def acquire(self, entry: PlanEntry, leases: LeaseManager | None, owner_id: str,
                requester_lane: int | None = None, requester_priority: int | None = None) -> bool:
        """Per-provider concurrency lease. A route at its limit is skipped.

        ``requester_lane``/``requester_priority`` describe the requesting job so
        the lease manager can refuse a less urgent job while a more urgent one
        waits for this group (see ``LeaseManager.acquire``). Callers without job
        context pass nothing and keep the plain grant behaviour.
        """
        if leases is None:
            entry.status = "leased"
            return True
        lease = leases.acquire(entry.concurrency_group, owner_id or f"job:{entry.route_id}",
                               requester_lane=requester_lane, requester_priority=requester_priority)
        if lease is None:
            entry.status = "skipped_capacity"
            return False
        entry.lease = lease
        entry.status = "leased"
        return True

    # ------------------------------------------------------------- directives
    def directive(self, outcome: AttemptOutcome, entry: PlanEntry) -> Directive:
        """Classify one structured outcome into the next directive."""
        terminal = outcome.terminal
        if not terminal.ok:
            error_class = terminal.error_class or "unknown"
            if error_class in STOP_STATES:
                return Directive.STOP
            if error_class in TRANSPORT_STATES and entry.transport_retries < self.transport_retries:
                return Directive.RETRY_SAME
            if error_class in TRANSPORT_STATES:
                return Directive.FALLTHROUGH
            if error_class in FALLTHROUGH_STATES:
                return Directive.FALLTHROUGH
            return Directive.FALLTHROUGH
        # A structured success with a nonzero exit is classified once, from the
        # structured result: an inverted exit-code test re-ran finished jobs.
        if outcome.exit_code == 0:
            return Directive.DONE
        return Directive.FALLTHROUGH

    def evidence_class(self, outcome: AttemptOutcome) -> str:
        """The structured verdict, never the exit code alone: the exit code is
        combined with it so an inverted exit-code test cannot re-run a job."""
        if outcome.terminal.ok:
            return "ok"
        return outcome.terminal.error_class or "unknown"

    # ------------------------------------------------------------------ drive
    def run_job(
        self,
        selection: Any,
        attempt_fn: Callable[[PlanEntry], AttemptOutcome],
        *,
        leases: LeaseManager | None = None,
        owner_id: str = "",
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> JobResult:
        """Run every candidate in order until one completes verified work.

        Transport failures retry the same route with a bounded backoff, quota
        and capacity failures fall through with evidence, and a caller error
        stops the job for correction.

        Route failures are classified and cooled down; weak routes are skipped
        for substantive jobs; total attempts and route changes are capped.
        """
        remaining = self.build_plan(selection, leases, owner_id)
        attempts = 0
        fallthroughs: list[dict[str, Any]] = []
        throttled_groups: set[str] = set()
        route_changes = 0
        job_start = self.clock()
        while remaining:
            # Check job time budget.
            if self.clock() - job_start > self.job_time_budget_s:
                if on_event:
                    on_event("JOB_TIME_BUDGET_EXCEEDED", {"job_id": owner_id, "budget_s": self.job_time_budget_s})
                return JobResult(
                    status="failed",
                    attempts=attempts,
                    fallthroughs=fallthroughs,
                    reason=f"job time budget exceeded ({self.job_time_budget_s:.0f}s)",
                )
            # Check total attempts cap.
            if attempts >= self.max_attempts_per_job:
                if on_event:
                    on_event("MAX_ATTEMPTS_EXCEEDED", {"job_id": owner_id, "max_attempts": self.max_attempts_per_job})
                return JobResult(
                    status="failed",
                    attempts=attempts,
                    fallthroughs=fallthroughs,
                    reason=f"max attempts per job exceeded ({self.max_attempts_per_job})",
                )
            # Check route changes cap.
            if route_changes >= self.max_route_changes_per_job:
                if on_event:
                    on_event("MAX_ROUTE_CHANGES_EXCEEDED", {"job_id": owner_id, "max_changes": self.max_route_changes_per_job})
                return JobResult(
                    status="failed",
                    attempts=attempts,
                    fallthroughs=fallthroughs,
                    reason=f"max route changes per job exceeded ({self.max_route_changes_per_job})",
                )

            entry = remaining.pop(0)

            # Skip routes that are cooling down (check both in-memory and persisted).
            now = self.clock()
            if entry.is_cooling(now):
                if on_event:
                    on_event(
                        "ROUTE_SKIPPED_COOLDOWN",
                        {"route_id": entry.route_id, "native_id": entry.native_id,
                         "cooldown_remaining_s": round(entry.cooldown_until - now, 1)},
                    )
                continue
            # Check persisted route health cooldown
            if self.store is not None:
                from curator.store import is_route_cooling
                if is_route_cooling(self.store, entry.route_id, now):
                    health = self.store.fetchone(
                        "SELECT cooldown_until FROM route_health WHERE route_id=?",
                        (entry.route_id,)
                    )
                    cooldown_remaining = 0.0
                    if health and health["cooldown_until"]:
                        from curator.store import iso_to_epoch
                        cooldown_epoch = iso_to_epoch(health["cooldown_until"])
                        if cooldown_epoch:
                            cooldown_remaining = max(0.0, cooldown_epoch - now)
                    if on_event:
                        on_event(
                            "ROUTE_SKIPPED_COOLDOWN",
                            {"route_id": entry.route_id, "native_id": entry.native_id,
                             "cooldown_remaining_s": round(cooldown_remaining, 1)},
                        )
                    continue

            # Check if this entry's route, quota group, or provider is throttled
            entry_quota_group = entry.route.get("quota_group") or entry.concurrency_group
            if (entry.route_id in throttled_groups or
                entry_quota_group in throttled_groups or
                entry.provider in throttled_groups):
                self.sleep(THROTTLE_COOLDOWN_S)
            if not self.acquire(entry, leases, owner_id):
                if on_event:
                    on_event(
                        "ROUTE_SKIPPED_CAPACITY",
                        {"route_id": entry.route_id, "native_id": entry.native_id,
                         "group": entry.concurrency_group},
                    )
                continue
            try:
                while True:
                    entry.attempt_numbers += 1
                    attempts += 1
                    outcome = attempt_fn(entry)
                    directive = self.directive(outcome, entry)
                    if directive is Directive.DONE:
                        entry.status = "done"
                        # Persist success to database for cross-job health tracking
                        if self.store is not None:
                            from curator.store import record_route_success
                            route = entry.route
                            model_id = str(route.get("model_id") or "")
                            provider_id = str(route.get("provider_id") or route.get("provider") or "")
                            account_id = route.get("account_id")
                            # Extract latency and tokens from evidence if available
                            latency_ms = outcome.terminal.evidence.get("latency_ms")
                            tokens = outcome.terminal.evidence.get("tokens")
                            record_route_success(
                                self.store,
                                entry.route_id,
                                model_id,
                                provider_id,
                                account_id,
                                latency_ms,
                                tokens,
                                self.clock(),
                            )
                        if on_event:
                            on_event(
                                "ROUTE_DONE",
                                {"route_id": entry.route_id, "native_id": entry.native_id,
                                 "attempts": entry.attempt_numbers},
                            )
                        return JobResult(status="done", route=entry.route, attempts=attempts,
                                         fallthroughs=fallthroughs)
                    if directive is Directive.RETRY_SAME:
                        entry.transport_retries += 1
                        if on_event:
                            on_event(
                                "TRANSPORT_RETRY",
                                {
                                    "route_id": entry.route_id,
                                    "native_id": entry.native_id,
                                    "retry": entry.transport_retries,
                                    "error_class": outcome.terminal.error_class,
                                },
                            )
                        self.quiesce(entry)
                        self.pause(entry.transport_retries)
                        continue
                    if directive is Directive.STOP:
                        entry.status = "stopped"
                        if on_event:
                            on_event(
                                "ROUTE_STOPPED",
                                {"route_id": entry.route_id, "native_id": entry.native_id,
                                 "detail": outcome.terminal.detail},
                            )
                        return JobResult(status="stopped", route=entry.route, attempts=attempts,
                                         fallthroughs=fallthroughs,
                                         reason=outcome.terminal.detail or "caller error")
                    # FALLTHROUGH: record terminal evidence for this request.
                    entry.status = "fallthrough"
                    classification = self.evidence_class(outcome)
                    fallthroughs.append(
                        {
                            "route_id": entry.route_id,
                            "native_id": entry.native_id,
                            "provider": entry.provider,
                            "classification": classification,
                            "detail": outcome.terminal.detail,
                            "evidence_at": utc_now_iso(),
                            "exit_code": outcome.exit_code,
                        }
                    )
                    # Record failure for cooldown tracking.
                    entry.record_failure(classification, self.clock(), outcome.terminal.detail or "")
                    # Persist failure to database for cross-job cooldown tracking
                    if self.store is not None:
                        from curator.store import record_route_failure
                        route = entry.route
                        model_id = str(route.get("model_id") or "")
                        provider_id = str(route.get("provider_id") or route.get("provider") or "")
                        account_id = route.get("account_id")
                        record_route_failure(
                            self.store,
                            entry.route_id,
                            model_id,
                            provider_id,
                            account_id,
                            classification,
                            self.clock(),
                            detail=outcome.terminal.detail or "",
                        )
                    route_changes += 1
                    if route_changes >= self.max_route_changes_per_job:
                        if on_event:
                            on_event("MAX_ROUTE_CHANGES_EXCEEDED", {"job_id": owner_id, "max_changes": self.max_route_changes_per_job})
                        return JobResult(
                            status="failed",
                            attempts=attempts,
                            fallthroughs=fallthroughs,
                            reason=f"max route changes per job exceeded ({self.max_route_changes_per_job})",
                        )

                    if on_event:
                        on_event(
                            "ROUTE_FALLTHROUGH",
                            {
                                "route_id": entry.route_id,
                                "native_id": entry.native_id,
                                "classification": classification,
                            },
                        )
                    if classification in THROTTLE_SCOPE_STATES:
                        detail = str(outcome.terminal.detail or "")
                        remaining, skipped = rotate_after_throttle(remaining, entry, classification, detail=detail)
                        # Apply throttle at the narrowest proven scope
                        if classification in {"rate_limited", "capacity_limited"}:
                            # Route/model level: only this specific route is cooled
                            # No need to add to throttled_groups; cooldown handles it
                            # Also record the 429 for capacity recovery tracking
                            if self.leases is not None:
                                self.leases.record_429(entry.concurrency_group)
                        elif classification in {"quota_exhausted", "credit_error"}:
                            if is_account_wide_exhaustion(detail):
                                throttled_groups.add(entry.concurrency_group)
                            else:
                                throttled_groups.add(entry.route_id)
                        elif classification == "auth_error":
                            # A rejected key: the same for the whole account
                            throttled_groups.add(entry.provider)
                        else:
                            # Default to concurrency group for backward compatibility
                            throttled_groups.add(entry.concurrency_group)
                        for item in skipped:
                            fallthroughs.append(group_spent_evidence(item, entry, classification))
                            route_changes += 1
                            if route_changes >= self.max_route_changes_per_job:
                                if on_event:
                                    on_event("MAX_ROUTE_CHANGES_EXCEEDED", {"job_id": owner_id, "max_changes": self.max_route_changes_per_job})
                                return JobResult(
                                    status="failed",
                                    attempts=attempts,
                                    fallthroughs=fallthroughs,
                                    reason=f"max route changes per job exceeded ({self.max_route_changes_per_job})",
                                )
                    break
            finally:
                self.release(entry)
        return JobResult(
            status="failed",
            attempts=attempts,
            fallthroughs=fallthroughs,
            reason="every eligible route recorded a terminal outcome",
        )

    def quiesce(self, entry: PlanEntry) -> None:
        """Interrupt any leftover session for this attempt before a retry."""
        if self.interrupt is not None:
            self.interrupt(entry)

    def pause(self, retries: int) -> None:
        """20 second initial backoff plus bounded jitter (section 6.3)."""
        delay = self.backoff_s * retries + min(BACKOFF_JITTER_S, 1.0 * retries)
        self.sleep(delay)

    def release(self, entry: PlanEntry) -> None:
        if entry.lease is not None and self.leases is not None:
            self.leases.release(entry.lease)
        entry.lease = None


def group_spent_evidence(
    entry: PlanEntry, spent_by: PlanEntry, classification: str | None = None
) -> dict[str, Any]:
    """Terminal evidence for a route skipped because its group is spent.

    The classification is the one the spending route actually recorded: a
    credit or auth failure is not relabeled as a spent quota. Falls back to
    the spending entry's last failure class, and finally to ``quota_exhausted``
    for a caller that carries neither.
    """
    resolved = classification or spent_by.last_failure_class or "quota_exhausted"
    if resolved in GROUP_SPENT_STATES:
        detail = f"account group {entry.concurrency_group} quota spent (seen on {spent_by.native_id})"
    else:
        detail = f"account group {entry.concurrency_group} skipped: {resolved} (seen on {spent_by.native_id})"
    return {
        "route_id": entry.route_id,
        "native_id": entry.native_id,
        "provider": entry.provider,
        "classification": resolved,
        "detail": detail,
        "evidence_at": utc_now_iso(),
        "exit_code": None,
    }


def certificate_from_fallthroughs(
    result: JobResult,
    *,
    job_id: str,
    kind: str,
    free_routes: Sequence[dict[str, Any]],
) -> Any:
    """Build a free exhaustion certificate from recorded fallthrough evidence."""
    from .policy import FreeEvidence, FreeExhaustionCertificate

    known = {item["route_id"]: item for item in result.fallthroughs}
    entries: list[FreeEvidence] = []
    for route in free_routes:
        route_id = str(route.get("id") or "")
        item = known.get(route_id)
        if item is None:
            classification = "unknown"
            evidence_at = ""
            reset_at = None
        else:
            classification = str(item["classification"])
            evidence_at = str(item["evidence_at"])
            reset_at = None
        entries.append(
            FreeEvidence(
                route_id=route_id,
                native_id=str(route.get("native_id") or ""),
                provider=str(route.get("provider_id") or route.get("provider") or ""),
                probe_id="",
                attempt_id="",
                classification=classification,
                evidence_at=evidence_at,
                reset_at=reset_at,
            )
        )
    return FreeExhaustionCertificate(job_id=job_id, kind=kind, entries=entries, created_at=utc_now_iso())
