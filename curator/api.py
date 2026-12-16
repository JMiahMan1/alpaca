"""The in-process curator API.

Phase 1 runs the same package on the host, so the API is a library facade: the
CLI is an API client, never a second database writer. Discovery, probing,
policy selection, and job supervision are composed here; a later phase binds the
same methods to the HTTP service on 127.0.0.1:11436.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .catalog import Catalog, RefreshReport
from .events import event_line
from .harness import HarnessClient, OpenCodeClient
from .policy import (
    Constraints,
    FreeExhaustionCertificate,
    Selection,
    active_approvals,
    select,
)
from .probes import ProbeRunner, RouteProbeState
from .router import Router
from .scheduler import LaneScheduler, LeaseManager
from .sessions import cleanup_sweep, record_sweep
from .store import Store, utc_now_iso
from .supervisor import Supervisor, SupervisorConfig

API_VERSION = 1
DEFAULT_KIND = "backend_agentic"
DEFAULT_LANE = 3
DEFAULT_PRIORITY = 3

# States that have not finished yet, and the events that mark the end of one.
# NEEDS_HUMAN rides alongside DONE, FAILED and CANCELLED for forward
# compatibility; the supervisor does not emit it yet.
ACTIVE_JOB_STATES = frozenset({"requested", "queued", "running", "cancelling"})
TERMINAL_EVENT_TYPES = ("DONE", "FAILED", "CANCELLED", "NEEDS_HUMAN")
TITLE_MAX_CHARS = 120


def _parse_iso(value: str) -> datetime:
    """Parse an ISO timestamp; a naive value is read as UTC."""
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        return stamp.replace(tzinfo=UTC)
    return stamp


def _brief_title(brief_path: str) -> str | None:
    """First '# ' heading of the brief file, cut to 120 characters.

    ``None`` when the file cannot be read or carries no top heading.
    """
    try:
        with open(brief_path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("# "):
                    return line[2:].strip()[:TITLE_MAX_CHARS]
    except OSError:
        return None
    return None


@dataclass
class RunRequest:
    """Everything a run needs: brief, worktree, and caller constraints."""

    brief_path: str
    worktree: str
    kind: str = DEFAULT_KIND
    lane: int = DEFAULT_LANE
    priority: int = DEFAULT_PRIORITY
    privacy: str = "private"
    model: str | None = None  # a preferred free model, never a paid first model
    free_only: bool = True
    max_cost_microusd: int = 0
    min_context: int | None = None
    needs_vision: bool = False
    small_fix: bool = False
    requested_by: str = "cli"
    owner_scope: str = ""
    routes: Sequence[dict[str, Any]] | None = None  # pre-discovered, for tests
    probe_states: dict[str, RouteProbeState] | None = None
    approvals: Sequence[dict[str, Any]] | None = None
    failed_free_attempts: int = 0

    def constraints(self) -> Constraints:
        return Constraints(
            kind=self.kind,
            free_only=self.free_only,
            max_cost_microusd=self.max_cost_microusd,
            privacy=self.privacy,
            min_context=self.min_context,
            needs_vision=self.needs_vision,
            requested_native_id=self.model,
            small_fix=self.small_fix,
            owner_scope=self.owner_scope,
        )


@dataclass
class RunOutcome:
    job_id: str
    status: str
    selection: Selection | None = None
    result: dict[str, Any] = field(default_factory=dict)
    report_path: str = ""


def default_harness() -> HarnessClient:
    return OpenCodeClient()


def default_probe_executor(harness: HarnessClient) -> Callable[[str, str, float, str], Any]:
    """Probe executor that runs one-line probes through a harness client."""
    from .probes import harness_executor

    return harness_executor(harness, os.getcwd())


def job_artifact_dir(job_id: str, root: str = "data/curator/jobs") -> Path:
    """Brief-adjacent artifact directory: the worker report lives here."""
    path = Path(root) / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_harness_launcher(
    harness: HarnessClient,
    *,
    worktree: str,
    log_dir: str,
) -> Callable[..., Any]:
    """Launch one harness run for an attempt, logging to the artifact dir."""

    def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        log_path = str(Path(log_dir) / f"{state.attempt_id}.log")
        state.log_path = log_path
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        carried = str(getattr(state, "continue_session_id", "") or "")
        # A throttled route's session continues on this model, so the work
        # already done in it is kept; otherwise a new session starts.
        handle = harness.run(entry.native_id, prompt, cwd=worktree, log_path=log_path, session_id=carried or None)
        state.session_id = carried
        return handle

    return launcher


class CuratorAPI:
    """One facade over discovery, probing, policy, and supervision."""

    def __init__(
        self,
        store: Store | None = None,
        *,
        harness: HarnessClient | None = None,
        launcher: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.time,
        probe_executor: Callable[[str, str, float, str], Any] | None = None,
        supervisor_config: SupervisorConfig | None = None,
        printer: Callable[[str], None] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store or Store()
        self.clock = clock
        self.harness = harness
        self.launcher = launcher
        self.probe_executor = probe_executor
        self.catalog = Catalog(self.store, clock=clock)
        self.probes = ProbeRunner(self.store, executor=probe_executor, clock=clock)
        self.leases = LeaseManager(self.store, clock=clock)
        # The quiesce callback reaches the supervisor, which owns the sessions;
        # it is resolved at call time because the supervisor is built below.
        self.router = Router(clock=clock, leases=self.leases, interrupt=self._quiesce_entry)
        self.scheduler = LaneScheduler()
        self.supervisor = Supervisor(
            self.store,
            harness or default_harness(),
            launcher or self._raise_no_launcher,
            router=self.router,
            leases=self.leases,
            clock=clock,
            config=supervisor_config,
            printer=printer,
            on_event=on_event,
            probe_runner=self.probes,
        )

    def _quiesce_entry(self, entry: Any) -> None:
        """Router quiesce: interrupt the session a same-route retry left behind."""
        self.supervisor.interrupt_last_session(entry)

    # ------------------------------------------------------------------ read
    def catalog_snapshot(self) -> list[dict[str, Any]]:
        return self.catalog.routes()

    def refresh_catalog(self, *, engines: Sequence[tuple[str, str]] | None = None) -> RefreshReport:
        """Discovery union: OpenCode, online_providers, and local engines."""
        kwargs: dict[str, Any] = {"opencode_client": self.harness}
        if engines is not None:
            kwargs["engines"] = engines
        if os.environ.get("CURATOR_NO_ONLINE"):
            # A hermetic refresh: no hosted discovery, local routes only.
            kwargs["online_provider_factory"] = lambda: []
        return self.catalog.refresh(**kwargs)

    def health(self) -> list[dict[str, Any]]:
        """Sanitized route health: state, evidence age, and reset time."""
        routes = self.catalog.routes()
        rows = []
        for route in routes:
            state = self.probes.state_for(str(route["id"]))
            rows.append(
                {
                    "route_id": route["id"],
                    "native_id": route["native_id"],
                    "provider": route["provider_id"],
                    "free": bool(route["free"]),
                    "privacy_class": route["privacy_class"],
                    "text_state": state.text_state,
                    "tool_state": state.tool_state,
                    "chat_eligible": self.probes.chat_eligible(str(route["id"])),
                    "job_eligible": self.probes.job_eligible(str(route["id"])),
                    "reset_at": state.text_reset_at,
                }
            )
        return rows

    def probe_route(self, route_id: str, tier: str = "text") -> dict[str, Any]:
        """A manual probe names its tier, so text cannot admit agent work."""
        route = self.store.fetchone("SELECT * FROM routes WHERE id=?", (route_id,))
        if route is None:
            raise KeyError(route_id)
        if tier == "text":
            outcome = self.probes.probe_text(route)
        elif tier == "tool_call":
            outcome = self.probes.probe_tool_call(route)
        else:
            raise ValueError(f"unknown probe tier: {tier}")
        return {"route_id": route_id, "tier": tier, "state": outcome.state, "error": outcome.sanitized_error}

    def jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._enrich_jobs(
            self.store.fetchall("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
        )

    def job(self, job_id: str) -> dict[str, Any] | None:
        row = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if row is None:
            return None
        return self._enrich_jobs([row])[0]

    def job_events(self, job_id: str, after_sequence: int = 0) -> list[dict[str, Any]]:
        return self.store.events(job_id, after_sequence)

    def _enrich_jobs(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Add per-job summaries with a few set-based queries, not per-field loops.

        Every existing column is kept; ``model``, ``attempts``, ``started_at``,
        ``ended_at``, ``run_seconds``, ``fixups``, ``commits``, ``last_commit``,
        ``title`` and ``review`` are added.
        """
        if not rows:
            return []
        job_ids = [row["id"] for row in rows]
        marks = ", ".join("?" for _ in job_ids)

        attempts = self.store.fetchall(
            "SELECT job_id, route_id, attempt_number, started_at, ended_at"
            f" FROM attempts WHERE job_id IN ({marks})",
            job_ids,
        )
        attempts_by_job: dict[str, list[dict[str, Any]]] = {}
        for attempt in attempts:
            attempts_by_job.setdefault(attempt["job_id"], []).append(attempt)

        route_ids = sorted({attempt["route_id"] for attempt in attempts if attempt["route_id"]})
        models: dict[str, str] = {}
        if route_ids:
            route_marks = ", ".join("?" for _ in route_ids)
            models = {
                route["id"]: route["native_id"]
                for route in self.store.fetchall(
                    f"SELECT id, native_id FROM routes WHERE id IN ({route_marks})", route_ids
                )
            }

        # Only the event types summarised here: a job's HEARTBEAT and SELECTION
        # events run to thousands, and the page asks for up to 500 jobs.
        wanted = ("VERIFY_FIXUP", "COMMIT", *TERMINAL_EVENT_TYPES)
        type_marks = ", ".join("?" for _ in wanted)
        events = self.store.fetchall(
            "SELECT job_id, type, payload_json, created_at"
            f" FROM job_events WHERE job_id IN ({marks}) AND type IN ({type_marks})"
            " ORDER BY job_id, sequence",
            [*job_ids, *wanted],
        )
        events_by_job: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            events_by_job.setdefault(event["job_id"], []).append(event)

        reviews = self.store.fetchall(
            "SELECT job_id, round, decision, ci_evidence_json, created_at"
            f" FROM reviews WHERE job_id IN ({marks}) ORDER BY job_id, round",
            job_ids,
        )
        latest_reviews = {review["job_id"]: review for review in reviews}

        titles: dict[str, str | None] = {}

        for row in rows:
            job_id = row["id"]
            job_attempts = attempts_by_job.get(job_id, [])
            latest = max(
                job_attempts,
                key=lambda attempt: (attempt["attempt_number"], attempt["started_at"]),
                default=None,
            )
            started_at = min((attempt["started_at"] for attempt in job_attempts), default=None)

            state = row.get("state")
            ended_at = None
            if state not in ACTIVE_JOB_STATES:
                terminal = [
                    event
                    for event in events_by_job.get(job_id, [])
                    if event["type"] in TERMINAL_EVENT_TYPES
                ]
                if terminal:
                    ended_at = terminal[-1]["created_at"]
                elif latest is not None:
                    ended_at = latest["ended_at"]

            run_seconds = None
            if started_at is not None:
                start = _parse_iso(started_at)
                if ended_at is not None:
                    run_seconds = int((_parse_iso(ended_at) - start).total_seconds())
                elif state in ("running", "cancelling"):
                    # The injected clock, not the wall clock: a frozen test
                    # clock must report the run time the caller sees.
                    run_seconds = int((datetime.fromtimestamp(self.clock(), tz=UTC) - start).total_seconds())

            fixups: list[str] = []
            commits = 0
            last_commit = None
            for event in events_by_job.get(job_id, []):
                payload = json.loads(event["payload_json"] or "{}")
                if event["type"] == "VERIFY_FIXUP":
                    fixups.extend(payload.get("reasons") or [])
                elif event["type"] == "COMMIT":
                    commits += 1
                    last_commit = payload.get("subject")

            brief_path = row.get("brief_path")
            if brief_path and brief_path not in titles:
                titles[brief_path] = _brief_title(brief_path)

            review_row = latest_reviews.get(job_id)
            review = None
            if review_row is not None:
                evidence = json.loads(review_row["ci_evidence_json"] or "{}")
                review = {
                    "decision": review_row["decision"],
                    "note": evidence.get("note"),
                    "round": review_row["round"],
                    "created_at": review_row["created_at"],
                }

            row.update(
                {
                    "model": models.get(latest["route_id"]) if latest is not None else None,
                    "attempts": len(job_attempts),
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "run_seconds": run_seconds,
                    "fixups": fixups,
                    "commits": commits,
                    "last_commit": last_commit,
                    "title": titles.get(brief_path) if brief_path else None,
                    "review": review,
                }
            )
        return rows

    def record_review(self, job_id: str, decision: str, note: str) -> dict[str, Any]:
        """Persist a human review verdict as a reviews row plus a REVIEWED event."""
        if self.store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
            raise KeyError(job_id)
        row = self.store.fetchone(
            "SELECT COALESCE(MAX(round), 0) AS top_round FROM reviews WHERE job_id=?", (job_id,)
        )
        round_number = int(row["top_round"]) + 1
        self.store.execute(
            "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (job_id, round_number, decision, json.dumps({"note": note}), utc_now_iso()),
        )
        self.store.append_event(
            job_id, "REVIEWED", {"decision": decision, "note": note, "round": round_number}
        )
        return {"job_id": job_id, "round": round_number, "decision": decision}

    # ---------------------------------------------------------------- curate
    def curate(
        self,
        constraints: Constraints,
        *,
        routes: Sequence[dict[str, Any]] | None = None,
        probe_states: dict[str, RouteProbeState] | None = None,
        scores: dict[str, Any] | None = None,
        certificate: FreeExhaustionCertificate | None = None,
        failed_free_attempts: int = 0,
        approvals: Sequence[dict[str, Any]] | None = None,
    ) -> Selection:
        """Rank eligible models without sending task text to a hosted classifier."""
        from .policy import bootstrap_scores

        rows = list(routes) if routes is not None else self.catalog.routes()
        states = probe_states if probe_states is not None else self._probe_states(rows)
        if scores is None:
            scores = bootstrap_scores(self.store, rows)
        free_rows = [row for row in rows if row.get("free")]
        return select(
            self.store,
            constraints,
            rows,
            states,
            scores,
            purpose="agent_job",
            certificate=certificate,
            failed_free_attempts=failed_free_attempts,
            approvals=approvals if approvals is not None else active_approvals(self.store, "pending"),
            free_routes_for_certificate=free_rows,
        )

    def _probe_states(self, routes: Sequence[dict[str, Any]]) -> dict[str, RouteProbeState]:
        return {str(route["id"]): self.probes.state_for(str(route["id"])) for route in routes}

    # ------------------------------------------------------------------- run
    def run_job(self, request: RunRequest, job_id: str | None = None) -> RunOutcome:
        """Create the job (unless one is given), select routes under policy, and supervise the run."""
        supervisor = self.supervisor
        if job_id is None:
            job_id = supervisor.create_job(
                worktree=request.worktree,
                brief_path=request.brief_path,
                kind=request.kind,
                lane=request.lane,
                priority=request.priority,
                privacy=request.privacy,
                requested_by=request.requested_by,
                requested_model=request.model,
                min_context=request.min_context,
                needs_vision=request.needs_vision,
                small_fix=request.small_fix,
                owner_scope=request.owner_scope,
            )
        artifact = job_artifact_dir(job_id)
        report_path = artifact / "report.json"
        constraints = request.constraints()
        routes = list(request.routes) if request.routes is not None else self.catalog.routes()
        probe_states = request.probe_states if request.probe_states is not None else self._probe_states(routes)
        from .policy import bootstrap_scores

        scores = bootstrap_scores(self.store, routes)
        free_rows = [row for row in routes if row.get("free")]
        selection = select(
            self.store,
            constraints,
            routes,
            probe_states,
            scores,
            purpose="agent_job",
            failed_free_attempts=request.failed_free_attempts,
            approvals=request.approvals,
            free_routes_for_certificate=free_rows,
        )
        supervisor.emit(
            job_id,
            "SELECTION",
            {
                "selection_id": selection.selection_id,
                "ranked": [candidate.route.get("native_id") for candidate in selection.ranked],
                "excluded": [item.as_dict() for item in selection.excluded],
                "paid_disposition": selection.paid_disposition,
                "reasons": selection.reasons,
            },
        )
        if not selection.ranked:
            supervisor.emit(
                job_id,
                "FAILED",
                {"job_id": job_id, "reason": "no_eligible_model", "reasons": selection.reasons},
            )
            self.store.execute(
                "UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (utc_now_iso(), job_id)
            )
            return RunOutcome(job_id, "failed", selection, {"reason": "no_eligible_model"}, str(report_path))
        result = supervisor.run(job_id, selection)
        self._post_run_sweep(job_id)
        return RunOutcome(job_id, str(result.get("status")), selection, result, str(report_path))

    def _post_run_sweep(self, job_id: str) -> None:
        """The session cleanup sweep runs after every job (section 9.1)."""
        job = self.job(job_id)
        if job is None or self.harness is None:
            return
        try:
            result = cleanup_sweep(self.harness, job_dirs=[job["worktree"]], now=self.clock())
            record_sweep(self.store, result, job_id=job_id)
        except Exception:
            # Housekeeping must never cost a job event.
            pass

    @staticmethod
    def _raise_no_launcher(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("no harness launcher configured for this run")

    # ----------------------------------------------------------------- watch
    def watch(
        self,
        job_id: str,
        *,
        poll_s: float = 5.0,
        heartbeat_s: float = 60.0,
        on_line: Callable[[str], None] | None = None,
        stop: Callable[[], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Iterator[dict[str, Any]]:
        """Replay and then follow a job's persisted events with a heartbeat."""
        if self.store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
            # A watch on a job that does not exist would otherwise poll an
            # empty event list forever.
            raise KeyError(job_id)
        seen = 0
        last_beat = self.clock()
        # Every terminal event ends the watch, not just the two the supervisor
        # emits today: a cancelled job must not leave a watcher polling.
        terminal = set(TERMINAL_EVENT_TYPES)
        while True:
            events = self.store.events(job_id, seen)
            for event in events:
                seen = event["sequence"]
                line = event_line(
                    event["type"],
                    {
                        "job_id": job_id,
                        "sequence": event["sequence"],
                        "payload": event["payload"],
                        "created_at": event["created_at"],
                    },
                )
                if on_line is not None:
                    on_line(line)
                yield event
                if event["type"] in terminal:
                    return
            if stop is not None and stop():
                return
            now = self.clock()
            if (now - last_beat) >= heartbeat_s:
                last_beat = now
                line = event_line("HEARTBEAT", {"job_id": job_id, "at": utc_now_iso()})
                if on_line is not None:
                    on_line(line)
            sleep(poll_s)

    # ---------------------------------------------------------------- admin
    def retention_sweep(self) -> dict[str, int]:
        return self.store.retention_sweep()

    def known_kinds(self) -> list[str]:
        from .scoring import KINDS

        return list(KINDS)
