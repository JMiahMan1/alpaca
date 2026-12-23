"""The curator as an Alpaca service: ``python -m curator serve``.

A small HTTP layer over :class:`curator.api.CuratorAPI`. It reads the same
SQLite store the CLI writes, so the dashboard and other Alpaca services see
route health, the catalog, curated selections, and jobs without shelling out.

The service is published on the host loopback only (``127.0.0.1:11436`` in
docker-compose.yml) and reached by name on the compose network. When
``CURATOR_TOKEN`` is set every endpoint except ``/health`` requires
``Authorization: Bearer <token>``.

Endpoints::

    GET  /health                      liveness, version, store path, review backlog
    GET  /api/routes                  persisted catalog
    GET  /api/route-health            sanitized probe state per route
    GET  /api/provider-status         per-provider route/probe health and accounts
    POST /api/catalog/refresh         rediscover OpenCode, online and local routes
    POST /api/curate                  ranked selection for a set of constraints
    POST /api/routes/{route_id}/probe probe one route now (?tier text|tool_call|both)
    POST /api/probes/run              probe a bounded batch of routes now
    GET  /api/track-record            each model's record on our own jobs
    POST /api/jobs                    run a brief on free models (202, background)
    GET  /api/jobs                    jobs, newest first, ?limit=<1..500>
    GET  /api/jobs/overview           bounded monitoring view, ?active_only=&state=&limit=&log_lines=
    GET  /api/jobs/{job_id}           one job
    GET  /api/jobs/{job_id}/status    compact job view with report content and log tail
    GET  /api/jobs/{job_id}/events    persisted events, ?after=&limit=&hide_heartbeats=
    POST /api/jobs/{job_id}/review   record a review verdict (round, decision)
    POST /api/reminders               schedule a session reminder (201, or 200
                                      when the idempotency_key already exists)
    GET  /api/reminders               reminders, newest first, with filters
    GET  /api/reminders/{id}          one reminder
    DELETE /api/reminders/{id}        cancel a pending/queued reminder (409 once
                                      delivering or delivered)
    POST /api/jobs/{job_id}/reminders reminder targeted at one job
    POST /api/subscriptions           subscribe a session to job events
    GET  /api/subscriptions           subscriptions, newest first, with filters
    GET  /api/subscriptions/{id}      one subscription
    PATCH /api/subscriptions/{id}     pause or resume a subscription
    DELETE /api/subscriptions/{id}    cancel a subscription
    GET  /api/chat/sessions                    chat-capable sessions (jobs + subscriptions)
    GET  /api/chat/sessions/{session_id}/messages  redacted turn history (?limit=&harness=)
    POST /api/chat/sessions/{session_id}/messages  send a chat message (durable reminder)
    GET  /api/chat/sessions/{session_id}/events    job events for a bound session

Curating never spends money and never launches a harness: it only ranks.

``POST /api/jobs`` does launch one: OpenCode runs the brief with ``--auto``
inside the worktree, on free models only, rotating to another provider when
one throttles (the same supervised run as ``python -m curator run``). It is
off until ``CURATOR_WORKTREE_ROOTS`` names the directories a job may work in
(``os.pathsep``-separated), and a job's worktree must be inside one of them.
Jobs run in parallel when their capacity gates allow: one job per worktree,
local (GPU) jobs one at a time, and online jobs bounded by their provider
account's capacity. A job waits in state ``queued`` until its gates open;
follow one with ``GET /api/jobs/{job_id}/events``.
"""

from __future__ import annotations

import heapq
import hmac
import itertools
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__, self_recovery
from .api import (
    HARNESS_NAMES,
    LOG_TAIL_DEFAULT,
    OVERVIEW_DEFAULT_LIMIT,
    PROBE_TIERS,
    TITLE_MAX_CHARS,
    CuratorAPI,
    LocalProbeBusy,
    RunRequest,
    default_probe_executor,
    job_artifact_dir,
    make_harness_launcher,
)
from .catalog import LOCAL_OPENCODE_PROVIDER, LOCAL_PRIVACY_CLASS, _strip_local_prefix
from .chat import (
    CHAT_MAX_DESCRIPTION_CHARS,
    CHAT_MAX_IDEMPOTENCY_KEY_CHARS,
    CHAT_MAX_MESSAGE_CHARS,
    CHAT_MESSAGES_LIMIT_DEFAULT,
    CHAT_MESSAGES_LIMIT_MAX,
    ChatError,
    ChatRateLimiter,
    list_chat_sessions,
    resolve_chat_target,
    sanitize_messages,
)
from .harness import OpenCodeClient
from .notifier import KNOWN_EVENT_NAMES, build_notifier
from .pi_client import PiClient
from .policy import NOT_A_CHAT_MODEL, Constraints, is_denied, route_vision_caveat
from .reviewer import MAX_AI_FIXUP_ROUNDS, select_reviewer_route
from .scheduler import DISPATCH_RESCAN_S, JobDispatcher
from .scoring import TRACK_WINDOW_DAYS, job_track_record, strength_rank, track_reference
from .store import (
    MAX_REMINDER_METADATA_BYTES,
    MAX_REMINDER_TEXT_CHARS,
    MAX_REPEAT_S,
    MIN_REPEAT_S,
    REMINDER_DELIVERIES,
    REMINDER_HARNESSES,
    SUBSCRIPTION_DELIVERIES,
    Store,
    epoch_to_iso,
    iso_to_epoch,
    utc_now_iso,
)
from .supervisor import TERMINAL_STATES
from .task_files import (
    ITEM_STATUSES,
    register_task_file,
    set_task_file_item,
    summarize_task_file,
    tick_all_task_files,
    tick_task_file,
)


def env_disabled(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() in {"0", "false", "no", "off"}


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11436

# Constraint fields a caller may set. task_text stays in memory only and is
# never written to a selection, so it is accepted like the others.
CONSTRAINT_FIELDS = {field.name for field in fields(Constraints)}

log = logging.getLogger("curator.server")

# What a caller may set on a submitted job. Paid models are never reachable
# over HTTP: free_only, allow_paid and max_cost_microusd are refused, so a
# paid run stays a deliberate `python -m curator run --allow-paid`.
JOB_FIELDS = {
    "brief", "brief_path", "worktree", "kind", "lane", "priority", "privacy", "model",
    "min_context", "needs_vision", "small_fix", "owner_scope", "requested_by", "harness",
    "title",
}
PAID_FIELDS = {"free_only", "allow_paid", "max_cost_microusd"}
PRIVACY_VALUES = ("private", "dev")
MAX_BRIEF_CHARS = 200_000
JOB_ID_TITLE_RE = re.compile(r"^job_[0-9a-f]+$", re.IGNORECASE)


class JobQueue:
    """Single-worker priority queue for curator jobs.

    Jobs run one at a time. Each submission is ordered by ``(lane, priority,
    seq)`` - lower lane and lower priority run first, with submission order
    breaking ties.

    The HTTP service now uses :class:`curator.scheduler.JobDispatcher`, which
    runs jobs in parallel within capacity gates; this deterministic
    single-worker queue remains for the ordering tests and as the simplest
    possible executor.
    """

    def __init__(self, *, thread_name_prefix: str = "curator-job") -> None:
        self._heap: list[tuple[int, int, int, Callable[[], None]]] = []
        self._seq = itertools.count()
        self._condition = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f"{thread_name_prefix}-worker", daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], None], *, lane: int = 0, priority: int = 0) -> None:
        """Enqueue ``fn`` to run on the single worker thread, oldest first within a (lane, priority)."""
        with self._condition:
            if self._closed:
                raise RuntimeError("curator job queue is closed")
            heapq.heappush(self._heap, (int(lane), int(priority), next(self._seq), fn))
            self._condition.notify()

    def shutdown(self, wait: bool = False, cancel_futures: bool = True) -> None:
        """Stop the worker thread.

        ``cancel_futures`` is accepted for drop-in compatibility with
        ``ThreadPoolExecutor.shutdown``: enqueued, not-yet-started jobs still
        run to completion because a job owns the GPU for its whole run.
        """
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if wait:
            self._thread.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._heap and not self._closed:
                    self._condition.wait()
                if self._closed and not self._heap:
                    return
                _lane, _priority, _seq, fn = heapq.heappop(self._heap)
            try:
                fn()
            except Exception:  # a crashed run must still end as failed, never stay queued
                log.exception("curator job crashed")


JobRunner = Callable[[CuratorAPI, RunRequest, str], Any]

# Body of POST /api/jobs/{job_id}/review. Pydantic refuses other decisions and
# notes longer than 500 characters with a 422.
class ReviewRequest(BaseModel):
    decision: Literal["accepted", "accepted_with_fixes", "rejected"]
    note: str = Field(default="", max_length=500)


class AIReviewRequest(BaseModel):
    auto_fixup: bool = True


# ---------------------------------------------------------- maintenance
# Maintenance mode: drain, status, cancel. State lives in the database so
# a restart does not lose it. The auth rules match the other write endpoints.

class MaintenanceDrainRequest(BaseModel):
    minutes: int = Field(ge=1, le=1440, default=10)
    reason: str = Field(default="maintenance drain", max_length=200)


def worktree_roots() -> list[Path]:
    """Directories a submitted job may work in (CURATOR_WORKTREE_ROOTS)."""
    raw = os.environ.get("CURATOR_WORKTREE_ROOTS", "")
    return [Path(part).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip()]


def _inside(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def _int_field(body: dict[str, Any], name: str, default: int | None, low: int, high: int) -> int | None:
    value = body.get(name, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise HTTPException(status_code=422, detail=f"{name} must be an integer from {low} to {high}")
    return value


def run_request_from(body: dict[str, Any], kinds: list[str], brief_dir: Path) -> RunRequest:
    """Validate a job submission; an inline brief is written under brief_dir.

    Everything is validated before any file is written: a rejected submission
    must not leave an orphan brief behind.
    """
    paid = sorted(set(body) & PAID_FIELDS)
    if paid:
        raise HTTPException(status_code=422, detail=f"paid runs are CLI-only; remove: {', '.join(paid)}")
    unknown = sorted(set(body) - JOB_FIELDS)
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown job fields: {', '.join(unknown)}")
    roots = worktree_roots()
    if not roots:
        raise HTTPException(status_code=403, detail="job submission is off: set CURATOR_WORKTREE_ROOTS")
    worktree_raw = body.get("worktree")
    if not isinstance(worktree_raw, str) or not worktree_raw.strip():
        raise HTTPException(status_code=422, detail="worktree is required")
    worktree = Path(worktree_raw).expanduser().resolve()
    if not worktree.is_dir():
        raise HTTPException(status_code=422, detail="worktree is not a directory the curator can see")
    if not _inside(worktree, roots):
        raise HTTPException(status_code=403, detail="worktree is outside CURATOR_WORKTREE_ROOTS")

    kind = body.get("kind", "backend_agentic")
    if kind not in kinds:
        raise HTTPException(status_code=422, detail=f"kind must be one of: {', '.join(kinds)}")
    privacy = body.get("privacy", "private")
    if privacy not in PRIVACY_VALUES:
        raise HTTPException(status_code=422, detail="privacy must be private (local models) or dev")
    model = body.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise HTTPException(status_code=422, detail="model must be a model id")
    for flag in ("needs_vision", "small_fix"):
        if not isinstance(body.get(flag, False), bool):
            raise HTTPException(status_code=422, detail=f"{flag} must be true or false")
    lane = _int_field(body, "lane", 3, 0, 9) or 0
    priority = _int_field(body, "priority", 3, 0, 9) or 0
    min_context = _int_field(body, "min_context", None, 1, 10_000_000)
    # Exactly the CLI's choices: no case folding, no aliases. An unknown name
    # is a 422 before anything durable is written.
    harness = body.get("harness", "opencode")
    if not isinstance(harness, str) or harness not in HARNESS_NAMES:
        raise HTTPException(
            status_code=422, detail=f"harness must be one of: {', '.join(HARNESS_NAMES)}"
        )

    raw_title = body.get("title")
    if raw_title is not None and not isinstance(raw_title, str):
        raise HTTPException(status_code=422, detail="title must be a string")
    # Collapse every run of whitespace (newlines and tabs included) so a
    # multiline title cannot split the written "# {title}" line or store raw
    # newlines in jobs.title.
    explicit_title = " ".join(raw_title.split())[:TITLE_MAX_CHARS] if isinstance(raw_title, str) else ""

    brief, brief_path = body.get("brief"), body.get("brief_path")
    if (brief is None) == (brief_path is None):
        raise HTTPException(status_code=422, detail="give exactly one of brief (text) or brief_path")
    if brief is not None:
        if not isinstance(brief, str) or not brief.strip() or len(brief) > MAX_BRIEF_CHARS:
            raise HTTPException(status_code=422, detail=f"brief must be text of 1 to {MAX_BRIEF_CHARS} characters")
        heading_title = ""
        for line in brief.splitlines():
            if line.startswith("# "):
                heading_title = line[2:].strip()[:TITLE_MAX_CHARS]
                break
        effective_title = explicit_title or heading_title
        if not effective_title or len(effective_title.replace(" ", "").replace("\t", "")) < 3 or JOB_ID_TITLE_RE.fullmatch(effective_title.strip()):
            raise HTTPException(
                status_code=422,
                detail='job title is required: provide "title" or start the brief with a "# Heading" (at least 3 non-whitespace chars, not a raw job_<hex> id)',
            )
        brief_text = brief
        if explicit_title and not brief.lstrip().startswith("# "):
            brief_text = f"# {explicit_title}\n\n{brief}"
        brief_dir.mkdir(parents=True, exist_ok=True)
        # Absolute: OpenCode runs in the worktree, so a relative path would
        # point the agent at a file that is not there.
        path = (brief_dir / f"{uuid.uuid4().hex}.md").resolve()
        path.write_text(brief_text, encoding="utf-8")
        stored_title = effective_title
    else:
        if not isinstance(brief_path, str) or not brief_path.strip():
            raise HTTPException(status_code=422, detail="brief_path must be a path")
        path = Path(brief_path).expanduser()
        path = (path if path.is_absolute() else worktree / path).resolve()
        if not _inside(path, [worktree, *roots]) or not path.is_file():
            raise HTTPException(status_code=422, detail="brief_path must be a file inside the worktree")
        heading_title = ""
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("# "):
                        heading_title = line[2:].strip()[:TITLE_MAX_CHARS]
                        break
        except OSError:
            heading_title = ""
        effective_title = explicit_title or heading_title
        if not effective_title or len(effective_title.replace(" ", "").replace("\t", "")) < 3 or JOB_ID_TITLE_RE.fullmatch(effective_title.strip()):
            raise HTTPException(
                status_code=422,
                detail='job title is required: provide "title" or start the brief with a "# Heading" (at least 3 non-whitespace chars, not a raw job_<hex> id)',
            )
        stored_title = explicit_title or None

    return RunRequest(
        brief_path=str(path),
        worktree=str(worktree),
        kind=kind,
        lane=lane,
        priority=priority,
        privacy=privacy,
        model=model,
        free_only=True,
        max_cost_microusd=0,
        min_context=min_context,
        needs_vision=bool(body.get("needs_vision", False)),
        small_fix=bool(body.get("small_fix", False)),
        owner_scope=str(body.get("owner_scope") or ""),
        requested_by=str(body.get("requested_by") or "http")[:64],
        harness=harness,
        title=stored_title,
    )


def harness_job_runner(curator: CuratorAPI, request: RunRequest, job_id: str) -> Any:
    """Run one submitted job the way ``python -m curator run`` does.

    The launcher binds this job's worktree log path. Parallel jobs run
    beside each other, so each job installs its own launcher on the
    supervisor instead of replacing a shared one mid-run.
    """
    log_dir = str(job_artifact_dir(job_id) / "attempts")
    harness = curator.harness_for(request.harness)
    if harness is None:
        raise RuntimeError(f"unknown harness {request.harness!r}: not registered with the curator")
    launcher = make_harness_launcher(harness, worktree=request.worktree, log_dir=log_dir)
    curator.supervisor.set_job_launcher(job_id, launcher)
    try:
        return curator.run_job(request, job_id=job_id)
    finally:
        curator.supervisor.clear_job_launcher(job_id)


def classify_job(curator: CuratorAPI, request: RunRequest) -> tuple[bool, str]:
    """Decide whether a submitted job runs on the local GPU, and its preferred group.

    The returned group is the job's FIRST preference (the requested model's
    group when one was set), not a hard pin: :func:`eligible_groups` lists
    every group the job may run on, and the dispatcher starts the job as soon
    as ANY of them has capacity. Local (GPU) jobs still run one at a time.
    ``model`` is the route's native_id; with no model, policy's privacy rule
    decides ('private' means local-only routes, 'dev' allows any free route).
    """
    model = (request.model or "").strip()
    if model:
        if model.startswith(LOCAL_OPENCODE_PROVIDER + "/"):
            return True, "local:single-gpu"
        row = curator.store.fetchone(
            "SELECT provider_id, concurrency_group, privacy_class FROM routes"
            " WHERE native_id=? AND tombstoned=0 ORDER BY enabled DESC, provider_id",
            (model,),
        )
        if row is not None:
            group = str(row["concurrency_group"] or "")
            if str(row["privacy_class"] or "") == LOCAL_PRIVACY_CLASS:
                return True, group or "local:single-gpu"
            if not group:
                provider = str(row["provider_id"] or "")
                group = f"account:{provider}" if provider else ""
            return False, group
        # Unknown model: policy selection fails the job anyway; treat it as
        # online with no queue gate rather than guessing a capacity.
        return False, ""
    if request.privacy == "private":
        return True, "local:single-gpu"
    return False, ""


def eligible_groups(curator: CuratorAPI, request: RunRequest) -> list[str]:
    """Every capacity group a submitted job may run on, preferred first.

    Capacity-aware dispatch: the dispatcher gates a job on this ordered list
    instead of pinning it to the single group of its requested model. The job
    may start as soon as ANY of these groups has a free lease slot, so a full
    requested group can never strand a job that another eligible route (local
    or hosted) could run.

    The list comes from the same policy selection the run itself applies
    (privacy, free-only, health, probe states, capability floor), with the
    requested model ranked first when it is eligible, so a group is never
    offered here that the run could not use there. An empty list means policy
    found no eligible route at all; the run then fails with no_eligible_model
    rather than waiting forever. Local groups are included: they are real
    capacity the job may use, and the local GPU cap is enforced through the
    same lease accounting.
    """
    try:
        selection = curator.curate(request.constraints())
    except Exception:
        # A precheck failure must never strand a submission: fall back to the
        # requested model's own group (the historical single-group gate).
        log.exception("eligible-group precheck failed; gating on the requested group only")
        _is_local, group = classify_job(curator, request)
        return [group] if group else []
    groups: list[str] = []
    for candidate in selection.ranked:
        route = candidate.route
        group = str(route.get("concurrency_group") or "")
        if not group:
            provider = str(route.get("provider_id") or "")
            group = f"account:{provider}" if provider else ""
        if group and group not in groups:
            groups.append(group)
    return groups


def _token() -> str:
    return os.environ.get("CURATOR_TOKEN", "").strip()


def require_token(request: Request) -> None:
    """Bearer check when a token is configured; open on a loopback-only bind."""
    expected = _token()
    if not expected:
        return
    header = request.headers.get("authorization", "")
    supplied = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="curator token required")


def constraints_from(body: dict[str, Any]) -> Constraints:
    """Build constraints from a request body, rejecting unknown keys."""
    unknown = sorted(set(body) - CONSTRAINT_FIELDS)
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown constraint fields: {', '.join(unknown)}")
    try:
        return Constraints(**body)
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def optional_json_body(request: Request) -> dict[str, Any]:
    """A JSON object body, or ``{}`` when the caller sent none.

    Probe endpoints take an optional body, so a missing or empty body is the
    default rather than an error; a body that is present but not a JSON object
    is a 422.
    """
    raw = await request.body()
    if not raw.strip():
        return {}
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="body must be a JSON object") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="body must be a JSON object")
    return body


# ---------------------------------------------------------- notification API
# Reminder and subscription fields a caller may set (docs/MODEL_CURATOR.md
# section 16). An unknown field is a 422, matching the job submission style.
REMINDER_FIELDS = {
    "harness", "session_id", "cwd", "job_id", "subscription_id", "text", "description",
    "metadata", "delivery", "resume", "due_at", "delay_s", "repeat_s", "repeat_until",
    "expires_at", "idempotency_key", "requested_by", "created_by",
}
SUBSCRIPTION_FIELDS = {
    "harness", "session_id", "cwd", "label", "job_id", "events", "delivery",
    "urgent_delivery", "resume", "digest_interval_s",
}
# delay_s is bounded to 30 days; a longer horizon belongs to repeat_s.
MAX_DELAY_S = 30 * 86400


def _str_field(body: dict[str, Any], name: str, *, required: bool = False, default: str = "") -> str:
    value = body.get(name, default)
    if value is None:
        value = default
    if not isinstance(value, str):
        raise HTTPException(status_code=422, detail=f"{name} must be a string")
    value = value.strip()
    if required and not value:
        raise HTTPException(status_code=422, detail=f"{name} is required")
    return value


def _bool_field(body: dict[str, Any], name: str, default: bool) -> bool:
    value = body.get(name, default)
    if not isinstance(value, bool):
        raise HTTPException(status_code=422, detail=f"{name} must be true or false")
    return value


def _iso_field(body: dict[str, Any], name: str) -> str | None:
    """An ISO-8601 timestamp, re-emitted in the store's canonical UTC form.

    Claim and ordering SQL compares timestamps as strings, so every persisted
    value must use the same ``+00:00`` microseconds form (a ``Z`` suffix or a
    different precision would sort wrongly).
    """
    value = body.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or iso_to_epoch(value.strip()) is None:
        raise HTTPException(status_code=422, detail=f"{name} must be an ISO-8601 UTC timestamp")
    return epoch_to_iso(iso_to_epoch(value.strip()) or 0.0)


def reminder_from_body(body: dict[str, Any]) -> dict[str, Any]:
    """Validate a reminder submission into ``create_reminder`` kwargs.

    ``due_at`` or ``delay_s`` picks the first occurrence; with neither, the
    reminder is due now. An ``idempotency_key`` is passed through so a retry
    returns the existing reminder instead of duplicating it.

    ``cwd`` is optional informational metadata: delivery is keyed by session
    id, and the OpenCode harness resolves a stable existing runtime directory
    at send time, so a stale or absent cwd never breaks creation or delivery.
    """
    unknown = sorted(set(body) - REMINDER_FIELDS)
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown reminder fields: {', '.join(unknown)}")
    harness = _str_field(body, "harness", required=True)
    if harness not in REMINDER_HARNESSES:
        raise HTTPException(
            status_code=422, detail=f"harness must be one of: {', '.join(REMINDER_HARNESSES)}"
        )
    session_id = _str_field(body, "session_id", required=True)
    text = _str_field(body, "text", required=True)
    if len(text) > MAX_REMINDER_TEXT_CHARS:
        raise HTTPException(
            status_code=422, detail=f"text is bounded to {MAX_REMINDER_TEXT_CHARS} characters"
        )
    metadata = body.get("metadata", {})
    if not isinstance(metadata, dict):
        raise HTTPException(status_code=422, detail="metadata must be a JSON object")
    meta_bytes = len(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    if meta_bytes > MAX_REMINDER_METADATA_BYTES:
        raise HTTPException(
            status_code=422,
            detail=f"metadata is bounded to {MAX_REMINDER_METADATA_BYTES} bytes",
        )
    delivery = _str_field(body, "delivery", default="queue") or "queue"
    if delivery not in REMINDER_DELIVERIES:
        raise HTTPException(
            status_code=422, detail=f"delivery must be one of: {', '.join(REMINDER_DELIVERIES)}"
        )
    resume = _bool_field(body, "resume", True)
    description = _str_field(body, "description", default="Curator reminder") or "Curator reminder"
    cwd = _str_field(body, "cwd") or None
    repeat_s = _int_field(body, "repeat_s", None, MIN_REPEAT_S, MAX_REPEAT_S)
    due_at = _iso_field(body, "due_at")
    delay_s = body.get("delay_s")
    if delay_s is not None and (
        isinstance(delay_s, bool) or not isinstance(delay_s, (int, float)) or not 0 <= delay_s <= MAX_DELAY_S
    ):
        raise HTTPException(
            status_code=422, detail=f"delay_s must be a number of seconds from 0 to {MAX_DELAY_S}"
        )
    if due_at is None:
        # Neither given: the reminder is due now; delay_s pushes it out.
        due_at = epoch_to_iso(time.time() + float(delay_s or 0.0))
    repeat_until = _iso_field(body, "repeat_until")
    if repeat_until is not None and iso_to_epoch(repeat_until) <= iso_to_epoch(due_at):
        raise HTTPException(status_code=422, detail="repeat_until must be after due_at")
    expires_at = _iso_field(body, "expires_at")
    idempotency_key = _str_field(body, "idempotency_key") or None
    job_id = _str_field(body, "job_id") or None
    subscription_id = _str_field(body, "subscription_id") or None
    created_by = _str_field(body, "created_by") or _str_field(body, "requested_by") or "http"
    return {
        "harness": harness,
        "session_id": session_id,
        "text": text,
        "due_at": due_at,
        "cwd": cwd,
        "job_id": job_id,
        "subscription_id": subscription_id,
        "description": description,
        "metadata": metadata,
        "delivery": delivery,
        "resume": resume,
        "repeat_s": repeat_s,
        "repeat_until": repeat_until,
        "idempotency_key": idempotency_key,
        "source": "api",
        "created_by": created_by,
        "expires_at": expires_at,
    }


def subscription_from_body(body: dict[str, Any]) -> dict[str, Any]:
    """Validate a subscription submission into ``create_subscription`` kwargs.

    ``events`` None (omitted) selects the default meaningful set the notifier
    applies; a provided list is validated against the known event names so a
    typo fails here instead of silently matching nothing.

    ``cwd`` is optional informational metadata: delivery is keyed by session
    id, and the OpenCode harness resolves a stable existing runtime directory
    at send time, so a stale or absent cwd never breaks creation or delivery.
    """
    unknown = sorted(set(body) - SUBSCRIPTION_FIELDS)
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown subscription fields: {', '.join(unknown)}")
    harness = _str_field(body, "harness", required=True)
    if harness not in REMINDER_HARNESSES:
        raise HTTPException(
            status_code=422, detail=f"harness must be one of: {', '.join(REMINDER_HARNESSES)}"
        )
    session_id = _str_field(body, "session_id", required=True)
    events = body.get("events")
    if events is not None:
        if not isinstance(events, list) or not events:
            raise HTTPException(status_code=422, detail="events must be a non-empty list of event names")
        invalid = sorted({str(e) for e in events if not isinstance(e, str) or e not in KNOWN_EVENT_NAMES})
        if invalid:
            raise HTTPException(status_code=422, detail=f"unknown event names: {', '.join(invalid)}")
    delivery = _str_field(body, "delivery", default="queue") or "queue"
    if delivery not in SUBSCRIPTION_DELIVERIES:
        raise HTTPException(
            status_code=422, detail=f"delivery must be one of: {', '.join(SUBSCRIPTION_DELIVERIES)}"
        )
    urgent_delivery = _str_field(body, "urgent_delivery", default="steer") or "steer"
    if urgent_delivery not in SUBSCRIPTION_DELIVERIES:
        raise HTTPException(
            status_code=422,
            detail=f"urgent_delivery must be one of: {', '.join(SUBSCRIPTION_DELIVERIES)}",
        )
    return {
        "harness": harness,
        "session_id": session_id,
        "cwd": _str_field(body, "cwd") or None,
        "label": _str_field(body, "label") or None,
        "job_id": _str_field(body, "job_id") or None,
        "events": list(events) if events is not None else None,
        "delivery": delivery,
        "urgent_delivery": urgent_delivery,
        "resume": _bool_field(body, "resume", True),
        "digest_interval_s": _int_field(body, "digest_interval_s", 600, 0, 7 * 86400),
    }


# One sweep probes at most this many routes (each is a short tool-call request
# on a free tier); the rest wait for the next sweep.
SWEEP_MAX_PROBES = 40
#: How often blocked accounts are looked at; probes.RECOVERY_CADENCE_* say which are due.
RECOVERY_POLL_S = 60


def reconcile_cancelling_jobs(curator: Any) -> list[str]:
    """Cancel jobs stuck in ``cancelling`` whose run is no longer alive.

    A run killed outside the server never sees its cancel, so its job would
    sit in ``cancelling`` forever. Each such job is finished here once no
    live attempt process and no live lease remain; a job whose worker is
    still alive is left for that worker to finish at its next poll. Returns
    the ids that became cancelled.
    """
    reconciled: list[str] = []
    rows = curator.store.fetchall("SELECT id FROM jobs WHERE state='cancelling'")
    for row in rows:
        job_id = str(row["id"])
        try:
            if curator.supervisor.reconcile_stale_cancelling(job_id) == "cancelled":
                reconciled.append(job_id)
        except Exception:  # one broken job must not stop the sweep
            log.exception("reconcile of cancelling job %s failed", job_id)
    if reconciled:
        log.info("reconciled %d stale cancelling jobs to cancelled: %s", len(reconciled), reconciled)
    return reconciled


def _dispatch_rescan_s() -> float:
    """Dispatcher gate re-evaluation cadence (seconds); 0 disables the tick.

    A malformed value falls back to the default rather than crashing the
    service at startup.
    """
    raw = os.environ.get("CURATOR_DISPATCH_RESCAN_S", "").strip()
    if not raw:
        return DISPATCH_RESCAN_S
    try:
        return max(0.0, float(raw))
    except ValueError:
        log.warning("CURATOR_DISPATCH_RESCAN_S=%r is not a number; using %s", raw, DISPATCH_RESCAN_S)
        return DISPATCH_RESCAN_S


def _max_active_jobs() -> int:
    """Optional global active-job cap; 0 (the compose default) leaves capacity gates in charge.

    Provider-account and local-GPU leases bound concurrency by resource, so
    remote-model work can spread across available providers instead of waiting
    behind an unrelated job-count cap. Operators can still set a positive
    ``CURATOR_MAX_ACTIVE_JOBS`` as an explicit safety backstop.
    """
    raw = os.environ.get("CURATOR_MAX_ACTIVE_JOBS", "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        log.warning("CURATOR_MAX_ACTIVE_JOBS=%r is not an integer; disabling the cap", raw)
        return 0


def startup_recovery() -> dict[str, Any]:
    """Recovery at startup: check database, missing/broken worktrees, stale leases, leftover processes.

    Repair only what is safe, list the rest in the UI and API.
    Never delete a worktree or a branch with unmerged or uncommitted work,
    and never kill a process Curator did not start.
    """
    from .store import Store
    store = Store()
    issues: list[dict[str, Any]] = []
    repaired: list[str] = []

    # 1. Check for missing or broken worktrees
    for job in store.fetchall("SELECT id, worktree, branch, state FROM jobs WHERE worktree IS NOT NULL AND worktree != ''"):
        job_id = str(job["id"])
        worktree = str(job["worktree"] or "")
        state = str(job["state"])
        if not worktree:
            continue
        wt_path = Path(worktree)
        if not wt_path.is_dir():
            issues.append({"type": "missing_worktree", "job_id": job_id, "worktree": worktree, "state": state})
            continue
        # Check if it's a valid git worktree
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--git-dir"],
                cwd=worktree, capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                issues.append({"type": "broken_worktree", "job_id": job_id, "worktree": worktree, "state": state, "error": result.stderr})
                continue
        except (OSError, subprocess.SubprocessError) as e:
            issues.append({"type": "broken_worktree", "job_id": job_id, "worktree": worktree, "state": state, "error": str(e)})
            continue
        # Check for uncommitted work on non-terminal jobs
        if state not in TERMINAL_STATES:
            try:
                result = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=worktree, capture_output=True, text=True, timeout=10
                )
                if result.returncode == 0 and result.stdout.strip():
                    issues.append({"type": "uncommitted_work", "job_id": job_id, "worktree": worktree, "state": state, "details": result.stdout.strip()[:500]})
            except (OSError, subprocess.SubprocessError):
                pass

    # 2. Check for stale leases (leases without a live owner)
    from .scheduler import LeaseManager
    leases = LeaseManager(store)
    try:
        expired_groups = leases.cleanup_expired()
        if expired_groups:
            repaired.append(f"cleaned_expired_leases:{','.join(expired_groups)}")
    except Exception:
        log.exception("startup_recovery: lease cleanup failed")

    # 3. Check for leftover processes Curator started (via attempt process_group)
    for attempt in store.fetchall("SELECT id, job_id, process_group FROM attempts WHERE ended_at IS NULL AND process_group IS NOT NULL AND process_group != ''"):
        pgid_text = str(attempt["process_group"])
        try:
            pgid = int(pgid_text)
            # Check if process group exists
            os.killpg(pgid, 0)
            # Process exists but attempt is not ended - could be stale
            job_id = str(attempt["job_id"])
            job = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            job_state = str(job["state"]) if job else "unknown"
            if job_state in TERMINAL_STATES:
                issues.append({"type": "orphaned_process", "attempt_id": attempt["id"], "job_id": job_id, "pgid": pgid, "job_state": job_state})
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            # Process doesn't exist or can't check - not an issue
            pass

    # 4. Jobs stuck in 'cancelling' with no live run
    cancelling_jobs = store.fetchall("SELECT id FROM jobs WHERE state='cancelling'")
    for job in cancelling_jobs:
        job_id = str(job["id"])
        issues.append({"type": "stale_cancelling", "job_id": job_id})

    if issues:
        log.warning("Startup recovery found %d issue(s): %s", len(issues), [i["type"] for i in issues])

    return {"issues": issues, "repaired": repaired}


def maintenance_startup() -> dict[str, Any]:
    """Handle maintenance drain state on startup.

    If a drain was active when the service stopped, complete it:
    - Force-stop any still-running jobs with WIP commits
    - Clear the drain state so new jobs can start
    """
    import time

    from .store import Store, iso_to_epoch
    store = Store()
    drain_active = store.maintenance_get("drain_active")
    if drain_active != "1":
        return {"was_draining": False}

    deadline_str = store.maintenance_get("drain_deadline")
    deadline_epoch = iso_to_epoch(deadline_str) if deadline_str else 0
    now = time.time()

    # If deadline hasn't passed, keep draining
    if deadline_epoch and now < deadline_epoch:
        return {"was_draining": True, "deadline": deadline_str, "message": "Drain still in progress from previous run"}

    # Deadline passed: force-stop remaining jobs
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
                    from .harness import subprocess_runner
                    result = subprocess_runner(["git", "status", "--porcelain"], cwd=worktree, timeout=30)
                    if result.returncode == 0 and result.stdout.strip():
                        from .supervisor import GitRepo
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
            # Mark job as cancelled
            store.execute(
                "UPDATE jobs SET state='cancelled', updated_at=? WHERE id=? AND state IN ('running','cancelling','paused_checking','starting')",
                (utc_now_iso(), job_id)
            )
            stopped.append({"job_id": job_id, "wip_commit_sha": wip_sha})

    # Clear drain state
    store.maintenance_clear("drain_active")
    store.maintenance_clear("drain_deadline")
    store.maintenance_clear("drain_reason")
    store.maintenance_clear("drain_started_at")

    return {"was_draining": True, "stopped": stopped, "message": "Completed drain from previous run"}


def create_app(
    api: CuratorAPI | None = None,
    *,
    store: Store | None = None,
    job_runner: JobRunner | None = None,
    brief_dir: str | Path | None = None,
) -> FastAPI:
    """The FastAPI app. Tests pass an API built on a temporary store and a fake runner."""
    if api is not None:
        curator = api
    else:
        # The service builds its own API, so it wires a real probe executor
        # through the harness: on-demand probes run the one-line probe, they do
        # not fall back to shelling out to the CLI. OpenCode stays the default
        # harness; PI is registered alongside it for jobs that ask for it.
        harness = OpenCodeClient()
        curator = CuratorAPI(
            store or Store(),
            harness=harness,
            harnesses={"opencode": harness, "pi": PiClient()},
            probe_executor=default_probe_executor(harness),
            opencode_config_dir=os.environ.get("CURATOR_OPENCODE_CONFIG_DIR")
            or (Path.home() / ".config" / "opencode"),
        )
    runner = job_runner or harness_job_runner
    briefs = Path(brief_dir or os.environ.get("CURATOR_BRIEF_DIR", "data/curator/briefs"))
    # Session notifications (docs/MODEL_CURATOR.md section 16): a daemon
    # thread delivers due reminders and fans job events out to subscriptions.
    # It is independent of the sweep interval; CURATOR_REMINDER_POLL_S=0
    # disables it entirely (tests and lifecycle checks rely on that).
    notifier = build_notifier(curator.store, curator.harnesses)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Recovery at startup: check database, missing/broken worktrees, stale leases, leftover processes
        startup_recovery()

        # Handle maintenance drain on startup: if a drain was active, complete it
        maintenance_startup()

        resume_interrupted()
        stop_sweep = threading.Event()

        interval = int(os.environ.get("CURATOR_SWEEP_S") or 0)
        if interval > 0:
            threading.Thread(
                target=sweep_loop, args=(stop_sweep, interval), name="curator-sweep", daemon=True
            ).start()
            # Its own thread: a slow provider must not hold up the sweep.
            threading.Thread(
                target=recovery_loop, args=(stop_sweep, RECOVERY_POLL_S), name="curator-recovery", daemon=True
            ).start()
        watchdog_s = int(os.environ.get("CURATOR_WATCHDOG_S") or 60)
        if watchdog_s > 0:
            threading.Thread(
                target=watchdog_loop, args=(stop_sweep, watchdog_s), name="curator-watchdog", daemon=True
            ).start()
        if notifier is not None:
            notifier.start()
        tf_poll_s = int(os.environ.get("CURATOR_TASK_FILE_POLL_S", "30") or 0)
        if tf_poll_s > 0:
            def _task_file_loop() -> None:
                while not stop_sweep.wait(tf_poll_s):
                    try:
                        tick_all_task_files(curator.store, submit_job_payload)
                    except Exception:
                        log.exception("task-files tick failed")
            threading.Thread(target=_task_file_loop, name="curator-task-files", daemon=True).start()
        try:
            yield
        finally:
            # Shutdown: run maintenance drain with bounded timeout, then stop workers
            drain_timeout = int(os.environ.get("CURATOR_DRAIN_TIMEOUT_S", "10"))
            start_drain_time = time.time()

            # 1. Start maintenance drain if not already active
            drain_active = curator.store.maintenance_get("drain_active")
            if drain_active != "1":
                deadline_iso = epoch_to_iso(time.time() + drain_timeout)
                curator.store.maintenance_set("drain_active", "1", utc_now_iso())
                curator.store.maintenance_set("drain_deadline", deadline_iso, utc_now_iso())
                curator.store.maintenance_set("drain_reason", "SIGTERM clean stop", utc_now_iso())
                curator.store.maintenance_set("drain_started_at", utc_now_iso(), utc_now_iso())
                curator.store.maintenance_set("drain_after_restart", "resume", utc_now_iso())
                # Signal running jobs to stop
                for job in curator.store.fetchall(
                    "SELECT id FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
                ):
                    job_id = str(job["id"])
                    curator.supervisor.emit(
                        job_id, "MAINTENANCE_DRAIN",
                        {"job_id": job_id, "deadline": deadline_iso, "reason": "SIGTERM clean stop"},
                        dedupe=f"maintenance_drain:{job_id}"
                    )

            # 2. Wait for workers to stop, up to the remaining drain timeout
            elapsed = time.time() - start_drain_time
            remaining = max(1, drain_timeout - int(elapsed))
            jobs_pool.shutdown(wait=True, cancel_futures=False, timeout=remaining)

            # 3. Force-stop any remaining jobs with WIP commits
            for row in curator.store.maintenance_job_list():
                job_id = row["job_id"]
                worktree = row["worktree"]
                branch = row["branch"]
                job = curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
                current_state = str(job["state"]) if job else "unknown"
                if current_state in ("running", "cancelling", "paused_checking", "starting"):
                    wip_sha = None
                    if worktree and Path(worktree).is_dir():
                        try:
                            from .harness import subprocess_runner
                            result = subprocess_runner(["git", "status", "--porcelain"], cwd=worktree, timeout=30)
                            if result.returncode == 0 and result.stdout.strip():
                                git = curator.supervisor.GitRepo(worktree, subprocess_runner)
                                wip_sha = git.commit(
                                    "WIP: maintenance drain checkpoint (SIGTERM shutdown)",
                                    "Curator <curator@localhost>"
                                )
                        except Exception:
                            pass
                    curator.store.maintenance_job_add(
                        job_id=job_id,
                        worktree=worktree,
                        branch=branch,
                        state_at_drain=current_state,
                        wip_commit_sha=wip_sha,
                        session_id=row["session_id"],
                    )
                    # Mark job as queued with interrupted mark (not cancelled!)
                    curator.store.execute(
                        "UPDATE jobs SET state='queued', updated_at=? WHERE id=? AND state IN ('running','cancelling','paused_checking','starting')",
                        (utc_now_iso(), job_id)
                    )
                    curator.store.append_event(
                        job_id, "MAINTENANCE_INTERRUPTED",
                        {"job_id": job_id, "reason": "SIGTERM clean stop", "wip_commit_sha": wip_sha},
                        dedupe_key=f"maintenance_interrupted:{job_id}"
                    )

            # Clear drain state (SIGTERM is always "resume")
            curator.store.maintenance_clear("drain_active")
            curator.store.maintenance_clear("drain_deadline")
            curator.store.maintenance_clear("drain_reason")
            curator.store.maintenance_clear("drain_started_at")
            curator.store.maintenance_clear("drain_after_restart")

            stop_sweep.set()
            if notifier is not None:
                notifier.stop()
            close = getattr(curator.harness, "close", None)
            if callable(close):
                close()

    app = FastAPI(title="Alpaca curator", version=__version__, lifespan=lifespan)
    app.state.curator = curator
    app.state.notifier = notifier

    def process_reminders_once(now: float | None = None) -> dict[str, int]:
        """Test hook: one deterministic reminder pass (section 16 tests)."""
        if notifier is None:
            raise RuntimeError("reminder polling is disabled: set CURATOR_REMINDER_POLL_S")
        return notifier.process_reminders_once(now)

    def process_subscriptions_once(now: float | None = None) -> int:
        """Test hook: one deterministic subscription fan-out pass."""
        if notifier is None:
            raise RuntimeError("reminder polling is disabled: set CURATOR_REMINDER_POLL_S")
        return notifier.process_subscriptions_once(now)

    app.state.process_reminders_once = process_reminders_once
    app.state.process_subscriptions_once = process_subscriptions_once
    # Parallel job execution, bounded by capacity gates: one job per
    # worktree, local (GPU) jobs one at a time, online jobs limited by their
    # provider account's capacity. Entries wait in lane/priority order until
    # their gates open; a blocked entry never freezes the jobs behind it.
    jobs_pool = JobDispatcher(
        leases=curator.leases,
        thread_name_prefix="curator-job",
        rescan_s=_dispatch_rescan_s(),
        max_active=_max_active_jobs(),
    )
    app.state.jobs_pool = jobs_pool
    # The dispatcher is the source of truth for why a queued job has not
    # started; the API reads it through this hook when enriching job rows.
    curator.wait_reason_for = jobs_pool.wait_reason
    curator.queued_reason_for = jobs_pool.queued_reason
    pending: set[str] = set()
    pending_lock = threading.Lock()
    # Auto AI review of finished/pushed jobs (CURATOR_AUTO_AI_REVIEW).
    auto_ai_review = os.environ.get("CURATOR_AUTO_AI_REVIEW", "").strip().lower() in {"1", "true", "yes"}
    ai_review_lock = threading.Lock()
    ai_review_in_progress: set[str] = set()
    # This server reviews finished jobs itself, with a fixup queue. The API's own
    # review thread has none, and both running reviewed every job twice at once.
    curator.server_reviews_jobs = auto_ai_review

    def requeue_submitted(request: RunRequest, job_id: str) -> None:
        """Put a capacity-requeued job back in the dispatcher's waiting pool.

        The run returned without an attempt because every eligible route was
        at capacity. The job goes back to the queue (never a terminal state)
        and is re-evaluated whenever a lease is released or capacity changes:
        the dispatcher gate keeps it waiting while every eligible group is
        full, and starts it the moment any group has a free slot.
        """
        # Fetch the job's original created_at so its age survives the requeue.
        row = curator.store.fetchone("SELECT created_at FROM jobs WHERE id=?", (job_id,))
        created_at = iso_to_epoch(row["created_at"]) if row and row.get("created_at") else time.time()
        is_local, group = classify_job(curator, request)
        groups = eligible_groups(curator, request)
        with pending_lock:
            pending.add(job_id)
        jobs_pool.submit(
            lambda _run=request, _job_id=job_id: run_submitted(_run, _job_id),
            lane=request.lane,
            priority=request.priority,
            job_id=job_id,
            worktree=request.worktree,
            is_local=is_local,
            group=group,
            groups=groups,
            created_at=created_at,
        )

    def run_submitted(request: RunRequest, job_id: str) -> None:
        requeued = False
        retry_after_s = 0.0
        try:
            # A job cancelled while it waited in the queue must never start:
            # the cancel may have landed between the dispatcher's gate check
            # and this worker's first instruction, so re-check the durable
            # state before any work, selection, or event.
            row = curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            current = str(row["state"]) if row is not None else ""
            if current in TERMINAL_STATES:
                log.info("curator job %s ended as %s before starting; not running it", job_id, current)
                return
            outcome = runner(curator, request, job_id)
            # Every eligible route was at capacity: the run ended without an
            # attempt and the job is back to 'queued'. Re-enter the waiting
            # pool so a released lease starts it; never leave it stranded.
            requeued = str(getattr(outcome, "status", "") or "") == "requeued"
            retry_after_s = float((getattr(outcome, "result", None) or {}).get("retry_after_s") or 0.0)
        except Exception as exc:  # a crashed run must still end as failed, never stay queued
            log.exception("curator job %s crashed", job_id)
            # A crash must never flip a job out of 'cancelling': a cancel was
            # requested there, and the job must finish as cancelled, not
            # failed. Terminal states are excluded for the same reason.
            excluded = sorted(TERMINAL_STATES | {"cancelling"})
            row = curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            state = str(row["state"]) if row is not None else ""
            if state == "cancelling":
                # The cancel is pending on a run that just crashed and will
                # never poll for it: finish the cancel here instead of
                # leaving the job stuck in 'cancelling'.
                try:
                    curator.supervisor.reconcile_stale_cancelling(job_id)
                except Exception:
                    log.exception("reconcile of cancelling job %s failed", job_id)
            elif state and state not in excluded:
                # The reason first, then the state: whoever sees "failed" must
                # also find out why.
                curator.supervisor.emit(
                    job_id, "FAILED", {"job_id": job_id, "reason": "crashed", "error": str(exc)[:300]}
                )
                placeholders = ",".join("?" for _ in excluded)
                curator.store.execute(
                    f"UPDATE jobs SET state='failed', updated_at=? WHERE id=? AND state NOT IN ({placeholders})",
                    (utc_now_iso(), job_id, *excluded),
                )
        finally:
            # Auto AI review of a finished job awaiting review, guarded against
            # concurrent duplicate reviews of the same job_id.
            if auto_ai_review:
                try:
                    job = curator.job(job_id)
                    if job is not None and job.get("state") == "awaiting_review":
                        trigger_auto_ai_review(job_id)
                except Exception:  # housekeeping must never cost a job
                    log.exception("auto AI review trigger failed for job %s", job_id)
            with pending_lock:
                pending.discard(job_id)
        if requeued:
            # Back in the waiting pool: requeue_submitted re-adds the job to
            # the pending set and the dispatcher queue, where the capacity
            # gates hold it until some eligible group has a free slot.
            if retry_after_s > 0:
                # Still 'queued' and still pending while it waits: a restart
                # resumes it and nothing else submits it a second time.
                with pending_lock:
                    pending.add(job_id)
                timer = threading.Timer(retry_after_s, requeue_submitted, args=(request, job_id))
                timer.daemon = True
                timer.start()
            else:
                requeue_submitted(request, job_id)

    def queue_fixup(job: dict[str, Any], brief_path: str, fixup_round: int, requested_by: str = "") -> None:
        """Re-queue an AI fixup run on the job's worktree through the priority queue.

        A fixup re-runs an existing job, so refresh its brief and re-request it
        so the supervisor accepts it even when it is awaiting_review or done,
        and add the job_id to the pending set.
        """
        from .api import RunRequest

        fixup_run = RunRequest(
            brief_path=brief_path,
            worktree=job.get("worktree") or "",
            kind=job.get("kind") or "backend_agentic",
            lane=int(job.get("lane") or 3),
            priority=int(job.get("priority") or 3),
            privacy=job.get("privacy") or "private",
            requested_by=requested_by or f"ai-fixup-round-{fixup_round}",
            free_only=True,
            max_cost_microusd=0,
            min_context=job.get("min_context"),
            needs_vision=bool(job.get("needs_vision")),
            small_fix=bool(job.get("small_fix")),
            owner_scope=job.get("owner_scope") or "",
            # A fixup re-runs the job on the harness the job itself uses.
            harness=str(job.get("harness") or "opencode"),
        )
        job_id = job["id"]
        curator.store.execute(
            "UPDATE jobs SET brief_path=?, state='queued', updated_at=? WHERE id=?",
            (brief_path, utc_now_iso(), job_id),
        )
        is_local, group = classify_job(curator, fixup_run)
        groups = eligible_groups(curator, fixup_run)
        # Use the job's original created_at so its age survives fixup rounds.
        row = curator.store.fetchone("SELECT created_at FROM jobs WHERE id=?", (job_id,))
        created_at = iso_to_epoch(row["created_at"]) if row and row.get("created_at") else time.time()
        with pending_lock:
            pending.add(job_id)
        jobs_pool.submit(
            lambda _run=fixup_run, _job_id=job_id: run_submitted(_run, _job_id),
            lane=fixup_run.lane,
            priority=fixup_run.priority,
            job_id=job_id,
            worktree=fixup_run.worktree,
            is_local=is_local,
            group=group,
            groups=groups,
            created_at=created_at,
        )

    def trigger_auto_ai_review(job_id: str) -> None:
        """Kick off a background AI review of one job, never duplicating one in flight."""
        if not auto_ai_review:
            return
        with ai_review_lock:
            if job_id in ai_review_in_progress:
                return
            ai_review_in_progress.add(job_id)

        def _run() -> None:
            try:
                curator.ai_review_job(
                    job_id,
                    auto_fixup=True,
                    max_fixup_rounds=MAX_AI_FIXUP_ROUNDS,
                    on_queue_fixup=queue_fixup,
                )
            except Exception:  # housekeeping must never cost a job
                log.exception("auto AI review failed for job %s", job_id)
            finally:
                with ai_review_lock:
                    ai_review_in_progress.discard(job_id)

        threading.Thread(target=_run, name=f"curator-ai-review-{job_id}", daemon=True).start()

    def request_from_row(row: dict[str, Any]) -> RunRequest:
        """The run a stored job asked for."""
        return RunRequest(
            brief_path=row["brief_path"],
            worktree=row["worktree"],
            kind=row["kind"],
            lane=int(row["lane"]),
            priority=int(row["priority"]),
            privacy=row["privacy"],
            requested_by=row["requested_by"],
            model=row["requested_model"] or None,
            # The caller's constraints come back with the job: a resumed
            # run asks for the same thing the interrupted one did.
            min_context=row["min_context"],
            needs_vision=bool(row["needs_vision"]),
            small_fix=bool(row["small_fix"]),
            owner_scope=row["owner_scope"] or "",
            harness=str(row["harness"] or "opencode"),
        )

    def resume_interrupted() -> list[str]:
        """Queue again the jobs a restart cut off.

        Jobs run in this process only, so after a restart no job is running:
        a job still marked requested, queued, or running was interrupted and
        would stay that way forever, and its route leases would block the next
        job until they expired. The leases are dropped and each job goes back
        to state 'queued' (never a fake 'running') and runs again, oldest
        first, in its worktree as the interrupted run left it.
        """
        curator.store.execute("DELETE FROM leases")
        # A cancel that a restart cut off: its process died with the restart.
        # Record the same terminal evidence the reconcile path does, so the
        # events and attempt rows do not stay open either.
        cut_off = [str(row["id"]) for row in curator.store.fetchall("SELECT id FROM jobs WHERE state='cancelling'")]
        curator.store.execute("UPDATE jobs SET state='cancelled' WHERE state='cancelling'")
        for job_id in cut_off:
            curator.supervisor.close_orphaned_attempts(job_id, "cancelled")
            curator.supervisor.emit(
                job_id, "CANCELLED", {"job_id": job_id, "was": "cancelling", "reason": "the server restarted"}
            )
        rows = curator.store.fetchall(
            "SELECT id, worktree, brief_path, kind, lane, priority, privacy, requested_by, requested_model,"
            " min_context, needs_vision, small_fix, owner_scope, harness, created_at FROM jobs"
            " WHERE state IN ('requested', 'queued', 'running') ORDER BY lane, priority, created_at"
        )
        resumed = []
        for row in rows:
            job_id = row["id"]
            if not Path(row["worktree"]).is_dir() or not Path(row["brief_path"]).is_file():
                curator.supervisor.emit(job_id, "FAILED", {"job_id": job_id, "reason": "worktree or brief gone after a restart"})
                curator.store.execute("UPDATE jobs SET state='failed' WHERE id=?", (job_id,))
                continue
            run = request_from_row(row)
            # An interrupted job is queued again, never fake-running: it waits
            # for its capacity gates like any fresh submission.
            curator.store.execute("UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
            is_local, group = classify_job(curator, run)
            groups = eligible_groups(curator, run)
            # Use the job's original created_at so its age survives the restart.
            created_at = iso_to_epoch(row["created_at"]) if row.get("created_at") else time.time()
            curator.supervisor.emit(job_id, "RESUMED", {"job_id": job_id, "reason": "curator restarted"})
            with pending_lock:
                pending.add(job_id)
            jobs_pool.submit(
                lambda _run=run, _job_id=job_id: run_submitted(_run, _job_id),
                lane=run.lane,
                priority=run.priority,
                job_id=job_id,
                worktree=run.worktree,
                is_local=is_local,
                group=group,
                groups=groups,
                created_at=created_at,
            )
            resumed.append(job_id)
        if resumed:
            log.info("resumed %d interrupted curator jobs: %s", len(resumed), ", ".join(resumed))
        return resumed

    app.state.resume_interrupted = resume_interrupted

    def _pick_committed_and_pushed_job() -> str | None:
        """Pick at most one done job whose latest review is committed_and_pushed
        and which has not yet been AI reviewed (ai_reviewed_committed / ai_issues_found)."""
        rows = curator.store.fetchall(
            "SELECT id FROM jobs WHERE state='done' ORDER BY updated_at DESC LIMIT 25"
        )
        for row in rows:
            job_id = str(row["id"])
            latest = curator.store.fetchone(
                "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,)
            )
            if not latest or str(latest["decision"]) != "committed_and_pushed":
                continue
            ai_reviewed = curator.store.fetchone(
                "SELECT 1 FROM reviews WHERE job_id=? AND decision IN ('ai_reviewed_committed','ai_issues_found')"
                " ORDER BY round DESC LIMIT 1",
                (job_id,),
            )
            if ai_reviewed:
                continue
            # Only trigger when a high-rated independent reviewer is available.
            job = curator.job(job_id)
            if job is None:
                continue
            reviewer = select_reviewer_route(curator, job)
            if reviewer is None or not curator._reviewer_route_model(reviewer):
                continue
            return job_id
        return None

    def sweep_once(max_probes: int = SWEEP_MAX_PROBES) -> dict[str, Any]:
        """Rediscover the catalog, then tool-probe the free models nobody has tried.

        Free and stealth models come and go every few weeks. A model the
        catalog lists but never probed ranks below every proven one, so a new
        model is only used once a probe shows it can call tools. Never-probed
        routes go first, then routes whose last tool probe is due again.
        """
        report = curator.refresh_catalog()
        if report.new_routes:
            log.info("curator sweep: new routes discovered: %s", report.new_routes)
        if report.new_free_routes:
            log.info("curator sweep: newly free routes: %s", report.new_free_routes)
        # 0) Jobs stuck in 'cancelling' with no live run: a run killed outside
        # the server never sees its cancel, so finish it here.
        try:
            reconcile_cancelling_jobs(curator)
        except Exception:
            log.exception("curator sweep reconcile of cancelling jobs failed")
        # Best-effort token/cost backfill for historical attempts.
        try:
            backfill = getattr(curator, "backfill_attempt_tokens", None)
            if callable(backfill):
                backfill(limit=15)
        except Exception:
            log.exception("curator sweep token backfill failed")
        candidates: list[tuple[int, dict[str, Any]]] = []
        for route in curator.catalog.routes():
            native = str(route.get("native_id") or "")
            provider = str(route.get("provider_id") or "")
            if not route.get("free") or str(route.get("privacy_class") or "") == "local":
                continue
            if not route.get("enabled", 1) or NOT_A_CHAT_MODEL.search(native):
                continue
            if is_denied(native, provider, "", str(route.get("quota_group") or "")):
                continue
            state = curator.probes.state_for(str(route["id"]))
            if state.tool_state == "unknown" and state.tool_at is None:
                candidates.append((0, route))
            elif curator.probes.due(str(route["id"]), "tool_call", idle=True):
                candidates.append((1, route))
        # Strongest known families first, so the models jobs lean on most are
        # proven before the sweep's probe budget runs out.
        candidates.sort(key=lambda item: (item[0], strength_rank("backend_agentic", item[1])))
        probed: dict[str, str] = {}
        for _, route in candidates[:max_probes]:
            try:
                probed[str(route["native_id"])] = curator.probe_route(str(route["id"]), "tool_call")["state"]
            except Exception as exc:  # one broken route must not end the sweep
                log.warning("probe of %s failed: %s", route.get("native_id"), str(exc)[:200])
        log.info("curator sweep: %d routes, probed %d: %s", report.routes, len(probed), probed)

        # 1) Reconcile pushed jobs so they leave awaiting_review automatically.
        try:
            reconciled = curator.reconcile_pushed_jobs()
            count = int(reconciled.get("reconciled", 0)) if isinstance(reconciled, dict) else 0
            if count > 0:
                log.info("curator sweep reconciled %d pushed jobs", count)
        except Exception:
            log.exception("curator sweep reconcile_pushed_jobs failed")

        # 2) Auto-review committed_and_pushed jobs that have not yet been AI reviewed.
        if auto_ai_review:
            try:
                picked = _pick_committed_and_pushed_job()
                if picked is not None:
                    trigger_auto_ai_review(picked)
            except Exception:
                log.exception("curator sweep auto-review of pushed jobs failed")

        # 3) Conservative merged-worktree cleanup (never crashes the sweep).
        try:
            from .worktree_cleanup import cleanup_merged_worktrees

            roots: list[Path] = []
            seen_roots: set[str] = set()
            for row in curator.store.fetchall("SELECT worktree FROM jobs WHERE worktree IS NOT NULL AND worktree != ''"):
                wt = str(row.get("worktree") or "").strip()
                if not wt:
                    continue
                try:
                    parent = str(Path(wt).expanduser().resolve().parent)
                except OSError:
                    continue
                if parent not in seen_roots:
                    seen_roots.add(parent)
                    roots.append(Path(parent))
            for candidate in (Path("/app/data"), Path("/app/data/curator/worktrees")):
                try:
                    resolved = str(candidate.expanduser().resolve())
                except OSError:
                    resolved = str(candidate)
                if resolved not in seen_roots:
                    seen_roots.add(resolved)
                    roots.append(candidate)
            cleanup = cleanup_merged_worktrees(curator.store, roots)
            removed = cleanup.get("removed") or []
            if removed:
                log.info("curator sweep cleaned %d worktrees: %s", len(removed), [r.get("path") for r in removed])
        except Exception:
            log.exception("curator sweep worktree cleanup failed")

        return {"routes": report.routes, "probed": probed, "waiting": max(0, len(candidates) - max_probes)}

    def sweep_loop(stop: threading.Event, interval: int) -> None:
        # A first pass soon after start, so a restart picks up new models.
        if stop.wait(60):
            return
        while True:
            try:
                sweep_once()
            except Exception:
                log.exception("curator sweep failed")
            if stop.wait(interval):
                return

    def recover_once() -> dict[str, Any]:
        """Recheck blocked accounts; let waiting jobs use what came back."""
        result = curator.recover_accounts()
        if result["checked"]:
            log.info("curator recovery: %s", result["checked"])
        if result["reopened"]:
            for job_id in jobs_pool.queued_ids():
                row = curator.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
                if row is not None:
                    jobs_pool.update_groups(job_id, eligible_groups(curator, request_from_row(row)))
        return result

    def recovery_loop(stop: threading.Event, interval: int) -> None:
        while not stop.wait(interval):
            try:
                recover_once()
            except Exception:
                log.exception("curator recovery failed")

    app.state.recover_once = recover_once

    def watchdog_loop(stop: threading.Event, interval: int) -> None:
        # Give jobs a moment to start before the first inspection.
        if stop.wait(min(interval, 30)):
            return
        while True:
            try:
                actions = curator.supervisor.watchdog_tick()
                for action in actions:
                    log.warning("curator watchdog escalated job: %s", action)
            except Exception:
                log.exception("curator watchdog failed")
            try:
                result = self_recovery_once()
                if any(result.values()):
                    log.info("curator self-recovery: %s", result)
            except Exception:
                log.exception("curator self-recovery failed")
            if stop.wait(interval):
                return

    def self_recovery_once() -> dict[str, list[str]]:
        """Continue stopped jobs, and review finished ones nobody has judged."""
        done: dict[str, list[str]] = {"continued": [], "asked": [], "reviews": []}
        if env_disabled("CURATOR_SELF_RECOVERY"):
            return done
        now = curator.clock()
        for job in curator.store.fetchall(
            "SELECT * FROM jobs WHERE state IN ('needs_human', 'failed') ORDER BY priority, updated_at"
        ):
            job_id = str(job["id"])
            with pending_lock:
                if job_id in pending:
                    continue
            decision = self_recovery.decide(
                curator.store, job, now, alive=curator.supervisor._cancel_observer_alive
            )
            if decision.action == "ask":
                curator.supervisor.emit(
                    job_id, "RECOVERY_EXHAUSTED",
                    {"job_id": job_id, "tries": decision.tries, "reason": decision.reason,
                     "question": "It stopped again after every automatic try. Change the brief, split it, or drop it?"},
                    dedupe=f"recovery_exhausted:{job_id}:{decision.tries}",
                )
                done["asked"].append(job_id)
            elif decision.action == "continue":
                path = job_artifact_dir(job_id).resolve() / f"continue-{decision.tries + 1}.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(self_recovery.continue_brief(job, decision.reason, decision.tries), encoding="utf-8")
                curator.supervisor.emit(
                    job_id, "JOB_RECOVERED",
                    {"job_id": job_id, "try": decision.tries + 1, "reason": decision.reason, "was": job["state"]},
                )
                queue_fixup(job, str(path), 0, "self-recovery")
                done["continued"].append(job_id)
        if auto_ai_review:
            for job in curator.store.fetchall("SELECT * FROM jobs WHERE state='awaiting_review' ORDER BY updated_at"):
                if self_recovery.needs_review(curator.store, job, now):
                    trigger_auto_ai_review(str(job["id"]))
                    done["reviews"].append(str(job["id"]))
                    break  # one at a time: a review holds a provider slot
        return done

    app.state.self_recovery_once = self_recovery_once
    app.state.sweep_once = sweep_once
    app.state.watchdog_tick = lambda: curator.supervisor.watchdog_tick()

    auth = [Depends(require_token)]

    @app.get("/health")
    def health() -> dict[str, Any]:
        backlog = curator.review_backlog()
        return {"status": "ok", "service": "alpaca-curator", "version": __version__,
                "auth": bool(_token()), "db": str(curator.store.path),
                "awaiting_review_count": backlog["awaiting_review_count"],
                "oldest_unreviewed_age_s": backlog["oldest_unreviewed_age_s"]}

    @app.get("/api/routes", dependencies=auth)
    def routes() -> dict[str, Any]:
        rows = curator.catalog_snapshot()
        return {"count": len(rows), "routes": rows}

    @app.get("/api/provider-status", dependencies=auth)
    def provider_status() -> dict[str, Any]:
        """Per-provider route and probe health, accounts, and vision caveats."""
        return curator.provider_status_summary()

    @app.post("/api/routes/{route_id}/probe", dependencies=auth)
    async def probe_route_endpoint(route_id: str, request: Request) -> dict[str, Any]:
        """Probe one route now and return its refreshed, redacted health row."""
        body = await optional_json_body(request)
        tier = body.get("tier", "tool_call")
        if tier not in PROBE_TIERS:
            raise HTTPException(status_code=422, detail=f"tier must be one of: {', '.join(PROBE_TIERS)}")
        if curator.store.fetchone("SELECT id FROM routes WHERE id=?", (route_id,)) is None:
            raise HTTPException(status_code=404, detail="no such route")
        if not curator.can_probe():
            raise HTTPException(status_code=503, detail="no probe runner or harness configured")
        try:
            # Off the event loop: a probe can take minutes and must not stop the API.
            result = await run_in_threadpool(curator.probe_route, route_id, tier)
        except LocalProbeBusy as exc:
            # A local single-gpu probe is already running: refuse fast instead of
            # stacking a second 30 GB GGUF swap on llama-server.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        row = curator.route_health(route_id) or {"route_id": route_id}
        row["probe"] = {"tier": result.get("tier"), "state": result.get("state"), "error": result.get("error")}
        return row

    @app.post("/api/probes/run", dependencies=auth)
    async def run_probes(request: Request) -> dict[str, Any]:
        """Probe a bounded batch of routes now, unprobed and stale ones first."""
        body = await optional_json_body(request)
        limit = body.get("limit", 10)
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise HTTPException(status_code=422, detail="limit must be an integer")
        tier = body.get("tier", "tool_call")
        if tier not in PROBE_TIERS:
            raise HTTPException(status_code=422, detail=f"tier must be one of: {', '.join(PROBE_TIERS)}")
        if not curator.can_probe():
            raise HTTPException(status_code=503, detail="no probe runner or harness configured")
        try:
            return await run_in_threadpool(
                curator.run_probe_sweep,
                limit,
                free_only=bool(body.get("free_only", True)),
                unknown_first=bool(body.get("unknown_first", True)),
                tier=tier,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/pricing", dependencies=auth)
    def pricing() -> dict[str, Any]:
        return curator.pricing_summary()

    @app.get("/api/models/detail", dependencies=auth)
    def model_detail(model: str = "") -> dict[str, Any]:
        detail = curator.model_detail(model)
        if detail is None:
            raise HTTPException(status_code=404, detail="no such model")
        return detail

    @app.get("/api/route-health", dependencies=auth)
    def route_health() -> dict[str, Any]:
        rows = curator.health()
        return {"count": len(rows), "routes": rows}

    @app.post("/api/catalog/refresh", dependencies=auth)
    def refresh() -> dict[str, Any]:
        return asdict(curator.refresh_catalog())

    @app.get("/api/track-record", dependencies=auth)
    def track_record() -> dict[str, Any]:
        """Real-world results: minutes and finished jobs per model, slowest last.

        Enabled, non-tombstoned local chat routes (privacy_class=='local',
        excluding image/edit/classifier/embedding models) are folded in:
        rows whose model matches a local route are marked is_local=True with
        provider/local context/probe state, and local chat models that have
        not yet run any Curator job get a clean zero-job row so local models
        always appear in the stats.
        """
        track = job_track_record(curator.store)
        reference = track_reference(track)
        rows = [dict(record.as_dict(reference)) for record in track.values()]

        # Build the set of enabled, non-tombstoned local chat routes.
        local_routes: dict[str, dict[str, Any]] = {}
        for route in curator.catalog_snapshot():
            if not route.get("enabled", 1):
                continue
            if route.get("tombstoned"):
                continue
            if str(route.get("privacy_class") or "") != LOCAL_PRIVACY_CLASS:
                continue
            native_id = str(route.get("native_id") or "")
            if NOT_A_CHAT_MODEL.search(native_id):
                continue
            key = _strip_local_prefix(native_id).lower()
            local_routes[key] = route

        # Tag existing rows that match a local route.
        for row in rows:
            row.setdefault("is_local", False)
            model_key = str(row.get("model") or "").lower()
            route = local_routes.get(model_key)
            if route is not None:
                route_state = curator.probes.state_for(str(route.get("id")))
                row["is_local"] = True
                row["provider"] = "local_proxy"
                row["context_tokens"] = route.get("context_tokens")
                row["probe_state"] = route_state

        # Append zero-job rows for local chat models never run on a Curator job.
        seen = {str(row.get("model") or "").lower() for row in rows}
        for key, route in local_routes.items():
            if key in seen:
                continue
            route_state = curator.probes.state_for(str(route.get("id")))
            rows.append(
                {
                    "model": key,
                    "native_id": route.get("native_id"),
                    "is_local": True,
                    "provider": "local_proxy",
                    "context_tokens": route.get("context_tokens"),
                    "probe_state": route_state,
                    "jobs": 0,
                    "finished": 0,
                    "fallthroughs": 0,
                    "expected_minutes_per_finished_job": None,
                    "points": 0.0,
                }
            )

        def sort_key(row: dict[str, Any]) -> tuple[int, float]:
            value = row["expected_minutes_per_finished_job"]
            if value is None:
                return (1, 0.0)
            return (0, float(value))

        rows.sort(key=sort_key)
        return {"window_days": TRACK_WINDOW_DAYS, "typical_minutes_per_finished_job": round(reference, 1),
                "count": len(rows), "models": rows}

    @app.post("/api/curate", dependencies=auth)
    async def curate(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be a JSON object") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="body must be a JSON object")
        # lane is a job-scheduling concept, not a ranking constraint: the routing
        # preview sends it, so it is validated and echoed, never ranked on.
        lane = body.pop("lane", None)
        if lane is not None and (isinstance(lane, bool) or not isinstance(lane, int) or not 0 <= lane <= 9):
            raise HTTPException(status_code=422, detail="lane must be an integer from 0 to 9")
        selection = await run_in_threadpool(curator.curate, constraints_from(body))
        result = selection.as_dict()
        # Enrich each ranked candidate with the catalog facts the preview shows:
        # context window, vision support, and the provider's vision caveat.
        for index, candidate in enumerate(selection.ranked):
            if index >= len(result["ranked"]):
                break
            route = candidate.route
            result["ranked"][index]["context_tokens"] = route.get("context_tokens")
            result["ranked"][index]["vision"] = bool(route.get("vision"))
            result["ranked"][index]["vision_caveat"] = route_vision_caveat(route)
        if lane is not None:
            result["lane"] = lane
        return result

    def submit_job_payload(body: dict[str, Any]) -> dict[str, Any]:
        run = run_request_from(body, curator.known_kinds(), briefs)
        job_id = curator.supervisor.create_job(
            worktree=run.worktree,
            brief_path=run.brief_path,
            kind=run.kind,
            lane=run.lane,
            priority=run.priority,
            privacy=run.privacy,
            requested_by=run.requested_by,
            requested_model=run.model,
            min_context=run.min_context,
            needs_vision=run.needs_vision,
            small_fix=run.small_fix,
            owner_scope=run.owner_scope,
            harness=run.harness,
            title=run.title,
        )
        # Explicit queued state: the job is submitted to the scheduler but is
        # not executing yet. It turns 'running' atomically when a worker
        # starts it; until then it holds no leases and makes no attempts.
        curator.store.execute("UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
        is_local, group = classify_job(curator, run)
        groups = eligible_groups(curator, run)
        # New job: its created_at is now (the create_job call just happened).
        created_at = time.time()
        with pending_lock:
            ahead = len(pending)
            pending.add(job_id)
        jobs_pool.submit(
            lambda _run=run, _job_id=job_id: run_submitted(_run, _job_id),
            lane=run.lane,
            priority=run.priority,
            job_id=job_id,
            worktree=run.worktree,
            is_local=is_local,
            group=group,
            groups=groups,
            created_at=created_at,
        )
        job = curator.job(job_id) or {}
        return {
            "job_id": job_id,
            "state": job.get("state", "queued"),
            "jobs_ahead": ahead,
            "brief_path": run.brief_path,
            "title": job.get("title") or run.title,
            "links": {"job": f"/api/jobs/{job_id}", "events": f"/api/jobs/{job_id}/events"},
        }

    @app.post("/api/jobs", dependencies=auth, status_code=202)
    async def submit_job(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be a JSON object") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="body must be a JSON object")
        return submit_job_payload(body)

    def _jobs_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        running_by_provider: dict[str, int] = {}
        queued = 0
        total_tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}
        total_actual_cost_usd = 0.0
        total_would_have_cost_usd = 0.0
        priced_jobs = 0
        unpriced_jobs = 0
        for row in rows:
            state = row.get("state")
            if state in ("requested", "queued"):
                queued += 1
            elif state in ("running", "cancelling", "paused_checking", "starting"):
                provider = str(row.get("provider") or row.get("model_provider_id") or "unknown")
                running_by_provider[provider] = running_by_provider.get(provider, 0) + 1
            tokens = row.get("tokens") or {}
            for key in ("input", "output", "reasoning", "cache_read", "cache_write", "total"):
                total_tokens[key] += int(tokens.get(key) or 0)
            total_actual_cost_usd += float(row.get("actual_cost_usd") or 0.0)
            would = row.get("would_have_cost_usd")
            if would is None:
                # Count as unpriced only when there were tokens to price? If no tokens, it's not "unpriced job".
                if int((tokens or {}).get("total") or 0) > 0:
                    unpriced_jobs += 1
            else:
                total_would_have_cost_usd += float(would)
                priced_jobs += 1
        return {
            "running_by_provider": running_by_provider,
            "provider_counts": running_by_provider,
            "queued": queued,
            "running_total": sum(running_by_provider.values()),
            "cost": {
                "total_tokens": total_tokens,
                "total_actual_cost_usd": round(total_actual_cost_usd, 6),
                "total_would_have_cost_usd": round(total_would_have_cost_usd, 6),
                "priced_jobs": priced_jobs,
                "unpriced_jobs": unpriced_jobs,
            },
        }

    @app.get("/api/jobs", dependencies=auth)
    def jobs(limit: int = 100) -> dict[str, Any]:
        # Reads reconcile too: a dashboard poll is enough to clear jobs whose
        # run was killed outside the server, without waiting for the sweep.
        reconcile_cancelling_jobs(curator)
        rows = curator.jobs(limit=max(1, min(500, limit)))
        return {"count": len(rows), "jobs": rows, "summary": _jobs_summary(rows)}

    @app.get("/api/jobs/overview", dependencies=auth)
    def jobs_overview(
        limit: int = OVERVIEW_DEFAULT_LIMIT,
        active_only: bool = False,
        state: str | None = None,
        log_lines: int = LOG_TAIL_DEFAULT,
    ) -> dict[str, Any]:
        """Bounded monitoring view: recent jobs with report summaries and log tails.

        ``active_only=true`` keeps only the states a run is still in; ``state``
        keeps exactly one state. Log tails are redacted and bounded; file reads
        stay inside each job's own worktree and artifact directory.
        """
        rows = curator.jobs_overview(
            limit=limit, active_only=active_only, state=state, log_lines=log_lines
        )
        return {"count": len(rows), "jobs": rows, "summary": _jobs_summary(rows)}

    @app.get("/api/jobs/{job_id}", dependencies=auth)
    def job(job_id: str) -> dict[str, Any]:
        row = curator.job(job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="no such job")
        try:
            if curator.supervisor.reconcile_stale_cancelling(job_id) == "cancelled":
                row = curator.job(job_id) or row
        except Exception:
            log.exception("reconcile of cancelling job %s failed", job_id)
        return row

    @app.get("/api/jobs/{job_id}/status", dependencies=auth)
    def job_status(job_id: str, log_lines: int = LOG_TAIL_DEFAULT) -> dict[str, Any]:
        """One job's compact monitoring view, with the full report when present."""
        row = curator.job_status(job_id, log_lines=log_lines)
        if row is None:
            raise HTTPException(status_code=404, detail="no such job")
        return row

    @app.post("/api/jobs/{job_id}/cancel", dependencies=auth)
    def cancel_job(job_id: str) -> dict[str, Any]:
        if curator.job(job_id) is None:
            raise HTTPException(status_code=404, detail="no such job")
        state = curator.supervisor.cancel(job_id)
        # A queued job leaves the dispatcher's queue too, so it can never
        # start. Running jobs are unaffected here; their cancel travels
        # through the supervisor. The worker re-checks the durable state
        # before running, which covers the race between these two steps.
        jobs_pool.cancel(job_id)
        if state == "cancelling":
            # A run killed outside the server can never see this cancel:
            # finish the job now instead of leaving it in 'cancelling'. A
            # live run stays 'cancelling' and finishes itself at its next
            # poll, so the liveness check decides which of the two happens.
            try:
                state = curator.supervisor.reconcile_stale_cancelling(job_id)
            except Exception:
                log.exception("reconcile of cancelling job %s failed", job_id)
        return {"job_id": job_id, "state": state}

    @app.get("/api/jobs/{job_id}/events", dependencies=auth)
    def job_events(
        job_id: str,
        after: int | None = None,
        limit: int | None = None,
        hide_heartbeats: bool = False,
    ) -> dict[str, Any]:
        if curator.job(job_id) is None:
            raise HTTPException(status_code=404, detail="no such job")
        after_sequence = after if after is not None else 0
        clamped = None if limit is None else max(1, min(500, limit))
        window = curator.job_event_window(
            job_id, after_sequence, limit=clamped, hide_heartbeats=hide_heartbeats
        )
        return {
            "job_id": job_id,
            "count": window["count"],
            "events": window["events"],
            "next_after": window["next_after"],
            "total_events": window["total_events"],
            "omitted_heartbeats": window["omitted_heartbeats"],
        }

    @app.post("/api/jobs/{job_id}/review", dependencies=auth)
    def review_job(job_id: str, body: ReviewRequest) -> dict[str, Any]:
        if curator.job(job_id) is None:
            raise HTTPException(status_code=404, detail="no such job")
        return curator.record_review(job_id, body.decision, body.note)

    @app.post("/api/jobs/{job_id}/ai-review", dependencies=auth)
    async def ai_review_job_endpoint(job_id: str, request: Request) -> dict[str, Any]:
        """Run an independent AI review of one job; on findings, queue a fixup run.

        Accepts an optional/empty JSON body; ``auto_fixup`` defaults to True so
        ``curl -X POST .../ai-review`` with no body works cleanly.
        """
        if curator.job(job_id) is None:
            raise HTTPException(status_code=404, detail="no such job")

        body = await optional_json_body(request)
        auto_fixup = bool(body.get("auto_fixup", True))

        return await run_in_threadpool(
            curator.ai_review_job,
            job_id,
            auto_fixup=auto_fixup,
            max_fixup_rounds=MAX_AI_FIXUP_ROUNDS,
            on_queue_fixup=queue_fixup,
        )

    @app.post("/api/jobs/reconcile-pushed", dependencies=auth)
    def reconcile_pushed() -> dict[str, Any]:
        """Mark already-pushed awaiting-review jobs done without human review."""
        return curator.reconcile_pushed_jobs()

    @app.post("/api/jobs/reconcile-cancelling", dependencies=auth)
    def reconcile_cancelling() -> dict[str, Any]:
        """Cancel jobs stuck in 'cancelling' whose run is no longer alive."""
        return {"reconciled": reconcile_cancelling_jobs(curator)}

    @app.post("/api/worktrees/cleanup", dependencies=auth)
    async def worktrees_cleanup(request: Request) -> dict[str, Any]:
        """Remove merged/superseded curator worktrees (conservative, dry-run supported)."""
        body = await optional_json_body(request)
        dry_run = bool((body or {}).get("dry_run", False))
        roots_raw = (body or {}).get("roots")
        roots: list[Path] = []
        if isinstance(roots_raw, list):
            for item in roots_raw:
                if isinstance(item, str) and item.strip():
                    roots.append(Path(item).expanduser())
        if not roots:
            seen: set[str] = set()
            for row in curator.store.fetchall("SELECT worktree FROM jobs WHERE worktree IS NOT NULL AND worktree != ''"):
                wt = str(row.get("worktree") or "").strip()
                if not wt:
                    continue
                parent = str(Path(wt).expanduser().resolve().parent)
                if parent not in seen:
                    seen.add(parent)
                    roots.append(Path(parent))
            for candidate in (Path("/app/data"), Path("/app/data/curator/worktrees")):
                try:
                    resolved = str(candidate.expanduser().resolve())
                except OSError:
                    resolved = str(candidate)
                if resolved not in seen:
                    seen.add(resolved)
                    roots.append(candidate)
        from .worktree_cleanup import cleanup_merged_worktrees

        return await run_in_threadpool(cleanup_merged_worktrees, curator.store, roots, dry_run=dry_run)

    @app.post("/api/maintenance/drain", dependencies=auth)
    async def maintenance_drain(request: Request, body: MaintenanceDrainRequest) -> dict[str, Any]:
        """Enter maintenance drain mode.

        No new job or review starts. Submissions are still accepted and wait.
        Running workers get the given minutes to commit and stop; then their
        uncommitted work is saved as a clearly marked WIP commit on the job's
        branch and the session id is stored. The status lists what still runs
        and says when it is safe to shut down.
        """
        curator = app.state.curator
        now_iso = utc_now_iso()
        # Check if already draining
        existing = curator.store.maintenance_get("drain_active")
        if existing == "1":
            deadline = curator.store.maintenance_get("drain_deadline")
            return {"active": True, "deadline": deadline, "reason": curator.store.maintenance_get("drain_reason")}

        # Calculate deadline
        deadline_epoch = time.time() + body.minutes * 60
        deadline_iso = epoch_to_iso(deadline_epoch)

        # Set drain state
        curator.store.maintenance_set("drain_active", "1", now_iso)
        curator.store.maintenance_set("drain_deadline", deadline_iso, now_iso)
        curator.store.maintenance_set("drain_reason", body.reason, now_iso)
        curator.store.maintenance_set("drain_started_at", now_iso, now_iso)

        # Stop accepting new jobs into the dispatcher: set a flag the dispatcher respects
        # The dispatcher checks maintenance state on each rescan

        # Interrupt running jobs: they will see the drain state and commit/stop
        running_jobs = []
        for job in curator.store.fetchall(
            "SELECT id, worktree, branch FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
        ):
            job_id = str(job["id"])
            worktree = str(job["worktree"] or "")
            branch = str(job["branch"] or "")
            if not worktree or not Path(worktree).is_dir():
                continue
            running_jobs.append({"job_id": job_id, "worktree": worktree, "branch": branch})
            curator.store.maintenance_job_add(
                job_id=job_id,
                worktree=worktree,
                branch=branch,
                state_at_drain=curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"],
                now=now_iso,
            )
            # Signal the job to stop gracefully - the supervisor's watchdog will handle this
            # by checking maintenance state and emitting a STOP event
            curator.supervisor.emit(
                job_id, "MAINTENANCE_DRAIN",
                {"job_id": job_id, "deadline": deadline_iso, "reason": body.reason},
                dedupe=f"maintenance_drain:{job_id}"
            )

        # Update jobs in dispatcher to not start new ones
        # The dispatcher's rescan will check maintenance state

        return {
            "active": True,
            "deadline": deadline_iso,
            "reason": body.reason,
            "running_jobs_interrupted": [j["job_id"] for j in running_jobs],
            "message": f"Drain started. {len(running_jobs)} running job(s) signaled to stop. Safe to shut down after {deadline_iso}."
        }

    @app.get("/api/maintenance", dependencies=auth)
    def maintenance_status() -> dict[str, Any]:
        """Get current maintenance state."""
        curator = app.state.curator
        active = curator.store.maintenance_get("drain_active") == "1"
        deadline = curator.store.maintenance_get("drain_deadline")
        reason = curator.store.maintenance_get("drain_reason")
        started_at = curator.store.maintenance_get("drain_started_at")

        running_still = []
        if active:
            for row in curator.store.maintenance_job_list():
                job_id = row["job_id"]
                job = curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
                current_state = str(job["state"]) if job else "unknown"
                if current_state in ("running", "cancelling", "paused_checking", "starting"):
                    running_still.append({
                        "job_id": job_id,
                        "worktree": row["worktree"],
                        "branch": row["branch"],
                        "state": current_state,
                        "wip_commit_sha": row["wip_commit_sha"],
                        "session_id": row["session_id"],
                    })

        safe_to_shutdown = active and not running_still and (deadline is None or iso_to_epoch(deadline) <= time.time())

        return {
            "active": active,
            "deadline": deadline,
            "reason": reason,
            "started_at": started_at,
            "running_jobs": running_still,
            "safe_to_shutdown": safe_to_shutdown,
        }

    @app.post("/api/maintenance/cancel", dependencies=auth)
    def maintenance_cancel() -> dict[str, Any]:
        """Cancel maintenance drain mode.

        New jobs can start again. Interrupted jobs that were marked for drain
        remain in the queue and will resume when their gates open.
        """
        curator = app.state.curator
        was_active = curator.store.maintenance_get("drain_active") == "1"
        curator.store.maintenance_clear("drain_active")
        curator.store.maintenance_clear("drain_deadline")
        curator.store.maintenance_clear("drain_reason")
        curator.store.maintenance_clear("drain_started_at")
        # Keep maintenance_jobs for reference, but they're no longer actively draining

        return {
            "was_active": was_active,
            "message": "Maintenance drain cancelled. New jobs can start."
        }

    # ------------------------------------------------------- notifications
    # Session reminders and job-event subscriptions (docs/MODEL_CURATOR.md
    # section 16). A new reminder answers 201; an idempotency_key that already
    # exists answers 200 with the existing row, never a duplicate.

    @app.post("/api/reminders", dependencies=auth, status_code=201)
    async def create_reminder_endpoint(request: Request) -> JSONResponse:
        body = await optional_json_body(request)
        row, created = curator.store.create_reminder(**reminder_from_body(body))
        return JSONResponse(status_code=201 if created else 200, content=row)

    @app.get("/api/reminders", dependencies=auth)
    def list_reminders_endpoint(
        status: str | None = None,
        harness: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        subscription_id: str | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        clamped = max(1, min(500, limit))
        rows = curator.store.list_reminders(
            status=status,
            harness=harness,
            session_id=session_id,
            job_id=job_id,
            subscription_id=subscription_id,
            kind=kind,
            limit=clamped,
        )
        return {"count": len(rows), "reminders": rows}

    @app.get("/api/reminders/{reminder_id}", dependencies=auth)
    def get_reminder_endpoint(reminder_id: str) -> dict[str, Any]:
        row = curator.store.get_reminder(reminder_id)
        if row is None:
            raise HTTPException(status_code=404, detail="no such reminder")
        return row

    @app.delete("/api/reminders/{reminder_id}", dependencies=auth)
    def delete_reminder_endpoint(reminder_id: str) -> dict[str, Any]:
        """Cancel a pending, queued, or failed reminder; idempotent.

        A delivering or delivered reminder answers 409: a message in flight
        or already delivered cannot be unsent.
        """
        row = curator.store.get_reminder(reminder_id)
        if row is None:
            raise HTTPException(status_code=404, detail="no such reminder")
        cancelled = curator.store.cancel_reminder(reminder_id)
        if cancelled is None:
            raise HTTPException(
                status_code=409,
                detail=f"reminder is {row['status']}; only pending, queued, or failed reminders can be cancelled",
            )
        return cancelled

    @app.post("/api/jobs/{job_id}/reminders", dependencies=auth, status_code=201)
    async def create_job_reminder_endpoint(job_id: str, request: Request) -> JSONResponse:
        """Reminder targeted at one job; the job's worktree is the preferred
        delivery cwd, resolved at send time with a stable fallback when absent."""
        if curator.job(job_id) is None:
            raise HTTPException(status_code=404, detail="no such job")
        body = await optional_json_body(request)
        kwargs = reminder_from_body(body)
        kwargs["job_id"] = job_id
        row, created = curator.store.create_reminder(**kwargs)
        return JSONResponse(status_code=201 if created else 200, content=row)

    @app.post("/api/subscriptions", dependencies=auth, status_code=201)
    async def create_subscription_endpoint(request: Request) -> dict[str, Any]:
        body = await optional_json_body(request)
        return curator.store.create_subscription(**subscription_from_body(body))

    @app.get("/api/subscriptions", dependencies=auth)
    def list_subscriptions_endpoint(
        status: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        clamped = max(1, min(500, limit))
        rows = curator.store.list_subscriptions(
            status=status, session_id=session_id, job_id=job_id, limit=clamped
        )
        return {"count": len(rows), "subscriptions": rows}

    @app.get("/api/subscriptions/{subscription_id}", dependencies=auth)
    def get_subscription_endpoint(subscription_id: str) -> dict[str, Any]:
        row = curator.store.get_subscription(subscription_id)
        if row is None:
            raise HTTPException(status_code=404, detail="no such subscription")
        return row

    @app.patch("/api/subscriptions/{subscription_id}", dependencies=auth)
    async def patch_subscription_endpoint(subscription_id: str, request: Request) -> dict[str, Any]:
        """Pause or resume a subscription; cancelling is DELETE."""
        body = await optional_json_body(request)
        unknown = sorted(set(body) - {"status"})
        if unknown:
            raise HTTPException(
                status_code=422, detail=f"unknown subscription fields: {', '.join(unknown)}"
            )
        status = _str_field(body, "status", required=True)
        if status not in ("active", "paused"):
            raise HTTPException(status_code=422, detail="status must be active or paused")
        row = curator.store.set_subscription_status(subscription_id, status)
        if row is None:
            raise HTTPException(status_code=404, detail="no such subscription")
        return row

    @app.delete("/api/subscriptions/{subscription_id}", dependencies=auth)
    def delete_subscription_endpoint(subscription_id: str) -> dict[str, Any]:
        """Cancel a subscription; idempotent for an already cancelled row."""
        row = curator.store.cancel_subscription(subscription_id)
        if row is None:
            raise HTTPException(status_code=404, detail="no such subscription")
        return row

    # ---------------------------------------------------------- session chat
    # The Curator page talks to job and operator sessions through the curator
    # (docs/MODEL_CURATOR.md section 17): list the chat-capable sessions the
    # curator already knows, read their redacted history through the harness,
    # and send messages as durable reminders the notifier thread delivers.
    # The browser never holds CURATOR_TOKEN and never reaches OpenCode itself.
    chat_rate_limiter = ChatRateLimiter()
    app.state.chat_rate_limiter = chat_rate_limiter

    def resolve_chat_or_404(session_id: str, harness: str | None) -> Any:
        """Resolve a path session id, mapping chat refusals to HTTP errors."""
        try:
            return resolve_chat_target(curator.store, session_id, harness=harness)
        except ChatError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/api/chat/sessions", dependencies=auth)
    def chat_sessions() -> dict[str, Any]:
        """Chat-capable sessions: job sessions plus active subscriptions."""
        rows = list_chat_sessions(curator.store, registered=curator.harnesses)
        return {"count": len(rows), "sessions": rows}

    @app.get("/api/chat/sessions/{session_id}/messages", dependencies=auth)
    def chat_session_messages(
        session_id: str,
        limit: int = CHAT_MESSAGES_LIMIT_DEFAULT,
        harness: str | None = None,
    ) -> dict[str, Any]:
        """Recent turn history for one known session, redacted and bounded.

        Read through the harness client (OpenCode message API, or the PI
        session files). Reasoning parts and tool inputs/outputs never leave:
        tool parts are reduced to name and status, text is redacted with the
        API layer's secret patterns and truncated.
        """
        target = resolve_chat_or_404(session_id, harness)
        client = curator.harness_for(target.harness)
        if client is None:
            raise HTTPException(
                status_code=503, detail=f"no harness client registered for {target.harness!r}"
            )
        read = getattr(client, "recent_messages", None)
        if not callable(read):
            raise HTTPException(
                status_code=501, detail=f"harness {target.harness!r} cannot read session messages"
            )
        clamped = max(1, min(CHAT_MESSAGES_LIMIT_MAX, limit))
        try:
            rows = read(target.session_id, cwd=target.cwd, limit=clamped)
        except Exception as exc:
            # A harness the operator can still reach usually degrades to an
            # empty list inside the client; this is the hard-failure path.
            log.warning("chat history read for %s failed: %s", target.session_id, str(exc)[:200])
            raise HTTPException(
                status_code=502, detail="harness is not reachable; try again shortly"
            ) from exc
        messages = sanitize_messages(rows if isinstance(rows, list) else [])
        return {
            "session_id": target.session_id,
            "harness": target.harness,
            "job_id": target.job_id,
            "count": len(messages),
            "messages": messages,
        }

    # Fields a chat message may set. ``harness`` disambiguates a session id
    # that matches several harnesses; it is a selector, not a reminder field.
    CHAT_MESSAGE_FIELDS = {
        "text", "delivery", "resume", "description", "idempotency_key",
        "created_by", "requested_by", "harness",
    }

    @app.post("/api/chat/sessions/{session_id}/messages", dependencies=auth, status_code=201)
    async def chat_send_message(session_id: str, request: Request) -> JSONResponse:
        """Send one chat message to a known session through the reminder thread.

        The message is a durable reminder due now (source ``api``, metadata
        channel ``chat``): the notifier delivers it with the session's own
        delivery semantics, retries it on failure, and parks PI messages as
        queued until PI grows a live injection. An ``idempotency_key`` makes a
        retried POST return the existing reminder instead of duplicating it.
        """
        body = await optional_json_body(request)
        unknown = sorted(set(body) - CHAT_MESSAGE_FIELDS)
        if unknown:
            raise HTTPException(
                status_code=422, detail=f"unknown chat message fields: {', '.join(unknown)}"
            )
        harness_hint = _str_field(body, "harness") or None
        if harness_hint is not None and harness_hint not in REMINDER_HARNESSES:
            raise HTTPException(
                status_code=422,
                detail=f"harness must be one of: {', '.join(REMINDER_HARNESSES)}",
            )
        target = resolve_chat_or_404(session_id, harness_hint)
        text = _str_field(body, "text", required=True)
        if len(text) > CHAT_MAX_MESSAGE_CHARS:
            raise HTTPException(
                status_code=422, detail=f"text is bounded to {CHAT_MAX_MESSAGE_CHARS} characters"
            )
        delivery = _str_field(body, "delivery", default="queue") or "queue"
        if delivery not in REMINDER_DELIVERIES:
            raise HTTPException(
                status_code=422, detail=f"delivery must be one of: {', '.join(REMINDER_DELIVERIES)}"
            )
        resume = _bool_field(body, "resume", True)
        description = (
            _str_field(body, "description", default="Curator chat message")
            or "Curator chat message"
        )
        if len(description) > CHAT_MAX_DESCRIPTION_CHARS:
            raise HTTPException(
                status_code=422,
                detail=f"description is bounded to {CHAT_MAX_DESCRIPTION_CHARS} characters",
            )
        idempotency_key = _str_field(body, "idempotency_key") or None
        if idempotency_key is not None and len(idempotency_key) > CHAT_MAX_IDEMPOTENCY_KEY_CHARS:
            raise HTTPException(
                status_code=422,
                detail=f"idempotency_key is bounded to {CHAT_MAX_IDEMPOTENCY_KEY_CHARS} characters",
            )
        created_by = _str_field(body, "created_by") or _str_field(body, "requested_by") or "chat"
        rate_key = f"{target.harness}:{target.session_id}"
        if not chat_rate_limiter.allow(rate_key):
            retry_after = chat_rate_limiter.retry_after_s(rate_key)
            raise HTTPException(
                status_code=429,
                detail=f"chat rate limit reached for this session; retry in about {retry_after:.0f}s",
            )
        row, created = curator.store.create_reminder(
            harness=target.harness,
            session_id=target.session_id,
            text=text,
            due_at=utc_now_iso(),
            cwd=target.cwd,
            job_id=target.job_id,
            description=description,
            metadata={"channel": "chat", "origin": "http"},
            delivery=delivery,
            resume=resume,
            idempotency_key=idempotency_key,
            source="api",
            created_by=created_by[:64],
        )
        return JSONResponse(
            status_code=201 if created else 200,
            content={
                "reminder": row,
                "session": {
                    "harness": target.harness,
                    "session_id": target.session_id,
                    "cwd": target.cwd,
                    "job_id": target.job_id,
                },
                "delivery": {
                    "mode": delivery,
                    "via": "reminder thread",
                    "note": "the notifier delivers due reminders on its next tick",
                },
            },
        )

    @app.get("/api/chat/sessions/{session_id}/events", dependencies=auth)
    def chat_session_events(
        session_id: str,
        after: int = 0,
        limit: int | None = None,
        harness: str | None = None,
    ) -> dict[str, Any]:
        """Job events for a chat session bound to a job (heartbeat-free).

        A session without a job (a pure operator session) answers with an
        empty window and a note: it receives job-event notifications through
        its subscription, not through this endpoint.
        """
        target = resolve_chat_or_404(session_id, harness)
        if not target.job_id:
            return {
                "session_id": target.session_id,
                "harness": target.harness,
                "job_id": None,
                "count": 0,
                "events": [],
                "next_after": max(0, after),
                "total_events": 0,
                "omitted_heartbeats": 0,
                "note": "this session is not bound to a job",
            }
        clamped = None if limit is None else max(1, min(500, limit))
        window = curator.store.event_window(
            target.job_id, max(0, after), limit=clamped, hide_heartbeats=True
        )
        return {
            "session_id": target.session_id,
            "harness": target.harness,
            "job_id": target.job_id,
            **window,
        }

    @app.post("/api/task-files", dependencies=auth, status_code=201)
    async def register_task_file_endpoint(request: Request) -> dict[str, Any]:
        body = await optional_json_body(request)
        raw_path = _str_field(body, "path", required=True)
        roots = worktree_roots()
        if not roots:
            raise HTTPException(status_code=403, detail="job submission is off: set CURATOR_WORKTREE_ROOTS")
        md_path = Path(raw_path).expanduser().resolve()
        if not md_path.is_file():
            raise HTTPException(status_code=422, detail="path is not a file the curator can see")
        if not _inside(md_path, roots):
            raise HTTPException(status_code=403, detail="path is outside CURATOR_WORKTREE_ROOTS")
        raw_repo = _str_field(body, "repo_root")
        repo_root = Path(raw_repo).expanduser().resolve() if raw_repo else md_path.parent.parent
        if not (repo_root / ".git").exists():
            # Walk up to find git root inside CURATOR_WORKTREE_ROOTS
            for parent in [md_path.parent, *md_path.parents]:
                if (parent / ".git").exists() and _inside(parent, roots):
                    repo_root = parent
                    break
        if not repo_root.is_dir() or not _inside(repo_root, roots):
            raise HTTPException(status_code=422, detail="repo_root must be a directory inside CURATOR_WORKTREE_ROOTS")
        privacy = _str_field(body, "privacy", default="dev") or "dev"
        if privacy not in PRIVACY_VALUES:
            raise HTTPException(status_code=422, detail="privacy must be private (local models) or dev")
        kind = _str_field(body, "kind", default="backend_agentic") or "backend_agentic"
        harness = _str_field(body, "harness", default="opencode") or "opencode"
        model = _str_field(body, "model") or None
        lane = _int_field(body, "lane", 3, 0, 9)
        priority = _int_field(body, "priority", 3, 0, 9)
        max_concurrent = _int_field(body, "max_concurrent", 2, 1, 8) or 2
        enabled = _bool_field(body, "enabled", True)
        worktree_prefix = _str_field(body, "worktree_prefix") or None
        row = register_task_file(
            curator.store,
            path=str(md_path),
            repo_root=str(repo_root),
            worktree_prefix=worktree_prefix,
            privacy=privacy,
            kind=kind,
            harness=harness,
            model=model,
            lane=lane,
            priority=priority,
            max_concurrent=max_concurrent,
            enabled=enabled,
        )
        tick_res = await run_in_threadpool(tick_task_file, curator.store, str(row["id"]), submit_job_payload)
        updated = curator.store.fetchone("SELECT * FROM task_files WHERE id=?", (row["id"],))
        return {
            "task_file": summarize_task_file(curator.store, dict(updated)) if updated else row,
            "tick": tick_res,
        }

    @app.get("/api/task-files", dependencies=auth)
    def list_task_files_endpoint() -> dict[str, Any]:
        rows = curator.store.fetchall("SELECT * FROM task_files ORDER BY created_at ASC")
        files = [summarize_task_file(curator.store, dict(r)) for r in rows]
        return {"count": len(files), "task_files": files}

    @app.get("/api/task-files/{task_file_id}", dependencies=auth)
    def get_task_file_endpoint(task_file_id: str) -> dict[str, Any]:
        row = curator.store.fetchone("SELECT * FROM task_files WHERE id=?", (task_file_id,))
        if row is None:
            raise HTTPException(status_code=404, detail="no such task file")
        items = [
            dict(r)
            for r in curator.store.fetchall(
                "SELECT id, task_key, title, status, job_id, worktree, retries, last_reason, created_at, updated_at FROM task_file_items WHERE task_file_id=? ORDER BY created_at ASC",
                (task_file_id,),
            )
        ]
        return {"task_file": summarize_task_file(curator.store, dict(row)), "items": items}

    @app.patch("/api/task-files/{task_file_id}", dependencies=auth)
    async def patch_task_file_endpoint(task_file_id: str, request: Request) -> dict[str, Any]:
        row = curator.store.fetchone("SELECT * FROM task_files WHERE id=?", (task_file_id,))
        if row is None:
            raise HTTPException(status_code=404, detail="no such task file")
        body = await optional_json_body(request)
        updates: list[str] = []
        params: list[Any] = []
        if "enabled" in body:
            updates.append("enabled=?")
            params.append(1 if _bool_field(body, "enabled", True) else 0)
        if "max_concurrent" in body:
            mc = _int_field(body, "max_concurrent", 2, 1, 8)
            updates.append("max_concurrent=?")
            params.append(mc)
        if "model" in body:
            updates.append("model=?")
            params.append(_str_field(body, "model") or None)
        if updates:
            updates.append("updated_at=?")
            params.append(utc_now_iso())
            params.append(task_file_id)
            curator.store.execute(f"UPDATE task_files SET {','.join(updates)} WHERE id=?", tuple(params))
        fresh = curator.store.fetchone("SELECT * FROM task_files WHERE id=?", (task_file_id,))
        return {"task_file": summarize_task_file(curator.store, dict(fresh))}

    @app.patch("/api/task-files/{task_file_id}/items/{item_id}", dependencies=auth)
    async def patch_task_file_item_endpoint(task_file_id: str, item_id: str, request: Request) -> dict[str, Any]:
        body = await optional_json_body(request)
        status = _str_field(body, "status") or None
        job_id = _str_field(body, "job_id") or None
        if status is None and job_id is None:
            raise HTTPException(status_code=422, detail="give status, job_id, or both")
        if status is not None and status not in ITEM_STATUSES:
            raise HTTPException(status_code=422, detail=f"status must be one of: {', '.join(sorted(ITEM_STATUSES))}")
        if job_id is not None and curator.store.fetchone("SELECT 1 FROM jobs WHERE id=?", (job_id,)) is None:
            raise HTTPException(status_code=422, detail="no such job")
        item = set_task_file_item(curator.store, task_file_id, item_id, status=status, job_id=job_id)
        if item is None:
            raise HTTPException(status_code=404, detail="no such task file item")
        return {"item": item}

    @app.post("/api/task-files/{task_file_id}/tick", dependencies=auth)
    async def tick_task_file_endpoint(task_file_id: str, request: Request) -> dict[str, Any]:
        body = await optional_json_body(request)
        retry_failed = _bool_field(body, "retry_failed", False)
        return await run_in_threadpool(
            tick_task_file, curator.store, task_file_id, submit_job_payload, retry_failed=retry_failed
        )

    @app.delete("/api/task-files/{task_file_id}", dependencies=auth)
    def delete_task_file_endpoint(task_file_id: str) -> dict[str, Any]:
        row = curator.store.fetchone("SELECT id FROM task_files WHERE id=?", (task_file_id,))
        if row is None:
            raise HTTPException(status_code=404, detail="no such task file")
        curator.store.execute("DELETE FROM task_file_items WHERE task_file_id=?", (task_file_id,))
        curator.store.execute("DELETE FROM task_files WHERE id=?", (task_file_id,))
        return {"deleted": task_file_id}

    @app.exception_handler(KeyError)
    async def missing(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"not found: {exc}"})

    return app


def _log_memory_and_exit(signum: int | None = None, frame: Any | None = None) -> None:
    """Log memory usage and exit code on shutdown."""
    import resource
    import sys
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # maxrss is in KB on Linux
        max_rss_kb = usage.ru_maxrss
        log.info("curator server shutdown: max_rss=%d KB (%.1f MB), signum=%s",
                 max_rss_kb, max_rss_kb / 1024.0, signum)
    except Exception:
        log.exception("failed to log memory usage on shutdown")
    if signum is not None:
        sys.exit(128 + signum)


def serve(host: str | None = None, port: int | None = None, store: Store | None = None) -> None:
    """Run the service with uvicorn (single process: SQLite is the state)."""
    import uvicorn

    app = create_app(store=store)
    uvicorn.run(
        app,
        host=host or os.environ.get("CURATOR_HOST", DEFAULT_HOST),
        port=int(port or os.environ.get("CURATOR_PORT", DEFAULT_PORT)),
        log_level="info",
    )
    # Normal exit - uvicorn handles SIGTERM gracefully, lifespan shutdown runs
    _log_memory_and_exit(signum=signal.SIGTERM)
