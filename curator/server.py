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

import csv
import heapq
import hmac
import io
import itertools
import json
import logging
import os
import random
import re
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__, going_live, landing, leftovers, look_back, plan_work, self_recovery
from .api import (
    HARNESS_NAMES,
    HARNESS_REGISTRY,
    LOG_TAIL_DEFAULT,
    OVERVIEW_DEFAULT_LIMIT,
    PROBE_TIERS,
    TITLE_MAX_CHARS,
    CuratorAPI,
    LocalProbeBusy,
    RejectionReasonRequired,
    RunRequest,
    _redact_line,
    default_probe_executor,
    job_artifact_dir,
    make_harness_launcher,
    subscription_harness_allowed,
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
from .claude_client import ClaudeCodeClient
from .codex_client import CodexClient
from .harness import OpenCodeClient
from .history_reader import IMPORTED_HARNESSES, find_harness_session
from .notifier import KNOWN_EVENT_NAMES, build_notifier
from .pi_client import PiClient
from .pi_first import PiFirst
from .policy import NOT_A_CHAT_MODEL, Constraints, is_chat_model, is_denied, route_vision_caveat
from .probes import DIRECT_PROBE_MAX_CONCURRENT
from .reviewer import MAX_AI_FIXUP_ROUNDS, select_reviewer_route, write_fixup_brief
from .router import MAX_COOLDOWN_S
from .scheduler import DISPATCH_RESCAN_S, JobDispatcher, urgency
from .scoring import TRACK_WINDOW_DAYS, job_track_record, strength_rank, track_reference
from .sessions import interrupt_leftovers
from .shrink import reclaim_at_start, shrink_pass
from .store import (
    MAX_REMINDER_METADATA_BYTES,
    MAX_REMINDER_TEXT_CHARS,
    MAX_REPEAT_S,
    MIN_REPEAT_S,
    REMINDER_DELIVERIES,
    REMINDER_HARNESSES,
    SUBSCRIPTION_DELIVERIES,
    Store,
    StoreError,
    epoch_to_iso,
    iso_to_epoch,
    new_id,
    utc_now_iso,
)
from .supervisor import TERMINAL_STATES, resolve_step_size
from .task_files import (
    ITEM_STATUSES,
    migrate_retry_exhausted_items,
    register_task_file,
    set_task_file_item,
    summarize_task_file,
    tick_all_task_files,
    tick_task_file,
)
from .watching import hints_for_job_page, watch_running_jobs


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
    "title", "plan_item", "base_sha",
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


# How often a job may end through the curator's own fault before it stays failed.
CRASHED_TRIES = 3

JobRunner = Callable[[CuratorAPI, RunRequest, str], Any]

# Body of POST /api/jobs/{job_id}/review. Pydantic refuses other decisions and
# notes longer than 500 characters with a 422.
class ReviewRequest(BaseModel):
    decision: Literal["accepted", "accepted_with_fixes", "rejected"]
    note: str = Field(default="", max_length=500)


# Body of POST /api/jobs/{job_id}/continue: optional extra instructions for
# the follow-up job that goes on in the rejected job's worktree.
class ContinueRequest(BaseModel):
    instructions: str = Field(default="", max_length=4000)


class LessonRequest(BaseModel):
    problem: str | None = Field(default=None, max_length=300)
    advice: str | None = Field(default=None, max_length=300)
    project: str | None = Field(default=None, max_length=60)
    state: str | None = Field(default=None, max_length=20)


class AIReviewRequest(BaseModel):
    auto_fixup: bool = True


# ---------------------------------------------------------- maintenance
# Maintenance mode: drain, status, cancel. State lives in the database so
# a restart does not lose it. The auth rules match the other write endpoints.

class MaintenanceDrainRequest(BaseModel):
    minutes: int = Field(ge=1, le=1440, default=10)
    reason: str = Field(default="maintenance drain", max_length=200)
    after_restart: Literal["resume", "stay"] = "resume"


# Code review API models
class CommentCreate(BaseModel):
    author_kind: Literal["person", "ai"] = "person"
    path: str = ""  # empty for general comments
    side: Literal["old", "new"] = "new"
    line: int | None = Field(default=None, ge=0)  # single line
    start_line: int | None = Field(default=None, ge=0)  # range start
    end_line: int | None = Field(default=None, ge=0)  # range end
    body: str = Field(min_length=1, max_length=5000)
    author: str = Field(min_length=1, max_length=256)
    severity: Literal["high", "medium", "low"] | None = None
    head_sha: str = ""
    suggestion: str | None = Field(default=None, max_length=5000)


class CommentUpdate(BaseModel):
    body: str | None = Field(default=None, min_length=1, max_length=5000)
    side: Literal["old", "new"] | None = None
    line: int | None = Field(default=None, ge=0)
    start_line: int | None = Field(default=None, ge=0)
    end_line: int | None = Field(default=None, ge=0)
    author: str | None = Field(default=None, min_length=1, max_length=256)
    severity: Literal["high", "medium", "low"] | None = None
    resolved: bool | None = None
    suggestion: str | None = Field(default=None, max_length=5000)
    draft: bool | None = None


class VerdictRequest(BaseModel):
    verdict: Literal["approve", "send_back", "disapprove", "comment"]
    body: str = Field(default="", max_length=5000)
    head_sha: str = Field(min_length=1)  # required for stale check
    author: str = Field(min_length=1, max_length=256)
    idempotency_key: str = Field(min_length=1, max_length=128)


class EditFileRequest(BaseModel):
    path: str
    content: str | None = None  # null = delete
    blob_sha: str | None = None  # null = create new
    new_path: str | None = None  # optional rename target


class EditsRequest(BaseModel):
    files: list[EditFileRequest]
    message: str = Field(min_length=1, max_length=200)
    head_sha: str = Field(min_length=1)
    author: str = Field(min_length=1, max_length=256)
    idempotency_key: str = Field(min_length=1, max_length=128)


_idempotency_lock = threading.Lock()


def worktree_roots() -> list[Path]:
    """Directories a submitted job may work in (CURATOR_WORKTREE_ROOTS)."""
    raw = os.environ.get("CURATOR_WORKTREE_ROOTS", "")
    return [Path(part).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip()]


def history_roots() -> list[Path]:
    """Directories whose harness sessions may be listed and read.

    Worktree roots always qualify; the operator may add extra folders
    (for example a shared project checkout) with CURATOR_HISTORY_FOLDERS,
    a pathsep-separated list. Both come from the environment only.
    """
    roots = worktree_roots()
    raw = os.environ.get("CURATOR_HISTORY_FOLDERS", "")
    roots.extend(Path(part).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip())
    return roots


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
    # Free models first: a subscription or paid harness is never chosen unless
    # the operator named it in CURATOR_SUBSCRIPTION_HARNESSES. Refuse at the
    # gate so a job can never be queued onto a paid harness by accident.
    if not subscription_harness_allowed(harness):
        raise HTTPException(
            status_code=422,
            detail=(
                f"harness {harness!r} uses a subscription or paid key; set "
                "CURATOR_SUBSCRIPTION_HARNESSES to allow it"
            ),
        )
    # Only harnesses with a job client can run jobs.
    info = HARNESS_REGISTRY.get(harness)
    if info is not None and not info.can_run_job:
        allowed = ", ".join(n for n, i in HARNESS_REGISTRY.items() if i.can_run_job)
        raise HTTPException(
            status_code=422,
            detail=(
                f"harness {harness!r} cannot run jobs; only {allowed} are job-capable"
            ),
        )

    raw_title = body.get("title")
    if raw_title is not None and not isinstance(raw_title, str):
        raise HTTPException(status_code=422, detail="title must be a string")
    raw_plan_item = body.get("plan_item")
    if raw_plan_item is not None and not isinstance(raw_plan_item, str):
        raise HTTPException(status_code=422, detail="plan_item must be a string")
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
        confinement_note = (
            "\n\nYou may write only inside this job's worktree folder. "
            "Put packages in this folder's own .venv or node_modules; "
            "a refused write outside the worktree is not fatal, so do not end the job because of it.\n"
        )
        if "You may write only inside this job's worktree folder." not in brief_text:
            brief_text = brief_text.rstrip() + confinement_note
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

    # Resolve base_sha: use explicit value from body, or resolve from worktree HEAD
    explicit_base_sha = body.get("base_sha")
    if explicit_base_sha is not None:
        if not isinstance(explicit_base_sha, str) or not explicit_base_sha.strip():
            raise HTTPException(status_code=422, detail="base_sha must be a non-empty string if provided")
        base_sha = explicit_base_sha.strip()
    else:
        # Resolve from worktree HEAD; if the worktree has no git repo, base_sha stays None
        # so the job can be created without an explicit base (resolved later from the model's HEAD).
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(worktree),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=10,
            )
        except subprocess.TimeoutExpired as e:
            raise HTTPException(status_code=504, detail="base_sha resolution timed out") from e
        except FileNotFoundError as e:
            raise HTTPException(status_code=500, detail="git command not found for base_sha resolution") from e
        base_sha = result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None

    # Validate explicit base_sha only: commit existence and ancestry checks
    # must not apply to HEAD-resolved values (test worktrees may have no commits).
    if explicit_base_sha is not None:
        base_sha_stripped = explicit_base_sha.strip()
        # Check the explicit base_sha names a real commit
        base_exists = subprocess.run(
            ["git", "cat-file", "-e", f"{base_sha_stripped}^{{commit}}"],
            cwd=str(worktree), capture_output=True, text=True, errors="replace", timeout=10,
        )
        if base_exists.returncode != 0:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"base_sha {base_sha_stripped[:12]} is not a commit in worktree {worktree}: "
                    "it must name an existing commit before the job is queued"
                ),
            )
        # Check the explicit base_sha is an ancestor of HEAD
        base_ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", base_sha_stripped, "HEAD"],
            cwd=str(worktree), capture_output=True, text=True, errors="replace", timeout=10,
        )
        if base_ancestor.returncode != 0:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"base_sha {base_sha_stripped[:12]} is not an ancestor of HEAD in worktree {worktree}: "
                    "the base must be a commit the branch descends from"
                ),
            )
    else:
        base_sha_stripped = base_sha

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
        plan_item=" ".join(raw_plan_item.split())[:500] if isinstance(raw_plan_item, str) else None,
        base_sha=base_sha,
    )


def harness_job_runner(curator: CuratorAPI, request: RunRequest, job_id: str) -> Any:
    """Run one submitted job the way ``python -m curator run`` does.

    The launcher binds this job's worktree log path. Parallel jobs run
    beside each other, so each job installs its own launcher on the
    supervisor instead of replacing a shared one mid-run.
    """
    worker_cmd = os.environ.get("CURATOR_WORKER_COMMAND", "").strip()
    if worker_cmd:
        return _fake_worker_runner(curator, request, job_id, worker_cmd)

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


def _fake_worker_runner(curator: CuratorAPI, request: RunRequest, job_id: str, worker_cmd: str) -> dict[str, Any]:
    """Minimal fake worker for maintenance drain tests.

    Runs CURATOR_WORKER_COMMAND in the worktree as its own process group and
    records an attempt row so stop_for_maintenance can find and stop it.
    """
    import shlex
    import subprocess

    from .store import epoch_to_iso, new_id, utc_now_iso

    job = curator.job(job_id) or {}
    worktree = str(job.get("worktree") or request.worktree)
    log_dir = job_artifact_dir(job_id) / "attempts"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "fake-worker.log"
    attempt_id = new_id("attempt")
    started = time.time()
    curator.store.execute("UPDATE jobs SET state='running', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(
            shlex.split(worker_cmd),
            cwd=worktree,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "CURATOR_JOB_ID": job_id, "CURATOR_ATTEMPT_ID": attempt_id},
        )
        pgid = proc.pid
        with suppress(Exception):
            pgid = os.getpgid(proc.pid)
        curator.store.execute(
            "INSERT INTO attempts (id, job_id, selection_id, route_id, account_id, org, attempt_number,"
            " transport_retry, stall_restart, session_id, process_group, fencing_token, started_at, ended_at,"
            " exit_code, error_class, result_class, cost_microusd)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                attempt_id, job_id, None, "fake", None, None, 1, 0, 0, f"fake-{job_id}", str(pgid), None,
                epoch_to_iso(started), None, None, None, "running", 0,
            ),
        )
        rc = proc.wait()
    # If maintenance stop already finalized the job, don't overwrite it.
    row = curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    state = str(row["state"]) if row else ""
    if state in ("queued",) and curator.store.fetchone(
        "SELECT 1 FROM job_events WHERE job_id=? AND type='MAINTENANCE_INTERRUPTED' LIMIT 1", (job_id,)
    ):
        return {"status": "queued", "maintenance_stop": True}
    # Normal fake completion: mark done.
    curator.store.execute(
        "UPDATE attempts SET ended_at=?, exit_code=?, result_class=? WHERE id=? AND ended_at IS NULL",
        (utc_now_iso(), rc, "ok" if rc == 0 else "error", attempt_id),
    )
    if rc == 0:
        curator.store.execute("UPDATE jobs SET state='done', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
        return {"status": "done"}
    curator.store.execute("UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
    return {"status": "failed", "exit_code": rc}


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


def maintenance_startup(store: Store | None = None) -> dict[str, Any]:
    """Apply drain after_restart policy on startup.

    "stay" stays until a person cancels it. "resume" ends with the restart.
    No worker processes survive a restart, so there is nothing to stop here.
    """
    if store is None:
        store = Store()
    drain_active = store.maintenance_get("drain_active") == "1"
    if not drain_active:
        return {"was_draining": False}
    after_restart = store.maintenance_get("drain_after_restart") or "resume"
    if after_restart == "resume":
        store.maintenance_clear("drain_active")
        store.maintenance_clear("drain_deadline")
        store.maintenance_clear("drain_reason")
        store.maintenance_clear("drain_started_at")
        store.maintenance_clear("drain_after_restart")
        return {"was_draining": True, "after_restart": "resume", "drain_cleared": True}
    # stay: keep drain active until a person cancels it.
    return {"was_draining": True, "after_restart": "stay", "drain_cleared": False}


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
        # not fall back to shelling out to the CLI. A job runs in PI where its
        # model allows that and in OpenCode otherwise (pi_first.py).
        harness, pi, store = OpenCodeClient(), PiClient(), store or Store()
        harnesses: dict[str, Any] = {"opencode": PiFirst(harness, pi, store), "pi": pi}
        if subscription_harness_allowed("claude_code"):
            harnesses["claude_code"] = ClaudeCodeClient()
        if subscription_harness_allowed("codex"):
            harnesses["codex"] = CodexClient()
        curator = CuratorAPI(
            store,
            harness=harness,
            harnesses=harnesses,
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
        if shrunk := reclaim_at_start(curator.store):
            log.info("curator start shrank the database: %s", shrunk)
        if left := curator.store.release_all_review_locks():
            log.info("curator start: %d reviews were cut off and can begin again", left)
        # Handle maintenance drain on startup: if a drain was active, complete it
        maintenance_startup(curator.store)

        # One-time revival: items auto-failed only by retry exhaustion under
        # the old capped policy go back to pending so the new unlimited
        # cooldown retry keeps them running. Cancelled items stay stopped.
        try:
            revived = migrate_retry_exhausted_items(curator.store)
            if revived.get("converted"):
                log.info("task-files startup revival: %s", revived)
        except Exception:
            log.exception("task-files startup revival failed")

        resume_interrupted()
        stop_sweep = threading.Event()
        threading.Thread(target=end_leftover_sessions, name="curator-leftover-sessions", daemon=True).start()

        interval = int(os.environ.get("CURATOR_SWEEP_S") or 0)
        if interval > 0:
            threading.Thread(
                target=sweep_loop, args=(stop_sweep, interval), name="curator-sweep", daemon=True
            ).start()
            # Its own thread: a slow provider must not hold up the sweep.
            threading.Thread(
                target=recovery_loop, args=(stop_sweep, RECOVERY_POLL_S), name="curator-recovery", daemon=True
            ).start()
        watchdog_s = int(os.environ.get("CURATOR_WATCHDOG_S") or 5)
        if watchdog_s > 0:
            threading.Thread(
                target=watchdog_loop, args=(stop_sweep, watchdog_s), name="curator-watchdog", daemon=True
            ).start()
        # Commands a job left running keep a processor core busy for days.
        leftovers_s = float(os.environ.get("CURATOR_LEFTOVERS_S") or 30)
        if leftovers_s > 0:
            threading.Thread(
                target=leftovers.sweep_loop, args=(stop_sweep, leftovers_once, leftovers_s),
                name="curator-leftovers", daemon=True,
            ).start()
        if landing.repositories():
            threading.Thread(
                target=landing_loop, args=(stop_sweep, 30.0), name="curator-landing", daemon=True
            ).start()
            threading.Thread(
                target=going_live_loop, args=(stop_sweep, 30.0), name="curator-going-live", daemon=True
            ).start()
            threading.Thread(
                target=plan_loop, args=(stop_sweep, 30.0), name="curator-plan", daemon=True
            ).start()
            threading.Thread(
                target=look_back_loop, args=(stop_sweep, 60.0), name="curator-look-back", daemon=True
            ).start()
        # Maintenance drain loop: its own thread (not the watchdog). At the
        # deadline it stops each running job through stop_for_maintenance.
        threading.Thread(
            target=maintenance_loop, args=(stop_sweep, 1.0), name="curator-maintenance", daemon=True
        ).start()
        helper_s = float(os.environ.get("CURATOR_HELPER_S") or 60)
        if helper_s > 0:
            threading.Thread(
                target=helper_loop, args=(stop_sweep, helper_s), name="curator-helper", daemon=True
            ).start()
        # Asks closed free models again, so that no guessed cooldown keeps one out.
        avail_s = int(os.environ.get("CURATOR_AVAILABILITY_S", "60") or 0)
        if avail_s > 0:
            threading.Thread(
                target=availability_loop, args=(stop_sweep, avail_s), name="curator-availability", daemon=True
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
            # Shutdown: stop every running job for maintenance, in parallel,
            # with a total time limit. Plain SIGTERM must save work too.
            # Nothing new starts while the running jobs are being stopped.
            stop_sweep.set()
            jobs_pool.shutdown(wait=False)
            drain_timeout = float(os.environ.get("CURATOR_DRAIN_TIMEOUT_S", "30") or 30)
            deadline = time.time() + max(1.0, drain_timeout)
            running = [
                str(row["id"])
                for row in curator.store.fetchall(
                    "SELECT id FROM jobs WHERE state IN ('running','cancelling','paused_checking','starting','stopping_maintenance')"
                    " ORDER BY created_at ASC"
                )
            ]
            if running:
                threads: list[threading.Thread] = []
                for job_id in running:
                    t = threading.Thread(
                        target=curator.supervisor.stop_for_maintenance,
                        args=(job_id, deadline),
                        name=f"drain-stop-{job_id}",
                        daemon=True,
                    )
                    t.start()
                    threads.append(t)
                for t in threads:
                    remaining = max(0.0, deadline - time.time())
                    t.join(timeout=remaining)

            # "resume" ends with the restart; "stay" stays until a person cancels it.
            drain_active = curator.store.maintenance_get("drain_active") == "1"
            after_restart = curator.store.maintenance_get("drain_after_restart") or "resume"
            if drain_active and after_restart == "resume":
                curator.store.maintenance_clear("drain_active")
                curator.store.maintenance_clear("drain_deadline")
                curator.store.maintenance_clear("drain_reason")
                curator.store.maintenance_clear("drain_started_at")
                curator.store.maintenance_clear("drain_after_restart")

            rest = max(0.0, deadline - time.time())
            jobs_pool.shutdown(wait=True, timeout=rest)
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
    # The watchdog kicks only jobs the dispatcher does not hold any more:
    # a tracked job waits on its gates and the rescan starts it when a route
    # frees, an untracked one would sit queued forever.
    curator.supervisor.dispatcher_tracks = jobs_pool.tracks
    pending: set[str] = set()
    pending_lock = threading.Lock()
    # One continuation per rejected job, even when two presses race.
    continue_lock = threading.Lock()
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

    def queue_fixup(job: dict[str, Any], brief_path: str, fixup_round: int, requested_by: str = "", model: str | None = None) -> None:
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
            lane=urgency(job.get("lane")),
            priority=urgency(job.get("priority")),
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
            # Named only after a diagnosis: the model that found the cause goes first.
            model=model,
        )
        job_id = job["id"]
        # A new verdict means a new brief: reset the step and the findings
        # index so every finding in the new brief is handed over from the start.
        # Progress inside one brief stays on step (advanced by the supervisor).
        from ._brief_utils import count_numbered_points

        total_findings = count_numbered_points(brief_path)
        # Clear any stale index when the new brief carries no numbered points so
        # the supervisor cannot treat it as a continuation of a previous brief.
        findings_json = (
            json.dumps({"total": total_findings, "handled": 0})
            if total_findings > 0
            else None
        )
        curator.store.execute(
            "UPDATE jobs SET brief_path=?, state='queued', step=1, findings_json=?, updated_at=? WHERE id=?",
            (brief_path, findings_json, utc_now_iso(), job_id),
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
        # Don't start AI reviews during maintenance drain
        if is_drain_active():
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

    resume_columns = (
        "j.id, j.worktree, j.brief_path, j.kind, j.lane, j.priority, j.privacy, j.requested_by, j.requested_model,"
        " j.min_context, j.needs_vision, j.small_fix, j.owner_scope, j.harness, j.created_at"
    )

    def queue_again(row: dict[str, Any], reason: str, *, first: bool = False) -> bool:
        """Put an interrupted job back in the waiting pool, never fake-running.

        It waits for its capacity gates like any fresh submission and keeps
        its original age.
        """
        job_id = str(row["id"])
        if not Path(row["worktree"]).is_dir() or not Path(row["brief_path"]).is_file():
            # The reason first, then the state, as for a crash.
            curator.supervisor.emit(job_id, "FAILED", {"job_id": job_id, "reason": "worktree or brief gone after a restart"})
            curator.store.execute("UPDATE jobs SET state='failed' WHERE id=?", (job_id,))
            return False
        run = request_from_row(row)
        curator.store.execute("UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
        is_local, group = classify_job(curator, run)
        groups = eligible_groups(curator, run)
        created_at = iso_to_epoch(row["created_at"]) if row.get("created_at") else time.time()
        curator.supervisor.emit(job_id, "RESUMED", {"job_id": job_id, "reason": reason})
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
            resumed=first,
        )
        return True

    def reopen_crashed() -> None:
        """Queue again what ended in the last day only because the curator itself broke.

        An update once needed a setting nobody had: two jobs with good work ended as failed and
        stayed so after the repair. A start is when a repaired version arrives. Not more than
        CRASHED_TRIES times, and not when another job has the worktree by now.
        """
        since = epoch_to_iso(time.time() - 86400.0)
        for row in curator.store.fetchall(
            "SELECT id, worktree FROM jobs WHERE state='failed' AND updated_at>=? ORDER BY created_at", (since,)
        ):
            job_id = str(row["id"])
            ends = curator.store.fetchall(
                "SELECT payload_json FROM job_events WHERE job_id=? AND type='FAILED' ORDER BY rowid DESC", (job_id,)
            )
            crashed = [json.loads(end["payload_json"] or "{}").get("reason") == "crashed" for end in ends]
            if not crashed or not crashed[0] or sum(crashed) >= CRASHED_TRIES:
                continue
            taken = curator.store.fetchone(
                "SELECT id FROM jobs WHERE worktree=? AND id<>? AND created_at>"
                "(SELECT created_at FROM jobs WHERE id=?) LIMIT 1",
                (row["worktree"], job_id, job_id),
            )
            if taken is not None:
                continue
            curator.store.execute(
                "UPDATE jobs SET state='queued', updated_at=? WHERE id=? AND state='failed'", (utc_now_iso(), job_id)
            )
            curator.supervisor.emit(job_id, "CRASHED_JOB_REOPENED", {"job_id": job_id, "crashes": sum(crashed)})

    def resume_interrupted() -> list[str]:
        """Queue again the jobs a restart cut off.

        Jobs run in this process only, so after a restart no job is running:
        a job still marked requested, queued, or running was interrupted and
        would stay that way forever, and its route leases would block the next
        job until they expired. The leases are dropped and each job goes back
        to the queue: first the ones a drain stopped, in their old order, then
        the others. A job that finished before the drain stopped it stays done.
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
        # Every other open attempt lost its process too. It ended with the last thing its job recorded before
        # the next attempt began; left open, it would count as work until today.
        curator.store.execute(
            "UPDATE attempts SET exit_code=-1, error_class='maintenance_stop', result_class='maintenance_stop',"
            " ended_at=MAX(started_at, COALESCE((SELECT MAX(e.created_at) FROM job_events e"
            " WHERE e.job_id=attempts.job_id AND e.created_at < COALESCE((SELECT MIN(b.started_at) FROM attempts b"
            " WHERE b.job_id=attempts.job_id AND b.started_at > attempts.started_at), '9')), started_at))"
            " WHERE ended_at IS NULL"
        )
        reopen_crashed()
        rows = curator.store.fetchall(
            f"SELECT {resume_columns}, m.job_id IS NOT NULL AS drained FROM jobs j"
            " LEFT JOIN maintenance_jobs m ON m.job_id=j.id"
            " WHERE j.state IN ('requested', 'queued', 'running')"
            " ORDER BY m.job_id IS NULL,"
            " CASE WHEN m.job_id IS NULL THEN"
            "   CASE j.state WHEN 'running' THEN 0 WHEN 'queued' THEN 1 WHEN 'requested' THEN 2 ELSE 3 END"
            " END,"
            " CASE WHEN m.job_id IS NULL THEN j.lane END,"
            " CASE WHEN m.job_id IS NULL THEN j.priority END, j.created_at"
        )
        resumed: list[str] = []
        for row in rows:
            job_id = str(row["id"])
            try:
                drained = bool(row["drained"])
                if queue_again(row, "maintenance ended" if drained else "curator restarted", first=drained):
                    resumed.append(job_id)
            except Exception as exc:  # one unreadable job must not keep Curator from starting
                log.exception("job %s could not be resumed", job_id)
                curator.supervisor.emit(
                    job_id, "FAILED", {"job_id": job_id, "reason": f"could not be resumed after a restart: {exc}"}
                )
                curator.store.execute("UPDATE jobs SET state='failed' WHERE id=?", (job_id,))
        curator.store.execute("DELETE FROM maintenance_jobs")
        if resumed:
            log.info("resumed %d interrupted curator jobs: %s", len(resumed), ", ".join(resumed))
        return resumed

    def requeue_after_drain(stop: threading.Event) -> None:
        """After a cancelled drain: queue the jobs it stopped, once their old run has ended."""
        for row in curator.store.fetchall(
            f"SELECT {resume_columns}, j.state FROM maintenance_jobs m JOIN jobs j ON j.id=m.job_id ORDER BY j.created_at"
        ):
            job_id = str(row["id"])
            if stop.is_set():
                return
            if row["state"] == "queued":
                with pending_lock:
                    if job_id in pending:
                        continue
                queue_again(row, "maintenance ended", first=True)
            curator.store.maintenance_job_clear(job_id)

    app.state.resume_interrupted = resume_interrupted

    started = time.time()

    def end_leftover_sessions() -> list[str]:
        """See ``sessions.interrupt_leftovers``. Best effort: a start must not hang on it."""
        try:
            ended = interrupt_leftovers(
                curator.harness, begun=started, keep=curator.store.sessions_in_use(), cwd=str(Path.home())
            )
        except FileNotFoundError:  # no OpenCode on this machine, so nothing it could have left
            return []
        except Exception:
            log.warning("curator start: could not look for abandoned sessions", exc_info=True)
            return []
        if ended:
            log.info("curator start: ended %d sessions nobody waits for: %s", len(ended), ", ".join(ended))
        return ended

    app.state.end_leftover_sessions = end_leftover_sessions

    def resubmit_queued(job_id: str) -> bool:
        """Put a queued job the dispatcher lost back in front of it.

        The watchdog kicks a job that sat queued past the stuck window with
        no dispatch attempt: its queue entry is gone, so nothing would ever
        start it. Rebuild the request from the stored row (the same read the
        restart resume uses) and submit it again; the capacity gates hold it
        while every fitting route is full and the rescan starts it the moment
        one frees. False when the job is no longer queued or already pending.
        """
        row = curator.store.fetchone(
            "SELECT id, worktree, brief_path, kind, lane, priority, privacy, requested_by, requested_model,"
            " min_context, needs_vision, small_fix, owner_scope, harness, created_at FROM jobs"
            " WHERE id=? AND state='queued'",
            (job_id,),
        )
        if row is None:
            return False
        with pending_lock:
            if job_id in pending:
                return False
        run = request_from_row(row)
        is_local, group = classify_job(curator, run)
        groups = eligible_groups(curator, run)
        created_at = iso_to_epoch(row["created_at"]) if row.get("created_at") else time.time()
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
        return True

    app.state.resubmit_queued = resubmit_queued

    def _pick_committed_and_pushed_job() -> str | None:
        """Pick at most one done job whose latest review is committed_and_pushed
        and which has not yet been AI reviewed after the latest sent_back.

        An AI review older than the newest sent_back must not count.
        """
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
            # Find the round of the latest sent_back (if any)
            sent_back_round = curator.store.fetchone(
                "SELECT MAX(round) AS r FROM reviews WHERE job_id=? AND decision='sent_back'", (job_id,)
            )
            sent_back_round_val = int(sent_back_round["r"]) if sent_back_round and sent_back_round["r"] is not None else -1
            # Check for AI review that is newer than the latest sent_back
            ai_reviewed = curator.store.fetchone(
                "SELECT 1 FROM reviews WHERE job_id=? AND decision IN ('ai_reviewed_committed','ai_issues_found')"
                " AND round > ? ORDER BY round DESC LIMIT 1",
                (job_id, sent_back_round_val),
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
        # Skip sweep entirely during maintenance drain
        if curator.store.maintenance_get("drain_active") == "1":
            return {"routes": 0, "probed": {}, "waiting": 0}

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
        # Best-effort work-stats backfill for jobs that finished before the
        # saving existed; small steps here, never in a request.
        try:
            work_backfill = getattr(curator, "backfill_work_stats", None)
            if callable(work_backfill):
                work_backfill(limit=15)
        except Exception:
            log.exception("curator sweep work stats backfill failed")
        candidates: list[tuple[int, dict[str, Any]]] = []
        for route in curator.catalog.routes():
            native = str(route.get("native_id") or "")
            provider = str(route.get("provider_id") or "")
            if not route.get("free") or str(route.get("privacy_class") or "") == "local":
                continue
            if not route.get("enabled", 1) or not is_chat_model(route):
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
            # 3b) Put away folders whose jobs are all cancelled and past grace.
            try:
                from .worktree_cleanup import cleanup_cancelled_worktrees

                cancelled = cleanup_cancelled_worktrees(curator.store, roots)
                cancelled_removed = cancelled.get("removed") or []
                if cancelled_removed:
                    log.info(
                        "curator sweep put away %d cancelled worktrees: %s",
                        len(cancelled_removed),
                        [r.get("path") for r in cancelled_removed],
                    )
            except Exception:
                log.exception("curator sweep cancelled worktree put-away failed")

        except Exception:
            log.exception("curator sweep worktree cleanup failed")

        # 4) Old choices into the small shape, at most a minute per sweep.
        try:
            shrunk = shrink_pass(curator.store, stop=is_drain_active)
            if shrunk["selections_rewritten"] or shrunk["events_rewritten"] or shrunk["reclaimed"]:
                log.info("curator sweep shrank the database: %s", shrunk)
        except Exception:
            log.exception("curator sweep shrink pass failed")

        # 5) Lessons from the reviews that came in since the last sweep.
        if not is_drain_active():
            try:
                learned = curator.learn_from_reviews()
                if any(step["reviews"] for step in learned["learned"]) or learned["rewritten"]:
                    log.info("curator sweep learned from reviews: %s", learned)
            except Exception:
                log.exception("curator sweep learning failed")

        return {"routes": report.routes, "probed": probed, "waiting": max(0, len(candidates) - max_probes)}

    def send_back_from_landing(job: dict[str, Any], why: str, points: list[str]) -> None:
        """The same job goes on with what stopped its work from landing."""
        job_id = str(job["id"])
        issues = [{"severity": "high", "file": "(landing)", "detail": point} for point in points]
        curator.store.execute(
            "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at) VALUES (?,?,?,?,?)",
            (job_id, curator._next_review_round(job_id), "ai_issues_found",
             json.dumps({"note": f"[landing] {why}", "issues": issues}), utc_now_iso()),
        )
        verdict = {"verdict": "needs_fixes", "summary": f"Approved, but it did not land: {why}", "issues": issues}
        path = write_fixup_brief(job, "landing", verdict, briefs / f"landing_{job_id}_{int(time.time())}.md")
        landing_priority = min(urgency(job.get("priority")), 1)
        curator.store.execute(
            "UPDATE jobs SET priority=? WHERE id=?",
            (landing_priority, job_id),
        )
        curator.store.append_event(
            job_id,
            "LANDING_FIXUP_QUEUED",
            {"why": why, "points": points, "brief": str(path), "priority": landing_priority},
        )
        queue_fixup({**job, "priority": landing_priority}, str(path), 1, requested_by="landing")

    def landing_needs_person(job_id: str, reason: str, genuine: bool) -> None:
        if genuine:
            # A safety or merge approval only a person can give: this one really waits.
            curator.store.execute("UPDATE jobs SET state='needs_human', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
            curator.supervisor.emit(job_id, "JOB_NEEDS_HUMAN", {"job_id": job_id, "reason": reason, "source": "landing",
                                                                "needs_human": True})
            return
        # An ordinary landing/check stop: recoverable failed, and self-recovery retries it.
        curator.store.execute("UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
        curator.supervisor.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason, "source": "landing",
                                                   "needs_human": False})

    lander = landing.Landing(curator.store, send_back_from_landing, landing_needs_person)
    app.state.lander = lander

    def job_in_new_folder(repo: str, base: str, head: str, name: str, **fields: Any) -> str:
        """A job Curator gives itself, in a new folder at exactly that commit of the base branch."""
        folder = going_live.folder_of(curator.store, repo)
        place = Path(folder).parent / f"{repo.split('/')[-1]}-{name}"
        landing.git(folder, "fetch", "-q", "--no-tags", landing.push_address(repo), base)
        landing.git(folder, "worktree", "prune")
        landing.git(folder, "worktree", "add", "-q", "-B", f"curator/{name}", str(place), head)
        made = app.state.submit_job(dict(worktree=str(place), kind="backend_agentic", privacy="dev", **fields))
        return str(made.get("id") or made.get("job_id") or (made.get("job") or {}).get("id") or "")

    def repair_on_base(repo: str, base: str, head: str, title: str, brief: str) -> str:
        return job_in_new_folder(repo, base, head, f"repair-{head[:9]}", lane=1, priority=1,
                                 requested_by="going live", title=title, brief=brief)

    def job_from_plan(repo: str, base: str, head: str, name: str, title: str, brief: str) -> str:
        return job_in_new_folder(repo, base, head, name, lane=3, priority=3, requested_by="the plan", title=title, brief=brief)

    def plan_item_stuck(job_id: str, why: str) -> None:
        # The planner puts the item aside by itself and picks it up again when its
        # text changes: an ordinary mechanical hold, never a question for a person.
        curator.supervisor.emit(job_id, "PLAN_ITEM_ASIDE", {"job_id": job_id, "reason": why, "source": "the plan",
                                                            "needs_human": False})

    def not_live(repo: str, why: str) -> None:
        log.error("%s is not live: %s", repo, why)
        row = curator.store.fetchone(
            "SELECT job_id FROM landings WHERE repo=? AND state='merged' ORDER BY updated_at DESC LIMIT 1", (repo,))
        if row:
            # A failed live check is recorded on the merged job (going live already
            # retried and repaired within its budgets): never a person question.
            curator.supervisor.emit(str(row["job_id"]), "GOING_LIVE_STUCK", {"job_id": row["job_id"], "reason": why,
                                                                              "source": "going live", "needs_human": False})

    goer = going_live.GoingLive(curator.store, repair_on_base, not_live)
    app.state.goer = goer
    lander.on_hold = lambda repo: goer.busy == repo
    planner = plan_work.PlanWork(curator.store, job_from_plan, plan_item_stuck)
    app.state.planner = planner

    def nothing_to_do() -> bool:
        with pending_lock:
            if pending or is_drain_active():
                return False
        return not curator.store.fetchone(
            "SELECT 1 FROM jobs WHERE state NOT IN ('done','cancelled','failed','rejected','needs_human','awaiting_review') LIMIT 1")

    looker = look_back.LookBack(curator, nothing_to_do, lambda body: app.state.submit_job(body))

    def look_back_loop(stop: threading.Event, interval: float) -> None:
        while not stop.wait(interval):
            try:
                looker.tick()
            except Exception:
                log.exception("looking back on merged work failed")
                looker.rest_until = time.time() + look_back.NOBODY_S

    def landing_loop(stop: threading.Event, interval: float) -> None:
        while not stop.wait(interval):
            if is_drain_active():
                continue
            try:
                lander.tick()
            except Exception:
                log.exception("curator landing failed")

    def going_live_loop(stop: threading.Event, interval: float) -> None:
        while not stop.wait(interval):
            if is_drain_active():
                continue
            try:
                goer.tick()
            except Exception:
                log.exception("putting merged work live failed")

    def plan_loop(stop: threading.Event, interval: float) -> None:
        while not stop.wait(interval):
            if is_drain_active():
                continue
            try:
                planner.tick()
            except Exception:
                log.exception("taking work from the plan failed")

    def is_drain_active() -> bool:
        """Check if maintenance drain is currently active."""
        return curator.store.maintenance_get("drain_active") == "1"

    def sweep_loop(stop: threading.Event, interval: int) -> None:
        # A first pass soon after start, so a restart picks up new models.
        if stop.wait(60):
            return
        while True:
            # Skip sweep during maintenance drain
            if is_drain_active():
                if stop.wait(interval):
                    return
                continue
            try:
                sweep_once()
            except Exception:
                log.exception("curator sweep failed")
            if stop.wait(interval):
                return

    def recover_once() -> dict[str, Any]:
        """Recheck blocked accounts; let waiting jobs use what came back."""
        # Skip recovery during maintenance drain
        if is_drain_active():
            return {"checked": [], "reopened": []}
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
            # Skip recovery during maintenance drain
            if is_drain_active():
                continue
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
                    if action.get("action") == "requeue_kicked":
                        # Not an escalation: the job goes back in front of the
                        # dispatcher and stays queued.
                        kicked = str(action.get("job_id") or "")
                        if kicked and resubmit_queued(kicked):
                            log.warning("curator watchdog re-queued a stranded job: %s", kicked)
                        continue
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

    def helper_loop(stop: threading.Event, interval: float = 60.0) -> None:
        """Own thread: the orchestrator may take a minute and a half to answer, the watchdog must not wait."""
        while not stop.wait(interval):
            if is_drain_active():
                continue
            try:
                watch_harness = curator.harness_for("opencode") or getattr(curator.supervisor, "_default_harness", None)
                hints = watch_running_jobs(curator.store, watch_harness)
                for hint in hints:
                    log.info("curator watch: job=%s action=%s cause=%s", hint.get("job_id"), hint.get("action"), hint.get("cause"))
            except Exception:
                log.exception("curator watch failed")

    def leftovers_once() -> list[dict[str, Any]]:
        return leftovers.stop_leftovers(
            [str(root) for root in worktree_roots()], leftovers.busy_folders(curator.store, TERMINAL_STATES)
        )

    def maintenance_loop(stop: threading.Event, interval: float = 1.0) -> None:
        """Own thread: at drain deadline stop each running job for maintenance."""
        while not stop.wait(interval):
            try:
                if curator.store.maintenance_get("drain_active") != "1":
                    requeue_after_drain(stop)
                    continue
                deadline_str = curator.store.maintenance_get("drain_deadline")
                deadline = iso_to_epoch(deadline_str) if deadline_str else None
                if deadline is None or time.time() < deadline:
                    continue
                rows = curator.store.fetchall(
                    "SELECT id FROM jobs WHERE state IN ('running','cancelling','paused_checking','starting','stopping_maintenance')"
                    " ORDER BY created_at ASC"
                )
                for row in rows:
                    job_id = str(row["id"])
                    try:
                        curator.supervisor.stop_for_maintenance(job_id, time.time() + 30.0)
                    except Exception:
                        log.exception("maintenance drain stop failed for job %s", job_id)
            except Exception:
                log.exception("maintenance loop failed")

    def self_recovery_once() -> dict[str, list[str]]:
        """Continue stopped jobs, and review finished ones nobody has judged."""
        # Skip self-recovery during maintenance drain
        if is_drain_active():
            return {"continued": [], "asked": [], "reviews": []}
        done: dict[str, list[str]] = {"continued": [], "asked": [], "reviews": []}
        if env_disabled("CURATOR_SELF_RECOVERY"):
            return done
        now = curator.clock()
        #: Bounded recovery: only this many jobs are continued per pass, so a
        #: server restart does not launch every historical time-limit failure
        #: at once. Deferred jobs stay stopped and are retried on the next
        #: pass, freeing a slot as earlier recoveries leave the stopped state.
        raw_batch = os.environ.get("CURATOR_RECOVERY_BATCH_SIZE", "3").strip()
        try:
            recovery_batch = max(1, int(raw_batch))
        except ValueError:
            recovery_batch = 3
        continued_count = 0
        for job_id in self_recovery.close_finished_by_another(
            curator.store, alive=curator.supervisor._cancel_observer_alive
        ):
            log.info("job %s is closed: a later job finished or superseded it, or its work vanished", job_id)

        # Handle stale awaiting_review jobs that were skipped by AI review with terminal reasons.
        # This runs on every self-recovery pass regardless of auto_ai_review setting,
        # and is structurally independent of the AI-review trigger loop.
        for job_id in self_recovery.handle_skipped_awaiting_review(
            curator.store, now, curator.supervisor._cancel_observer_alive
        ):
            log.info("job %s is handled: AI review skipped and no active lock, transitioned to failed for finalization", job_id)
        for job in curator.store.fetchall(
            "SELECT * FROM jobs WHERE state IN ('needs_human', 'failed') ORDER BY priority, updated_at"
        ):
            job_id = str(job["id"])
            with pending_lock:
                if job_id in pending or jobs_pool.tracks(job_id):
                    continue
            decision = self_recovery.decide(
                curator.store, job, now, alive=curator.supervisor._cancel_observer_alive
            )
            if decision.action == "ask":
                curator.supervisor.emit(
                    job_id, "RECOVERY_EXHAUSTED",
                    {"job_id": job_id, "tries": decision.tries, "reason": decision.reason,
                     "question": "It stopped again after every automatic try. Change the brief, split it, or drop it?"},
                    dedupe=f"recovery_exhausted:{job_id}:{self_recovery.round_start(curator.store, job_id)}:{decision.tries}",
                )
                done["asked"].append(job_id)
            elif decision.action == "continue":
                if continued_count >= recovery_batch:
                    # Deferred to the next pass: the batch is full, so this
                    # stopped job waits rather than joining a restart stampede.
                    continue
                # Re-check the state right before re-queueing: another pass or
                # a worker may have moved the job in between. A job that is
                # running or already queued must never get a second executor.
                current = curator.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
                if not current or str(current["state"]) not in self_recovery.STOPPED_STATES:
                    continue
                with pending_lock:
                    if job_id in pending or jobs_pool.tracks(job_id):
                        continue
                continued_count += 1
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
            with ai_review_lock:
                running = set(ai_review_in_progress)
            for job in curator.store.fetchall("SELECT * FROM jobs WHERE state='awaiting_review' ORDER BY updated_at"):
                if str(job["id"]) not in running and self_recovery.needs_review(curator.store, job, now):
                    trigger_auto_ai_review(str(job["id"]))
                    done["reviews"].append(str(job["id"]))
                    break  # one more each pass: a slow review holds up no other, and they do not all ask at once

        return done

    app.state.self_recovery_once = self_recovery_once

    _UNAVAILABLE_PROBE_GAP_S = 6 * 3600.0
    _UNAVAILABLE_PERSISTENT_GAP_S = 24 * 3600.0
    _PAID_ONLY_PROBE_GAP_S = 6 * 3600.0
    _QUOTA_EXHAUSTED_PROBE_GAP_S = 2 * 3600.0
    _SHARED_DAILY_QUOTA_PROVIDERS = frozenset({"openrouter", "cohere", "cloudflare", "opencode", "orcarouter"})

    def _probe_backoff_s(state: str, consecutive_failures: int = 0) -> float | None:
        """Longer probe backoff for non-transient states so background probing does not drain free quotas."""
        if state == "unavailable":
            return _UNAVAILABLE_PERSISTENT_GAP_S if consecutive_failures >= 3 else _UNAVAILABLE_PROBE_GAP_S
        if state in ("paid_only", "credit_error"):
            return _PAID_ONLY_PROBE_GAP_S
        if state == "quota_exhausted":
            return _QUOTA_EXHAUSTED_PROBE_GAP_S
        return None

    def _persisted_next_probe_epoch(route: dict[str, Any], now: float) -> float:
        """Earliest next probe epoch derived from persisted SQLite probe state/reset timestamps."""
        state = str(route.get("direct_probe_state") or "")
        probed_at = iso_to_epoch(route.get("direct_probe_at")) or 0.0
        reset_at = iso_to_epoch(route.get("direct_probe_reset_at")) or 0.0
        earliest = 0.0
        if state == "quota_exhausted" and reset_at > now:
            earliest = max(earliest, min(reset_at, now + 24 * 3600.0))
        backoff = _probe_backoff_s(state, int(route.get("direct_probe_consecutive_failures") or 0))
        if backoff is not None and probed_at > 0.0:
            earliest = max(earliest, probed_at + backoff)
        return earliest

    def availability_pass(
        route_next_check: dict[str, float],
        last_catalog_refresh: float,
        *,
        now: float | None = None,
    ) -> float:
        """One pass of asking the closed free models again. Returns the new catalog stamp.

        Transient cooldowns (rate_limited/capacity_limited) are probed with growing
        gaps up to MAX_COOLDOWN_S. Non-transient states (unavailable, paid_only,
        credit_error, quota_exhausted) respect persisted timestamps, provider
        reset times, and multi-hour backoffs, and shared-daily-quota providers
        (such as OpenRouter) never probe all models in parallel or hammer an
        already-exhausted daily quota.
        """
        now = time.time() if now is None else now
        if now - last_catalog_refresh >= 6 * 3600:
            try:
                curator.refresh_catalog()
                last_catalog_refresh = now
            except Exception:
                log.exception("availability loop catalog refresh failed")

        due: list[dict[str, Any]] = []
        by_hand: set[str] = set()  # Accounts asked through their program: one model each pass.
        shared_group_picked: set[str] = set()  # Shared daily quota providers: at most one probe per group per pass.
        cooling = {
            str(row["route_id"]): iso_to_epoch(row["cooldown_until"]) or 0.0
            for row in curator.store.fetchall("SELECT route_id, cooldown_until FROM route_health WHERE cooldown_until IS NOT NULL")
        }
        all_routes = curator.catalog.routes()

        # If any route in a shared-daily-quota group is already known quota_exhausted
        # (with a future reset_at or recently probed), hold off probing the whole group.
        exhausted_shared_groups: set[str] = set()
        for route in all_routes:
            provider = str(route.get("provider_id") or "")
            if provider not in _SHARED_DAILY_QUOTA_PROVIDERS:
                continue
            if str(route.get("direct_probe_state") or "") not in ("quota_exhausted", "credit_error"):
                continue
            if _persisted_next_probe_epoch(route, now) > now:
                group = str(route.get("quota_group") or provider)
                exhausted_shared_groups.add(group)

        for route in all_routes:
            if not is_chat_model(route):
                continue
            route_id = str(route["id"])
            if not (route.get("free") or route.get("free_tier")) or route.get("tombstoned"):
                continue
            if not route.get("enabled", 1) or route.get("deny_reason"):
                continue
            provider = str(route.get("provider_id") or "")
            if provider == "local_proxy" or route.get("privacy_class") == "local":
                continue
            # A cooldown that ran out is no answer: asked on until the model gives one.
            if cooling.get(route_id, 0.0) <= now and route.get("direct_probe_state") == "ok":
                route_next_check.pop(route_id, None)
                route_next_check.pop("gap:" + route_id, None)
                continue
            group = str(route.get("quota_group") or provider)
            if provider in _SHARED_DAILY_QUOTA_PROVIDERS and group in exhausted_shared_groups:
                continue
            earliest = max(route_next_check.get(route_id, 0.0), _persisted_next_probe_epoch(route, now))
            if now < earliest:
                continue
            if curator.probes.direct_address(route) is None:
                if group in by_hand:
                    continue
                by_hand.add(group)
            elif provider in _SHARED_DAILY_QUOTA_PROVIDERS:
                if group in shared_group_picked:
                    continue
                shared_group_picked.add(group)
            due.append(route)

        def ask(route: dict[str, Any]) -> tuple[dict[str, Any], str]:
            try:
                if curator.probes.direct_address(route) is not None:
                    return route, str(curator.probes.probe_direct_text(route).state)
                outcome = curator.probes.probe_text(route)
                curator.probes.record_direct(str(route["id"]), "text", outcome)
                return route, str(outcome.state)
            except Exception:
                log.exception("asking model %s again failed", route["id"])
                return route, "probe_failed"

        opened: set[str] = set()
        with ThreadPoolExecutor(max_workers=DIRECT_PROBE_MAX_CONCURRENT) as pool:
            for route, state in pool.map(ask, due):
                route_id = str(route["id"])
                refreshed = curator.store.fetchone(
                    "SELECT direct_probe_state, direct_probe_at, direct_probe_reset_at, direct_probe_consecutive_failures"
                    " FROM routes WHERE id=?",
                    (route_id,),
                )
                persisted_until = _persisted_next_probe_epoch(dict(refreshed), now) if refreshed else 0.0
                long_backoff = _probe_backoff_s(
                    state, int((refreshed or {}).get("direct_probe_consecutive_failures") or 0)
                )
                if long_backoff is not None:
                    next_at = max(now + long_backoff, persisted_until)
                    route_next_check["gap:" + route_id] = long_backoff
                    route_next_check[route_id] = next_at
                else:
                    gap = min(route_next_check.get("gap:" + route_id, 30.0) * 2, MAX_COOLDOWN_S)
                    route_next_check["gap:" + route_id] = gap
                    route_next_check[route_id] = max(now + gap, persisted_until)
                if state == "ok":
                    provider = str(route.get("provider_id") or "")
                    opened |= {str(route.get("quota_group") or f"quota:{provider}"), f"account:{provider}"}
        if opened:
            for job in curator.store.fetchall("SELECT * FROM jobs WHERE state='queued'"):
                groups = eligible_groups(curator, request_from_row(job))
                if opened & set(groups):
                    jobs_pool.update_groups(job["id"], list(groups))
        return last_catalog_refresh

    def availability_loop(stop: threading.Event, interval: int) -> None:
        """Ask the closed free models again, once a minute (or ``interval`` if shorter)."""

        # Initial staggered start: spread first checks over first 60 seconds
        wake_interval = min(interval, 60)
        if stop.wait(random.uniform(0, wake_interval)):
            return

        # Track per-route next check times
        route_next_check: dict[str, float] = {}
        last_catalog_refresh = 0.0

        while not stop.wait(wake_interval):
            try:
                last_catalog_refresh = availability_pass(route_next_check, last_catalog_refresh)
            except Exception:
                log.exception("availability loop failed")

    # The single pass is reachable for tests without any sleeping thread.
    app.state.availability_pass = availability_pass

    app.state.sweep_once = sweep_once
    app.state.watchdog_tick = lambda: curator.supervisor.watchdog_tick()

    auth = [Depends(require_token)]

    @app.get("/health")
    def health() -> dict[str, Any]:
        backlog = curator.review_backlog()
        confinement: dict[str, object] = {"available": False, "reason": "unknown"}
        try:
            from curator.confine import confinement_status

            confinement = confinement_status()
        except Exception:
            log.warning("confine health: unavailable (import/probe failed)")
        return {"status": "ok", "service": "alpaca-curator", "version": __version__,
                "auth": bool(_token()), "db": str(curator.store.path),
                "awaiting_review_count": backlog["awaiting_review_count"],
                "oldest_unreviewed_age_s": backlog["oldest_unreviewed_age_s"],
                "database": curator.store.database_size(),
                "confined": confinement["available"],
                "confinement_reason": confinement["reason"]}

    @app.get("/api/database", dependencies=auth)
    def database() -> dict[str, Any]:
        """The database's size and largest tables; reads every page, so not part of /health."""
        return curator.store.database_stats()

    @app.get("/api/lessons", dependencies=auth)
    def lessons() -> dict[str, Any]:
        """What was learned from reviews, with how often it was shown and came back."""
        return {"lessons": curator.lessons.overview()}

    @app.post("/api/lessons", dependencies=auth, status_code=201)
    def add_lesson(body: LessonRequest) -> dict[str, Any]:
        try:
            return curator.lessons.add(body.problem or "", body.advice or "", project=body.project or "",
                                       state=body.state or "active")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/lessons/{lesson_id}", dependencies=auth)
    def change_lesson(lesson_id: str, body: LessonRequest) -> dict[str, Any]:
        try:
            return curator.lessons.change(lesson_id, **body.model_dump())
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="no such lesson") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/routes", dependencies=auth)
    def routes() -> dict[str, Any]:
        rows = curator.catalog_snapshot()
        return {"count": len(rows), "routes": rows}

    @app.get("/api/provider-status", dependencies=auth)
    def provider_status() -> dict[str, Any]:
        """Per-provider route and probe health, accounts, and vision caveats."""
        return curator.provider_status_summary()

    @app.get("/api/provider-overview", dependencies=auth)
    def provider_overview() -> dict[str, Any]:
        """Provider overview with direct probe status for ALL configured providers.

        Includes providers from harness config even if they have no routes yet.
        """
        return curator.provider_overview()

    @app.post("/api/routes/{route_id}/probe", dependencies=auth)
    async def probe_route_endpoint(route_id: str, request: Request) -> dict[str, Any]:
        """Probe one route now and return its refreshed, redacted health row.

        Supports tiers: text, tool_call, direct_text, direct_tool_call
        """
        body = await optional_json_body(request)
        tier = body.get("tier", "tool_call")
        all_tiers = (*PROBE_TIERS, "direct_text", "direct_tool_call")
        if tier not in all_tiers:
            raise HTTPException(status_code=422, detail=f"tier must be one of: {', '.join(all_tiers)}")
        if curator.store.fetchone("SELECT id FROM routes WHERE id=?", (route_id,)) is None:
            raise HTTPException(status_code=404, detail="no such route")
        if not curator.can_probe():
            raise HTTPException(status_code=503, detail="no probe runner or harness configured")
        try:
            # Off the event loop: a probe can take minutes and must not stop the API.
            if tier == "direct_text":
                result = await run_in_threadpool(curator.probes.probe_direct_text, curator.store.fetchone("SELECT * FROM routes WHERE id=?", (route_id,)))
            elif tier == "direct_tool_call":
                result = await run_in_threadpool(curator.probes.probe_direct_tool_call, curator.store.fetchone("SELECT * FROM routes WHERE id=?", (route_id,)))
            else:
                result = await run_in_threadpool(curator.probe_route, route_id, tier)
        except LocalProbeBusy as exc:
            # A local single-gpu probe is already running: refuse fast instead of
            # stacking a second 30 GB GGUF swap on llama-server.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        row = curator.route_health(route_id) or {"route_id": route_id}
        row["probe"] = {"tier": tier, "state": result.get("state") if hasattr(result, "get") else result.state, "error": result.get("error") if hasattr(result, "get") else result.sanitized_error}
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

    @app.get("/api/models/ratings", dependencies=auth)
    def model_ratings(
        period: str = "all",
        kind: str = "all",
    ) -> dict[str, Any]:
        """Read-only model ratings over a period: tokens per second, median
        finish time, finished jobs, accuracy, completeness, confirmed
        reviewer findings, and the best writer, reviewer, fastest, and
        all-round model.

        ``period`` is 7, 30, or all. ``kind`` selects one winner category
        (writer, reviewer, fastest, allround) or all for all four.
        """
        try:
            return curator.model_ratings(period=period, kind=kind)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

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
                    "loops": 0,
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

    @app.get("/api/work", dependencies=auth)
    def work_endpoint(
        by: str = "day",
        project: str | None = None,
        tz: str = "UTC",
        from_iso: str | None = Query(None, alias="from"),
        to_iso: str | None = Query(None, alias="to"),
    ) -> dict[str, Any]:
        """The work-done tally: one row per hour, day, or week."""
        try:
            return curator.get_work(by=by, from_iso=from_iso, to_iso=to_iso, project=project, tz=tz)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/work/finished", dependencies=auth)
    def work_finished_endpoint(
        project: str | None = None,
        limit: int = 100,
        from_iso: str | None = Query(None, alias="from"),
        to_iso: str | None = Query(None, alias="to"),
    ) -> dict[str, Any]:
        """The finished features, newest first."""
        try:
            return curator.get_work_finished(
                from_iso=from_iso, to_iso=to_iso, project=project, limit=limit
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/roster", dependencies=auth)
    def get_roster() -> dict[str, Any]:
        """Model roster: orchestrator self-knowledge and available models.

        Returns the orchestrator's own model card and a list of all models with
        their ratings, capabilities, and availability. Includes a text form
        that fits in 8k context for the orchestrator model to read.

        Uses the shared cached roster (built at first use, kept for 60s,
        rebuilt in a background thread) so no request waits on a fresh build.
        """
        roster = curator.roster
        if roster is None:
            return {
                "orchestrator": None,
                "models": {},
                "text_form": "ORCHESTRATOR: unavailable (roster build failed)",
                "updated_at": utc_now_iso(),
                "available": False,
            }
        return {
            "orchestrator": roster.get_orchestrator_card().as_dict() if roster.get_orchestrator_card() else None,
            "models": {mid: card.as_dict() for mid, card in roster.get_all_cards().items()},
            "text_form": roster.to_text_form(),
            "updated_at": utc_now_iso(),
            "available": True,
        }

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
        # Step size resolved once from the settings/config store or
        # CURATOR_STEP_SIZE env and stored on the job row so the shared
        # create path honours step splitting for every job start.
        step_size = resolve_step_size(curator.store)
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
            base_sha=run.base_sha,
            step=1,
            step_size=step_size,
        )
        # Explicit queued state: the job is submitted to the scheduler but is
        # not executing yet. It turns 'running' atomically when a worker
        # starts it; until then it holds no leases and makes no attempts.
        curator.store.execute("UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (utc_now_iso(), job_id))
        if run.plan_item:
            curator.store.set_plan_item(job_id, run.plan_item)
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

    app.state.submit_job = submit_job_payload

    @app.post("/api/jobs", dependencies=auth, status_code=202)
    async def submit_job(request: Request) -> dict[str, Any]:
        # Accept job submissions during maintenance drain; they will wait
        # until the drain ends and interrupted jobs resume.
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be a JSON object") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="body must be a JSON object")
        return submit_job_payload(body)

    def _jobs_summary(rows: list[dict[str, Any]], *, overall_cost: dict[str, Any] | None = None) -> dict[str, Any]:
        running_by_provider: dict[str, int] = {}
        queued = 0
        for row in rows:
            state = row.get("state")
            if state in ("requested", "queued"):
                queued += 1
            elif state in ("running", "cancelling", "paused_checking", "starting"):
                provider = str(row.get("provider") or row.get("model_provider_id") or "unknown")
                running_by_provider[provider] = running_by_provider.get(provider, 0) + 1
        if overall_cost is None:
            overall_cost = curator.costs_overall()
        return {
            "running_by_provider": running_by_provider,
            "provider_counts": running_by_provider,
            "queued": queued,
            "running_total": sum(running_by_provider.values()),
            "cost": overall_cost,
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
        used = curator.store.fetchone(
            "SELECT COUNT(DISTINCT session_id) AS n FROM attempts WHERE job_id=?", (job_id,)
        )
        checks = []
        check_results = row.get("check_results_json")
        if check_results:
            checks = json.loads(check_results) if isinstance(check_results, str) else list(check_results)
        watch_hints = hints_for_job_page(curator.store, job_id)
        return {**row, "sessions_used": int(used["n"]) if used else 0, "checks": checks, "watch_hints": watch_hints}

    @app.get("/api/jobs/{job_id}/status", dependencies=auth)
    def job_status(job_id: str, log_lines: int = LOG_TAIL_DEFAULT) -> dict[str, Any]:
        """One job's compact monitoring view, with the full report when present."""
        row = curator.job_status(job_id, log_lines=log_lines)
        if row is None:
            raise HTTPException(status_code=404, detail="no such job")
        row["watch_hints"] = hints_for_job_page(curator.store, job_id)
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

    def continue_job_payload(job_id: str, instructions: str) -> dict[str, Any]:
        """Make the follow-up job that continues a rejected job's work.

        One action does it all: the new job keeps the worktree's code and
        session, its brief opens with the rejection reason and the open review
        comments marked as what to correct, and the link is recorded both ways
        (``follow_up_job_id`` on the old job, ``continues_job_id`` on the new
        one). Twice gives one job. Refused in plain words while a job is still
        open in that worktree: the follow-up starts only when the old worker
        has really left it.
        """
        with continue_lock:
            return _continue_job_payload_locked(job_id, instructions)

    def _continue_job_payload_locked(job_id: str, instructions: str) -> dict[str, Any]:
        old = curator.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if old is None:
            raise HTTPException(status_code=404, detail="no such job")
        if str(old["state"]) not in ("rejected", "cancelled"):
            raise HTTPException(
                status_code=409,
                detail=f"only a rejected or cancelled job can be continued; job {job_id} is {old['state']}",
            )

        def linked() -> dict[str, Any] | None:
            follow = str(old["follow_up_job_id"] or "")
            if follow:
                row = curator.store.fetchone("SELECT id, state FROM jobs WHERE id=?", (follow,))
                if row is not None:
                    return dict(row)
            row = curator.store.fetchone(
                "SELECT id, state FROM jobs WHERE continues_job_id=? ORDER BY created_at DESC LIMIT 1",
                (job_id,),
            )
            return dict(row) if row else None

        existing = linked()
        if existing is not None:
            # Idempotent: a second press points at the follow-up that exists.
            return {
                "job_id": str(existing["id"]),
                "state": str(existing["state"]),
                "continued_from": job_id,
                "existing": True,
            }

        worktree = str(old["worktree"] or "")
        branch = str(old.get("branch") or "")
        worktree_path = Path(worktree) if worktree else None
        if worktree_path is not None and not worktree_path.is_dir():
            from . import worktree_cleanup

            ok, recreate_reason = worktree_cleanup.recreate_worktree_from_branch(
                worktree_path,
                branch,
                store=curator.store,
                roots=worktree_roots(),
            )
            if not ok:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"worktree {worktree} is gone and could not be recreated: "
                        f"{recreate_reason}. The rejected work was not deleted; "
                        "restore the worktree or its branch, then continue again."
                    ),
                )
        open_job = curator.store.fetchone(
            "SELECT id, state FROM jobs WHERE worktree=? AND id<>?"
            " AND state IN ('requested','queued','running','cancelling','starting','paused_checking')"
            " ORDER BY created_at DESC LIMIT 1",
            (worktree, job_id),
        )
        if open_job is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"worktree {worktree} still has an open job ({open_job['id']}, state"
                    f" {open_job['state']}); wait until that worker has left the worktree,"
                    " then continue again"
                ),
            )

        rejection = curator._rejection_payload(dict(old)) or {}
        reason = str(rejection.get("reason") or "")
        comments = curator.store.list_review_comments(job_id, draft=False, limit=200)
        comments = [c for c in comments if not c.get("resolved")]
        kept = rejection.get("work_kept") or {}
        brief_text = self_recovery.rejected_continue_brief(
            dict(old), "" if reason == "No reason was recorded" else reason, comments, instructions
        )
        briefs.mkdir(parents=True, exist_ok=True)
        brief_path = briefs / f"continue_{job_id}.md"
        brief_path.write_text(brief_text, encoding="utf-8")

        old_title = str(old.get("title") or "").strip()
        follow_id = curator.supervisor.create_job(
            worktree=worktree,
            brief_path=str(brief_path),
            kind=str(old["kind"] or "backend_agentic"),
            lane=urgency(old["lane"]),
            priority=urgency(old["priority"]),
            privacy=str(old["privacy"] or "private"),
            branch=str(old.get("branch") or "") or None,
            base_sha=str(old.get("base_sha") or "") or None,
            requested_by="fix-it-keep-the-work",
            requested_model=str(old.get("requested_model") or "") or None,
            min_context=old.get("min_context"),
            needs_vision=bool(old.get("needs_vision")),
            small_fix=bool(old.get("small_fix")),
            owner_scope=str(old.get("owner_scope") or ""),
            harness=str(old.get("harness") or "opencode"),
            title=(f"Fix it, keep the work: {old_title}" if old_title else "Fix it, keep the work"),
            continues_job_id=job_id,
        )
        now = utc_now_iso()
        curator.store.execute(
            "UPDATE jobs SET follow_up_job_id=?, updated_at=? WHERE id=?", (follow_id, now, job_id)
        )
        curator.store.append_event(job_id, "CONTINUED", {"follow_up_job_id": follow_id, "reason": reason})
        curator.store.append_event(follow_id, "CONTINUED", {"continues_job_id": job_id})
        # Explicit queued state, as a fresh submission gets; the dispatcher's
        # one-job-per-worktree gate holds it until the old worker has left.
        curator.store.execute(
            "UPDATE jobs SET state='queued', updated_at=? WHERE id=?", (now, follow_id)
        )
        run = request_from_row(curator.store.fetchone("SELECT * FROM jobs WHERE id=?", (follow_id,)) or {})
        is_local, group = classify_job(curator, run)
        groups = eligible_groups(curator, run)
        row = curator.store.fetchone("SELECT created_at FROM jobs WHERE id=?", (follow_id,))
        created_at = iso_to_epoch(row["created_at"]) if row and row.get("created_at") else time.time()
        with pending_lock:
            ahead = len(pending)
            pending.add(follow_id)
        jobs_pool.submit(
            lambda _run=run, _job_id=follow_id: run_submitted(_run, _job_id),
            lane=run.lane,
            priority=run.priority,
            job_id=follow_id,
            worktree=run.worktree,
            is_local=is_local,
            group=group,
            groups=groups,
            created_at=created_at,
        )
        follow = curator.job(follow_id) or {}
        return {
            "job_id": follow_id,
            "state": follow.get("state", "queued"),
            "continued_from": job_id,
            "existing": False,
            "jobs_ahead": ahead,
            "brief_path": str(brief_path),
            "rejection_reason": reason,
            "work_kept": kept,
            "links": {"job": f"/api/jobs/{follow_id}", "events": f"/api/jobs/{follow_id}/events"},
        }

    @app.post("/api/jobs/{job_id}/continue", dependencies=auth, status_code=202)
    async def continue_job(job_id: str, request: Request) -> dict[str, Any]:
        """Continue a rejected job's work: one action, the code and session stay."""
        body = await optional_json_body(request)
        instructions = ""
        if body:
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="body must be a JSON object")
            raw = body.get("instructions", "")
            if not isinstance(raw, str):
                raise HTTPException(status_code=422, detail="instructions must be a string")
            instructions = raw
        return continue_job_payload(job_id, instructions)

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
        from .maintenance import start_drain
        curator = app.state.curator
        return start_drain(
            curator.store,
            minutes=body.minutes,
            reason=body.reason,
            after_restart=body.after_restart,
        )

    @app.get("/api/plan", dependencies=auth)
    def plan_state() -> dict[str, Any]:
        """The plan items Curator took by itself, each with its job."""
        return {"items": planner.state()}

    @app.get("/api/maintenance", dependencies=auth)
    def maintenance_status() -> dict[str, Any]:
        """Get current maintenance state with live running jobs and recovery status."""
        from .maintenance import drain_status
        curator = app.state.curator
        status = drain_status(curator.store)
        # Running reviews live from the server's in-memory set.
        status["running_reviews"] = [{"job_id": jid} for jid in sorted(ai_review_in_progress)]
        status["safe_to_shutdown"] = bool(status.get("active")) and not status.get("running_jobs") and not status.get("running_reviews")
        return status

    @app.post("/api/maintenance/cancel", dependencies=auth)
    def maintenance_cancel() -> dict[str, Any]:
        """Cancel maintenance drain mode.

        New jobs can start again, and the jobs the drain stopped go on.
        """
        from .maintenance import cancel_drain
        curator = app.state.curator
        return cancel_drain(curator.store)

    # ------------------------------------------------------- code review
    from . import code_review as cr

    class _StaleConflict(Exception):
        def __init__(self, current_head: str, **extra: Any) -> None:
            super().__init__("stale")
            self.current_head = current_head
            self.extra = extra

    class _UncommittedConflict(Exception):
        def __init__(self, path: str) -> None:
            super().__init__("uncommitted")
            self.path = path

    def _error_response(status_code: int, error: str, message: str, **extra: Any) -> JSONResponse:
        detail: dict[str, Any] = {"error": error, "message": message, **extra}
        content: dict[str, Any] = {"error": error, "detail": detail, **extra}
        return JSONResponse(status_code=status_code, content=content)

    def _stale_response(current_head: str, **extra: Any) -> JSONResponse:
        detail: dict[str, Any] = {"error": "stale", "head_sha": current_head, **extra}
        content: dict[str, Any] = {"error": "stale", "head_sha": current_head, "detail": detail, **extra}
        return JSONResponse(status_code=409, content=content)

    def _uncommitted_response(path: str) -> JSONResponse:
        detail = {"error": "uncommitted", "path": path}
        return JSONResponse(status_code=409, content={"error": "uncommitted", "path": path, "detail": detail})

    def _job_repo_dir(job: dict[str, Any]) -> str | None:
        wt = job.get("worktree") or ""
        if wt and Path(wt).is_dir() and (Path(wt) / ".git").exists():
            return None
        base_sha = job.get("base_sha") or ""
        if base_sha:
            try:
                found = curator._find_repo_dir_containing(base_sha)
            except Exception:
                found = None
            if found:
                return found
        branch = job.get("branch") or ""
        if branch:
            try:
                found = curator._find_repo_dir_containing(branch)
            except Exception:
                found = None
            if found:
                return found
        return None

    def _job_head(job: dict[str, Any]) -> tuple[str | None, str | None]:
        repo_dir = _job_repo_dir(job)
        wt = job.get("worktree") or ""
        head = cr.get_commit_sha(wt or (repo_dir or ""), "HEAD", repo_dir=repo_dir)
        if not head and job.get("branch"):
            head = cr.get_commit_sha(wt or (repo_dir or ""), str(job["branch"]), repo_dir=repo_dir)
        return head, repo_dir

    def _job_brief(job: dict[str, Any]) -> str:
        brief = job.get("brief")
        if isinstance(brief, str) and brief:
            return brief
        brief_path = job.get("brief_path") or ""
        if brief_path:
            try:
                return Path(brief_path).read_text(encoding="utf-8")
            except OSError:
                return ""
        return ""

    def _serialize_comment(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row.get("id"),
            "job_id": row.get("job_id"),
            "path": row.get("file_path") or "",
            "side": row.get("side") or "new",
            "line": int(row.get("line") or 0),
            "start_line": int(row.get("start_line") or 0),
            "end_line": int(row.get("end_line") or 0),
            "body": row.get("body") or "",
            "author": row.get("author") or "",
            "author_kind": row.get("author_kind") or "person",
            "severity": row.get("severity"),
            "head_sha": row.get("head_sha") or "",
            "outdated": bool(row.get("outdated")),
            "resolved": bool(row.get("resolved")),
            "suggestion": row.get("suggestion"),
            "draft": bool(row.get("draft")),
            "verdict_ref": row.get("verdict_ref"),
            "created_at": row.get("created_at"),
        }

    def _validate_relative_path(value: str, label: str = "path") -> str:
        if not isinstance(value, str) or not value.strip():
            raise HTTPException(status_code=422, detail=f"{label} is required")
        if "\x00" in value:
            raise HTTPException(status_code=422, detail=f"{label} contains invalid characters")
        if value.startswith("/") or value.startswith("\\") or Path(value).is_absolute():
            raise HTTPException(status_code=422, detail=f"{label} must be relative")
        parts = Path(value).parts
        if not parts or ".." in parts:
            raise HTTPException(status_code=422, detail=f"{label} must not contain '..'")
        if any(part == ".git" for part in parts):
            raise HTTPException(status_code=422, detail=f"{label} cannot touch .git")
        return value

    def _is_secret_path(path: str) -> bool:
        lowered = path.lower()
        parts = [part.lower() for part in Path(lowered).parts]
        base = parts[-1] if parts else lowered
        if base == ".env" or base.startswith(".env.") or base.endswith(".env"):
            return True
        if ".ssh" in parts or ".gnupg" in parts:
            return True
        if base in {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", ".netrc", ".git-credentials"}:
            return True
        for suffix in (".key", ".pem", ".p12", ".pfx", ".p8", ".ppk", ".jks", ".keystore"):
            if base.endswith(suffix):
                return True
        return "secret" in lowered or "credential" in lowered

    def _resolve_inside_repo(worktree: str, path: str, label: str = "path") -> Path:
        root = Path(worktree).resolve()
        candidate = root / path
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise HTTPException(status_code=422, detail=f"{label} cannot be resolved: {exc}") from exc
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"{label} escapes the repository") from exc
        return candidate

    def _resolve_diff_range(
        job: dict[str, Any], base: str | None, head: str | None
    ) -> tuple[str, str | None, str, str, str, str]:
        if base and not cr.HEX_SHA_RE.match(base):
            raise HTTPException(status_code=422, detail="base must be a 40-character hex SHA")
        if head and not cr.HEX_SHA_RE.match(head):
            raise HTTPException(status_code=422, detail="head must be a 40-character hex SHA")
        worktree = job.get("worktree") or ""
        branch_head, repo_dir = _job_head(job)
        if not worktree and not repo_dir:
            raise HTTPException(status_code=400, detail="job has no worktree")
        if not branch_head:
            raise HTTPException(status_code=400, detail="cannot resolve branch head")
        actual_head = head or branch_head
        if cr.get_commit_sha(worktree or (repo_dir or ""), actual_head, repo_dir=repo_dir) is None:
            raise HTTPException(status_code=422, detail="head is not a commit of this job branch")
        if not cr.is_ancestor(worktree or (repo_dir or ""), actual_head, branch_head, repo_dir=repo_dir):
            raise HTTPException(status_code=422, detail="head must be a commit of this job branch")
        actual_base = base
        base_kind = "explicit" if base else "job_start"
        if not actual_base:
            # One function decides the base for every review read: the merge-base
            # with the job's upstream branch, else the commit the job started from.
            job_base_sha = job.get("base_sha")
            resolved, base_kind = cr.review_base(
                worktree or (repo_dir or ""),
                actual_head,
                str(job_base_sha) if job_base_sha else None,
                repo_dir=repo_dir,
            )
            actual_base = resolved
            if not actual_base:
                raise HTTPException(status_code=400, detail="cannot resolve a base commit for this job")
        if not cr.HEX_SHA_RE.match(actual_base):
            raise HTTPException(status_code=422, detail="base must be a 40-character hex SHA")
        if cr.get_commit_sha(worktree or (repo_dir or ""), actual_base, repo_dir=repo_dir) is None:
            raise HTTPException(status_code=422, detail="base is not a commit of this job branch")
        if not cr.is_ancestor(worktree or (repo_dir or ""), actual_base, branch_head, repo_dir=repo_dir):
            raise HTTPException(status_code=422, detail="base must be a commit of this job branch")
        if not cr.is_ancestor(worktree or (repo_dir or ""), actual_base, actual_head, repo_dir=repo_dir):
            raise HTTPException(status_code=422, detail="base must be an ancestor of head")
        return worktree, repo_dir, actual_base, actual_head, branch_head, base_kind

    def _git_cwd(worktree: str, repo_dir: str | None) -> str:
        if worktree and Path(worktree).is_dir() and (Path(worktree) / ".git").exists():
            return worktree
        if repo_dir and Path(repo_dir).is_dir():
            return repo_dir
        return worktree or (repo_dir or "")

    def _review_question(row: dict[str, Any]) -> tuple[str, str]:
        """Why a person looks at this job, and what they are asked."""
        if row.get("state") == "needs_human":
            return (
                "Job needs a human decision before it can continue.",
                "Should this job be approved, sent back for fixes, or disapproved?",
            )
        return (
            "Job finished and has committed changes waiting for review.",
            "Should these changes be approved, sent back for fixes, or disapproved?",
        )

    def _review_facts(job: dict[str, Any]) -> dict[str, Any]:
        """Whether a person can decide now; if not, what was decided, by whom and why."""
        state = str(job.get("state") or "")
        can_decide = state in ("awaiting_review", "needs_human")
        why, question = _review_question(job) if can_decide else ("", "")
        last = curator.store.fetchone(
            "SELECT decision, reviewer_route_id, ci_evidence_json, created_at FROM reviews"
            " WHERE job_id=? ORDER BY round DESC LIMIT 1",
            (job["id"],),
        ) or {}
        try:
            evidence = json.loads(last.get("ci_evidence_json") or "{}")
        except ValueError:
            evidence = {}
        note = evidence.get("note") if isinstance(evidence, dict) else ""
        return {
            "state": state,
            "can_decide": can_decide,
            "can_take_back": state == "done" and bool(lander.on_the_way(str(job["id"]))),
            "why": why,
            "question": question,
            "decision": last.get("decision"),
            "decided_by": ("AI" if last.get("reviewer_route_id") else "a person") if last else None,
            "decided_at": last.get("created_at"),
            "note": str(note or ""),
        }

    @app.get("/api/reviews", dependencies=auth)
    def list_reviews(
        state: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List reviews needing human attention.

        waiting = needs_human jobs plus awaiting_review jobs that actually have
        commits between their base and current HEAD. Awaiting_review jobs with
        no commits are excluded. needs_human jobs always stay listed. The page
        splits the list into jobs the Curator is reviewing itself and jobs that
        truly ask a person.
        """
        clamped = max(1, min(200, limit))
        total_all = None
        if state not in (None, "waiting", "all"):
            raise HTTPException(status_code=422, detail="state must be 'waiting' or 'all'")
        if state == "all":
            rows = curator.store.fetchall(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (clamped,)
            )
            # Each row costs several git calls, so only the shown ones are read.
            total_all = curator.store.fetchone("SELECT COUNT(*) AS n FROM jobs")
        else:
            rows = curator.store.fetchall(
                "SELECT * FROM jobs WHERE state IN ('needs_human', 'awaiting_review') ORDER BY updated_at DESC"
            )

        # For state='waiting', filter out awaiting_review jobs with no commits
        # and compute diffs for all to get accurate counts, then apply limit.
        reviews: list[dict[str, Any]] = []
        for row in rows:
            job_id = row["id"]
            head_sha, repo_dir = _job_head(row)

            # For awaiting_review jobs with no commits, skip them in 'waiting' state.
            if state != "all" and row.get("state") == "awaiting_review" and not head_sha:
                continue
            # A job with an active AI review lock is being reviewed automatically, not waiting for a person.
            if state != "all" and row.get("state") == "awaiting_review" and curator.store.fetchone(
                "SELECT 1 FROM review_locks WHERE job_id=? AND expires_at>?", (job_id, utc_now_iso())
            ):
                continue

            # A stopped job is listed only when it truly asks a person: while
            # automatic tries are left it goes on by itself, so it must not
            # look like it waits for one. Finishing work without a verdict is
            # the other thing a person is here for (awaiting_review above).
            row_state = str(row.get("state") or "")
            status: dict[str, Any] = {"recovery_try": 0, "continues_at": None, "asks_person": False}
            if row_state in self_recovery.STOPPED_STATES:
                status = self_recovery.stop_status(
                    curator.store, row, curator.clock(), alive=curator.supervisor._cancel_observer_alive
                )
                if not status["asks_person"]:
                    continue

            additions = deletions = files_changed = 0
            binary_files = 0
            actual_base = ""
            actual_head = head_sha or ""
            base_kind = "job_start"

            if head_sha:
                # One function decides the base for every review read.
                try:
                    worktree, repo_dir, actual_base, actual_head, _branch_head, base_kind = _resolve_diff_range(
                        row, None, None
                    )
                    counts = cr.diff_counts(
                        worktree, actual_base, actual_head, repo_dir=repo_dir
                    )
                    additions = counts["additions"]
                    deletions = counts["deletions"]
                    files_changed = counts["files_changed"]
                    binary_files = counts["binary_files"]
                except HTTPException:
                    # If we can't resolve the diff range, fall back to zero counts
                    additions = deletions = files_changed = 0
                    binary_files = 0
                    actual_base = ""
                    base_kind = "job_start"

            rounds_row = curator.store.fetchone(
                "SELECT COUNT(*) AS n FROM reviews WHERE job_id=?", (job_id,)
            )
            verdict_row = curator.store.fetchone(
                "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,)
            )
            repo = row.get("repo_id") or ""
            if isinstance(repo, str) and ("/" in repo or "\\" in repo):
                repo = Path(repo).name
            why, question = _review_question(row)
            reviews.append({
                "job_id": job_id,
                "title": row.get("title") or "",
                "state": row.get("state") or "",
                "kind": row.get("kind") or "",
                "branch": row.get("branch") or "",
                "repo": repo,
                "why": why,
                "question": question,
                "files_changed": files_changed,
                "additions": additions,
                "deletions": deletions,
                "binary_files": binary_files,
                "head_sha": head_sha or "",
                "base_sha": actual_base or "",
                "base_kind": base_kind,
                "updated_at": row.get("updated_at"),
                "rounds": int(rounds_row["n"]) if rounds_row else 0,
                "ai_verdict": verdict_row["decision"] if verdict_row else None,
                "recovery_try": status["recovery_try"],
                "continues_at": (
                    datetime.fromtimestamp(status["continues_at"], tz=UTC).isoformat()
                    if status["continues_at"]
                    else None
                ),
                "asks_person": status["asks_person"],
            })

        # Apply limit after filtering
        total = int(total_all["n"]) if state == "all" and total_all else len(reviews)
        reviews = reviews[:clamped]
        return {"reviews": reviews, "total": total}

    @app.get("/api/jobs/{job_id}/diff", dependencies=auth)
    def job_diff(
        job_id: str,
        base: str | None = None,
        head: str | None = None,
        context: int = 3,
    ) -> dict[str, Any]:
        """Diff between base and head for a job."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        if context < 0:
            raise HTTPException(status_code=422, detail="context must be >= 0")
        worktree, repo_dir, actual_base, actual_head, _branch_head, base_kind = _resolve_diff_range(
            job, base, head
        )
        diff = cr.get_diff(
            worktree, actual_base, actual_head, repo_dir=repo_dir, context_lines=context
        )

        commits: list[dict[str, Any]] = []
        cwd = _git_cwd(worktree, repo_dir)
        rc, log_output, _err = cr.run_git_status(
            cwd,
            "log",
            "--format=%H%x1f%s%x1f%an%x1f%at",
            f"{actual_base}..{actual_head}",
            "--",
        )
        if rc == 0:
            for line in log_output.splitlines():
                if not line.strip():
                    continue
                parts = line.split("\x1f")
                if len(parts) < 4:
                    continue
                sha, subject, author, at_raw = parts[0], parts[1], parts[2], parts[3]
                try:
                    at = epoch_to_iso(int(at_raw))
                except (TypeError, ValueError):
                    at = ""
                commits.append({
                    "sha": sha,
                    "subject": subject,
                    "author": author,
                    "at": at,
                })

        files = []
        total_additions = total_deletions = 0
        for f in diff.files:
            file_additions = file_deletions = 0
            file_hunks: list[dict[str, Any]] = []
            for h in f.hunks:
                file_hunks.append({
                    "header": f"@@ -{h.old_start},{h.old_count} +{h.new_start},{h.new_count} @@",
                    "old_start": h.old_start,
                    "old_count": h.old_count,
                    "new_start": h.new_start,
                    "new_count": h.new_count,
                    "lines": h.lines,
                })
                for line in h.lines:
                    if line.startswith("+"):
                        file_additions += 1
                    elif line.startswith("-"):
                        file_deletions += 1
            total_lines = sum(len(h.lines) for h in f.hunks)
            files.append({
                "path": f.path,
                "old_path": f.old_path,
                "status": f.status,
                "additions": file_additions,
                "deletions": file_deletions,
                "generated": False,
                "too_large": total_lines > 5000,
                # Binary files carry no hunks; the review page shows a notice
                # instead of code, keyed on this flag.
                "binary": bool(f.binary or f.status == "binary"),
                "hunks": file_hunks,
            })
            total_additions += file_additions
            total_deletions += file_deletions

        uncommitted = False
        if worktree and Path(worktree).is_dir() and (Path(worktree) / ".git").exists():
            rc_status, status_out, _err = cr.run_git_status(worktree, "status", "--porcelain")
            uncommitted = rc_status == 0 and bool(status_out.strip())

        return {
            "job_id": job_id,
            "title": job.get("title") or "",
            "brief": _job_brief(job),
            "review": _review_facts(job),
            "base_sha": actual_base,
            "base_kind": base_kind,
            "head_sha": actual_head,
            "commits": commits,
            "files": files,
            "totals": {
                "files": len(files),
                "additions": total_additions,
                "deletions": total_deletions,
            },
            "uncommitted": uncommitted,
        }

    def _chunk_hunks(hunks: list[cr.Hunk], max_lines: int = 5000) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for h in hunks:
            if len(h.lines) <= max_lines:
                chunks.append({
                    "header": f"@@ -{h.old_start},{h.old_count} +{h.new_start},{h.new_count} @@",
                    "old_start": h.old_start,
                    "old_lines": h.old_count,
                    "new_start": h.new_start,
                    "new_lines": h.new_count,
                    "raw": h.lines,
                })
                continue
            consumed_old = consumed_new = 0
            for start in range(0, len(h.lines), max_lines):
                part = h.lines[start:start + max_lines]
                old_start = h.old_start + consumed_old
                new_start = h.new_start + consumed_new
                old_count = new_count = 0
                for line in part:
                    if line.startswith("\\"):
                        continue
                    if line.startswith("+"):
                        new_count += 1
                    elif line.startswith("-"):
                        old_count += 1
                    else:
                        old_count += 1
                        new_count += 1
                consumed_old += old_count
                consumed_new += new_count
                chunks.append({
                    "header": f"@@ -{old_start},{old_count} +{new_start},{new_count} @@",
                    "old_start": old_start,
                    "old_lines": old_count,
                    "new_start": new_start,
                    "new_lines": new_count,
                    "raw": part,
                })
        return chunks

    @app.get("/api/jobs/{job_id}/diff/file", dependencies=auth)
    def job_file_diff(
        job_id: str,
        path: str,
        base: str | None = None,
        head: str | None = None,
        context: int = 3,
        from_hunk: int = 0,
    ) -> dict[str, Any]:
        """Diff for one changed file, paged to 5000 lines per answer."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        if not path:
            raise HTTPException(status_code=422, detail="path is required")
        if context < 0:
            raise HTTPException(status_code=422, detail="context must be >= 0")
        if from_hunk < 0:
            raise HTTPException(status_code=422, detail="from_hunk must be >= 0")
        worktree, repo_dir, actual_base, actual_head, _branch_head, base_kind = _resolve_diff_range(
            job, base, head
        )
        changed_files = cr.list_changed_files(worktree, actual_base, actual_head, repo_dir=repo_dir)
        if path not in changed_files:
            raise HTTPException(status_code=404, detail="path not found in diff")
        file_diff = cr.get_file_diff(
            worktree, actual_base, actual_head, path, repo_dir=repo_dir, context_lines=context
        )
        if file_diff is None:
            raise HTTPException(status_code=404, detail="file not found in diff")

        is_binary = bool(file_diff.binary or file_diff.status == "binary")
        if is_binary:
            return {
                "path": file_diff.path,
                "old_path": file_diff.old_path,
                "status": "binary",
                "hunks": [],
                "too_large": False,
                "binary": True,
                "next_hunk": None,
                "base_sha": actual_base,
                "base_kind": base_kind,
                "head_sha": actual_head,
            }

        chunks = _chunk_hunks(file_diff.hunks)
        total_lines = sum(len(c["raw"]) for c in chunks)
        too_large = total_lines > 5000
        if from_hunk > len(chunks):
            from_hunk = len(chunks)
        selected: list[dict[str, Any]] = []
        lines_count = 0
        next_hunk: int | None = None
        for idx in range(from_hunk, len(chunks)):
            chunk = chunks[idx]
            if selected and lines_count + len(chunk["raw"]) > 5000:
                next_hunk = idx
                break
            selected.append(chunk)
            lines_count += len(chunk["raw"])
        if next_hunk is None and from_hunk + len(selected) < len(chunks):
            next_hunk = from_hunk + len(selected)

        hunks_out = []
        for chunk in selected:
            old_line = int(chunk["old_start"])
            new_line = int(chunk["new_start"])
            structured = []
            for raw in chunk["raw"]:
                if raw.startswith("\\"):
                    continue
                if raw.startswith("+"):
                    structured.append({"type": "add", "old": None, "new": new_line, "text": raw[1:]})
                    new_line += 1
                elif raw.startswith("-"):
                    structured.append({"type": "del", "old": old_line, "new": None, "text": raw[1:]})
                    old_line += 1
                elif raw.startswith(" "):
                    structured.append({"type": "context", "old": old_line, "new": new_line, "text": raw[1:]})
                    old_line += 1
                    new_line += 1
                elif raw == "":
                    structured.append({"type": "context", "old": old_line, "new": new_line, "text": ""})
                    old_line += 1
                    new_line += 1
            hunks_out.append({
                "header": chunk["header"],
                "old_start": chunk["old_start"],
                "old_lines": chunk["old_lines"],
                "new_start": chunk["new_start"],
                "new_lines": chunk["new_lines"],
                "lines": structured,
            })

        return {
            "path": file_diff.path,
            "old_path": file_diff.old_path,
            "status": file_diff.status,
            "hunks": hunks_out,
            "too_large": too_large,
            "binary": False,
            "next_hunk": next_hunk,
            "base_sha": actual_base,
            "base_kind": base_kind,
            "head_sha": actual_head,
        }

    @app.get("/api/jobs/{job_id}/diff/lines", dependencies=auth)
    def job_diff_lines(
        job_id: str,
        path: str,
        side: str,
        start: int,
        end: int,
    ) -> dict[str, Any]:
        """Read lines from the old or new side of a changed file, max 200."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        if side not in ("old", "new"):
            raise HTTPException(status_code=422, detail="side must be 'old' or 'new'")
        if start < 1 or end < start:
            raise HTTPException(status_code=422, detail="invalid line range")
        if end - start + 1 > 200:
            raise HTTPException(status_code=422, detail="range exceeds 200 lines")
        worktree, repo_dir, actual_base, actual_head, _branch_head, base_kind = _resolve_diff_range(
            job, None, None
        )
        changed_files = cr.list_changed_files(worktree, actual_base, actual_head, repo_dir=repo_dir)
        if path not in changed_files:
            raise HTTPException(status_code=404, detail="path not found in diff")
        commit_sha = actual_base if side == "old" else actual_head
        try:
            raw = cr.get_file_bytes(worktree, commit_sha, path, repo_dir=repo_dir)
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="file is not UTF-8 text") from exc
        if raw is None:
            raise HTTPException(status_code=404, detail="file not found at commit")
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="file is not UTF-8 text") from exc
        lines = content.splitlines()
        result_lines = []
        for i in range(start - 1, min(end, len(lines))):
            result_lines.append({"n": i + 1, "text": lines[i]})
        return {
            "lines": result_lines,
            "base_sha": actual_base,
            "base_kind": base_kind,
            "head_sha": actual_head,
        }

    @app.get("/api/jobs/{job_id}/comments", dependencies=auth)
    def job_comments(
        job_id: str,
        draft: bool | None = None,
        verdict_ref: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Comments (AI findings and human comments) for a job."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        clamped = max(1, min(500, limit))
        comments = curator.store.list_review_comments(
            job_id, draft=draft, verdict_ref=verdict_ref, limit=clamped
        )
        return {"comments": [_serialize_comment(c) for c in comments]}

    @app.post("/api/jobs/{job_id}/comments", dependencies=auth, status_code=201)
    def create_job_comment(job_id: str, body: CommentCreate) -> dict[str, Any]:
        """Post a draft comment; empty path is a general comment."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        path = body.path.strip() if body.path else ""
        head_sha = body.head_sha
        if path:
            _validate_relative_path(path)
            # Resolve the diff range first; if it fails, the HTTPException propagates.
            worktree, repo_dir, actual_base, actual_head, _branch_head, _base_kind = _resolve_diff_range(
                job, None, None
            )
            changed = cr.list_changed_files(worktree, actual_base, actual_head, repo_dir=repo_dir)
            if path not in changed:
                raise HTTPException(status_code=404, detail="path not found in diff")
            if not head_sha:
                head_sha = actual_head
        elif not head_sha:
            head_sha, _repo_dir = _job_head(job)
            head_sha = head_sha or ""
        try:
            comment = curator.store.create_review_comment(
                job_id=job_id,
                author_kind=body.author_kind,
                path=path,
                side=body.side,
                line=body.line,
                start_line=body.start_line,
                end_line=body.end_line,
                body=body.body,
                author=body.author,
                severity=body.severity,
                head_sha=head_sha,
                suggestion=body.suggestion,
                draft=True,
            )
        except StoreError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        result = _serialize_comment(comment)
        result["draft"] = True
        return result

    @app.patch("/api/comments/{comment_id}", dependencies=auth)
    def update_comment(comment_id: str, body: CommentUpdate) -> dict[str, Any]:
        """Update a draft comment; finalized comments accept only resolved."""
        if body.draft is False:
            raise HTTPException(
                status_code=422,
                detail="use POST /api/jobs/{job_id}/verdict to finalize comments",
            )
        try:
            comment = curator.store.update_review_comment(
                comment_id,
                body=body.body,
                side=body.side,
                line=body.line,
                start_line=body.start_line,
                end_line=body.end_line,
                author=body.author,
                severity=body.severity,
                resolved=body.resolved,
                suggestion=body.suggestion,
                draft=body.draft,
            )
        except StoreError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if comment is None:
            raise HTTPException(status_code=404, detail="no such comment")
        return _serialize_comment(comment)

    @app.delete("/api/comments/{comment_id}", dependencies=auth)
    def delete_comment(comment_id: str) -> dict[str, Any]:
        """Delete a draft comment."""
        try:
            ok = curator.store.delete_review_comment(comment_id)
        except StoreError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="no such comment")
        return {"deleted": True}

    def _comment_code_line(
        worktree: str,
        repo_dir: str | None,
        base_sha: str,
        head_sha: str,
        row: dict[str, Any],
    ) -> str:
        file_path = row.get("file_path") or ""
        line_no = int(row.get("line") or row.get("start_line") or 0)
        if not file_path or line_no < 1:
            return ""
        commit = base_sha if row.get("side") == "old" else head_sha
        if not commit:
            return ""
        try:
            raw = cr.get_file_bytes(worktree, commit, file_path, repo_dir=repo_dir)
        except Exception:
            raw = None
        if raw is None:
            return ""
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ""
        lines = text.splitlines()
        if 1 <= line_no <= len(lines):
            return lines[line_no - 1]
        return ""

    @app.post("/api/jobs/{job_id}/verdict", dependencies=auth)
    def job_verdict(job_id: str, body: VerdictRequest) -> Any:
        """Approve, send back, disapprove, or publish comments only."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")

        key = body.idempotency_key
        stored = curator.store.get_idempotency_response("verdict", job_id, key)
        if stored is not None:
            return JSONResponse(status_code=stored.get("status_code", 200), content=stored.get("body", {}))

        with _idempotency_lock:
            stored = curator.store.get_idempotency_response("verdict", job_id, key)
            if stored is not None:
                return JSONResponse(status_code=stored.get("status_code", 200), content=stored.get("body", {}))
            if not curator.store.claim_idempotency("verdict", job_id, key):
                stored = curator.store.get_idempotency_response("verdict", job_id, key)
                if stored is not None:
                    return JSONResponse(status_code=stored.get("status_code", 200), content=stored.get("body", {}))
                raise HTTPException(status_code=409, detail="an idempotent verdict request is in progress")
            try:
                result = _process_verdict(job, body)
            except _StaleConflict as exc:
                curator.store.release_idempotency("verdict", job_id, key)
                return _stale_response(exc.current_head, **exc.extra)
            except Exception:
                curator.store.release_idempotency("verdict", job_id, key)
                raise
            curator.store.store_idempotency_response(
                "verdict", job_id, key, {"status_code": 200, "body": result}
            )
            return result

    def _process_verdict(job: dict[str, Any], body: VerdictRequest) -> dict[str, Any]:
        job_id = str(job["id"])
        state = job.get("state") or ""
        if state == "running":
            raise HTTPException(status_code=409, detail="job is running")
        on_the_way = state == "done" and body.verdict in ("send_back", "disapprove") and bool(lander.on_the_way(job_id))
        if state not in ("awaiting_review", "needs_human") and not on_the_way:
            raise HTTPException(
                status_code=409,
                detail=f"job is {state}, not awaiting_review or needs_human",
            )

        worktree = job.get("worktree") or ""
        current_head, repo_dir = _job_head(job)
        if not current_head:
            raise HTTPException(status_code=400, detail="cannot resolve branch head")
        if body.head_sha != current_head:
            raise _StaleConflict(current_head)

        # Validate all verdict requirements BEFORE finalizing any draft.
        draft_comments = curator.store.list_review_comments(job_id, draft=True, limit=500)
        existing_unresolved = [
            c for c in curator.store.list_review_comments(job_id, draft=False, limit=500)
            if not int(c.get("resolved") or 0)
        ]
        if body.verdict == "disapprove" and not body.body.strip():
            raise HTTPException(status_code=422, detail="disapprove requires a reason (body)")
        if body.verdict == "send_back":
            has_comment = bool(draft_comments) or any(
                (c.get("body") or "").strip() or (c.get("suggestion") or "").strip()
                for c in existing_unresolved
            )
            if not body.body.strip() and not has_comment:
                raise HTTPException(
                    status_code=422,
                    detail="send_back requires a body, a comment, or a suggestion",
                )

        if on_the_way and not lander.take_back(job_id):
            raise HTTPException(status_code=409, detail="too late: the work was merged a moment ago")

        verdict_ref = f"verdict_{new_id('v')}"
        curator.store.finalize_review_comments(job_id, verdict_ref)

        if body.verdict == "comment":
            curator.store.append_event(
                job_id,
                "REVIEW_COMMENT",
                {
                    "job_id": job_id,
                    "verdict": "comment",
                    "body": body.body,
                    "author": body.author,
                    "head_sha": body.head_sha,
                    "idempotency_key": body.idempotency_key,
                    "verdict_ref": verdict_ref,
                },
                dedupe_key=f"review_comment_{job_id}_{body.idempotency_key}",
            )
            return {
                "job_id": job_id,
                "verdict": "comment",
                "state": state,
                "review": None,
                "head_sha": current_head,
            }

        if body.verdict == "approve":
            review = curator.record_review(job_id, "accepted", body.body)
            if landing.repositories() and current_head:
                lander.approve(job_id, current_head)
            curator.store.execute(
                "UPDATE jobs SET state=?, updated_at=? WHERE id=?",
                ("done", utc_now_iso(), job_id),
            )
            new_state = "done"
        elif body.verdict == "disapprove":
            review = curator.record_review(job_id, "rejected", body.body)
            curator.store.execute(
                "UPDATE jobs SET state=?, updated_at=? WHERE id=?",
                ("rejected", utc_now_iso(), job_id),
            )
            new_state = "rejected"
        else:
            # send_back: reviews row first, then reuse the queue_fixup closure.
            unresolved = [
                c for c in curator.store.list_review_comments(job_id, draft=False, limit=500)
                if not int(c.get("resolved") or 0)
            ]
            original_brief = _job_brief(job)
            # Use _resolve_diff_range to get the correct base (handles rebased branches)
            try:
                _worktree, _repo_dir, base_sha, actual_head, _branch_head, _base_kind = _resolve_diff_range(
                    job, None, None
                )
            except HTTPException:
                base_sha = str(job.get("base_sha") or "")
                actual_head = current_head
            issues: list[dict[str, Any]] = []
            for c in unresolved:
                file_path = c.get("file_path") or ""
                line_no = int(c.get("line") or c.get("start_line") or 0)
                code_line = _comment_code_line(
                    worktree, repo_dir, base_sha, actual_head, c
                )
                detail_parts = []
                if line_no:
                    detail_parts.append(f"line {line_no}")
                if code_line:
                    detail_parts.append(f"code: {code_line}")
                detail = (c.get("body") or "").strip()
                if detail_parts:
                    detail = f"{detail} ({'; '.join(detail_parts)})"
                if c.get("suggestion"):
                    detail += f" Suggestion: {c.get('suggestion')}"
                issues.append({
                    "severity": c.get("severity") or "medium",
                    "file": file_path or "(general)",
                    "detail": detail,
                })
            verdict_payload = {
                "verdict": "send_back",
                "summary": body.body,
                "issues": issues,
            }
            job_for_brief = dict(job)
            job_for_brief["brief"] = original_brief
            brief_path = briefs / f"fixup_{job_id}_{verdict_ref}.md"
            written = write_fixup_brief(job_for_brief, body.author, verdict_payload, brief_path)
            brief_path = Path(written)
            try:
                brief_content = brief_path.read_text(encoding="utf-8")
            except OSError:
                brief_content = ""
            supplemental: list[str] = []
            if original_brief and original_brief not in brief_content:
                supplemental.extend(["", "## Full original brief", "", original_brief])
            if body.body.strip() and body.body.strip() not in brief_content:
                supplemental.extend(["", "## Human verdict body", "", body.body])
            if unresolved:
                supplemental.extend(["", "## Unresolved comments", ""])
                for c in unresolved:
                    file_path = c.get("file_path") or "(general)"
                    line_no = int(c.get("line") or c.get("start_line") or 0)
                    code_line = _comment_code_line(worktree, repo_dir, base_sha, actual_head, c)
                    supplemental.append(
                        f"- {file_path}:{line_no} ({c.get('severity') or 'medium'}) {c.get('body') or ''}"
                    )
                    if code_line:
                        supplemental.append(f"  Code line: {code_line}")
                    if c.get("suggestion"):
                        supplemental.append(f"  Suggestion: {c.get('suggestion')}")
            if supplemental:
                with brief_path.open("a", encoding="utf-8") as fh:
                    fh.write("\n".join(supplemental) + "\n")

            round_row = curator.store.fetchone(
                "SELECT COALESCE(MAX(round), 0) AS top_round FROM reviews WHERE job_id=?", (job_id,)
            )
            fixup_round = int(round_row["top_round"]) + 1 if round_row else 1
            review = curator.record_review(job_id, "sent_back", body.body)
            queue_fixup(job, str(brief_path), fixup_round)
            new_state = "queued"

        curator.store.append_event(
            job_id,
            "REVIEW_VERDICT",
            {
                "job_id": job_id,
                "verdict": body.verdict,
                "decision": review.get("decision") if isinstance(review, dict) else None,
                "body": body.body,
                "author": body.author,
                "head_sha": body.head_sha,
                "idempotency_key": body.idempotency_key,
                "new_state": new_state,
            },
            dedupe_key=f"verdict_{job_id}_{body.idempotency_key}",
        )
        return {
            "job_id": job_id,
            "verdict": body.verdict,
            "state": new_state,
            "review": review,
            "head_sha": current_head,
        }

    @app.get("/api/jobs/{job_id}/file", dependencies=auth)
    def job_file_content(
        job_id: str,
        path: str,
        ref: str = "HEAD",
    ) -> dict[str, Any]:
        """Read a tracked UTF-8 text file at HEAD or a commit SHA, max 1 MB."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        _validate_relative_path(path, "path")
        if ref != "HEAD" and not cr.HEX_SHA_RE.match(ref):
            raise HTTPException(status_code=422, detail="ref must be a hex SHA or HEAD")
        worktree = job.get("worktree") or ""
        head_sha, repo_dir = _job_head(job)
        cwd = _git_cwd(worktree, repo_dir)
        if not cwd:
            raise HTTPException(status_code=400, detail="job has no worktree")
        actual_ref = head_sha if ref == "HEAD" else cr.get_commit_sha(cwd, ref, repo_dir=repo_dir)
        if not actual_ref:
            raise HTTPException(status_code=404, detail="ref not found")
        listing = cr._run_git(cwd, "ls-tree", "-r", actual_ref, "--", path)
        if not listing.strip():
            raise HTTPException(status_code=404, detail="file not tracked at ref")
        raw = cr.get_file_bytes(cwd, actual_ref, path, repo_dir=repo_dir)
        if raw is None:
            raise HTTPException(status_code=404, detail="file not found at commit")
        size = len(raw)
        if size > 1_000_000:
            raise HTTPException(status_code=413, detail="file exceeds 1 MB limit")
        if b"\x00" in raw:
            raise HTTPException(status_code=415, detail="file is not UTF-8 text")
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="file is not UTF-8 text") from exc
        blob_sha = cr._run_git(cwd, "rev-parse", f"{actual_ref}:{path}").strip()
        eol = "lf"
        if "\r\n" in content:
            eol = "crlf"
        elif "\r" in content and "\n" not in content.replace("\r\n", ""):
            eol = "cr"
        final_newline = content.endswith(("\n", "\r"))
        return {
            "path": path,
            "content": content,
            "blob_sha": blob_sha,
            "head_sha": head_sha or "",
            "eol": eol,
            "final_newline": final_newline,
            "size": size,
        }

    def _adapt_line_endings(content: str, existing: bytes | None) -> str:
        if existing is None:
            return content
        try:
            old_text = existing.decode("utf-8")
        except UnicodeDecodeError:
            return content
        if "\r\n" in old_text:
            if "\r\n" not in content and "\n" in content:
                return content.replace("\r\n", "\n").replace("\n", "\r\n")
            return content
        if "\r" in old_text and "\n" not in old_text:
            if "\r" not in content and "\n" in content:
                return content.replace("\n", "\r")
            return content
        return content

    def _edit_warnings(path: str, content: str | None) -> list[dict[str, Any]]:
        warnings: list[dict[str, Any]] = []
        if content is None:
            return warnings
        if path.endswith(".py"):
            try:
                compile(content, path, "exec")
            except SyntaxError as exc:
                warnings.append({
                    "path": path,
                    "line": exc.lineno or 1,
                    "text": f"Python syntax error: {exc.msg}",
                })
        elif path.endswith(".json"):
            try:
                json.loads(content)
            except json.JSONDecodeError as exc:
                warnings.append({
                    "path": path,
                    "line": exc.lineno or 1,
                    "text": f"JSON syntax error: {exc.msg}",
                })
        seen_conflict_start = False
        for idx, line in enumerate(content.splitlines(), start=1):
            if line.startswith("<<<<<<<"):
                seen_conflict_start = True
                warnings.append({
                    "path": path,
                    "line": idx,
                    "text": f"Conflict marker: {line[:120]}",
                })
            elif line.startswith("======="):
                if seen_conflict_start:
                    warnings.append({
                        "path": path,
                        "line": idx,
                        "text": f"Conflict marker: {line[:120]}",
                    })
            elif line.startswith(">>>>>>>"):
                if seen_conflict_start:
                    warnings.append({
                        "path": path,
                        "line": idx,
                        "text": f"Conflict marker: {line[:120]}",
                    })
                seen_conflict_start = False
        return warnings

    def _git_path_status(worktree: str, path: str) -> str:
        rc, out, _err = cr.run_git_status(worktree, "status", "--porcelain", "--", path)
        if rc != 0:
            return ""
        return out

    def _snapshot_paths(worktree: str, paths: list[str]) -> dict[str, bytes | None]:
        snapshot: dict[str, bytes | None] = {}
        root = Path(worktree)
        for path in paths:
            if path in snapshot:
                continue
            target = root / path
            try:
                if target.is_symlink() or target.is_file():
                    snapshot[path] = target.read_bytes()
                else:
                    snapshot[path] = None
            except OSError:
                snapshot[path] = None
        return snapshot

    def _restore_snapshot(worktree: str, snapshot: dict[str, bytes | None]) -> None:
        root = Path(worktree)
        for path, data in snapshot.items():
            target = root / path
            try:
                if data is None:
                    if target.exists() or target.is_symlink():
                        target.unlink()
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            except OSError:
                pass

    @app.post("/api/jobs/{job_id}/edits", dependencies=auth, status_code=201)
    def job_edits(job_id: str, body: EditsRequest) -> Any:
        """Commit multiple file edits as one commit, or none."""
        job = curator.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")

        key = body.idempotency_key
        stored = curator.store.get_idempotency_response("edits", job_id, key)
        if stored is not None:
            return JSONResponse(status_code=stored.get("status_code", 201), content=stored.get("body", {}))

        if not body.files:
            raise HTTPException(status_code=422, detail="files must not be empty")
        if not cr.HEX_SHA_RE.match(body.head_sha):
            raise HTTPException(status_code=422, detail="head_sha must be a 40-character hex SHA")
        worktree = job.get("worktree") or ""
        if not worktree or not (Path(worktree) / ".git").exists():
            raise HTTPException(status_code=400, detail="job has no worktree")
        if job.get("state") == "running":
            return _error_response(409, "running", "job is running")

        with _idempotency_lock:
            stored = curator.store.get_idempotency_response("edits", job_id, key)
            if stored is not None:
                return JSONResponse(status_code=stored.get("status_code", 201), content=stored.get("body", {}))
            if not curator.store.claim_idempotency("edits", job_id, key):
                stored = curator.store.get_idempotency_response("edits", job_id, key)
                if stored is not None:
                    return JSONResponse(status_code=stored.get("status_code", 201), content=stored.get("body", {}))
                return _error_response(409, "running", "an idempotent edit request is in progress")
            lease = curator.leases.acquire_worktree(
                worktree, f"review-edit:{job_id}:{uuid.uuid4().hex[:12]}"
            )
            if lease is None:
                curator.store.release_idempotency("edits", job_id, key)
                return _error_response(409, "running", "job worktree is busy")
            try:
                try:
                    response = _process_edits(job, worktree, body)
                except _StaleConflict as exc:
                    curator.store.release_idempotency("edits", job_id, key)
                    return _stale_response(exc.current_head, **exc.extra)
                except _UncommittedConflict as exc:
                    curator.store.release_idempotency("edits", job_id, key)
                    return _uncommitted_response(exc.path)
                except Exception:
                    curator.store.release_idempotency("edits", job_id, key)
                    raise
                curator.store.store_idempotency_response(
                    "edits", job_id, key, {"status_code": 201, "body": response}
                )
                return JSONResponse(status_code=201, content=response)
            finally:
                curator.leases.release(lease)

    def _process_edits(job: dict[str, Any], worktree: str, body: EditsRequest) -> dict[str, Any]:
        job_id = str(job["id"])
        current_head = cr.get_commit_sha(worktree, "HEAD") or ""
        if body.head_sha != current_head:
            raise _StaleConflict(current_head)

        validated: list[dict[str, Any]] = []
        paths_to_stage: list[str] = []
        snapshot_paths: list[str] = []
        warnings: list[dict[str, Any]] = []
        files_changed: list[dict[str, Any]] = []

        for edit in body.files:
            path = _validate_relative_path(edit.path, "path")
            new_path = edit.new_path
            if new_path is not None:
                new_path = _validate_relative_path(new_path, "new_path")
                if new_path == path:
                    new_path = None
            if _is_secret_path(path) or (new_path and _is_secret_path(new_path)):
                raise HTTPException(status_code=422, detail="cannot edit secrets files")
            _resolve_inside_repo(worktree, path, "path")
            if new_path:
                _resolve_inside_repo(worktree, new_path, "new_path")

            if _git_path_status(worktree, path).strip():
                raise _UncommittedConflict(path)
            if new_path and _git_path_status(worktree, new_path).strip():
                raise _UncommittedConflict(new_path)

            actual_blob = cr._run_git(worktree, "rev-parse", "--verify", f"HEAD:{path}").strip()
            tracked = bool(actual_blob)
            if edit.blob_sha is not None:
                if not cr.HEX_SHA_RE.match(edit.blob_sha):
                    raise HTTPException(status_code=422, detail="blob_sha must be a 40-character hex SHA")
                if not tracked or actual_blob != edit.blob_sha:
                    raise _StaleConflict(current_head, blob_sha=actual_blob, path=path)
            elif edit.content is not None and tracked:
                # blob_sha null means create; overwriting a tracked file needs its blob.
                raise _StaleConflict(current_head, blob_sha=actual_blob, path=path)

            if edit.content is None and not new_path and not tracked:
                raise HTTPException(status_code=422, detail="cannot delete an untracked file")
            if new_path:
                existing_new_blob = cr._run_git(worktree, "rev-parse", "--verify", f"HEAD:{new_path}").strip()
                if existing_new_blob or (Path(worktree) / new_path).exists():
                    raise HTTPException(status_code=422, detail="new_path already exists")
                rc_ign, _out, _err = cr.run_git_status(worktree, "check-ignore", "-q", "--", new_path)
                if rc_ign == 0:
                    raise HTTPException(status_code=422, detail="new_path is gitignored")
            if edit.blob_sha is None and edit.content is not None:
                rc_ign, _out, _err = cr.run_git_status(worktree, "check-ignore", "-q", "--", path)
                if rc_ign == 0:
                    raise HTTPException(status_code=422, detail="file is gitignored")

            validated.append({
                "path": path,
                "new_path": new_path,
                "content": edit.content,
                "blob_sha": edit.blob_sha,
                "tracked": tracked,
                "actual_blob": actual_blob,
            })
            paths_to_stage.append(path)
            snapshot_paths.append(path)
            if new_path:
                paths_to_stage.append(new_path)
                snapshot_paths.append(new_path)

            check_path = new_path or path
            if edit.content is not None:
                warnings.extend(_edit_warnings(check_path, edit.content))
            if edit.content is None and not new_path:
                files_changed.append({"path": path, "action": "deleted"})
            elif new_path:
                files_changed.append({"path": path, "action": "renamed", "new_path": new_path})
            elif edit.blob_sha is None:
                files_changed.append({"path": path, "action": "created"})
            else:
                files_changed.append({"path": path, "action": "modified"})

        # Preserve unique paths in order.
        paths_to_stage = list(dict.fromkeys(paths_to_stage))
        snapshot = _snapshot_paths(worktree, snapshot_paths)
        committed = False
        try:
            for item in validated:
                path = item["path"]
                new_path = item["new_path"]
                content = item["content"]
                target = Path(worktree) / path
                existing_bytes = None
                if item["tracked"] and target.exists():
                    try:
                        existing_bytes = target.read_bytes()
                    except OSError:
                        existing_bytes = None
                if new_path:
                    new_target = Path(worktree) / new_path
                    new_target.parent.mkdir(parents=True, exist_ok=True)
                    if content is None:
                        data = existing_bytes if existing_bytes is not None else b""
                        new_target.write_bytes(data)
                    else:
                        adapted = _adapt_line_endings(content, existing_bytes)
                        new_target.write_bytes(adapted.encode("utf-8"))
                    if target.exists() or target.is_symlink():
                        target.unlink()
                elif content is None:
                    if target.exists() or target.is_symlink():
                        target.unlink()
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    adapted = _adapt_line_endings(content, existing_bytes)
                    target.write_bytes(adapted.encode("utf-8"))

            add_rc, add_out, add_err = cr.run_git_status(
                worktree, "add", "-A", "--", *paths_to_stage
            )
            if add_rc != 0:
                raise HTTPException(status_code=500, detail=f"git add failed: {add_err or add_out}")
            env = os.environ.copy()
            env["GIT_AUTHOR_NAME"] = body.author
            env["GIT_AUTHOR_EMAIL"] = f"{body.author}@curator"
            env["GIT_COMMITTER_NAME"] = "Curator"
            env["GIT_COMMITTER_EMAIL"] = "curator@alpaca"
            try:
                commit_proc = subprocess.run(
                    ["git", "commit", "-m", body.message, "--", *paths_to_stage],
                    cwd=worktree,
                    capture_output=True,
                    text=True, errors="replace",
                    env=env,
                    timeout=60,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise HTTPException(status_code=500, detail=f"commit failed: {exc}") from exc
            if commit_proc.returncode != 0:
                combined = f"{commit_proc.stdout}\n{commit_proc.stderr}"
                if "nothing to commit" in combined.lower() or "no changes added" in combined.lower():
                    raise HTTPException(status_code=422, detail="no changes to commit")
                raise HTTPException(status_code=500, detail=f"commit failed: {commit_proc.stderr.strip()}")
            committed = True
        except Exception:
            if not committed:
                _restore_snapshot(worktree, snapshot)
                with suppress(Exception):
                    cr.run_git_status(worktree, "reset", "-q", "HEAD", "--", *paths_to_stage)
            raise

        new_sha = cr.get_commit_sha(worktree, "HEAD") or ""
        curator.store.append_event(
            job_id,
            "MANUAL_EDIT",
            {
                "job_id": job_id,
                "commit_sha": new_sha,
                "author": body.author,
                "message": body.message,
                "files_changed": files_changed,
            },
            dedupe_key=f"manual_edit_{job_id}_{body.idempotency_key}",
        )
        with suppress(Exception):
            curator.store.mark_comments_outdated(job_id, new_sha)
        return {
            "head_sha": new_sha,
            "commit": new_sha,
            "files_changed": files_changed,
            "warnings": warnings,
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

    # ---------------------------------------------------------------
    # Harness registry and session API endpoints
    # ---------------------------------------------------------------

    @app.get("/api/harnesses", dependencies=auth)
    def harness_registry() -> dict[str, Any]:
        """Return the full harness registry state.

        Each harness entry contains: display name, truthful install status,
        version, sign-in status, capability flags, pricing tier, and an
        ``allowed`` flag. Subscription harnesses are always reported truthfully
        but ``allowed`` is false unless named in CURATOR_SUBSCRIPTION_HARNESSES;
        job submission rejects a disallowed harness with 422.
        """
        return curator.harness_registry()

    @app.get("/api/harness-sessions", dependencies=auth)
    def harness_sessions(
        harness: str = Query(...),
        cwd: str | None = Query(default=None),
        limit: int = Query(default=50),
        after: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """List sessions for a given harness.

        ``harness`` must be one of the registered harness names.
        Sessions are limited to worktree roots (``CURATOR_WORKTREE_ROOTS``)
        plus any operator opt-in folders in ``CURATOR_HISTORY_FOLDERS``.
        Results are paged with ``after`` cursor (session id).
        Session text is redacted for chat safety.
        Returns session summaries and a total count.
        """
        if harness not in HARNESS_NAMES:
            raise HTTPException(status_code=422, detail=f"harness must be one of: {', '.join(HARNESS_NAMES)}")
        roots = history_roots()
        result = curator.harness_sessions(harness, cwd=cwd)
        sessions = result.get("sessions", [])
        # Filter to the roots a harness session may live in
        filtered: list[dict[str, Any]] = []
        for s in sessions:
            sw = s.get("directory") or s.get("worktree") or ""
            if harness in IMPORTED_HARNESSES or (sw and _inside(Path(sw), roots)):
                # Redact sensitive text
                s = {k: (_redact_line(v) if isinstance(v, str) else v) for k, v in s.items()}
                filtered.append(s)
        total = len(filtered)
        # Simple paging: return all if limit not set, otherwise slice.
        # The cursor is exclusive: the page after "s2" starts at the session
        # following it, never at the cursor itself.
        if limit > 0:
            start_idx = 0
            if after:
                idx = next((i for i, s in enumerate(filtered) if s.get("id") == after), None)
                start_idx = 0 if idx is None else idx + 1
            filtered = filtered[start_idx:start_idx + limit]
        return {
            "harness": harness,
            "sessions": filtered,
            "count": total,
        }

    def _redact_value(value: Any) -> Any:
        if isinstance(value, str):
            return _redact_line(value)
        if isinstance(value, list):
            return [_redact_value(v) for v in value]
        if isinstance(value, dict):
            return {k: _redact_value(v) for k, v in value.items()}
        return value

    @app.get("/api/harness-sessions/{harness}/{session_id}/messages", dependencies=auth)
    def harness_session_messages(
        harness: str,
        session_id: str,
        limit: int = Query(default=40),
        cwd: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Read messages from a harness session.

        Returns the newest messages (up to ``limit``) in the shape that
        ``session_notes.message_text`` already understands, sanitised for
        chat. Unknown records are skipped; big files are read in parts.

        The ``cwd`` parameter is informational: the harness client resolves
        a stable runtime directory at send time. Only sessions whose working
        directory is inside a worktree root or an operator opt-in folder in
        ``CURATOR_HISTORY_FOLDERS`` are accessible.
        """
        roots = history_roots()
        # Resolve the session by id without listing all sessions.
        session = find_harness_session(harness, session_id, cwd=cwd)
        session_dir = ""
        if session is not None:
            session_dir = session.directory or ""
        if session is None:
            # Fall back to job lookup for backwards compatibility
            job = curator.job(session_id)  # type: ignore[attr-defined]
            if job is None or not _inside(Path(job.get("worktree", "")), roots):
                raise HTTPException(status_code=404, detail="session not found or access denied")
            session_dir = str(job.get("worktree") or "")
        # Check access against the session's own working directory.
        # An imported session was chosen by a person, and its folder is a path on another machine or outside the container.
        if harness not in IMPORTED_HARNESSES and (not session_dir or not _inside(Path(session_dir), roots)):
            raise HTTPException(status_code=403, detail="session outside allowed worktree roots")
        result = curator.harness_session_messages(harness, session_id, cwd=cwd, limit=limit)
        # Redact any sensitive text in returned messages (recursive).
        messages = result.get("messages", [])
        redacted = [_redact_value(m) for m in messages]
        return {"harness": harness, "session_id": session_id, "messages": redacted, "note": result.get("note", "")}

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
            assignments = ",".join(updates)
            curator.store.execute(f"UPDATE task_files SET {assignments} WHERE id=?", tuple(params))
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

    @app.get("/api/costs", dependencies=auth)
    def costs_endpoint(
        group: str | None = None,
        from_: str | None = Query(None, alias="from"),
        to: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate cost data from attempts.

        Query params:
            group: day, week, month, model, provider, project, job, kind, or none (overall only)
            from: start date (YYYY-MM-DD)
            to: end date (YYYY-MM-DD)
            model: filter by model native_id
            provider: filter by provider_id
            project: filter by worktree repo name
        """
        try:
            return curator.costs(
                group=group,
                from_date=from_,
                to_date=to,
                model=model,
                provider=provider,
                project=project,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/costs.csv", dependencies=auth)
    def costs_csv_endpoint(
        group: str | None = None,
        from_: str | None = Query(None, alias="from"),
        to: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        project: str | None = None,
    ) -> Response:
        """Same data as /api/costs but as CSV for spreadsheet import."""
        data = curator.costs(
            group=group,
            from_date=from_,
            to_date=to,
            model=model,
            provider=provider,
            project=project,
        )

        def escape_cell(value: Any) -> str:
            # Prepend an apostrophe so spreadsheets do not parse a cell
            # starting with = + - @ as a formula. Escape BEFORE the csv
            # writer gets the cell, never post-process the finished text.
            s = str(value) if value is not None else ""
            if s and s[0] in ("=", "+", "-", "@"):
                return "'" + s
            return s

        output = io.StringIO()
        writer = csv.writer(output)

        def writerow(cells: list[Any]) -> None:
            writer.writerow([escape_cell(cell) for cell in cells])

        writerow(["group", "paid_usd", "would_have_cost_usd", "tokens_input", "tokens_output",
                  "tokens_reasoning", "tokens_cache_read", "tokens_cache_write", "tokens_total",
                  "attempts", "jobs"])

        overall = data["overall"]
        writerow([
            "overall",
            overall["paid_usd"],
            overall["would_have_cost_usd"],
            overall["tokens"]["input"],
            overall["tokens"]["output"],
            overall["tokens"]["reasoning"],
            overall["tokens"]["cache_read"],
            overall["tokens"]["cache_write"],
            overall["tokens"]["total"],
            overall["attempts"],
            overall["jobs"],
        ])

        for row in data["rows"]:
            writerow([
                row["group"],
                row["paid_usd"],
                row["would_have_cost_usd"],
                row["tokens"]["input"],
                row["tokens"]["output"],
                row["tokens"]["reasoning"],
                row["tokens"]["cache_read"],
                row["tokens"]["cache_write"],
                row["tokens"]["total"],
                row["attempts"],
                row["jobs"],
            ])

        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=costs.csv"},
        )

    @app.exception_handler(KeyError)
    async def missing(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"not found: {exc}"})

    @app.exception_handler(RejectionReasonRequired)
    async def rejection_needs_reason(_request: Request, exc: RejectionReasonRequired) -> JSONResponse:
        # A rejection without a reason is refused where it was given, with the
        # plain words the caller needs to fill it in.
        return JSONResponse(status_code=422, content={"detail": str(exc)})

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
