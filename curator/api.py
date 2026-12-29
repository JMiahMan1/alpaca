"""The in-process curator API.

Phase 1 runs the same package on the host, so the API is a library facade: the
CLI is an API client, never a second database writer. Discovery, probing,
policy selection, and job supervision are composed here; a later phase binds the
same methods to the HTTP service on 127.0.0.1:11436.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from . import self_recovery
from .catalog import Catalog, RefreshReport
from .compact import recheck_event_payload, selection_event_payload
from .events import event_line
from .harness import OPENCODE_BIN, STRIP_ANSI, HarnessClient, OpenCodeClient, session_created
from .harnesses import (  # noqa: F401 (HARNESS_NAMES re-exported for server.py)
    HARNESS_NAMES,
    HARNESS_REGISTRY,
    subscription_harness_allowed,
)
from .history_reader import list_harness_sessions, read_harness_messages
from .lessons import LessonBook
from .own_changes import comparison_point, own_commits
from .policy import (
    Constraints,
    FreeExhaustionCertificate,
    Selection,
    active_approvals,
    is_chat_model,
    is_denied,
    is_free_route,
    select,
)
from .pricing import (
    calculate_cost_microusd,
    calculate_incremental_costs,
    canonical_model_key,
    extract_session_tokens,
    family_model_key,
    resolve_commercial_rates,
)
from .probes import (
    DIRECT_PROBE_MAX_CONCURRENT,
    RECOVERABLE_STATES,
    RECOVERY_CADENCE_S,
    RECOVERY_CADENCE_WAITING_S,
    ProbeRunner,
    RouteProbeState,
    classify_output,
)
from .provider_status import ProviderRegistry, provider_vision_caveat
from .reviewer import (
    DEFAULT_REVIEWER_TIMEOUT_S,
    FINISH_TIMEOUT_S,
    MAX_AI_FIXUP_ROUNDS,
    MAX_REVIEWER_ATTEMPTS,
    RESTATE_TIMEOUT_S,
    approval_counts,
    build_finish_prompt,
    build_lost_mention_prompt,
    build_restate_prompt,
    build_review_prompt,
    build_takeover_prompt,
    collect_review_context,
    filter_part_issues,
    lost_in_part,
    parse_review_verdict,
    rank_reviewer_routes,
    reviewer_timeout,
    verdict_mentions_lost,
    write_fixup_brief,
)
from .roster import ModelRoster, create_roster
from .router import ROUTE_COOLDOWN_STATES, Router
from .scheduler import LaneScheduler, LeaseManager
from .sessions import cleanup_sweep, record_sweep
from .store import Store, env_flag, epoch_to_iso, get_cooling_routes, iso_to_epoch, record_route_failure, utc_now_iso
from .supervisor import Supervisor, SupervisorConfig, resolve_step_size, worker_report_path
from .turned_back import (
    TurnedBackMixin,
    diagnosis_at,
    has_new_approach,
    only_small_remarks,
    small_remarks_were_sent,
    stop_at,
    turned_back_counts,
)
from .work import (
    WorkTallyMixin,
    _parse_work_iso,
    _project_from_worktree,
    _project_of_removed_folder,
)

log = logging.getLogger("curator.api")

API_VERSION = 1
DEFAULT_KIND = "backend_agentic"
DEFAULT_LANE = 3
DEFAULT_PRIORITY = 3

# Probe tiers a manual probe or sweep may run. ``both`` runs the text tier and
# then the tool-call tier, so one call proves chat and agent eligibility.
PROBE_TIERS = ("text", "tool_call", "both")

# A single on-demand sweep probes at most this many routes; the rest wait.
PROBE_SWEEP_MAX = 25
#: Concurrent probe workers inside one sweep.
PROBE_SWEEP_WORKERS = 3
#: Blocked siblings probed at once when an account answers again.
RECOVERY_SIBLINGS = 6

# Friendly names for the provider summary. A provider without an entry falls
# back to its registry id, so an unknown provider is still shown, never hidden.
PROVIDER_LABELS = {
    "openrouter": "OpenRouter",
    "orcarouter": "OrcaRouter",
    "opencode": "OpenCode",
    "opencode_zen": "OpenCode Zen",
    "nvidia": "NVIDIA NIM",
    "google": "Google",
    "cohere": "Cohere",
    "cloudflare": "Cloudflare",
    "groq": "Groq",
    "huggingface": "Hugging Face",
    "local_proxy": "Local",
}

# The health breakdown the provider summary reports, in probe-taxonomy order.
PROVIDER_SUMMARY_STATES = (
    "ok",
    "rate_limited",
    "quota_exhausted",
    "unavailable",
    "safety_blocked",
    "transport_error",
    "capacity_limited",
    "paid_only",
    "unknown",
)

# States whose reset time moves the provider's earliest_reset_at forward.
PROVIDER_THROTTLED_STATES = frozenset({"rate_limited", "quota_exhausted", "capacity_limited"})

# States that mean the provider is not simply healthy: any of them on a route
# makes the provider summary ``degraded``.
PROVIDER_PROBLEM_STATES = frozenset(
    {"rate_limited", "quota_exhausted", "unavailable", "safety_blocked", "transport_error",
     "capacity_limited", "paid_only"}
)

# States that have not finished yet, and the events that mark the end of one.
# NEEDS_HUMAN rides alongside DONE, FAILED and CANCELLED for forward
# compatibility; the supervisor does not emit it yet.
ACTIVE_JOB_STATES = frozenset({"requested", "queued", "running", "cancelling"})
TERMINAL_EVENT_TYPES = ("DONE", "FAILED", "CANCELLED", "NEEDS_HUMAN")
TITLE_MAX_CHARS = 120

# Bounds for the monitoring overview (GET /api/jobs/overview) and its log
# tails. The overview is a bounded operator read: it never walks unbounded
# history, and a log tail never returns more than LOG_TAIL_MAX lines nor reads
# more than LOG_TAIL_MAX_BYTES off a log file.
OVERVIEW_DEFAULT_LIMIT = 30

# Minimum seconds between two recheck-triggered catalog refreshes. The
# capable-model recheck runs once per job that finds no available model;
# without this cooldown a burst of such jobs would storm the providers with
# discovery passes. The re-selection itself always runs against the catalog
# as it stands, so a throttled refresh only skips the discovery pass.
RECHECK_REFRESH_COOLDOWN_S = 30.0
#: How long one model's answer to "are you there" counts for every job.
ASK_AGAIN_AFTER_S = 45.0
#: A provider that cannot be asked is tried with a real job at most this often.
ASK_BY_TRYING_S = 300.0
OVERVIEW_MAX_LIMIT = 200
LOG_TAIL_DEFAULT = 20
LOG_TAIL_MAX = 200
LOG_TAIL_MAX_BYTES = 256 * 1024
#: A worker report is small JSON; anything larger is treated as unreadable
#: rather than parsed in full.
REPORT_MAX_BYTES = 256 * 1024

#: Model ids and provider ids that mean "a local model on this machine". The
#: operator's standing question is whether a job used a local model, so the
#: flag is derived from both the native model id and the route's provider.
LOCAL_MODEL_PREFIXES = ("alpaca-local/",)
LOCAL_PROVIDER_IDS = frozenset({"alpaca-local", "local_proxy"})

#: Secret-like values are never returned in a log tail: bearer tokens,
#: assignments to secret-looking key names (bare or JSON-quoted), and
#: vendor-prefixed API keys. The patterns are deliberately broad; a false
#: positive costs the operator one redacted word, a miss leaks a credential.
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)([\"']?(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token"
        r"|client[_-]?secret|password|passwd|secret[_-]?key|token|authorization)[\"']?\s*[=:]\s*)"
        r"(\"[^\"]*\"|'[^']*'|\S+)"
    ),
    re.compile(r"\b(?:sk|pk|rk|sess)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
)


def _redact_line(line: str) -> str:
    """Replace secret-like values in one log line with ``[redacted]``."""
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            line = pattern.sub(lambda m: (m.group(1) or "") + "[redacted]", line)
        else:
            line = pattern.sub("[redacted]", line)
    return line


def is_local_model(model: str | None, provider_id: str | None = None) -> bool:
    """True when a model id (or its route's provider) marks a local model."""
    if model and str(model).startswith(LOCAL_MODEL_PREFIXES):
        return True
    return bool(provider_id) and str(provider_id) in LOCAL_PROVIDER_IDS


def provider_from_model(model: str | None) -> str | None:
    """The provider prefix of a native model id, or None when there is none.

    Online model ids are ``provider/model`` (e.g. ``vendor/model-name``).
    The prefix is whatever sits before the first ``/``; no known-provider
    list is consulted, so a new provider needs no code change. Ids without
    a ``/`` (local models, bare quant names) have no provider prefix.
    """
    if not model:
        return None
    text = str(model)
    head, sep, _tail = text.partition("/")
    if not sep or not head:
        return None
    return head


#: Job states that mean a job occupies its worktree right now. Used to derive
#: a wait reason for queued jobs when the dispatcher cannot answer directly.
RUNNING_JOB_STATES = frozenset({"running", "cancelling", "paused_checking", "starting"})


class ReviewerRefused(RuntimeError):
    """The provider turned a reviewer away; ``state`` says how, in the words of the probes."""

    def __init__(self, state: str, detail: str) -> None:
        super().__init__(detail)
        self.state = state


class LocalProbeBusy(RuntimeError):
    """A local single-GPU probe is already running; the single-GPU slot is busy.

    Raised by :meth:`CuratorAPI.probe_route` when a second on-demand probe for a
    local route arrives while another holds the concurrency-group lock. The HTTP
    layer turns this into a 409 Conflict so curl-retry pileups cannot stack
    multiple 30 GB GGUF swaps on the RTX 4060.
    """


class RejectionReasonRequired(ValueError):
    """A rejection decision arrived without a plain-word reason.

    Raised by :meth:`CuratorAPI.record_review` (and the continuation flow) when
    the decision is ``rejected`` but the note is empty. The HTTP layer turns this
    into a 422 with the message so callers learn exactly what to fill in.
    """


#: Shown for jobs rejected before reasons were required; never invented.
NO_RECORDED_REASON = "No reason was recorded"


#: Concurrency groups that hold the single local GPU slot. A probe for a route
#: in one of these groups serializes against every other probe in the same
#: group, so at most one local probe ever runs at a time.
LOCAL_CONCURRENCY_GROUPS = frozenset({"local:single-gpu"})


def _parse_iso(value: str) -> datetime:
    """Parse an ISO timestamp; a naive value is read as UTC."""
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        return stamp.replace(tzinfo=UTC)
    return stamp


def _service_tz() -> ZoneInfo:
    """Return the service's configured timezone from TZ env var, defaulting to UTC."""
    tz_name = os.environ.get("TZ", "UTC").strip() or "UTC"
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return UTC


def _parse_date_in_service_tz(date_str: str) -> date:
    """Parse a YYYY-MM-DD date string as a date in the service timezone."""
    svc_tz = _service_tz()
    # Parse as midnight in service timezone
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=svc_tz)
    return dt.date()


def _brief_heading_and_fallback(brief_path: str) -> tuple[str | None, str | None]:
    """Return (heading_title, fallback_title) from a brief file.

    The heading is the first '# ' line. The fallback is the first non-empty
    meaningful line with leading markdown markers stripped, used for historical
    briefs that have no '# ' heading.
    """
    try:
        with open(brief_path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return None, None
    heading = None
    for line in lines:
        if line.startswith("# "):
            heading = line[2:].strip()[:TITLE_MAX_CHARS] or None
            break
    fallback = None
    for line in lines:
        cleaned = line.lstrip("#-* \t").strip()
        if cleaned:
            fallback = cleaned[:TITLE_MAX_CHARS] or None
            break
    return heading, fallback


def _brief_title(brief_path: str) -> str | None:
    """First '# ' heading of the brief file, cut to 120 characters.

    For historical briefs with no '# ' heading, falls back to the first
    non-empty meaningful line (leading '#', '-', '*', and whitespace stripped)
    so older jobs still display a readable title instead of a raw job id.
    ``None`` when the file cannot be read or carries no meaningful text.
    """
    heading, fallback = _brief_heading_and_fallback(brief_path)
    return heading or fallback


def _brief_summary(brief_path: str | None, max_chars: int = 4000) -> str | None:
    """The brief's text content, truncated, or None when unreadable/empty.

    Returned so the operator can see what a job was asked to do without
    opening the worktree. Bounded to ``max_chars`` to keep payloads small.
    """
    if not brief_path:
        return None
    try:
        text = Path(brief_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    text = text.strip()
    if not text:
        return None
    if len(text) > max_chars:
        return text[:max_chars] + "\n...[truncated]"
    return text


def _review_note(ci_evidence_json: Any) -> str | None:
    """The plain-word note stored in a reviews row's ci_evidence_json, or None.

    Returns None for missing or empty notes so callers can tell "no reason was
    recorded" from a real reason; never invents a reason.
    """
    if not ci_evidence_json:
        return None
    try:
        data = json.loads(ci_evidence_json) if isinstance(ci_evidence_json, str) else ci_evidence_json
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    note = str(data.get("note") or "").strip()
    return note or None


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
    harness: str = "opencode"  # the harness this job runs on (see HARNESS_NAMES)
    title: str | None = None  # explicit job title; falls back to the brief heading
    plan_item: str | None = None  # the plan-file heading this job works on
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


def job_artifact_dir(job_id: str, root: str | None = None, *, create: bool = True) -> Path:
    """Brief-adjacent artifact directory: the worker report lives here.

    ``create=False`` resolves the path without touching the filesystem, for
    read-only callers (the monitoring overview) that must not create
    directories as a side effect of a query. When ``root`` is not given the
    ``CURATOR_JOBS_DIR`` environment variable selects the artifact root, so
    test runs can keep artifacts out of the repository tree.
    """
    if root is None:
        root = os.environ.get("CURATOR_JOBS_DIR", "").strip() or "data/curator/jobs"
    path = Path(root) / job_id
    if create:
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


#: One part of a large change has its answer; the job has not.
PART_REVIEWED = "part_reviewed"


class CuratorAPI(WorkTallyMixin, TurnedBackMixin):
    """One facade over discovery, probing, policy, and supervision."""

    def __init__(
        self,
        store: Store | None = None,
        *,
        harness: HarnessClient | None = None,
        harnesses: dict[str, HarnessClient] | None = None,
        launcher: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.time,
        probe_executor: Callable[[str, str, float, str], Any] | None = None,
        supervisor_config: SupervisorConfig | None = None,
        printer: Callable[[str], None] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        opencode_config_dir: str | Path | None = None,
    ) -> None:
        self.store = store or Store()
        self.clock = clock
        self.harness = harness
        # Every harness a job may run on, by name. The default harness is
        # always the OpenCode client (catalog discovery and probes run
        # through it); the registry lets a job resolve the client its row
        # names. Without an explicit registry the default alone is registered.
        self.harnesses: dict[str, HarnessClient] = (
            {str(name): client for name, client in harnesses.items()}
            if harnesses is not None
            else ({"opencode": self.harness} if self.harness is not None else {})
        )
        self.launcher = launcher
        self.probe_executor = probe_executor
        # Optional callback that runs one selected reviewer route on a job's
        # brief+diff and returns a raw text verdict. Defaults to running the
        # reviewer route through the harness/probe executor; a test harness can
        # inject a fake. When the route is local, it must respect the
        # local:single-gpu lock (one local run at a time).
        self.review_executor: Callable[[dict[str, Any], str, str], str] | None = None
        # Optional callback invoked by ai_review_job to queue an AI fixup run
        # back onto the job queue: (job, fixup_brief_path, fixup_round). Set by
        # the HTTP service so fixups re-enter the priority queue.
        self.on_queue_fixup: Callable[..., Any] | None = None
        # Optional callback that answers why a queued job has not started:
        # (job_id) -> short reason or None. Set by the HTTP service to the
        # live JobDispatcher; without it a worktree/capacity fallback is used.
        self.wait_reason_for: Callable[[str], str | None] | None = None
        # Set by a server that reviews finished jobs itself.
        self.server_reviews_jobs = False
        #: The provider each running review asks right now.
        self._reviewing: dict[str, str] = {}
        self._reviewing_lock = threading.Lock()
        # Optional callback that returns a structured queued reason dict for a
        # queued job, or None when not queued. Set by the HTTP service.
        self.queued_reason_for: Callable[[str], dict[str, Any] | None] | None = None
        self.catalog = Catalog(self.store, clock=clock)
        self.opencode_config_dir = opencode_config_dir
        self.probes = ProbeRunner(self.store, executor=probe_executor, clock=clock)
        self.registry = ProviderRegistry(self.store, clock=clock)
        # One on-demand sweep at a time: a second request while the first runs
        # is refused rather than queued, so probes never stack up.
        self._probe_sweep_lock = threading.Lock()
        # Epoch of the last recheck-triggered catalog refresh, for the
        # recheck refresh cooldown (RECHECK_REFRESH_COOLDOWN_S).
        self._last_recheck_refresh = 0.0
        self._asked_lock = threading.Lock()
        self._asked: dict[str, tuple[float, bool]] = {}
        # Per-concurrency-group probe locks: at most one probe per group at a
        # time. Local routes share ``local:single-gpu``, so this serializes all
        # local probes on the single GPU and prevents GGUF VRAM thrashing.
        self._probe_locks: dict[str, threading.Lock] = {}
        self._probe_locks_guard = threading.Lock()
        # Roster rebuild lock: prevents concurrent roster rebuild threads.
        self._roster_rebuild_running = False
        self.leases = LeaseManager(self.store, clock=clock)
        # The quiesce callback reaches the supervisor, which owns the sessions;
        # it is resolved at call time because the supervisor is built below.
        self.router = Router(clock=clock, leases=self.leases, interrupt=self._quiesce_entry, store=self.store)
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
            harness_for=self.harness_for,
        )
        self.supervisor.answering_now = self.answering_now
        self._tokens_checked: set[str] = set()
        self.lessons = LessonBook(self.store, redact=_redact_line)
        # Roster cache: built at first use, kept for 60s, rebuilt in background
        self._roster: ModelRoster | None = None
        self._roster_lock = threading.Lock()
        self._roster_built_at: float = 0.0
        self._roster_build_failed_logged: bool = False

    def _build_roster(self) -> ModelRoster:
        """Build a fresh ModelRoster. Called in a worker thread."""
        orchestrator_route_id = os.environ.get("CURATOR_ORCHESTRATOR_ROUTE")
        return create_roster(self.store, self, orchestrator_route_id)

    def _rebuild_roster_background(self) -> None:
        """Rebuild roster in a worker thread so no request waits."""
        try:
            new_roster = self._build_roster()
            with self._roster_lock:
                self._roster = new_roster
                self._roster_built_at = self.clock()
        except Exception:
            log.exception("Background roster rebuild failed")
        finally:
            with self._probe_locks_guard:
                self._roster_rebuild_running = False

    def _get_roster(self) -> ModelRoster | None:
        """Get roster, building at first use and refreshing after 60s in background."""
        now = self.clock()
        with self._roster_lock:
            # First use: build synchronously
            if self._roster is None:
                try:
                    self._roster = self._build_roster()
                    self._roster_built_at = now
                    self._roster_build_failed_logged = False
                except Exception:
                    log.exception("Initial roster build failed; reviewer selection will fall back to strong-first order")
                    self._roster_build_failed_logged = True
                    return None
            # Cache expired: trigger background rebuild, return stale roster
            elif now - self._roster_built_at > 60.0:
                # Only trigger one rebuild at a time; skip if already rebuilding.
                with self._probe_locks_guard:
                    if self._roster_rebuild_running:
                        pass  # caller gets stale roster without waiting
                    else:
                        self._roster_rebuild_running = True
                        threading.Thread(
                            target=self._rebuild_roster_background,
                            name="curator-roster-rebuild",
                            daemon=True,
                        ).start()
        return self._roster

    @property
    def roster(self) -> ModelRoster | None:
        """Cached model roster (60s TTL, background rebuild)."""
        return self._get_roster()

    def _quiesce_entry(self, entry: Any) -> None:
        """Router quiesce: interrupt the session a same-route retry left behind."""
        self.supervisor.interrupt_last_session(entry)

    def harness_for(self, name: str) -> HarnessClient | None:
        """The registered client for one harness name, or None when unknown.

        Callers that must have a client (a job runner about to launch one)
        raise on None; housekeeping (the cleanup sweep) skips on None.
        """
        return self.harnesses.get(str(name or "").strip().lower())

    # ------------------------------------------------------------------ read
    def catalog_snapshot(self) -> list[dict[str, Any]]:
        return self.catalog.routes()

    def refresh_catalog(self, *, engines: Sequence[tuple[str, str]] | None = None) -> RefreshReport:
        """Discovery union: OpenCode, online_providers, and local engines."""
        kwargs: dict[str, Any] = {"opencode_client": self.harness}
        if engines is not None:
            kwargs["engines"] = engines
            # Hermetic local-only refresh: no real network calls.
            kwargs["include_openrouter_public"] = False
            kwargs["online_provider_factory"] = lambda: type("_Empty", (), {"get_available_models": lambda self: []})()
        if os.environ.get("CURATOR_NO_ONLINE"):
            # A hermetic refresh: no hosted discovery, local routes only.
            kwargs["online_provider_factory"] = lambda: type("_Empty", (), {"get_available_models": lambda self: []})()
            kwargs["include_openrouter_public"] = False
        kwargs["opencode_config_dir"] = self.opencode_config_dir
        kwargs["proxy_url"] = os.environ.get("PROXY_URL")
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
                    "free_tier": bool(route.get("free_tier", 0)),
                    "max_request_tokens": route.get("max_request_tokens"),
                    "privacy_class": route["privacy_class"],
                    "text_state": state.text_state,
                    "tool_state": state.tool_state,
                    "chat_eligible": self.probes.chat_eligible(str(route["id"])),
                    "job_eligible": self.probes.job_eligible(str(route["id"])),
                    "reset_at": state.text_reset_at,
                }
            )
        return rows

    def _probe_lock_for(self, group: str) -> threading.Lock:
        """The lock for a concurrency group, creating it on first use."""
        with self._probe_locks_guard:
            lock = self._probe_locks.get(group)
            if lock is None:
                lock = threading.Lock()
                self._probe_locks[group] = lock
            return lock

    @contextlib.contextmanager
    def _probe_slot(self, route: dict[str, Any]):
        """Acquire the concurrency-group probe lock for one route.

        Local routes share the single-GPU slot, so at most one local probe runs
        at a time. The acquire is non-blocking: a concurrent probe for the same
        group raises :class:`LocalProbeBusy` instead of stacking up on
        llama-server. Hosted routes are not gated by this lock.
        """
        group = str(route.get("concurrency_group") or "")
        if group not in LOCAL_CONCURRENCY_GROUPS:
            yield
            return
        lock = self._probe_lock_for(group)
        acquired = lock.acquire(blocking=False)
        if not acquired:
            raise LocalProbeBusy(f"local single-gpu slot busy with another probe ({group})")
        try:
            yield
        finally:
            lock.release()

    @contextlib.contextmanager
    def _local_probe_guard(self, route: dict[str, Any]):
        """Acquire the single-GPU lock when the reviewer route is local.

        A local route (concurrency_group == 'local:single-gpu' or
        privacy_class == 'local') holds the single GPU, so an AI review on a
        local Qwen4 can never collide with another local probe or run. Hosted
        routes are not gated. The acquire is non-blocking: a concurrent local
        review raises :class:`LocalProbeBusy`.
        """
        group = str(route.get("concurrency_group") or "")
        privacy = str(route.get("privacy_class") or "")
        is_local = group == "local:single-gpu" or privacy == "local"
        if not is_local:
            yield
            return
        lock = self._probe_lock_for(group or "local:single-gpu")
        acquired = lock.acquire(blocking=False)
        if not acquired:
            raise LocalProbeBusy(f"local single-gpu slot busy with another local run ({group or 'local'})")
        try:
            yield
        finally:
            lock.release()

    def probe_route(self, route_id: str, tier: str = "tool_call") -> dict[str, Any]:
        """Probe one route now and persist the result.

        A manual probe names its tier, so text cannot admit agent work: the
        text tier proves only that the route answers, the tool-call tier is
        what gates agent jobs. ``both`` runs the text tier and then the
        tool-call tier and reports each, with the tool-call verdict as the
        top-level state. Direct tiers (``direct_text``, ``direct_tool_call``)
        hit the provider's OpenAI-compatible endpoint directly. The result is
        a redacted route health fragment.
        """
        route = self.store.fetchone("SELECT * FROM routes WHERE id=?", (route_id,))
        if route is None:
            raise KeyError(route_id)
        # Local routes hold the single-GPU slot: at most one local probe runs
        # at a time. A concurrent on-demand probe raises LocalProbeBusy, which
        # the HTTP layer turns into a 409 Conflict.
        with self._probe_slot(route):
            if tier == "text":
                outcome = self.probes.probe_text(route)
                return {"route_id": route_id, "tier": tier, "state": outcome.state, "error": outcome.sanitized_error}
            if tier == "tool_call":
                outcome = self.probes.probe_tool_call(route)
                if outcome.state == "ok":
                    # It just answered: an older failure must not keep it out.
                    self.store.execute("UPDATE route_health SET cooldown_until=NULL WHERE route_id=?", (route_id,))
                return {"route_id": route_id, "tier": tier, "state": outcome.state, "error": outcome.sanitized_error}
            if tier == "direct_text":
                outcome = self.probes.probe_direct_text(route)
                return {"route_id": route_id, "tier": tier, "state": outcome.state, "error": outcome.sanitized_error, "latency_ms": outcome.latency_ms}
            if tier == "direct_tool_call":
                outcome = self.probes.probe_direct_tool_call(route)
                return {"route_id": route_id, "tier": tier, "state": outcome.state, "error": outcome.sanitized_error, "latency_ms": outcome.latency_ms}
            if tier == "both":
                text = self.probes.probe_text(route)
                tool = self.probes.probe_tool_call(route)
                return {
                    "route_id": route_id,
                    "tier": tier,
                    "state": tool.state,
                    "error": tool.sanitized_error,
                    "text": {"state": text.state, "error": text.sanitized_error},
                    "tool_call": {"state": tool.state, "error": tool.sanitized_error},
                }
        raise ValueError(f"unknown probe tier: {tier}")

    def probe_all_direct(self) -> list[dict[str, Any]]:
        """Run direct probes for all providers that have configured endpoints.

        Returns one line per model with: provider, model, tier, state, error, latency_ms.
        """
        results: list[dict[str, Any]] = []
        # Group routes by provider
        by_provider: dict[str, list[dict[str, Any]]] = {}
        for route in self.catalog.routes():
            provider = str(route.get("provider_id") or "")
            if provider and provider != "local_proxy":
                by_provider.setdefault(provider, []).append(route)

        for provider, routes in by_provider.items():
            # Check if provider has endpoint configured
            if self.probes._get_provider_endpoint_and_key(provider) is None:
                for route in routes:
                    results.append({
                        "provider": provider,
                        "model": route.get("native_id"),
                        "tier": "direct_text",
                        "state": "probe_failed",
                        "error": "provider endpoint not configured",
                        "latency_ms": 0,
                    })
                continue

            # Probe each route with both tiers
            for route in routes:
                for tier in ("direct_text", "direct_tool_call"):
                    try:
                        if tier == "direct_text":
                            outcome = self.probes.probe_direct_text(route)
                        else:
                            outcome = self.probes.probe_direct_tool_call(route)
                        results.append({
                            "provider": provider,
                            "model": route.get("native_id"),
                            "tier": tier,
                            "state": outcome.state,
                            "error": outcome.sanitized_error,
                            "latency_ms": outcome.latency_ms,
                            "reset_at": epoch_to_iso(outcome.reset_at) if outcome.reset_at else None,
                        })
                    except Exception as exc:
                        results.append({
                            "provider": provider,
                            "model": route.get("native_id"),
                            "tier": tier,
                            "state": "probe_failed",
                            "error": str(exc)[:200],
                            "latency_ms": 0,
                        })
        return results

    def can_probe(self) -> bool:
        """True when at least one probe path exists: an executor, a harness, or the CLI.

        The HTTP layer answers 503 when this is false, so a service without a
        probe runner never pretends a probe ran.
        """
        if self.probes.executor is not None:
            return True
        if self.harness is not None:
            return True
        return shutil.which(OPENCODE_BIN) is not None

    def route_health(self, route_id: str) -> dict[str, Any] | None:
        """The sanitized health row for one route, or ``None`` when unknown."""
        route = self.store.fetchone("SELECT * FROM routes WHERE id=?", (route_id,))
        if route is None:
            return None
        state = self.probes.state_for(route_id)
        return {
            "route_id": route["id"],
            "native_id": route["native_id"],
            "provider": route["provider_id"],
            "free": bool(route["free"]),
            "privacy_class": route["privacy_class"],
            "text_state": state.text_state,
            "tool_state": state.tool_state,
            "chat_eligible": self.probes.chat_eligible(route_id),
            "job_eligible": self.probes.job_eligible(route_id),
            "reset_at": state.text_reset_at,
        }

    # ----------------------------------------------------------- on-demand probes
    def run_probe_sweep(
        self,
        limit: int = 10,
        *,
        free_only: bool = True,
        unknown_first: bool = True,
        tier: str = "tool_call",
        include_local: bool = False,
    ) -> dict[str, Any]:
        """Probe a bounded batch of routes now, unprobed and stale ones first.

        Returns ``{probed, results, skipped}`` plus ``busy`` when a sweep is
        already running. ``limit`` is clamped to ``1..PROBE_SWEEP_MAX`` and at
        most ``PROBE_SWEEP_WORKERS`` probes run at once. A route that is neither
        unprobed nor due is not a candidate, so a sweep never re-probes a route
        the cadence gate just marked fresh. Local routes are skipped unless
        ``include_local`` is set, so background sweeps never thrash the single
        local GPU slot.
        """
        if tier not in PROBE_TIERS:
            raise ValueError(f"unknown probe tier: {tier}")
        try:
            bounded = max(1, min(PROBE_SWEEP_MAX, int(limit)))
        except (TypeError, ValueError):
            raise ValueError("limit must be an integer") from None
        if not self._probe_sweep_lock.acquire(blocking=False):
            return {"probed": 0, "results": [], "skipped": 0, "busy": True}
        try:
            candidates = self._probe_candidates(
                free_only=free_only, unknown_first=unknown_first, tier=tier, include_local=include_local
            )
            batch = candidates[:bounded]
            skipped = max(0, len(candidates) - bounded)
            results: list[dict[str, Any]] = []
            if batch:
                with ThreadPoolExecutor(
                    max_workers=PROBE_SWEEP_WORKERS, thread_name_prefix="curator-probe"
                ) as pool:
                    futures = {pool.submit(self._probe_one, route, tier): route for route in batch}
                    for future in as_completed(futures):
                        results.append(future.result())
            order = {str(route["id"]): index for index, route in enumerate(batch)}
            results.sort(key=lambda row: order.get(str(row.get("route_id")), len(order)))
            return {"probed": len(results), "results": results, "skipped": skipped}
        finally:
            self._probe_sweep_lock.release()

    def recover_accounts(self) -> dict[str, Any]:
        """Look again at models that failed for a passing reason.

        Two per account and pass: the strongest, which jobs want most, and the
        one checked longest ago, so every model gets its turn (some providers
        limit each model on its own). When one answers, its account is back and
        the blocked siblings are probed at once instead of one pass at a time.
        A model whose provider stated a reset sleeps until then.
        """
        from .scoring import strength_rank

        now = self.clock()
        waiting = self.store.fetchone("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1") is not None
        cadence = RECOVERY_CADENCE_WAITING_S if waiting else RECOVERY_CADENCE_S
        accounts: dict[str, list[tuple[float, int, dict[str, Any]]]] = {}
        for route in self.catalog.routes():
            native, provider = str(route.get("native_id") or ""), str(route.get("provider_id") or "")
            if not is_free_route(route) or not route.get("enabled", 1) or not is_chat_model(route):
                continue
            if str(route.get("privacy_class") or "") == "local" or is_denied(
                native, provider, "", str(route.get("quota_group") or "")
            ):
                continue
            state = self.probes.state_for(str(route["id"]))
            if state.tool_state not in RECOVERABLE_STATES or now - (state.tool_at or 0.0) < cadence:
                continue
            if (state.tool_reset_at or 0.0) > now:
                continue
            accounts.setdefault(str(route.get("quota_group") or provider), []).append(
                (state.tool_at or 0.0, strength_rank("backend_agentic", route), route)
            )

        def recover(blocked: list[tuple[float, int, dict[str, Any]]]) -> list[dict[str, Any]]:
            strongest = min(blocked, key=lambda item: item[1])
            oldest = min(blocked, key=lambda item: item[0])
            first = [strongest] if oldest is strongest else [strongest, oldest]
            results = [self._probe_one(item[2], "tool_call") for item in first]
            if any(result["state"] == "ok" for result in results):
                rest = sorted((item for item in blocked if item not in first), key=lambda item: item[1])
                results += [self._probe_one(item[2], "tool_call") for item in rest[:RECOVERY_SIBLINGS]]
            return results

        results: list[dict[str, Any]] = []
        if accounts:
            with ThreadPoolExecutor(max_workers=PROBE_SWEEP_WORKERS, thread_name_prefix="curator-recover") as pool:
                for found in pool.map(recover, accounts.values()):
                    results += found
        return {
            "checked": {str(r["native_id"]): r["state"] for r in results},
            "reopened": [str(r["native_id"]) for r in results if r["state"] == "ok"],
        }

    def _probe_candidates(
        self,
        *,
        free_only: bool,
        unknown_first: bool,
        tier: str,
        include_local: bool = False,
    ) -> list[dict[str, Any]]:
        """Free, enabled, non-denied routes that need a probe, unprobed first.

        Local routes are skipped by default: a background sweep or on-demand
        batch probe must never unload the active local model and swap 30 GB of
        GGUF on the single GPU. Pass ``include_local=True`` to opt in.
        """
        from .scoring import strength_rank

        state_tier = "text" if tier == "text" else "tool_call"
        candidates: list[tuple[int, int, dict[str, Any]]] = []
        for route in self.catalog.routes():
            native = str(route.get("native_id") or "")
            provider = str(route.get("provider_id") or "")
            if free_only and not is_free_route(route):
                continue
            if not include_local and (
                str(route.get("privacy_class") or "") == "local"
                or str(route.get("access_type") or "") == "local"
            ):
                continue
            if not route.get("enabled", 1) or not is_chat_model(route):
                continue
            if is_denied(native, provider, "", str(route.get("quota_group") or "")):
                continue
            state = self.probes.state_for(str(route["id"]))
            current = state.text_state if state_tier == "text" else state.tool_state
            if current == "unknown":
                priority = 0 if unknown_first else 1
            elif self.probes.due(str(route["id"]), state_tier, idle=True):
                priority = 1
            else:
                continue
            candidates.append((priority, strength_rank("backend_agentic", route), route))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [route for _, _, route in candidates]

    def _probe_one(self, route: dict[str, Any], tier: str) -> dict[str, Any]:
        """Probe one route, never raising: a broken route ends as a state."""
        route_id = str(route.get("id") or "")
        try:
            result = self.probe_route(route_id, tier)
        except Exception as exc:  # one broken route must not end the sweep
            result = {"route_id": route_id, "tier": tier, "state": "transport_error", "error": str(exc)[:200]}
        result["native_id"] = route.get("native_id")
        result["provider"] = route.get("provider_id")
        result["free"] = bool(route.get("free"))
        result["free_tier"] = bool(route.get("free_tier"))
        return result

    # ------------------------------------------------------- provider health
    def provider_status_summary(self) -> dict[str, Any]:
        """Per-provider route and probe health, accounts, and caveats.

        Returns ``{providers: [...], count: N}``. Aggregates the catalog and the
        latest probe state per route, adds each provider's registered accounts
        (redacted, never a key value), and flags the vision caveat a hosted
        provider carries. Every string is sanitized; nothing here can leak a
        credential.
        """
        grouped: dict[str, list[dict[str, Any]]] = {}
        for route in self.catalog.routes():
            grouped.setdefault(str(route.get("provider_id") or ""), []).append(route)
        summary: list[dict[str, Any]] = []
        for provider in sorted(grouped):
            routes = grouped[provider]
            states = {name: 0 for name in PROVIDER_SUMMARY_STATES}
            resets: list[float] = []
            effective_states: list[str] = []
            for route in routes:
                state = self.probes.state_for(str(route["id"]))
                if state.tool_state != "unknown":
                    effective, reset = state.tool_state, state.tool_reset_at
                else:
                    effective, reset = state.text_state, state.text_reset_at
                effective_states.append(effective)
                if effective == "unknown":
                    states["unknown"] += 1
                elif effective in states:
                    states[effective] += 1
                if effective in PROVIDER_THROTTLED_STATES and reset is not None:
                    resets.append(reset)
            probed_states = [state for state in effective_states if state != "unknown"]
            probed = len(probed_states)
            if probed == 0:
                status = "unprobed"
            elif all(state in {"quota_exhausted", "paid_only"} for state in probed_states):
                status = "exhausted"
            elif any(state in PROVIDER_PROBLEM_STATES for state in probed_states):
                status = "degraded"
            else:
                status = "ok"
            summary.append(
                {
                    "provider": provider,
                    "label": PROVIDER_LABELS.get(provider, provider),
                    "total_routes": len(routes),
                    "free_routes": sum(1 for route in routes if is_free_route(route)),
                    "paid_routes": sum(1 for route in routes if not is_free_route(route)),
                    "states": states,
                    "earliest_reset_at": epoch_to_iso(min(resets)) if resets else None,
                    "status": status,
                    "vision_caveat": provider_vision_caveat(provider),
                    "accounts": self._provider_accounts(provider),
                }
            )
        return {"providers": summary, "count": len(summary)}

    def provider_overview(self) -> dict[str, Any]:
        """Provider overview with direct probe status for ALL configured providers.

        Includes providers from harness config even if they have no routes yet.
        Returns: {providers: [...], count: N} where each provider has:
        - provider, label
        - last_direct_check (Unix timestamp)
        - last_direct_answer (state from direct probe)
        - next_check_time (Unix timestamp)
        - closed_until (Unix timestamp, when status is closed_until)
        - direct_probe_status: open_now, closed_until, slow, unknown, paid_only
        - routes_count, free_routes, free_tier_routes
        """
        from .provider_status import PROVIDER_SPECS

        # Get all providers from registry (discovered) and from PROVIDER_SPECS (configured)
        discovered_providers = set()
        for route in self.catalog.routes():
            discovered_providers.add(str(route.get("provider_id") or ""))

        # Also include providers from harness config (PROVIDER_SPECS keys)
        all_providers = set(discovered_providers) | set(PROVIDER_SPECS.keys())

        summary: list[dict[str, Any]] = []
        for provider in sorted(all_providers):
            routes = [r for r in self.catalog.routes() if str(r.get("provider_id") or "") == provider]

            # Get direct probe info from routes. The persisted columns are UTC
            # ISO 8601 strings; the overview exposes Unix timestamps because
            # the Curator page renders them with `new Date(x * 1000)`.
            last_check: float | None = None
            last_answer = "unknown"
            next_check: float | None = None
            closed_until: float | None = None
            status = "unknown"
            slow_count = 0

            for route in routes:
                dp_at = iso_to_epoch(route.get("direct_probe_at"))
                dp_state = route.get("direct_probe_state")
                dp_reset = iso_to_epoch(route.get("direct_probe_reset_at"))
                dp_failures = route.get("direct_probe_consecutive_failures", 0)

                if dp_at and (last_check is None or dp_at > last_check):
                    last_check = dp_at
                    last_answer = dp_state or "unknown"

                # Determine next check time based on state
                if dp_reset and (next_check is None or dp_reset < next_check):
                    next_check = dp_reset

                # Track closed_until for throttled states
                if (
                    dp_state in {"quota_exhausted", "capacity_limited", "rate_limited"}
                    and dp_reset
                    and (closed_until is None or dp_reset < closed_until)
                ):
                    closed_until = dp_reset

                # Track slow providers (2+ consecutive failures)
                if dp_failures >= 2:
                    slow_count += 1

            # Determine overall status per brief:
            # open_now if ANY route answered ok, else closed_until, else slow
            any_ok = any(
                (route.get("direct_probe_state") or "") == "ok"
                for route in routes
            )
            any_closed_until = any(
                (route.get("direct_probe_state") or "") in {"quota_exhausted", "capacity_limited", "rate_limited"}
                and route.get("direct_probe_reset_at")
                for route in routes
            )
            any_slow = slow_count > 0

            if any_ok:
                status = "open_now"
            elif any_closed_until:
                status = "closed_until"
            elif any_slow:
                status = "slow"
            elif last_answer == "paid_only":
                status = "paid_only"
            elif last_answer == "probe_failed":
                status = "unknown"  # probe_failed doesn't demote
            elif last_answer == "unknown":
                status = "unknown"
            else:
                status = "unknown"

            free_routes = sum(1 for r in routes if is_free_route(r))
            free_tier_routes = sum(1 for r in routes if r.get("free_tier"))

            provider_data = {
                "provider": provider,
                "label": PROVIDER_LABELS.get(provider, provider),
                "last_direct_check": last_check,
                "last_direct_answer": last_answer,
                "next_check_time": next_check,
                "direct_probe_status": status,
                "routes_count": len(routes),
                "free_routes": free_routes,
                "free_tier_routes": free_tier_routes,
                "vision_caveat": provider_vision_caveat(provider),
            }
            if closed_until is not None:
                provider_data["closed_until"] = closed_until

            summary.append(provider_data)

        return {"providers": summary, "count": len(summary)}

    def _provider_accounts(self, provider: str) -> list[dict[str, Any]]:
        """Registered accounts with their latest quota snapshot, never a key."""
        accounts: list[dict[str, Any]] = []
        for account in self.registry.accounts(provider):
            entry: dict[str, Any] = {
                "label": account.get("label"),
                "org": account.get("org") or "",
                "active": bool(account.get("active")),
            }
            snapshots = self.registry.status_for_account(str(account["id"]), limit=1)
            if snapshots:
                snapshot = snapshots[0]
                entry.update(
                    {
                        "source": snapshot.source,
                        "observed_at": snapshot.observed_at,
                        "remaining": snapshot.remaining(),
                        "reset_at": snapshot.reset_at,
                    }
                )
            accounts.append(entry)
        return accounts

    def review_backlog(self) -> dict[str, Any]:
        """Awaiting-review job count and the age of the oldest one, in seconds.

        Jobs that already carry a final review decision (accepted /
        accepted_with_fixes / rejected / ai_reviewed_committed /
        committed_and_pushed) are not awaiting review anymore and are excluded.
        Only the newest review (highest round) counts: a job that was once
        accepted or ai_reviewed_committed and then sent_back appears in the
        backlog again.
        """
        row = self.store.fetchone(
            "SELECT COUNT(*) AS n, MIN(j.updated_at) AS oldest FROM jobs j"
            " WHERE j.state='awaiting_review'"
            " AND NOT EXISTS ("
            "   SELECT 1 FROM reviews r WHERE r.job_id=j.id"
            "   AND r.round = (SELECT MAX(round) FROM reviews WHERE job_id=j.id)"
            "   AND r.decision IN ('accepted','accepted_with_fixes','rejected',"
            "     'ai_reviewed_committed','committed_and_pushed'))"
        )
        count = int(row["n"]) if row else 0
        oldest = (row or {}).get("oldest")
        age_s = None
        if oldest:
            try:
                started = _parse_iso(str(oldest))
                age_s = max(0.0, (datetime.fromtimestamp(self.clock(), tz=UTC) - started).total_seconds())
            except ValueError:
                age_s = None
        return {"awaiting_review_count": count, "oldest_unreviewed_age_s": age_s}

    def _route_rows_for_pricing(self) -> list[dict[str, Any]]:
        return self.store.fetchall(
            "SELECT id, provider_id, native_id, free, price_in_microusd, price_out_microusd,"
            " price_cache_read_microusd, price_cache_write_microusd, price_observed_at, tombstoned,"
            " display_name, context_tokens, context_provenance, tool_support, vision, modalities_json, card_json,"
            " last_seen_at, enabled FROM routes"
        )

    def _pricing_for_native(self, native_id: str | None, routes: list[dict[str, Any]]) -> dict[str, Any]:
        if not native_id:
            return {"canonical_key": "", "rate_kind": "unpriced", "representative": None,
                    "min_rate": None, "median_rate": None, "max_rate": None,
                    "paid_providers": [], "free_providers": []}
        return resolve_commercial_rates(str(native_id), routes)

    def _attempt_cost_row(self, attempt: dict[str, Any], route_native: str | None, routes: list[dict[str, Any]]) -> dict[str, Any]:
        tokens = None
        if attempt.get("tokens_in") is not None:
            tokens = {
                "input": int(attempt.get("tokens_in") or 0),
                "output": int(attempt.get("tokens_out") or 0),
                "reasoning": int(attempt.get("tokens_reasoning") or 0),
                "cache_read": int(attempt.get("tokens_cache_read") or 0),
                "cache_write": int(attempt.get("tokens_cache_write") or 0),
            }
            tokens["total"] = tokens["input"] + tokens["output"] + tokens["reasoning"] + tokens["cache_read"] + tokens["cache_write"]
        actual_cost_usd = None
        if attempt.get("cost_microusd") is not None:
            actual_cost_usd = round(int(attempt.get("cost_microusd") or 0) / 1_000_000, 6)
        else:
            actual_cost_usd = 0.0
        would_have_cost_usd = None
        rate_source = attempt.get("estimated_cost_source")
        rate_kind = attempt.get("estimated_rate_kind")
        rate_per_1m = None
        if tokens is not None:
            # Dynamically compute when tokens exist, even if estimated_cost_microusd was NULL.
            pricing = self._pricing_for_native(route_native, routes)
            representative = pricing.get("representative")
            if representative:
                computed = calculate_cost_microusd(tokens, representative)
                if computed is not None:
                    would_have_cost_usd = round(computed / 1_000_000, 6)
                if not rate_source:
                    rep_native = str(representative.get("native_id") or "")
                    rep_prov = str(representative.get("provider_id") or "")
                    if rep_native and "/" in rep_native:
                        rate_source = rep_native
                    elif rep_prov and rep_native:
                        rate_source = f"{rep_prov}/{rep_native}"
                    else:
                        rate_source = rep_native or rep_prov or None
                # "unpriced" was saved before a price for this model was known.
                rate_kind = pricing.get("rate_kind") if rate_kind in (None, "unpriced") else rate_kind
                rate_per_1m = {
                    "input": representative.get("price_in_microusd"),
                    "output": representative.get("price_out_microusd"),
                    "cache_read": representative.get("price_cache_read_microusd"),
                    "cache_write": representative.get("price_cache_write_microusd"),
                }
            else:
                # no priced representative
                rate_kind = rate_kind or pricing.get("rate_kind") or "unpriced"
        return {
            "attempt_id": attempt.get("id"),
            "attempt_number": attempt.get("attempt_number"),
            "model": route_native,
            "provider": (route_native.split("/", 1)[0] if route_native and "/" in route_native else None),
            "tokens": tokens,
            "actual_cost_usd": actual_cost_usd,
            "would_have_cost_usd": would_have_cost_usd,
            "rate_source": rate_source,
            "rate_kind": rate_kind,
            "rate_per_1m": rate_per_1m,
        }

    def _enrich_job_costs(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return rows
        job_ids = [row["id"] for row in rows]
        marks = ", ".join("?" for _ in job_ids)
        attempts = self.store.fetchall(
            "SELECT id, job_id, route_id, attempt_number, session_id, started_at, ended_at, cost_microusd, tokens_in, tokens_out, tokens_reasoning,"
            " tokens_cache_read, tokens_cache_write, estimated_cost_microusd, estimated_cost_source, estimated_rate_kind"
            f" FROM attempts WHERE job_id IN ({marks}) ORDER BY job_id, started_at, rowid",
            job_ids,
        )
        by_job: dict[str, list[dict[str, Any]]] = {}
        for attempt in attempts:
            by_job.setdefault(str(attempt["job_id"]), []).append(attempt)
        pricing_routes = self._route_rows_for_pricing()
        # One shared cache for the whole batch: resolve_commercial_rates runs
        # once per canonical model per list, not once per row.
        pricing_cache: dict[str, dict[str, Any]] = {}

        for row in rows:
            job_attempts = by_job.get(row["id"], [])
            # Use the new incremental cost calculation
            incremental_costs = calculate_incremental_costs(job_attempts, pricing_routes, pricing_cache)

            attempt_costs = []
            total_tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}
            actual_cost_microusd = 0
            would_cost_microusd_total = 0
            would_have_any = False
            would_source = None
            would_kind = None
            for cost_row in incremental_costs:
                # Convert to the format expected by the frontend
                tokens = cost_row.get("tokens")
                if tokens:
                    for k in ("input", "output", "reasoning", "cache_read", "cache_write", "total"):
                        total_tokens[k] += int(tokens.get(k) or 0)
                actual_cost_microusd += int(cost_row.get("actual_cost_microusd") or 0)
                if cost_row.get("would_have_cost_microusd") is not None:
                    would_have_any = True
                    would_cost_microusd_total += int(cost_row["would_have_cost_microusd"])
                    would_source = would_source or cost_row.get("rate_source")
                    would_kind = would_kind or cost_row.get("rate_kind")
                elif cost_row.get("rate_kind"):
                    would_kind = would_kind or cost_row.get("rate_kind")

                # Build attempt_costs entry in the format the frontend expects
                attempt_costs.append({
                    "attempt_id": cost_row.get("attempt_id"),
                    "attempt_number": cost_row.get("attempt_number"),
                    "model": cost_row.get("model"),
                    "provider": cost_row.get("provider"),
                    "tokens": tokens,
                    "actual_cost_usd": round(int(cost_row.get("actual_cost_microusd") or 0) / 1_000_000, 6),
                    "would_have_cost_usd": round(int(cost_row["would_have_cost_microusd"]) / 1_000_000, 6) if cost_row.get("would_have_cost_microusd") is not None else None,
                    "rate_source": cost_row.get("rate_source"),
                    "rate_kind": cost_row.get("rate_kind"),
                    "rate_per_1m": cost_row.get("rate_per_1m"),
                })

            row["tokens"] = total_tokens
            row["actual_cost_usd"] = round(actual_cost_microusd / 1_000_000, 6)
            row["would_have_cost_usd"] = round(would_cost_microusd_total / 1_000_000, 6) if would_have_any else None
            row["would_have_cost_source"] = would_source
            row["would_have_cost_rate_kind"] = would_kind
            row["attempt_costs"] = attempt_costs
        return rows

    def jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._enrich_jobs(
            self.store.fetchall("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
        )
        return self._enrich_job_costs(rows)

    def job(self, job_id: str) -> dict[str, Any] | None:
        row = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if row is None:
            return None
        enriched = self._enrich_jobs([row])
        enriched = self._enrich_job_costs(enriched)
        return enriched[0]

    def backfill_attempt_tokens(self, limit: int = 25) -> dict[str, int]:
        """Give the last run of each session the totals its harness has now.

        A run is counted the moment it ends, and what the harness adds after that, or a count
        that failed, was lost. A run that ended over an hour ago is asked once per start of the
        service, so runs without an answer never keep the older ones from their turn.
        """
        waiting = self.store.fetchall(
            "SELECT a.id, a.job_id, a.session_id, a.route_id, a.started_at, a.ended_at, j.worktree, j.harness, r.native_id,"
            " a.tokens_in, a.tokens_out, a.tokens_reasoning, a.tokens_cache_read, a.tokens_cache_write"
            " FROM attempts a"
            " JOIN jobs j ON j.id=a.job_id"
            " LEFT JOIN routes r ON r.id=a.route_id"
            " WHERE a.session_id IS NOT NULL AND (a.ended_at IS NOT NULL OR a.result_class IS NOT NULL)"
            " AND NOT EXISTS (SELECT 1 FROM attempts b WHERE b.session_id=a.session_id"
            " AND (b.ended_at>a.ended_at OR (b.ended_at=a.ended_at AND b.id>a.id)))"
            " ORDER BY a.ended_at DESC"
        )
        settled = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        rows = [row for row in waiting if row["id"] not in self._tokens_checked][: max(1, int(limit))]
        routes = self._route_rows_for_pricing()
        updated = 0
        scanned = 0
        for row in rows:
            scanned += 1
            if str(row["ended_at"] or row["started_at"]) < settled:
                self._tokens_checked.add(row["id"])
            session_id = str(row.get("session_id") or "")
            if not session_id:
                continue
            harness_name = str(row.get("harness") or "opencode")
            harness = self.harness_for(harness_name) or self.harness
            if harness is None:
                continue
            try:
                detail = harness.session_detail(session_id, cwd=str(row.get("worktree") or ""))
                tokens = extract_session_tokens(detail)
                if not tokens or tokens["total"] <= sum(
                    int(row.get(f"tokens_{kind}") or 0) for kind in ("in", "out", "reasoning", "cache_read", "cache_write")
                ):
                    continue
                native_id = str(row.get("native_id") or "")
                pricing = self._pricing_for_native(native_id, routes) if native_id else {"rate_kind": "unpriced", "representative": None}
                representative = pricing.get("representative")
                if not isinstance(representative, dict):
                    representative = None
                estimated_cost = calculate_cost_microusd(tokens, representative)
                source = None
                if representative:
                    rep_native = str(representative.get("native_id") or "")
                    rep_prov = str(representative.get("provider_id") or "")
                    if rep_native and "/" in rep_native:
                        source = rep_native
                    elif rep_prov and rep_native:
                        source = f"{rep_prov}/{rep_native}"
                    else:
                        source = rep_native or rep_prov or None
                self.store.execute(
                    "UPDATE attempts SET tokens_in=?, tokens_out=?, tokens_reasoning=?, tokens_cache_read=?,"
                    " tokens_cache_write=?, estimated_cost_microusd=?, estimated_cost_source=?, estimated_rate_kind=?"
                    " WHERE id=?",
                    (
                        int(tokens.get("input") or 0),
                        int(tokens.get("output") or 0),
                        int(tokens.get("reasoning") or 0),
                        int(tokens.get("cache_read") or 0),
                        int(tokens.get("cache_write") or 0),
                        estimated_cost,
                        source,
                        pricing.get("rate_kind"),
                        row["id"],
                    ),
                )
                updated += 1
            except Exception:
                continue
        return {"scanned": scanned, "updated": updated}

    def pricing_summary(self) -> dict[str, Any]:
        """All canonical models with free/paid providers and observed rates."""
        routes = self._route_rows_for_pricing()
        groups: dict[str, list[dict[str, Any]]] = {}
        for route in routes:
            if route.get("tombstoned"):
                continue
            native = str(route.get("native_id") or "")
            canonical = canonical_model_key(native)
            groups.setdefault(canonical, []).append(route)

        models: list[dict[str, Any]] = []
        for canonical, members in sorted(groups.items()):
            pricing = resolve_commercial_rates(canonical, members)
            # context/capabilities: prefer richest card/route
            context_tokens = None
            capabilities: set[str] = set()
            last_seen_at = None
            for r in members:
                ctx = r.get("context_tokens")
                if isinstance(ctx, int) and (context_tokens is None or ctx > context_tokens):
                    context_tokens = ctx
                ls = r.get("last_seen_at")
                if ls and (last_seen_at is None or str(ls) > str(last_seen_at)):
                    last_seen_at = ls
                card_json = r.get("card_json")
                if isinstance(card_json, str) and card_json:
                    try:
                        card = json.loads(card_json)
                        caps = card.get("capabilities") if isinstance(card, dict) else None
                        if isinstance(caps, dict):
                            for k, v in caps.items():
                                if v:
                                    capabilities.add(str(k))
                        elif isinstance(caps, list):
                            for c in caps:
                                capabilities.add(str(c))
                    except Exception:
                        pass
                # also basic capabilities from route
                if r.get("tool_support"):
                    capabilities.add("tools")
                if r.get("vision"):
                    capabilities.add("vision")
            def _usd(rate_val: Any) -> float | None:
                if isinstance(rate_val, int) and not isinstance(rate_val, bool):
                    return round(rate_val / 1_000_000, 6)
                return None
            paid_providers = []
            for p in pricing.get("paid_providers", []):
                paid_providers.append({
                    "provider_id": p.get("provider_id"),
                    "native_id": p.get("native_id"),
                    "route_id": p.get("route_id"),
                    "price_in_usd_per_1m": _usd(p.get("price_in_microusd")),
                    "price_out_usd_per_1m": _usd(p.get("price_out_microusd")),
                    "price_cache_read_usd_per_1m": _usd(p.get("price_cache_read_microusd")),
                    "price_observed_at": p.get("price_observed_at"),
                })
            cheapest = pricing.get("representative")
            cheapest_paid = None
            if cheapest:
                cheapest_paid = {
                    "provider_id": cheapest.get("provider_id"),
                    "native_id": cheapest.get("native_id"),
                    "price_in_usd_per_1m": _usd(cheapest.get("price_in_microusd")),
                    "price_out_usd_per_1m": _usd(cheapest.get("price_out_microusd")),
                    "price_cache_read_usd_per_1m": _usd(cheapest.get("price_cache_read_microusd")),
                    "price_observed_at": cheapest.get("price_observed_at"),
                }
            models.append({
                "canonical_key": canonical,
                "free_providers": pricing.get("free_providers", []),
                "paid_providers": paid_providers,
                "cheapest_paid": cheapest_paid,
                "context_tokens": context_tokens,
                "capabilities": sorted(capabilities),
                "last_seen_at": last_seen_at,
            })
        return {"count": len(models), "models": models}

    def costs(
        self,
        *,
        group: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate cost data from attempts, grouped by the specified dimension.

        Args:
            group: Grouping dimension - day, week, month, model, provider, project, job, kind, or None for overall
            from_date: Filter attempts from this date (inclusive, ISO date)
            to_date: Filter attempts to this date (inclusive, ISO date)
            model: Filter by model native_id
            provider: Filter by provider_id
            project: Filter by project (worktree repo name)

        Returns:
            Dict with overall totals, rows (per group), series (daily split by top 6 models), and coverage info.
        """
        # Validate group parameter
        valid_groups = {None, "day", "week", "month", "model", "provider", "project", "job", "kind"}
        if group not in valid_groups:
            raise ValueError(f"group must be one of: {', '.join(sorted(g for g in valid_groups if g))}")

        # Fetch all attempts with route and job info needed for grouping and filtering.
        # We fetch ALL attempts (no filters in SQL) so that incremental token/cost
        # computation is done over complete sessions. Filters are applied afterwards.
        base_sql = """
            SELECT
                a.id,
                a.job_id,
                a.route_id,
                a.attempt_number,
                a.session_id,
                a.started_at,
                a.ended_at,
                a.cost_microusd,
                a.tokens_in,
                a.tokens_out,
                a.tokens_reasoning,
                a.tokens_cache_read,
                a.tokens_cache_write,
                r.native_id,
                r.provider_id,
                j.worktree,
                j.kind,
                j.title
            FROM attempts a
            LEFT JOIN routes r ON r.id = a.route_id
            LEFT JOIN jobs j ON j.id = a.job_id
            ORDER BY a.started_at
        """
        all_attempts = self.store.fetchall(base_sql)

        if not all_attempts:
            return {
                "overall": self._empty_overall(),
                "rows": [],
                "series": [],
                "coverage": self._empty_coverage(),
            }

        # Calculate incremental costs for ALL attempts (complete sessions)
        pricing_routes = self._route_rows_for_pricing()
        incremental_costs = calculate_incremental_costs(all_attempts, pricing_routes)

        # Every folder's project once, removed folders after the ones still there.
        projects = {folder: _project_from_worktree(folder) for folder in {a.get("worktree") or "" for a in all_attempts}}
        known = set(projects.values())
        for folder, name in projects.items():
            if name == "unknown":
                projects[folder] = _project_of_removed_folder(folder, known)

        # Build a map from attempt id to incremental cost result
        cost_by_attempt_id = {str(c["attempt_id"]): c for c in incremental_costs}

        # Now apply filters to the computed attempts
        svc_tz = _service_tz()
        filtered_attempts = []
        any_date_attempts = []  # today and this week do not depend on the chosen dates
        for attempt in all_attempts:
            aid = str(attempt["id"])
            cost = cost_by_attempt_id.get(aid)
            if not cost:
                continue

            # Model filter
            if model:
                attempt_model = cost.get("model") or attempt.get("native_id")
                if attempt_model != model:
                    continue

            # Provider filter
            if provider:
                attempt_provider = cost.get("provider") or attempt.get("provider_id")
                if attempt_provider != provider:
                    continue

            # Project filter
            if project:
                worktree = attempt.get("worktree") or ""
                attempt_project = projects[worktree]
                if attempt_project != project:
                    continue

            any_date_attempts.append(attempt)

            # Date filter (using service timezone)
            if from_date or to_date:
                started = attempt.get("started_at") or ""
                try:
                    dt = datetime.fromisoformat(started.replace("Z", "+00:00")).astimezone(svc_tz)
                    attempt_date = dt.date()
                except Exception:
                    continue
                if from_date:
                    from_dt = _parse_date_in_service_tz(from_date)
                    if attempt_date < from_dt:
                        continue
                if to_date:
                    to_dt = _parse_date_in_service_tz(to_date)
                    if attempt_date > to_dt:
                        continue

            filtered_attempts.append(attempt)

        attempts = filtered_attempts

        if not attempts:
            return {
                "overall": self._empty_overall(),
                "rows": [],
                "series": [],
                "coverage": self._empty_coverage(),
            }

        # Determine grouping key for each attempt

        svc_tz = _service_tz()

        def group_key(attempt: dict[str, Any], cost: dict[str, Any]) -> str:
            started = attempt.get("started_at") or ""
            try:
                dt = datetime.fromisoformat(started.replace("Z", "+00:00")).astimezone(svc_tz)
            except Exception:
                dt = datetime.now(svc_tz)

            if group == "day":
                return dt.date().isoformat()
            elif group == "week":
                # Week starting Monday
                monday = dt - timedelta(days=dt.weekday())
                return monday.date().isoformat()
            elif group == "month":
                return dt.strftime("%Y-%m")
            elif group == "model":
                return cost.get("model") or attempt.get("native_id") or "unknown"
            elif group == "provider":
                return cost.get("provider") or attempt.get("provider_id") or "unknown"
            elif group == "project":
                worktree = attempt.get("worktree") or ""
                return projects[worktree]
            elif group == "job":
                return attempt.get("job_id") or "unknown"
            elif group == "kind":
                return attempt.get("kind") or "unknown"
            else:
                return "overall"

        # Aggregate

        aggregates: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "paid_microusd": 0,
            "would_have_cost_microusd": 0,
            "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0},
            "attempts": 0,
            "attempts_without_tokens": 0,
            "attempts_without_price": 0,
            "jobs": set(),
            "models": defaultdict(int),  # for series
        })

        for attempt in attempts:
            aid = str(attempt["id"])
            cost = cost_by_attempt_id.get(aid)
            if not cost:
                continue
            key = group_key(attempt, cost)

            agg = aggregates[key]
            agg["paid_microusd"] += cost.get("actual_cost_microusd") or 0
            if cost.get("would_have_cost_microusd") is not None:
                agg["would_have_cost_microusd"] += int(cost["would_have_cost_microusd"])
            elif (cost.get("tokens") or {}).get("total"):
                agg["attempts_without_price"] += 1
            tokens = cost.get("tokens")
            if tokens:
                for k in ("input", "output", "reasoning", "cache_read", "cache_write", "total"):
                    agg["tokens"][k] += int(tokens.get(k) or 0)
            else:
                agg["attempts_without_tokens"] += 1
            agg["attempts"] += 1
            if attempt.get("job_id"):
                agg["jobs"].add(attempt["job_id"])
            model_name = cost.get("model") or attempt.get("native_id") or "unknown"
            agg["models"][model_name] += int(tokens.get("total") or 0) if tokens else 0

        # Build rows sorted appropriately
        rows = []
        for key, agg in sorted(aggregates.items(), key=lambda item: (
            item[0] if group in ("day", "week", "month") else -item[1]["would_have_cost_microusd"]
        )):
            rows.append({
                "group": key,
                "paid_usd": round(agg["paid_microusd"] / 1_000_000, 6),
                "would_have_cost_usd": round(agg["would_have_cost_microusd"] / 1_000_000, 6),
                "tokens": agg["tokens"],
                "attempts": agg["attempts"],
                "jobs": len(agg["jobs"]),
                "attempts_without_tokens": agg["attempts_without_tokens"],
                "attempts_without_price": agg["attempts_without_price"],
            })

        if group == "job":
            titles = {str(a["job_id"]): a.get("title") for a in attempts}
            for row in rows:
                row["label"] = titles.get(row["group"]) or None

        # Sort rows
        if group in ("day", "week", "month"):
            rows.sort(key=lambda r: r["group"])
        else:
            rows.sort(key=lambda r: (-r["would_have_cost_usd"] or 0, r["group"]))

        # Build series (daily split by top 6 models, dollars per model per day)
        series = []
        if attempts:
            # Get daily aggregates per model
            daily_usd: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

            for attempt in attempts:
                aid = str(attempt["id"])
                cost = cost_by_attempt_id.get(aid)
                if not cost:
                    continue
                started = attempt.get("started_at") or ""
                try:
                    dt = datetime.fromisoformat(started.replace("Z", "+00:00")).astimezone(svc_tz)
                except Exception:
                    continue
                day_key = dt.date().isoformat()
                model_name = cost.get("model") or attempt.get("native_id") or "unknown"
                would = cost.get("would_have_cost_microusd")
                if would is not None:
                    daily_usd[day_key][model_name] += float(would) / 1_000_000

            # Find top 6 models overall
            model_totals: dict[str, float] = defaultdict(float)
            for day_models in daily_usd.values():
                for model_name, total in day_models.items():
                    model_totals[model_name] += total
            top_models = sorted(model_totals, key=model_totals.get, reverse=True)[:6]
            top_set = set(top_models)

            for day in sorted(daily_usd.keys()):
                entry = {"date": day}
                other = 0.0
                for model_name, total in daily_usd[day].items():
                    if model_name in top_set:
                        entry[model_name] = round(total, 6)
                    else:
                        other += total
                if other:
                    entry["Other"] = round(other, 6)
                series.append(entry)

        # Coverage info
        total_attempts = len(attempts)
        attempts_with_tokens = sum(1 for a in attempts if any(
            a.get(k) is not None for k in ("tokens_in", "tokens_out", "tokens_reasoning", "tokens_cache_read", "tokens_cache_write")
        ))
        # A run that used nothing needs no price.
        without_price = [
            c for c in (cost_by_attempt_id[str(a["id"])] for a in attempts)
            if c.get("would_have_cost_microusd") is None and (c.get("tokens") or {}).get("total")
        ]

        # Earliest date with tokens
        first_token_date = None
        for attempt in attempts:
            if any(attempt.get(k) is not None for k in ("tokens_in", "tokens_out", "tokens_reasoning", "tokens_cache_read", "tokens_cache_write")):
                started = attempt.get("started_at") or ""
                try:
                    dt = datetime.fromisoformat(started.replace("Z", "+00:00")).astimezone(svc_tz)
                    first_token_date = dt.date().isoformat()
                    break
                except Exception:
                    pass

        coverage = {
            "recorded_since": first_token_date,
            "attempts_without_tokens": total_attempts - attempts_with_tokens,
            "attempts_without_price": len(without_price),
            "tokens_without_price": sum(int(c["tokens"]["total"]) for c in without_price),
        }

        # Overall totals
        overall_paid = sum(a["paid_microusd"] for a in aggregates.values())
        overall_would = sum(a["would_have_cost_microusd"] for a in aggregates.values())
        overall_tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}
        for a in aggregates.values():
            for k in overall_tokens:
                overall_tokens[k] += a["tokens"][k]
        overall_jobs = set()
        for a in aggregates.values():
            overall_jobs.update(a["jobs"])

        # Today and this week so far, each against the same span one day or one week
        # earlier: a morning is compared with yesterday's morning, not all of yesterday.
        now = datetime.now(svc_tz)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        monday = midnight - timedelta(days=now.weekday())
        spans = {
            "today": (midnight, now),
            "yesterday": (midnight - timedelta(days=1), now - timedelta(days=1)),
            "week": (monday, now),
            "last_week": (monday - timedelta(days=7), now - timedelta(days=7)),
        }
        paid_in: dict[str, int] = dict.fromkeys(spans, 0)
        would_in: dict[str, int] = dict.fromkeys(spans, 0)
        for attempt in any_date_attempts:
            try:
                dt = datetime.fromisoformat(str(attempt.get("started_at") or "").replace("Z", "+00:00")).astimezone(svc_tz)
            except ValueError:
                continue
            for span, (start, end) in spans.items():
                if start <= dt <= end:
                    paid_in[span] += int(attempt.get("cost_microusd") or 0)
                    would_in[span] += int(cost_by_attempt_id[str(attempt["id"])].get("would_have_cost_microusd") or 0)

        def pct_change(current: int, previous: int) -> float | None:
            # Return None (no percentage) when the earlier period has no recorded tokens
            if previous == 0:
                return None
            return round(((current - previous) / previous) * 100, 1)

        overall = {
            "paid_usd": round(overall_paid / 1_000_000, 6),
            "would_have_cost_usd": round(overall_would / 1_000_000, 6),
            "saved_usd": round((overall_would - overall_paid) / 1_000_000, 6),
            "tokens": overall_tokens,
            "attempts": total_attempts,
            "jobs": len(overall_jobs),
            "week": {
                "paid_usd": round(paid_in["week"] / 1_000_000, 6),
                "would_have_cost_usd": round(would_in["week"] / 1_000_000, 6),
                "paid_change_pct": pct_change(paid_in["week"], paid_in["last_week"]),
                "would_change_pct": pct_change(would_in["week"], would_in["last_week"]),
            },
            "today": {
                "paid_usd": round(paid_in["today"] / 1_000_000, 6),
                "would_have_cost_usd": round(would_in["today"] / 1_000_000, 6),
                "paid_change_pct": pct_change(paid_in["today"], paid_in["yesterday"]),
                "would_change_pct": pct_change(would_in["today"], would_in["yesterday"]),
            },
        }

        return {
            "overall": overall,
            "rows": rows,
            "series": series,
            "coverage": coverage,
        }

    def costs_overall(self, *, ttl_seconds: float = 60.0) -> dict[str, Any]:
        """Overall cost totals across all recorded jobs, cached and refreshed in background.

        The dashboard header uses this instead of summing a limited job list so the
        shown amount never depends on the list window. The totals come from the same
        computation as costs() with no filters. Refresh runs in the background so no
        page view waits for the full costs() scan.
        """
        now = time.monotonic()
        cached = getattr(self, "_costs_overall_cache", None)
        if cached is not None:
            at, value = cached
            if now - at < max(0.0, float(ttl_seconds)):
                return dict(value)
            # Stale: return stale value now, refresh in background.
            self._refresh_costs_overall_async()
            return dict(value)
        # No value yet: kick off background refresh and return empty totals.
        self._refresh_costs_overall_async()
        return {
            "total_tokens": {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0},
            "total_actual_cost_usd": 0.0,
            "total_would_have_cost_usd": 0.0,
            "saved_usd": 0.0,
        }

    def _refresh_costs_overall_async(self) -> None:
        lock = getattr(self, "_costs_overall_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._costs_overall_lock = lock
        if not lock.acquire(blocking=False):
            return  # refresh already in progress

        def run() -> None:
            try:
                overall = self.costs()["overall"]
                value = {
                    "total_tokens": dict(overall.get("tokens") or {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}),
                    "total_actual_cost_usd": float(overall.get("paid_usd") or 0.0),
                    "total_would_have_cost_usd": float(overall.get("would_have_cost_usd") or 0.0),
                    "saved_usd": float(overall.get("saved_usd") or 0.0),
                }
                self._costs_overall_cache = (time.monotonic(), value)
            except Exception:
                log.exception("background costs_overall refresh failed")
            finally:
                lock.release()

        thread = threading.Thread(target=run, name="curator-costs-overall", daemon=True)
        thread.start()

    def _empty_overall(self) -> dict[str, Any]:
        return {
            "paid_usd": 0.0,
            "would_have_cost_usd": 0.0,
            "saved_usd": 0.0,
            "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0},
            "attempts": 0,
            "jobs": 0,
        }

    def _empty_coverage(self) -> dict[str, Any]:
        return {
            "recorded_since": None,
            "attempts_without_tokens": 0,
            "attempts_without_price": 0,
            "tokens_without_price": 0,
        }

    def model_detail(self, model_query: str) -> dict[str, Any] | None:
        """Model card + live usage + comparison for one model/canonical key."""
        query = str(model_query or "").strip()
        if not query:
            return None
        routes = self._route_rows_for_pricing()
        query_canonical = canonical_model_key(query)
        query_family = family_model_key(query_canonical)
        # Match by exact canonical key, or by native_id exact, or by family? Prefer canonical.
        members = [r for r in routes if canonical_model_key(str(r.get("native_id") or "")) == query_canonical]
        if not members:
            # try family match
            members = [r for r in routes if family_model_key(canonical_model_key(str(r.get("native_id") or ""))) == query_family]
        if not members:
            # try raw native_id contains/equals
            members = [r for r in routes if str(r.get("native_id") or "") == query]
        if not members:
            return None

        # Merge model card metadata from all matching routes.
        providers: list[dict[str, Any]] = []
        context_tokens = None
        output_tokens = None
        name = None
        description = None
        family = None
        modalities: list[Any] = []
        capabilities: dict[str, Any] = {}
        variants = None
        released_at = None
        for r in members:
            card_json = r.get("card_json")
            card = {}
            if isinstance(card_json, str) and card_json:
                try:
                    parsed = json.loads(card_json)
                    if isinstance(parsed, dict):
                        card = parsed
                except Exception:
                    card = {}
            name = name or card.get("name") or r.get("display_name") or r.get("native_id")
            if not description and card.get("description"):
                description = card.get("description")
            if not family and (card.get("family") or r.get("native_id")):
                family = card.get("family") or family
            ctx = card.get("context_tokens") or r.get("context_tokens")
            if isinstance(ctx, int) and (context_tokens is None or ctx > context_tokens):
                context_tokens = ctx
            out = card.get("output_tokens")
            if isinstance(out, int) and (output_tokens is None or out > output_tokens):
                output_tokens = out
            caps = card.get("capabilities")
            if isinstance(caps, dict):
                for k, v in caps.items():
                    if k not in capabilities or capabilities[k] in (None, False, ""):
                        capabilities[k] = v
            if variants is None and card.get("variants") is not None:
                variants = card.get("variants")
            if released_at is None and card.get("released_at") is not None:
                released_at = card.get("released_at")
            card_modalities = card.get("modalities")
            if isinstance(card_modalities, list):
                for m in card_modalities:
                    if m not in modalities:
                        modalities.append(m)
            providers.append({
                "provider_id": r.get("provider_id"),
                "native_id": r.get("native_id"),
                "route_id": r.get("id"),
                "free": bool(r.get("free")),
                "price_in_usd_per_1m": round(r["price_in_microusd"] / 1_000_000, 6) if isinstance(r.get("price_in_microusd"), int) else None,
                "price_out_usd_per_1m": round(r["price_out_microusd"] / 1_000_000, 6) if isinstance(r.get("price_out_microusd"), int) else None,
                "price_cache_read_usd_per_1m": round(r["price_cache_read_microusd"] / 1_000_000, 6) if isinstance(r.get("price_cache_read_microusd"), int) else None,
                "price_cache_write_usd_per_1m": round(r["price_cache_write_microusd"] / 1_000_000, 6) if isinstance(r.get("price_cache_write_microusd"), int) else None,
                "price_observed_at": r.get("price_observed_at"),
                "context_tokens": r.get("context_tokens"),
                "enabled": bool(r.get("enabled", 1)),
                "tombstoned": bool(r.get("tombstoned")),
            })

        pricing = resolve_commercial_rates(query_canonical, members)
        cheapest = pricing.get("representative")
        cheapest_paid = None
        if cheapest:
            cheapest_paid = {
                "provider_id": cheapest.get("provider_id"),
                "native_id": cheapest.get("native_id"),
                "price_in_usd_per_1m": round(cheapest["price_in_microusd"] / 1_000_000, 6) if isinstance(cheapest.get("price_in_microusd"), int) else None,
                "price_out_usd_per_1m": round(cheapest["price_out_microusd"] / 1_000_000, 6) if isinstance(cheapest.get("price_out_microusd"), int) else None,
            }

        # Live usage from DB
        route_ids = [str(r.get("id")) for r in members if r.get("id")]
        marks = ", ".join("?" for _ in route_ids) if route_ids else "''"
        attempts = self.store.fetchall(
            f"SELECT * FROM attempts WHERE route_id IN ({marks}) ORDER BY started_at DESC",
            route_ids,
        ) if route_ids else []
        job_ids = sorted({str(a.get("job_id")) for a in attempts if a.get("job_id")})
        jobs_by_id: dict[str, dict[str, Any]] = {}
        if job_ids:
            jmarks = ", ".join("?" for _ in job_ids)
            for j in self.store.fetchall(f"SELECT * FROM jobs WHERE id IN ({jmarks})", job_ids):
                jobs_by_id[str(j["id"])] = j

        attempts_total = len(attempts)
        attempts_failed = 0
        error_classes: dict[str, int] = {}
        total_tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}
        actual_cost_microusd = 0
        would_cost_microusd = 0
        would_any = False
        durations: list[float] = []
        observed_peak_input = 0
        for a in attempts:
            err = a.get("error_class")
            if err:
                attempts_failed += 1
                key = str(err)
                error_classes[key] = error_classes.get(key, 0) + 1
            else:
                # no error_class counts as success-ish attempt
                pass
            if a.get("tokens_in") is not None:
                tin = int(a.get("tokens_in") or 0)
                tout = int(a.get("tokens_out") or 0)
                tr = int(a.get("tokens_reasoning") or 0)
                tcr = int(a.get("tokens_cache_read") or 0)
                tcw = int(a.get("tokens_cache_write") or 0)
                total_tokens["input"] += tin
                total_tokens["output"] += tout
                total_tokens["reasoning"] += tr
                total_tokens["cache_read"] += tcr
                total_tokens["cache_write"] += tcw
                total_tokens["total"] += tin + tout + tr + tcr + tcw
                observed_peak_input = max(observed_peak_input, tin + tcr + tcw)
                # dynamic would-have cost
                rep = pricing.get("representative")
                if rep:
                    c = calculate_cost_microusd({"input": tin, "output": tout, "reasoning": tr, "cache_read": tcr, "cache_write": tcw}, rep)
                    if c is not None:
                        would_cost_microusd += c
                        would_any = True
            actual_cost_microusd += int(a.get("cost_microusd") or 0)
            started = a.get("started_at")
            ended = a.get("ended_at")
            if started and ended:
                try:
                    from datetime import datetime
                    s = datetime.fromisoformat(str(started))
                    e = datetime.fromisoformat(str(ended))
                    durations.append(max(0.0, (e - s).total_seconds()))
                except Exception:
                    pass
        # derive succeeded/failed more defensibly
        succeeded = attempts_total - attempts_failed

        # Jobs aggregation
        jobs_total = len(job_ids)
        jobs_done = sum(1 for j in jobs_by_id.values() if j.get("state") == "done")
        jobs_accepted = sum(1 for j in jobs_by_id.values() if j.get("state") in ("done", "accepted") or j.get("review_status") == "accepted")
        jobs_rejected = sum(1 for j in jobs_by_id.values() if j.get("state") == "rejected" or j.get("review_status") == "rejected")
        success_rate = round(succeeded / attempts_total, 4) if attempts_total else None
        acceptance_rate = round(jobs_accepted / jobs_total, 4) if jobs_total else None
        avg_duration_s = round(sum(durations) / len(durations), 2) if durations else None
        avg_tokens_per_attempt = round(total_tokens["total"] / attempts_total, 2) if attempts_total else None

        # probes
        probes_out: list[dict[str, Any]] = []
        for r in members:
            rid = str(r.get("id") or "")
            state = self.probes.state_for(rid)
            probes_out.append({
                "route_id": rid,
                "native_id": r.get("native_id"),
                "provider": r.get("provider_id"),
                "tool_call": state.tool_state,
                "vision": getattr(state, "vision_state", "unknown"),
                "context": r.get("context_tokens"),
                "last_seen_at": r.get("last_seen_at"),
            })

        recent_jobs = []
        for a in attempts:
            jid = str(a.get("job_id") or "")
            j = jobs_by_id.get(jid)
            if not j:
                continue
            # avoid duplicates, keep order by attempt recency
            if any(x["id"] == jid for x in recent_jobs):
                continue
            # sum tokens for this job among these attempts
            j_tokens = 0
            j_would = 0
            j_would_any = False
            for aa in attempts:
                if str(aa.get("job_id") or "") != jid:
                    continue
                if aa.get("tokens_in") is not None:
                    tin = int(aa.get("tokens_in") or 0)
                    tout = int(aa.get("tokens_out") or 0)
                    tr = int(aa.get("tokens_reasoning") or 0)
                    tcr = int(aa.get("tokens_cache_read") or 0)
                    tcw = int(aa.get("tokens_cache_write") or 0)
                    j_tokens += tin + tout + tr + tcr + tcw
                    rep = pricing.get("representative")
                    if rep:
                        c = calculate_cost_microusd({"input": tin, "output": tout, "reasoning": tr, "cache_read": tcr, "cache_write": tcw}, rep)
                        if c is not None:
                            j_would += c
                            j_would_any = True
            recent_jobs.append({
                "id": jid,
                "title": j.get("title"),
                "state": j.get("state"),
                "tokens_total": j_tokens,
                "would_have_cost_usd": round(j_would / 1_000_000, 6) if j_would_any else None,
                "updated_at": j.get("updated_at"),
            })
            if len(recent_jobs) >= 10:
                break

        model_card = {
            "name": name,
            "canonical_key": query_canonical,
            "family": family,
            "description": description,
            "context_tokens": context_tokens,
            "output_tokens": output_tokens,
            "modalities": modalities,
            "capabilities": capabilities,
            "variants": variants,
            "released_at": released_at,
            "providers": providers,
            "cheapest_paid": cheapest_paid,
        }
        live_usage = {
            "probes": probes_out,
            "attempts_total": attempts_total,
            "attempts_succeeded": succeeded,
            "attempts_failed": attempts_failed,
            "error_classes": error_classes,
            "jobs_total": jobs_total,
            "jobs_done": jobs_done,
            "jobs_accepted": jobs_accepted,
            "jobs_rejected": jobs_rejected,
            "success_rate": success_rate,
            "acceptance_rate": acceptance_rate,
            "avg_duration_s": avg_duration_s,
            "total_tokens": total_tokens,
            "avg_tokens_per_attempt": avg_tokens_per_attempt,
            "actual_cost_usd": round(actual_cost_microusd / 1_000_000, 6),
            "would_have_cost_usd": round(would_cost_microusd / 1_000_000, 6) if would_any else None,
            "recent_jobs": recent_jobs,
        }

        # Comparison rows
        comparison = []
        cheapest_str = None
        if cheapest_paid:
            cheapest_str = f"${cheapest_paid.get('price_in_usd_per_1m')}/1M in, ${cheapest_paid.get('price_out_usd_per_1m')}/1M out"
        comparison.append({
            "aspect": "pricing",
            "model_card": cheapest_str or "No paid rate observed",
            "live_usage": f"$0.00 actual; would-have ${live_usage['would_have_cost_usd'] if live_usage['would_have_cost_usd'] is not None else 'n/a'}",
            "delta": f"saved ${live_usage['would_have_cost_usd'] if live_usage['would_have_cost_usd'] is not None else 'n/a'} vs commercial",
        })
        claimed_tools = None
        if isinstance(capabilities, dict):
            if "tools" in capabilities:
                claimed_tools = capabilities.get("tools")
            elif "tool_call" in capabilities:
                claimed_tools = capabilities.get("tool_call")
        tool_probe_states = [p.get("tool_call") for p in probes_out]
        comparison.append({
            "aspect": "tools",
            "model_card": claimed_tools,
            "live_usage": tool_probe_states,
            "delta": None,
        })
        vision_probe_states = [p.get("vision") for p in probes_out]
        comparison.append({
            "aspect": "vision",
            "model_card": capabilities.get("vision") if isinstance(capabilities, dict) else None,
            "live_usage": vision_probe_states,
            "delta": None,
        })
        comparison.append({
            "aspect": "context_window",
            "model_card": context_tokens,
            "live_usage": {"published": context_tokens, "observed_peak_input_tokens": observed_peak_input},
            "delta": None,
        })
        comparison.append({
            "aspect": "availability",
            "model_card": "published",
            "live_usage": {"success_rate": success_rate, "attempts_total": attempts_total, "error_classes": error_classes},
            "delta": None,
        })

        return {
            "model_card": model_card,
            "live_usage": live_usage,
            "comparison": comparison,
        }

    def model_ratings(
        self,
        *,
        period: str = "all",
        kind: str = "all",
    ) -> dict[str, Any]:
        """Read-only model ratings over a period.

        Per-model: output tokens per second, median time to finish a job,
        finished jobs, share of work accepted without fixes (accuracy),
        share finished with all checks passing (completeness), confirmed
        reviewer findings, tries that handed in no work ("hands in no work:
        7 of 9 tries", "unknown" with too few tries), and an all-round score.
        Plus the best writer, reviewer, fastest, and all-round model.
        ``kind`` selects a single winner category (writer, reviewer, fastest,
        allround) or ``all`` for all four.

        One query per table, not one per model. Read-only: it never writes.
        Unknown values are reported as ``"unknown"``, never zero.
        """
        from .model_stats import (
            MIN_JOBS_TO_WIN,
            model_stats,
            period_days,
            winners,
        )

        period_days(period)  # validate, raises ValueError on a bad period
        if kind not in ("all", "writer", "reviewer", "fastest", "allround"):
            raise ValueError(
                f"unknown kind: {kind!r} (use all, writer, reviewer, fastest, allround)"
            )
        stats = model_stats(self.store, period=period)
        result: dict[str, Any] = {
            "period": period,
            "count": len(stats),
            "min_jobs_to_win": MIN_JOBS_TO_WIN,
            "models": [st.as_dict() for st in stats.values()],
        }
        all_winners = winners(stats)
        result["winners"] = all_winners if kind == "all" else {kind: all_winners[kind]}
        # Read-only surface: never expose the raw unknown sentinel as a number.
        return result

    # ------------------------------------------------- monitoring overview

    def _job_report(self, job: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        """(exists, parsed) for a job's worker report, bounded and never raising.

        The report path comes from the job's own row (``worker_report_path``),
        never from request input, so a crafted ``job_id`` cannot steer the read
        off the job's worktree or artifact dir. A missing file reads as
        ``(False, None)``; a malformed, oversized, or unreadable file reads as
        ``(True, None)`` so the operator sees that a report exists but cannot
        be summarised.
        """
        try:
            path = worker_report_path(job)
            if not path.is_file():
                return False, None
            if path.stat().st_size > REPORT_MAX_BYTES:
                return True, None
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return True, None
        if not isinstance(data, dict):
            return True, None
        return True, data

    @staticmethod
    def _report_summary(data: dict[str, Any] | None) -> dict[str, Any] | None:
        """The bounded overview projection of a parsed report."""
        if data is None:
            return None
        return {
            "commit_sha": data.get("commit_sha"),
            "test_counts": data.get("test_counts") or {},
            "files_changed": data.get("files_changed") or [],
            "remaining_issues": data.get("remaining_issues") or [],
            "ended_because": data.get("ended_because"),
        }

    def _latest_attempt_log(self, job_id: str) -> Path | None:
        """The newest attempt log for a job, from the attempts table only.

        Attempt ids come from the database, never from the request, and the
        resolved path is checked to stay inside this job's artifact directory,
        so the read can never be steered off the job's own files.
        """
        attempts = self.store.fetchall(
            "SELECT id FROM attempts WHERE job_id=?"
            " ORDER BY (ended_at IS NULL) DESC, started_at DESC, rowid DESC",
            (job_id,),
        )
        attempts_dir = job_artifact_dir(job_id, create=False) / "attempts"
        for attempt in attempts:
            candidate = attempts_dir / f"{attempt['id']}.log"
            try:
                if candidate.resolve().parent != attempts_dir.resolve():
                    continue
            except OSError:
                continue
            if candidate.is_file():
                return candidate
        return None

    def _log_tail(self, job_id: str, lines: int = LOG_TAIL_DEFAULT) -> list[str]:
        """The last ``lines`` lines of the newest attempt log, secrets redacted.

        Reads at most ``LOG_TAIL_MAX_BYTES`` off the file (the tail of a large
        log is all an operator needs) and never raises on a missing or
        unreadable file.
        """
        lines = max(1, min(LOG_TAIL_MAX, lines))
        path = self._latest_attempt_log(job_id)
        if path is None:
            return []
        try:
            with open(path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - LOG_TAIL_MAX_BYTES))
                chunk = handle.read()
        except OSError:
            return []
        text = chunk.decode("utf-8", errors="replace")
        # The first chunk line may be a partial line cut by the byte window.
        raw_lines = text.splitlines()[1:] if size > LOG_TAIL_MAX_BYTES else text.splitlines()
        return [_redact_line(line) for line in raw_lines[-lines:]]

    def _overview_entry(self, job: dict[str, Any], log_lines: int) -> dict[str, Any]:
        """The compact per-job view the overview and status endpoint share."""
        exists, data = self._job_report(job)
        brief_path = job.get("brief_path") or ""
        return {
            "id": job["id"],
            "state": job.get("state"),
            "model": job.get("model"),
            "model_provider_id": job.get("model_provider_id"),
            "provider": job.get("provider") or job.get("model_provider_id"),
            "wait_reason": job.get("wait_reason"),
            "requested_by": job.get("requested_by"),
            "worktree": job.get("worktree"),
            "brief": os.path.basename(brief_path) if brief_path else None,
            "brief_summary": _brief_summary(brief_path) if brief_path else None,
            "session_id": job.get("session_id"),
            "lane": job.get("lane"),
            "priority": job.get("priority"),
            "kind": job.get("kind"),
            "harness": job.get("harness"),
            "created_at": job.get("created_at"),
            "updated_at": job.get("updated_at"),
            "run_seconds": job.get("run_seconds"),
            "attempts": job.get("attempts"),
            "commits": job.get("commits"),
            "last_commit": job.get("last_commit"),
            "recovery_try": job.get("recovery_try", 0),
            "continues_at": job.get("continues_at"),
            "asks_person": job.get("asks_person", False),
            "report_exists": exists,
            "report_summary": self._report_summary(data),
            "is_local_model": is_local_model(job.get("model"), job.get("model_provider_id")),
            "log_tail": self._log_tail(job["id"], log_lines),
            "look_back": self._look_back(job["id"]),
        }

    def _look_back(self, job_id: str) -> dict[str, Any] | None:
        """What was found when this merged work was read once more, and which job repairs it."""
        row = self.store.fetchone("SELECT * FROM look_backs WHERE job_id=?", (job_id,))
        if row is None:
            return None
        return {"state": row["state"], "at": row["updated_at"], "detail": row["detail"], "repair_job_id": row["repair_job_id"] or None,
                "fault": json.loads(row["fault_json"]) if row["fault_json"] else None}

    def jobs_overview(
        self,
        limit: int = OVERVIEW_DEFAULT_LIMIT,
        *,
        active_only: bool = False,
        state: str | None = None,
        log_lines: int = LOG_TAIL_DEFAULT,
    ) -> list[dict[str, Any]]:
        """Recent jobs, newest activity first, in the compact operator view.

        ``active_only`` keeps the states in :data:`ACTIVE_JOB_STATES`;
        ``state`` keeps exactly one state. Both filters are applied in SQL, so
        ``limit`` bounds the rows actually read. Nothing is archived in the
        schema, so "non-archived" is every job, bounded by recency.
        """
        limit = max(1, min(OVERVIEW_MAX_LIMIT, limit))
        query = "SELECT * FROM jobs"
        params: list[Any] = []
        clauses: list[str] = []
        if active_only:
            clauses.append(f"state IN ({', '.join('?' for _ in ACTIVE_JOB_STATES)})")
            params.extend(sorted(ACTIVE_JOB_STATES))
        if state:
            clauses.append("state=?")
            params.append(state)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC, created_at DESC LIMIT ?"
        params.append(limit)
        rows = self._enrich_jobs(self.store.fetchall(query, tuple(params)))
        return [self._overview_entry(job, log_lines) for job in rows]

    def job_status(self, job_id: str, *, log_lines: int = LOG_TAIL_DEFAULT) -> dict[str, Any] | None:
        """One job's compact view plus its full report content, or None."""
        job = self.job(job_id)
        if job is None:
            return None
        entry = self._overview_entry(job, log_lines)
        _, data = self._job_report(job)
        entry["report"] = data
        return entry

    def job_events(
        self,
        job_id: str,
        after_sequence: int = 0,
        *,
        limit: int | None = None,
        hide_heartbeats: bool = False,
    ) -> list[dict[str, Any]]:
        """Persisted events for a job, oldest first.

        ``limit`` caps how many are returned and ``hide_heartbeats`` drops the
        routine ticks. Both default to off, so the CLI and existing callers see
        exactly the events they always did.
        """
        if limit is None and not hide_heartbeats:
            return self.store.events(job_id, after_sequence)
        return self.store.event_window(
            job_id, after_sequence, limit=limit, hide_heartbeats=hide_heartbeats
        )["events"]

    def job_event_window(
        self,
        job_id: str,
        after_sequence: int = 0,
        *,
        limit: int | None = None,
        hide_heartbeats: bool = False,
    ) -> dict[str, Any]:
        """Persisted events for a job plus paging and noise metadata."""
        return self.store.event_window(
            job_id, after_sequence, limit=limit, hide_heartbeats=hide_heartbeats
        )

    def _wait_reason_for_row(self, row: dict[str, Any], rows: list[dict[str, Any]]) -> str | None:
        """Why a requested/queued job has not started, or None for every other state.

        The live dispatcher is the source of truth when the HTTP service has
        wired :attr:`wait_reason_for` to it. Without that hook a cheap
        fallback runs: another active job on the same worktree means the
        worktree gate, otherwise the job is simply waiting for capacity.
        """
        info = self._queued_reason_for_row(row, rows)
        if info is None:
            return None
        return str(info.get("reason") or "waiting for capacity")

    def _queued_reason_for_row(self, row: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Structured wait reason for a queued/requested job, or None otherwise."""
        state = row.get("state")
        if state not in ("requested", "queued"):
            return None
        job_id = str(row.get("id") or "")
        if self.queued_reason_for is not None:
            try:
                info = self.queued_reason_for(job_id)
                if info is not None:
                    return info
            except Exception:
                pass
        # Fallback when no dispatcher is attached.
        try:
            from .harness import canonical
        except Exception:

            def canonical(value: Any) -> str:
                return str(value or "")  # type: ignore[assignment]
        worktree = str(row.get("worktree") or "")
        wt_key = canonical(worktree) if worktree else ""
        blocking_job_id = None
        if wt_key:
            for other in rows:
                if other is row:
                    continue
                other_wt = str(other.get("worktree") or "")
                if other_wt and canonical(other_wt) == wt_key and other.get("state") in RUNNING_JOB_STATES:
                    blocking_job_id = str(other.get("id") or "") or None
                    break
        queued_rows = [r for r in rows if r.get("state") in ("requested", "queued")]
        queue_position = None
        for index, queued in enumerate(queued_rows, start=1):
            if queued is row or str(queued.get("id") or "") == job_id:
                queue_position = index
                break
        if blocking_job_id:
            code = "worktree_busy"
            reason = "worktree busy"
        else:
            code = "queued"
            reason = "waiting for capacity"
        return {
            "code": code,
            "reason": reason,
            "blocking_job_id": blocking_job_id,
            "queue_position": queue_position,
            "details": {
                "worktree": worktree or None,
                "blocking_job_id": blocking_job_id,
                "active_jobs": sum(1 for r in rows if r.get("state") in RUNNING_JOB_STATES),
                "max_active": 0,
                "busy_groups": [],
                "queue_position": queue_position,
            },
        }

    def _enrich_jobs(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Add per-job summaries with a few set-based queries, not per-field loops.

        Every existing column is kept; ``model``, ``model_provider_id``,
        ``wait_reason``, ``attempts``, ``started_at``, ``ended_at``,
        ``run_seconds``, ``fixups``, ``commits``, ``last_commit``, ``title``
        and ``review`` are added.
        """
        if not rows:
            return []
        job_ids = [row["id"] for row in rows]
        marks = ", ".join("?" for _ in job_ids)

        attempts = self.store.fetchall(
            "SELECT rowid, job_id, route_id, attempt_number, started_at, ended_at, session_id"
            f" FROM attempts WHERE job_id IN ({marks})",
            job_ids,
        )
        attempts_by_job: dict[str, list[dict[str, Any]]] = {}
        for attempt in attempts:
            attempts_by_job.setdefault(attempt["job_id"], []).append(attempt)

        route_ids = sorted({attempt["route_id"] for attempt in attempts if attempt["route_id"]})
        models: dict[str, str] = {}
        model_providers: dict[str, str] = {}
        if route_ids:
            route_marks = ", ".join("?" for _ in route_ids)
            for route in self.store.fetchall(
                f"SELECT id, native_id, provider_id FROM routes WHERE id IN ({route_marks})", route_ids
            ):
                models[route["id"]] = route["native_id"]
                model_providers[route["id"]] = route["provider_id"]

        # Only the event types summarised here: a job's HEARTBEAT and SELECTION
        # events run to thousands, and the page asks for up to 500 jobs.
        wanted = ("VERIFY_FIXUP", "COMMIT", "AI_REVIEW_FINDINGS", *TERMINAL_EVENT_TYPES)
        type_marks = ", ".join("?" for _ in wanted)
        events = self.store.fetchall(
            "SELECT job_id, type, payload_json, created_at"
            f" FROM job_events WHERE job_id IN ({marks}) AND type IN ({type_marks})"
            " ORDER BY job_id, sequence",
            [*job_ids, *wanted],
        )
        events_by_job: dict[str, list[dict[str, Any]]] = {}
        findings_by_job: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            events_by_job.setdefault(event["job_id"], []).append(event)
            if event["type"] == "AI_REVIEW_FINDINGS":
                payload = json.loads(event["payload_json"] or "{}")
                findings_by_job.setdefault(event["job_id"], []).append(payload.get("issues") or [])

        reviews = self.store.fetchall(
            "SELECT job_id, round, decision, ci_evidence_json, created_at"
            f" FROM reviews WHERE job_id IN ({marks}) ORDER BY job_id, round",
            job_ids,
        )
        latest_reviews = {review["job_id"]: review for review in reviews}

        titles: dict[str, tuple[str | None, str | None]] = {}

        for row in rows:
            job_id = row["id"]
            job_attempts = attempts_by_job.get(job_id, [])
            latest = max(
                job_attempts,
                key=lambda attempt: (
                    attempt["ended_at"] is None,
                    attempt["started_at"] or "",
                    attempt.get("rowid", 0),
                ),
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
                titles[brief_path] = _brief_heading_and_fallback(brief_path)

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

            model = models.get(latest["route_id"]) if latest is not None else None
            provider_id = model_providers.get(latest["route_id"]) if latest is not None else None
            if not provider_id:
                # A job with no attempt yet (or a route without a provider)
                # still names its provider through the model id prefix.
                provider_id = provider_from_model(model)

            session_id = latest.get("session_id") if latest is not None else None
            heading, fallback = titles.get(brief_path, (None, None)) if brief_path else (None, None)
            stored = (row.get("title") or "").strip()
            stored = stored[:TITLE_MAX_CHARS] or None
            # An explicit title given at submission wins over the brief's own
            # heading; historical jobs with no stored title fall back to the
            # heading, then to the first meaningful brief line.
            title = stored or heading or fallback
            queued_info = self._queued_reason_for_row(row, rows)
            blocking_title = None
            if queued_info and queued_info.get("blocking_job_id"):
                blocking_id = str(queued_info.get("blocking_job_id"))
                for other in rows:
                    if str(other.get("id") or "") == blocking_id:
                        blocking_title = other.get("title")
                        if blocking_title is None:
                            # Compute a lightweight title for the blocking job if missing.
                            other_brief = other.get("brief_path")
                            if other_brief:
                                heading, fallback = _brief_heading_and_fallback(other_brief)
                                blocking_title = (other.get("title") or "").strip() or heading or fallback
                        break
            row.update(
                {
                    "model": model,
                    "model_provider_id": provider_id,
                    "provider": provider_id,
                    "wait_reason": (queued_info or {}).get("reason") if queued_info is not None else None,
                    "queued_reason": (queued_info or {}).get("reason") if queued_info is not None else None,
                    "queued_reason_code": (queued_info or {}).get("code") if queued_info is not None else None,
                    "queued_blocking_job_id": (queued_info or {}).get("blocking_job_id") if queued_info is not None else None,
                    "queued_blocking_title": blocking_title,
                    "queue_position": (queued_info or {}).get("queue_position") if queued_info is not None else None,
                    "queued_details": (queued_info or {}).get("details") if queued_info is not None else None,
                    "attempts": len(job_attempts),
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "run_seconds": run_seconds,
                    "fixups": fixups,
                    "commits": commits,
                    "last_commit": last_commit,
                    "title": title,
                    "brief_summary": _brief_summary(brief_path) if brief_path else None,
                    "review": review,
                    "ai_issues": findings_by_job.get(job_id, [])[-1] if findings_by_job.get(job_id) else None,
                    "session_id": session_id,
                    "rejection": self._rejection_payload(row),
                    "turned_back": 0,
                }
            )

        turned_back = turned_back_counts(self.store)
        landings = {
            str(r["job_id"]): {"state": r["state"], "detail": r["detail"]}
            for r in self.store.fetchall("SELECT job_id, state, detail FROM landings")
        }
        for row in rows:
            row["turned_back"] = turned_back.get(str(row.get("worktree") or ""), 0)
            row["landing"] = landings.get(str(row["id"]))

        # Recovery view: while automatic tries are left, a stopped job must
        # not look like it asks a person. The fields come from the same rule
        # the self-recovery loop decides with, never a second copy.
        recovered = self.store.fetchall(
            f"SELECT job_id, COUNT(*) AS n FROM job_events WHERE job_id IN ({marks})"
            " AND type='JOB_RECOVERED' GROUP BY job_id",
            job_ids,
        )
        try_counts = {str(r["job_id"]): int(r["n"]) for r in recovered}
        now = self.clock()
        for row in rows:
            job_id = str(row["id"])
            row["recovery_try"] = try_counts.get(job_id, 0)
            row["continues_at"] = None
            row["asks_person"] = False
            if row.get("state") in self_recovery.STOPPED_STATES:
                status = self_recovery.stop_status(
                    self.store, row, now, alive=self.supervisor._cancel_observer_alive
                )
                row["recovery_try"] = status["recovery_try"]
                row["continues_at"] = (
                    datetime.fromtimestamp(status["continues_at"], tz=UTC).isoformat()
                    if status["continues_at"]
                    else None
                )
                row["asks_person"] = status["asks_person"]
        return rows

    def _rejection_payload(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """The ``rejection`` block for a job row, or None when not rejected.

        Shape: {reason, by, at, follow_up_job_id, work_kept}. ``reason`` is the
        stored plain-word reason; jobs rejected before reasons were required
        show "No reason was recorded" rather than an invented one. ``work_kept``
        describes the code left behind: worktree, branch, head sha, the job's
        commits, and uncommitted files.
        """
        state = str(row.get("state") or "")
        # Only expose rejection block when the job is actually in 'rejected' state.
        # Other states (done, accepted, etc.) should never report as rejected.
        if state != "rejected":
            return None
        reason = (row.get("rejection_reason") or "").strip()
        work_kept: dict[str, Any] | None = None
        raw = row.get("work_kept_json")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    work_kept = parsed
            except (TypeError, ValueError):
                work_kept = None
        return {
            "reason": reason or NO_RECORDED_REASON,
            "by": row.get("rejection_by"),
            "at": row.get("rejection_at"),
            "follow_up_job_id": row.get("follow_up_job_id"),
            "work_kept": work_kept,
        }

    def _work_snapshot_json(self, job_id: str) -> str | None:
        """Snapshot of the work left in a job's worktree, as JSON, or None.

        Captures worktree, branch, head sha, the job's own commits, and any
        uncommitted files so a rejection can point at the code it left behind.
        Best effort: a missing or unreadable worktree yields the row facts
        (worktree, branch) with empty commit and file lists, never an error.
        """
        job = self.store.fetchone("SELECT worktree, branch, base_sha FROM jobs WHERE id=?", (job_id,))
        if job is None:
            return None
        worktree = str(job.get("worktree") or "")
        branch = str(job.get("branch") or "")
        base_sha = str(job.get("base_sha") or "")
        head_sha: str | None = None
        commits: list[dict[str, str]] = []
        uncommitted: list[str] = []
        if worktree and Path(worktree).is_dir():
            try:
                head = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=worktree,
                    capture_output=True,
                    text=True, errors="replace",
                    timeout=30,
                )
                if head.returncode == 0:
                    head_sha = head.stdout.strip() or None
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                log = subprocess.run(
                    ["git", "log", "--pretty=%H\t%s", "-n", "50", f"{base_sha}..HEAD"],
                    cwd=worktree,
                    capture_output=True,
                    text=True, errors="replace",
                    timeout=30,
                )
                if log.returncode == 0:
                    for line in log.stdout.splitlines():
                        if "\t" in line:
                            sha, subject = line.split("\t", 1)
                            commits.append({"sha": sha, "subject": subject})
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                status = subprocess.run(
                    ["git", "status", "--short"],
                    cwd=worktree,
                    capture_output=True,
                    text=True, errors="replace",
                    timeout=30,
                )
                if status.returncode == 0:
                    uncommitted = [ln for ln in status.stdout.splitlines() if ln.strip()][:100]
            except (OSError, subprocess.SubprocessError):
                pass
        snapshot = {
            "worktree": worktree,
            "branch": branch,
            "head_sha": head_sha,
            "commits": commits,
            "uncommitted": uncommitted,
        }
        return json.dumps(snapshot)

    def record_review(self, job_id: str, decision: str, note: str) -> dict[str, Any]:
        """Persist a human review verdict as a reviews row plus a REVIEWED event.

        A ``rejected`` verdict must carry a plain-word reason: an empty note is
        refused with :class:`RejectionReasonRequired` (422 at the HTTP layer) so
        a rejection is never silent. When the verdict settles the job to
        ``rejected``, the reason, who gave it, when, and a snapshot of the work
        left in the worktree are stored on the job row.
        """
        if self.store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
            raise KeyError(job_id)
        if decision == "rejected" and not (note or "").strip():
            raise RejectionReasonRequired(
                "A rejection needs a reason. Write a short note in plain words "
                "explaining what must change before this job can be rejected."
            )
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
        settled = {"rejected": "rejected", "accepted": "done", "accepted_with_fixes": "done"}.get(decision)
        if settled:
            # Settled now, not at the next reconcile: until then an AI review or
            # the self-recovery could start the decided work again.
            now = utc_now_iso()
            # The guarded UPDATE decides whether this row settles. The rejection
            # columns are written only when the same row really changes, so a
            # review of a running or done job never stamps rejection facts on it.
            # A job rejected earlier and accepted now goes to done and all its
            # stored rejection facts are cleared, so no stale reason can surface.
            cur = self.store.execute(
                "UPDATE jobs SET state=?, updated_at=?"
                " WHERE id=? AND state IN ('awaiting_review', 'needs_human', 'failed', 'rejected')",
                (settled, now, job_id),
            )
            if cur.rowcount:
                if settled == "rejected":
                    self.store.execute(
                        "UPDATE jobs SET rejection_reason=?, rejection_by=?, rejection_at=?,"
                        " work_kept_json=?, follow_up_job_id=NULL WHERE id=?",
                        (
                            (note or "").strip(),
                            "person",
                            now,
                            self._work_snapshot_json(job_id),
                            job_id,
                        ),
                    )
                else:
                    self.store.execute(
                        "UPDATE jobs SET rejection_reason=NULL, rejection_by=NULL, rejection_at=NULL,"
                        " work_kept_json=NULL, follow_up_job_id=NULL WHERE id=?",
                        (job_id,),
                    )
                    # An accepting verdict is a finish: save the numbers before the
                    # worktree can be cleaned up (brief point 3).
                    self._record_finish_stats(job_id)
        return {"job_id": job_id, "round": round_number, "decision": decision}

    def person_decided(self, job_id: str) -> bool:
        """Whether a person's verdict is newer than the job's last attempt.

        A job that was sent back and ran again is open for an AI review.
        """
        row = self.store.fetchone(
            "SELECT COALESCE(MAX(CASE WHEN type='REVIEWED' THEN sequence END), 0) AS person,"
            " COALESCE(MAX(CASE WHEN type='ATTEMPT_STARTED' THEN sequence END), 0) AS attempt"
            " FROM job_events WHERE job_id=? AND type IN ('REVIEWED', 'ATTEMPT_STARTED')",
            (job_id,),
        )
        return bool(row and int(row["person"]) > int(row["attempt"]))

    # ---------------------------------------------------------- pushed jobs

    def reconcile_pushed_jobs(
        self, *, fetch: bool = True, search_roots: Sequence[str | Path] | None = None
    ) -> dict[str, Any]:
        """Mark already-pushed awaiting-review jobs done without human review.

        Discovers candidate git repo directories from every awaiting-review /
        needs-human job's worktree plus the direct subdirectories of
        ``search_roots`` (defaulting to ``CURATOR_WORKTREE_ROOTS``) that contain
        a ``.git`` file or directory. When ``fetch`` is true, repos are
        deduplicated by ``git rev-parse --git-common-dir`` so worktrees sharing
        one repo only fetch once, and a read-only ``git fetch --no-tags
        --quiet origin`` (timeout=20s, best-effort) is run so offline repos or
        test repos without a reachable remote never fail reconciliation.

        Pass one: any job in awaiting_review/needs_human that already carries a
        final review decision (accepted / accepted_with_fixes /
        ai_reviewed_committed / committed_and_pushed) is marked done with
        PUSHED_RECONCILED (decision='already_reviewed') and included in
        ``reconciled``. A job whose last decision is ``rejected`` moves to the
        ``rejected`` state instead.

        Pass two: remaining unreviewed jobs resolve their committed SHA from the
        latest COMMIT event payload or ``git rev-parse HEAD`` and check if that
        commit (or an equivalent patch) is contained in the BASE BRANCHES on the
        remote (origin/main or origin/microservices). A match on another remote
        branch, or on the commit subject alone, is not proof. Patch IDs are
        compared after a fresh fetch to verify the changes are equivalent.

        Returns ``{reconciled, checked, jobs}``.
        """
        FINAL_DECISIONS = frozenset(
            {"accepted", "accepted_with_fixes", "rejected", "ai_reviewed_committed", "committed_and_pushed"}
        )

        jobs = self.store.fetchall(
            # A failed job whose latest verdict is a person's yes was finished by hand; its folder is often gone.
            "SELECT id, worktree, base_sha, privacy FROM jobs WHERE state IN ('awaiting_review','needs_human')"
            " OR (state='failed' AND (SELECT decision FROM reviews WHERE job_id=jobs.id ORDER BY round DESC LIMIT 1)"
            " IN ('accepted','accepted_with_fixes')) ORDER BY created_at"
        )

        # --- discover candidate git repo directories ---------------------
        if search_roots is None:
            roots_raw = os.environ.get("CURATOR_WORKTREE_ROOTS", "")
            search_roots = [r for r in roots_raw.split(os.pathsep) if r]
        candidate_repos: list[Path] = []
        seen_common_dirs: set[str] = set()

        def add_candidate_repo(path_obj: Path) -> None:
            if not path_obj.is_dir():
                return
            git_marker = path_obj / ".git"
            if not git_marker.exists():
                return
            if fetch:
                try:
                    common = subprocess.run(
                        ["git", "rev-parse", "--git-common-dir"],
                        cwd=str(path_obj),
                        capture_output=True,
                        text=True, errors="replace",
                        timeout=20,
                    )
                    common_dir = common.stdout.strip() if common.returncode == 0 else str(path_obj)
                except (OSError, subprocess.SubprocessError):
                    common_dir = str(path_obj)
                if common_dir in seen_common_dirs:
                    return
                seen_common_dirs.add(common_dir)
            candidate_repos.append(path_obj)

        for job in jobs:
            worktree = job.get("worktree") or ""
            if worktree:
                add_candidate_repo(Path(worktree))
        for root in search_roots:
            root_path = Path(root)
            if not root_path.is_dir():
                continue
            for entry in root_path.iterdir():
                if entry.is_dir():
                    add_candidate_repo(entry)

        # --- best-effort read-only fetch, once per repo ------------------
        if fetch:
            for repo in candidate_repos:
                with contextlib.suppress(
                    OSError, subprocess.SubprocessError, subprocess.TimeoutExpired
                ):
                    fetched = subprocess.run(
                        ["git", "fetch", "--no-tags", "--quiet", "origin"],
                        cwd=str(repo),
                        capture_output=True,
                        text=True, errors="replace",
                        timeout=20,
                    )
                    if fetched.returncode:
                        # Unseen, this let new jobs start from code that was days old.
                        log.warning("no new code for %s: %s", repo.name, (fetched.stderr or "").strip()[:200])

        # Base branches that count as "pushed" for reconciliation.
        BASE_REFS = ("origin/main", "origin/microservices")

        def _base_ref_containing(cwd: str | None, sha: str) -> str | None:
            """Return the base ref (origin/main or origin/microservices) that contains sha, or None."""
            if cwd is None:
                return None
            for base_ref in BASE_REFS:
                try:
                    result = subprocess.run(
                        ["git", "merge-base", "--is-ancestor", sha, base_ref],
                        cwd=cwd,
                        capture_output=True,
                        text=True, errors="replace",
                        timeout=30,
                    )
                    if result.returncode == 0:
                        return base_ref
                except (OSError, subprocess.SubprocessError):
                    continue
            return None

        def _equivalent_patch_in_base(
            cwd: str | None, sha: str, base_ref: str, base_sha: str = ""
        ) -> bool:
            """True when base_ref holds equivalent patches for all commits in the job range.

            ``git cherry <upstream> <head> <limit>`` prints ``- <sha>`` for commits whose
            patch is upstream and ``+ <sha>`` for commits still missing upstream. When
            ``base_sha`` is an ancestor of ``sha``, check the full ``base_sha..sha`` range
            so a multi-commit branch is only reconciled when every commit's patch landed;
            otherwise fall back to ``sha~1..sha``.
            """
            if cwd is None:
                return False
            limit = f"{sha}~1"
            if base_sha and base_sha != sha:
                try:
                    anc = subprocess.run(
                        ["git", "merge-base", "--is-ancestor", base_sha, sha],
                        cwd=cwd,
                        capture_output=True,
                        text=True, errors="replace",
                        timeout=30,
                    )
                    if anc.returncode == 0:
                        limit = base_sha
                except (OSError, subprocess.SubprocessError):
                    pass
            try:
                result = subprocess.run(
                    ["git", "cherry", base_ref, sha, limit],
                    cwd=cwd,
                    capture_output=True,
                    text=True, errors="replace",
                    timeout=60,
                )
            except (OSError, subprocess.SubprocessError):
                return False
            if result.returncode != 0:
                return False
            lines = result.stdout.splitlines()
            return any(line.startswith("- ") for line in lines) and not any(
                line.startswith("+ ") for line in lines
            )

        reconciled = 0
        checked = 0
        out: list[dict[str, Any]] = []

        # --- Pass one: already-final-reviewed jobs clear cleanly -------------
        for job in jobs:
            job_id = job["id"]
            existing = self.store.fetchone(
                "SELECT decision, ci_evidence_json, reviewer_route_id FROM reviews"
                " WHERE job_id=? ORDER BY round DESC LIMIT 1",
                (job_id,),
            )
            if existing and str(existing["decision"]) == "rejected":
                # Out of the backlog, but never 'done': that would count refused
                # work as finished and tick off its task-file item. The reason
                # from the review row travels with it; old reviews with an empty
                # note leave rejection_reason NULL so the page says "No reason
                # was recorded" instead of inventing one.
                now = utc_now_iso()
                reason = _review_note(existing.get("ci_evidence_json"))
                by = "ai" if existing.get("reviewer_route_id") else "person"
                self.store.execute(
                    "UPDATE jobs SET state='rejected', updated_at=?, rejection_reason=?,"
                    " rejection_by=?, rejection_at=?, work_kept_json=? WHERE id=?",
                    (
                        now,
                        reason,
                        by,
                        now,
                        self._work_snapshot_json(job_id),
                        job_id,
                    ),
                )
                self.store.append_event(job_id, "REJECTED_RECONCILED", {"job_id": job_id})
                reconciled += 1
                out.append({"job_id": job_id, "decision": "rejected"})
            elif existing and str(existing["decision"]) in FINAL_DECISIONS:
                # Never undo a post-review escalation (e.g. landing failed and moved to needs_human).
                escalated_after = self.store.fetchone(
                    "SELECT 1 FROM job_events WHERE job_id=? AND type='JOB_NEEDS_HUMAN'"
                    " AND created_at > COALESCE((SELECT MAX(created_at) FROM reviews WHERE job_id=?), '')"
                    " LIMIT 1",
                    (job_id, job_id),
                )
                if escalated_after:
                    continue
                self._set_state_done(job_id)
                self.store.append_event(
                    job_id,
                    "PUSHED_RECONCILED",
                    {"job_id": job_id, "decision": "already_reviewed", "previous_decision": str(existing["decision"])},
                )
                reconciled += 1
                out.append({"job_id": job_id, "decision": "already_reviewed"})

        # --- Pass two: remaining unreviewed jobs, SHA/patch matching on base refs ---
        for job in jobs:
            job_id = job["id"]
            # Skip jobs already reconciled in pass one.
            if any(entry.get("job_id") == job_id for entry in out):
                continue
            checked += 1
            worktree = job.get("worktree") or ""
            base_sha = job.get("base_sha") or ""
            sha: str | None = None
            # Prefer the live worktree HEAD (the actual branch tip) when the
            # worktree still exists; fall back to the *latest* persisted COMMIT
            # event so an earlier base-sync or pre-fixup commit already on the
            # base branch never hides newer unmerged commits on the job.
            if worktree and Path(worktree).is_dir():
                try:
                    result = subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        cwd=worktree,
                        capture_output=True,
                        text=True, errors="replace",
                        timeout=30,
                    )
                    if result.returncode == 0:
                        head = result.stdout.strip()
                        if head and (not base_sha or head != base_sha):
                            sha = head
                except (OSError, subprocess.SubprocessError):
                    pass
            if not sha:
                for event in reversed(self.store.events(job_id)):
                    if event["type"] == "COMMIT":
                        payload = event.get("payload") or event.get("payload_json") or {}
                        candidate = str(payload.get("sha") or "").strip() or None
                        if candidate and (not base_sha or candidate != base_sha):
                            sha = candidate
                            break
            if not sha:
                continue

            # Check if the exact SHA is on a base ref (origin/main or origin/microservices)
            base_ref: str | None = None
            if worktree and Path(worktree).is_dir():
                base_ref = _base_ref_containing(worktree, sha)
            if base_ref is None:
                for repo in candidate_repos:
                    if worktree and Path(worktree).is_dir() and Path(worktree).resolve() == repo.resolve():
                        continue
                    base_ref = _base_ref_containing(str(repo), sha)
                    if base_ref:
                        break

            if base_ref:
                reconciled += 1
                entry: dict[str, Any] = {"job_id": job_id, "commit": sha[:9], "base_ref": base_ref}
                existing = self.store.fetchone(
                    "SELECT decision, ci_evidence_json FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1",
                    (job_id,),
                )
                if existing and str(existing["decision"]) in FINAL_DECISIONS:
                    # Already finally reviewed: keep that review, mark done.
                    self._set_state_done(job_id)
                    self.store.append_event(
                        job_id,
                        "PUSHED_RECONCILED",
                        {"job_id": job_id, "commit": sha, "base_ref": base_ref, "decision": "kept_review"},
                    )
                    entry["decision"] = "kept_review"
                else:
                    round_number = self._next_review_round(job_id)
                    note = f"Commit {sha[:9]} already pushed to {base_ref}"
                    self.store.execute(
                        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (job_id, round_number, "committed_and_pushed", json.dumps({"note": note}), utc_now_iso()),
                    )
                    self.store.append_event(
                        job_id,
                        "PUSHED_RECONCILED",
                        {
                            "job_id": job_id,
                            "commit": sha,
                            "base_ref": base_ref,
                            "decision": "committed_and_pushed",
                            "note": note,
                            "round": round_number,
                        },
                    )
                    self._set_state_done(job_id)
                    entry["decision"] = "committed_and_pushed"
                out.append(entry)
                continue

            # Exact SHA not on base ref: check for equivalent patch on base refs.
            equivalent_base: str | None = None
            if worktree and Path(worktree).is_dir():
                for br in BASE_REFS:
                    if _equivalent_patch_in_base(worktree, sha, br, base_sha):
                        equivalent_base = br
                        break
            if equivalent_base is None:
                for repo in candidate_repos:
                    if worktree and Path(worktree).is_dir() and Path(worktree).resolve() == repo.resolve():
                        continue
                    for br in BASE_REFS:
                        if _equivalent_patch_in_base(str(repo), sha, br, base_sha):
                            equivalent_base = br
                            break
                    if equivalent_base:
                        break

            if equivalent_base:
                reconciled += 1
                note = f"Equivalent patch for commit {sha[:9]} found on {equivalent_base}"
                round_number = self._next_review_round(job_id)
                self.store.execute(
                    "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (job_id, round_number, "committed_and_pushed", json.dumps({"note": note}), utc_now_iso()),
                )
                self.store.append_event(
                    job_id,
                    "PUSHED_RECONCILED",
                    {
                        "job_id": job_id,
                        "commit": sha,
                        "base_ref": equivalent_base,
                        "decision": "committed_and_pushed",
                        "note": note,
                        "round": round_number,
                        "patch_matched": True,
                    },
                )
                self._set_state_done(job_id)
                out.append(
                    {"job_id": job_id, "commit": sha[:9], "base_ref": equivalent_base,
                     "decision": "committed_and_pushed", "patch_matched": True}
                )
                continue

            # No match on base refs: job stays awaiting_review.
            # Do NOT fall back to commit-subject matching on arbitrary branches.

        return {"reconciled": reconciled, "checked": checked, "jobs": out}

    def _next_review_round(self, job_id: str) -> int:
        row = self.store.fetchone(
            "SELECT COALESCE(MAX(round), 0) AS top_round FROM reviews WHERE job_id=?", (job_id,)
        )
        return int(row["top_round"]) + 1

    def _set_state_done(self, job_id: str) -> None:
        self.store.execute(
            "UPDATE jobs SET state='done', updated_at=? WHERE id=?", (utc_now_iso(), job_id)
        )
        # Save the commit and line numbers now, while the worktree still exists;
        # a cleanup that removes the folder must not lose them (brief point 3).
        self._record_finish_stats(job_id)

    def _compute_work_stats(self, worktree: str, base_sha: str) -> dict[str, Any]:
        """The job's own git numbers, best-effort; unknown stays unknown.

        Commits are the job's own (no merges, nothing merged in from the main
        branch, see :mod:`curator.own_changes`). Lines and files are the diff
        against the comparison point, so a job that merged main is not blamed
        for main's work. Every value stays ``None`` when git cannot tell us, so
        the tally shows unknown rather than a misleading zero.
        """
        stats: dict[str, Any] = {
            "commits": None,
            "lines_added": None,
            "lines_removed": None,
            "files_changed": None,
            "excluded_shas": None,
        }
        if not worktree or not base_sha or not Path(worktree).is_dir():
            return stats
        folder = Path(worktree)

        def git(*args: str) -> str | None:
            try:
                result = subprocess.run(
                    ["git", *args],
                    cwd=str(folder),
                    capture_output=True,
                    text=True, errors="replace",
                    timeout=30,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            if result.returncode != 0:
                return None
            return result.stdout

        # The base commit must exist here, or the worktree is not the repo we
        # think it is and nothing below can be trusted.
        if git("rev-parse", "--verify", "--quiet", f"{base_sha}^{{commit}}") is None:
            return stats
        own = own_commits(git, base_sha)
        stats["commits"] = len(own)
        merges = git("rev-list", "--merges", f"{base_sha}..HEAD")
        if merges is not None:
            stats["excluded_shas"] = merges.split()
        point = comparison_point(git, base_sha)
        numstat = git("diff", "--numstat", "-M", point, "HEAD")
        if numstat is not None:
            added = removed = files = 0
            for line in numstat.splitlines():
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                files += 1
                if parts[0] != "-":
                    added += int(parts[0])
                if parts[1] != "-":
                    removed += int(parts[1])
            stats["lines_added"] = added
            stats["lines_removed"] = removed
            stats["files_changed"] = files
        return stats

    def _work_seconds_for_job(self, job_id: str) -> int | None:
        """Model seconds a job's attempts account for; None with no attempts."""
        attempts = self.store.fetchall(
            "SELECT started_at, ended_at FROM attempts WHERE job_id=?", (job_id,)
        )
        if not attempts:
            return None
        total = 0
        for attempt in attempts:
            started = _parse_work_iso(str(attempt["started_at"]))
            ended = _parse_work_iso(str(attempt["ended_at"])) if attempt.get("ended_at") else None
            if ended is None or ended < started:
                continue
            total += int((ended - started).total_seconds())
        return total

    def _record_finish_stats(self, job_id: str) -> None:
        """Persist finish stats once; a reconfirm never overwrites them."""
        job = self.store.fetchone(
            "SELECT worktree, base_sha, commits_on_finish FROM jobs WHERE id=?", (job_id,)
        )
        if job is None or job.get("commits_on_finish") is not None:
            return
        stats = self._compute_work_stats(str(job.get("worktree") or ""), str(job.get("base_sha") or ""))
        self.store.save_job_finish_stats(
            job_id,
            commits=stats["commits"],
            lines_added=stats["lines_added"],
            lines_removed=stats["lines_removed"],
            files_changed=stats["files_changed"],
            work_seconds=self._work_seconds_for_job(job_id),
            excluded_shas=stats["excluded_shas"],
        )

    def backfill_work_stats(self, limit: int = 15) -> dict[str, int]:
        """Fill finish stats for older done jobs, in small steps.

        Jobs that finished before the saving existed have nothing to show.
        The sweep walks a few of them per pass, asks the repository for
        what it still knows, and marks each job done so it is only tried
        once. A job whose worktree is gone stays unknown, and the tally
        shows unknown rather than zero.
        """
        backfilled = 0
        for row in self.store.jobs_needing_work_stats(limit):
            job_id = str(row["id"])
            try:
                self._record_finish_stats(job_id)
            except Exception:
                log.exception("curator work stats backfill failed for %s", job_id)
            self.store.mark_work_stats_backfilled(job_id)
            backfilled += 1
        return {"backfilled": backfilled}

    # ----------------------------------------------------------- AI review

    def _reviewer_route_model(self, route: dict[str, Any] | None) -> str:
        if route is None:
            return ""
        return str(route.get("native_id") or route.get("id") or "")

    def _run_reviewer(
        self,
        reviewer_route: dict[str, Any],
        worktree: str,
        brief_path: str,
        report_path: str | None = None,
        base_sha: str = "",
        *,
        commit_sha: str | None = None,
        repo_dir: str | None = None,
        timeout: float = DEFAULT_REVIEWER_TIMEOUT_S,
        lessons: str = "",
        checks: list[dict[str, Any]] | None = None,
        session_id: str = "",
        part: dict[str, Any] | None = None,
    ) -> str:
        """Run the selected reviewer route and return raw text output.

        With ``session_id`` it takes over the session of a reviewer that could
        not go on, instead of reading everything again.

        The probe call uses positional args ``(native_id, prompt, timeout,
        cwd)`` because :func:`curator.probes.harness_executor` returns a
        callable taking positional args, not keyword args. A local reviewer
        route holds the single-GPU lock via :meth:`_local_probe_guard` so an
        AI review on a local model can never collide with another local probe
        or run. ``commit_sha``/``repo_dir`` are passed through to
        :func:`collect_review_context` so the repo-aware diff resolution works
        even when the job's worktree was removed. ``checks`` are project-defined
        check results passed to :func:`collect_review_context` so the reviewer
        sees them in the prompt.
        """
        reviewer_model = self._reviewer_route_model(reviewer_route)
        executor = self.review_executor
        if executor is not None:
            with self._local_probe_guard(reviewer_route):
                return str(executor(reviewer_route, worktree, brief_path))
        room = int(reviewer_route.get("context_tokens") or 0)
        if session_id and not (room and (self._review_size(session_id, worktree) or 0) + 4000 > room):
            with self._local_probe_guard(reviewer_route):
                taken = self.harness.probe(
                    reviewer_model, build_takeover_prompt(), cwd=worktree, timeout=timeout, session_id=session_id
                )
            return self._reviewer_said(taken)
        # Default: run the reviewer route through the harness probe executor on a
        # one-shot review prompt. Respects the local:single-gpu lock via the
        # probe slot when the route is local.
        from .probes import harness_executor

        probe = harness_executor(self.harness, worktree)
        context = collect_review_context(
            worktree,
            base_sha,
            brief_path,
            report_path,
            commit_sha=commit_sha,
            repo_dir=repo_dir,
            checks=checks,
            part=part,
        )
        if context["unreadable"]:
            raise RuntimeError(f"git could not read commit {commit_sha}, so there is nothing to judge")
        prompt = build_review_prompt({**context, "lessons": lessons})
        if room and str(reviewer_route.get("privacy_class") or "") == "local" and len(prompt) // 3 + 2000 > room:
            # About 3 characters a token for code, and room for the answer: the proxy would only refuse it.
            raise RuntimeError(f"the review does not fit into {room} tokens")
        with self._local_probe_guard(reviewer_route):
            result = probe(reviewer_model, prompt, timeout, worktree)
        return self._reviewer_said(result)

    @staticmethod
    def _reviewer_said(result: Any) -> str:
        """The answer, or ``ReviewerRefused`` when there is none because the provider said no.

        The reason stands on the error output. It was dropped and every refusal noted as "empty answer", so
        a provider that said "retry in 39 s" was asked again at once, and nobody could see why no review
        came through (Dec 2026).
        """
        text = str(getattr(result, "stdout", result) or "")
        told = STRIP_ANSI.sub("", str(getattr(result, "stderr", "") or "")).strip()
        if STRIP_ANSI.sub("", text).strip() or not told:
            return text
        outcome = classify_output(told, int(getattr(result, "returncode", 0) or 0) or 1)
        if outcome.state == "unknown" and "error" not in told.lower():
            return text  # Only the name of the model and what it did: it has worked but not answered.
        raise ReviewerRefused("refused" if outcome.state == "unknown" else outcome.state, outcome.sanitized_error)

    def _rest_the_route(self, route: dict[str, Any], state: str, detail: str) -> None:
        """Let no job ask this route again before its provider said."""
        from .router import is_account_wide_exhaustion

        route_id = str(route.get("id") or "")
        if state not in ROUTE_COOLDOWN_STATES or not self.store.fetchone("SELECT 1 FROM routes WHERE id=?", (route_id,)):
            return
        now = time.time()
        to_rest = [route]
        if state in {"quota_exhausted", "credit_error"} and is_account_wide_exhaustion(detail):
            group = str(route.get("concurrency_group") or "")
            if group:
                for sibling in self.catalog.routes():
                    sid = str(sibling.get("id") or "")
                    if sid and sid != route_id and str(sibling.get("concurrency_group") or "") == group:
                        to_rest.append(dict(sibling))
        for item in to_rest:
            rid = str(item.get("id") or "")
            try:
                record_route_failure(
                    self.store, rid, str(item.get("model_id") or ""),
                    str(item.get("provider_id") or item.get("provider") or ""), item.get("account_id"),
                    state, now, detail=detail,
                )
            except sqlite3.Error:
                log.warning("could not note that %s rests", rid, exc_info=True)

    def _review_size(self, session_id: str, cwd: str) -> int | None:
        size = getattr(self.harness, "session_tokens", None)
        return size(session_id, cwd=cwd) if size is not None else None

    def _unfinished_review(self, review_dir: str, since: float) -> tuple[str, bool]:
        """The newest session of this review in which a model has already worked, or "",
        and whether its provider ended it with an error (then that model cannot go on now).

        Only sessions begun after ``since``: the folder has the same name in every
        round, and an earlier round judged other code.
        """
        if self.review_executor is not None:
            return "", False
        try:
            begun = [
                (created, str(row.get("id") or ""))
                for row in self.harness.sessions_in_worktree(review_dir)
                if (created := session_created(row)) is not None and created >= since
            ]
            for _created, session_id in sorted(begun, reverse=True):
                messages = self.harness.all_messages(session_id, cwd=review_dir)
                if any(m.get("type") == "assistant" and m.get("content") for m in messages):
                    return session_id, messages[-1].get("outcome") == "failed"
        except Exception:  # a saving, never a condition: without it the next one reads anew
            log.warning("could not look for the unfinished review in %s", review_dir, exc_info=True)
        return "", False

    def _finish_review(self, reviewer_route: dict[str, Any], session_id: str, cwd: str) -> dict[str, Any]:
        """Ask a reviewer that read the work but gave no verdict for the verdict, in its own session."""
        try:
            with self._local_probe_guard(reviewer_route):
                result = self.harness.probe(
                    self._reviewer_route_model(reviewer_route), build_finish_prompt(), cwd=cwd,
                    timeout=FINISH_TIMEOUT_S, session_id=session_id,
                )
        except (OSError, subprocess.TimeoutExpired, LocalProbeBusy, RuntimeError):
            with contextlib.suppress(Exception):
                self.harness.interrupt_session(session_id, cwd=cwd)
            return parse_review_verdict("")
        return parse_review_verdict(str(getattr(result, "stdout", result)))

    def _ask_again_about_lost(
        self, reviewer_route: dict[str, Any], lost: Sequence[str], cwd: str, session_id: str = ""
    ) -> dict[str, Any]:
        """Ask the same reviewer once more about the abilities its review left out.

        The reviewer keeps its own session, so it answers from what it has
        already read. When this second answer is no better, the first verdict
        stands: one re-ask, never a loop.
        """
        if self.review_executor is not None:
            return parse_review_verdict("")
        try:
            with self._local_probe_guard(reviewer_route):
                if session_id:
                    result = self.harness.probe(
                        self._reviewer_route_model(reviewer_route),
                        build_lost_mention_prompt(lost),
                        cwd=cwd,
                        timeout=RESTATE_TIMEOUT_S,
                        session_id=session_id,
                    )
                else:
                    from .probes import harness_executor

                    result = harness_executor(self.harness, cwd)(
                        self._reviewer_route_model(reviewer_route),
                        build_lost_mention_prompt(lost),
                        RESTATE_TIMEOUT_S,
                        cwd,
                    )
        except (OSError, subprocess.TimeoutExpired, LocalProbeBusy, RuntimeError):
            return parse_review_verdict("")
        return parse_review_verdict(str(getattr(result, "stdout", result)))

    def _review_as_json(self, reviewer_route: dict[str, Any], review: str, cwd: str) -> dict[str, Any]:
        """Ask a reviewer that answered in prose to restate its own review as JSON."""
        if self.review_executor is not None:
            return parse_review_verdict("")
        from .probes import harness_executor

        try:
            with self._local_probe_guard(reviewer_route):
                result = harness_executor(self.harness, cwd)(
                    self._reviewer_route_model(reviewer_route), build_restate_prompt(review), RESTATE_TIMEOUT_S, cwd
                )
        except (OSError, subprocess.TimeoutExpired, LocalProbeBusy, RuntimeError):
            return parse_review_verdict("")
        return parse_review_verdict(str(getattr(result, "stdout", result)))

    def learn_from_reviews(self, questions: int = 2) -> dict[str, Any]:
        """Let a free online model turn the next reviews into lessons; never a local model."""
        import tempfile

        from .probes import harness_executor

        def ask(prompt: str) -> str | None:
            routes = rank_reviewer_routes(self, {"id": "", "privacy": "dev", "kind": "reasoning_planning"}, limit=5)
            online = [route for route in routes if str(route.get("privacy_class") or "") != "local"]
            for route in online[:2]:
                with tempfile.TemporaryDirectory(prefix="curator-lessons-") as folder:
                    try:
                        result = harness_executor(self.harness, folder)(
                            self._reviewer_route_model(route), prompt, RESTATE_TIMEOUT_S, folder
                        )
                    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                        log.info("lessons: %s did not answer: %s", route.get("native_id"), type(exc).__name__)
                        continue
                answer = str(getattr(result, "stdout", result) or "")
                if answer.strip():
                    return answer
            return None

        report: dict[str, Any] = {"retired": self.lessons.retire_old(), "learned": []}
        for _ in range(questions):
            step = self.lessons.learn(ask)
            report["learned"].append(step)
            if not step["reviews"]:
                break
        report["rewritten"] = self.lessons.rewrite_one(ask)
        return report

    def _find_repo_dir_containing(self, commit_sha: str) -> str | None:
        """Resolve a repo dir from CURATOR_WORKTREE_ROOTS that contains commit_sha."""
        roots_raw = os.environ.get("CURATOR_WORKTREE_ROOTS", "")
        roots = [r for r in roots_raw.split(os.pathsep) if r]
        for root in roots:
            root_path = Path(root)
            if not root_path.is_dir():
                continue
            for entry in root_path.iterdir():
                if not entry.is_dir():
                    continue
                try:
                    result = subprocess.run(
                        ["git", "cat-file", "-e", commit_sha],
                        cwd=str(entry),
                        capture_output=True,
                        text=True, errors="replace",
                        timeout=20,
                    )
                    if result.returncode == 0:
                        return str(entry)
                except (OSError, subprocess.SubprocessError):
                    continue
        return None

    def _repo_dir_for_worktree(self, worktree: str) -> str | None:
        """The base repository (common git dir's parent) owning a worktree."""
        if not worktree or not Path(worktree).is_dir():
            return None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--git-common-dir"],
                cwd=worktree,
                capture_output=True,
                text=True, errors="replace",
                timeout=20,
            )
            if result.returncode != 0:
                return None
            common = result.stdout.strip()
            if not common:
                return None
            common_path = Path(common)
            if not common_path.is_absolute():
                common_path = Path(worktree) / common_path
            return str(common_path.parent)
        except (OSError, subprocess.SubprocessError):
            return None

    def _create_detached_review_worktree(self, repo_dir: str, commit_sha: str, job_id: str) -> str | None:
        """Create a temporary detached worktree at commit_sha for read-only review.

        The path is deterministic per job (``curator-review-<job_id>`` under the
        system temp dir), so a checkout left behind by a crash is removed and
        replaced on the job's next review. ``git worktree prune`` clears stale
        metadata first. Returns the worktree path, or None on failure.
        """
        import shutil
        import tempfile

        review_dir = Path(tempfile.gettempdir()) / f"curator-review-{job_id}"
        # A checkout left by a previous (crashed) run of this job: remove it.
        with contextlib.suppress(Exception):
            shutil.rmtree(review_dir, ignore_errors=True)
        with contextlib.suppress(Exception):
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=repo_dir,
                capture_output=True,
                timeout=30,
            )
        try:
            result = subprocess.run(
                ["git", "worktree", "add", "--detach", str(review_dir), commit_sha],
                cwd=repo_dir,
                capture_output=True,
                text=True, errors="replace",
                timeout=60,
            )
            if result.returncode == 0 and review_dir.exists():
                return str(review_dir)
        except (OSError, subprocess.SubprocessError):
            pass
        with contextlib.suppress(Exception):
            shutil.rmtree(review_dir, ignore_errors=True)
        return None

    def _remove_review_worktree(self, review_worktree: str, repo_dir: str | None) -> None:
        """Remove a temporary review checkout: git metadata first, then files."""
        import shutil

        with contextlib.suppress(Exception):
            if repo_dir and Path(repo_dir).is_dir():
                subprocess.run(
                    ["git", "worktree", "remove", "--force", review_worktree],
                    cwd=repo_dir,
                    capture_output=True,
                    timeout=30,
                )
                subprocess.run(
                    ["git", "worktree", "prune"],
                    cwd=repo_dir,
                    capture_output=True,
                    timeout=30,
                )
        with contextlib.suppress(Exception):
            shutil.rmtree(review_worktree, ignore_errors=True)

    def _emit_ai_review_fallback(self, job_id: str, reviewer_model: str, reason: str, detail: str = "") -> None:
        self.store.append_event(
            job_id,
            "AI_REVIEW_FALLBACK",
            {
                "reviewer_model": reviewer_model,
                "reason": reason,
                "detail": detail[:240],
            },
        )

    def _moved_on(self, job: dict[str, Any]) -> bool:
        """Whether the job went back to work or settled since this review began.

        A person sent a job back while a review of the older commit was running; its findings then
        replaced the person's instructions, and a running job was marked as queued (Dec 2026).
        """
        now = self.store.fetchone("SELECT state FROM jobs WHERE id=?", (job["id"],))
        before = str(job.get("state") or "")
        return bool(now) and str(now["state"]) != before and str(now["state"]) in (
            "queued", "running", "cancelling", "cancelled", "done", "rejected", "needs_human",
        )

    def _handle_reviewer_verdict(
        self,
        job: dict[str, Any],
        job_id: str,
        reviewer_model: str,
        reviewer_route: dict[str, Any] | None,
        verdict: dict[str, Any],
        commit_sha: str,
        auto_fixup: bool,
        max_fixup_rounds: int,
        on_queue_fixup: Callable[..., Any] | None,
        worktree: str,
        review_dir: str = "",
    ) -> dict[str, Any] | None:
        """Handle a valid (parseable) reviewer verdict. Returns a result dict, or None to keep trying."""
        reviewer_route_id = str((reviewer_route or {}).get("id") or "")

        if self.person_decided(job_id):
            # Somebody decided while this review was running: that stands.
            self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "already_reviewed_by_person"})
            return {"status": "skipped_already_reviewed", "reviewer_model": None}
        if self._moved_on(job):
            self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "the job is being worked on again"})
            return {"status": "skipped_moved_on", "reviewer_model": None}

        if verdict["verdict"] == "approved" and not approval_counts(self, job, reviewer_route or {}):
            self.store.append_event(
                job_id, "AI_REVIEW_WEAK",
                {"reviewer_model": reviewer_model, "summary": verdict.get("summary") or "", "commit_sha": commit_sha},
            )
            return None

        if verdict["verdict"] == "approved":
            return self._approve_by_review(job_id, reviewer_model, reviewer_route_id, verdict, commit_sha)

        # Issues found (or an AI rejection, which is handled the same way):
        # record the findings and queue a fixup when allowed. Only a person's
        # verdict makes a job rejected; an AI rejection stays in awaiting_review
        # for a stronger reviewer or a person when the fixup limit is reached.
        # Issues found: record ai_issues_found and emit findings.
        issues = verdict.get("issues") or []
        summary = verdict.get("summary") or ""
        note = f"[AI review by {reviewer_model} - {len(issues)} issue(s)] {summary} | " + "; ".join(
            f"[{i.get('severity')}] {i.get('file')}: {i.get('detail')}" for i in issues
        )
        asked_already = only_small_remarks(verdict) and small_remarks_were_sent(self.store, job_id)
        round_number = self._next_review_round(job_id)
        self.store.execute(
            "INSERT INTO reviews (job_id, round, decision, diff_sha, reviewer_route_id, ci_evidence_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (job_id, round_number, "ai_issues_found", commit_sha, reviewer_route_id,
             json.dumps({"note": note}), utc_now_iso()),
        )
        self.store.append_event(
            job_id,
            "AI_REVIEW_FINDINGS",
            {"reviewer_model": reviewer_model, "verdict": verdict["verdict"], "summary": summary, "issues": issues,
             "seconds": verdict.get("seconds"), "commit_sha": commit_sha},
        )
        if asked_already and approval_counts(self, job, reviewer_route or {}):
            # The author had its turn at them. They stay on the record; a finished job does not wait for them.
            return self._approve_by_review(job_id, reviewer_model, reviewer_route_id, {
                **verdict, "summary": f"Good, with small remarks left: {summary}"}, commit_sha)
        return self._after_findings(
            job, reviewer_model, {**verdict, "issues": issues, "summary": summary}, commit_sha,
            auto_fixup=auto_fixup, max_fixup_rounds=max_fixup_rounds, on_queue_fixup=on_queue_fixup, review_dir=review_dir,
        )

    def _approve_by_review(self, job_id: str, reviewer_model: str, reviewer_route_id: str, verdict: dict[str, Any],
                           commit_sha: str) -> dict[str, Any]:
        summary = verdict.get("summary") or ""
        self.store.execute(
            "INSERT INTO reviews (job_id, round, decision, diff_sha, reviewer_route_id, ci_evidence_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (job_id, self._next_review_round(job_id), "ai_reviewed_committed", commit_sha, reviewer_route_id,
             json.dumps({"note": f"[AI reviewed by {reviewer_model}] {summary}"}), utc_now_iso()),
        )
        self.store.append_event(job_id, "AI_REVIEW_APPROVED", {
            "reviewer_model": reviewer_model, "summary": summary, "commit_sha": commit_sha, "seconds": verdict.get("seconds"),
        })
        self._set_state_done(job_id)
        return {"status": "approved", "reviewer_model": reviewer_model, "summary": summary, "commit_sha": commit_sha}

    def _after_findings(
        self,
        job: dict[str, Any],
        reviewer_model: str,
        verdict: dict[str, Any],
        commit_sha: str,
        *,
        auto_fixup: bool,
        max_fixup_rounds: int,
        on_queue_fixup: Callable[..., Any] | None,
        review_dir: str,
    ) -> dict[str, Any]:
        """What follows on record findings: a correction, a new approach, or a person."""
        job_id, worktree = str(job["id"]), str(job.get("worktree") or "")
        issues, summary = verdict.get("issues") or [], verdict.get("summary") or ""
        turned_back = turned_back_counts(self.store, worktree).get(worktree, 0)
        small = only_small_remarks(verdict) and not small_remarks_were_sent(self.store, job_id)
        if small:
            # Serious faults came down to small ones: that is getting done, not going round.
            turned_back = 0
        if auto_fixup and turned_back >= stop_at():
            return self._stop_going_round(job, reviewer_model, turned_back, issues)
        looks = auto_fixup and on_queue_fixup is not None and turned_back >= diagnosis_at()
        if looks and not has_new_approach(self.store, worktree):
            queued = self._change_the_approach(job, commit_sha, turned_back, on_queue_fixup, review_dir or worktree)
            if queued is not None:
                return queued

        # Count prior AI fixup rounds for this job since the last human verdict.
        prior_rounds = 0
        for event in self.store.events(job_id):
            if event["type"] == "REVIEW_VERDICT":
                prior_rounds = 0
            elif event["type"] == "AI_FIXUP_QUEUED":
                payload = event.get("payload") or {}
                # A diagnosis is a new start with a smaller piece of work.
                prior_rounds = 0 if payload.get("diagnosis") else max(prior_rounds, int(payload.get("fixup_round") or 0))

        if auto_fixup and (small or prior_rounds < max_fixup_rounds) and on_queue_fixup is not None and worktree and Path(worktree).is_dir():
            if self.person_decided(job_id) or self._moved_on(job):
                self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "the job is being worked on again"})
                return {"status": "skipped_moved_on", "reviewer_model": None}
            fixup_round = prior_rounds + 1
            brief_path_out = str(Path(worktree) / ".curator-reports" / f"fixup-round-{fixup_round}.md")
            write_fixup_brief(job, reviewer_model, verdict, brief_path_out)
            if verdict.get("verdict") == "rejected":
                reason = (verdict.get("summary") or "").strip() or "rejected by AI reviewer"
                original = Path(brief_path_out).read_text(encoding="utf-8", errors="replace")
                Path(brief_path_out).write_text(f"Reason: {reason}\n\n{original}", encoding="utf-8")
            on_queue_fixup(job, brief_path_out, fixup_round)
            self.store.append_event(
                job_id,
                "AI_FIXUP_QUEUED",
                {
                    "reviewer_model": reviewer_model,
                    "fixup_round": fixup_round,
                    "issues": issues,
                    "brief": brief_path_out,
                    "small": small,
                },
            )
            return {
                "status": "fixup_queued",
                "round": fixup_round,
                "issues": issues,
                "reviewer_model": reviewer_model,
            }

        # All automatic fixup rounds are spent: fail it rather than leave it waiting on a person.
        if auto_fixup:
            reason = f"AI review found issues after {prior_rounds} fixup rounds"
            self.store.append_event(job_id, "AI_REVIEW_LEFT", {"job_id": job_id, "rounds": prior_rounds})
            self.store.execute(
                "UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (utc_now_iso(), job_id)
            )
            self.store.append_event(job_id, "FAILED", {"job_id": job_id, "reason": reason, "source": "ai_review"})
            return {
                "status": "failed_unresolved_review",
                "reviewer_model": reviewer_model,
                "verdict": verdict["verdict"],
                "issues": issues,
                "summary": summary,
            }
        return {
            "status": "issues_noted",
            "reviewer_model": reviewer_model,
            "verdict": verdict["verdict"],
            "issues": issues,
            "summary": summary,
        }

    def _reviewers_not_asked(
        self, job: dict[str, Any], asked: set[str], tried: list[dict[str, str]]
    ) -> list[dict[str, Any]]:
        """The next reviewers when all of the first ranking failed. Empty: enough of them, or nobody is left.

        A full or closed provider is no attempt: nobody looked at the work, so the next model is asked at once.
        """
        busy_errors = ROUTE_COOLDOWN_STATES | {"LocalProbeBusy"}
        looked = sum(entry["error"] not in busy_errors for entry in tried)
        remaining = MAX_REVIEWER_ATTEMPTS - looked
        if remaining <= 0:
            return []
        try:
            ranked = rank_reviewer_routes(
                self, job, limit=remaining + len(asked), exclude_route_ids=asked
            )
        except TypeError:
            ranked = rank_reviewer_routes(self, job, limit=remaining + len(asked))
        return [route for route in ranked if str(route.get("id") or "") not in asked][:remaining]

    def _next_reviewer(self, job: dict[str, Any], ranked: list[dict[str, Any]]) -> dict[str, Any]:
        """Take the next reviewer from the ranking: of those that count alike, one at a provider no other review uses.

        Reviews run side by side. All asking the same model at once would only use up its limit.
        """
        job_id = str(job["id"])
        counts = {id(route): approval_counts(self, job, route) for route in ranked}
        with self._reviewing_lock:
            busy = {provider for other, provider in self._reviewing.items() if other != job_id}
            chosen = min(ranked, key=lambda r: (not counts[id(r)], str(r.get("provider") or "") in busy))
            self._reviewing[job_id] = str(chosen.get("provider") or "")
        ranked.remove(chosen)
        return chosen

    def ai_review_job(
        self,
        job_id: str,
        *,
        auto_fixup: bool = True,
        max_fixup_rounds: int = 2,
        on_queue_fixup: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Run an independent AI review of one job, with ranked candidates and clean fallback.

        Tries each ranked reviewer candidate in turn. A candidate that times out,
        goes busy, raises, or returns unparseable output emits an
        AI_REVIEW_FALLBACK event and is skipped; the next candidate is tried.
        Never records a bogus review row or queues a bogus fixup for
        unparseable/timeout output. When every candidate fails, returns
        ``reviewer_failed`` with the list of tried candidates. When no diff can
        be resolved, returns ``no_diff_available``.

        The review runs in a temporary detached checkout so it never counts as a
        writer and cannot change the job's files. When a newer job exists for the
        worktree, or the job was already reviewed by a person, the review is
        skipped. Jobs that failed before any attempt are not reviewed.

        Returns a status dict: ``approved``/``fixup_queued``/``issues_noted``/
        ``no_reviewer_available``/``no_diff_available``/``reviewer_failed``/
        ``skipped_newer_job``/``skipped_already_reviewed``.
        """
        job = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if job is None:
            raise KeyError(job_id)

        worktree = job.get("worktree") or ""

        # Skip if a newer job exists for this worktree.
        if worktree and self.store.fetchone(
            "SELECT 1 FROM jobs WHERE worktree=? AND id<>? AND created_at>?",
            (worktree, job_id, job["created_at"])
        ):
            self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "newer_job_exists"})
            return {"status": "skipped_newer_job", "reviewer_model": None}

        # Skip if already reviewed by a person (REVIEWED event or human review decision).
        if self.person_decided(job_id):
            self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "already_reviewed_by_person"})
            return {"status": "skipped_already_reviewed", "reviewer_model": None}
        existing_review = self.store.fetchone(
            "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,)
        )
        if existing_review and str(existing_review["decision"]) in {"accepted", "accepted_with_fixes", "rejected"}:
            self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "human_review_decision"})
            return {"status": "skipped_already_reviewed", "reviewer_model": None}

        # Skip jobs that failed before any attempt (no COMMIT event, no worktree commits).
        has_any_attempt = False
        for event in self.store.events(job_id):
            if event["type"] == "ATTEMPT_STARTED":
                has_any_attempt = True
                break
        if not has_any_attempt:
            self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "no_attempt"})
            return {"status": "skipped_no_attempt", "reviewer_model": None}

        # Resolve the base SHA. An old job may lack base_sha: allow the review
        # when the worktree has a commit or a COMMIT event, and fall back to
        # "HEAD~1" for the diff when base_sha is empty.
        base_sha = str(job.get("base_sha") or "")
        if not base_sha:
            sha_from_event = None
            for event in self.store.events(job_id):
                if event["type"] == "COMMIT":
                    payload = event.get("payload") or event.get("payload_json") or {}
                    sha_from_event = str(payload.get("sha") or "").strip() or None
                    if sha_from_event:
                        break
            if sha_from_event:
                base_sha = sha_from_event
            elif worktree and Path(worktree).is_dir():
                base_sha = "HEAD~1"
            else:
                return {"status": "no_verified_commit", "reviewer_model": None}

        # Resolve the actual committed HEAD sha: git rev-parse HEAD, falling
        # back to the COMMIT event sha or base_sha. Record THIS commit_sha.
        commit_sha = base_sha
        has_worktree_commit = False
        if worktree and Path(worktree).is_dir():
            try:
                result = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, errors="replace", timeout=30
                )
                if result.returncode == 0:
                    head = result.stdout.strip()
                    if head:
                        commit_sha = head
                        has_worktree_commit = True
            except (OSError, subprocess.SubprocessError):
                pass

        brief_path = job.get("brief_path") or ""
        artifact = job_artifact_dir(job_id)
        report_path = str(artifact / "report.json")
        if worktree and not Path(report_path).exists():
            report_path = str(Path(worktree) / ".curator-reports" / "report.json")

        # Rank independent reviewer candidates first; exclude the author model
        # when others exist; strictly local-only for private jobs.
        ranked = rank_reviewer_routes(self, job, limit=MAX_REVIEWER_ATTEMPTS)
        if not ranked:
            self.supervisor.emit(job_id, "AI_REVIEW_EXHAUSTED", {"job_id": job_id, "tried": [], "reason": "no reviewer open"})
            return {"status": "no_reviewer_available", "reviewer_model": None}
        tried: list[dict[str, str]] = []

        # Repo-aware diff context: fall back to a repo copy in
        # CURATOR_WORKTREE_ROOTS containing commit_sha when the worktree is
        # gone, so we never send an empty '..HEAD' diff to the LLM.
        repo_dir: str | None = None
        if not has_worktree_commit and commit_sha and commit_sha != base_sha:
            repo_dir = self._find_repo_dir_containing(commit_sha)
        if repo_dir is None:
            repo_dir = self._repo_dir_for_worktree(worktree)

        # The review NEVER runs inside the job's worktree: it must not count as
        # a writer and must not be able to change the job's files (Dec 2026: a
        # review of an older job blocked a newer job for the same worktree with
        # "a writer is still active"). It runs in a temporary detached checkout
        # of the job's commit; when that cannot be created, an empty temporary
        # directory is used (the diff is already in the prompt). The checkout is
        # removed afterwards, and a leftover from a crash is removed on the next
        # review of the same job.
        lock_owner = f"review:{job_id}:{os.getpid()}:{threading.get_ident()}"
        if not self.store.acquire_review_lock(job_id, lock_owner):
            self.store.append_event(
                job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "review_locked"}
            )
            return {"status": "review_locked", "reviewer_model": None}

        review_worktree: str | None = None
        review_source_dir = repo_dir if repo_dir and Path(repo_dir).is_dir() else None
        effective_worktree = ""
        effective_repo_dir: str | None = None
        try:
            # Inside the try so a failure here still releases the review lock
            # in the finally below.
            if review_source_dir and commit_sha:
                review_worktree = self._create_detached_review_worktree(
                    review_source_dir, commit_sha, job_id
                )
            effective_worktree = review_worktree or ""
            effective_repo_dir = review_source_dir
            if not review_worktree:
                import tempfile

                effective_worktree = tempfile.mkdtemp(prefix="curator-review-nogit-")

            ctx = collect_review_context(
                effective_worktree,
                base_sha,
                brief_path,
                report_path,
                commit_sha=commit_sha,
                repo_dir=effective_repo_dir,
            )
            if ctx["unreadable"]:
                # Nobody may judge, let alone approve, a change that git could not show.
                # A broken worktree must not leave the job waiting for a person.
                self._emit_ai_review_fallback(job_id, "", "unreadable", f"git could not read commit {commit_sha}")
                self.supervisor.emit(job_id, "FAILED", {
                    "job_id": job_id,
                    "reason": f"the job's commit could not be read in its worktree ({commit_sha}): worktree history is missing or corrupt",
                    "source": "ai_review",
                })
                self.store.execute(
                    "UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (utc_now_iso(), job_id)
                )
                return {"status": "failed_unreadable_commit", "reviewer_model": None}
            if not ctx["diff"] and not has_worktree_commit:
                return {"status": "no_diff_available", "reviewer_model": None}

            left = self_recovery.unanswered_findings(self.store, job_id) if auto_fixup else None
            if left is not None and str(left.get("commit_sha") or commit_sha) == commit_sha:
                # A restart came between the findings and what follows on them: the review itself is done.
                reviewer_model = str(left.get("reviewer_model") or "")
                self.store.append_event(job_id, "AI_REVIEW_RESUMED", {"job_id": job_id, "reviewer_model": reviewer_model})
                return self._after_findings(
                    job, reviewer_model, left, commit_sha, auto_fixup=auto_fixup, max_fixup_rounds=max_fixup_rounds,
                    on_queue_fixup=on_queue_fixup, review_dir=effective_worktree,
                )

            # Parse project-defined check results from the job row (if present).
            checks: list[dict[str, Any]] = []
            checks_json = job.get("check_results_json")
            if checks_json and isinstance(checks_json, str):
                try:
                    parsed = json.loads(checks_json)
                    if isinstance(parsed, list):
                        checks = parsed
                except (json.JSONDecodeError, ValueError):
                    pass

            def judged(
                model: str, route: dict[str, Any], answer: dict[str, Any], part: dict[str, Any] | None,
            ) -> dict[str, Any] | None:
                if part is None:
                    return self._handle_reviewer_verdict(
                        job, job_id, model, route, answer, commit_sha, auto_fixup, max_fixup_rounds, on_queue_fixup,
                        worktree, effective_worktree,
                    )
                if answer["verdict"] == "approved" and not approval_counts(self, job, route):
                    self.store.append_event(job_id, "AI_REVIEW_WEAK", {
                        "reviewer_model": model, "summary": answer.get("summary") or "", "commit_sha": commit_sha})
                    return None
                payload = {
                    "part": part["key"], "files": part["files"], "commit_sha": commit_sha, "reviewer_model": model,
                    "route_id": str(route.get("id") or ""), "verdict": answer["verdict"],
                    "summary": answer.get("summary") or "", "issues": answer.get("issues") or [],
                    "seconds": answer.get("seconds"),
                }
                self.store.append_event(job_id, "AI_REVIEW_PART", payload)
                return {"status": PART_REVIEWED, "answer": payload}

            def review(part: dict[str, Any] | None) -> dict[str, Any]:
                """Ask one reviewer after the other until one has judged this part (or the whole change)."""
                prompt_too_large = False
                tried.clear()
                # One review is one session: whoever cannot go on leaves what it read to the next.
                review_began = time.time()
                session_id = ""
                cooling_now = set(get_cooling_routes(self.store))
                open_to_ask = [r for r in ranked if str(r.get("id") or "") not in cooling_now]
                asked: set[str] = set(cooling_now)
                objection: tuple[str, dict[str, Any], dict[str, Any]] | None = None
                weak_approvals = 0

                while open_to_ask or (open_to_ask := self._reviewers_not_asked(job, asked, tried)):
                    candidate = self._next_reviewer(job, open_to_ask)
                    reviewer_model = self._reviewer_route_model(candidate)
                    asked.add(str(candidate.get("id") or ""))
                    if not reviewer_model:
                        continue
                    if tried and self._moved_on(job):
                        self.store.append_event(job_id, "AI_REVIEW_SKIPPED", {"job_id": job_id, "reason": "the job is being worked on again"})
                        return {"status": "skipped_moved_on", "reviewer_model": None}
                    if tried:
                        session_id, _failed = self._unfinished_review(effective_worktree, review_began)
                        if session_id:
                            with contextlib.suppress(Exception):
                                # A reviewer cut off by its time limit may still be at work in there.
                                self.harness.interrupt_session(session_id, cwd=effective_worktree)
                            self.supervisor.emit(job_id, "AI_REVIEW_CONTINUED",
                                                 {"reviewer_model": reviewer_model, "session_id": session_id})
                    review_started = time.monotonic()
                    try:
                        raw = self._run_reviewer(
                            candidate,
                            effective_worktree,
                            brief_path,
                            report_path,
                            base_sha,
                            commit_sha=commit_sha,
                            repo_dir=effective_repo_dir,
                            timeout=reviewer_timeout(self.store, reviewer_model),
                            lessons=self.lessons.prompt_for_reviewer(job_id),
                            checks=checks,
                            session_id=session_id,
                            part=part,
                        )
                    except OSError as exc:
                        # OSError at launch (e.g., errno 7 "Argument list too long") is a Curator
                        # fault: the prompt is too large for the CLI argument limit. Do not try
                        # other models with the same input and do not cool their routes.
                        if getattr(exc, "errno", None) == 7:
                            self.store.append_event(
                                job_id,
                                "AI_REVIEW_PROMPT_TOO_LARGE",
                                {
                                    "reviewer_model": reviewer_model,
                                    "error": str(exc),
                                },
                            )
                            tried.append({"model": reviewer_model, "error": "OSError_E2BIG"})
                            # Stop trying candidates: the same too-large prompt will fail for all.
                            prompt_too_large = True
                            break
                        # Other OSErrors: treat as fallback and try next candidate.
                        self._emit_ai_review_fallback(
                            job_id, reviewer_model, type(exc).__name__, str(exc)
                        )
                        tried.append({"model": reviewer_model, "error": type(exc).__name__})
                        continue
                    except ReviewerRefused as exc:
                        self._emit_ai_review_fallback(job_id, reviewer_model, exc.state, str(exc))
                        self._rest_the_route(candidate, exc.state, str(exc))
                        tried.append({"model": reviewer_model, "error": exc.state})
                        from .router import is_account_wide_exhaustion

                        if exc.state in {"quota_exhausted", "credit_error"} and is_account_wide_exhaustion(str(exc)):
                            spent_group = str(candidate.get("concurrency_group") or "")
                            if spent_group:
                                kept: list[dict[str, Any]] = []
                                for rem in open_to_ask:
                                    if str(rem.get("concurrency_group") or "") == spent_group:
                                        rid = str(rem.get("id") or "")
                                        if rid:
                                            asked.add(rid)
                                    else:
                                        kept.append(rem)
                                open_to_ask = kept
                        continue
                    except (subprocess.TimeoutExpired, LocalProbeBusy, RuntimeError) as exc:
                        self._emit_ai_review_fallback(
                            job_id, reviewer_model, type(exc).__name__, str(exc)
                        )
                        tried.append({"model": reviewer_model, "error": type(exc).__name__})
                        continue
                    verdict = parse_review_verdict(raw)
                    if verdict["verdict"] == "unparseable":
                        # It has read the work already: one small question in its own session
                        # brings the verdict that a new reviewer would need minutes for.
                        unfinished, failed = self._unfinished_review(effective_worktree, review_began)
                        if unfinished and not failed:
                            verdict = self._finish_review(candidate, unfinished, effective_worktree)
                        elif raw.strip() and not unfinished:
                            verdict = self._review_as_json(candidate, raw, effective_worktree)
                    if verdict["verdict"] == "unparseable":
                        self._emit_ai_review_fallback(
                            job_id, reviewer_model, "unparseable", raw.strip()[-600:] or "empty answer"
                        )
                        tried.append({"model": reviewer_model, "error": "unparseable"})
                        continue
                    # Capture the review session after the verdict is parsed so a
                    # normal first review can be re-asked in that same session.
                    if not session_id:
                        session_id, _failed = self._unfinished_review(effective_worktree, review_began)
                    # An approval that leaves a lost test or a hidden page part unmentioned
                    # is not accepted: the same reviewer is asked once more with that list.
                    lost = list((lost_in_part(ctx.get("lost") or [], ctx["whole_diff"], part["files"]) if part else ctx.get("lost")) or [])
                    if verdict["verdict"] == "approved" and lost and verdict_mentions_lost(verdict, lost):
                        self.store.append_event(
                            job_id, "AI_REVIEW_ASKED_AGAIN", {"reviewer_model": reviewer_model, "lost": lost}
                        )
                        again = self._ask_again_about_lost(
                            candidate, lost, effective_worktree, session_id=session_id
                        )
                        if again["verdict"] != "unparseable":
                            again["seconds"] = round(time.monotonic() - review_started, 1)
                            still_missing = verdict_mentions_lost(again, lost)
                            if still_missing:
                                self.store.append_event(
                                    job_id,
                                    "AI_REVIEW_ASKED_AGAIN",
                                    {
                                        "reviewer_model": reviewer_model,
                                        "lost": lost,
                                        "still_missing": still_missing,
                                        "note": "second answer still omits lost entries",
                                    },
                                )
                            verdict = again
                    self.lessons.record_broken(job_id, verdict.get("lessons_broken"))
                    verdict = filter_part_issues(verdict, part)
                    verdict["seconds"] = round(time.monotonic() - review_started, 1)
                    if (
                        verdict["verdict"] == "needs_fixes"
                        and not (verdict.get("issues") or [])
                        and not (verdict.get("lessons_broken") or [])
                    ):
                        # A reviewer that says needs_fixes without naming a single issue or broken
                        # lesson (for example refusing an excerpt) gives the author nothing to repair.
                        self._emit_ai_review_fallback(
                            job_id,
                            reviewer_model,
                            "empty_findings",
                            str(verdict.get("summary") or "reviewer returned needs_fixes with no issues"),
                        )
                        tried.append({"model": reviewer_model, "error": "empty_findings"})
                        continue
                    if (verdict["verdict"] in {"needs_fixes", "rejected"} and objection is None
                            and not approval_counts(self, job, candidate)):
                        # A weak reviewer's "looks fine" decides nothing, so neither does its complaint alone: the five
                        # smallest had sent back every one of 29 jobs, finished ones for faults they did not have.
                        # The next one reads the work for itself, without having read this answer.
                        objection = (reviewer_model, candidate, verdict)
                        self.store.append_event(job_id, "AI_REVIEW_WEAK", {
                            "reviewer_model": reviewer_model, "verdict": verdict["verdict"], "commit_sha": commit_sha,
                            "summary": verdict.get("summary") or "", "issues": verdict.get("issues") or [],
                        })
                        tried.append({"model": reviewer_model, "error": "its complaint needs a second reviewer"})
                        session_id, review_began = "", time.time()
                        continue
                    # A valid verdict: proceed as before and stop trying candidates.
                    handled = judged(reviewer_model, candidate, verdict, part)
                    if handled is not None:
                        return handled
                    if verdict["verdict"] == "approved":
                        weak_approvals += 1
                    # Should not happen for a valid verdict, but keep trying defensively.
                    tried.append({"model": reviewer_model, "error": "unhandled_verdict"})

                if objection is not None and weak_approvals == 0 and (handled := judged(*objection, part)) is not None:
                    return handled  # nobody else could be asked: better its complaint than a job that waits

                # Every candidate failed, timed out, or returned unparseable output:
                # no bogus review row, no bogus fixup, no unhandled traceback.
                if prompt_too_large:
                    self.supervisor.emit(job_id, "AI_REVIEW_EXHAUSTED", {"job_id": job_id, "tried": tried, "reason": "prompt_too_large"})
                    return {"status": "prompt_too_large", "reviewer_model": None, "tried": tried}
                # Nobody looked at the work (or only weak reviewers answered while strong ones
                # were cooling): this does not count against MAX_REVIEW_RETRIES.
                non_burning = ROUTE_COOLDOWN_STATES | {"LocalProbeBusy", "its complaint needs a second reviewer", "unhandled_verdict"}
                full = all(entry["error"] in non_burning for entry in tried)
                self.supervisor.emit(
                    job_id, "AI_REVIEW_EXHAUSTED",
                    {"job_id": job_id, "tried": tried, **({"reason": "reviewers full"} if full else {})},
                )
                return {"status": "reviewer_failed", "reviewer_model": None, "tried": tried}

            if not ctx["parts"]:
                return review(None)
            # Too large for one review: every part gets its own, and only all of them together decide. An answer
            # stays good for a part that has not changed since the last human verdict; a complaint only for the
            # commit it was made about.
            known: dict[str, dict[str, Any]] = {}
            for event in self.store.events(job_id):
                if event["type"] == "REVIEW_VERDICT":
                    known.clear()
                    continue
                payload = event.get("payload") or {}
                if event["type"] == "AI_REVIEW_PART" and (
                        payload.get("verdict") == "approved" or payload.get("commit_sha") == commit_sha):
                    known[str(payload.get("part"))] = payload
            answers: list[dict[str, Any]] = []
            for part in ctx["parts"]:
                answer = known.get(part["key"])
                if answer is None:
                    outcome = review(part)
                    if outcome["status"] != PART_REVIEWED:
                        return outcome  # the parts already judged are kept for the next try
                    answer = outcome["answer"]
                answers.append(answer)
            deciding = next((a for verdict in ("rejected", "needs_fixes") for a in answers if a["verdict"] == verdict), answers[-1])
            route = next((dict(r) for r in self.catalog.routes() if str(r.get("id") or "") == deciding["route_id"]),
                         {"id": deciding["route_id"]})
            together = {
                "verdict": deciding["verdict"],
                "summary": f"Reviewed in {len(answers)} parts. " + " ".join(a["summary"] for a in answers if a["summary"]),
                "issues": [issue for a in answers for issue in a["issues"]],
                "seconds": round(sum(float(a.get("seconds") or 0) for a in answers), 1),
            }
            if deciding["verdict"] == "approved":
                # Each part was approved by a reviewer whose word counts.
                if self.person_decided(job_id):
                    return {"status": "skipped_already_reviewed", "reviewer_model": None}
                if self._moved_on(job):
                    return {"status": "skipped_moved_on", "reviewer_model": None}
                return self._approve_by_review(job_id, deciding["reviewer_model"], deciding["route_id"], together, commit_sha)
            return self._handle_reviewer_verdict(
                job, job_id, deciding["reviewer_model"], route, together, commit_sha, auto_fixup, max_fixup_rounds,
                on_queue_fixup, worktree, effective_worktree,
            ) or {"status": "reviewer_failed", "reviewer_model": None, "tried": tried}
        finally:
            with self._reviewing_lock:
                self._reviewing.pop(job_id, None)
            try:
                self.store.release_review_lock(job_id, lock_owner)
            except Exception:
                log.exception("failed to release review lock for job %s", job_id)
            # Clean up the temporary review checkout (also removes a leftover
            # from a crashed run, which the deterministic path replaced).
            if review_worktree:
                self._remove_review_worktree(review_worktree, review_source_dir)
            if not review_worktree and effective_worktree and Path(effective_worktree).is_dir():
                import shutil

                with contextlib.suppress(Exception):
                    shutil.rmtree(effective_worktree, ignore_errors=True)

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
        free_rows = [row for row in rows if is_free_route(row)]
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

    def answering_now(self, routes: list[dict[str, Any]]) -> set[str]:
        """Which of these models are worth a try now, although they are cooling down.

        Each is asked one short question, several at a time. An answer is shared for a moment,
        so that ten jobs do not ask the same model ten times. Where a provider cannot be asked
        this way, one of its models is tried for real, at most every ASK_BY_TRYING_S.
        """
        now = self.clock()
        worth: set[str] = set()
        ask: list[dict[str, Any]] = []
        with self._asked_lock:
            for route in routes:
                told = self._asked.get(str(route["id"]))
                if told and now - told[0] < ASK_AGAIN_AFTER_S:
                    if told[1]:
                        worth.add(str(route["id"]))
                else:
                    ask.append(route)

        def put(route: dict[str, Any]) -> tuple[dict[str, Any], Any]:
            return route, self.probes.probe_direct_text(route)

        with ThreadPoolExecutor(max_workers=DIRECT_PROBE_MAX_CONCURRENT) as pool:
            answers = list(pool.map(put, ask))
        with self._asked_lock:
            for route, outcome in answers:
                route_id = str(route["id"])
                if outcome.error_code == "no_endpoint":
                    group = "by trying:" + str(route.get("quota_group") or route.get("concurrency_group") or route_id)
                    tried = self._asked.get(group)
                    if tried is None or now - tried[0] >= ASK_BY_TRYING_S:
                        self._asked[group] = (now, True)
                        worth.add(route_id)
                    continue
                self._asked[route_id] = (now, outcome.state == "ok")
                if outcome.state == "ok":
                    worth.add(route_id)
        return worth

    # ------------------------------------------------------------------- run
    def capable_model_recheck(self, job_id: str, request: RunRequest, *, reason: str) -> Selection:
        """One bounded fresh recheck of every capable route before queueing or failing.

        Re-discovers the catalog (bounded: one refresh pass, no probes, no
        retries) and re-runs the same policy selection the run applies -
        privacy, free-only, route health, probe states, and the capability
        floor - across every provider and the local models. Emits a
        CAPABLE_MODEL_RECHECK event so the outcome is observable in the job's
        event log: which routes are capable now, and whether any of them has
        a free capacity slot. Never raises: a failed refresh still rechecks
        against the catalog as it stands.
        """
        constraints = request.constraints()
        refreshed = False
        now = self.clock()
        cooldown_left = RECHECK_REFRESH_COOLDOWN_S - (now - self._last_recheck_refresh)
        if cooldown_left <= 0:
            try:
                self.refresh_catalog()
                refreshed = True
                self._last_recheck_refresh = now
            except Exception:
                log.exception("capable-model recheck: catalog refresh failed for job %s", job_id)
        routes = list(request.routes) if request.routes is not None else self.catalog.routes()
        probe_states = request.probe_states if request.probe_states is not None else self._probe_states(routes)
        from .policy import bootstrap_scores

        scores = bootstrap_scores(self.store, routes)
        free_rows = [row for row in routes if is_free_route(row)]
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
        free_group = self._first_group_with_capacity(selection)
        self.supervisor.emit(
            job_id,
            "CAPABLE_MODEL_RECHECK",
            recheck_event_payload(
                job_id,
                reason,
                refreshed,
                cooldown_left > 0,
                [candidate.as_dict() for candidate in selection.ranked],
                [item.as_dict() for item in selection.excluded],
                free_group,
            ),
        )
        return selection

    def _first_group_with_capacity(self, selection: Selection) -> str:
        """The first ranked route's group with a free lease slot, or ''."""
        if self.leases is None:
            return ""
        for candidate in selection.ranked:
            route = candidate.route
            group = str(route.get("concurrency_group") or "")
            if not group:
                provider = str(route.get("provider_id") or "")
                group = f"account:{provider}" if provider else ""
            if group and len(self.leases.holders(group)) < self.leases.capacity(group):
                return group
        return ""

    def run_job(self, request: RunRequest, job_id: str | None = None) -> RunOutcome:
        """Create the job (unless one is given), select routes under policy, and supervise the run."""
        supervisor = self.supervisor
        if job_id is None:
            # Step size is resolved once from the settings/config store or
            # CURATOR_STEP_SIZE env and stored on the job row so the shared
            # create path honours step splitting for every job start,
            # including the API/service path.
            step_size = resolve_step_size(self.store)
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
                step=1,
                step_size=step_size,
            )
        artifact = job_artifact_dir(job_id)
        report_path = artifact / "report.json"
        constraints = request.constraints()
        routes = list(request.routes) if request.routes is not None else self.catalog.routes()
        probe_states = request.probe_states if request.probe_states is not None else self._probe_states(routes)
        from .policy import bootstrap_scores

        scores = bootstrap_scores(self.store, routes)
        free_rows = [row for row in routes if is_free_route(row)]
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
            selection_event_payload(
                selection.selection_id,
                [candidate.as_dict() for candidate in selection.ranked],
                [item.as_dict() for item in selection.excluded],
                selection.paid_disposition,
                selection.reasons,
            ),
        )
        if not selection.ranked:
            # One final fresh recheck of all capable models before declaring
            # none available: a route may have come back between the first
            # selection and now. Bounded: one catalog refresh, one re-selection,
            # no probes, and the outcome is recorded as CAPABLE_MODEL_RECHECK.
            selection = self.capable_model_recheck(job_id, request, reason="no_eligible_model")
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
        if str(result.get("status")) == "requeued" and not result.get("retry_after_s"):
            # Every eligible route was at capacity: the job went back to the
            # waiting pool without an attempt. One fresh recheck of all
            # capable models before leaving it queued; if a route now has
            # capacity, run the job on it. Bounded: one recheck, no retry loop.
            recheck = self.capable_model_recheck(job_id, request, reason="capacity_requeue")
            if recheck.ranked and self._first_group_with_capacity(recheck):
                result = supervisor.run(job_id, recheck)
        self._post_run_sweep(job_id)
        status = str(result.get("status"))
        if (
            status == "awaiting_review"
            and not self.server_reviews_jobs
            and env_flag("CURATOR_AUTO_AI_REVIEW", default=False)
        ):
            # Best-effort background AI review so a finished job does not sit for
            # a human when a high-rated independent reviewer is free. A fixup
            # round re-queues through on_queue_fixup when one is configured;
            # otherwise the job stays awaiting_review with its noted issues.
            threading.Thread(
                target=self._auto_ai_review, args=(job_id,), name=f"curator-ai-review-{job_id}", daemon=True
            ).start()
        return RunOutcome(job_id, status, selection, result, str(report_path))

    def _auto_ai_review(self, job_id: str) -> None:
        """Background AI review of one finished job (best-effort, never raises)."""
        try:
            self.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=MAX_AI_FIXUP_ROUNDS,
                               on_queue_fixup=self.on_queue_fixup)
        except Exception:  # pragma: no cover - housekeeping must never cost a job
            log.exception("auto AI review failed for job %s", job_id)

    def _post_run_sweep(self, job_id: str) -> None:
        """The session cleanup sweep runs after every job (section 9.1).

        The sweep runs through the harness the job itself used: a PI job's
        sessions live in PI's session directory, an OpenCode job's behind the
        OpenCode API.
        """
        job = self.job(job_id)
        if job is None:
            return
        harness = self.harness_for(str(job.get("harness") or "opencode")) or self.harness
        if harness is None:
            return
        try:
            result = cleanup_sweep(
                harness, job_dirs=[job["worktree"]], now=self.clock(), keep=self.store.sessions_in_use()
            )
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

    # ---------------------------------------------------------------
    # Harness registry API
    # ---------------------------------------------------------------

    def harness_registry(self) -> dict[str, Any]:
        """Return the full harness registry state.

        Each harness entry contains: display name, truthful install status,
        version, sign-in status, capability flags, pricing tier, and an
        ``allowed`` flag. Subscription harnesses are always reported
        truthfully; ``allowed`` is false unless the harness is free or is
        named in CURATOR_SUBSCRIPTION_HARNESSES. Job submission rejects a
        disallowed harness with 422.
        """
        result: dict[str, Any] = {}
        for name, info in HARNESS_REGISTRY.items():
            entry = info.as_dict()
            # Report truthful install/sign-in data; mark subscription harnesses
            # as not allowed unless named in CURATOR_SUBSCRIPTION_HARNESSES.
            if not subscription_harness_allowed(name) and info.pricing != "free":
                entry["allowed"] = False
            else:
                entry["allowed"] = True
            result[name] = entry
        return result

    def harness_sessions(self, harness: str, cwd: str | None = None) -> dict[str, Any]:
        """List sessions for a given harness.

        Returns a dict with a "sessions" key containing summaries and
        a "count" of total sessions found.
        """
        sessions = list_harness_sessions(harness, cwd=cwd)
        sessions_out = []
        for s in sessions:
            if hasattr(s, 'as_dict'):
                sessions_out.append(s.as_dict())
            else:
                sessions_out.append({
                    "id": s.id,
                    "title": getattr(s, 'title', None),
                    "started": getattr(s, 'started', None),
                    "last_used": getattr(s, 'last_used', None),
                    "model": getattr(s, 'model', None),
                    "message_count": getattr(s, 'message_count', None),
                    "token_count": getattr(s, 'token_count', None),
                    "directory": getattr(s, 'directory', None),
                })
        return {
            "harness": harness,
            "sessions": sessions_out,
            "count": len(sessions),
        }

    def harness_session_messages(self, harness: str, session_id: str, cwd: str | None = None, limit: int = 40) -> dict[str, Any]:
        """Read messages from a harness session.

        Returns the newest messages (up to ``limit``) in the shape that
        ``session_notes.message_text`` already understands. Unknown records
        are skipped; big files are read in parts.
        """
        registry = HARNESS_REGISTRY.get(harness)
        if registry is None:
            raise ValueError(f"unknown harness: {harness!r}")

        messages = read_harness_messages(harness, session_id, cwd=cwd)
        # Apply limit: return the newest messages
        if limit and len(messages) > limit:
            messages = messages[-limit:]
        return {
            "harness": harness,
            "session_id": session_id,
            "messages": messages,
        }

    # ---------------------------------------------------------------- work done
    # The tally is computed from the source of truth (jobs, job_events,
    # attempts, reviews) on every read. Nothing is materialised, so a job that
    # changes state can never leave a stale aggregate behind, and a number
    # that was never saved stays None: unknown, not zero.
