"""Job supervisor: worktree ownership, stall diagnosis, completion verification.

One branch, one canonical worktree, one attempt lease, and one active harness
session per job. A fencing token rejects events from an older attempt. Every
automatic action is logged with its evidence before it acts, so an interrupt
that turns out to be wrong can still be reviewed afterwards.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import logging
import os
import re
import signal
import sqlite3
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from . import __version__
from ._brief_utils import (
    DEFAULT_STEP_SIZE,
    STEP_SIZE_ENV,
    STEP_SIZE_SETTING_KEY,
    extract_numbered_points,
    format_step_points,
)
from .checks import (
    detect_test_failure_in_report,
    match_checks,
    read_checks_file,
    run_checks_concurrently,
)
from .findings_index import findings_state_from_job, findings_total_for_brief, record_findings_index
from .harness import (
    CommandResult,
    HarnessClient,
    background_shell_secs,
    canonical,
    detect_tool_loop,
    message_diagnosis,
    message_fingerprint,
    message_parts,
    running_shell_tool_secs,
    session_created,
    session_directory,
)
from .harness import session_id as raw_session_id
from .lessons import job_lessons
from .look import add_ui_job_instructions, household_chat_models
from .lost_code import lost_breakpoints, lost_code
from .own_changes import branch_has_own_commits_vs_base, comparison_point, own_commits, project_from_worktree
from .pi_first import REFUSES_PI
from .pricing import calculate_cost_microusd, extract_session_tokens, resolve_commercial_rates
from .probes import ProbeRunner, classify_output, parse_reset, provider_words, sanitize_error
from .router import (
    ROUTE_COOLDOWN_STATES,
    THROTTLE_COOLDOWN_S,
    THROTTLE_SCOPE_STATES,
    AttemptOutcome,
    Directive,
    PlanEntry,
    Router,
    TerminalResult,
    account_scope,
    group_spent_evidence,
    is_account_wide_exhaustion,
    rotate_after_throttle,
)
from .scheduler import JobView, LaneScheduler, LeaseManager, urgency
from .scoring import job_track_record, local_is_faster, loop_record
from .self_recovery import restart_phase_start, restart_sequence
from .session_notes import NOTES_DIR, notes_reminder, write_session_notes
from .sessions import interrupt_active_in_worktree, list_sessions, verify_no_writer
from .store import (
    Store,
    epoch_to_iso,
    is_route_cooling,
    iso_to_epoch,
    new_id,
    record_route_failure,
    record_route_success,
    set_route_cooldown,
    utc_now_iso,
)
from .studio import add_studio_instructions
from .unmeasured import unmeasured_steps

log = logging.getLogger(__name__)

# One session per job. What the next model is told about why it takes over.
CARRY_WHY = {
    "paid_only": "the previous model is no longer free",
    "quota_exhausted": "the previous model used up its free quota",
    "capacity_limited": "the previous model was throttled by its provider",
    "rate_limited": "the previous model was throttled by its provider",
    "credit_error": "the previous model's account refused it",
    "auth_error": "the previous model's account refused it",
    "unavailable": "the previous model is not available",
    "too_large": "the session was too long for the previous model",
    "safety_blocked": "the previous model's provider refused to answer",
    "looping": "the previous model kept repeating the same step",
    "stalled_exhausted": "the previous model stopped answering",
    "verification_failed": "the previous model could not finish it",
}
#: Room a model needs beside the session to work on: its answer and new tool output.
SESSION_ROOM_TOKENS = 30_000
BROKEN_SESSION_TRIES = 3
BROKEN_SESSION_S = 90.0
COMPACT_TRIES = 2
#: A history this large is handed to another model as a compacted copy (about 30,000 tokens; the full session stays
#: and can be read). Each new model has to read it all, and only a few models hold it: on 2026-12-26 a history of
#: 340,000 tokens left a job with nothing but the slowest ones.
LARGE_SESSION_TOKENS = 150_000
COMPACTED_TOKENS = 60_000
NOTES_MAX_SESSIONS = 12

#: A model that said no before it did any work: its quota, its price, its provider or the
#: size of the session. That tells nothing about the job, which goes on to the next model.
REFUSED_STATES = ROUTE_COOLDOWN_STATES | frozenset({"too_large", "safety_blocked"})

# Watchdog defaults from the reference runner: five minutes quiet is a check,
# a running shell tool is exempt up to 45 minutes.
STALL_SECS = 300
# A model that already produced a first token but then went silent is frozen.
# Give it one minute, not the full stall window, unless a tool is running.
POST_FIRST_TOKEN_STALL_S = 60
WATCHDOG_POLL_S = 60
TOOL_MAX_SECS = 2700
HEARTBEAT_S = 600
IDLE_S = 900
MAX_STALL_RESTARTS = 2
LEASE_TTL_S = 900
# After interrupting leftover sessions the OpenCode server can take a moment to
# flip them from busy to interrupted; poll briefly before failing a new job.
SETTLE_AFTER_INTERRUPT_POLLS = 5
SETTLE_AFTER_INTERRUPT_S = 1.0

# Compatibility lines projected from persisted events. They are projections,
# never the source of truth.
EVENT_LINES = ("COMMIT", "IDLE15m", "STALL_CHECK", "STALLED", "RESTARTED", "DONE", "FAILED", "HEARTBEAT")

REPORT_FILENAME = "report.json"
#: How many times a route that committed work is told why its finish was not
#: accepted and asked to fix just that, in the same session, before the job
#: moves to another route.
MAX_VERIFY_FIXUPS = 2
#: A route that went silent (accepted a job and never produced a word) within
#: this window is tried after every other route. Some free routes are silent
#: on every job for days; each one costs a stall window per job.
SILENT_MEMORY_S = 24 * 3600
#: A model that made a job wait at its steps (``SLOW_ROUTE``) twice within a day, or once within this time, is
#: tried after the quick ones. It is never shut out. On 2026-12-26 one model was caught 47 times and chosen again.
SLOW_MEMORY_S = 3600
#: A model whose last jobs all failed the finish check this many times in a row,
#: and that finishes fewer than half of what it starts, is tried last.
UNFINISHED_STREAK = 3
#: Consecutive looping fallthroughs within SILENT_MEMORY_S that trigger
#: immediate runtime demotion behind clean routes.
LOOP_DEMOTE_STREAK = 2
#: How often a running attempt's tool calls are checked for a loop.
LOOP_CHECK_S = 60
#: How many times one route is told it is looping before the job moves on.
MAX_LOOP_STEERS = 2
#: Commit subject written by maintenance drain when saving dirty worktree edits.
MAINTENANCE_WIP_SUBJECT = "WIP: maintenance interrupt"

# Post-commit verification failures for the same commit before the job stops
# routing to more models. A fix-up is only useful when the model can act on the
# reason; repeating it across routes burns time (Dec 2026: 14 attempts, 44 min).
# Several models get their turn before a person is asked: with 2, one weak model
# that forgot to commit a file stopped 15 jobs in four days.
_DEFAULT_MAX_VERIFICATION_FAILURES = 5


def max_verification_failures() -> int:
    raw = os.environ.get("CURATOR_MAX_VERIFICATION_FAILURES", "").strip()
    if not raw:
        return _DEFAULT_MAX_VERIFICATION_FAILURES
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_MAX_VERIFICATION_FAILURES
    return max(1, value)


#: Consecutive carries of the same session across restart/loop/fixup cycles
#: before it is treated as poisoned and a fresh session is started. A stuck
#: loop or a repeated verification failure is not retold to the same session
#: for ever; a fresh session starts with a concise handoff instead.
#: Controlled by CURATOR_CONTINUE_CYCLE_LIMIT (default 3).
_DEFAULT_CONTINUE_CYCLE_LIMIT = 3


def continue_cycle_limit() -> int:
    """Max consecutive carries of one session before a fresh session starts."""
    raw = os.environ.get("CURATOR_CONTINUE_CYCLE_LIMIT", "").strip()
    if not raw:
        return _DEFAULT_CONTINUE_CYCLE_LIMIT
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_CONTINUE_CYCLE_LIMIT


#: Wait before a job whose routes were tried or cooling runs again, doubled per
#: requeue. The watchdog still ends a job that requeues without end.
REQUEUE_BACKOFF_S = 60.0
REQUEUE_BACKOFF_MAX_S = 900.0
#: Wait when no route could be tried at all.
REQUEUE_IDLE_MIN_S = 15.0
REQUEUE_IDLE_MAX_S = 30.0

#: Cooldown threshold for LOCAL_LAST: a route cooling down for more than this
#: many seconds is considered EXHAUSTED (quota/outage), not BUSY (temporary).
#: A route cooling down for this or less is BUSY and blocks local models.
#: Controlled by CURATOR_LOCAL_LAST_COOLDOWN_THRESHOLD_S (default 30 minutes).
_DEFAULT_LOCAL_LAST_COOLDOWN_THRESHOLD_S = 30 * 60


def local_last_cooldown_threshold_s() -> int:
    """Cooldown threshold for LOCAL_LAST in seconds.

    A route with a cooldown longer than this is EXHAUSTED (quota/outage).
    A route with a cooldown shorter than or equal to this is BUSY (temporary).
    Controlled by CURATOR_LOCAL_LAST_COOLDOWN_THRESHOLD_S (default 30 minutes).
    """
    raw = os.environ.get("CURATOR_LOCAL_LAST_COOLDOWN_THRESHOLD_S", "").strip()
    if not raw:
        return _DEFAULT_LOCAL_LAST_COOLDOWN_THRESHOLD_S
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_LOCAL_LAST_COOLDOWN_THRESHOLD_S
    return max(0, value)


#: Remote fallthroughs before promoting the warm local household model ahead of
#: the remaining remote tail. Controlled by CURATOR_LOCAL_FALLBACK_REMOTE_TRIES
#: (default 4; set to 0 to disable the count cap).
_DEFAULT_LOCAL_FALLBACK_REMOTE_TRIES = 4


def local_fallback_remote_tries() -> int:
    """Remote fallthrough cap before promoting the warm local household model."""
    raw = os.environ.get("CURATOR_LOCAL_FALLBACK_REMOTE_TRIES", "").strip()
    if not raw:
        return _DEFAULT_LOCAL_FALLBACK_REMOTE_TRIES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_LOCAL_FALLBACK_REMOTE_TRIES


def watchdog_config_from_env() -> dict[str, int]:
    """Thresholds for the stuck-job watchdog. Sensible defaults, no hardcoded IDs."""

    def _int(name: str, default: int, minimum: int = 1) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return max(minimum, int(raw))
        except ValueError:
            return default

    return {
        "max_runtime_s": _int("CURATOR_JOB_MAX_RUNTIME_S", 3600, 60),
        "max_total_runtime_s": _int("CURATOR_JOB_MAX_TOTAL_RUNTIME_S", 7200, 60),
        "max_job_age_s": _int("CURATOR_JOB_MAX_AGE_S", 3600, 60),
        "max_job_wall_age_s": _int("CURATOR_JOB_MAX_WALL_AGE_S", 7200, 60),
        "no_progress_s": _int("CURATOR_JOB_NO_PROGRESS_S", 1800, 60),
        "max_fallthroughs": _int("CURATOR_JOB_MAX_FALLTHROUGHS", 20, 1),
        "max_attempts": _int("CURATOR_JOB_MAX_ATTEMPTS_TOTAL", 30, 1),
        "max_verification_failures_total": _int("CURATOR_JOB_MAX_VERIFICATION_FAILURES_TOTAL", 10, 1),
        "max_requeue_loops": _int("CURATOR_JOB_MAX_REQUEUE_LOOPS", 10, 1),
        "stuck_queued_s": _int("CURATOR_JOB_STUCK_QUEUED_S", 1800, 60),
    }
#: An attempt that changes no file and makes no commit for this long while it
#: keeps reading is told to stop exploring and write (Dec 2026: two Wander
#: jobs spent 40+ minutes re-reading the same files between commits).
NO_PROGRESS_S = 25 * 60
#: After this many minutes with no file change and no commit, the attempt is
#: terminated and the job falls through to a stronger route. Default 10 minutes.
#: Configurable via CURATOR_NO_PROGRESS_TERMINATE_S.
NO_PROGRESS_TERMINATE_S = 10 * 60
#: Job kinds that are exempt from no-progress termination because they write
#: nothing by nature (research, review, triage, vision).
NO_PROGRESS_EXEMPT_KINDS = frozenset({"vision_research", "research", "review", "triage", "docs_research"})
#: First-edit grace period: longer limit before first nudge (default 20 minutes).
#: Configurable via CURATOR_FIRST_EDIT_GRACE_S.
FIRST_EDIT_GRACE_S = 20 * 60
#: Subsequent gap limit between edits/commits (default 10 minutes).
#: Configurable via CURATOR_SUBSEQUENT_GAP_S.
SUBSEQUENT_GAP_S = 10 * 60
#: Safety cap on one attempt's wall-clock runtime. A looping attempt cannot run
#: forever even if it keeps producing log chatter. An attempt that changed a
#: file or committed within the last ``RUNTIME_PROGRESS_S`` goes on past it, up
#: to ``RUNTIME_HARD_FACTOR`` times the cap: on 2026-12-23 115 of 123 capped
#: attempts were still at work, and each handed its job to another model.
MAX_RUNTIME_S = 30 * 60
RUNTIME_PROGRESS_S = 10 * 60
RUNTIME_HARD_FACTOR = 3
#: How many such nudges one route gets; after that it is left to work.
MAX_NUDGES = 2
#: Threshold for detecting a slow first word from a provider queue.
#: When the last two steps each waited longer than this, the route is considered
#: "queued" (slow first word) and the job is rotated to another free route.
#: Configurable via CURATOR_SLOW_FIRST_WORD_S. Default 45 seconds (90 until 2026-12-27: two such waits cost three minutes).
SLOW_FIRST_WORD_S = 45
#: A model can also be slow at every step without ever being that slow: 60 seconds a step, for hours,
#: while the same work starts within 3 seconds elsewhere (measured on 2026-12-26). When the usual (median) wait
#: over this many of its steps is longer than this, the job moves on as well. CURATOR_STEADY_FIRST_WORD_S.
STEADY_FIRST_WORD_S = 30
STEADY_STEPS = 6
#: A model still streaming (a long planning step, stored empty until it ends)
#: is not nudged for up to this much longer: a nudge interrupts the step and
#: throws the plan away (Dec 2026: a 13 minute plan cut off just before it
#: would have written the files). Past it, the nudge comes anyway.
NUDGE_STREAMING_GRACE_S = 20 * 60
#: Output within this many seconds counts as streaming now.
STREAMING_RECENT_S = 90
#: Maximum seconds a single uninterrupted reasoning-only assistant turn (with
#: zero text or tool calls) may stream before the watchdog treats it as a
#: reasoning loop and hands off to the next model. Configurable via
#: CURATOR_MAX_REASONING_ONLY_S.
MAX_REASONING_ONLY_S = 10 * 60
#: How often leases are renewed while _terminal_result() runs verification checks.
VERIFY_LEASE_HEARTBEAT_S = 60.0
#: For high-priority jobs (lane 0-1 or priority 1-2), wait up to this many
#: minutes for a strong route before starting on a weaker one. Default 5 minutes.
#: Configurable via CURATOR_STRONG_ROUTE_WAIT_S.
STRONG_ROUTE_WAIT_S = 0
#: Where in its worktree a worker writes its report: inside the worktree,
#: because OpenCode asks before writing anywhere else and an unattended
#: worker cannot answer. Kept out of git (``.git/info/exclude``).
REPORT_DIR = ".curator-reports"
#: How many polls a stall interrupt waits for the worktree to be writer-free
#: before the job fails closed. Bounded by poll count, not just the clock: a
#: frozen test clock must not spin here, and a real hang must not last forever.
SETTLE_POLLS = 5
#: After interrupting leftover sessions, wait up to this many seconds for the
#: worktree to become writer-free before treating it as a temporary condition
#: and retrying the same route. Default 120 seconds (2 minutes).
#: Configurable via CURATOR_WRITER_SETTLE_S.
WRITER_SETTLE_S = 120
#: Maximum total time to wait for a writer to clear before failing the job.
#: Nothing is held meanwhile, and a job with nine helper sessions needed over 30 seconds
#: for them to stop (Dec 2026: it was marked failed). Configurable via CURATOR_WRITER_MAX_WAIT_S.
#: Must be short so a cancel is seen within seconds and no provider slot is held.
WRITER_MAX_WAIT_S = 300
#: A worker that stopped on a context limit or a failed compaction. Matched
#: precisely: a log that merely mentions compressing something is healthy.
CONTEXT_LIMIT_RE = re.compile(
    r"maximum context|context (?:window |length )?(?:limit|overflow|exceeded)|"
    r"context_length_exceeded|prompt is too long|token[- ]limit exceeded|"
    r"compaction (?:failed|error)|failed to (?:compress|compact)|"
    r"compress(?:ion)? (?:failed|error)",
    re.IGNORECASE,
)




def resolve_step_size(store: Any = None) -> int:
    """How many points of a brief one step holds.

    The settings store (``curator.step_size``) first, then ``CURATOR_STEP_SIZE``, then
    DEFAULT_STEP_SIZE. A missing or unusable setting never stops a job: on December 25, 2026
    every job started after an update ended with "Step size is not configured".
    """
    found: list[tuple[str, Any]] = []
    if store is not None:
        try:
            found.append((f"settings store key {STEP_SIZE_SETTING_KEY}", store.maintenance_get(STEP_SIZE_SETTING_KEY)))
        except Exception as exc:
            log.warning("step size setting could not be read: %s", exc)
    found.append((f"env {STEP_SIZE_ENV}", os.environ.get(STEP_SIZE_ENV)))
    for source, raw in found:
        text = str(raw or "").strip()
        if not text:
            continue
        if text.isascii() and text.isdigit() and int(text) > 0:
            return int(text)
        log.warning("step size from %s is no positive whole number: %r; not used", source, text)
    return DEFAULT_STEP_SIZE


def _resolve_job_step_size(job: dict[str, Any], store: Any = None) -> int:
    """Return a job's step size, failing fast when it is missing.

    When a store is provided and the job row has no step_size (legacy row or
    a path that did not persist it), resolve from config, persist it, and use it.
    """
    raw = job.get("step_size")
    if raw is None or raw == "":
        if store is not None:
            resolved = resolve_step_size(store)
            job_id = str(job.get("id") or "")
            if job_id:
                store.execute(
                    "UPDATE jobs SET step_size=?, updated_at=? WHERE id=? AND (step_size IS NULL OR step_size='')",
                    (int(resolved), utc_now_iso(), job_id),
                )
                job["step_size"] = int(resolved)
                log.info("job step_size backfilled job_id=%s step_size=%s", job_id, int(resolved))
            return int(resolved)
        return resolve_step_size()
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"job {job.get('id')!r} has invalid step_size={raw!r}; step_size must be a positive integer."
        ) from exc
    if value <= 0:
        raise RuntimeError(f"job {job.get('id')!r} has invalid step_size={value!r}; must be positive.")
    return value


def _step_window(job: dict[str, Any], step_size: int | None = None, store: Any = None) -> dict[str, int] | None:
    """Compute the exact step window for a job.

    Returns None when the brief has no numbered points. Otherwise returns the
    window the current step instruction issues: step, total, step_start/end
    (1-based inclusive point numbers), num_points, step_size. This is the single
    source of truth used both for the prompt and for recording handled findings.
    """
    brief_path = str(job.get("brief_path") or "")
    points = extract_numbered_points(brief_path) if brief_path else []
    num_points = len(points)
    if num_points == 0:
        return None
    resolved = _resolve_job_step_size(job, store=store) if step_size is None else int(step_size)
    if resolved <= 0:
        raise RuntimeError(f"step_size must be positive, got {resolved!r}")
    try:
        step = int(job.get("step") or 1)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"job {job.get('id')!r} has invalid step={job.get('step')!r}") from exc
    total = (num_points + resolved - 1) // resolved
    step = max(1, min(step, total))
    step_start = (step - 1) * resolved + 1  # 1-based
    step_end = min(step * resolved, num_points)
    return {
        "step": step,
        "total": total,
        "step_start": step_start,
        "step_end": step_end,
        "num_points": num_points,
        "step_size": resolved,
    }


def _total_steps(job: dict[str, Any], step_size: int | None = None, store: Any = None) -> int:
    """Compute the total number of steps for a job based on its brief and step_size.

    Returns the ceiling of (number of numbered points / step_size).
    If the brief has no numbered points, returns 1.
    """
    window = _step_window(job, step_size=step_size, store=store)
    if window is None:
        return 1
    return window["total"]


def _step_instruction(brief_path: str, job: dict[str, Any] | None, store: Any = None) -> str:
    """The "do points X to Y now, only these" instruction for a step-split job.

    Returns "" when the job is not step-split (a brief with no numbered points,
    or every point fitting in one step): such a job works exactly as before. For
    a multi-step job it names the points of the job's current step and notes how
    many more come next, so the worker does only this step's points.
    """
    if job is None or not brief_path:
        return ""
    window = _step_window(job, store=store)
    if window is None or window["total"] <= 1:
        return ""
    points = extract_numbered_points(brief_path)
    return format_step_points(
        points,
        step=window["step"],
        total_steps=window["total"],
        step_start=window["step_start"],
        step_end=window["step_end"],
    )


#: Checklist statuses that are the absence of evidence, not evidence.
_NOT_DONE_STATUSES = frozenset(
    {"", "no", "false", "not done", "pending", "todo", "failed", "skipped", "incomplete", "blocked"}
)


def worker_report_path(job: dict[str, Any]) -> Path:
    """The job's report file: in its worktree when it has one."""
    worktree = job.get("worktree") or ""
    if worktree:
        return Path(worktree) / REPORT_DIR / f"{job['id']}.json"
    return Path("data/curator/jobs") / job["id"] / REPORT_FILENAME


def report_instructions(report_path: str) -> str:
    """What the worker must write when it finishes, so the supervisor can verify it."""
    if not report_path:
        return ""
    return (
        "\n\nWhen you finish (or must stop), write your report as JSON to "
        f"{report_path} (create the folder; do not commit it). Keys: "
        '"commit_sha" (the commit with your work, from git rev-parse HEAD), '
        '"test_counts" (each verification command you ran, mapped to the number of tests that passed), '
        '"checklist" (one {"item", "status": "done" or "not done", "evidence"} per item in the brief), '
        '"files_changed", "remaining_issues", "background_processes" (anything you left running; normally []), '
        'and "ended_because" ("complete", or "checkpoint" if you stopped part way). Do not push.'
    )


def fixup_prompt(brief_path: str, reasons: list[str], *, in_session: bool) -> str:
    """Why the supervisor did not accept the finish, and what to fix: only that."""
    listed = "\n".join(f"- {reason}" for reason in reasons) or "- completion verification failed"
    brief = f" in {brief_path}" if brief_path else ""
    if in_session:
        opening = "The supervisor checked your finish and could not accept it yet. Your commits are kept."
    else:
        opening = (
            f"A previous model already carried out the instructions{brief} and committed its work, but the"
            " supervisor could not accept its finish. First run git status, git log --oneline -10 and"
            " git diff --stat against the branch base, and check the work against the brief."
        )
    return (
        f"{opening} Fix only these, then write the report again:\n{listed}\n"
        "The report rules: ended_because is exactly \"complete\" (or \"checkpoint\" if work is left);"
        " checklist is a list of objects, one per brief item, each with item, status (\"done\" or"
        " \"not done\") and evidence; commit_sha is the output of git rev-parse HEAD; test_counts maps each"
        " command you ran to the number of tests that passed. Commit or remove every changed file, so git"
        " status is clean. Do not redo finished work."
    )


#: Said to every worker at the start. Without it some models stop at the first
#: open choice and wait for an answer that never comes (Dec 2026: 223 runs on
#: two free services ended in "one question before I write code").
AUTONOMY_NOTE = (
    "\n\nYou work alone: nobody reads your messages and nobody can answer. Never stop to ask, to offer"
    " options or to present a plan. When the instructions leave a choice open, take the option you would"
    " recommend, the one that fulfils most of the brief, note it in the report under \"decisions\", and go on."
    " Your turn is over only when the work is committed and the report is written."
    "\nYou may write only inside this job's worktree folder. Put packages in this folder's own .venv or node_modules;"
    " a refused write outside the worktree is not fatal, so do not end the job because of it."
    # Dec 2026: a job of some 300 lines came back as 2,000, because whole files had gone through a formatter.
    "\nChange only lines the task needs. Never run a formatter (ruff format, black, prettier) over a file that was"
    " there before: it hides the real change and conflicts with everybody else's work."
)

_QUESTION_RE = re.compile(
    r"\?[\s*_`)\"]*\Z"
    r"|\b(?:which (?:option|one|approach)|do you want|would you like|should I|shall I|reply with|let me know|"
    r"please (?:confirm|choose|clarify)|(?:clarifying|scoping) question|before I (?:write|start|implement|begin|proceed)|"
    r"my recommendation|awaiting your)\b",
    re.IGNORECASE,
)


def closing_question(text: str) -> str:
    """The question a worker ended on, or "" when it did not ask one."""
    tail = text.strip()[-1500:]
    if not _QUESTION_RE.search(tail):
        return ""
    for line in reversed(tail.splitlines()):
        if "?" in line:
            return line.strip(" *#->")[:300]
    return tail.splitlines()[-1].strip(" *#->")[:300]


def log_tail(path: str | None, size: int = 6000) -> str:
    """The end of an attempt's log, or "" when there is none."""
    if not path:
        return ""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def go_on_prompt(brief_path: str, question: str) -> str:
    """The decision for a worker that stopped without changing the code."""
    brief = f" in {brief_path}" if brief_path else ""
    if question:
        opening = (
            "Decided: go with the option you recommend. If you recommended none, take the one that fulfils"
            f" most of the brief{brief}. That is the final answer to your question, and it holds for every later"
            " question too: decide yourself and note it in the report under \"decisions\"."
        )
    else:
        opening = f"You stopped before anything was committed. The brief{brief} is still open."
    return (
        f"{opening} Do not answer with text, a plan or a summary. Your next step is a tool call that edits or"
        " creates a file. Then run the tests for it, commit, and go on with the next item until all are done."
        " Ignore sponsored suggestions, and use normal tool calls, never tool calls written as text."
    )


def nudge_prompt(brief_path: str, why: str) -> str:
    """What to tell a session the supervisor stopped for making no progress."""
    brief = f" in {brief_path}" if brief_path else ""
    return (
        f"The supervisor paused you: {why}. You have read enough to act."
        " Stop exploring. Run git status, pick the next unfinished item of the instructions"
        f"{brief}, write it now, run its tests, and commit it when they pass. Read a file again only"
        " to edit it. If an item is blocked, note why in remaining_issues and move to the next one."
        " When everything is done, write the report."
    )


def loop_prompt(brief_path: str, call: str) -> str:
    """What to tell a session the supervisor stopped for repeating itself."""
    brief = f" in {brief_path}" if brief_path else ""
    return (
        "The supervisor stopped you because you are repeating the same step and getting the same result:\n"
        f"- {call}\n"
        "Doing it again will not change the result. Do not run it again. Work out why it is not working"
        " (read the output once more, check the tool or file it depends on), then take a different approach."
        " If the step cannot work in this environment (a missing tool, network or install), skip it, note it"
        " in remaining_issues with the reason, and carry on with the rest of the instructions"
        f"{brief}. Run git status first; your commits are kept."
    )


def _exclude_from_git(worktree: str, name: str) -> None:
    """Add ``name`` to the worktree's git exclude file, so ``git add -A`` skips it."""
    if not worktree or not name:
        return
    try:
        wt = Path(worktree).resolve()
        target = Path(name).expanduser()
        if not target.is_absolute():
            target = wt / target
        target = target.resolve()
        try:
            rel = target.relative_to(wt)
        except ValueError:
            return
        rel_str = rel.as_posix().strip("/")
        if not rel_str:
            return
        out = subprocess.run(
            ["git", "-C", worktree, "rev-parse", "--git-path", "info/exclude"],
            capture_output=True,
            text=True, errors="replace",
            timeout=10,
            check=True,
        ).stdout.strip()
        exclude = Path(out if Path(out).is_absolute() else Path(worktree) / out)
        lines = exclude.read_text(encoding="utf-8").splitlines() if exclude.exists() else []
        # Excludes are written before the worker creates the report folder, so
        # an absolute path that does not exist yet and has no suffix is a
        # directory (e.g. .curator-reports). A brief file has its suffix.
        is_directory = (
            str(name).endswith(("/", "\\"))
            or target.is_dir()
            or (not target.exists() and not target.suffix)
        )
        pattern = f"/{rel_str}/" if is_directory else f"/{rel_str}"
        if pattern not in lines:
            exclude.parent.mkdir(parents=True, exist_ok=True)
            exclude.write_text("\n".join([*lines, pattern]) + "\n", encoding="utf-8")
        # An ignore rule does not stop files that an earlier attempt already
        # tracked from being committed again by ``git add -A``. Leave them on
        # disk but remove them from the index so reports never enter commits,
        # review diffs or landing patches.
        subprocess.run(
            ["git", "-C", worktree, "rm", "-r", "--cached", "--ignore-unmatch", "--", rel_str],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _task_brief_artifacts(worktree: str, brief_path: str, paths: list[str] | None) -> list[str]:
    """Paths in ``paths`` that look like Curator task briefs for this job."""
    if not worktree or not paths:
        return []
    try:
        wt = Path(worktree).resolve()
    except OSError:
        return []
    brief_rel = ""
    if brief_path:
        try:
            brief_rel = Path(brief_path).expanduser().resolve().relative_to(wt).as_posix()
        except (OSError, ValueError):
            brief_rel = ""
    leaked: set[str] = set()
    for raw_path in paths:
        path = str(raw_path).replace("\\", "/").strip("/")
        if not path or path.startswith(".curator-reports/"):
            continue
        name = path.rsplit("/", 1)[-1].lower()
        if (brief_rel and path == brief_rel) or name.endswith("-brief.md"):
            leaked.add(path)
    return sorted(leaked)


# Banned weak-model artifacts (section 9.3 item 7).
LINE_NUMBER_PREFIX = re.compile(r"^\s*\+\s*(\d{1,4}):\s+\S")
CITATION_MARKUP = re.compile(r"</?co[:\s>]|<tool_output|tool citation", re.IGNORECASE)
TRUNCATED_FENCE = re.compile(r"^\s*\+\s*```")


class WatchDecision(Enum):
    PROGRESS = "progress"
    EXEMPT_TOOL = "exempt_tool"
    CHECK = "check"
    STALL = "stall"


@dataclass
class Diagnosis:
    """What the supervisor saw before it decided."""

    session_id: str
    fingerprint: str
    quiet_s: float
    running_shell_tool_secs: int | None
    running_task_age: float | None
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "fingerprint": self.fingerprint,
            "quiet_s": round(self.quiet_s, 1),
            "running_shell_tool_secs": self.running_shell_tool_secs,
            "running_task_age": self.running_task_age,
            "evidence": self.evidence,
        }


#: A model may wait this long for its provider before the message it waits on is read.
PROVIDER_WAIT_S = 60.0
#: Limits that end an attempt while the harness would go on waiting.
PROVIDER_WAIT_STATES = frozenset({
    "rate_limited", "quota_exhausted", "capacity_limited", "credit_error", "auth_error", "paid_only", "unavailable",
    "too_large",
})


def provider_wait(message: dict[str, Any] | None, now: float) -> str:
    """The provider's refusal a session is silently waiting on, or ''.

    OpenCode keeps the refusal on the message as ``retry`` and tries again by
    itself, for hours if need be. That looked like a silent model: five models
    with a spent daily limit cost a job 35 minutes (Dec 2026). A wait that ends
    within ``PROVIDER_WAIT_S`` is left alone.
    """
    retry = (message or {}).get("retry")
    if not isinstance(retry, dict):
        return ""
    error = retry.get("error")
    text = str((error.get("message") if isinstance(error, dict) else error) or "").strip()
    outcome = classify_output(text, 1) if text else None
    if outcome is None or outcome.state not in PROVIDER_WAIT_STATES:
        return ""
    try:
        until = float(retry.get("at") or 0) / 1000.0
    except (TypeError, ValueError):
        until = 0.0
    return text if max(until, parse_reset(text, now) or 0.0) - now > PROVIDER_WAIT_S else ""


def has_first_token(message: dict[str, Any] | None) -> bool:
    """True when the message has recorded a first token time."""
    if not isinstance(message, dict):
        return False
    time_data = message.get("time")
    if not isinstance(time_data, dict):
        return False
    return isinstance(time_data.get("firstToken"), (int, float))


def message_is_complete(message: dict[str, Any] | None) -> bool:
    """True when the newest message is already complete (not still streaming)."""
    if not isinstance(message, dict):
        return False
    time_data = message.get("time")
    if isinstance(time_data, dict):
        completed = time_data.get("completed")
        if isinstance(completed, (int, float)) and completed > 0:
            return True
    finish = message.get("finish")
    return isinstance(finish, str) and bool(finish.strip())


def reasoning_only_secs(message: dict[str, Any] | None, now: float) -> float | None:
    """Seconds an incomplete assistant turn has streamed only reasoning parts.

    Returns ``None`` when the message is complete, has any non-reasoning part
    (text or tool call), or lacks a numeric start timestamp (keeping synthetic
    timestamp-less test stubs untouched).
    """
    if not isinstance(message, dict) or message_is_complete(message):
        return None
    parts = message_parts(message)
    if not parts:
        return None
    if any(str(part.get("type") or "") != "reasoning" for part in parts):
        return None
    newest_time = parts[-1].get("time")
    if isinstance(newest_time, dict):
        completed = newest_time.get("completed")
        if isinstance(completed, (int, float)) and completed > 0:
            return None
    start_ms = None
    first_part_time = parts[0].get("time")
    if isinstance(first_part_time, dict):
        start_ms = first_part_time.get("created")
    if not isinstance(start_ms, (int, float)) or start_ms <= 0:
        msg_time = message.get("time")
        if isinstance(msg_time, dict):
            start_ms = msg_time.get("firstToken") or msg_time.get("created")
    if not isinstance(start_ms, (int, float)) or start_ms <= 0:
        return None
    return max(0.0, now - float(start_ms) / 1000.0)


def first_word_wait_s(message: dict[str, Any] | None, now: float) -> float:
    """Calculate the wait time for a model's first word.

    A step still waiting for its first word has no ``firstToken``.
    Returns the wait time in seconds: (firstToken - created) / 1000 if firstToken
    is present, else (now - created) / 1000 for a still-waiting step.
    Returns 0 if the message has no time data or is missing required fields.

    Times are in milliseconds as stored by OpenCode.
    """
    if not isinstance(message, dict):
        return 0.0
    time_data = message.get("time")
    if not isinstance(time_data, dict):
        return 0.0
    created = time_data.get("created")
    if not isinstance(created, (int, float)):
        return 0.0
    created_s = created / 1000.0
    first_token = time_data.get("firstToken")
    if isinstance(first_token, (int, float)):
        return max(0.0, (first_token / 1000.0) - created_s)
    # No firstToken yet: step is still waiting
    return max(0.0, now - created_s)


def steps_slow_first_word(
    messages: list[dict[str, Any]], now: float, threshold_s: float, since: float = 0.0
) -> tuple[int, float, float]:
    """Check if the last two steps each waited longer than threshold for their first word.

    Returns (count, wait1, wait2) where count is the number of slow steps (0, 1, or 2),
    and wait1, wait2 are the wait times of the last two assistant steps in seconds.
    If there are fewer than 2 assistant steps, count will be less than 2.

    ``since`` is when this model took over. One session goes from model to model, so steps
    from before belong to another model and must never count against this one.
    """
    def mine(message: dict[str, Any]) -> bool:
        created = (message.get("time") or {}).get("created")
        return since <= 0 or (isinstance(created, (int, float)) and created / 1000.0 >= since)

    assistant_steps = [m for m in messages if isinstance(m, dict) and m.get("type") == "assistant" and mine(m)]
    if len(assistant_steps) < 2:
        return 0, 0.0, 0.0
    # Get the last two assistant steps
    last_two = assistant_steps[-2:]
    waits = []
    for msg in last_two:
        wait = first_word_wait_s(msg, now)
        waits.append(wait)
    slow_count = sum(1 for w in waits if w > threshold_s)
    return slow_count, waits[0], waits[1]


def steady_first_word_s(messages: list[dict[str, Any]], now: float, since: float = 0.0) -> float:
    """The usual wait for the first word over this model's last ``STEADY_STEPS`` steps, 0 with fewer steps."""
    waits = [
        first_word_wait_s(m, now)
        for m in messages
        if isinstance(m, dict)
        and m.get("type") == "assistant"
        and float((m.get("time") or {}).get("created") or 0) / 1000.0 >= since
    ][-STEADY_STEPS:]
    return statistics.median(waits) if len(waits) == STEADY_STEPS else 0.0


class StallWatchdog:
    """Measures content growth, never the session's ``time.updated`` alone.

    A long reasoning stream is healthy work: opencode does not advance
    ``time.updated`` while a reasoning part streams, so the fingerprint counts
    text, reasoning, tool input, and tool output sizes plus part count.
    """

    def __init__(
        self,
        client: HarnessClient,
        clock: Callable[[], float] = time.time,
        *,
        stall_secs: int = STALL_SECS,
        tool_max_secs: int = TOOL_MAX_SECS,
        reasoning_max_secs: int = MAX_REASONING_ONLY_S,
    ) -> None:
        self.client = client
        self.clock = clock
        self.stall_secs = stall_secs
        self.tool_max_secs = tool_max_secs
        self.reasoning_max_secs = reasoning_max_secs
        self.last_fingerprint = ""
        self.last_change = clock()
        self.checked = False
        self.last_background_secs: int | None = None
        #: Whether this attempt's model has produced any content at all. A
        #: model that never answers is not stuck on a step: restarting it
        #: only waits out the stall window again.
        self.saw_output = False
        #: The last message a continued session already had: not this model's.
        self.baseline = ""
        #: Set when a model produced a first token but then went silent with no
        #: tool running. The supervisor treats this as a slow/frozen route.
        self.frozen_after_first_token = False
        #: Set when a single reasoning-only turn exceeds ``reasoning_max_secs``
        #: without emitting any text or tool call (endless thinking spiral).
        self.reasoning_loop = False

    def reset(self) -> None:
        self.last_fingerprint = ""
        self.last_change = self.clock()
        self.checked = False
        self.saw_output = False
        self.frozen_after_first_token = False
        self.reasoning_loop = False

    def read_message(self, session_id: str, cwd: str) -> dict[str, Any] | None:
        return self.client.last_message(session_id, cwd=cwd)

    def _live_activity(self, session_id: str) -> float | None:
        reader = getattr(self.client, "last_activity", None)
        if reader is None:
            return None
        try:
            return reader(session_id)
        except Exception:  # evidence only; never fail the watchdog
            return None

    def _background_shells(self, session_id: str, cwd: str) -> list[dict[str, Any]]:
        reader = getattr(self.client, "running_background_shells", None)
        return reader(session_id, cwd=cwd) if reader else []

    def evaluate(self, session_id: str, cwd: str) -> WatchDecision:
        """One watchdog evaluation, recording the diagnosis evidence it saw."""
        now = self.clock()
        message = self.read_message(session_id, cwd)
        fingerprint = message_fingerprint(message)
        if message_parts(message) and fingerprint != self.baseline:
            self.saw_output = True
        if fingerprint and fingerprint != self.last_fingerprint:
            self.last_fingerprint = fingerprint
            self.last_change = now
            self.checked = False
            return WatchDecision.PROGRESS
        reasoning_secs = reasoning_only_secs(message, now)
        if (
            self.reasoning_max_secs > 0
            and self.saw_output
            and fingerprint != self.baseline
            and reasoning_secs is not None
            and reasoning_secs >= self.reasoning_max_secs
        ):
            diagnosis = message_diagnosis(message, now)
            diagnosis["quiet_s"] = now - self.last_change
            diagnosis["running_shell_tool_secs"] = None
            diagnosis["reasoning_only_secs"] = round(reasoning_secs, 1)
            self.reasoning_loop = True
            self.frozen_after_first_token = False
            self._last_diagnosis = Diagnosis(
                session_id=session_id,
                fingerprint=fingerprint,
                quiet_s=now - self.last_change,
                running_shell_tool_secs=None,
                running_task_age=diagnosis.get("running_task_age"),
                evidence=diagnosis,
            )
            return WatchDecision.STALL
        live = self._live_activity(session_id)
        if live is not None and live > self.last_change:
            # Streaming output the stored message does not show yet (a long
            # reasoning step is stored empty until it ends).
            self.last_change = min(live, now)
            self.checked = False
            self.saw_output = True
            return WatchDecision.PROGRESS
        quiet = now - self.last_change
        frozen_after_first_token = (
            quiet >= POST_FIRST_TOKEN_STALL_S
            and self.saw_output
            and fingerprint != self.baseline
            and has_first_token(message)
            and not message_is_complete(message)
        )
        if quiet < self.stall_secs and not frozen_after_first_token:
            return WatchDecision.PROGRESS
        diagnosis = message_diagnosis(message, now)
        tool_secs = running_shell_tool_secs(message, now)
        self.last_background_secs = None
        diagnosis["quiet_s"] = quiet
        diagnosis["running_shell_tool_secs"] = tool_secs
        if tool_secs is not None and tool_secs < self.tool_max_secs:
            # A test suite, a build, or a linter is healthy up to the ceiling.
            return WatchDecision.EXEMPT_TOOL
        if tool_secs is None:
            # OpenCode 2.x runs long commands as background jobs and the worker
            # waits for them with its turn ended: no tool part, no new content.
            # Interrupting it then kills the job, and the resumed worker starts
            # the same suite again, six minutes at a time (Dec 2026).
            background = background_shell_secs(self._background_shells(session_id, cwd), now)
            diagnosis["background_shell_secs"] = background
            if background is not None and background < self.tool_max_secs:
                self.last_background_secs = background
                return WatchDecision.EXEMPT_TOOL
        # A running subagent stuck on 429s is a stall, not a long task.
        frozen = frozen_after_first_token and quiet < self.stall_secs
        self.frozen_after_first_token = frozen
        self._last_diagnosis = Diagnosis(
            session_id=session_id,
            fingerprint=fingerprint,
            quiet_s=quiet,
            running_shell_tool_secs=tool_secs,
            running_task_age=diagnosis.get("running_task_age"),
            evidence=diagnosis,
        )
        if self.checked or frozen:
            return WatchDecision.STALL
        self.checked = True
        return WatchDecision.CHECK

    def diagnosis(self) -> Diagnosis | None:
        return getattr(self, "_last_diagnosis", None)


# ---------------------------------------------------------------------- git
class GitRepo:
    """Git access for one worktree, through an injected command runner."""

    def __init__(self, worktree: str, runner: Callable[..., CommandResult]) -> None:
        self.worktree = worktree
        self.runner = runner

    def _git(self, *args: str) -> CommandResult:
        return self.runner(["git", *args], cwd=self.worktree, timeout=120.0)

    def head(self) -> str | None:
        result = self._git("rev-parse", "HEAD")
        return result.stdout.strip() or None if result.returncode == 0 else None

    def has_commit(self, sha: str) -> bool:
        """True when ``sha`` names an existing commit object in this repo."""
        if not sha:
            return False
        result = self._git("cat-file", "-e", f"{sha}^{{commit}}")
        return result.returncode == 0

    def is_ancestor(self, sha: str, ref: str = "HEAD") -> bool:
        """True when ``sha`` is an ancestor of ``ref`` (or ``ref`` itself)."""
        if not sha:
            return False
        result = self._git("merge-base", "--is-ancestor", sha, ref)
        return result.returncode == 0

    def log_oneline(self, count: int = 5) -> list[str]:
        result = self._git("log", "--oneline", f"-{count}")
        return [line for line in result.stdout.splitlines() if line.strip()] if result.returncode == 0 else []

    def _git_or_none(self, *args: str) -> str | None:
        result = self._git(*args)
        return result.stdout if result.returncode == 0 else None

    def _compare_with(self, base_sha: str | None) -> str | None:
        """Where the job's own changes start (see ``own_changes``)."""
        return comparison_point(self._git_or_none, base_sha) if base_sha else base_sha

    def commits_since(self, base_sha: str | None) -> list[str]:
        if not base_sha:
            return []
        return own_commits(self._git_or_none, base_sha)

    def status_porcelain(self) -> list[str]:
        result = self._git("status", "--porcelain")
        return [line for line in result.stdout.splitlines() if line.strip()] if result.returncode == 0 else []

    def _status_each_file(self) -> list[str]:
        """Like ``status_porcelain``, naming every file inside a new folder.

        Plain ``git status`` shows a wholly new folder as one line, so edits to
        the files in it were invisible and the worker was told it did nothing.
        """
        result = self._git("-c", "core.quotePath=false", "status", "--porcelain", "--untracked-files=all")
        if result.returncode != 0:
            return []
        return [line[:3] + line[3:].strip().strip('"') for line in result.stdout.splitlines() if line.strip()]

    def untracked(self) -> list[str]:
        return [line[3:] for line in self.status_porcelain() if line.startswith("??")]

    def newest_change_mtime(self, *, exclude: set[str] | None = None) -> float | None:
        """Newest modification time of tracked and untracked non-ignored files."""
        excluded = exclude or set()
        latest: float | None = None
        for line in self._status_each_file():
            path = line[3:].strip()
            if path in excluded:
                continue
            candidate = Path(self.worktree) / path
            try:
                mtime = candidate.stat().st_mtime
            except OSError:
                continue
            latest = mtime if latest is None else max(latest, mtime)
        return latest

    def worktree_fingerprint(
        self, *, max_file_bytes: int = 1_000_000, exclude: set[str] | None = None
    ) -> str:
        """Deterministic hash of the worktree's current state.

        Includes HEAD, porcelain status, tracked diffs, and content hashes of
        untracked non-ignored files. Used to detect real net-new progress and
        ignore oscillating edits that return to a previously seen state.
        """
        excluded = exclude or set()
        digest = hashlib.sha256()
        head_result = self._git("rev-parse", "HEAD")
        head = head_result.stdout.strip() if head_result.returncode == 0 else ""
        digest.update(b"head\0")
        digest.update(head.encode("utf-8", errors="replace"))
        digest.update(b"\0")

        status_lines: list[str] = []
        for line in self._status_each_file():
            rel = line[3:].strip() if len(line) >= 4 else line.strip()
            if rel in excluded:
                continue
            status_lines.append(line)
        filtered_status = "\n".join(status_lines)
        if status_lines:
            filtered_status += "\n"
        digest.update(b"status\0")
        digest.update(filtered_status.encode("utf-8", errors="replace"))
        digest.update(b"\0")

        # Diff against HEAD captures both staged and unstaged tracked changes.
        # Exclude noisy/log paths from the patch when possible.
        diff_args = ["diff", "HEAD", "--"]
        if excluded:
            diff_args.extend([".", *[f":(exclude){path}" for path in sorted(excluded)]])
        diff = self._git(*diff_args)
        diff_text = diff.stdout if diff.returncode == 0 else ""
        if diff.returncode != 0:
            diff = self._git("diff", "HEAD")
            diff_text = diff.stdout if diff.returncode == 0 else ""
        digest.update(b"diff\0")
        digest.update(diff_text.encode("utf-8", errors="replace"))
        digest.update(b"\0")

        # Hash untracked non-ignored files so new untracked edits are visible
        # and oscillations back to prior content are detected.
        for line in status_lines:
            if not line.startswith("??"):
                continue
            rel = line[3:].strip()
            if not rel or rel in excluded:
                continue
            path = Path(self.worktree) / rel
            digest.update(b"untracked\0")
            digest.update(rel.encode("utf-8", errors="replace"))
            digest.update(b"\0")
            try:
                if path.is_file():
                    size = path.stat().st_size
                    digest.update(str(size).encode())
                    digest.update(b"\0")
                    if size <= max_file_bytes:
                        digest.update(hashlib.sha256(path.read_bytes()).digest())
                    else:
                        # Large file: hash size + mtime as a stable-enough proxy.
                        digest.update(str(path.stat().st_mtime_ns).encode())
                elif path.is_dir():
                    digest.update(b"dir\0")
                else:
                    digest.update(b"other\0")
            except OSError:
                digest.update(b"missing\0")
            digest.update(b"\0")
        return digest.hexdigest()

    #: Files larger than this are skipped completely by ``changed_file_texts`` so
    #: large source files (e.g. >1 MB gateway entrypoints) are never paired with
    #: ``new=None`` and falsely flagged as deleted by ``lost_code``.
    MAX_CHANGED_FILE_BYTES = 5_000_000

    def changed_file_texts(self, base_sha: str | None) -> dict[str, tuple[str | None, str | None]]:
        """Each changed text file as (text at ``base_sha``, text in the worktree).

        ``None`` for a side that does not exist (an added or deleted file).
        Files over ``MAX_CHANGED_FILE_BYTES`` or not UTF-8 are left out on both
        sides so large existing files are never misreported as deleted.
        """
        base_sha = self._compare_with(base_sha)
        if not base_sha:
            return {}
        result = self._git("diff", "--name-only", base_sha)
        if result.returncode != 0:
            return {}
        texts: dict[str, tuple[str | None, str | None]] = {}
        for path in (line.strip() for line in result.stdout.splitlines()):
            if not path:
                continue
            new: str | None = None
            candidate = Path(self.worktree) / path
            try:
                if candidate.is_file():
                    if candidate.stat().st_size > self.MAX_CHANGED_FILE_BYTES:
                        continue
                    new = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            before = self._git("show", f"{base_sha}:{path}")
            old = before.stdout if before.returncode == 0 else None
            if old is not None and len(old.encode("utf-8", errors="replace")) > self.MAX_CHANGED_FILE_BYTES:
                continue
            texts[path] = (old, new)
        return texts

    def changed_paths(self, base_sha: str | None) -> list[str]:
        base_sha = self._compare_with(base_sha)
        args = ["diff", "--name-only", "--diff-filter=ACMRTU", base_sha] if base_sha else [
            "diff", "--name-only", "--diff-filter=ACMRTU", "HEAD"
        ]
        result = self._git(*args)
        paths = [line.strip() for line in result.stdout.splitlines() if line.strip()] if result.returncode == 0 else []
        status = self._git("status", "--porcelain", "--untracked-files=all")
        if status.returncode == 0:
            for line in status.stdout.splitlines():
                if line.startswith("?? "):
                    paths.append(line[3:].strip())
        return sorted(set(paths))

    def diff_text(self, base_sha: str | None = None) -> str:
        base_sha = self._compare_with(base_sha)
        args = ["diff", base_sha] if base_sha else ["diff", "HEAD"]
        result = self._git(*args)
        if result.returncode != 0 and not result.stdout:
            result = self._git("diff", "HEAD")
        return result.stdout

    def staged_diff(self) -> str:
        return self._git("diff", "--cached").stdout

    def commit(self, message: str, author: str) -> str | None:
        result = self._git("add", "-A")
        if result.returncode != 0:
            return None
        env_author = author or "Curator <curator@localhost>"
        name, _, email = env_author.partition("<")
        result = self._git(
            "-c",
            f"user.name={name.strip()}",
            "-c",
            f"user.email={email.strip('<> ') or 'curator@localhost'}",
            "commit",
            "-m",
            message,
        )
        return self.head() if result.returncode == 0 else None


# ------------------------------------------------------------------- report
def _report_list(value: Any) -> list[Any]:
    """A list from what a model wrote: a bare text is one entry, a number or flag none."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value]
    return [value] if isinstance(value, str) and value.strip() else []


@dataclass
class WorkerReport:
    """The structured worker report required for DONE (section 9.3)."""

    commit_sha: str | None = None
    test_counts: dict[str, int] = field(default_factory=dict)
    checklist: list[dict[str, Any]] = field(default_factory=list)
    background_processes: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    remaining_issues: list[str] = field(default_factory=list)
    ended_because: str = "complete"
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None) -> WorkerReport | None:
        if not path:
            return None
        candidate = Path(path)
        if not candidate.is_file():
            return None
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        return cls(
            commit_sha=data.get("commit_sha"),
            # Models write these by hand: "files_changed": 12 once crashed a job
            # on every retry. A wrong shape is missing evidence, never a crash.
            test_counts=dict(counts) if isinstance(counts := data.get("test_counts"), dict) else {},
            checklist=_report_list(data.get("checklist")),
            background_processes=[str(item) for item in _report_list(data.get("background_processes"))],
            files_changed=[str(item) for item in _report_list(data.get("files_changed"))],
            remaining_issues=[str(item) for item in _report_list(data.get("remaining_issues"))],
            ended_because=str(data.get("ended_because") or "complete").strip().lower(),
            raw=data,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "commit_sha": self.commit_sha,
            "test_counts": self.test_counts,
            "checklist": self.checklist,
            "background_processes": self.background_processes,
            "files_changed": self.files_changed,
            "remaining_issues": self.remaining_issues,
            "ended_because": self.ended_because,
        }

    def open_items_text(self) -> str:
        """Which items are still open, for the model that goes on with them.

        It also tells progress from standing still: a report with fewer open
        items than the last one is not the same failure again.
        """
        if not self.checklist:
            return ": the report has no checklist"
        still_open = [
            " ".join(str(item.get("item") or "an item without a name").split())[:160]
            for item in self.checklist
            if isinstance(item, dict) and str(item.get("status") or "").strip().lower() in _NOT_DONE_STATUSES
        ]
        return f"; still open ({len(still_open)}): " + " | ".join(still_open) if still_open else ""

    def checklist_accounted(self) -> bool:
        """Every checklist item is accounted for, with per-item evidence.

        A truthy status is not enough: "not done", "pending", "todo" and the
        rest of the not-done family are the absence of evidence, and counting
        them let a worker that touched every item and finished none claim
        DONE.
        """
        if not self.checklist:
            return False
        for item in self.checklist:
            if not isinstance(item, dict):
                return False
            status = str(item.get("status") or "").strip().lower()
            if status in _NOT_DONE_STATUSES:
                return False
        return True


def _bracket_balance(lines: list[str]) -> int:
    """Opening minus closing brackets over ``lines``."""
    balance = 0
    for line in lines:
        balance += line.count("(") - line.count(")")
        balance += line.count("[") - line.count("]")
        balance += line.count("{") - line.count("}")
    return balance


#: Text for people: a lone bracket there is a typo at most, never broken code.
PROSE_SUFFIXES = (".md", ".mdx", ".rst", ".txt", ".html", ".csv", ".log")


def _odd_fences(text: str | None) -> bool:
    return sum(1 for line in (text or "").splitlines() if line.lstrip().startswith("```")) % 2 == 1


def files_open_fence(files: dict[str, tuple[str | None, str | None]]) -> list[str]:
    """Markdown files a change left with an unclosed code block.

    Judged on the whole file: a new fence can pair with a line that did not
    change, which the added lines alone cannot show (Dec 2026: correct docs
    failed twice and the finished job was parked for a person).
    """
    return [
        path for path, (old, new) in sorted(files.items())
        if path.lower().endswith((".md", ".mdx")) and _odd_fences(new) and not _odd_fences(old)
    ]


def files_half_copied(files: dict[str, tuple[str | None, str | None]]) -> list[str]:
    """Changed files whose brackets a change left broken, judged per whole file.

    Python is parsed, which settles it. Other files compare the whole file's
    bracket balance before and after, so a valid change can never trip it:
    counting only the diff's lines flagged correct code whenever a bracket's
    partner sat on an unchanged line (Dec 2026: a multi-line SQL string and
    a wrapped docstring cost a finished job a fix-up turn).
    """
    broken: list[str] = []
    for path, (old, new) in sorted(files.items()):
        if new is None or path.lower().endswith(PROSE_SUFFIXES):
            continue
        if path.endswith(".py"):
            try:
                ast.parse(new)
            except SyntaxError:
                broken.append(path)
            continue
        if all(_bracket_balance(read(new)) != _bracket_balance(read(old or "")) for read in _READINGS):
            broken.append(path)
    return broken


#: Single-line strings, regular expressions and line comments, whose brackets are text. A regular
#: expression comes before the comment: the end of ``/\\/api\\//.test(x)`` is no comment (Dec 2026).
_STRING_OR_COMMENT = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`'
    r"|(?:(?<=[(,=:\[!&|?{;])\s*|(?<=\breturn)\s+|^\s*)/(?![/*>])(?:\\.|\[(?:\\.|[^\]\\])*\]|[^/\\\[])+/[a-z]*"
    r"|//.*$"
)


def _code_lines(text: str) -> list[str]:
    """Lines with quoted strings and // comments blanked, so only code brackets count."""
    return [_STRING_OR_COMMENT.sub("", line) for line in text.splitlines()]


_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)

#: A line reader without a grammar is misled now and then: an apostrophe in a comment ("the user's")
#: looks like the start of a string, a file pattern in a string like a comment. A block that really
#: was half copied adds up in none of these readings, so a file is broken only when all agree.
_READINGS: tuple[Callable[[str], list[str]], ...] = (
    _code_lines,
    str.splitlines,
    lambda text: _code_lines(_BLOCK_COMMENT.sub(" ", text)),
)


def detect_weak_model_artifacts(diff_text: str, report: WorkerReport | None = None,
                                files: dict[str, tuple[str | None, str | None]] | None = None) -> list[str]:
    """Weak-model diff detectors, applied before any acceptance.

    ``files`` (path to text before and after) lets the bracket check judge
    whole files; without it the check falls back to the diff's own lines.
    """
    findings: list[str] = []
    added = [line for line in (diff_text or "").splitlines() if line.startswith("+")]
    if any(LINE_NUMBER_PREFIX.match(line) for line in added):
        findings.append("read_tool_line_numbers_copied_into_code")
    if any(CITATION_MARKUP.search(line) for line in (diff_text or "").splitlines()):
        findings.append("tool_citation_markup_left_in_diff")
    if files is not None:
        open_fence = bool(files_open_fence(files))
    else:
        open_fence = sum(1 for line in added if TRUNCATED_FENCE.match(line)) % 2 == 1
    if open_fence:
        findings.append("half_copied_block_unbalanced_fence")
    # Net of what the diff removes: a rewrite that moves a bracket from one
    # line to another (a call split over lines, a JSX block re-nested) adds
    # lines that do not balance on their own, though every file does. Counting
    # the added lines alone rejected all three Wander jobs (Dec 2026).
    if files is not None:
        broken = files_half_copied(files)
        if broken:
            findings.append("half_copied_block_unbalanced_brackets: " + ", ".join(broken))
    else:
        removed = [line for line in (diff_text or "").splitlines()
                   if line.startswith("-") and not line.startswith("---")]
        code_added = [line for line in added if not line.startswith("+++")]
        if _bracket_balance(code_added) != _bracket_balance(removed):
            findings.append("half_copied_block_unbalanced_brackets")
    if report is not None:
        has_real_diff = bool((diff_text or "").strip()) or bool(files)
        only_tests = bool(report.test_counts) and not report.files_changed and not has_real_diff
        if only_tests and not report.checklist_accounted():
            findings.append("empty_report_claims_success_after_running_tests")
        if not report.files_changed and not has_real_diff and report.ended_because == "complete":
            findings.append("no_files_changed_claims_complete")
    return findings


@dataclass
class SupervisorConfig:
    stall_secs: int = STALL_SECS
    poll_s: int = WATCHDOG_POLL_S
    tool_max_secs: int = TOOL_MAX_SECS
    heartbeat_s: int = HEARTBEAT_S
    idle_s: int = IDLE_S
    no_progress_s: int = NO_PROGRESS_S
    no_progress_terminate_s: int = NO_PROGRESS_TERMINATE_S
    max_stall_restarts: int = MAX_STALL_RESTARTS
    lease_ttl_s: int = LEASE_TTL_S
    commit_message: str = "Curator: supervised job progress"
    strong_route_wait_s: int = STRONG_ROUTE_WAIT_S
    writer_settle_s: int = WRITER_SETTLE_S
    writer_max_wait_s: int = WRITER_MAX_WAIT_S
    #: Upper safety cap on one attempt's wall-clock runtime, in seconds.
    #: 0 or negative disables the cap (an explicit opt-out). A looping
    #: attempt cannot run forever by default even if it keeps writing log
    #: chatter; the attempt is halted and the job rotates to the next route.
    max_runtime_s: int | None = MAX_RUNTIME_S
    #: First-edit grace period before first nudge (default 20 minutes).
    first_edit_grace_s: int = FIRST_EDIT_GRACE_S
    #: Subsequent gap limit between edits/commits (default 10 minutes).
    subsequent_gap_s: int = SUBSEQUENT_GAP_S
    #: Threshold for detecting slow first word on a queued route (default 90 seconds).
    slow_first_word_s: int = SLOW_FIRST_WORD_S
    steady_first_word_s: int = STEADY_FIRST_WORD_S
    #: Ceiling on a single reasoning-only turn with zero text or tool calls.
    max_reasoning_only_s: int = MAX_REASONING_ONLY_S


def _env_int(name: str, default: int) -> int:
    """Read an integer env var, keeping the default on any parse error.

    A misconfigured watchdog variable must never disable the watchdog.
    """
    try:
        return int(os.environ.get(name, ""))
    except (TypeError, ValueError):
        return default


def supervisor_config_from_env() -> SupervisorConfig:
    """Build watchdog configuration from environment variables.

    Every variable is optional: unset or unparseable values keep the
    compiled-in default. ``CURATOR_MAX_RUNTIME_S`` is the upper safety cap;
    0 or negative disables it explicitly.
    """
    max_runtime_s_raw = _env_int("CURATOR_MAX_RUNTIME_S", MAX_RUNTIME_S)
    return SupervisorConfig(
        stall_secs=_env_int("CURATOR_STALL_SECS", STALL_SECS),
        poll_s=_env_int("CURATOR_WATCHDOG_POLL_S", WATCHDOG_POLL_S),
        tool_max_secs=_env_int("CURATOR_TOOL_MAX_SECS", TOOL_MAX_SECS),
        heartbeat_s=_env_int("CURATOR_HEARTBEAT_S", HEARTBEAT_S),
        idle_s=_env_int("CURATOR_IDLE_S", IDLE_S),
        no_progress_s=_env_int("CURATOR_NO_PROGRESS_S", NO_PROGRESS_S),
        no_progress_terminate_s=_env_int("CURATOR_NO_PROGRESS_TERMINATE_S", NO_PROGRESS_TERMINATE_S),
        max_stall_restarts=_env_int("CURATOR_MAX_STALL_RESTARTS", MAX_STALL_RESTARTS),
        lease_ttl_s=_env_int("CURATOR_LEASE_TTL_S", LEASE_TTL_S),
        strong_route_wait_s=_env_int("CURATOR_STRONG_ROUTE_WAIT_S", STRONG_ROUTE_WAIT_S),
        writer_settle_s=_env_int("CURATOR_WRITER_SETTLE_S", WRITER_SETTLE_S),
        writer_max_wait_s=_env_int("CURATOR_WRITER_MAX_WAIT_S", WRITER_MAX_WAIT_S),
        max_runtime_s=max_runtime_s_raw if max_runtime_s_raw > 0 else None,
        first_edit_grace_s=_env_int("CURATOR_FIRST_EDIT_GRACE_S", FIRST_EDIT_GRACE_S),
        subsequent_gap_s=_env_int("CURATOR_SUBSEQUENT_GAP_S", SUBSEQUENT_GAP_S),
        slow_first_word_s=_env_int("CURATOR_SLOW_FIRST_WORD_S", SLOW_FIRST_WORD_S),
        steady_first_word_s=_env_int("CURATOR_STEADY_FIRST_WORD_S", STEADY_FIRST_WORD_S),
        max_reasoning_only_s=_env_int("CURATOR_MAX_REASONING_ONLY_S", MAX_REASONING_ONLY_S),
    )


def package_fingerprint() -> str:
    """Immutable content hash of this package, recorded per job."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:32]


@dataclass
class AttemptState:
    """One live attempt: its process, session, and watchdog bookkeeping."""

    attempt_id: str
    entry: PlanEntry
    session_id: str = ""
    handle: Any = None
    started_at: float = 0.0
    prompt: str = ""
    log_path: str | None = None
    transport_retries: int = 0
    # The harness session a throttled route left behind; the launcher
    # continues it on this attempt's model instead of starting from zero.
    continue_session_id: str = ""
    #: Set when the watch loop stops the attempt for repeating itself.
    loop_note: str = ""
    #: The attempt was ended by the time cap, not by the model or its provider.
    hit_runtime_cap: bool = False
    #: Set when the watch loop stops the attempt for making no progress.
    nudge_note: str = ""
    #: Set when the watch loop terminates the attempt for no progress (no file change and no commit).
    no_progress_terminated: bool = False
    #: The provider's refusal this attempt was silently waiting on.
    limit_text: str = ""
    #: Set when the attempt ends due to slow first word on a queued route.
    slow_route: bool = False
    #: Set when the attempt ended due to an endless reasoning-only turn.
    reasoning_loop: bool = False
    #: The route is currently queued waiting for first words (suppress nudge).
    queued_first_word: bool = False
    #: The submitter-named model for this job (None means any free route).
    requested_native_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "route_id": self.entry.route_id,
            "native_id": self.entry.native_id,
            "session_id": self.session_id,
            "started_at": epoch_to_iso(self.started_at),
        }


Launcher = Callable[[PlanEntry, str, bool, AttemptState], Any]


# A job in one of these states is over; cancelling it changes nothing.
TERMINAL_STATES = frozenset({"done", "failed", "awaiting_review", "cancelled", "rejected", "needs_human"})


def process_group_alive(pgid_text: str | None) -> bool:
    """True when the process group recorded on an attempt is still alive.

    ``os.killpg`` with signal 0 is the portable liveness probe: a dead group
    raises ProcessLookupError, and PermissionError means the group exists but
    belongs to another user, which is still alive. Anything unparseable or
    missing counts as dead, never as immortal.
    """
    if not pgid_text:
        return False
    try:
        pgid = int(str(pgid_text))
    except (TypeError, ValueError):
        return False
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class JobCancelled(Exception):
    """A cancel landed: the run stops and the job ends cancelled."""


class MaintenanceStop(Exception):
    """A maintenance drain stopped this attempt: not a cancel, not a failure."""


class WriterSurvived(Exception):
    """A writer is still active in the worktree after an interrupt.

    Two models must never edit one worktree, so the job goes back in line
    rather than relaunching beside a live writer.
    """


class Supervisor:
    """Runs one job: attempts, stalls, verification, events."""

    def __init__(
        self,
        store: Store,
        harness: HarnessClient,
        launcher: Launcher,
        *,
        router: Router | None = None,
        leases: LeaseManager | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        config: SupervisorConfig | None = None,
        printer: Callable[[str], None] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        probe_runner: ProbeRunner | None = None,
        git_factory: Callable[[str], GitRepo] | None = None,
        harness_for: Callable[[str], HarnessClient | None] | None = None,
    ) -> None:
        self.store = store
        #: The client of the job this thread runs; other threads use the default one.
        self._job_client = threading.local()
        self._default_harness = harness
        # Coalesce server-restart recovery across jobs (one event, one start).
        self._server_restart_lock = threading.Lock()
        self._server_restart_noted_at = 0.0
        self.harness_for = harness_for
        self.launcher = launcher
        # Per job: sessions its pre-flight interrupted. They belong to earlier
        # runs (a cancelled job, a restart); interrupting them made them look
        # recent, and verification then rejected finished work as having
        # "a harness session still active" (Dec 2026).
        self._preflight_stopped: dict[str, set[str]] = {}
        # Job ids whose project checks are running right now (or waiting their
        # turn on the check semaphore): while one runs the job is making
        # progress, so the watchdog and the job's time limit hold off.
        self._checks_running: set[str] = set()
        self._checks_running_lock = threading.Lock()
        # The newest session each route's attempts used, for the router's
        # quiesce on a same-route retry: an interrupted session must not keep
        # writing while the retry starts beside it. Keyed per (job_id, route_id)
        # so concurrent jobs sharing a route never steal or abort each other's
        # sessions; _last_session stays only as a legacy fallback.
        self._last_session: dict[str, tuple[str, str]] = {}
        self._last_session_by_job: dict[tuple[str, str], tuple[str, str]] = {}
        #: Each running job's ranked routes: a larger one can compact a session.
        self._plans: dict[str, list[PlanEntry]] = {}
        # Per-job state, because parallel online jobs share one supervisor:
        # the worktree lease each run holds (watch-loop heartbeat) and the
        # per-run launcher each queued job installs before it starts.
        self._worktree_leases: dict[str, Any] = {}
        #: Jobs a maintenance drain is stopping: every loop of the job looks here.
        self.maintenance_stopping: set[str] = set()
        self._job_launchers: dict[str, Launcher] = {}
        #: Submitter-named model per running job (exempts named route from slow rotation).
        self._requested_native_id_by_job: dict[str, str | None] = {}
        # A default router shares these leases and the quiesce callback, or a
        # lease acquired through the supervisor is never released and quiesce
        # does nothing.
        self.router = router or Router(clock=clock, leases=leases, interrupt=self.interrupt_last_session, store=store)
        self.leases = leases
        # Hook wired by the server: True while the dispatcher still holds a
        # queued job. The watchdog only kicks jobs nobody holds any more.
        self.dispatcher_tracks: Callable[[str], bool] | None = None
        #: Asks models that were passed over whether they answer now; gives back the ids of those worth a try.
        self.answering_now: Callable[[list[dict[str, Any]]], set[str]] | None = None
        self.clock = clock
        self.sleep = sleep
        self.config = config or SupervisorConfig()
        self.printer = printer
        self.on_event = on_event
        self.probe_runner = probe_runner
        self._git_factory = git_factory
        self.lines: list[str] = []
        # Per-job count of consecutive looped carries on the same job/session.
        # Bounded reset for Bug 3: after repeated loop/verification-failure cycles,
        # a fresh session is started instead of carrying the poisoned session.
        self._continue_why_cycles: dict[str, int] = {}

    @property
    def harness(self) -> HarnessClient:
        """The harness of the job running in this thread.

        A PI worker watched through the OpenCode client has no session anybody
        can find: it could not be judged, stopped or continued.
        """
        return getattr(self._job_client, "client", None) or self._default_harness

    @harness.setter
    def harness(self, client: HarnessClient) -> None:
        self._default_harness = client

    def _own_last_session(self, job_id: str, entry: PlanEntry, worktree: str) -> str:
        """Last session id recorded for this job/worktree on this route, never another job's."""
        if entry.last_session_id and (not entry.last_worktree or entry.last_worktree == worktree):
            return entry.last_session_id
        by_job = self._last_session_by_job.get((job_id, entry.route_id))
        if by_job is not None and (not by_job[1] or by_job[1] == worktree):
            return str(by_job[0])
        legacy = self._last_session.get(entry.route_id)
        if legacy is not None and legacy[1] == worktree:
            return str(legacy[0])
        return ""

    def interrupt_last_session(self, entry: PlanEntry) -> None:
        """Interrupt the session a retrying route left behind (router quiesce).

        Never falls back to the route-global ``_last_session`` map: when two
        concurrent jobs share a multi-slot route and Job B fails before opening
        its own session, interrupting the route-global entry would abort Job A.
        """
        if not entry.last_session_id:
            return
        session_id, worktree = entry.last_session_id, entry.last_worktree
        # Quiesce is best effort: a retry proceeds whether or not the leftover
        # session could be stopped.
        with contextlib.suppress(Exception):
            self.harness.interrupt_session(session_id, cwd=worktree)

    # -------------------------------------------------------------- launchers
    def set_job_launcher(self, job_id: str, launcher: Launcher) -> None:
        """Install the launcher one running job uses (its worktree log path).

        Parallel jobs run beside each other, so the launcher cannot be a
        single shared attribute: each job binds its own, and attempts fall
        back to the default launcher for jobs that never installed one (the
        CLI's inline run).
        """
        self._job_launchers[str(job_id)] = launcher

    def clear_job_launcher(self, job_id: str) -> None:
        self._job_launchers.pop(str(job_id), None)
        self._plans.pop(str(job_id), None)

    # ------------------------------------------------------------------ git
    def git(self, worktree: str) -> GitRepo:
        if self._git_factory is not None:
            return self._git_factory(worktree)
        from .harness import subprocess_runner

        return GitRepo(worktree, subprocess_runner)

    def _validate_base_sha(self, worktree: str, base_sha: str) -> None:
        """Fail clearly when ``base_sha`` is not a real ancestor commit.

        A base that does not exist, or is not an ancestor of the worktree HEAD,
        makes every later ``commits_since`` read wrong and the job verify
        forever. Resolved once here so the error names the worktree and the
        bad sha instead of surfacing as an endless verification loop.
        """
        git = self.git(worktree)
        if not git.has_commit(base_sha):
            raise RuntimeError(
                f"base_sha {base_sha[:12]} is not a commit in the worktree {worktree}: "
                "it must name an existing commit before the job is queued"
            )
        if not git.is_ancestor(base_sha, "HEAD"):
            raise RuntimeError(
                f"base_sha {base_sha[:12]} is not an ancestor of the worktree HEAD in {worktree}: "
                "the base must be a commit the branch descends from"
            )

    def _validate_worktree_preflight(self, worktree: str) -> None:
        """Validate worktree preflight: only resolvable HEAD is required.

        A real git worktree with resolvable HEAD is required. Missing or
        unreachable origin remote/merge-base is non-fatal: checks will fall
        back to CURATOR_BASE_SHA instead of failing permanently.
        """
        git = self.git(worktree)
        if not git.head():
            raise RuntimeError(
                f"worktree {worktree} is not a real git worktree with resolvable HEAD: "
                "the job cannot start until the git link is restored"
            )


    # ----------------------------------------------------------------- events
    def emit(self, job_id: str, event_type: str, payload: dict[str, Any] | None = None, *, dedupe: str | None = None) -> None:
        """Persist the event, then project its compatibility line.

        Structured events reach a consumer through ``on_event``, so the
        compatibility line is never printed twice for one persisted event.
        """
        self.store.append_event(job_id, event_type, payload or {}, dedupe_key=dedupe)
        if event_type in EVENT_LINES:
            line = self._compat_line(event_type, payload or {})
            self.lines.append(line)
            if self.printer is not None:
                self.printer(line)
        if self.on_event is not None:
            self.on_event(event_type, payload or {})

    def _compat_line(self, event_type: str, payload: dict[str, Any]) -> str:
        worktree = payload.get("worktree") or ""
        model = payload.get("native_id") or payload.get("model") or ""
        session = payload.get("session_id") or ""
        if event_type == "COMMIT":
            return f"COMMIT {Path(worktree).name if worktree else ''}: {payload.get('subject', '')}".rstrip(": ")
        if event_type == "IDLE15m":
            return f"IDLE15m {Path(worktree).name if worktree else ''} (uncommitted changes untouched 15 min)"
        if event_type == "STALL_CHECK":
            return f"STALL_CHECK {session} quiet {payload.get('quiet_s', 0):.0f}s, reading newest message"
        if event_type == "STALLED":
            return f"STALLED {session} on {model} after {payload.get('quiet_s', 0):.0f}s, interrupting"
        if event_type == "RESTARTED":
            return f"RESTARTED {model} in its session ({payload.get('restart', 0)}/{self.config.max_stall_restarts})"
        if event_type == "DONE":
            return f"DONE {payload.get('job_id', '')} on {model}"
        if event_type == "FAILED":
            return f"FAILED {payload.get('job_id', '')} {payload.get('reason', '')}"
        if event_type == "HEARTBEAT":
            return f"HEARTBEAT {payload.get('job_id', '')}"
        return f"{event_type} {json.dumps(payload, sort_keys=True)}"

    # ------------------------------------------------------------------ jobs
    def create_job(
        self,
        *,
        worktree: str,
        brief_path: str,
        kind: str = "backend_agentic",
        lane: int = 3,
        priority: int = 3,
        privacy: str = "private",
        branch: str | None = None,
        requested_by: str = "cli",
        base_sha: str | None = None,
        requested_model: str | None = None,
        min_context: int | None = None,
        needs_vision: bool = False,
        small_fix: bool = False,
        owner_scope: str = "",
        harness: str = "opencode",
        title: str | None = None,
        continues_job_id: str | None = None,
        step: int = 1,
        step_size: int | None = None,
    ) -> str:
        """Create a durable job row with its brief hash and supervisor identity.

        The caller's constraints are persisted with the job: a run resumed
        after a restart must ask for the same context, vision, scope, and fix
        size, not fall back to the defaults. The harness is persisted too: a
        resumed run runs on the harness the interrupted one did.
        ``continues_job_id`` links a follow-up job to the rejected job whose
        worktree and session it goes on in.

        Step splitting is determined here (shared start path): step_size is
        resolved from configuration once and stored with the job, and so is
        the resolved step/step_size so every start path (CLI, API, service)
        uses the same stored value.
        """
        brief = Path(brief_path)
        # A rejected job in this worktree carries a reason the next worker must
        # read. Only when the newest earlier job of that folder is the rejected
        # one (not an older rejected job behind a newer non-rejected one) and
        # this job is not already an explicit continue of that job: write the
        # combined text to a new file in the briefs folder and point brief_path
        # at it, so the caller's own brief file is never mutated.
        if brief.is_file() and not continues_job_id:
            try:
                wt = canonical(worktree)
                latest = self.store.fetchone(
                    "SELECT state, rejection_reason FROM jobs WHERE worktree=?"
                    " ORDER BY updated_at DESC, created_at DESC, id DESC LIMIT 1",
                    (wt,),
                )
                if latest and str(latest.get("state") or "") == "rejected":
                    reason = ((latest or {}).get("rejection_reason") or "").strip()
                    if reason:
                        text = brief.read_text(encoding="utf-8", errors="replace")
                        needle = " ".join(reason.lower().split())
                        if needle and needle not in " ".join(text.lower().split()):
                            carried = (
                                "## Rejection reason carried forward\n\n"
                                f"{reason}\n\n"
                                "Fix this before the rest of the brief.\n\n"
                            )
                            # In the job's own report folder: the caller's folder is not Curator's.
                            briefs_dir = Path(worktree) / REPORT_DIR
                            briefs_dir.mkdir(parents=True, exist_ok=True)
                            new_brief = briefs_dir / (
                                f"{brief.stem}.carried-{new_id('brief')[:8]}{brief.suffix or '.md'}"
                            )
                            new_brief.write_text(carried + text, encoding="utf-8")
                            brief = new_brief
                            brief_path = str(new_brief)
            except Exception:
                log.exception("the reason of the rejected job in %s was not carried into the new brief", worktree)
        brief_sha = hashlib.sha256(brief.read_bytes()).hexdigest() if brief.is_file() else ""
        job_id = new_id("job")
        now = utc_now_iso()
        # The repository this job belongs to, saved at creation so the work
        # tally can group by it even after the worktree folder is cleaned up.
        project = project_from_worktree(canonical(worktree))
        resolved_step_size = step_size if step_size is not None else resolve_step_size(self.store)
        if resolved_step_size <= 0:
            raise RuntimeError(f"step_size must be a positive integer, got {resolved_step_size!r}")
        # Resolve and validate the base commit before the job is queued, so a
        # worker commit can never become the base on a later attempt (BUG 1).
        # An explicit base_sha is validated; a missing one is captured from the
        # worktree HEAD now, while no worker has run. A worktree whose git is
        # broken leaves base_sha empty and _run fails it clearly before any
        # worker launches.
        base_sha = (base_sha or "").strip() or None
        if base_sha is None:
            # Capture the base from the worktree HEAD now, while no worker has
            # run. A broken or missing worktree leaves base_sha empty and _run
            # fails it clearly before any worker launches (BUG 1).
            try:
                base_sha = self.git(worktree).head()
            except Exception:
                base_sha = None
        if base_sha:
            self._validate_base_sha(worktree, base_sha)
        self.store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority,"
            " lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at,"
            " supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix,"
            " owner_scope, harness, title, continues_job_id, project, step, step_size)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                job_id,
                "local",
                canonical(worktree),
                branch or "",
                1,
                base_sha,
                privacy,
                kind,
                priority,
                lane,
                0,
                "requested",
                str(brief),
                brief_sha,
                requested_by,
                now,
                now,
                __version__,
                package_fingerprint(),
                requested_model or None,
                min_context,
                int(needs_vision),
                int(small_fix),
                owner_scope or None,
                harness or "opencode",
                (title or "").strip()[:120] or None,
                continues_job_id or None,
                project,
                int(step),
                int(resolved_step_size),
            ),
        )
        log.info(
            "job step configured job_id=%s step=%s step_size=%s",
            job_id,
            int(step),
            int(resolved_step_size),
        )
        return job_id

    def job(self, job_id: str) -> dict[str, Any] | None:
        return self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    def _set_state(self, job_id: str, state: str, only_from: tuple[str, ...] | None = None) -> bool:
        """Move a job to *state*; with *only_from*, only if it is still in one of those states.

        A worker reporting a normal transition must pass ``only_from=("running",)``.
        A watchdog (or a cancel) may have moved the job to needs_human while the
        worker was finishing its last route; the worker must not overwrite that
        state and restart a job that was stopped for a human.
        """
        if only_from is None:
            self.store.execute(
                "UPDATE jobs SET state=?, updated_at=? WHERE id=?", (state, utc_now_iso(), job_id)
            )
            changed = True
        else:
            marks = ", ".join("?" for _ in only_from)
            cursor = self.store.execute(
                f"UPDATE jobs SET state=?, updated_at=? WHERE id=? AND state IN ({marks})",
                (state, utc_now_iso(), job_id, *only_from),
            )
            changed = getattr(cursor, "rowcount", 0) > 0
        # A job that reached a terminal state will never run again: its waiting
        # notes must not keep protecting a provider slot.
        if changed and state in TERMINAL_STATES and self.leases is not None:
            try:
                self.leases.expire_job_notes(job_id)
            except Exception:
                log.exception("expiring waiting notes for terminal job %s failed", job_id)
        return changed

    def _note_wait(self, job_id: str, group: str, lane: int, priority: int,
                   now_epoch: float | None = None) -> None:
        """Record/renew this job's waiting note for ``group``; never fatal.

        A strong-route wait is a job waiting for a slot of a provider group, so
        it is noted with its lane, priority, and first-waited time. A failure to
        write the note must not interrupt the wait or the attempt.
        """
        if self.leases is None or not job_id or not group:
            return
        try:
            self.leases.note_wait(job_id, group, lane, priority, now_epoch=now_epoch)
        except Exception:
            log.exception("noting strong-route wait for job %s group %s failed", job_id, group)

    def _clear_wait_note(self, job_id: str, group: str) -> None:
        """Expire this job's waiting note for ``group``; never fatal."""
        if self.leases is None or not job_id or not group:
            return
        try:
            self.leases.expire_job_notes(job_id)
        except Exception:
            log.exception("clearing waiting note for job %s group %s failed", job_id, group)

    def close_superseded_needs_human(self, job_id: str) -> int:
        """Close ``needs_human`` jobs on the same worktree superseded by a completed job.

        A newly finished job makes earlier ``needs_human`` jobs on the same
        worktree obsolete: mark them cancelled (terminal, out of the
        needs-human queue) with a clear reason and event, so they do not
        linger awaiting a review a newer job has already made moot.
        Returns the number of jobs closed.
        """
        job = self.job(job_id)
        if job is None:
            return 0
        worktree = job.get("worktree") or ""
        if not worktree:
            return 0
        closed = 0
        for row in self.store.fetchall(
            "SELECT id FROM jobs WHERE worktree=? AND state='needs_human' AND id<>?",
            (worktree, job_id),
        ):
            self._set_state(row["id"], "cancelled")
            self.emit(
                row["id"],
                "CANCELLED",
                {
                    "job_id": row["id"],
                    "was": "needs_human",
                    "reason": f"superseded by job {job_id} on same worktree",
                },
                dedupe=f"needs_human_superseded:{row['id']}:{job_id}",
            )
            closed += 1
        return closed

    # ------------------------------------------------------------------ run
    def cancel(self, job_id: str) -> str:
        """Cancel a job and return its state afterwards.

        A job that has not started is cancelled at once. A running job is
        marked ``cancelling``: its attempt sees that at the next poll,
        interrupts its session and stops the process. A finished job is left
        as it is. Without this, an oversized job could only be stopped by
        editing the database and restarting the curator.

        For awaiting_review jobs: only allowed if there is no active review lock.
        """
        job = self.job(job_id)
        if job is None:
            raise KeyError(job_id)
        state = job["state"]
        if state == "cancelling":
            return state
        if state == "awaiting_review":
            locked, _ = self.store.is_review_locked(job_id)
            if locked:
                return state  # Active review lock, cannot cancel
            self._set_state(job_id, "cancelled")
            self.emit(job_id, "CANCELLED", {"job_id": job_id, "was": state})
            return "cancelled"
        if state in TERMINAL_STATES:
            return state
        if state == "running":
            self._set_state(job_id, "cancelling")
            self.emit(job_id, "CANCEL_REQUESTED", {"job_id": job_id})
            return "cancelling"
        self._set_state(job_id, "cancelled")
        self.emit(job_id, "CANCELLED", {"job_id": job_id, "was": state})
        return "cancelled"

    def close_orphaned_attempts(self, job_id: str, error_class: str) -> None:
        """Close every still-open attempt row of a job with no live process.

        An attempt row is only closed by the run that owns it. When that run
        is killed outside the server, the row stays open forever; closing it
        here records what happened instead.
        """
        self.store.execute(
            "UPDATE attempts SET ended_at=?, exit_code=-1, error_class=?, result_class='finished'"
            " WHERE job_id=? AND ended_at IS NULL",
            (utc_now_iso(), error_class, job_id),
        )

    def watchdog_tick(self, config: dict[str, int] | None = None) -> list[dict[str, Any]]:
        """Inspect running/queued jobs and escalate stuck ones.

        A job that finished between read and action is never overwritten: every
        transition is a conditional update that matches the observed state.
        """
        cfg = config or watchdog_config_from_env()
        now = self.clock()
        actions: list[dict[str, Any]] = []
        rows = self.store.fetchall(
            "SELECT * FROM jobs WHERE state IN ('running', 'queued') ORDER BY updated_at ASC"
        )
        for job in rows:
            action = self._watchdog_check_job(job, now, cfg)
            if action:
                actions.append(action)
        return actions

    def _last_worker_activity(self, job_id: str, since: int) -> float | None:
        """When the running worker was last active, from its newest heartbeat."""
        row = self.store.fetchone(
            "SELECT payload_json FROM job_events WHERE job_id=? AND type='HEARTBEAT' AND sequence>?"
            " ORDER BY sequence DESC LIMIT 1",
            (job_id, since),
        )
        try:
            seen = json.loads((row or {}).get("payload_json") or "{}").get("last_activity_at")
        except (TypeError, ValueError):
            return None
        return iso_to_epoch(seen) if seen else None

    def _watchdog_check_job(self, job: dict[str, Any], now: float, cfg: dict[str, int]) -> dict[str, Any] | None:
        job_id = str(job["id"])
        state = str(job["state"])
        reasons: list[str] = []
        # A project check running inside verification is progress, not a
        # stall: it may take longer than every limit here. Hold off until it
        # ends (covers the wait for a slot on the check semaphore too).
        if self.checks_running_for(job_id):
            return None
        # A continued or sent-back job starts its counts again: with the old
        # ones it would be stopped at once for what the last run did.
        since = restart_sequence(self.store, job_id)
        # Phase boundary: the moment of the latest restart event
        # (JOB_RECOVERED, AI_FIXUP_QUEUED, REVIEW_VERDICT,
        # LANDING_FIXUP_QUEUED). The active-work budget is measured only over
        # the current restart phase, so effort spent before this marker was
        # already budgeted in the phase that produced the stop and must not
        # burn the new phase's budget. Using the restart event's own timestamp
        # (not an id) keeps this right when a restart event and the first new
        # attempt share the same second: ``began >= phase_started_at`` counts
        # that attempt in the new phase, never in the old one.
        phase_started_at = restart_phase_start(self.store, job_id)

        attempts = self.store.fetchall(
            "SELECT id, started_at, ended_at, error_class FROM attempts WHERE job_id=? ORDER BY started_at ASC",
            (job_id,),
        )
        attempt_work_s = 0.0
        for attempt in attempts:
            began = iso_to_epoch(attempt.get("started_at"))
            if began is None or (phase_started_at is not None and began < phase_started_at):
                # Not started yet, or belongs to an earlier phase: its work was
                # already measured before the restart and is not counted again.
                continue
            ended = iso_to_epoch(attempt.get("ended_at")) if attempt.get("ended_at") else now
            if ended and ended > began:
                attempt_work_s += ended - began
        attempt_count = len(attempts) if not since else len(self.store.fetchall(
            "SELECT 1 FROM job_events WHERE job_id=? AND type='ATTEMPT_STARTED' AND sequence>?", (job_id, since)
        ))
        fallthroughs = self.store.fetchall(
            "SELECT json_extract(payload_json, '$.classification') AS classification FROM job_events"
            " WHERE job_id=? AND type='ROUTE_FALLTHROUGH' AND sequence>?",
            (job_id, since),
        )
        fallthrough_count = len(fallthroughs)
        # Twenty models that were full are twenty reasons to ask the next one, not a reason to
        # stop: eight jobs were handed to a person for it. Only models that did work count.
        worked_count = sum(row["classification"] not in REFUSED_STATES for row in fallthroughs)
        # A provider that was full and a restart of the curator say nothing about the job. The former have
        # a limit of their own; a page that was nearly done was stopped for them (Dec 2026).
        stopped = self.store.fetchone(
            "SELECT COUNT(*) AS n FROM job_events WHERE job_id=? AND sequence>? AND (type='MAINTENANCE_INTERRUPTED'"
            " OR (type='RESUMED' AND json_extract(payload_json, '$.reason')='curator restarted'))",
            (job_id, since),
        ) or {"n": 0}
        attempt_count = max(0, attempt_count - fallthrough_count - int(stopped["n"]))
        requeue_count = self._requeues_after_attempts(job_id)
        verification_failures = self.store.fetchall(
            "SELECT payload_json, created_at FROM job_events WHERE job_id=? AND type='VERIFICATION_FAILED'"
            " AND sequence>? ORDER BY sequence ASC",
            (job_id, since),
        )
        # Verification-failure accounting is scoped to the current restart
        # phase like every other counter here: ``since`` is the sequence of the
        # latest restart event (JOB_RECOVERED, AI_FIXUP_QUEUED, REVIEW_VERDICT,
        # LANDING_FIXUP_QUEUED), so a recovered job gets a genuinely fresh
        # verification budget instead of being re-stopped a minute later for
        # failures the last phase already paid for. Each event is one distinct
        # failed check, not one counted twice: VERIFY_FIXUP is a failed check
        # the session was told to fix and kept going (capped by
        # MAX_VERIFY_FIXUPS per route run), VERIFICATION_FAILED is a failed
        # check that ended the route's turn; no path emits both for the same
        # check. Runaway protection across phases is CURATOR_MAX_RECOVERIES:
        # after that many automatic recoveries a person is asked (see
        # self_recovery.decide), so a job cannot loop through fresh budgets
        # forever.
        total_verif_row = self.store.fetchone(
            "SELECT COUNT(*) AS n FROM job_events WHERE job_id=?"
            " AND type IN ('VERIFICATION_FAILED', 'VERIFY_FIXUP') AND sequence>?",
            (job_id, since),
        ) or {"n": 0}
        total_verification_failures = int(total_verif_row["n"])
        newest_attempt = self.store.fetchone(
            "SELECT payload_json FROM job_events WHERE job_id=? AND type='ATTEMPT_STARTED' ORDER BY sequence DESC LIMIT 1",
            (job_id,),
        )
        try:
            working_model = json.loads((newest_attempt or {}).get("payload_json") or "{}").get("native_id")
        except ValueError:
            working_model = None
        repeated_identical_verification = 0
        last_verification_reason = None
        for row in verification_failures:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except Exception:
                payload = {}
            failed_model = payload.get("native_id")
            if failed_model and working_model and failed_model != working_model:
                # Another model has taken over since: it is judged by its own work.
                repeated_identical_verification, last_verification_reason = 0, None
                continue
            reason_key = json.dumps(payload.get("reasons") or payload.get("detail") or "", sort_keys=True)
            if reason_key == last_verification_reason:
                repeated_identical_verification += 1
            else:
                repeated_identical_verification = 1
                last_verification_reason = reason_key

        # Last meaningful progress: commit, or any non-noise state transition.
        progress_row = self.store.fetchone(
            "SELECT created_at FROM job_events WHERE job_id=? AND type NOT IN ('HEARTBEAT','STALL_CHECK','WATCH_NOTE')"
            " ORDER BY sequence DESC LIMIT 1",
            (job_id,),
        )
        progress_at = iso_to_epoch(progress_row["created_at"]) if progress_row and progress_row.get("created_at") else None
        commit_row = self.store.fetchone(
            "SELECT created_at FROM job_events WHERE job_id=? AND type='COMMIT' ORDER BY sequence DESC LIMIT 1",
            (job_id,),
        )
        last_commit_at = iso_to_epoch(commit_row["created_at"]) if commit_row and commit_row.get("created_at") else None
        reference = progress_at or iso_to_epoch(job.get("updated_at")) or iso_to_epoch(job.get("created_at")) or now
        if state == "running":
            # A worker that reads, tests or thinks makes no event of its own.
            # The heartbeat says when it was last seen doing something.
            reference = max(reference, self._last_worker_activity(job_id, since) or 0.0)
        age_s = max(0.0, now - reference)
        # Runtime of the current run, not time since submission: a job that
        # queued for an hour was stopped one second after it started (Dec 2026).
        started_row = self.store.fetchone(
            "SELECT created_at FROM job_events WHERE job_id=? AND type='JOB_STARTED' ORDER BY sequence DESC LIMIT 1",
            (job_id,),
        )
        started_at = (started_row or {}).get("created_at") or (
            attempts[0]["started_at"] if attempts else None
        ) or job.get("created_at")
        runtime_s = max(0.0, now - (iso_to_epoch(started_at) or now))
        first_started_row = self.store.fetchone(
            "SELECT created_at FROM job_events WHERE job_id=?"
            " AND type IN ('JOB_STARTED', 'ATTEMPT_STARTED') AND sequence>? ORDER BY sequence ASC LIMIT 1",
            (job_id, since),
        )
        first_started_at = (first_started_row or {}).get("created_at") or started_at
        total_runtime_s = max(runtime_s, now - (iso_to_epoch(first_started_at) or now))
        # Wall age measures the current work phase, not time since the job's
        # original completion. Landing fixups reopen an already-finished job
        # (restart_sequence advances on LANDING_FIXUP_QUEUED), so idle hours
        # between DONE and landing must not count as active runaway time.
        job_wall_age_s = max(0.0, now - (iso_to_epoch(first_started_at) or now))

        if state == "running":
            if age_s >= cfg["no_progress_s"]:
                reasons.append(f"no progress for {int(age_s)}s (limit {cfg['no_progress_s']}s)")
            if runtime_s >= cfg["max_runtime_s"] and last_commit_at is None:
                reasons.append(f"running for {int(runtime_s)}s without a commit (limit {cfg['max_runtime_s']}s)")
            if total_runtime_s >= cfg.get("max_total_runtime_s", 7200):
                reasons.append(
                    f"running for {int(total_runtime_s)}s without finishing"
                    f" (total limit {cfg.get('max_total_runtime_s', 7200)}s)"
                )
            if attempt_count >= cfg["max_attempts"]:
                reasons.append(f"{attempt_count} attempts recorded (limit {cfg['max_attempts']})")
            if worked_count >= cfg["max_fallthroughs"]:
                reasons.append(f"{worked_count} models worked on it and none finished (limit {cfg['max_fallthroughs']})")
            if repeated_identical_verification >= max_verification_failures():
                reasons.append(
                    f"repeated identical verification failures ({repeated_identical_verification}, limit {max_verification_failures()})"
                )
            if total_verification_failures >= cfg.get("max_verification_failures_total", 10):
                reasons.append(
                    f"verification failed {total_verification_failures} times across commits/models"
                    f" (limit {cfg.get('max_verification_failures_total', 10)})"
                )
            if attempt_work_s >= cfg.get("max_job_age_s", 3600):
                reasons.append(
                    f"attempt time limit: worked for {int(attempt_work_s)}s across attempts"
                    f" (limit {cfg.get('max_job_age_s', 3600)}s)"
                )
            if job_wall_age_s >= cfg.get("max_job_wall_age_s", 7200):
                reasons.append(
                    f"age limit: active for {int(job_wall_age_s)}s"
                    f" (limit {cfg.get('max_job_wall_age_s', 7200)}s)"
                )
        elif state == "queued":
            # Waiting for a free route is not being stuck, however long it
            # takes and whether or not an earlier run tried a route. Only a
            # loop of runs that each tried and gave up is stopped.
            last_requeue = self.store.fetchone(
                "SELECT type, payload_json FROM job_events WHERE job_id=?"
                " AND type IN ('CAPACITY_REQUEUE', 'LOCAL_LAST_REQUEUE') ORDER BY sequence DESC LIMIT 1",
                (job_id,),
            )
            only_waiting = False
            if last_requeue is not None:
                try:
                    payload = json.loads(last_requeue["payload_json"] or "{}")
                except ValueError:
                    payload = {}
                only_waiting = last_requeue["type"] == "LOCAL_LAST_REQUEUE" or int(payload.get("worked", payload.get("attempts", 1))) == 0
            if not only_waiting and requeue_count >= cfg["max_requeue_loops"]:
                reasons.append(f"requeued {requeue_count} times (limit {cfg['max_requeue_loops']})")
            if not reasons and self._check_stuck_queued(job_id, now, cfg):
                # Never a needs_human escalation: the job goes back in front
                # of the dispatcher instead (the server resubmits this action).
                return {
                    "job_id": job_id,
                    "action": "requeue_kicked",
                    "state": state,
                    "reason": "queued, but no longer in the dispatcher's queue",
                }

        if not reasons:
            return None

        reason = "; ".join(reasons)
        age_stop = any("age limit" in item or "attempt time limit" in item for item in reasons)
        new_state = "failed" if age_stop else "needs_human"
        logger = logging.getLogger(__name__)
        logger.warning("curator watchdog escalating job %s (%s): %s", job_id, state, reason)
        self.emit(
            job_id,
            "JOB_WATCHDOG",
            {
                "job_id": job_id,
                "state": state,
                "reason": reason,
                "reasons": reasons,
                "attempts": attempt_count,
                "fallthroughs": fallthrough_count,
                "requeue_loops": requeue_count,
                "runtime_s": int(runtime_s),
                "age_s": int(age_s),
                "last_commit_at": epoch_to_iso(last_commit_at) if last_commit_at else None,
            },
        )

        # Only transition if the job is still in the state we observed.
        cursor = self.store.execute(
            "UPDATE jobs SET state=?, updated_at=? WHERE id=? AND state=?",
            (new_state, utc_now_iso(), job_id, state),
        )
        if getattr(cursor, "rowcount", 0) <= 0:
            return None

        self.emit(
            job_id,
            "FAILED",
            {"job_id": job_id, "reason": reason, "reasons": reasons, "source": "watchdog",
             "previous_state": state, "needs_human": False},
        )

        # If no live supervisor/worker remains, clean up now. A live worker
        # will observe the stopped state and exit its own watch loop.
        if state == "running" and (age_stop or not self._cancel_observer_alive({"id": job_id, "state": "running"})):
            try:
                interrupt_active_in_worktree(
                    self.harness,
                    str(job.get("worktree") or ""),
                    now=now,
                    cwd=str(job.get("worktree") or ""),
                    store=self.store,
                    job_id=job_id,
                    harness=str(job.get("harness") or "opencode"),
                )
            except Exception:
                logger.exception("watchdog could not interrupt sessions for job %s", job_id)
            self.close_orphaned_attempts(job_id, new_state)
            if self.leases is not None:
                try:
                    self.store.execute("DELETE FROM leases WHERE owner_id=?", (job_id,))
                except Exception:
                    logger.exception("watchdog could not release leases for job %s", job_id)
        elif state == "queued":
            self.close_orphaned_attempts(job_id, new_state)
            if self.leases is not None:
                try:
                    self.store.execute("DELETE FROM leases WHERE owner_id=?", (job_id,))
                except Exception:
                    logger.exception("watchdog could not release leases for job %s", job_id)

        return {"job_id": job_id, "state": state, "action": new_state, "reason": reason}

    def stop_for_maintenance(self, job_id: str, deadline: float) -> dict[str, Any]:
        """Stop a running job for a maintenance drain.

        a. Mark the job "stop for maintenance" (its own mark beside the cancel,
           checked in the same places).
        b. End the worker process the way a cancel does and wait until the
           process group is gone.
        c. Only then: WIP commit if the tree is dirty, store commit and session
           id, state 'queued', event MAINTENANCE_INTERRUPTED.

        Never 'cancelled', never counted as a try or a failure of the model.
        """
        job = self.job(job_id)
        if job is None:
            raise KeyError(job_id)

        state = str(job["state"])
        worktree = str(job.get("worktree") or "")
        branch = str(job.get("branch") or "")
        now_iso = utc_now_iso()

        # Already stopped / not running: ensure it is queued and marked.
        if state not in ("running", "cancelling", "paused_checking", "starting", "stopping_maintenance"):
            # If it's already queued but was maintenance-interrupted before,
            # leave it alone.
            return {"job_id": job_id, "state": state, "wip_commit_sha": None, "interrupted": False}

        # If a user already requested cancellation, finalize it as cancelled
        # instead of committing a WIP or resurrecting it back to queued.
        if state == "cancelling":
            attempt = self.store.fetchone(
                "SELECT id, process_group, session_id FROM attempts WHERE job_id=? AND ended_at IS NULL"
                " ORDER BY started_at DESC, rowid DESC LIMIT 1",
                (job_id,),
            )
            session_id = str(attempt["session_id"]) if attempt and attempt.get("session_id") else None
            pgid = str(attempt["process_group"]) if attempt and attempt.get("process_group") else None
            self.maintenance_stopping.add(job_id)
            interrupter = threading.Thread(target=self._interrupt_quietly, args=(session_id, worktree), daemon=True)
            interrupter.start()
            self._signal_process_group(pgid, signal.SIGTERM)
            while pgid and process_group_alive(pgid) and self.clock() < deadline - 2.0:
                self.sleep(0.2)
            if pgid and process_group_alive(pgid):
                self._signal_process_group(pgid, signal.SIGKILL)
                self.sleep(0.5)
            interrupter.join(timeout=max(0.0, deadline - 1.0 - self.clock()))
            self.store.execute(
                "UPDATE attempts SET ended_at=?, exit_code=-1, error_class='cancelled', result_class='cancelled'"
                " WHERE job_id=? AND ended_at IS NULL",
                (now_iso, job_id),
            )
            self._set_state(job_id, "cancelled")
            self.emit(job_id, "CANCELLED", {"job_id": job_id, "reason": "cancelled during maintenance drain"})
            return {"job_id": job_id, "state": "cancelled", "wip_commit_sha": None, "interrupted": True}

        # (a) Mark the running attempt with its own maintenance flag.
        attempt = self.store.fetchone(
            "SELECT id, process_group, session_id FROM attempts WHERE job_id=? AND ended_at IS NULL"
            " ORDER BY started_at DESC, rowid DESC LIMIT 1",
            (job_id,),
        )
        session_id = str(attempt["session_id"]) if attempt and attempt.get("session_id") else None
        pgid = str(attempt["process_group"]) if attempt and attempt.get("process_group") else None
        self.maintenance_stopping.add(job_id)

        # (b) End the worker and its session, and wait until it is really gone.
        # Saving while it still writes would save half a file.
        interrupter = threading.Thread(target=self._interrupt_quietly, args=(session_id, worktree), daemon=True)
        interrupter.start()
        self._signal_process_group(pgid, signal.SIGTERM)
        while pgid and process_group_alive(pgid) and self.clock() < deadline - 2.0:
            self.sleep(0.2)
        if pgid and process_group_alive(pgid):
            self._signal_process_group(pgid, signal.SIGKILL)
            self.sleep(0.5)
        interrupter.join(timeout=max(0.0, deadline - 1.0 - self.clock()))

        # (c) Only then: WIP commit if dirty, store commit/session, queue, event.
        wip_commit_sha = None
        if worktree and Path(worktree).is_dir():
            try:
                git = self.git(worktree)
                if git.status_porcelain():
                    wip_commit_sha = git.commit(
                        MAINTENANCE_WIP_SUBJECT,
                        "Curator <curator@localhost>",
                    )
            except Exception:
                wip_commit_sha = None

        # Store commit and session id (maintenance record is the durable marker).
        self.store.maintenance_job_add(
            job_id=job_id,
            worktree=worktree,
            branch=branch,
            state_at_drain=state,
            wip_commit_sha=wip_commit_sha,
            session_id=session_id,
            now=now_iso,
        )

        # Close the attempt row without counting as failure: leave result as
        # maintenance_stop (not an error/try failure) and end it.
        self.store.execute(
            "UPDATE attempts SET ended_at=?, exit_code=-1, error_class='maintenance_stop', result_class='maintenance_stop'"
            " WHERE job_id=? AND ended_at IS NULL",
            (now_iso, job_id),
        )

        # State queued (never cancelled) + mark event.
        self._set_state(job_id, "queued")
        self.emit(
            job_id,
            "MAINTENANCE_INTERRUPTED",
            {
                "job_id": job_id,
                "reason": "maintenance drain",
                "wip_commit_sha": wip_commit_sha,
                "session_id": session_id,
            },
            dedupe=f"maintenance_interrupted:{job_id}:{wip_commit_sha or ''}:{session_id or ''}",
        )

        # Release leases so gates do not hold stale ownership.
        if self.leases is not None:
            with contextlib.suppress(Exception):
                self.store.execute("DELETE FROM leases WHERE owner_id=?", (job_id,))

        return {
            "job_id": job_id,
            "state": "queued",
            "wip_commit_sha": wip_commit_sha,
            "session_id": session_id,
            "interrupted": True,
        }

    def _cancel_observer_alive(self, job: dict[str, Any]) -> bool:
        """True when something could still see the cancel and act on it.

        Either an attempt whose process group is alive, or an unexpired lease
        held by this job's worker. A cancelling job with neither is an
        orphan: the run that would poll the cancel was killed outside the
        server, so nothing will ever read it.
        """
        rows = self.store.fetchall(
            "SELECT process_group FROM attempts WHERE job_id=? AND ended_at IS NULL", (job["id"],)
        )
        for row in rows:
            if process_group_alive(row["process_group"]):
                return True
        return bool(self.leases is not None and self.leases.owner_holds_live_lease(job["id"]))

    def reconcile_stale_cancelling(self, job_id: str) -> str:
        """Finish a cancelling job whose run is dead, or return its state.

        A job stuck in ``cancelling`` with no live attempt process and no live
        lease can never see its cancel: the run that would poll it was killed
        outside the server. Such a job is cancelled at once, with its open
        attempt rows closed, so it does not sit there forever. A job that
        still has a live observer is left alone; its worker sees the cancel
        at the next poll and finishes the job itself.
        """
        job = self.job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["state"] != "cancelling":
            return job["state"]
        if self._cancel_observer_alive(job):
            return job["state"]
        self._set_state(job_id, "cancelled")
        self.close_orphaned_attempts(job_id, "cancelled")
        self.emit(
            job_id,
            "CANCELLED",
            {"job_id": job_id, "was": "cancelling", "reason": "no live worker or lease: the run was killed"},
            dedupe=f"cancelled:{job_id}:reconciled",
        )
        return "cancelled"

    def mark_interrupted(self, job_id: str, reason: str) -> str:
        """Mark a job terminal after its run died without a decision.

        The detached CLI run calls this from its signal and exit handlers, so
        a killed run never leaves an open job row behind. A cancelled or
        cancelling job finishes its cancel; any other live state ends failed,
        because the run neither finished nor was asked to stop.
        """
        job = self.job(job_id)
        if job is None:
            raise KeyError(job_id)
        state = job["state"]
        if state in TERMINAL_STATES:
            return state
        if state in ("cancelling", "cancelled"):
            self._set_state(job_id, "cancelled")
            self.close_orphaned_attempts(job_id, "cancelled")
            self.emit(
                job_id,
                "CANCELLED",
                {"job_id": job_id, "was": "cancelling", "reason": reason},
                dedupe=f"cancelled:{job_id}:reconciled",
            )
            return "cancelled"
        self._set_state(job_id, "failed")
        self.close_orphaned_attempts(job_id, "interrupted")
        self.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason})
        return "failed"

    def _cancel_requested(self, job_id: str) -> bool:
        row = self.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
        state = str(row["state"]) if row else ""
        return state == "cancelling" or state in TERMINAL_STATES

    def _raise_if_stopped(self, job_id: str) -> None:
        """End this run when a drain or a cancel asked for it."""
        if job_id in self.maintenance_stopping:
            raise MaintenanceStop(job_id)
        if self._cancel_requested(job_id):
            raise JobCancelled(job_id)

    def _interrupt_quietly(self, session_id: str | None, worktree: str) -> None:
        if session_id:
            with contextlib.suppress(Exception):
                self.harness.interrupt_session(session_id, cwd=worktree)

    @staticmethod
    def _signal_process_group(pgid_text: str | None, signum: int) -> None:
        with contextlib.suppress(TypeError, ValueError, OSError):
            pgid = int(pgid_text or 0)
            if pgid > 0:
                os.killpg(pgid, signum)

    def _wait_no_writer(self, worktree: str, *, exclude: Iterable[str] = (), settle: bool = False) -> bool:
        """Confirm no other writer is active.

        After interrupting leftover sessions the OpenCode server can take a
        moment to flip them from busy to interrupted, so when ``settle`` is
        true poll briefly (bounded, with the injectable sleep) before
        declaring a real writer.
        """
        if verify_no_writer(self.harness, worktree, now=self.clock(), exclude=exclude):
            return True
        if not settle:
            return False
        # Use the configured writer settle time instead of fixed polls
        settle_deadline = self.clock() + self.config.writer_settle_s
        while self.clock() < settle_deadline:
            self.sleep(self.config.poll_s)
            if verify_no_writer(self.harness, worktree, now=self.clock(), exclude=exclude):
                return True
        return False

    def run(self, job_id: str, selection: Any) -> dict[str, Any]:
        """Supervise the job to a terminal state, projecting events as it goes."""
        self.maintenance_stopping.discard(job_id)
        row = self.store.fetchone("SELECT harness FROM jobs WHERE id=?", (job_id,))
        name = str(row["harness"] or "opencode") if row else "opencode"
        self._job_client.client = self.harness_for(name) if self.harness_for else None
        try:
            return self._run(job_id, selection)
        except JobCancelled:
            # The reconcile path may already have closed this job out; only
            # finish the cancel when the row is not terminal yet. Preserve a
            # terminal state set by an external guard (e.g. needs_human).
            row = self.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            state = str(row["state"]) if row else ""
            if state in TERMINAL_STATES and state != "cancelling":
                return {"status": state}
            if state != "cancelled":
                self._set_state(job_id, "cancelled")
                self.emit(job_id, "CANCELLED", {"job_id": job_id, "was": "running"})
            return {"status": "cancelled"}
        except MaintenanceStop:
            # Drain stop is not a failure or cancel. stop_for_maintenance owns
            # the final state/commit/event; keep whatever it set (queued).
            row = self.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            state = str(row["state"]) if row else "queued"
            return {"status": state, "maintenance_stop": True}
        except WriterSurvived:
            return self._wait_for_the_old_writer(job_id, "a writer is still active in the worktree after an interrupt")
        finally:
            self._job_client.client = None

    def _wait_for_the_old_writer(self, job_id: str, reason: str) -> dict[str, Any]:
        """Back in line: a session that winds down is no fault of the job (61 jobs failed of it in Dec 2026).

        Nothing starts beside a live writer; the next run looks again. The limit on
        requeues stops a job whose writer never ends.
        """
        retry_after_s = min(REQUEUE_BACKOFF_MAX_S, REQUEUE_BACKOFF_S * 2 ** min(10, self._requeues_after_attempts(job_id)))
        if not self._set_state(job_id, "queued", only_from=("running",)):
            current = self.job(job_id)
            state = str(current["state"]) if current is not None else "stopped"
            return {"status": state, "reason": reason}
        self.emit(
            job_id, "CAPACITY_REQUEUE",
            {"job_id": job_id, "reason": reason, "attempts": 1, "retry_after_s": retry_after_s},
        )
        return {"status": "requeued", "reason": reason, "retry_after_s": retry_after_s}

    def _run(self, job_id: str, selection: Any) -> dict[str, Any]:
        job = self.job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["state"] in ("cancelled", "cancelling"):
            # Cancelled while it waited in the queue. A "cancelling" job was
            # cut off mid-run by the restart that is running it now: finish
            # the cancel it asked for instead of leaving it cancelling forever.
            if job["state"] == "cancelling":
                self._set_state(job_id, "cancelled")
                self.emit(job_id, "CANCELLED", {"job_id": job_id, "was": "running"})
            return {"status": "cancelled"}
        if job["state"] in TERMINAL_STATES:
            # A watchdog, reviewer, or cancel stopped this job after the
            # dispatcher picked it: never move a terminal job back to running.
            return {"status": job["state"]}
        worktree = job["worktree"]
        # BUG 1: the base commit is captured and validated at job creation. A
        # later attempt must not persist a worker commit (or a rebuilt-.git HEAD)
        # as the base, which would make every commits_since read zero and verify
        # forever. Legacy rows may have an empty base_sha; when the worktree HEAD
        # resolves, capture it now (and reject it if it is one of this job's own
        # commits). Fail clearly only when HEAD cannot be resolved.
        base_sha = (job.get("base_sha") or "").strip()
        own_shas = {
            str(row["sha"])
            for row in self.store.fetchall(
                "SELECT json_extract(payload_json,'$.sha') AS sha FROM job_events"
                " WHERE job_id=? AND type='COMMIT' AND json_extract(payload_json,'$.sha') IS NOT NULL",
                (job_id,),
            )
            if row["sha"]
        }
        if not base_sha:
            git = self.git(worktree)
            head_sha = (git.head() or "").strip()
            if not head_sha:
                reason = (
                    "job has no base_sha and the worktree HEAD cannot be resolved: "
                    "the git link is broken; resolve the base at submission"
                )
                self._set_state(job_id, "failed")
                self.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason, "kind": "base_sha_missing"})
                return {"status": "failed", "reason": reason}
            if head_sha in own_shas:
                reason = f"base_sha {head_sha[:12]} is one of this job's own commits; it must predate the worker"
                self._set_state(job_id, "failed")
                self.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason, "kind": "base_sha_self_referencing"})
                return {"status": "failed", "reason": reason}
            base_sha = head_sha
            self.store.execute("UPDATE jobs SET base_sha=? WHERE id=?", (base_sha, job_id))
        elif base_sha in own_shas:
            # A stale or duplicate COMMIT event naming the base commit (for
            # example one recorded before the emit site skipped a reset to
            # base) must not condemn a base that is a valid ancestor of HEAD
            # with real commits after it. Reject only when nothing of this job
            # sits after the base and HEAD has not moved past it either: that
            # is a recorded base that really is one of this job's own commits,
            # with no valid pre-worker base to fall back to.
            git = self.git(worktree)
            head_sha = (git.head() or "").strip()
            has_commits_after = bool(
                head_sha and head_sha != base_sha and git.is_ancestor(base_sha, head_sha)
            )
            if not has_commits_after:
                has_commits_after = any(
                    sha != base_sha and git.is_ancestor(base_sha, sha) for sha in own_shas
                )
            if not has_commits_after:
                reason = f"base_sha {base_sha[:12]} is one of this job's own commits; it must predate the worker"
                self._set_state(job_id, "failed")
                self.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason, "kind": "base_sha_self_referencing"})
                return {"status": "failed", "reason": reason}
        job["base_sha"] = base_sha
        # Bug 2 pre-flight: fail clearly only when worktree has no resolvable HEAD.
        # Missing origin remote or merge-base is non-fatal: checks will fall back
        # to CURATOR_BASE_SHA instead of failing permanently. The job proceeds
        # so that missing origin does not kill the job.
        try:
            self._validate_worktree_preflight(worktree)
        except RuntimeError as err:
            reason = str(err)
            self._set_state(job_id, "failed")
            self.emit(
                job_id,
                "FAILED",
                {"job_id": job_id, "reason": reason, "kind": "worktree_preflight_failed"},
            )
            return {"status": "failed", "reason": reason}
        # Conditional, so a cancel or watchdog escalation that lands right now
        # is not overwritten (including needs_human and other terminal states).
        cursor = self.store.execute(
            "UPDATE jobs SET state='running', updated_at=? WHERE id=? "
            "AND state NOT IN ('cancelled', 'cancelling', 'needs_human', 'failed', 'done', 'awaiting_review', 'rejected')",
            (utc_now_iso(), job_id),
        )
        if getattr(cursor, "rowcount", 0) <= 0:
            current = self.job(job_id)
            state = str(current["state"]) if current is not None else "stopped"
            if state == "cancelling":
                self._set_state(job_id, "cancelled")
                self.emit(job_id, "CANCELLED", {"job_id": job_id, "was": "running"})
                return {"status": "cancelled"}
            return {"status": state}
        self._raise_if_stopped(job_id)
        self.emit(job_id, "JOB_STARTED", {"worktree": worktree, "base_sha": base_sha, "kind": job.get("kind")})

        # A restart cut this job off mid-attempt: continue its newest session,
        # which holds everything the worker read and planned. A fresh session
        # re-read the whole codebase first (Dec 2026: 25 minutes, twice).
        # Looked up before the pre-flight below interrupts it.
        carry_session = self._resumable_session(job)
        carry_why = "the job was waiting, or the curator restarted" if carry_session else ""

        # Ownership pre-flight: interrupt every active session in this worktree.
        stopped = interrupt_active_in_worktree(
            self.harness,
            worktree,
            now=self.clock(),
            log=self._log(job_id),
            store=self.store,
            job_id=job_id,
            harness=str(job.get("harness") or "opencode"),
        )
        self._preflight_stopped[job_id] = set(stopped)
        # The sessions just interrupted are stopped, not writers; interrupting
        # them made them look recent, which failed every job run again after
        # a restart (its own earlier sessions were still in the worktree).
        # When sessions were interrupted, the server can take a moment to flip
        # them from busy to interrupted. Treat a remaining writer as temporary:
        # wait for it to clear, with a short backoff, up to a maximum total wait.
        if not self._wait_no_writer(worktree, exclude=stopped, settle=bool(stopped)):
            self.emit(
                job_id,
                "WRITER_STILL_ACTIVE",
                {
                    "worktree": worktree,
                    "stopped_sessions": list(stopped),
                    "max_wait_s": self.config.writer_max_wait_s,
                },
            )
            # Wait for the writer to clear, polling with short intervals so cancel is seen within seconds.
            # No provider slot is held during this wait (worktree lease acquired after).
            writer_wait_start = self.clock()
            writer_wait_deadline = writer_wait_start + self.config.writer_max_wait_s
            poll_interval_s = 2.0  # Check every 2 seconds so cancel is seen quickly
            while self.clock() < writer_wait_deadline:
                self._raise_if_stopped(job_id)
                self.sleep(poll_interval_s)
                if self._wait_no_writer(worktree, exclude=stopped, settle=False):
                    self.emit(
                        job_id,
                        "WRITER_CLEARED",
                        {"worktree": worktree, "waited_s": round(self.clock() - writer_wait_start, 1)},
                    )
                    break
            else:
                return self._wait_for_the_old_writer(
                    job_id, f"a writer is still active in the worktree after {self.config.writer_max_wait_s}s wait"
                )

        # One job per worktree is a hard limit across processes, not just
        # inside the scheduler: a second run beside the first would have two
        # models editing one worktree.
        worktree_lease = None
        if self.leases is not None:
            worktree_lease = self.leases.acquire_worktree(worktree, job_id)
            if worktree_lease is None:
                reason = "another job holds the worktree lease"
                if not self._set_state(job_id, "failed", only_from=("running",)):
                    current = self.job(job_id)
                    state = str(current["state"]) if current is not None else "stopped"
                    return {"status": state, "reason": reason}
                self.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason})
                return {"status": "failed", "reason": reason}
        if worktree_lease is not None:
            self._worktree_leases[job_id] = worktree_lease
        try:
            return self._dispatch_routes(job_id, job, selection, worktree, carry_session, carry_why)
        finally:
            self._worktree_leases.pop(job_id, None)
            self._requested_native_id_by_job.pop(job_id, None)
            if worktree_lease is not None and self.leases is not None:
                self.leases.release(worktree_lease)

    def _dispatch_routes(
        self,
        job_id: str,
        job: dict[str, Any],
        selection: Any,
        worktree: str,
        carry_session: str,
        carry_why: str,
    ) -> dict[str, Any]:
        """Run the ranked plan until one route finishes, or all fall through."""
        requested = getattr(getattr(selection, "constraints", None), "requested_native_id", None)
        self._requested_native_id_by_job[job_id] = requested
        demoted_remote_ids = (
            self._recently_slow()
            | self._rarely_finishing()
            | self._recently_looping()
            | self._recently_silent()
        ) - {requested}
        remaining = self._demote_silent_routes(job_id, self.router.build_plan(selection), keep=requested)
        fallthroughs: list[dict[str, Any]] = []
        attempts = 0
        # Throttle rotation: a provider "not now" hands the session to the next
        # account group and defers the throttled group behind a cooldown.
        throttled_groups: set[str] = set()
        carry_fixup: list[str] | None = None
        remaining = self._fitting_first(job, remaining, keep=requested)
        both = self.harness_for("opencode") if self.harness_for else None
        if str(job.get("harness") or "") == "pi" and hasattr(both, "takes_pi"):
            remaining = [entry for entry in remaining if both.takes_pi(entry.native_id)]
        self._plans[job_id] = [*remaining]
        # Capacity/exhaustion tracking for LOCAL_LAST:
        # - EXHAUSTED: quota_exhausted, unavailable, paid_only, too_large, safety_blocked, cooldown > threshold
        # - BUSY: capacity_limited, rate_limited, cooldown <= threshold
        # A job never waits for a remote route: one that is cooling down or full cannot
        # run it now, so the next one is tried, and the local model when none is left.
        exhausted_skips = 0
        busy_skips = 0
        exhausted_fallthroughs = 0
        busy_fallthroughs = 0
        remote_fallthroughs = 0
        remote_try_limit = local_fallback_remote_tries()
        local_promoted = False
        soonest_cooldown_s = float("inf")
        local_waits = 0  # local models left alone because another one is in memory
        attempted_routes = 0
        cooldown_threshold_s = local_last_cooldown_threshold_s()
        # Post-commit verification failures per commit. A model that commits but
        # cannot clear verification must not rotate forever across the fleet.
        verification_failures: dict[str, int] = {}

        # Strong route wait for high-priority jobs (lane 0-1 or priority 1-2).
        # If the first (strongest) route is at capacity, wait for it instead of
        # immediately falling back to weaker routes.
        strong_route_wait_s = self.config.strong_route_wait_s
        is_high_priority = (job.get("lane", 4) <= 1 or job.get("priority", 3) <= 2)
        strong_route = remaining[0] if remaining else None
        strong_route_waited = False

        track = job_track_record(self.store)
        passed_over: list[PlanEntry] = []  # online models that could not take the job on the first round
        rechecked = False

        while True:
            if not rechecked and passed_over and not self._has_a_model_before_the_local_one(job, remaining, requested):
                # Every one of them is asked again before the local model gets the job.
                rechecked = True
                back = self._ask_again(job_id, passed_over)
                remaining = [*back, *remaining]
                throttled_groups.clear()
            if not local_promoted and remaining:
                # Balanced local fallback: keep healthy remote routes first, but do not
                # burn 20+ minutes walking through demoted slow/silent remote models or an
                # endless chain of failing remote routes when the household's warm local
                # model is already loaded in VRAM.
                remaining_remotes = [
                    e for e in remaining if str(e.route.get("privacy_class") or "") != "local"
                ]
                if remaining_remotes:
                    only_demoted_left = all(e.native_id in demoted_remote_ids for e in remaining_remotes)
                    hit_remote_cap = remote_try_limit > 0 and remote_fallthroughs >= remote_try_limit
                    if only_demoted_left or hit_remote_cap:
                        household = household_chat_models()
                        warm_idx = next(
                            (
                                idx
                                for idx, cand in enumerate(remaining)
                                if str(cand.route.get("privacy_class") or "") == "local"
                                and (household is None or cand.native_id.split("/", 1)[-1] in household)
                            ),
                            None,
                        )
                        if warm_idx is not None:
                            warm = remaining.pop(warm_idx)
                            remaining.insert(0, warm)
                            local_promoted = True
                            why_local = (
                                "only demoted remote routes left"
                                if only_demoted_left
                                else f"after {remote_fallthroughs} remote fallthroughs"
                            )
                            self.emit(
                                job_id,
                                "LOCAL_FALLBACK_PROMOTED",
                                {
                                    "native_id": warm.native_id,
                                    "remote_fallthroughs": remote_fallthroughs,
                                    "reason": why_local,
                                },
                            )
            if not remaining:
                break
            entry = remaining.pop(0)
            is_local_route = str(entry.route.get("privacy_class") or "") == "local"
            # Persisted and in-memory cooldowns are honored across jobs and
            # attempts: a route that failed recently is skipped, not retried.
            # The persisted check is what lets a later job remember an earlier
            # job's failure (route_health), like Router.run_job does.
            now = self.clock()
            if entry.is_cooling(now):
                cooldown_remaining = entry.cooldown_until - now
                self.emit(
                    job_id,
                    "ROUTE_SKIPPED_COOLDOWN",
                    {"route_id": entry.route_id, "native_id": entry.native_id,
                     "cooldown_remaining_s": round(cooldown_remaining, 1)},
                )
                if cooldown_remaining > cooldown_threshold_s:
                    exhausted_skips += 1
                else:
                    busy_skips += 1
                soonest_cooldown_s = min(soonest_cooldown_s, cooldown_remaining)
                passed_over.append(entry)
                continue
            if is_route_cooling(self.store, entry.route_id, now):
                health = self.store.fetchone(
                    "SELECT cooldown_until FROM route_health WHERE route_id=?",
                    (entry.route_id,),
                )
                cooldown_remaining = 0.0
                if health and health["cooldown_until"]:
                    cooldown_epoch = iso_to_epoch(health["cooldown_until"])
                    if cooldown_epoch:
                        cooldown_remaining = max(0.0, cooldown_epoch - now)
                self.emit(
                    job_id,
                    "ROUTE_SKIPPED_COOLDOWN",
                    {"route_id": entry.route_id, "native_id": entry.native_id,
                     "cooldown_remaining_s": round(cooldown_remaining, 1)},
                )
                if cooldown_remaining > cooldown_threshold_s:
                    exhausted_skips += 1
                else:
                    busy_skips += 1
                soonest_cooldown_s = min(soonest_cooldown_s, cooldown_remaining)
                passed_over.append(entry)
                continue
            # Check if this entry's route, quota group, or provider is throttled
            entry_quota_group = entry.route.get("quota_group") or entry.concurrency_group
            if (entry.route_id in throttled_groups or
                entry_quota_group in throttled_groups or
                account_scope(entry) in throttled_groups):
                # The provider just said "not now": go on with the next model.
                busy_skips += 1
                soonest_cooldown_s = min(soonest_cooldown_s, THROTTLE_COOLDOWN_S)
                self.emit(
                    job_id,
                    "ROUTE_SKIPPED_CAPACITY",
                    {"native_id": entry.native_id, "group": entry.concurrency_group, "why": "throttled"},
                )
                passed_over.append(entry)
                continue
            job_lane = urgency(job.get("lane"))
            job_priority = urgency(job.get("priority"))
            if not self.router.acquire(entry, self.leases, job_id,
                                       requester_lane=job_lane, requester_priority=job_priority):
                # Capacity limit is BUSY (temporary)
                busy_skips += 1
                self.emit(
                    job_id,
                    "ROUTE_SKIPPED_CAPACITY",
                    {"native_id": entry.native_id, "group": entry.concurrency_group},
                )
                # Strong route wait: for high-priority jobs, if the first (strongest)
                # route is at capacity, wait for it instead of immediately falling back.
                if (
                    is_high_priority
                    and not is_local_route
                    and not strong_route_waited
                    and strong_route is not None
                    and entry is strong_route
                    and strong_route_wait_s > 0
                ):
                    self.emit(
                        job_id,
                        "STRONG_ROUTE_WAIT",
                        {"native_id": entry.native_id, "max_wait_s": strong_route_wait_s},
                    )
                    wait_start = self.clock()
                    wait_deadline = wait_start + strong_route_wait_s
                    poll_interval_s = 2.0
                    acquired = False
                    # Note the wait so acquire protects the strong route's group for
                    # this job; renewed on every poll and cleared when the wait ends.
                    strong_group = strong_route.concurrency_group
                    self._note_wait(job_id, strong_group, job_lane, job_priority, wait_start)
                    try:
                        while self.clock() < wait_deadline:
                            self._raise_if_stopped(job_id)
                            self.sleep(poll_interval_s)
                            # Renew the note while still waiting, then try again.
                            self._note_wait(job_id, strong_group, job_lane, job_priority, self.clock())
                            if self.router.acquire(strong_route, self.leases, job_id,
                                                   requester_lane=job_lane, requester_priority=job_priority):
                                self.emit(
                                    job_id,
                                    "STRONG_ROUTE_ACQUIRED",
                                    {"native_id": strong_route.native_id, "waited_s": round(self.clock() - wait_start, 1)},
                                )
                                entry = strong_route
                                acquired = True
                                break
                    finally:
                        # The wait is over (acquired, expired, or cancelled): the job
                        # is no longer waiting for this group, so its note goes.
                        self._clear_wait_note(job_id, strong_group)
                    if acquired:
                        strong_route_waited = True
                        # Fall through to attempt logic below
                    else:
                        # Wait expired, fall through to next route
                        self.emit(
                            job_id,
                            "STRONG_ROUTE_WAIT_EXPIRED",
                            {"native_id": entry.native_id, "waited_s": strong_route_wait_s},
                        )
                        strong_route_waited = True
                        continue
                else:
                    # Not a high-priority job waiting for strong route, or already waited:
                    # continue to next route
                    if not is_local_route:
                        passed_over.append(entry)
                    continue
            # LOCAL_LAST: a healthy remote route not tried yet goes first. One that is busy or
            # cooling down is not waited for. Exceptions: a vision question for the
            # local vision model, the model the job asks for by name, or when balanced
            # local fallback has promoted the warm local model ahead of demoted/failing tail routes.
            named = entry.native_id == requested
            if is_local_route and not named and not (job.get("needs_vision") and entry.route.get("vision")):
                # A model our own jobs show to be faster than the next online one stays in front.
                # Once balanced fallback promoted this warm local model (or only demoted remote
                # routes remain), do not push it back behind the failing remote tail.
                if not local_promoted:
                    online = next(
                        (
                            e
                            for e in remaining
                            if str(e.route.get("privacy_class") or "") != "local"
                            and e.native_id not in demoted_remote_ids
                        ),
                        None,
                    )
                    if online is not None and not local_is_faster(track, entry.native_id, online.native_id):
                        self.router.release(entry)
                        remaining.append(entry)
                        continue
                # Loading another model would throw out the one the household talks to: its voice
                # assistant then waits a minute for each answer. Only that one is used.
                household = household_chat_models()
                if household is not None and entry.native_id.split("/", 1)[-1] not in household:
                    local_waits += 1
                    self.router.release(entry)
                    continue
            attempted_routes += 1
            try:
                while True:
                    self._raise_if_stopped(job_id)
                    attempts_before = entry.attempt_numbers
                    outcome = self._supervise_attempt(
                        job, entry, continue_session=carry_session, fixup_reasons=carry_fixup,
                        continue_why=carry_why,
                    )
                    carry_session = ""
                    carry_why = ""
                    carry_fixup = None
                    # The delta, not the running total: the counter is
                    # cumulative per route, and adding it again on every retry
                    # counted one attempt several times over.
                    attempts += entry.attempt_numbers - attempts_before
                    if self._refused_pi(job, entry, outcome):
                        # Nothing is wrong with the model, only not with Pi: no cooldown, no limit noted.
                        attempts -= entry.attempt_numbers - attempts_before
                        entry.attempt_numbers = attempts_before
                        if getattr(self.harness, "for_model", None):
                            continue
                        break
                    directive = self.router.directive(outcome, entry)
                    if directive is Directive.DONE:
                        # Record the success (and clear any stale cooldown) so
                        # the next job sees this route as healthy.
                        self._persist_route_outcome(job_id, entry, outcome, ok=True)

                        # Check if there are more steps to advance to
                        job_row = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
                        if job_row is not None:
                            current_step = int(job_row.get("step") or 1)
                            step_size = _resolve_job_step_size(job_row, store=self.store)
                            total_steps = _total_steps(job_row, step_size, store=self.store)
                            # Persist findings progress together with the step
                            # so a re-review or restart resumes from the index
                            # instead of renumbering the findings from 1. Derive the
                            # handled count from the exact window _step_instruction
                            # issued for the attempt that succeeded.
                            window = _step_window(job_row, step_size=step_size, store=self.store)
                            total_findings = findings_total_for_brief(job_row)
                            if window is None:
                                local_handled = total_findings
                            else:
                                local_handled = min(window["step_end"], total_findings)
                            existing_findings = findings_state_from_job(job_row)
                            if existing_findings is not None and existing_findings["total"] > total_findings:
                                # Continuation round: this brief holds only remaining findings.
                                base = existing_findings["total"] - total_findings
                                total = existing_findings["total"]
                                handled = min(base + local_handled, total)
                            else:
                                total = total_findings
                                handled = local_handled
                            record_findings_index(self.store, job_id, total, handled)
                            if current_step < total_steps:
                                # More steps remain: increment step and continue in same session.
                                # Persist the step before carrying the session forward so a crash
                                # between the DB update and the next attempt resumes at this step.
                                new_step = current_step + 1
                                commit_sha = str(outcome.terminal.evidence.get("commit_sha") or "")
                                # Remove the previous step's report.json so the next step
                                # cannot pass verification by reusing stale completion evidence.
                                with contextlib.suppress(OSError):
                                    worker_report_path(job).unlink()
                                self.store.execute(
                                    "UPDATE jobs SET step=?, updated_at=? WHERE id=? AND step=?",
                                    (new_step, utc_now_iso(), job_id, current_step),
                                )
                                persisted = self.store.fetchone("SELECT step FROM jobs WHERE id=?", (job_id,))
                                persisted_step = int((persisted or {}).get("step") or current_step)
                                if persisted_step != new_step:
                                    # Another worker advanced it or the row is unexpected; re-read.
                                    job_row = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,)) or job_row
                                    persisted_step = int(job_row.get("step") or current_step)
                                self.emit(
                                    job_id,
                                    "STEP_ADVANCED",
                                    {
                                        "job_id": job_id,
                                        "native_id": entry.native_id,
                                        "new_step": persisted_step,
                                        "old_step": current_step,
                                        "total_steps": total_steps,
                                        "commit_sha": commit_sha,
                                    },
                                )
                                # The next step goes on in the same session on the
                                # same route: this step's points are committed and
                                # their tests passed. Carry the session this step
                                # just used and launch the next attempt right here.
                                carry_session = str(outcome.terminal.evidence.get("session_id") or "")
                                if not carry_session:
                                    carry_session = self._own_last_session(job_id, entry, worktree)
                                carry_why = (
                                    f"step {current_step} of {total_steps} is committed"
                                    + (f" ({commit_sha[:12]})" if commit_sha else "")
                                    + f"; continue with step {persisted_step}"
                                )
                                job = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,)) or job
                                job["step"] = persisted_step
                                continue
                        self._set_state(job_id, "awaiting_review")
                        self.emit(
                            job_id,
                            "DONE",
                            {"job_id": job_id, "native_id": entry.native_id, "worktree": worktree},
                        )
                        # A completed job supersedes any older needs_human jobs
                        # on the same worktree: close them so they do not clutter
                        # the needs-human queue.
                        self.close_superseded_needs_human(job_id)
                        return {
                            "status": "awaiting_review",
                            "native_id": entry.native_id,
                            "attempts": attempts,
                            "fallthroughs": fallthroughs,
                        }
                    if directive is Directive.RETRY_SAME:
                        if self._is_server_restart_transport(outcome):
                            sid = str((outcome.terminal.evidence or {}).get("session_id") or "")
                            if not sid:
                                sid = self._own_last_session(job_id, entry, job.get("worktree") or "")
                            restarted = self._recover_server_restart_once(job_id)
                            cut = self._cutoff_command_for(sid, job.get("worktree") or "")
                            carry_why = "the opencode server restarted"
                            if cut:
                                carry_why = f"{carry_why}; this command was cut off, run it again: {cut}"
                            else:
                                carry_why = f"{carry_why}; this command was cut off, run it again: (unknown - run git status and continue)"
                            carry_session = sid
                            self.router.quiesce(entry)
                            if not restarted:
                                entry.transport_retries += 1
                                self.router.pause(entry.transport_retries)
                            continue
                        # If this job was resumed after a restart and this is the first
                        # transport error, forgive it (don't count towards retry limit).
                        # The OpenCode server may still be starting up.
                        # But forgive exactly ONE transport error after restart, then count.
                        job_resumed = self._was_resumed_after_restart(job_id)
                        first_transport_error = entry.transport_retries == 0
                        already_forgiven = self._has_forgiven_transport_retry(job_id)
                        forgive = job_resumed and first_transport_error and not already_forgiven
                        if not forgive:
                            entry.transport_retries += 1
                        self.emit(
                            job_id,
                            "TRANSPORT_RETRY",
                            {"native_id": entry.native_id, "retry": entry.transport_retries,
                             "error_class": outcome.terminal.error_class,
                             "forgiven": forgive},
                        )
                        carry_why = "the connection to the model broke"
                        self.router.quiesce(entry)
                        self.router.pause(entry.transport_retries)
                        continue
                    if directive is Directive.STOP:
                        reason = outcome.terminal.detail or "caller error"
                        if not self._set_state(job_id, "failed", only_from=("running",)):
                            current = self.job(job_id)
                            state = str(current["state"]) if current is not None else "stopped"
                            return {
                                "status": state,
                                "reason": reason,
                                "attempts": attempts,
                                "fallthroughs": fallthroughs,
                            }
                        self.emit(
                            job_id,
                            "FAILED",
                            {"job_id": job_id, "reason": reason},
                        )
                        return {
                            "status": "failed",
                            "reason": reason,
                            "attempts": attempts,
                            "fallthroughs": fallthroughs,
                        }
                    # SLOW_FIRST_WORD: rotate to next route without counting against limits.
                    # The route is already cooled with 15-minute cooldown.
                    if outcome.terminal.error_class == "slow_first_word":
                        if str(entry.route.get("privacy_class") or "") != "local":
                            remote_fallthroughs += 1
                        attempts -= entry.attempt_numbers - attempts_before
                        entry.attempt_numbers = attempts_before
                        carry_session = str((outcome.terminal.evidence or {}).get("session_id") or "")
                        carry_why = "the previous route was slow to produce first words"
                        remaining = self._fitting_first(job, remaining, keep=requested)
                        break
                    # FALLTHROUGH with evidence for the free exhaustion certificate.
                    classification = self.router.evidence_class(outcome)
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
                    # Record the failure at the narrowest scope the evidence
                    # proves, in memory and in route_health, so later attempts
                    # and later jobs honor the cooldown. The scope rules below
                    # (rate/capacity route-level, quota group-level, credit/auth
                    # provider-level) keep sibling routes available: one model
                    # failing never exhausts a whole provider or account.
                    entry.record_failure(classification, self.clock(), outcome.terminal.detail or "")
                    self._persist_route_outcome(
                        job_id, entry, outcome, ok=False, classification=classification
                    )
                    reasons = list(outcome.terminal.evidence.get("reasons") or [])
                    self.emit(
                        job_id,
                        "ROUTE_FALLTHROUGH",
                        {
                            "native_id": entry.native_id,
                            "classification": classification,
                            "detail": outcome.terminal.detail or "",
                            "reasons": reasons,
                        },
                    )
                    # The next model goes on in the same session: it holds
                    # everything read, planned and tried so far.
                    carry_why = CARRY_WHY.get(classification, f"the previous model stopped ({classification})")
                    remaining = self._fitting_first(job, remaining, keep=requested)
                    if classification == "looping":
                        carry_session = str(outcome.terminal.evidence.get("session_id") or "")
                        if carry_session:
                            carry_why = "the previous model kept looping; continuing from its compacted session on another model"
                    if classification == "verification_failed" and self.git(worktree).commits_since(job["base_sha"]):
                        # The next route starts from the committed work and
                        # the reasons, not from the top of the brief.
                        carry_fixup = reasons or None
                        head = self.git(worktree).head() or ""
                        commit_key = head or str(job.get("base_sha") or "")
                        verification_failures[commit_key] = verification_failures.get(commit_key, 0) + 1
                        count = verification_failures[commit_key]
                        limit = max_verification_failures()
                        self.emit(
                            job_id,
                            "VERIFICATION_FAILED",
                            {
                                "native_id": entry.native_id,
                                "commit": head,
                                "count": count,
                                "limit": limit,
                                "reasons": reasons,
                                "detail": outcome.terminal.detail or "",
                            },
                        )
                        if count >= limit:
                            reason = (
                                f"post-commit verification failed {count} time(s) for commit {head[:12] or '?'}"
                                f" (limit {limit}): {'; '.join(reasons) or outcome.terminal.detail or 'verification_failed'}"
                            )
                            self._set_state(job_id, "failed")
                            self.emit(
                                job_id,
                                "VERIFICATION_CIRCUIT_BREAKER",
                                {
                                    "job_id": job_id,
                                    "commit": head,
                                    "count": count,
                                    "limit": limit,
                                    "reasons": reasons,
                                    "native_id": entry.native_id,
                                },
                            )
                            self.emit(
                                job_id,
                                "FAILED",
                                {"job_id": job_id, "reason": reason, "needs_human": False},
                            )
                            return {
                                "status": "failed",
                                "reason": reason,
                                "attempts": attempts,
                                "fallthroughs": fallthroughs,
                                "commit": head,
                                "verification_reasons": reasons,
                            }
                    if classification in THROTTLE_SCOPE_STATES:
                        detail = str(outcome.terminal.detail or "")
                        remaining, skipped = rotate_after_throttle(remaining, entry, classification, detail=detail)
                        # Apply throttle at the narrowest proven scope
                        if classification in {"quota_exhausted", "credit_error"} and is_account_wide_exhaustion(detail):
                            throttled_groups.add(entry.concurrency_group)
                        elif classification in {"rate_limited", "capacity_limited", "quota_exhausted", "credit_error"}:
                            # Only this model: the others of its service are asked themselves.
                            throttled_groups.add(entry.route_id)
                        elif classification == "auth_error":
                            # A rejected key: the same for the whole account
                            throttled_groups.add(account_scope(entry))
                        else:
                            # Default to concurrency group for backward compatibility
                            throttled_groups.add(entry.concurrency_group)
                        for item in skipped:
                            fallthroughs.append(group_spent_evidence(item, entry, classification))
                            # The whole account is out, so later jobs must not
                            # each rediscover it on a sibling model.
                            self._persist_route_outcome(
                                job_id, item, outcome, ok=False, classification=classification
                            )
                        carry_session = str(outcome.terminal.evidence.get("session_id") or "")
                        self.emit(
                            job_id,
                            "THROTTLE_ROTATE",
                            {
                                "native_id": entry.native_id,
                                "group": entry.concurrency_group,
                                "classification": classification,
                                "session_id": carry_session,
                                "next_native_id": remaining[0].native_id if remaining else "",
                                "skipped": [item.native_id for item in skipped],
                            },
                        )
                    # Track fallthrough classification for LOCAL_LAST
                    is_remote_route = str(entry.route.get("privacy_class") or "") != "local"
                    if is_remote_route:
                        remote_fallthroughs += 1
                        exhausted_classes = {"quota_exhausted", "unavailable", "paid_only", "too_large", "safety_blocked"}
                        busy_classes = {"capacity_limited", "rate_limited"}
                        if classification in exhausted_classes:
                            exhausted_fallthroughs += 1
                        elif classification in busy_classes:
                            busy_fallthroughs += 1
                        # Other classifications (transport_error, verification_failed, etc.)
                        # don't count as exhausted or busy for LOCAL_LAST purposes
                    break
            finally:
                self.router.release(entry)
        # Check if any remote route was BUSY (temporary) - if so, requeue to wait
        # A long cooldown ends too: with nothing else left, wait for it as well.
        if busy_skips > 0 or busy_fallthroughs > 0 or exhausted_skips > 0 or local_waits > 0:
            # Some eligible routes were only busy or cooling down (short): they never
            # said no to this job, even when others it did try failed. That is
            # temporary, so this is NOT a terminal failure: the job returns to the waiting pool ('queued') and the
            # dispatcher re-evaluates it when a lease is released or capacity
            # changes. No leases or pending entries leak: the router released
            # nothing it held, and the worker's finally clears the pending set.
            if not self._set_state(job_id, "queued", only_from=("running",)):
                current = self.job(job_id)
                state = str(current["state"]) if current is not None else "stopped"
                return {"status": state, "attempts": attempts, "fallthroughs": fallthroughs}
            if attempted_routes == 0 and soonest_cooldown_s == float("inf") and not local_waits:
                # The dispatcher's capacity gate holds the job; no extra wait.
                reason = "every eligible route was at capacity; requeued without an attempt"
                retry_after_s = 0.0
            else:
                # A busy route has a free slot, so the gate alone would run
                # the job again at once. Back off instead of spinning.
                reason = (
                    f"no route finished: {attempted_routes} tried, {exhausted_skips} exhausted,"
                    f" {busy_skips} busy, {local_waits} local left alone; requeued"
                )
                if attempted_routes == 0:
                    # Nothing ran, so looking again is cheap: come back when the
                    # first route does, and soon enough to catch a freed slot.
                    retry_after_s = min(REQUEUE_IDLE_MAX_S, max(REQUEUE_IDLE_MIN_S, soonest_cooldown_s))
                else:
                    retry_after_s = min(
                        REQUEUE_BACKOFF_MAX_S, REQUEUE_BACKOFF_S * 2 ** min(10, self._requeues_after_attempts(job_id))
                    )
            self.emit(
                job_id,
                "CAPACITY_REQUEUE",
                {"job_id": job_id, "reason": reason,
                 "exhausted_skips": exhausted_skips, "busy_skips": busy_skips,
                 "exhausted_fallthroughs": exhausted_fallthroughs,
                 "busy_fallthroughs": busy_fallthroughs,
                 "attempts": attempts,
                 "worked": sum(item["classification"] not in REFUSED_STATES for item in fallthroughs),
                 "retry_after_s": retry_after_s},
            )
            return {
                "status": "requeued",
                "reason": reason,
                "attempts": attempts,
                "fallthroughs": fallthroughs,
                "retry_after_s": retry_after_s,
            }
        reason = "every eligible route recorded a terminal outcome"
        if not self._set_state(job_id, "failed", only_from=("running",)):
            current = self.job(job_id)
            state = str(current["state"]) if current is not None else "stopped"
            return {"status": state, "reason": reason, "attempts": attempts, "fallthroughs": fallthroughs}
        self.emit(job_id, "FAILED", {"job_id": job_id, "reason": reason})
        return {"status": "failed", "reason": reason, "attempts": attempts, "fallthroughs": fallthroughs}

    @staticmethod
    def _has_a_model_before_the_local_one(job: dict[str, Any], remaining: list[PlanEntry], requested: str | None) -> bool:
        """True while something is left that goes before a local model picked as the last one."""
        return any(
            str(entry.route.get("privacy_class") or "") != "local"
            or entry.native_id == requested
            or (job.get("needs_vision") and entry.route.get("vision"))
            for entry in remaining
        )

    def _refused_pi(self, job: dict[str, Any], entry: PlanEntry, outcome: AttemptOutcome) -> bool:
        """Whether the model does not work with Pi; it is remembered for the next jobs."""
        both = self.harness_for("opencode") if self.harness_for else None
        in_pi = str(job.get("harness") or "") == "pi" or (both is self.harness and hasattr(both, "for_model")
                                                          and both.for_model(entry.native_id) == "pi")
        detail = outcome.terminal.detail or ""
        if outcome.terminal.ok or not in_pi or not hasattr(both, "refuse") or not REFUSES_PI.search(detail):
            return False
        both.refuse(entry.native_id, detail)
        self.emit(job["id"], "MODEL_REFUSES_PI", {"native_id": entry.native_id, "detail": detail})
        return True

    def _ask_again(self, job_id: str, entries: list[PlanEntry]) -> list[PlanEntry]:
        """The passed-over models that can take the job after all, in their old order.

        One that was only full is tried again as it is. One that was cooling down is
        asked: many a cooldown is a guess, and the provider is back long before it ends.
        """
        now = self.clock()
        cooling = [e for e in entries if e.is_cooling(now) or is_route_cooling(self.store, e.route_id, now)]
        answering: set[str] = set()
        if cooling and self.answering_now is not None:
            try:
                answering = self.answering_now([{**e.route, "id": e.route_id} for e in cooling])
            except Exception:
                log.exception("job %s: the models passed over could not be asked again", job_id)
        for entry in cooling:
            if entry.route_id in answering:
                entry.cooldown_until = 0.0
                self.store.execute("UPDATE route_health SET cooldown_until=NULL WHERE route_id=?", (entry.route_id,))
        waiting = {entry.route_id for entry in cooling} - answering
        back = [entry for entry in entries if entry.route_id not in waiting]
        self.emit(job_id, "ROUTES_ASKED_AGAIN", {"asked": len(entries), "back": [entry.native_id for entry in back]})
        return back

    def _requeues_after_attempts(self, job_id: str) -> int:
        """Requeues of runs in which a model did work. Waiting, or being refused, is not a loop."""
        row = self.store.fetchone(
            "SELECT COUNT(*) AS n FROM job_events WHERE job_id=? AND type='CAPACITY_REQUEUE'"
            " AND COALESCE(json_extract(payload_json, '$.worked'), json_extract(payload_json, '$.attempts'), 1) > 0 AND sequence>?",
            (job_id, restart_sequence(self.store, job_id)),
        )
        return int(row["n"]) if row else 0

    def _check_stuck_queued(self, job_id: str, now: float, cfg: dict[str, int]) -> bool:
        """True when a queued job is no longer held by the dispatcher.

        A job the dispatcher holds waits in its queue and starts when a fitting
        route frees. One it lost, new or after an earlier run, would sit there
        for ever, so it goes back in front. Never a needs_human escalation.
        """
        job = self.store.fetchone(
            "SELECT created_at, updated_at FROM jobs WHERE id=? AND state='queued'", (job_id,)
        )
        if job is None:
            return False
        queued_since = iso_to_epoch(job.get("updated_at")) or iso_to_epoch(job.get("created_at"))
        if not queued_since or now - queued_since < cfg["stuck_queued_s"]:
            return False
        # The dispatcher is the source of truth for waiting jobs: when it
        # tracks the job (the server wires the hook) its gates hold the job
        # and the rescan starts it when a route frees. Only an explicit
        # "not tracked" is a kick; no hook or a failing check never kicks on
        # a guess.
        tracked = getattr(self, "dispatcher_tracks", None)
        if tracked is None:
            return False
        try:
            if bool(tracked(job_id)):
                return False
        except Exception:
            logging.getLogger(__name__).exception(
                "dispatcher tracking check failed for job %s", job_id
            )
            return False
        self.emit(
            job_id,
            "JOB_REQUEUE_KICKED",
            {
                "job_id": job_id,
                "reason": "queued, but no longer in the dispatcher's queue",
                "queued_since": job.get("updated_at") or job.get("created_at"),
                "stuck_queued_s": cfg["stuck_queued_s"],
            },
            # Once per stranding episode.
            dedupe=f"requeue_kicked:{job_id}:{int(queued_since)}",
        )
        return True

    def _persist_route_outcome(
        self,
        job_id: str,
        entry: PlanEntry,
        outcome: AttemptOutcome,
        *,
        ok: bool,
        classification: str | None = None,
    ) -> None:
        """Persist one route outcome to ``route_health`` for cross-job cooldowns.

        Route health is advisory telemetry for the production dispatch loop.
        It is written only for routes the catalog knows about: selections are
        built from the routes table, whose foreign keys keep the model and
        provider references valid, so a route absent from the catalog has no
        health to update. A failed advisory write is reported as an event but
        never costs the job its outcome.
        """
        route = entry.route
        route_id = entry.route_id
        if self.store.fetchone("SELECT 1 FROM routes WHERE id=?", (route_id,)) is None:
            return
        model_id = str(route.get("model_id") or "")
        provider_id = str(route.get("provider_id") or route.get("provider") or "")
        account_id = route.get("account_id")
        now = self.clock()
        try:
            if ok:
                evidence = outcome.terminal.evidence or {}
                record_route_success(
                    self.store,
                    route_id,
                    model_id,
                    provider_id,
                    account_id,
                    evidence.get("latency_ms"),
                    evidence.get("tokens"),
                    now,
                )
            else:
                also = record_route_failure(
                    self.store,
                    route_id,
                    model_id,
                    provider_id,
                    account_id,
                    classification or outcome.terminal.error_class or "unknown",
                    now,
                    detail=outcome.terminal.detail or "",
                )
                for other in self._plans.get(job_id, []):
                    if also and other.route_id == also:
                        other.cooldown_until = max(other.cooldown_until, entry.cooldown_until)
        except sqlite3.Error as exc:
            self.emit(
                job_id,
                "ROUTE_HEALTH_PERSIST_FAILED",
                {"route_id": route_id, "native_id": entry.native_id, "error": str(exc)},
            )

    def _recently_silent(self) -> set[str]:
        """Models that went silent on a job within ``SILENT_MEMORY_S`` and have
        not finished a job or step since.

        A later finished job (``DONE``), completed step (``STEP_ADVANCED``), or
        verified ``ok`` attempt clears the mark: the silence was a bad hour,
        not the model. Without this a model that finished three jobs or several
        multi-step commits in a row was still tried last all day (Dec 2026).
        """
        # Event stamps are wall-clock (Store.append_event), so the window is too.
        since = epoch_to_iso(time.time() - SILENT_MEMORY_S)
        rows = self.store.fetchall(
            "SELECT type, created_at, payload_json FROM job_events "
            "WHERE type IN ('SILENT_ROUTE', 'DONE', 'STEP_ADVANCED') "
            "AND created_at>=? ORDER BY created_at, rowid",
            (since,),
        )
        silent_at: dict[str, str] = {}
        for row in rows:
            try:
                native_id = json.loads(row["payload_json"] or "{}").get("native_id")
            except (TypeError, ValueError):
                continue
            if not native_id:
                continue
            key = str(native_id)
            if row["type"] == "SILENT_ROUTE":
                silent_at[key] = str(row["created_at"] or "")
            else:
                silent_at.pop(key, None)
        if silent_at:
            marks = ",".join("?" for _ in silent_at)
            ok_rows = self.store.fetchall(
                "SELECT r.native_id, MAX(a.ended_at) AS last_ok "
                "FROM attempts a JOIN routes r ON r.id = a.route_id "
                f"WHERE a.error_class='ok' AND a.ended_at IS NOT NULL "
                f"AND a.ended_at>=? AND r.native_id IN ({marks}) "
                "GROUP BY r.native_id",
                (since, *sorted(silent_at)),
            )
            for row in ok_rows:
                key = str(row["native_id"] or "")
                last_ok = str(row["last_ok"] or "")
                if key in silent_at and last_ok and iso_to_epoch(last_ok) > iso_to_epoch(silent_at[key]):
                    silent_at.pop(key, None)
        return set(silent_at)

    def _recently_slow(self) -> set[str]:
        """Models that made a job wait: twice within a day, or once within ``SLOW_MEMORY_S``.

        A finished job does not clear this, unlike silence: a slow model does finish, hours later.
        """
        now = time.time()
        rows = self.store.fetchall(
            "SELECT created_at, payload_json FROM job_events WHERE type='SLOW_ROUTE' AND created_at>=?",
            (epoch_to_iso(now - SILENT_MEMORY_S),),
        )
        lately = epoch_to_iso(now - SLOW_MEMORY_S)
        times: dict[str, int] = {}
        for row in rows:
            try:
                native_id = json.loads(row["payload_json"] or "{}").get("native_id")
            except (TypeError, ValueError):
                continue
            if native_id:
                times[str(native_id)] = times.get(str(native_id), 0) + (2 if row["created_at"] >= lately else 1)
        return {native_id for native_id, count in times.items() if count >= 2}

    def _rarely_finishing(self) -> set[str]:
        """Models that keep ending a job without finished work.

        One free model failed the finish check 94 times in eight hours and was
        still tried first by the next job (Dec 2026). A model that finishes
        most of its jobs is never listed for one bad stretch.
        """
        rows = self.store.fetchall(
            "SELECT type, payload_json FROM job_events WHERE type IN ('ROUTE_FALLTHROUGH', 'DONE') "
            "AND created_at>=? ORDER BY created_at, rowid",
            (epoch_to_iso(time.time() - SILENT_MEMORY_S),),
        )
        history: dict[str, list[bool]] = {}
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                continue
            finished = row["type"] == "DONE"
            if payload.get("native_id") and (finished or payload.get("classification") == "verification_failed"):
                history.setdefault(str(payload["native_id"]), []).append(finished)
        return {
            native_id for native_id, ends in history.items()
            if len(ends) >= UNFINISHED_STREAK
            and not any(ends[-UNFINISHED_STREAK:])
            and sum(ends) * 2 < len(ends)
        }

    def _recently_looping(self) -> set[str]:
        """Models that keep ending jobs in a tool-call loop.

        Combines live 24h looping fallthrough streaks (for immediate mid-wave
        protection) with the 7-day scoring ``loop_record`` demotion set so
        balanced local fallback also treats chronic loopers as demoted tail
        routes.
        """
        demoted: set[str] = set()
        rows = self.store.fetchall(
            "SELECT type, payload_json FROM job_events WHERE type IN ('ROUTE_FALLTHROUGH', 'DONE') "
            "AND created_at>=? ORDER BY created_at, rowid",
            (epoch_to_iso(time.time() - SILENT_MEMORY_S),),
        )
        history: dict[str, list[bool]] = {}
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                continue
            finished = row["type"] == "DONE"
            if payload.get("native_id") and (finished or payload.get("classification") == "looping"):
                history.setdefault(str(payload["native_id"]), []).append(finished)
        for native_id, ends in history.items():
            if (
                len(ends) >= LOOP_DEMOTE_STREAK
                and not any(ends[-LOOP_DEMOTE_STREAK:])
                and sum(ends) * 2 <= len(ends)
            ):
                demoted.add(native_id)
        records = loop_record(self.store)
        demoted_route_ids = {rid for rid, rec in records.items() if rec.demoted}
        if demoted_route_ids:
            marks = ",".join("?" for _ in demoted_route_ids)
            for row in self.store.fetchall(
                f"SELECT native_id FROM routes WHERE id IN ({marks})",
                tuple(sorted(demoted_route_ids)),
            ):
                if row["native_id"]:
                    demoted.add(str(row["native_id"]))
        return demoted

    def _demote_silent_routes(self, job_id: str, plan: list[PlanEntry], keep: str | None = None) -> list[PlanEntry]:
        """The plan with recently silent routes moved last, order otherwise kept.

        ``keep`` is the model the job asked for by name: that is a deliberate
        choice and stays first. Demoting it put a job on the slowest route
        instead (Dec 2026: a model silent once 19 hours earlier lost a job
        that then sat 30 minutes on a slow one).
        """
        for reason, models in (
            ("slow at its steps lately", self._recently_slow() - {keep}),
            ("rarely finishes a job", self._rarely_finishing() - {keep}),
            ("keeps looping on recent jobs", self._recently_looping() - {keep}),
            ("silent on a recent job", self._recently_silent() - {keep}),
        ):
            late = [entry for entry in plan if entry.native_id in models]
            if not late:
                continue
            self.emit(job_id, "ROUTES_DEMOTED", {"native_ids": [entry.native_id for entry in late], "reason": reason})
            plan = [entry for entry in plan if entry.native_id not in models] + late
        return plan

    # -------------------------------------------------------------- attempts
    def _was_resumed_after_restart(self, job_id: str) -> bool:
        """Check if this job was resumed after a curator/server restart."""
        row = self.store.fetchone(
            "SELECT 1 FROM job_events WHERE job_id=? AND type='RESUMED' "
            "AND json_extract(payload_json, '$.reason') = 'curator restarted'"
            " ORDER BY created_at DESC LIMIT 1",
            (job_id,),
        )
        return row is not None

    def _has_forgiven_transport_retry(self, job_id: str) -> bool:
        """Check if this job has already had a forgiven transport retry after restart."""
        row = self.store.fetchone(
            "SELECT 1 FROM job_events WHERE job_id=? AND type='TRANSPORT_RETRY' "
            "AND json_extract(payload_json, '$.forgiven') = 1 "
            "ORDER BY created_at DESC LIMIT 1",
            (job_id,),
        )
        return row is not None

    def _is_server_restart_transport(self, outcome: AttemptOutcome) -> bool:
        """True when the opencode server process is gone (a restart incident)."""
        detail = str(getattr(outcome.terminal, "detail", "") or "")
        lowered = detail.lower()
        if "background service is unresponsive" in lowered:
            return True
        try:
            from .harness import _process_alive, _read_service_json, _service_pid

            service = _read_service_json()
            pid = _service_pid(service) if service else None
            return service is not None and not _process_alive(pid)
        except Exception:
            return False

    def _recover_server_restart_once(self, job_id: str) -> bool:
        """Bring the server back and emit one SERVER_RESTARTED event for the incident.

        Returns True only when the server was actually restarted and came back
        healthy; False when the PID was already alive-but-unresponsive or restart
        failed so the caller bounds retries and pauses instead of spinning at 0ms.
        """
        from .harness import _process_alive, _read_service_json, _service_pid, ensure_opencode_server

        with self._server_restart_lock:
            service = _read_service_json()
            pid = _service_pid(service) if service else None
            if service and _process_alive(pid):
                return False
            now = self.clock()
            if now - self._server_restart_noted_at < 30.0:
                return bool(ensure_opencode_server(timeout_s=15.0))
            rows = self.store.fetchall(
                "SELECT COUNT(*) AS n FROM jobs WHERE state IN ('running','dispatching','awaiting_review')"
            )
            affected = int((rows[0]["n"] if rows else 0) or 0)
            ok = bool(ensure_opencode_server(timeout_s=15.0))
            self._server_restart_noted_at = self.clock()
            self.emit(job_id, "SERVER_RESTARTED", {"jobs": affected})
            return ok

    def _cutoff_command_for(self, session_id: str, worktree: str) -> str:
        if not session_id:
            return ""
        getter = getattr(self.harness, "last_cutoff_command", None)
        if getter is None:
            return ""
        try:
            return str(getter(session_id, cwd=worktree) or "")
        except Exception:
            return ""

    def _supervise_attempt(
        self,
        job: dict[str, Any],
        entry: PlanEntry,
        *,
        continue_session: str = "",
        fixup_reasons: list[str] | None = None,
        continue_why: str = "",
    ) -> AttemptOutcome:
        """Launch one attempt and watch it: a stall restarts the same model.

        One session per job: every launch continues the job's newest session,
        whichever model wrote it and whatever ended it. ``_session_for`` names
        the few cases in which a new one is allowed.
        """
        brief_path = job.get("brief_path") or ""
        report_path = worker_report_path(job)
        _exclude_from_git(job.get("worktree") or "", REPORT_DIR)
        _exclude_from_git(job.get("worktree") or "", brief_path)
        watchdog = StallWatchdog(
            self.harness,
            self.clock,
            stall_secs=self.config.stall_secs,
            tool_max_secs=self.config.tool_max_secs,
            reasoning_max_secs=self.config.max_reasoning_only_s,
        )
        verify_fixups = 0
        clarify_fixups = 0
        loop_steer = ""
        nudge = ""
        go_on = ""
        while True:
            resume = entry.stall_restarts > 0 or entry.transport_retries > 0
            earlier = self.store.fetchone("SELECT COUNT(*) AS n FROM attempts WHERE job_id=?", (job["id"],))
            had_attempts = bool(earlier and earlier["n"])
            carried, new_because = self._session_for(job, entry, continue_session)
            continue_session = ""
            notes = self._write_notes(job, carried)
            watchdog.baseline = message_fingerprint(watchdog.read_message(carried, job["worktree"])) if carried else ""
            prompt = self._prompt(brief_path, resume=resume or had_attempts, continued=bool(carried), report_path=str(report_path),
                                  fixup_reasons=fixup_reasons, fixup_in_session=bool(carried),
                                  loop_steer=loop_steer, nudge=nudge, go_on=go_on, continued_why=continue_why,
                                  follow_up=bool(carried) and not had_attempts, job=job)
            if notes:
                prompt += notes_reminder(notes)
            if not carried:
                # A session that goes on has read them already.
                prompt += job_lessons(self.store, job, brief_path)
            if carried:
                self.emit(job["id"], "SESSION_CARRIED",
                          {"session_id": carried, "native_id": entry.native_id, "why": continue_why})
            elif had_attempts or notes:
                self.emit(job["id"], "SESSION_NEW",
                          {"native_id": entry.native_id, "reason": new_because, "notes": str(notes or "")})
            continue_why = ""
            fixup_reasons = None
            loop_steer = ""
            nudge = ""
            go_on = ""
            state = AttemptState(attempt_id=new_id("att"), entry=entry, started_at=self.clock(), prompt=prompt,
                                 continue_session_id=carried,
                                 requested_native_id=self._requested_native_id_by_job.get(str(job["id"])))
            entry.attempt_numbers += 1
            # Parallel jobs each bind their own launcher (worktree log path);
            # the shared default serves inline runs that install none.
            launcher = self._job_launchers.get(str(job["id"])) or self.launcher
            try:
                handle = launcher(entry, prompt, resume, state)
            except RuntimeError as exc:
                # The harness refused to launch: its CLI is not installed or
                # not signed in. Record the plain message and hand the job to
                # another harness instead of ending it with an uncaught
                # exception.
                message = str(exc) or "unavailable"
                # Release before emitting HARNESS_UNAVAILABLE so the route lease is
                # freed before we report the refusal; the per-route finally below
                # also calls release but entry.lease is already None, so it is harmless.
                self.router.release(entry)
                self.emit(
                    job["id"],
                    "HARNESS_UNAVAILABLE",
                    {"native_id": entry.native_id, "why": message},
                )
                return AttemptOutcome(
                    exit_code=-1,
                    terminal=TerminalResult(
                        ok=False,
                        error_class="unavailable",
                        detail=message,
                        evidence={},
                    ),
                )
            state.handle = handle
            self._record_attempt(job, state)
            self.emit(
                job["id"],
                "ATTEMPT_STARTED",
                {
                    "attempt_id": state.attempt_id,
                    "native_id": entry.native_id,
                    "resume": resume,
                    "continued_session": carried,
                    "transport_retry": entry.transport_retries,
                    "stall_restart": entry.stall_restarts,
                },
            )
            restart, stall_exhausted = self._watch_attempt(job, state, watchdog)
            if not state.session_id:
                state.session_id = self._resolve_session(job["worktree"], state)
                if state.session_id:
                    self.store.execute(
                        "UPDATE attempts SET session_id=? WHERE id=?",
                        (state.session_id, state.attempt_id),
                    )
                    self.store.execute(
                        "INSERT OR REPLACE INTO sessions (id, attempt_id, harness, harness_session_id,"
                        " directory, last_progress_at, progress_fingerprint, state, deleted_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            f"sess_{state.session_id}",
                            state.attempt_id,
                            str(job.get("harness") or "opencode"),
                            state.session_id,
                            job["worktree"],
                            utc_now_iso(),
                            "",
                            "active",
                            None,
                        ),
                    )
            if state.session_id:
                # The session a same-route retry must quiesce before relaunching.
                entry.last_session_id = state.session_id
                entry.last_worktree = job["worktree"]
                self._last_session_by_job[(str(job["id"]), entry.route_id)] = (state.session_id, job["worktree"])
                self._last_session[entry.route_id] = (state.session_id, job["worktree"])
            exit_code = self._exit_code(handle)
            with self._keep_leases_alive(job["id"], entry.lease):
                outcome = self._terminal_result(job, state, exit_code, report_path)
            error_class = outcome.terminal.error_class or ("ok" if outcome.terminal.ok else "unknown")
            if stall_exhausted and state.slow_route:
                error_class = "slow_first_word"
            elif stall_exhausted and state.reasoning_loop:
                error_class = "reasoning_loop"
            elif restart and state.loop_note:
                error_class = "looping"
            elif state.hit_runtime_cap:
                error_class = "runtime_cap"
            self._close_attempt(job, state, exit_code, error_class)
            if restart and state.nudge_note:
                entry.nudges += 1
                self.emit(job["id"], "NUDGED",
                          {"native_id": entry.native_id, "nudge": entry.nudges, "why": state.nudge_note})
                continue_session = self._continue_session_bounded(job["id"], state.session_id, state.nudge_note)
                if not continue_session:
                    nudge = ""
                    loop_steer = ""
                    go_on = ""
                    continue_why = "the session kept stopping on the same note, so a fresh session starts"
                else:
                    nudge = state.nudge_note
                watchdog.reset()
                continue
            if restart and state.loop_note:
                looping_call = state.loop_note.rsplit(" (run ", 1)[0]
                # Told once and doing the very same thing again: another warning only costs
                # more time (Dec 2026: 56 loops, nine hours), the next model goes on.
                if entry.loop_steers < MAX_LOOP_STEERS and looping_call != entry.looping_call:
                    entry.looping_call = looping_call
                    # Tell the same session what it keeps doing, and go on there.
                    entry.loop_steers += 1
                    self.emit(job["id"], "LOOP_STEERED",
                              {"native_id": entry.native_id, "steer": entry.loop_steers, "call": state.loop_note})
                    continue_session = self._continue_session_bounded(job["id"], state.session_id, state.loop_note)
                    if not continue_session:
                        loop_steer = ""
                        nudge = ""
                        go_on = ""
                        continue_why = "the session kept looping on the same step, so a fresh session starts"
                    else:
                        loop_steer = state.loop_note
                    watchdog.reset()
                    continue
                size = self._session_size(job, state.session_id)
                copy, _why = self._smaller_copy(job, entry, state.session_id, size)
                if copy == state.session_id:
                    copy = ""
                return AttemptOutcome(
                    exit_code=exit_code,
                    terminal=TerminalResult(
                        ok=False,
                        error_class="looping",
                        detail=f"still looping after {entry.loop_steers} warnings: {state.loop_note}",
                        evidence={"session_id": copy, "full_session_id": state.session_id},
                    ),
                )
            if restart:
                continue_session = self._continue_session_bounded(job["id"], state.session_id, "nothing happened for several minutes, so the supervisor restarted you")
                if not continue_session:
                    continue_why = "the session kept stalling on the same work, so a fresh session starts"
                else:
                    continue_why = "nothing happened for several minutes, so the supervisor restarted you"
                watchdog.reset()
                continue
            reasons = list(outcome.terminal.evidence.get("reasons") or [])
            has_commits = bool(self.git(job["worktree"]).commits_since(job.get("base_sha")))
            can_fixup = (
                (has_commits and verify_fixups < MAX_VERIFY_FIXUPS)
                or (not has_commits and clarify_fixups < 4)
            )
            if (
                not stall_exhausted
                and outcome.terminal.error_class == "verification_failed"
                and state.session_id
                and can_fixup
            ):
                # If the model committed work, tell it what failed verification.
                # If it stopped cleanly without committing (e.g. freepi ad prompt
                # or duckai asking a clarifying question), push once in-session
                # to ignore ads/questions and carry out the brief directly.
                if has_commits:
                    verify_fixups += 1
                    fixup_num = verify_fixups
                else:
                    clarify_fixups += 1
                    fixup_num = clarify_fixups
                    question = closing_question(log_tail(state.log_path))
                    if question:
                        self.emit(
                            job["id"], "QUESTION_ANSWERED",
                            {"native_id": entry.native_id, "question": question,
                             "answer": "go with your own recommendation"},
                        )
                    go_on = go_on_prompt(brief_path, question)
                self.emit(
                    job["id"],
                    "VERIFY_FIXUP",
                    {"native_id": entry.native_id, "fixup": fixup_num, "reasons": reasons},
                )
                continue_session = self._continue_session_bounded(job["id"], state.session_id, "verification failed on the same commit")
                if not continue_session:
                    fixup_reasons = None
                    go_on = ""
                    continue_why = "the session kept failing verification, so a fresh session starts"
                elif has_commits:
                    fixup_reasons = reasons
                watchdog.reset()
                continue
            if stall_exhausted and state.limit_text:
                limit = classify_output(state.limit_text, 1)
                return AttemptOutcome(
                    exit_code=exit_code,
                    terminal=TerminalResult(
                        ok=False,
                        error_class=limit.state,
                        detail=limit.sanitized_error,
                        evidence={"session_id": state.session_id},
                    ),
                )
            if stall_exhausted:
                if state.slow_route:
                    # Slow first word on a queued route: fall through without counting
                    # against attempt or fallthrough limits; route is already cooled.
                    state.slow_route = False  # Reset for next attempt
                    return AttemptOutcome(
                        exit_code=exit_code,
                        terminal=TerminalResult(
                            ok=False,
                            error_class="slow_first_word",
                            detail="slow first word on queued route, rotating to next available",
                            evidence={"session_id": state.session_id},
                        ),
                    )
                # Two fresh restarts on this model already happened: fall
                # through to the next route with evidence.
                return AttemptOutcome(
                    exit_code=exit_code,
                    terminal=TerminalResult(
                        ok=False,
                        error_class="stalled_exhausted",
                        detail="stall restarts exhausted on this route",
                        evidence={"session_id": state.session_id},
                    ),
                )
            return outcome

    def _halt_attempt(self, job: dict[str, Any], state: AttemptState, handle: Any) -> bool:
        """Interrupt the attempt's session and wait for it to stop writing.

        Returns True once the worktree is writer-free: the interrupted session
        is no longer a writer, or it is this job's own / pre-flight-stopped
        session (which are never counted as writers).
        """
        worktree = job["worktree"]
        if state.session_id:
            self.harness.interrupt_session(state.session_id, cwd=worktree)
        if handle is not None:
            handle.terminate()
        return self._settle_interrupted(job, state, handle)

    def _emit_job_watchdog(
        self,
        job_id: str,
        worktree: str,
        state: AttemptState,
        action: str,
        *,
        last_commit_at: float | None,
        last_worktree_edit_at: float | None,
        last_log_at: float | None,
        last_progress_at: float | None,
        now: float,
    ) -> None:
        """Record structured JOB_WATCHDOG evidence for a stall/nudge/cap decision."""
        self.emit(
            job_id,
            "JOB_WATCHDOG",
            {
                "session_id": state.session_id,
                "native_id": state.entry.native_id,
                "worktree": worktree,
                "action": action,
                "last_commit_at": epoch_to_iso(last_commit_at) if last_commit_at else None,
                "last_worktree_edit_at": epoch_to_iso(last_worktree_edit_at) if last_worktree_edit_at else None,
                "last_log_at": epoch_to_iso(last_log_at) if last_log_at else None,
                "last_progress_at": epoch_to_iso(last_progress_at) if last_progress_at else None,
                "run_s": round(now - state.started_at, 1),
            },
        )

    def _watch_attempt(
        self,
        job: dict[str, Any],
        state: AttemptState,
        watchdog: StallWatchdog,
    ) -> tuple[bool, bool]:
        """Poll watchdog iterations until the process exits or a stall is confirmed.

        Returns ``(restart, stall_exhausted)``: a confirmed stall with restart
        budget left relaunches the same model in a fresh session, a confirmed
        stall after two fresh restarts falls through, and a finished process
        returns to the caller for completion verification.
        """
        worktree = job["worktree"]
        job_id = job["id"]
        started = state.started_at
        last_heartbeat = started
        last_head = self.git(worktree).head()
        idle_emitted = False
        last_loop_check = started
        last_progress = started
        last_commit_at: float | None = None
        last_worktree_edit_at: float | None = None
        last_log_at: float | None = None
        last_tool_at = 0.0
        # Seed with the attempt's starting state so oscillation back to it
        # is recognized as not-new progress.
        def _excludes() -> set[str]:
            excludes: set[str] = set()
            if state.log_path:
                try:
                    rel = str(Path(state.log_path).resolve().relative_to(Path(worktree).resolve()))
                except Exception:
                    rel = ""
                if rel and rel != ".":
                    excludes.add(rel)
            return excludes

        def _fp() -> str:
            return self.git(worktree).worktree_fingerprint(exclude=_excludes())

        seen_fingerprints: set[str] = {_fp()}
        last_mtime_seen: float | None = None
        has_novel_edit = False
        while True:
            handle = state.handle
            if job_id in self.maintenance_stopping:
                if state.session_id:
                    with contextlib.suppress(Exception):
                        self.harness.interrupt_session(state.session_id, cwd=worktree)
                if handle is not None:
                    handle.terminate()
                # Do not mark cancelled and do not count as failure/try outcome.
                self._close_attempt(job, state, -1, "maintenance_stop")
                raise MaintenanceStop(job_id)
            if self._cancel_requested(job_id):
                if state.session_id:
                    self.harness.interrupt_session(state.session_id, cwd=worktree)
                if handle is not None:
                    handle.terminate()
                self._close_attempt(job, state, -1, "cancelled")
                raise JobCancelled(job_id)
            if handle is not None and handle.poll() is not None:
                if not state.session_id:
                    state.session_id = self._resolve_session(worktree, state)
                    if state.session_id:
                        self.store.execute(
                            "UPDATE attempts SET session_id=? WHERE id=?",
                            (state.session_id, state.attempt_id),
                        )
                        self.store.execute(
                            "INSERT OR REPLACE INTO sessions (id, attempt_id, harness, harness_session_id,"
                            " directory, last_progress_at, progress_fingerprint, state, deleted_at)"
                            " VALUES (?,?,?,?,?,?,?,?,?)",
                            (
                                f"sess_{state.session_id}",
                                state.attempt_id,
                                str(job.get("harness") or "opencode"),
                                state.session_id,
                                worktree,
                                utc_now_iso(),
                                "",
                                "active",
                                None,
                            ),
                        )
                return False, False
            now = self.clock()
            cap = self.config.max_runtime_s
            # ``last_progress`` moves only with a commit or a net-new edit, never with log chatter.
            still_working = last_progress > started and now - last_progress < RUNTIME_PROGRESS_S
            if cap is not None and now - started >= (cap * RUNTIME_HARD_FACTOR if still_working else cap):
                # Safety cap: an infinite loop cannot run forever even if it
                # keeps writing log chatter. Halt the attempt and rotate routes.
                self._emit_job_watchdog(
                    job_id,
                    worktree,
                    state,
                    "runtime_cap",
                    last_commit_at=last_commit_at,
                    last_worktree_edit_at=last_worktree_edit_at,
                    last_log_at=last_log_at,
                    last_progress_at=last_progress,
                    now=now,
                )
                state.hit_runtime_cap = True
                if not self._halt_attempt(job, state, handle):
                    raise WriterSurvived(job_id)
                return False, True
            if not state.session_id:
                state.session_id = self._resolve_session(worktree, state)
                if state.session_id:
                    # The attempt owns this session: record it for the
                    # evidence trail and so its own sweep can find it.
                    self.store.execute(
                        "UPDATE attempts SET session_id=? WHERE id=?",
                        (state.session_id, state.attempt_id),
                    )
                    self.store.execute(
                        "INSERT OR REPLACE INTO sessions (id, attempt_id, harness, harness_session_id,"
                        " directory, last_progress_at, progress_fingerprint, state, deleted_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            f"sess_{state.session_id}",
                            state.attempt_id,
                            str(job.get("harness") or "opencode"),
                            state.session_id,
                            worktree,
                            utc_now_iso(),
                            "",
                            "active",
                            None,
                        ),
                    )
            if state.session_id and not state.slow_route:
                # Slow-first-word probe: rotate only when another free route can take over.
                # Never applies to local models or to a route the submitter named.
                is_local_route = str(state.entry.route.get("privacy_class") or "") == "local"
                requested = state.requested_native_id
                is_named_route = bool(requested) and state.entry.native_id == requested
                if not is_local_route and not is_named_route:
                    slow_first_word_threshold = self.config.slow_first_word_s
                    try:
                        messages = self.harness.recent_messages(state.session_id, cwd=worktree, limit=20)
                        slow_count, wait1, wait2 = steps_slow_first_word(
                            messages, now, slow_first_word_threshold, since=state.started_at)
                        state.queued_first_word = slow_count >= 2
                        usual = steady_first_word_s(messages, now, since=state.started_at)
                        if slow_count == 2 or usual > self.config.steady_first_word_s:
                            plan = self._plans.get(job_id, [])
                            has_other = any(
                                other.route_id != state.entry.route_id
                                and other.status == "pending"
                                and not other.is_cooling(now)
                                for other in plan
                            )
                            if has_other:
                                state.slow_route = True
                                self.emit(
                                    job_id,
                                    "SLOW_ROUTE",
                                    {
                                        "native_id": state.entry.native_id,
                                        "session_id": state.session_id,
                                        "wait1_s": round(wait1, 1),
                                        "wait2_s": round(wait2, 1),
                                        "usual_wait_s": round(usual, 1),
                                        "threshold_s": slow_first_word_threshold,
                                    },
                                )
                                self.harness.interrupt_session(state.session_id, cwd=worktree)
                                if handle is not None:
                                    handle.terminate()
                                self._cool_route(job_id, state.entry, 900.0)
                                return False, True
                            # No other route: stay put and suppress nudges while queued.
                    except Exception as err:
                        self.emit(
                            job_id,
                            "SLOW_ROUTE_PROBE_ERROR",
                            {
                                "native_id": state.entry.native_id,
                                "session_id": state.session_id,
                                "error": sanitize_error(str(err)),
                            },
                        )
                else:
                    state.queued_first_word = False

                decision = watchdog.evaluate(state.session_id, worktree)
                if now - watchdog.last_change >= PROVIDER_WAIT_S:
                    waiting = provider_wait(self._last_message(job_id, state), now)
                    if waiting:
                        state.limit_text = waiting
                        self.emit(
                            job_id,
                            "PROVIDER_LIMIT_SEEN",
                            {"native_id": state.entry.native_id, "session_id": state.session_id,
                             "quiet_s": now - watchdog.last_change, "message": sanitize_error(waiting)},
                        )
                        if not self._halt_attempt(job, state, handle):
                            raise WriterSurvived(job_id)
                        return False, True
                if decision is WatchDecision.PROGRESS:
                    pass
                elif decision is WatchDecision.EXEMPT_TOOL:
                    last_tool_at = now
                    self._note_once(
                        job_id,
                        state.session_id,
                        "long tool running, not a stall",
                        {
                            "quiet_s": now - watchdog.last_change,
                            "tool_secs": running_shell_tool_secs(self._last_message(job_id, state), now),
                            "background_shell_secs": watchdog.last_background_secs,
                        },
                    )
                elif decision is WatchDecision.CHECK:
                    diagnosis = watchdog.diagnosis()
                    self.emit(
                        job_id,
                        "STALL_CHECK",
                        {
                            "session_id": state.session_id,
                            "quiet_s": diagnosis.quiet_s if diagnosis else watchdog.stall_secs,
                            "fingerprint": diagnosis.fingerprint if diagnosis else "",
                            "worktree": worktree,
                            "evidence": diagnosis.as_dict() if diagnosis else {},
                        },
                        dedupe=f"stall_check:{job_id}:{state.session_id}:{int(started)}",
                    )
                elif decision is WatchDecision.STALL:
                    diagnosis = watchdog.diagnosis()
                    self.emit(
                        job_id,
                        "STALLED",
                        {
                            "session_id": state.session_id,
                            "native_id": state.entry.native_id,
                            "quiet_s": diagnosis.quiet_s if diagnosis else watchdog.stall_secs,
                            "worktree": worktree,
                            "evidence": diagnosis.as_dict() if diagnosis else {},
                        },
                        dedupe=f"stalled:{job_id}:{state.session_id}:{int(started)}",
                    )
                    self._emit_job_watchdog(
                        job_id,
                        worktree,
                        state,
                        "stall",
                        last_commit_at=last_commit_at,
                        last_worktree_edit_at=last_worktree_edit_at,
                        last_log_at=last_log_at,
                        last_progress_at=last_progress,
                        now=now,
                    )
                    # Interrupt the session by ID first, then the client:
                    # killing the client alone leaves the server session alive.
                    if not self._halt_attempt(job, state, handle):
                        raise WriterSurvived(job_id)
                    if watchdog.reasoning_loop:
                        # A single uninterrupted reasoning-only turn exceeded its
                        # ceiling without emitting text or a tool call. Move on
                        # to the next model instead of burning restarts on the loop.
                        state.reasoning_loop = True
                        ev = diagnosis.evidence if diagnosis else {}
                        self.emit(
                            job_id,
                            "REASONING_LOOP",
                            {
                                "native_id": state.entry.native_id,
                                "session_id": state.session_id,
                                "reasoning_only_secs": ev.get("reasoning_only_secs", self.config.max_reasoning_only_s),
                            },
                        )
                        return False, True
                    if watchdog.frozen_after_first_token:
                        # The model started answering but then went silent with no
                        # tool running. Count it as slow for this model and move on
                        # to the next model in the same session. No 900s cool-down:
                        # one frozen answer is counted as slow; repeated slowness is
                        # what puts a model behind the quick ones.
                        state.slow_route = True
                        self.emit(
                            job_id,
                            "SLOW_ROUTE",
                            {
                                "native_id": state.entry.native_id,
                                "session_id": state.session_id,
                                "reason": "frozen_after_first_token",
                                "quiet_s": round(diagnosis.quiet_s, 1) if diagnosis else 0,
                            },
                        )
                        return False, True
                    if not watchdog.saw_output:
                        # The model never produced a word: a provider that
                        # accepts the request and never streams. A restart
                        # waits out the same window again, twice (Dec 2026:
                        # 18 minutes per dead route), so move on now.
                        self.emit(
                            job_id,
                            "SILENT_ROUTE",
                            {"native_id": state.entry.native_id, "session_id": state.session_id},
                        )
                        return False, True
                    if state.entry.stall_restarts < self.config.max_stall_restarts:
                        state.entry.stall_restarts += 1
                        self.emit(
                            job_id,
                            "RESTARTED",
                            {
                                "native_id": state.entry.native_id,
                                "restart": state.entry.stall_restarts,
                                "session_id": state.session_id,
                                "worktree": worktree,
                            },
                        )
                        return True, False
                    self.emit(
                        job_id,
                        "FALLTHROUGH_AFTER_STALL",
                        {"native_id": state.entry.native_id, "session_id": state.session_id},
                    )
                    return False, True
            if state.session_id and now - last_loop_check >= LOOP_CHECK_S:
                last_loop_check = now
                loop = self._find_loop(job_id, state)
                if loop is not None:
                    call, count = loop
                    self.emit(
                        job_id,
                        "LOOP_DETECTED",
                        {"native_id": state.entry.native_id, "session_id": state.session_id,
                         "call": call[:300], "count": count},
                    )
                    self.harness.interrupt_session(state.session_id, cwd=worktree)
                    if handle is not None:
                        handle.terminate()
                    state.loop_note = f"{call[:300]} (run {count} times with the same result)"
                    return True, False
            head = self.git(worktree).head()
            if head and head != last_head:
                git = self.git(worktree)
                base_sha = str(job.get("base_sha") or "").strip()
                # Only a genuine new job commit earns a COMMIT event. A worker
                # that resets or checks out the job's own base (or anywhere not
                # ahead of it) moved HEAD without committing: record nothing.
                ahead_of_base = head != base_sha and (
                    not base_sha or git.is_ancestor(base_sha, head)
                )
                if ahead_of_base:
                    subject = self._head_subject(worktree)
                    self.emit(
                        job_id,
                        "COMMIT",
                        {"worktree": worktree, "sha": head, "subject": subject, "ahead_of_base": True},
                        dedupe=f"commit:{job_id}:{head}",
                    )
                    idle_emitted = False
                    last_progress = now
                    last_commit_at = now
                # Keep last_head in sync even when HEAD moved without a commit,
                # so a later real commit is still detected.
                last_head = head
                seen_fingerprints.add(_fp())
            mtime = self.git(worktree).newest_change_mtime(exclude=_excludes())
            if mtime is not None and mtime != last_mtime_seen:
                last_mtime_seen = mtime
                fingerprint = _fp()
                if fingerprint not in seen_fingerprints:
                    seen_fingerprints.add(fingerprint)
                    last_progress = now
                    last_worktree_edit_at = now
                    has_novel_edit = True
            if state.log_path:
                try:
                    log_mtime = Path(state.log_path).stat().st_mtime
                except OSError:
                    log_mtime = None
                if log_mtime is not None:
                    last_log_at = log_mtime

            # Check if job kind is exempt from no-progress termination
            job_kind = job.get("kind", "")
            is_exempt_kind = job_kind in NO_PROGRESS_EXEMPT_KINDS

            # Determine the applicable no-progress limit:
            # - First novel edit/commit: use first_edit_grace_s (default 20 min)
            # - Subsequent gaps after novel edit: use subsequent_gap_s (default 10 min)
            # - Exempt kinds: no limit (skip no-progress entirely)
            # Track novel edits separately from any edit (oscillating edits don't count)
            has_first_novel_edit = last_commit_at is not None or has_novel_edit
            if is_exempt_kind:
                no_progress_limit = float("inf")
            elif has_first_novel_edit:
                no_progress_limit = self.config.subsequent_gap_s
            else:
                no_progress_limit = self.config.first_edit_grace_s

            if (
                state.session_id
                and now - last_progress >= no_progress_limit
                and state.entry.nudges < MAX_NUDGES
                and not state.queued_first_word
                and not self._busy_with_tool(job_id, state, now)
                and not (
                    self._streaming(state, now)
                    and now - last_progress < no_progress_limit + NUDGE_STREAMING_GRACE_S
                )
            ):
                minutes = int((now - last_progress) // 60)
                self.emit(
                    job_id,
                    "NO_PROGRESS",
                    {
                        "native_id": state.entry.native_id,
                        "session_id": state.session_id,
                        "minutes": minutes,
                        "job_kind": job_kind,
                        "is_exempt": is_exempt_kind,
                        "limit_used": "exempt" if is_exempt_kind else ("first_edit_grace" if not has_first_novel_edit else "subsequent_gap"),
                    },
                )
                self._emit_job_watchdog(
                    job_id,
                    worktree,
                    state,
                    "nudge",
                    last_commit_at=last_commit_at,
                    last_worktree_edit_at=last_worktree_edit_at,
                    last_log_at=last_log_at,
                    last_progress_at=last_progress,
                    now=now,
                )
                self.harness.interrupt_session(state.session_id, cwd=worktree)
                if handle is not None:
                    handle.terminate()
                state.nudge_note = f"{minutes} minutes without changing a file or making a commit (kind={job_kind})"
                return True, False

            # No-progress termination: after no_progress_terminate_s seconds with no
            # file change AND no commit, terminate the attempt and fall through to a
            # stronger route. The work on disk is preserved for the next attempt.
            # Skip for exempt job kinds.
            last_change_at = max(
                (t for t in (last_commit_at, last_worktree_edit_at) if t is not None),
                default=None,
            )
            still_streaming_grace = (
                self._streaming(state, now)
                and now - started < self.config.first_edit_grace_s + NUDGE_STREAMING_GRACE_S
            )
            stalled_after_change = (
                last_change_at is not None
                and now - last_change_at >= self.config.no_progress_terminate_s
            )
            stalled_without_change = (
                last_change_at is None
                and not still_streaming_grace
                and (
                    now - started >= self.config.first_edit_grace_s + self.config.no_progress_terminate_s
                    or (
                        state.entry.nudges >= MAX_NUDGES
                        and now - last_progress >= self.config.no_progress_terminate_s
                    )
                )
            )
            if (
                not is_exempt_kind
                and state.session_id
                and not state.queued_first_word
                and (stalled_after_change or stalled_without_change)
                and not self._busy_with_tool(job_id, state, now)
            ):
                ref_at = last_change_at if last_change_at is not None else started
                minutes = int((now - ref_at) // 60)
                self.emit(
                    job_id,
                    "NO_PROGRESS_TERMINATE",
                    {
                        "native_id": state.entry.native_id,
                        "session_id": state.session_id,
                        "minutes": minutes,
                        "last_commit_at": epoch_to_iso(last_commit_at) if last_commit_at is not None else None,
                        "last_worktree_edit_at": (
                            epoch_to_iso(last_worktree_edit_at) if last_worktree_edit_at is not None else None
                        ),
                        "job_kind": job_kind,
                    },
                )
                self._emit_job_watchdog(
                    job_id,
                    worktree,
                    state,
                    "no_progress_terminate",
                    last_commit_at=last_commit_at,
                    last_worktree_edit_at=last_worktree_edit_at,
                    last_log_at=last_log_at,
                    last_progress_at=last_progress,
                    now=now,
                )
                self.harness.interrupt_session(state.session_id, cwd=worktree)
                if handle is not None:
                    handle.terminate()
                # Mark as no-progress terminated so _terminal_result can classify it
                state.no_progress_terminated = True
                state.nudge_note = ""  # Clear nudge note
                state.loop_note = ""   # Clear loop note
                return False, False  # Let the attempt end and be classified as no_progress
            if mtime is not None and (now - mtime) >= self.config.idle_s and not idle_emitted:
                self.emit(
                    job_id,
                    "IDLE15m",
                    {"worktree": worktree, "idle_s": int(now - mtime)},
                    dedupe=f"idle:{job_id}:{int(now - mtime) // self.config.idle_s}",
                )
                idle_emitted = True
            worktree_lease = self._worktree_leases.get(job_id)
            if worktree_lease is not None and self.leases is not None:
                # Keep this job's worktree lease alive while its attempt is
                # watched; a dead process lets it expire for the next job.
                self.leases.heartbeat(worktree_lease)
            if state.entry.lease is not None and self.leases is not None:
                # Also renew the provider / local:single-gpu slot lease so long
                # attempts (> LEASE_TTL_S) do not lose their slot to another job.
                self.leases.heartbeat(state.entry.lease)
            if (now - last_heartbeat) >= self.config.heartbeat_s:
                self.emit(
                    job_id,
                    "HEARTBEAT",
                    {"job_id": job_id, "native_id": state.entry.native_id,
                     "session_id": state.session_id, "worktree": worktree,
                     "last_activity_at": epoch_to_iso(max(last_progress, last_tool_at, watchdog.last_change))},
                    dedupe=f"heartbeat:{job_id}:{int(now) // self.config.heartbeat_s}",
                )
                last_heartbeat = now
            self._until_next_look(handle)

    @contextlib.contextmanager
    def _keep_leases_alive(
        self,
        job_id: str,
        route_lease: Any,
        *,
        interval_s: float = VERIFY_LEASE_HEARTBEAT_S,
    ) -> Iterator[None]:
        """Keep worktree and route leases renewed while verification checks run.

        Long Playwright / build verification checks can run for 10+ minutes
        after the worker process exits; without periodic heartbeats the leases
        would silently expire mid-check.
        """
        if self.leases is None:
            yield
            return
        active = [lease for lease in (self._worktree_leases.get(job_id), route_lease) if lease is not None]
        if not active:
            yield
            return

        def _beat() -> None:
            for lease in active:
                with contextlib.suppress(Exception):
                    self.leases.heartbeat(lease)

        _beat()
        stop = threading.Event()
        wait_s = max(0.05, float(interval_s))

        def _loop() -> None:
            while not stop.wait(wait_s):
                _beat()

        thread = threading.Thread(target=_loop, name="verify-lease-heartbeat", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=2.0)

    def _until_next_look(self, handle: Any) -> None:
        """Wait for the next look at a run, but no longer than it lasts: the next model starts at once."""
        if handle is None or self.sleep is not time.sleep:
            self.sleep(self.config.poll_s)
            return
        with contextlib.suppress(subprocess.TimeoutExpired):
            handle.wait(timeout=self.config.poll_s)

    def _settle_interrupted(self, job: dict[str, Any], state: AttemptState, handle: Any) -> bool:
        """Wait until the interrupted session stops being a writer.

        Bounded by poll count, not just the clock: a frozen test clock must not
        spin here, and a real hang must not hold the job forever. This job's
        own sessions and the pre-flight stops are not writers; any other recent
        session in the worktree is.
        """
        worktree = job["worktree"]
        exclude = [
            *self._job_session_ids(job, state.session_id or ""),
            *self._preflight_stopped.get(job["id"], ()),
        ]
        for _ in range(SETTLE_POLLS):
            if verify_no_writer(self.harness, worktree, now=self.clock(), exclude=exclude):
                return True
            # The client process is gone: one more look before giving up.
            if (
                handle is not None
                and handle.poll() is not None
                and verify_no_writer(self.harness, worktree, now=self.clock(), exclude=exclude)
            ):
                return True
            self.sleep(self.config.poll_s)
        return verify_no_writer(self.harness, worktree, now=self.clock(), exclude=exclude)

    def _prompt(
        self,
        brief_path: str,
        *,
        resume: bool,
        continued: bool = False,
        continued_why: str = "",
        report_path: str = "",
        fixup_reasons: list[str] | None = None,
        fixup_in_session: bool = False,
        loop_steer: str = "",
        nudge: str = "",
        go_on: str = "",
        follow_up: bool = False,
        job: dict[str, Any] | None = None,
    ) -> str:
        report = AUTONOMY_NOTE + report_instructions(report_path)
        if go_on:
            return go_on + report_instructions(report_path)

        # Build vision helper instructions for UI jobs
        vision_helper = ""
        if job is not None:
            kind = str(job.get("kind") or "")
            brief_text = None
            if brief_path:
                with contextlib.suppress(OSError):
                    brief_text = Path(brief_path).read_text(encoding="utf-8", errors="replace")
            vision_helper = (add_ui_job_instructions(kind, brief_text) or "") + add_studio_instructions(brief_text)

        # The step-splitting instruction for a multi-step job ("" when the whole
        # brief fits one step): it names this step's points, so the worker does
        # only these and the rest comes in a later step of the same session.
        step_info = _step_instruction(brief_path, job, store=getattr(self, "store", None))
        if nudge:
            return nudge_prompt(brief_path, nudge) + step_info + report + vision_helper
        if loop_steer:
            return loop_prompt(brief_path, loop_steer) + step_info + report + vision_helper
        if fixup_reasons:
            return fixup_prompt(brief_path, fixup_reasons, in_session=fixup_in_session) + step_info + report + vision_helper
        if not brief_path:
            return "Read the instructions in the brief and carry them out." + report + vision_helper
        instruction = f"Read the instructions in {brief_path} and carry them out."
        if follow_up:
            return (
                f"This is the next job in the worktree you already worked in. {instruction} You know this code from"
                " earlier in this session: use that, but the new instructions come first. Run git status and"
                " git log --oneline -5 before you start, and commit after each working step."
            ) + step_info + report + vision_helper
        if continued:
            return (
                f"Continue carrying out the instructions in {brief_path} from where this session stopped:"
                f" {continued_why or 'the work was interrupted'}. First run git status and"
                " git log --oneline -5 in this worktree, keep what is right, do not redo finished steps,"
                " and commit after each working step."
            ) + step_info + report + vision_helper
        if resume:
            instruction = (
                f"{instruction} Another session already worked on this and could not go on: first run git status,"
                " git log --oneline -5 and git diff --stat in this worktree to see what the previous session"
                " already did, keep what is right, and continue from there. Commit after each working step."
            )
        return instruction + step_info + report + vision_helper

    def _resolve_session(self, worktree: str, state: AttemptState | None = None) -> str:
        """This attempt's session: the one it continues, else the newest in the
        worktree that was created after the attempt started.

        Picking only by update time took the previous attempt's session: the
        interrupt that ended it bumps its update time, and the new session does
        not exist yet at the first poll. Every model after a fallthrough was
        then watched on a dead session and dropped as silent (Dec 2026: five
        working models in a row)."""
        if state is not None and state.continue_session_id:
            return state.continue_session_id
        sessions = list_sessions(self.harness, cwd=worktree)
        candidates = [session for session in sessions if session.directory == canonical(worktree)]
        if state is not None:
            known: set[str] = set()
            if state.attempt_id:
                rows = self.store.fetchall(
                    "SELECT a2.session_id FROM attempts a1"
                    " JOIN attempts a2 ON a2.job_id = a1.job_id"
                    " WHERE a1.id=? AND a2.session_id IS NOT NULL",
                    (state.attempt_id,),
                )
                known = {str(r["session_id"]) for r in rows if r["session_id"]}
            fresh = []
            for session in candidates:
                if session.id in known:
                    continue
                created = session_created(session.raw)
                if created is None or created >= state.started_at - 2.0:
                    fresh.append(session)
            candidates = fresh
        if not candidates:
            return ""
        newest = max(
            candidates,
            key=lambda session: (session.updated_epoch if session.updated_epoch is not None else 0.0),
        )
        return newest.id

    def _streaming(self, state: AttemptState, now: float) -> bool:
        """True while the session streamed output (reasoning, text, a tool) moments ago."""
        reader = getattr(self.harness, "last_activity", None)
        if reader is None or not state.session_id:
            return False
        try:
            last = reader(state.session_id)
        except Exception:  # evidence only; never fail the watch
            return False
        return last is not None and now - last <= STREAMING_RECENT_S

    def _busy_with_tool(self, job_id: str, state: AttemptState, now: float) -> bool:
        """True while a shell command (a test run, a build) is still running."""
        if running_shell_tool_secs(self._last_message(job_id, state), now) is not None:
            return True
        reader = getattr(self.harness, "running_background_shells", None)
        if reader is None:
            return False
        try:
            return bool(reader(state.session_id, cwd=self._worktree(job_id)))
        except Exception:  # evidence only; never fail the watch
            return False

    def _find_loop(self, job_id: str, state: AttemptState) -> tuple[str, int] | None:
        """The call this attempt keeps repeating, if any (harness permitting)."""
        reader = getattr(self.harness, "recent_messages", None)
        if reader is None:
            return None
        try:
            messages = reader(state.session_id, cwd=self._worktree(job_id))
        except Exception:  # evidence only; never fail the watch
            return None
        return detect_tool_loop(messages, since=state.started_at)

    def _last_message(self, job_id: str, state: AttemptState) -> dict[str, Any] | None:
        if not state.session_id:
            return None
        return self.harness.last_message(state.session_id, cwd=self._worktree(job_id))

    def _worktree(self, job_id: str) -> str:
        job = self.job(job_id)
        return job["worktree"] if job else "."

    def _exit_code(self, handle: Any) -> int:
        if handle is None:
            return -1
        poll = getattr(handle, "poll", None)
        if callable(poll):
            code = poll()
            if code is not None:
                return int(code)
        wait = getattr(handle, "wait", None)
        if callable(wait):
            return int(wait())
        return -1

    def _terminal_result(
        self,
        job: dict[str, Any],
        state: AttemptState,
        exit_code: int,
        report_path: Path,
    ) -> AttemptOutcome:
        """Structured terminal result: classification plus completion verification.

        A success log containing the word ``quota`` is not evidence of failure,
        and a nonzero exit with success text is classified once from the
        structured result.
        """
        # Check if this was a no-progress termination
        if getattr(state, "no_progress_terminated", False):
            return AttemptOutcome(
                exit_code=exit_code,
                terminal=TerminalResult(
                    ok=False,
                    error_class="no_progress",
                    detail="no file change and no commit for the configured timeout",
                    evidence={"session_id": state.session_id} if state.session_id else {},
                ),
                log_tail="",
            )
        report = WorkerReport.load(report_path)
        if report is None:
            # A worker following an older brief writes to the job's artifact folder.
            report = WorkerReport.load(Path("data/curator/jobs") / job["id"] / REPORT_FILENAME)
        log_tail = self._log_tail(state)
        if exit_code != 0:
            outcome = classify_output(provider_words(log_tail), exit_code)
            return AttemptOutcome(
                exit_code=exit_code,
                terminal=TerminalResult(
                    ok=False,
                    error_class=outcome.state,
                    detail=outcome.sanitized_error,
                    # A throttled route hands this session to the next route.
                    evidence={"session_id": state.session_id} if state.session_id else {},
                ),
                log_tail=log_tail,
            )
        verified, reasons = self.verify_completion(job, report, log_tail, state.session_id)
        if not verified:
            return AttemptOutcome(
                exit_code=exit_code,
                terminal=TerminalResult(
                    ok=False,
                    error_class="verification_failed",
                    detail="; ".join(reasons) or "completion verification failed",
                    evidence={"reasons": reasons},
                ),
                log_tail=log_tail,
            )
        head_sha = ""
        try:
            head_sha = str(self.git(job["worktree"]).head() or "")
        except Exception:
            head_sha = ""
        return AttemptOutcome(
            exit_code=exit_code,
            terminal=TerminalResult(
                ok=True,
                evidence={
                    "report": report.as_dict() if report else {},
                    "worktree": job["worktree"],
                    "commit_sha": head_sha,
                    "session_id": state.session_id,
                },
            ),
            log_tail=log_tail,
        )

    def _log_tail(self, state: AttemptState) -> str:
        path = state.log_path
        if not path:
            return ""
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 8192))
                return handle.read()
        except OSError:
            return ""

    # ------------------------------------------------- project check registry
    def _checks_running_begin(self, job_id: str) -> None:
        """Mark a job's project checks as running (or waiting their turn)."""
        with self._checks_running_lock:
            self._checks_running.add(job_id)

    def _checks_running_end(self, job_id: str) -> None:
        with self._checks_running_lock:
            self._checks_running.discard(job_id)

    def checks_running_for(self, job_id: str) -> bool:
        """Is a project check running (or waiting its turn) for this job?"""
        with self._checks_running_lock:
            return job_id in self._checks_running

    # ----------------------------------------------------------- verification
    def _commit_sent_back(self, job_id: str) -> str:
        """The commit the last review sent back with faults, or '' when there is none."""
        row = self.store.fetchone(
            "SELECT COALESCE(json_extract(payload_json, '$.commit_sha'), json_extract(payload_json, '$.head_sha')) AS sha"
            " FROM job_events WHERE job_id=? AND (type='AI_REVIEW_FINDINGS'"
            " OR (type='REVIEW_VERDICT' AND json_extract(payload_json, '$.verdict')='send_back'))"
            " ORDER BY sequence DESC LIMIT 1",
            (job_id,),
        )
        return str((row or {}).get("sha") or "")

    def verify_completion(
        self,
        job: dict[str, Any],
        report: WorkerReport | None,
        log_tail: str,
        exclude_ids: str = "",
    ) -> tuple[bool, list[str]]:
        """Section 9.3: exit zero is not done.

        Rejects exit zero without a new commit, with a dirty tree, with
        background tests still running, with exhausted context, with an
        unaccounted checklist, or when the diff carries weak-model artifacts.

        Also runs project-defined checks from .curator/checks.json at the BASE
        commit. A failed check becomes a verification failure with the last
        60 useful lines. A check that could not run becomes CHECK_UNAVAILABLE
        and counts against nobody.
        """
        reasons: list[str] = []
        worktree = job["worktree"]
        base_sha = job.get("base_sha")
        git = self.git(worktree)

        if report is None:
            reasons.append("no structured worker report")
        else:
            if not report.commit_sha:
                reasons.append("worker report names no commit")
            if not report.test_counts:
                reasons.append("worker report names no verification counts")
            if not report.checklist_accounted():
                reasons.append("brief checklist items are not all accounted for" + report.open_items_text())
            if report.background_processes:
                reasons.append(f"background processes still reported: {report.background_processes}")
            if report.ended_because not in ("complete", "checkpoint"):
                reasons.append(f"worker ended because of {report.ended_because}")
            if report.remaining_issues and not report.checklist_accounted():
                reasons.append("remaining issues reported without per-item evidence")

        if report is not None:
            # Lines that say tests failed or did not run: they belong in the
            # verification reasons (and so the needs_human reason) and in the
            # AI review prompt.
            for flag in detect_test_failure_in_report(report):
                reasons.append(flag)

        commits = git.commits_since(base_sha)
        head = git.head()
        # The folder's cleanliness is needed both for the commits decision below
        # and for the later dirty-tree rejection; compute it once.
        dirty = git.status_porcelain()
        if not commits:
            # Point 11: accept a job without own commits vs base_sha when the
            # report accounts for every brief item and names passed test counts,
            # the folder is clean, the branch has its own work vs the base
            # BRANCH, and Curator's own checks pass on HEAD (checked below).
            # A job that did nothing on a branch without own work is still refused.
            if dirty or not branch_has_own_commits_vs_base(git._git_or_none):
                reasons.append("no new commit since base_sha: exit zero without a commit is not done")
        elif report is not None and report.commit_sha:
            head_str = str(head) if head else ""
            matches = any(
                sha.startswith(report.commit_sha) or report.commit_sha.startswith(sha)
                for sha in [head_str, *commits]
            )
            # A mistyped hash tail is not a reason when the first 7 chars
            # agree with HEAD, and a hash that is not a real commit in this
            # repository at all is not a reason either. A commit that HEAD
            # contains (it is part of this job's history) is not a reason
            # either. HEAD is what gets checked and reviewed. Only a
            # reported hash that IS another real commit which HEAD does not
            # contain is still a reason.
            if not matches and not (
                head_str and report.commit_sha[:7] == head_str[:7]
            ) and git._git_or_none("cat-file", "-t", report.commit_sha) is not None and not (
                head_str and git._git_or_none("merge-base", "--is-ancestor", report.commit_sha, head_str) is not None
            ):
                reasons.append(
                    f"reported commit {report.commit_sha[:12]} is not HEAD {head_str[:12]}"
                )

        judged = self._commit_sent_back(str(job["id"]))
        if commits and judged and judged == str(head):
            # Dec 2026: rounds that changed nothing were reviewed again, and used up every try of the job.
            reasons.append(
                "nothing was committed since the review found faults: correct each finding, or, if one is wrong,"
                " commit a test that shows it"
            )

        if commits and head and self._head_subject(worktree).strip() == MAINTENANCE_WIP_SUBJECT:
            reasons.append(
                "HEAD is still a 'WIP: maintenance interrupt' commit from a curator restart:"
                " finish the work and replace or follow it with a real commit"
            )

        if commits and head and int(job.get("step") or 1) > 1:
            last_step_row = self.store.fetchone(
                "SELECT json_extract(payload_json, '$.commit_sha') AS sha FROM job_events"
                " WHERE job_id=? AND type='STEP_ADVANCED' ORDER BY sequence DESC LIMIT 1",
                (str(job["id"]),),
            )
            prev_step_sha = str((last_step_row or {}).get("sha") or "")
            if prev_step_sha and prev_step_sha == str(head):
                reasons.append(
                    "nothing was committed since the previous step completed: commit the changes for this step"
                )

        if dirty:
            reasons.append(f"worktree is not clean: {len(dirty)} changed paths (explain or commit them)")

        exclude = [*self._job_session_ids(job, exclude_ids), *self._preflight_stopped.get(job["id"], ())]
        if not verify_no_writer(self.harness, worktree, now=self.clock(), exclude=exclude):
            reasons.append("a harness session is still active in the worktree")

        files = git.changed_file_texts(base_sha)
        findings = detect_weak_model_artifacts(git.diff_text(base_sha), report, files=files)
        if findings:
            reasons.append(f"weak-model diff artifacts: {', '.join(findings)}")
        try:
            brief = Path(job.get("brief_path") or "").read_text(encoding="utf-8", errors="replace")
        except OSError:
            brief = ""
        reasons.extend(lost_code(files, brief))
        reasons.extend(lost_breakpoints(files))
        reasons.extend(unmeasured_steps(files))
        leaks = _task_brief_artifacts(
            worktree,
            job.get("brief_path") or "",
            git.changed_paths(base_sha),
        )
        if leaks:
            reasons.append(f"task brief files leaked into diff: {', '.join(leaks)}")

        # A log tail that stopped on a context limit or a failed compaction.
        # Matched precisely: a healthy log that merely mentions compressing
        # something is not evidence of a context failure.
        # Dec 2026: 35 finished jobs were sent back because a tool or a changed
        # file merely spoke of compression. A worker that committed and reported
        # its end was not stopped by its context.
        ended_well = bool(commits) and report is not None and report.ended_because == "complete"
        if not ended_well and CONTEXT_LIMIT_RE.search(log_tail or ""):
            reasons.append("worker stopped on a context limit or compression")

        # Run project-defined checks from .curator/checks.json at BASE commit
        if not reasons:  # Only run checks if basic verification passed
            checks_file = read_checks_file(worktree, base_sha)
            if checks_file is not None:
                changed_paths = git.changed_paths(base_sha)
                matched = match_checks(checks_file, changed_paths, worktree)
                if matched:
                    # A check may run longer than the job's own time limit:
                    # mark it so the watchdog holds off while it runs or waits
                    # its turn on the check semaphore.
                    self._checks_running_begin(job["id"])
                    try:
                        check_results = run_checks_concurrently(matched, worktree, base_sha=base_sha)
                    finally:
                        self._checks_running_end(job["id"])
                    check_results_json = []
                    for result in check_results:
                        check_results_json.append(result.as_dict())
                        if result.passed is True:
                            self.emit(
                                job["id"],
                                "CHECK_PASSED",
                                {"job_id": job["id"], "check": result.as_dict()},
                            )
                        elif result.passed is False:
                            self.emit(
                                job["id"],
                                "CHECK_FAILED",
                                {"job_id": job["id"], "check": result.as_dict()},
                            )
                            # Failed check becomes verification failure with last 60 lines
                            reasons.append(
                                f"check '{result.name}' failed: {'; '.join(result.last_lines[-60:])}"
                            )
                        else:  # None = unavailable
                            self.emit(
                                job["id"],
                                "CHECK_UNAVAILABLE",
                                {"job_id": job["id"], "check": result.as_dict()},
                            )
                    # Store check results on the job row
                    self.store.execute(
                        "UPDATE jobs SET check_results_json=? WHERE id=?",
                        (json.dumps(check_results_json), job["id"]),
                    )

        return (not reasons), reasons

    # ----------------------------------------------------------- correct edit
    def commit_a_correct_edit(
        self,
        job: dict[str, Any],
        *,
        message: str | None = None,
        review_note: str = "",
    ) -> dict[str, Any]:
        """Bounded exception: a tiny job churning while a correct edit exists.

        The supervisor reviews the edit, commits it with the prescribed message,
        records the action with the diff hash and rationale, and continues to
        the review gate. It is not a way to accept unfinished work.
        """
        job_id = job["id"]
        git = self.git(job["worktree"])
        diff = git.diff_text(job.get("base_sha"))
        diff_sha = hashlib.sha256((diff or "").encode()).hexdigest()[:32]
        findings = detect_weak_model_artifacts(diff)
        if findings:
            return {"committed": False, "reason": f"weak-model artifacts: {', '.join(findings)}", "diff_sha": diff_sha}
        if not git.status_porcelain():
            return {"committed": False, "reason": "no edit to commit", "diff_sha": diff_sha}
        leaks = _task_brief_artifacts(
            job["worktree"],
            job.get("brief_path") or "",
            git.changed_paths(job.get("base_sha")),
        )
        if leaks:
            return {
                "committed": False,
                "reason": f"task brief files present: {', '.join(leaks)}",
                "diff_sha": diff_sha,
                "brief_artifacts": leaks,
            }
        commit_message = message or self.config.commit_message
        sha = git.commit(commit_message, job.get("requested_by") or "Curator")
        if sha is None:
            return {"committed": False, "reason": "git commit failed", "diff_sha": diff_sha}
        self.emit(
            job_id,
            "supervisor_action",
            {
                "action": "commit_a_correct_edit",
                "diff_sha": diff_sha,
                "commit": sha,
                "rationale": review_note or "tiny job churned between models with a correct edit present",
                "message": commit_message,
            },
            dedupe=f"commit_correct:{job_id}:{sha}",
        )
        return {"committed": True, "commit": sha, "diff_sha": diff_sha, "message": commit_message}

    # -------------------------------------------------------------- internals
    def _record_attempt(self, job: dict[str, Any], state: AttemptState) -> None:
        entry = state.entry
        self.store.execute(
            "INSERT INTO attempts (id, job_id, selection_id, route_id, account_id, org, attempt_number,"
            " transport_retry, stall_restart, session_id, process_group, fencing_token, started_at, ended_at,"
            " exit_code, error_class, result_class, cost_microusd)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                state.attempt_id,
                job["id"],
                None,
                entry.route_id,
                None,
                None,
                entry.attempt_numbers,
                entry.transport_retries,
                entry.stall_restarts,
                state.session_id or None,
                str(getattr(state.handle, "pgid", "") or ""),
                entry.lease.fencing_token if entry.lease else None,
                epoch_to_iso(state.started_at),
                None,
                None,
                None,
                "running",
                0,
            ),
        )
        if state.session_id:
            self.store.execute(
                "INSERT OR REPLACE INTO sessions (id, attempt_id, harness, harness_session_id, directory,"
                " last_progress_at, progress_fingerprint, state, deleted_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    f"sess_{state.session_id}",
                    state.attempt_id,
                    str(job.get("harness") or "opencode"),
                    state.session_id,
                    job["worktree"],
                    utc_now_iso(),
                    "",
                    "active",
                    None,
                ),
            )

    def _cool_route(self, job_id: str, entry: PlanEntry, cooldown_seconds: float) -> None:
        """Set a cooldown on a route in store and in-memory plan entries."""
        now = self.clock()
        until = now + cooldown_seconds
        set_route_cooldown(
            self.store,
            entry.route_id,
            until,
            now_epoch=now,
            error_class="slow_first_word",
            detail="slow_first_word",
        )
        # Update in-memory cooldown so the same job does not reselect this route.
        entry.cooldown_until = until
        for plan_entry in self._plans.get(job_id, []):
            if plan_entry.route_id == entry.route_id:
                plan_entry.cooldown_until = until

    def _session_for(self, job: dict[str, Any], entry: PlanEntry, wanted: str) -> tuple[str, str]:
        """The session this launch continues, or "" and the reason for a new one."""
        session = wanted or self._resumable_session(job)
        chooser = getattr(self.harness, "for_model", None)
        if session and chooser and self.harness.holder(session) != chooser(entry.native_id):
            # Neither harness can open a session of the other: on in the newest one of its own, with the notes.
            session = self._resumable_session(job, held_by=chooser(entry.native_id))
            if not session:
                return "", f"{entry.native_id} runs in another harness, which cannot open the earlier session"
        if not session:
            return "", "there is no earlier session that can still be opened"
        tries = self.store.fetchall(
            "SELECT route_id, error_class, started_at, ended_at FROM attempts"
            " WHERE session_id=? AND ended_at IS NOT NULL ORDER BY started_at DESC LIMIT 12",
            (session,),
        )
        if len({row["route_id"] for row in tries if row["error_class"] == "safety_blocked"}) > 1:
            return "", "two providers refused the content of the session"
        # A session no model can read (a broken tool call in its history) fails
        # every one of them at once. Three different ones in a row is proof.
        newest = tries[:BROKEN_SESSION_TRIES]
        if (
            len({row["route_id"] for row in newest}) == BROKEN_SESSION_TRIES
            and all(row["error_class"] in {"unknown", "transport_error"} for row in newest)
            and all(iso_to_epoch(row["ended_at"]) - iso_to_epoch(row["started_at"]) < BROKEN_SESSION_S for row in newest)
        ):
            return "", f"{BROKEN_SESSION_TRIES} models in a row could not work in the session"
        size = self._session_size(job, session)
        said_too_large = bool(tries) and tries[0]["error_class"] == "too_large"
        if not said_too_large and self._holds(entry, size):
            changed_hands = bool(tries) and tries[0]["route_id"] != entry.route_id
            if changed_hands and size and size > LARGE_SESSION_TOKENS:
                copy, _why = self._smaller_copy(job, entry, session, size)
                return copy or session, ""
            return session, ""
        return self._smaller_copy(job, entry, session, size)

    def _continue_session_bounded(self, job_id: str, session_id: str, why: str) -> str:
        """The session to carry on, or "" to start a fresh session.

        Counts consecutive carries of the same ``(job, session)``. Past the
        bound the session is poisoned (a stuck loop or a repeated verification
        failure): stop carrying it and start a fresh session with a concise
        handoff instead of retelling the same failure for ever.
        """
        if not session_id:
            return ""
        key = f"{job_id}|{session_id}"
        count = self._continue_why_cycles.get(key, 0) + 1
        self._continue_why_cycles[key] = count
        if count <= continue_cycle_limit():
            return session_id
        # Poisoned: abandon this session, start fresh with a concise handoff.
        del self._continue_why_cycles[key]
        self.emit(
            job_id,
            "CONTINUE_CYCLE_RESET",
            {
                "session_id": session_id,
                "cycles": count,
                "limit": continue_cycle_limit(),
                "why": why or "repeated failure on the same session",
            },
        )
        return ""

    def _session_size(self, job: dict[str, Any], session: str) -> int | None:
        reader = getattr(self.harness, "session_tokens", None)
        return reader(session, cwd=job["worktree"]) if reader and session else None

    @staticmethod
    def _holds(entry: PlanEntry, size: int | None) -> bool:
        """Whether the model can work on in a session of ``size`` tokens. Unknown counts as yes."""
        limit = int(entry.route.get("context_tokens") or 0)
        return not size or not limit or size + min(SESSION_ROOM_TOKENS, limit // 4) <= limit

    def _fitting_first(self, job: dict[str, Any], plan: list[PlanEntry], keep: str | None = None) -> list[PlanEntry]:
        """Models that hold the whole session before those that need it made smaller.

        The session itself has no limit: a small model waits its turn instead
        of shrinking it. The model the job names and the local ones keep their place.
        A history over ``LARGE_SESSION_TOKENS`` is compacted on the way and does not count.
        """
        size = self._session_size(job, self._resumable_session(job))
        if not size:
            return plan
        if size > LARGE_SESSION_TOKENS:
            size = COMPACTED_TOKENS  # it changes hands as a compacted copy, so its size must not choose the model
        movable = [
            index for index, entry in enumerate(plan)
            if entry.native_id != keep and str(entry.route.get("privacy_class") or "") != "local"
        ]
        ordered = sorted((plan[index] for index in movable), key=lambda entry: not self._holds(entry, size))
        result = [*plan]
        for index, entry in zip(movable, ordered, strict=True):
            result[index] = entry
        return result

    def _same_harness(self, entry: PlanEntry, session: str) -> bool:
        chooser = getattr(self.harness, "for_model", None)
        return chooser is None or self.harness.holder(session) == chooser(entry.native_id)

    def _smaller_copy(
        self, job: dict[str, Any], entry: PlanEntry, session: str, size: int | None
    ) -> tuple[str, str]:
        """A compacted copy for a model with a small limit; the full session stays as it is."""
        compact = getattr(self.harness, "compacted_copy", None)
        if compact is None:
            return session, ""  # this harness makes room by itself
        now = self.clock()
        able = [
            other for other in self._plans.get(str(job["id"]), [])
            if self._holds(other, size)
            and not other.is_cooling(now)
            and not is_route_cooling(self.store, other.route_id, now)
            and other.route_id != entry.route_id
            and str(other.route.get("privacy_class") or "") != "local"
            and self._same_harness(other, session)
        ]
        if self.leases is not None and able:
            def _group_busy(candidate: PlanEntry) -> bool:
                group = candidate.concurrency_group
                if not group:
                    return False
                return len(self.leases.live_leases(group, now_epoch=now)) >= self.leases.capacity(group)

            able.sort(key=_group_busy)
        if self._holds(entry, size):
            able.append(entry)
        for helper in able[:COMPACT_TRIES]:
            try:
                copy = compact(session, helper.native_id, cwd=job["worktree"])
            except Exception as exc:  # the full session is still there
                log.warning("compacting a copy of session %s failed: %s", session, exc)
                continue
            if copy:
                self.emit(job["id"], "SESSION_COMPACTED",
                          {"session_id": copy, "full_session_id": session, "tokens_before": size,
                           "by": helper.native_id, "native_id": entry.native_id})
                return copy, ""
        return "", "the session is larger than this model's limit and no model could compact a copy"

    def _write_notes(self, job: dict[str, Any], carried: str) -> Path | None:
        """The earlier sessions of this worktree as files, without the one being continued."""
        rows = self.store.fetchall(
            "SELECT a.session_id, MIN(a.started_at) AS started_at, MAX(COALESCE(a.ended_at, a.started_at)) AS ended_at,"
            " MAX(a.rowid) AS newest, j.id AS job_id, j.title, COALESCE(j.harness, 'opencode') AS harness FROM attempts a JOIN jobs j ON j.id=a.job_id"
            " WHERE j.worktree=? AND a.session_id IS NOT NULL AND a.session_id<>?"
            " GROUP BY a.session_id ORDER BY MAX(a.started_at) DESC LIMIT ?",
            (job["worktree"], carried, NOTES_MAX_SESSIONS),
        )
        sessions = []
        for row in rows:
            last = self.store.fetchone(
                "SELECT a.error_class, r.native_id FROM attempts a LEFT JOIN routes r ON r.id=a.route_id WHERE a.rowid=?",
                (row["newest"],),
            ) or {}
            session = str(row["session_id"])
            # A session of the other harness is only readable through that one.
            client = (self.harness_for(row["harness"]) if self.harness_for else None) or self.harness
            reader = getattr(client, "all_messages", None)
            if reader is None:
                continue
            sessions.append({
                "id": session, "model": last.get("native_id"), "started_at": row["started_at"],
                "ended": last.get("error_class"), "ended_epoch": iso_to_epoch(row["ended_at"]),
                "job": row["title"] or row["job_id"],
                "messages": lambda session=session, reader=reader: reader(session, cwd=job["worktree"]),
            })
        try:
            return write_session_notes(
                Path(job["worktree"]) / REPORT_DIR / NOTES_DIR, sessions,
                self.git(job["worktree"]).log_oneline(20) if sessions else [],
            )
        except Exception as exc:  # notes help a job, they must never cost it
            log.warning("could not write the earlier sessions of job %s: %s", job["id"], exc)
            return None

    def _resumable_session(self, job: dict[str, Any], held_by: str = "") -> str:
        """The newest session of this job that is still in the worktree.

        A job that has none yet goes on in the session of the job before it in
        the same worktree: a sent-back or follow-up job knows the code already.
        ``held_by`` asks for the newest one of that harness.
        """
        if held_by:
            return self._newest_session_of(job, held_by)
        row = self.store.fetchone(
            "SELECT session_id, error_class FROM attempts WHERE job_id=? AND session_id IS NOT NULL"
            " ORDER BY started_at DESC, rowid DESC LIMIT 1",
            (job["id"],),
        )
        if row is not None and str(row.get("error_class") or "") == "looping":
            # A session that already repeated the same tool call will repeat it
            # again under the next model too. Give the next route a fresh
            # session with the brief, notes, and commits instead of carrying
            # the loop across every remaining route and burning the job's time.
            return ""
        if row is None:
            row = self.store.fetchone(
            "SELECT a.session_id FROM attempts a JOIN jobs j ON j.id=a.job_id"
                " WHERE j.worktree=? AND j.id<>? AND COALESCE(j.harness, 'opencode')=? AND a.session_id IS NOT NULL"
                " ORDER BY a.started_at DESC LIMIT 1",
                (job["worktree"], job["id"], str(job.get("harness") or "opencode")),
            )
        session = str(row["session_id"]) if row and row["session_id"] else ""
        if not session:
            return ""
        try:
            sessions = self.harness.list_sessions(cwd=job["worktree"])
            alive = {raw_session_id(raw) for raw in sessions
                     if session_directory(raw) == canonical(job["worktree"])}
        except Exception:  # a session we cannot see is one we cannot continue
            return ""
        return session if session in alive else ""

    def _newest_session_of(self, job: dict[str, Any], held_by: str) -> str:
        rows = self.store.fetchall(
            "SELECT session_id FROM attempts WHERE job_id=? AND session_id IS NOT NULL ORDER BY started_at DESC", (job["id"],)
        )
        mine = [str(row["session_id"]) for row in rows if self.harness.holder(str(row["session_id"])) == held_by]
        try:
            alive = {raw_session_id(raw) for raw in self.harness.list_sessions(cwd=job["worktree"])
                     if session_directory(raw) == canonical(job["worktree"])}
        except Exception:  # a session we cannot see is one we cannot continue
            return ""
        return next((session for session in mine if session in alive), "")

    def _job_session_ids(self, job: dict[str, Any], extra: str = "") -> list[str]:
        """Session IDs this job's own attempts used, never counted as writers."""
        rows = self.store.fetchall(
            "SELECT session_id FROM attempts WHERE job_id=? AND session_id IS NOT NULL", (job["id"],)
        )
        ids = [str(row["session_id"]) for row in rows if row["session_id"]]
        if extra:
            ids.append(extra)
        return ids

    def _close_attempt(self, job: dict[str, Any], state: AttemptState, exit_code: int, error_class: str) -> None:
        self.store.execute(
            "UPDATE attempts SET ended_at=?, exit_code=?, error_class=?, result_class=? WHERE id=?",
            (utc_now_iso(), exit_code, error_class, "finished", state.attempt_id),
        )
        self._capture_attempt_tokens(job, state)

    def _capture_attempt_tokens(self, job: dict[str, Any], state: AttemptState) -> None:
        """Best-effort token capture and commercial-cost estimate for an attempt."""
        session_id = state.session_id
        if not session_id:
            return
        try:
            harness_name = str(job.get("harness") or "opencode")
            harness = self.harness
            if self.harness_for is not None:
                try:
                    resolved = self.harness_for(harness_name)
                except Exception:
                    resolved = None
                if resolved is not None:
                    harness = resolved
            detail = harness.session_detail(session_id, cwd=job.get("worktree") or "")
            tokens = extract_session_tokens(detail)
            if not tokens:
                return
            # Get the actual route that was used for this attempt.
            actual_route = state.entry.route
            # Determine if the actual route is a paid route (not free, not free_tier, not local, has prices).
            is_free = bool(actual_route.get("free"))
            is_free_tier = bool(actual_route.get("free_tier"))
            is_local = str(actual_route.get("privacy_class") or "") == "local"
            price_in = actual_route.get("price_in_microusd")
            price_out = actual_route.get("price_out_microusd")
            price_cache_read = actual_route.get("price_cache_read_microusd")
            price_cache_write = actual_route.get("price_cache_write_microusd")
            is_paid_route = (
                not is_free
                and not is_free_tier
                and not is_local
                and (
                    (isinstance(price_in, int) and not isinstance(price_in, bool) and price_in > 0)
                    or (isinstance(price_out, int) and not isinstance(price_out, bool) and price_out > 0)
                )
            )
            # Resolve commercial rate from current catalog routes for estimated_cost (would-have-cost).
            routes = self.store.fetchall(
                "SELECT id, provider_id, native_id, free, price_in_microusd, price_out_microusd,"
                " price_cache_read_microusd, price_cache_write_microusd, price_observed_at, tombstoned"
                " FROM routes"
            )
            rate_info = resolve_commercial_rates(state.entry.native_id, routes)
            representative = rate_info.get("representative")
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
            # cost_microusd: actual cost paid (0 for free/free_tier/local routes, computed from actual route prices for paid routes)
            if is_paid_route:
                actual_rate = {
                    "price_in_microusd": price_in,
                    "price_out_microusd": price_out,
                    "price_cache_read_microusd": price_cache_read,
                    "price_cache_write_microusd": price_cache_write,
                }
                cost_microusd = calculate_cost_microusd(tokens, actual_rate) or 0
            else:
                cost_microusd = 0
            self.store.execute(
                "UPDATE attempts SET tokens_in=?, tokens_out=?, tokens_reasoning=?, tokens_cache_read=?,"
                " tokens_cache_write=?, estimated_cost_microusd=?, estimated_cost_source=?, estimated_rate_kind=?,"
                " cost_microusd=? WHERE id=?",
                (
                    int(tokens.get("input") or 0),
                    int(tokens.get("output") or 0),
                    int(tokens.get("reasoning") or 0),
                    int(tokens.get("cache_read") or 0),
                    int(tokens.get("cache_write") or 0),
                    estimated_cost,
                    source,
                    rate_info.get("rate_kind"),
                    cost_microusd,
                    state.attempt_id,
                ),
            )
        except Exception:
            # Never fail a job if token capture fails.
            return

    def _note_once(self, job_id: str, session_id: str, note: str, payload: dict[str, Any]) -> None:
        self.emit(
            job_id,
            "WATCH_NOTE",
            {"session_id": session_id, "note": note, **payload},
            dedupe=f"watch_note:{job_id}:{session_id}:{note}",
        )

    def _log(self, job_id: str) -> Callable[[str], None]:
        def log(message: str) -> None:
            self.store.append_event(job_id, "supervisor_action", {"action": "session_hygiene", "message": message})

        return log

    def _head_subject(self, worktree: str) -> str:
        git = self.git(worktree)
        lines = git.log_oneline(1)
        return lines[0].split(" ", 1)[1] if lines and " " in lines[0] else (lines[0] if lines else "")


def jobs_view(store: Store) -> list[JobView]:
    """All jobs as scheduler views, for the CLI and dashboards."""
    from .scheduler import job_from_row

    return [job_from_row(row) for row in store.fetchall("SELECT * FROM jobs ORDER BY created_at")]


def lane_scheduler() -> LaneScheduler:
    return LaneScheduler()
