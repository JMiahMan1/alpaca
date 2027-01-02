"""Continue stopped jobs without a person.

A job used to park in ``needs_human`` for reasons no person can add anything
to: an hour without a commit, a stalled model, the same failed check twice.
This module decides, from the stored events alone, whether such a job goes on
by itself. It keeps the worktree as it is, writes a brief that holds the
original brief plus what went wrong, and hands the job back to the queue. Only
after ``CURATOR_MAX_RECOVERIES`` tries does the job wait for a person, with one
plain question.

Everything is read from the database, so a restart never loses count.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import Store, iso_to_epoch, utc_now_iso

#: Events after which the watchdog's counters start again.
RESTART_EVENTS = ("JOB_RECOVERED", "AI_FIXUP_QUEUED", "REVIEW_VERDICT", "LANDING_FIXUP_QUEUED")
STOPPED_STATES = ("needs_human", "failed")
#: Marks where the original brief ends, so briefs never nest.
CONTINUE_MARK = "<!-- curator:continue -->"
#: Reasons that a second run cannot change. "age limit" stays here: wall-clock
#: age cannot be reset by a restart, so a job alive too long is genuinely done.
#: "attempt time limit" is intentionally NOT here: the watchdog only measures
#: work done in the current restart phase (see _watchdog_check_job), so a fresh
#: try gets a fresh budget and can change the outcome. It is retried with the
#: normal delay/try accounting and a person is asked only after tries exhaust.
AUTO_FINAL_REASONS = ("age limit",)
FINAL_REASONS = ("worktree or brief gone", *AUTO_FINAL_REASONS)
#: Genuine human blockers: safety or merge approvals only a person can give
#: (work that shares no history with the base, or that changes the checks
#: themselves). A stop whose reason holds one is a real question, never a
#: mechanical loop, so decide leaves it and stop_status asks a person.
GENUINE_BLOCKER_REASONS = ("please look at it and merge it",)
#: Stop reasons that warrant an immediate rethink on automatic recovery instead
#: of waiting for RETHINK_AFTER tries.
IMMEDIATE_RETHINK_REASONS = ("total limit", "across commits/models")
#: Wait before try 1, 2, 3...: a failed job must never sit failed for minutes.
#: Seconds of pacing only, so the failed state is transient; the watchdog
#: loop itself runs at seconds cadence, and anti-stampede batch limits and
#: the real retry limit stay in place.
LONGEST_WAIT_S = 900.0
RECOVERY_DELAYS_S = (1.0, 2.0, 5.0, 5.0)
#: From this try on the brief asks for a different way, in small pieces.
RETHINK_AFTER = 3
#: The next review after one that nobody could give: at once at first, then slower.
REVIEW_RETRY_S = 60.0
REVIEW_FIRST_WAIT_S = 60.0
# Only tries where a reviewer was reached count; when all were full, the job simply waits for the next one.
MAX_REVIEW_RETRIES = 12
#: One of these after findings: somebody or something has taken them up.
_FOLLOWS_FINDINGS = (
    "AI_FIXUP_QUEUED", "LANDING_FIXUP_QUEUED", "AI_REVIEW_LEFT", "AI_REVIEW_APPROVED", "ATTEMPT_STARTED", "JOB_STARTED",
    "JOB_NEEDS_HUMAN", "REVIEWED", "REVIEW_VERDICT", "CONTINUED",
)
_VERDICT_EVENTS = ("AI_REVIEW_APPROVED", "AI_REVIEW_FINDINGS", "REVIEWED")


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


def max_recoveries() -> int:
    """Tries before a person is asked: about a day, the very last resort."""
    return _env_int("CURATOR_MAX_RECOVERIES", 12)


def window_s() -> float:
    """Only jobs that stopped this recently: old history is never restarted."""
    return _env_int("CURATOR_RECOVERY_WINDOW_H", 48) * 3600.0


def restart_sequence(store: Store, job_id: str) -> int:
    """Sequence of the last event that gave the job a fresh start, or 0."""
    marks = ",".join("?" for _ in RESTART_EVENTS)
    row = store.fetchone(
        f"SELECT COALESCE(MAX(sequence), 0) AS s FROM job_events WHERE job_id=? AND type IN ({marks})",
        (job_id, *RESTART_EVENTS),
    )
    return int(row["s"]) if row else 0


def restart_phase_start(store: Store, job_id: str) -> float | None:
    """Epoch of the latest restart event, or None when the job never restarted.

    The watchdog's active-work budget is measured only over the current restart
    phase: only attempts started at or after this moment count. Using the
    restart event's own timestamp (not an id) keeps this correct when a restart
    event and the first new attempt share the same second -- ``began >=
    phase_started_at`` counts that attempt in the new phase, never in the old
    one. Mirrors :func:`restart_sequence` so both refer to the same marker.
    """
    marks = ",".join("?" for _ in RESTART_EVENTS)
    row = store.fetchone(
        f"SELECT created_at FROM job_events WHERE job_id=? AND type IN ({marks})"
        f" ORDER BY sequence DESC LIMIT 1",
        (job_id, *RESTART_EVENTS),
    )
    at = (row or {}).get("created_at") if row else None
    return iso_to_epoch(at) if at else None


@dataclass
class Decision:
    action: str  # "continue" | "ask" | "wait" | "leave"
    reason: str
    tries: int = 0


def _last_stop(store: Store, job_id: str) -> dict[str, Any] | None:
    row = store.fetchone(
        "SELECT type, payload_json, created_at FROM job_events WHERE job_id=?"
        " AND type IN ('JOB_NEEDS_HUMAN', 'FAILED') ORDER BY sequence DESC LIMIT 1",
        (job_id,),
    )
    if row is None:
        return None
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except ValueError:
        payload = {}
    return {"reason": str(payload.get("reason") or "stopped"), "at": iso_to_epoch(row["created_at"]) or 0.0, "needs_human": bool(payload.get("needs_human", True))}


def decide(store: Store, job: dict[str, Any], now: float, *, alive: Callable[[dict[str, Any]], bool]) -> Decision:
    """What to do with one stopped job. Reads only."""
    job_id = str(job["id"])
    if str(job["state"]) not in STOPPED_STATES:
        return Decision("leave", "not stopped")
    stop = _last_stop(store, job_id)
    if stop is None:
        return Decision("leave", "no stop on record")
    # Old failures are recoverable too: the 48 h window no longer parks them.
    # Anti-stampede protection comes from the batch limit in self_recovery_once,
    # and the real retry cap comes from max_recoveries().
    if any(text in stop["reason"] for text in FINAL_REASONS):
        return Decision("leave", stop["reason"])
    # A stop recorded as mechanical (needs_human False: the watchdog's failed
    # stops, plan-item asides, going-live records) needs no person and no
    # further qualification: it goes on at once. Final reasons above still win,
    # so an age limit is never retried however it was recorded.
    if not stop.get("needs_human", True):
        return Decision("continue", stop["reason"])
    if any(text in stop["reason"] for text in GENUINE_BLOCKER_REASONS):
        return Decision("leave", stop["reason"])
    review = store.fetchone(
        "SELECT decision, created_at FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,)
    )
    if review and (iso_to_epoch(review["created_at"]) or 0.0) >= stop["at"]:
        return Decision("leave", "reviewed after it stopped")
    worktree = str(job.get("worktree") or "")
    if store.fetchone(
        "SELECT 1 FROM jobs WHERE worktree=? AND id<>? AND created_at>?", (worktree, job_id, job["created_at"])
    ):
        return Decision("leave", "a newer job took over this worktree")
    if not Path(worktree).is_dir() or not Path(str(job.get("brief_path") or "")).is_file():
        # Leave it and let close_finished_by_another close it: decide never
        # requeues it, and the reconciliation cancels it with a clear reason.
        return Decision("leave", "worktree or brief is gone")
    if not _git(worktree, "rev-parse", "--git-dir"):
        return Decision("leave", "the folder is no longer a git worktree")
    tries = recovery_try(store, job_id)
    if tries >= max_recoveries():
        return Decision("ask", stop["reason"], tries)
    if now - stop["at"] < next_delay(tries) or alive(job):
        return Decision("wait", stop["reason"], tries)
    return Decision("continue", stop["reason"], tries)


def round_start(store: Store, job_id: str) -> int:
    """Sequence of the last time a person sent the job on, or 0."""
    row = store.fetchone(
        "SELECT COALESCE(MAX(sequence), 0) AS s FROM job_events WHERE job_id=? AND type='REVIEW_VERDICT'", (job_id,)
    )
    return int(row["s"]) if row else 0


def _missing_work(job: dict[str, Any]) -> str | None:
    """Why this stopped job's work is unreachable, or None when it is still there.

    Same checks as decide: a missing worktree, a missing brief, or a folder that
    is no longer a git worktree. (The branch itself is checked nowhere: the
    worktree and brief are the job's own, the branch is cleaned up with the
    worktree.)
    """
    worktree = str(job.get("worktree") or "")
    if not worktree or not Path(worktree).is_dir():
        return "worktree is gone"
    if not Path(str(job.get("brief_path") or "")).is_file():
        return "brief is gone"
    if not _git(worktree, "rev-parse", "--git-dir"):
        return "the folder is no longer a git worktree"
    return None

def _titles_are_continuation_related(title1: str, title2: str) -> bool:
    """Check if two titles are related via continuation or fix-it prefix.

    Continuation jobs have titles like "Fix it, keep the work: {old_title}" or "Fix it, keep the work",
    or "{old_title} continuation: {details}". An older awaiting_review job may match
    a newer continuation job with this relationship.
    """
    if not title1 or not title2:
        return False

    # Check for "Fix it, keep the work" prefix pattern
    FIXIT_PREFIX = "Fix it, keep the work"
    if title1.startswith(FIXIT_PREFIX) and title2.startswith(FIXIT_PREFIX):
        suffix1 = title1[len(FIXIT_PREFIX):].lstrip(": ")
        suffix2 = title2[len(FIXIT_PREFIX):].lstrip(": ")
        return suffix1 == suffix2 or suffix1 in suffix2 or suffix2 in suffix1
    if title1.startswith(FIXIT_PREFIX):
        suffix = title1[len(FIXIT_PREFIX):].lstrip(": ")
        return suffix == title2 or title2.startswith(suffix)
    if title2.startswith(FIXIT_PREFIX):
        suffix = title2[len(FIXIT_PREFIX):].lstrip(": ")
        return suffix == title1 or title1.startswith(suffix)

    # Check for "continuation:" pattern (e.g., "Original task continuation: finish UI and tests")
    # This matches the pattern where a newer job continues the work of an older one
    CONTINUATION_MARKER = " continuation: "
    if CONTINUATION_MARKER in title1 and CONTINUATION_MARKER in title2:
        prefix1 = title1.split(CONTINUATION_MARKER, 1)[0]
        prefix2 = title2.split(CONTINUATION_MARKER, 1)[0]
        return prefix1 == prefix2
    if CONTINUATION_MARKER in title1:
        prefix1 = title1.split(CONTINUATION_MARKER, 1)[0]
        return prefix1 == title2
    if CONTINUATION_MARKER in title2:
        prefix2 = title2.split(CONTINUATION_MARKER, 1)[0]
        return prefix2 == title1

    return False


def _has_review_lock(store: Store, job_id: str) -> bool:
    """Check if a job has an active review lock (not expired)."""
    locked, _ = store.is_review_locked(job_id)
    return locked




def _cancel_if_stopped(store: Store, job_id: str, event_type: str, payload: dict[str, Any], additional_states: tuple[str, ...] = ()) -> bool:
    """Cancel one stopped job and record why; the event only fires on a real transition.

    By default, only 'failed' and 'needs_human' states can be cancelled. Pass
    additional_states to also cancel jobs in those states (e.g., 'awaiting_review').
    """
    state_clause = ", ".join(f"'{s}'" for s in ("failed", "needs_human", *additional_states))
    cursor = store.execute(
        f"UPDATE jobs SET state='cancelled', updated_at=? WHERE id=? AND state IN ({state_clause})",
        (utc_now_iso(), job_id),
    )
    if getattr(cursor, "rowcount", 1) <= 0:
        return False
    store.append_event(job_id, event_type, {"job_id": job_id, **payload})
    return True


def close_finished_by_another(store: Store, *, alive: Callable[[dict[str, Any]], bool] | None = None) -> list[str]:
    """Cancel stopped jobs whose work is being redone by newer jobs or whose work vanished.

    A stopped job whose very task a later job in the same folder finished is over:
    it stops showing as failed. So does a stopped job a newer job in the same
    worktree and title superseded, and a stopped job whose worktree or brief is
    gone. Nothing is deleted: user work stays in the folder, and a job with a
    live worker is never cancelled. Genuine policy questions (a person must
    look at it and merge it) are left alone. ``alive`` is the live-worker
    check supplied by the server; when it is None the check is skipped.

    Also processes jobs in 'awaiting_review' state that have no review lock and
    are superseded by newer jobs or have stale review conditions.
    """
    closed: list[str] = []
    # Process pending states (failed, needs_human, awaiting_review)
    for job in store.fetchall(
        "SELECT * FROM jobs WHERE state IN ('failed', 'needs_human', 'awaiting_review')"
        " AND COALESCE(title,'')<>'' AND COALESCE(worktree,'')<>''"
        " ORDER BY created_at"
    ):
        job_id = str(job["id"])
        if alive is not None and alive(job):
            continue  # a live worker still exists: it is not closed or cancelled
        stop = _last_stop(store, job_id)
        if stop and any(text in stop["reason"] for text in GENUINE_BLOCKER_REASONS):
            continue  # a person's call, not an idle failed job
        # For awaiting_review jobs: check if there's an active review lock
        if str(job.get("state")) == "awaiting_review" and _has_review_lock(store, job_id):
            continue  # an active review is happening, do not cancel
        newer = store.fetchone(
            "SELECT id, state, title FROM jobs WHERE worktree=? AND id<>? AND created_at>?"
            " ORDER BY created_at DESC LIMIT 1",
            (job["worktree"], job_id, job["created_at"]),
        )
        if newer is not None:
            newer_title = str(newer.get("title") or "")
            newer_state = str(newer["state"])
            job_title = str(job.get("title") or "")
            # Check for exact title match or continuation-related titles
            is_same_title = newer_title == job_title
            is_continuation_related = _titles_are_continuation_related(job_title, newer_title)
            if is_same_title or is_continuation_related:
                event_type = "FINISHED_BY_ANOTHER" if newer_state == "done" else "SUPERSEDED"
                # For awaiting_review, allow cancellation; for failed/needs_human, use existing logic
                additional_states = ("awaiting_review",)
                if _cancel_if_stopped(store, job_id, event_type, {"by": newer["id"], "by_state": newer_state}, additional_states=additional_states):
                    closed.append(job_id)
            continue
        missing = _missing_work(job)
        if missing is not None:
            if str(job.get("state")) == "awaiting_review":
                # For awaiting_review jobs with missing work, cancel them
                if _cancel_if_stopped(store, job_id, "WORKTREE_OR_BRIEF_GONE", {"reason": missing}, additional_states=("awaiting_review",)):
                    closed.append(job_id)
            elif _cancel_if_stopped(store, job_id, "WORKTREE_OR_BRIEF_GONE", {"reason": missing}):
                closed.append(job_id)
    return closed


def handle_skipped_awaiting_review(store: Store, now: float, alive: Callable[[dict[str, Any]], bool] | None = None) -> list[str]:
    """Handle awaiting_review jobs that were skipped by AI review and cannot be retried.

    These are jobs that have been skipped from AI review (e.g., due to newer_job_exists)
    with no active review lock. They are transitioned to 'failed' state so self-recovery
    can finalize them. Genuine merge-policy human approvals and active review locks
    are NOT touched.

    Returns list of job IDs that were processed.
    """
    closed: list[str] = []
    skip_marks = ",".join("?" for _ in _TERMINAL_SKIP_REASONS)

    for job in store.fetchall(
        "SELECT * FROM jobs WHERE state='awaiting_review' AND COALESCE(title,'')<>'' AND COALESCE(worktree,'')<>''"
        " ORDER BY created_at"
    ):
        job_id = str(job["id"])
        if alive is not None and alive(job):
            continue
        if _has_review_lock(store, job_id):
            continue
        stop = _last_stop(store, job_id)
        if stop and any(text in stop["reason"] for text in GENUINE_BLOCKER_REASONS):
            continue
        skip_event = store.fetchone(
            f"SELECT sequence, payload_json FROM job_events WHERE job_id=?"
            f" AND type='AI_REVIEW_SKIPPED'"
            f" AND COALESCE(json_extract(payload_json, '$.reason'), '') IN ({skip_marks})"
            " ORDER BY sequence DESC LIMIT 1",
            (job_id, *_TERMINAL_SKIP_REASONS),
        )
        if skip_event:
            store.execute(
                "UPDATE jobs SET state='failed', updated_at=? WHERE id=?", (utc_now_iso(), job_id)
            )
            store.append_event(
                job_id, "SUPERSEDED_BY_STALE_SKIP",
                {"job_id": job_id, "reason": "awaiting_review job skipped by AI review, no active lock, no reviewer follow-up"},
            )
            closed.append(job_id)
    return closed


def recovery_try(store: Store, job_id: str) -> int:
    """Automatic tries this job already used since a person last sent it on.

    A new round is a new task: with the old tries counted, a job sent back and stopped by a leftover
    session a minute later waited two hours for its next try.
    """
    row = store.fetchone(
        "SELECT COUNT(*) AS n FROM job_events WHERE job_id=? AND type='JOB_RECOVERED' AND sequence>?",
        (job_id, round_start(store, job_id)),
    )
    return int(row["n"]) if row else 0


def next_delay(tries: int) -> float:
    """Wait before the next automatic try; the only copy of that rule."""
    return RECOVERY_DELAYS_S[min(max(0, tries), len(RECOVERY_DELAYS_S) - 1)]


#: Leave reasons that mean a person must decide; no automatic try will come.
#: "stopped too long ago" is removed: old failures are recoverable now.
PERSON_NEEDED_REASONS = (
    *(reason for reason in FINAL_REASONS if reason not in AUTO_FINAL_REASONS),
    "worktree or brief is gone",
    "no longer a git worktree",
    *GENUINE_BLOCKER_REASONS,
)


def stop_status(
    store: Store, job: dict[str, Any], now: float, *, alive: Callable[[dict[str, Any]], bool]
) -> dict[str, Any]:
    """How one stopped job presents itself: the next try, and whether a person is asked.

    This is the read side of :func:`decide` and shares every rule with it:
    the try count comes from :func:`recovery_try`, the next try time from
    :func:`next_delay`, and a person is asked exactly when decide would ask
    (the tries are exhausted) or when a leave reason means no automatic try
    can ever come. ``continues_at`` is a wall-clock epoch or None.
    """
    job_id = str(job["id"])
    tries = recovery_try(store, job_id)
    if str(job.get("state")) not in STOPPED_STATES:
        return {"recovery_try": tries, "continues_at": None, "asks_person": False}
    exhausted = store.fetchone(
        "SELECT 1 FROM job_events WHERE job_id=? AND type='RECOVERY_EXHAUSTED' AND sequence>? LIMIT 1",
        (job_id, round_start(store, job_id)),
    )
    decision = decide(store, job, now, alive=alive)
    if decision.action in ("wait", "continue"):
        stop = _last_stop(store, job_id)
        continues_at = (stop["at"] + next_delay(tries)) if stop else None
        return {"recovery_try": tries, "continues_at": continues_at, "asks_person": False}
    if decision.action == "ask":
        return {"recovery_try": tries, "continues_at": None, "asks_person": True}
    # Leave: a person is asked only when the reason says no automatic try
    # can ever come (final reason, outside the window) or a question is
    # already on record.
    asks = bool(exhausted) or any(text in decision.reason for text in PERSON_NEEDED_REASONS)
    return {"recovery_try": tries, "continues_at": None, "asks_person": asks}


def original_brief(text: str) -> str:
    return text.split(CONTINUE_MARK, 1)[0].rstrip()


def _git(worktree: str, *args: str) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=worktree, capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def continue_brief(job: dict[str, Any], reason: str, tries: int) -> str:
    """The original brief in full, then where the job stands and what to change."""
    worktree = str(job["worktree"])
    base = str(job.get("base_sha") or "")
    commits = _git(worktree, "log", "--oneline", "-20", f"{base}..HEAD") if base else ""
    changed = _git(worktree, "status", "--short")
    changed = "\n".join(changed.splitlines()[:40])
    rethink_now = tries >= RETHINK_AFTER or any(tag in reason for tag in IMMEDIATE_RETHINK_REASONS)
    rethink = [
        "This job has stopped several times or looped on verification, so the way it was tried does not work.",
        "Read the commits and the reason above, then take a different way: split the open work into pieces of",
        "at most 20 minutes and do the smallest first. If an earlier review/fixup note contradicts a passing",
        "project check (for example reverting a class or font size that a browser/layout test requires), keep",
        "the change that makes the project check pass and explain the conflict in your report instead of",
        "ping-ponging. If one point really cannot be done here, note it under remaining_issues with the reason",
        "and finish all the others.",
        "",
    ] if rethink_now else []
    return "\n".join([
        original_brief(Path(str(job["brief_path"])).read_text(encoding="utf-8", errors="replace")),
        "",
        CONTINUE_MARK,
        "",
        f"## Continue this job (try {tries + 2})",
        "",
        f"The last run stopped: {reason}",
        "",
        "Commits so far:",
        commits or "none",
        "",
        "Changed but not committed (your earlier work, still in the folder):",
        changed or "nothing",
        "",
        "Go on from here, do not start over. First commit the uncommitted work that is right and undo what is",
        "not. Then take the smallest open point of the brief, finish it, run its tests and commit, before the",
        "next one. Commit at least every 20 minutes. Do not read the same file again and again.",
        "",
        *rethink,
    ])


def _reason_already_in_brief(brief_text: str, reason: str) -> bool:
    """Whether the brief already names the reason, so it is not repeated."""
    needle = " ".join((reason or "").lower().split())
    if not needle:
        return True
    haystack = " ".join(brief_text.lower().split())
    return needle in haystack


def rejected_continue_brief(
    job: dict[str, Any],
    reason: str,
    comments: list[dict[str, Any]],
    instructions: str = "",
) -> str:
    """A follow-up brief for a rejected job: what to correct at the top, once.

    The original brief is kept in full under the continue mark, so the worker
    reads why the job was refused and what to fix before it re-reads the task.
    The reason appears once: when the original brief already holds it, it is
    not repeated. Open review comments ride along as concrete corrections.
    """
    worktree = str(job["worktree"])
    base = str(job.get("base_sha") or "")
    commits = _git(worktree, "log", "--oneline", "-20", f"{base}..HEAD") if base else ""
    changed = _git(worktree, "status", "--short")
    changed = "\n".join(changed.splitlines()[:40])
    original = ""
    brief_path = str(job.get("brief_path") or "")
    if brief_path:
        try:
            original = original_brief(Path(brief_path).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            original = ""
    parts = [original, "", CONTINUE_MARK, "", "## Fix it, keep the work: what to correct", ""]
    if reason and not _reason_already_in_brief(original, reason):
        parts += [f"The reason this work was rejected: {reason}", ""]
    corrections = []
    for comment in comments:
        where = str(comment.get("file_path") or "").strip()
        line = int(comment.get("line") or 0)
        at = f"{where}:{line}" if where and line else (where or "general")
        corrections.append(f"- {at}: {str(comment.get('body') or '').strip()}")
        suggestion = str(comment.get("suggestion") or "").strip()
        if suggestion:
            corrections.append(f"  suggested change: {suggestion}")
    if corrections:
        parts += ["Open review comments:", *corrections, ""]
    if (instructions or "").strip():
        parts += ["Extra instructions from the person who sent it back:", (instructions or "").strip(), ""]
    parts += [
        "Commits so far (kept, not thrown away):",
        commits or "none",
        "",
        "Changed but not committed (your earlier work, still in the folder):",
        changed or "nothing",
        "",
        "Go on from here, do not start over, and do not read the same file again and again. First commit the",
        "uncommitted work that is right and undo what is not. Then correct every point above, run the tests",
        "and commit. Commit at least every 20 minutes.",
        "",
    ]
    return "\n".join(parts)


def unanswered_findings(store: Store, job_id: str) -> dict[str, Any] | None:
    """The last findings when nothing followed on them, e.g. because the curator restarted right then."""
    row = store.fetchone(
        "SELECT sequence, created_at, payload_json FROM job_events WHERE job_id=? AND type='AI_REVIEW_FINDINGS'"
        " ORDER BY sequence DESC LIMIT 1",
        (job_id,),
    )
    if row is None:
        return None
    marks = ",".join("?" for _ in _FOLLOWS_FINDINGS)
    if store.fetchone(
        f"SELECT 1 FROM job_events WHERE job_id=? AND sequence>? AND type IN ({marks}) LIMIT 1",
        (job_id, row["sequence"], *_FOLLOWS_FINDINGS),
    ):
        return None
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except ValueError:
        return None
    again = store.fetchone(
        "SELECT MAX(created_at) AS at FROM job_events WHERE job_id=? AND sequence>? AND type='AI_REVIEW_RESUMED'",
        (job_id, row["sequence"]),
    )
    return {**payload, "at": iso_to_epoch((again or {}).get("at") or row["created_at"]) or 0.0}


_TERMINAL_SKIP_REASONS = (
    "newer_job_exists",
    "already_reviewed_by_person",
    "human_review_decision",
    "no_attempt",
)


def needs_review(store: Store, job: dict[str, Any], now: float) -> bool:
    """A finished job whose latest work has no verdict, and whose next try is due."""
    job_id = str(job["id"])
    if now - (iso_to_epoch(job.get("updated_at")) or now) > window_s():
        return False

    def last(types: tuple[str, ...]) -> dict[str, Any]:
        marks = ",".join("?" for _ in types)
        return store.fetchone(
            f"SELECT COALESCE(MAX(sequence), 0) AS s, MAX(created_at) AS at, COUNT(*) AS n FROM job_events"
            f" WHERE job_id=? AND type IN ({marks})",
            (job_id, *types),
        ) or {"s": 0, "at": None, "n": 0}

    left = unanswered_findings(store, job_id)
    if left is not None:
        return now - left["at"] >= REVIEW_FIRST_WAIT_S
    work = last(("ATTEMPT_STARTED",))
    if int(work["s"]) == 0 or int(last(_VERDICT_EVENTS)["s"]) > int(work["s"]):
        return False
    # Stop re-triggering jobs that already reached a terminal skip, escalated to
    # human review (AI_REVIEW_LEFT), or failed with an unreadable commit diff:
    # retrying them every pass starves every job behind them in self_recovery_once.
    skip_marks = ",".join("?" for _ in _TERMINAL_SKIP_REASONS)
    if store.fetchone(
        "SELECT 1 FROM job_events WHERE job_id=? AND sequence>? AND ("
        " type='AI_REVIEW_LEFT'"
        f" OR (type='AI_REVIEW_SKIPPED' AND COALESCE(json_extract(payload_json, '$.reason'), '') IN ({skip_marks}))"
        ") LIMIT 1",
        (job_id, int(work["s"]), *_TERMINAL_SKIP_REASONS),
    ):
        return False
    tried = store.fetchone(
        "SELECT COALESCE(SUM(COALESCE(json_extract(payload_json, '$.reason'), '')"
        " NOT IN ('reviewers full', 'no reviewer open')), 0) AS n,"
        " COUNT(*) AS total,"
        " MAX(created_at) AS at FROM job_events WHERE job_id=? AND type='AI_REVIEW_EXHAUSTED'"
        " AND sequence>?",
        (job_id, int(work["s"])),
    ) or {"n": 0, "total": 0, "at": None}
    if int(tried["n"]) >= MAX_REVIEW_RETRIES:
        last_try = tried["at"] or job.get("updated_at")
        return now - (iso_to_epoch(last_try) or now) >= LONGEST_WAIT_S
    if tried["at"]:
        backoff_step = max(int(tried["n"]), int(tried["total"]))
        wait = min(LONGEST_WAIT_S, REVIEW_RETRY_S * 2 ** max(0, backoff_step - 1))
        return now - (iso_to_epoch(tried["at"]) or now) >= wait
    return now - (iso_to_epoch(job.get("updated_at")) or now) >= REVIEW_FIRST_WAIT_S
