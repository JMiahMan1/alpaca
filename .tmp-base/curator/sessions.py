"""Harness session enumeration, interruption, and the cleanup sweep.

The session list is always returned whole and unsorted. Interrupts are by
session ID for sessions in the job worktree active in the last 15 minutes, and
the cleanup sweep touches only job worktrees and probe directories: a session
idle more than 45 minutes is deleted, the newest session per worktree is kept
until it has been idle more than 3 hours, and the owner's own sessions in home
or repository roots are never touched.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .harness import (
    HarnessClient,
    canonical,
    session_created,
    session_directory,
    session_id,
    session_updated,
)
from .store import Store, new_id, utc_now_iso

# A job worktree lives under ``/.worktrees/``; probes run in an empty scratch
# directory. Everything else is the owner's own session and is never touched.
WORKTREE_MARKER = "/.worktrees/"
IDLE_DELETE_MIN = 45
KEEP_NEWEST_MIN = 180
ACTIVE_WINDOW_S = 900  # sessions active in the last 15 minutes
LEFTOVER_WINDOW_S = 24 * 3600


@dataclass
class HarnessSession:
    """One normalized harness session."""

    id: str
    directory: str
    updated_epoch: float | None
    raw: dict[str, Any] = field(default_factory=dict)

    def age_s(self, now: float) -> float | None:
        if self.updated_epoch is None:
            return None
        return max(0.0, now - self.updated_epoch)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "directory": self.directory,
            "updated_epoch": self.updated_epoch,
            "age_s": self.age_s(time.time()),
        }


def normalize_session(raw: dict[str, Any]) -> HarnessSession:
    return HarnessSession(
        id=session_id(raw),
        directory=session_directory(raw),
        updated_epoch=session_updated(raw),
        raw=raw,
    )


def list_sessions(client: HarnessClient, *, cwd: str) -> list[HarnessSession]:
    """Enumerate every session in the project, unsorted and untruncated."""
    rows = client.list_sessions(cwd=cwd)
    return [normalize_session(row) for row in rows if session_id(row)]


def sessions_in_worktree(sessions: Iterable[HarnessSession], worktree: str) -> list[HarnessSession]:
    target = canonical(worktree)
    return [session for session in sessions if session.directory == target]


def active_in_worktree(
    sessions: Iterable[HarnessSession], worktree: str, now: float, window_s: int = ACTIVE_WINDOW_S
) -> list[HarnessSession]:
    """Sessions in the job worktree that were active inside the window."""
    return [
        session
        for session in sessions_in_worktree(sessions, worktree)
        if (age := session.age_s(now)) is not None and age < window_s
    ]


def interrupt_active_in_worktree(
    client: HarnessClient,
    worktree: str,
    *,
    now: float | None = None,
    window_s: int = ACTIVE_WINDOW_S,
    cwd: str | None = None,
    log: Callable[[str], None] | None = None,
    store: Store | None = None,
    job_id: str | None = None,
    harness: str = "opencode",
) -> list[str]:
    """Interrupt every active session in the worktree by session ID.

    Killing the client does not stop the server session, so a failed run can
    leave a writer behind and two models would edit one worktree at once.
    ``harness`` names the client the sessions belong to, for the record.
    """
    moment = now if now is not None else time.time()
    sessions = list_sessions(client, cwd=cwd or worktree)
    interrupted: list[str] = []
    for session in active_in_worktree(sessions, worktree, moment, window_s):
        ok = client.interrupt_session(session.id, cwd=cwd or worktree)
        if ok:
            interrupted.append(session.id)
            message = f"interrupted leftover session {session.id} in {worktree}"
            _log(log, message)
            if store is not None and job_id is not None:
                _record_session_action(store, job_id, "interrupt", session, message, harness=harness)
    if not interrupted:
        _log(log, f"no active sessions to interrupt in {worktree}")
    return interrupted


def interrupt_leftovers(
    client: HarnessClient, *, begun: float, keep: Collection[str], cwd: str, window_s: int = LEFTOVER_WINDOW_S
) -> list[str]:
    """End what an earlier Curator left running, once, right after a start.

    The OpenCode service goes on with unfinished sessions when it starts again, also with those
    nobody waits for any more. ``begun`` is when this Curator started: whatever began later is its
    own. Reviews, probes and lessons run in temporary folders, and only those are looked at: a job's
    session is ended or continued by the job itself, and the owner's folders are never touched.
    """
    ended = []
    temporary = Path(canonical(tempfile.gettempdir()))
    for session in list_sessions(client, cwd=cwd):
        created, age = session_created(session.raw), session.age_s(begun)
        if session.id in keep or temporary not in Path(session.directory).parents:
            continue
        if created is None or created >= begun or age is None or age > window_s:
            continue
        if client.interrupt_session(session.id, cwd=cwd):
            ended.append(session.id)
    return ended


def verify_no_writer(
    client: HarnessClient,
    worktree: str,
    *,
    now: float | None = None,
    window_s: int = ACTIVE_WINDOW_S,
    cwd: str | None = None,
    exclude: Iterable[str] = (),
) -> bool:
    """Confirm the absence of a writer before releasing the next attempt.

    A finished attempt's own session is not a writer; another recent session in
    the same worktree is, because two models must never edit one worktree.
    """
    moment = now if now is not None else time.time()
    sessions = list_sessions(client, cwd=cwd or worktree)
    owned = set(exclude)
    others = [session for session in sessions if session.id not in owned]
    return not active_in_worktree(others, worktree, moment, window_s)


def is_job_dir(directory: str, probe_dirs: Sequence[str] = (), job_dirs: Sequence[str] = ()) -> bool:
    """True for a job worktree or a probe directory; user dirs are never ours.

    A configured job directory is always ours, wherever it lives: the sweep is
    told which worktrees belong to jobs, and that list decides, not the path
    shape alone.
    """
    if not directory:
        return False
    normalized = canonical(directory)
    if WORKTREE_MARKER in normalized:
        return True
    if any(normalized == canonical(probe) for probe in probe_dirs):
        return True
    return any(normalized == canonical(configured) for configured in job_dirs)


@dataclass
class SweepResult:
    """Counts and actions from one cleanup sweep."""

    deleted: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    skipped_user: int = 0
    actions: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "deleted": list(self.deleted),
            "kept": list(self.kept),
            "skipped_user": self.skipped_user,
            "actions": list(self.actions),
        }

    def summary(self, dry_run: bool = False) -> str:
        verb = "would delete" if dry_run else "deleted"
        return (
            f"{verb} {len(self.deleted)}, kept {len(self.kept)} (active or newest), "
            f"left {self.skipped_user} user sessions untouched"
        )


def cleanup_sweep(
    client: HarnessClient,
    *,
    job_dirs: Sequence[str] = (),
    probe_dirs: Sequence[str] = (),
    now: float | None = None,
    dry_run: bool = False,
    log: Callable[[str], None] | None = None,
    idle_delete_min: int = IDLE_DELETE_MIN,
    keep_newest_min: int = KEEP_NEWEST_MIN,
    delete: Callable[[str], bool] | None = None,
    cwd: str | None = None,
    keep: Collection[str] = (),
) -> SweepResult:
    """The session cleanup sweep over job worktrees and probe directories.

    Sessions in ``keep`` stay however long they were idle: a job that waits
    for a free model goes on in its session hours later.
    """
    moment = now if now is not None else time.time()
    ours = list(job_dirs) + list(probe_dirs)
    sessions = list_sessions(client, cwd=cwd or (ours[0] if ours else "."))
    by_dir: dict[str, list[HarnessSession]] = {}
    for session in sessions:
        by_dir.setdefault(session.directory, []).append(session)
    result = SweepResult()
    for directory, items in by_dir.items():
        if not is_job_dir(directory, probe_dirs, job_dirs):
            result.skipped_user += len(items)
            continue
        ordered = sorted(items, key=lambda session: session.updated_epoch or 0.0, reverse=True)
        for index, session in enumerate(ordered):
            age = session.age_s(moment)
            idle_minutes = (age or 0.0) / 60.0
            limit = keep_newest_min if index == 0 else idle_delete_min
            if session.id not in keep and idle_minutes > limit:
                if dry_run:
                    message = f"would delete {session.id} idle {idle_minutes:.0f}m in {directory}"
                    result.deleted.append(session.id)
                else:
                    ok = delete(session.id) if delete is not None else _delete_session(client, session.id, cwd)
                    if not ok:
                        result.kept.append(session.id)
                        continue
                    result.deleted.append(session.id)
                    message = f"deleted {session.id} idle {idle_minutes:.0f}m in {directory}"
                result.actions.append(message)
                _log(log, message)
            else:
                result.kept.append(session.id)
    summary = result.summary(dry_run)
    result.actions.append(summary)
    _log(log, summary)
    return result


def _delete_session(client: HarnessClient, session_id_value: str, cwd: str | None) -> bool:
    delete = getattr(client, "delete_session", None)
    if callable(delete):
        return bool(delete(session_id_value, cwd=cwd or "."))
    return False


def record_sweep(
    store: Store,
    result: SweepResult,
    *,
    job_id: str | None = None,
    dry_run: bool = False,
) -> str:
    """Persist a sweep with its evidence.

    A sweep tied to a real job is a supervisor action on that job's events. A
    sweep with no job (the CLI ``sweep`` command) goes to ``sweep_log``:
    ``job_events`` names a real job through a foreign key, so writing one under
    a label would fail every standalone sweep.
    """
    action_id = new_id("sweep")
    real_job = job_id is not None and store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is not None
    if real_job:
        store.execute(
            "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at, dedupe_key)"
            " VALUES (?,?,?,?,?,?)",
            (
                job_id,
                _next_sequence(store, job_id),
                "supervisor_action",
                _json_dumps(
                    {
                        "action": "session_cleanup_sweep",
                        "deleted": len(result.deleted),
                        "kept": len(result.kept),
                        "skipped_user": result.skipped_user,
                        "dry_run": dry_run,
                        "summary": result.summary(dry_run),
                    }
                ),
                utc_now_iso(),
                action_id,
            ),
        )
        return action_id
    store.execute(
        "INSERT INTO sweep_log (id, job_id, deleted_json, kept_json, skipped_user, dry_run, created_at)"
        " VALUES (?,?,?,?,?,?,?)",
        (
            action_id,
            None,  # a sweep without a real job names no job
            _json_dumps(list(result.deleted)),
            _json_dumps(list(result.kept)),
            result.skipped_user,
            int(dry_run),
            utc_now_iso(),
        ),
    )
    return action_id


def _record_session_action(
    store: Store,
    job_id: str,
    action: str,
    session: HarnessSession,
    message: str,
    *,
    harness: str = "opencode",
) -> None:
    store.execute(
        "INSERT OR REPLACE INTO sessions (id, harness, harness_session_id, directory, last_progress_at,"
        " progress_fingerprint, state, deleted_at) VALUES (?,?,?,?,?,?,?,?)",
        (
            f"sess_{session.id}",
            harness or "opencode",
            session.id,
            session.directory,
            utc_now_iso(),
            "",
            action,
            None,
        ),
    )
    store.execute(
        "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at, dedupe_key)"
        " VALUES (?,?,?,?,?,?)",
        (job_id, _next_sequence(store, job_id), "supervisor_action",
         _json_dumps({"action": "interrupt_session", "session_id": session.id, "message": message}),
         utc_now_iso(), new_id("evt")),
    )


def _next_sequence(store: Store, job_id: str) -> int:
    row = store.fetchone("SELECT COALESCE(MAX(sequence),0)+1 AS next FROM job_events WHERE job_id=?", (job_id,))
    return int(row["next"]) if row else 1


def _json_dumps(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, sort_keys=True)


def _log(log: Callable[[str], None] | None, message: str) -> None:
    if log is not None:
        log(message)
