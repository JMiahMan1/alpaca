"""Markdown task-file feeder for the curator.

Points the curator at one or more markdown files (such as ``docs/PENDING_TASKS.md``)
and keeps dispatching pending tasks into detached worktrees until the file is
worked through, without duplicating items across ticks or restarts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .store import Store, epoch_to_iso, new_id, utc_now_iso

log = logging.getLogger(__name__)

_CHECKBOX_RE = re.compile(r"^\s*[-*]\s+\[([ xX])\]\s+(.+?)\s*$")
_HEADING_RE = re.compile(r"^(#{2,4})\s+(.+?)\s*$")
_BULLET_RE = re.compile(r"^\s*[-*]\s+(.+?)\s*$")
_SKIP_SECTION_RE = re.compile(
    r"\b(shipped|done|completed|archive|archived|overview|context|decisions?\s+open)\b",
    re.IGNORECASE,
)
_DONE_INLINE_RE = re.compile(r"^\s*~~.+~~|\b(shipped\b|completed\b|\[x\])", re.IGNORECASE)
_TITLE_MAX = 120

ACTIVE_JOB_STATES = frozenset(
    {"requested", "queued", "starting", "running", "paused_checking", "cancelling"}
)
COMPLETED_JOB_STATES = frozenset({"done", "accepted"})
#: Runs that stopped without finishing; the feeder starts them again.
RETRY_JOB_STATES = frozenset({"failed", "needs_human", "rejected"})
#: ``cancelled`` is somebody's decision, so it is never retried on its own.
FAILED_JOB_STATES = RETRY_JOB_STATES | {"cancelled"}
ITEM_STATUSES = frozenset({"pending", "dispatched", "in_review", "completed", "failed"})
#: Cooldown between automatic retries of one item: base * retry number, capped.
#: Retries are never capped away; the cooldown only spaces them out.
RETRY_BACKOFF_BASE_S = 30
RETRY_BACKOFF_CAP_S = 300


def _task_key(title: str) -> str:
    norm = re.sub(r"\s+", " ", title.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _clean_title(raw: str) -> str:
    # Strip markdown bold/backticks/links for readable single-line job titles.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    # Cut overly long ": description" suffixes at colon if > 80 chars, else keep concise.
    text = " ".join(text.split()).strip(" -:")
    if len(text) > _TITLE_MAX:
        text = text[: _TITLE_MAX - 1].rstrip() + "…"
    return text


def parse_markdown_tasks(md_text: str, source_label: str = "tasks.md") -> list[dict[str, str]]:
    """Extract pending task items from a markdown document.

    Supports both:
    1. Explicit GFM checkboxes (``- [ ] Task title`` + indented continuation lines).
    2. Section-based task lists (``### Section`` with ``- bullet`` items or a
       section paragraph when no ``- [ ]`` / ``- [x]`` checkboxes appear in the
       section), skipping sections or items marked Shipped/Done/Completed.
    """
    lines = md_text.splitlines()
    tasks: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    def add_task(title: str, section: str, body: str) -> None:
        cleaned = _clean_title(title)
        if len(cleaned.replace(" ", "")) < 3:
            return
        if _DONE_INLINE_RE.search(cleaned):
            return
        key = _task_key(cleaned)
        if key in seen_keys:
            return
        seen_keys.add(key)
        brief = (
            f"# {cleaned}\n\n"
            f"Source: {source_label}" + (f" ({section})" if section else "") + "\n\n"
            f"{body.strip()}\n\n"
            "Instructions:\n"
            "- Implement this task cleanly in this repository.\n"
            "- Add or update focused unit/integration tests and run them to verify.\n"
            "- Commit your changes cleanly in git before finishing.\n"
        )
        tasks.append({"task_key": key, "title": cleaned, "brief": brief})

    # Split into ### sections (or top-level chunks under ## headings).
    sections: list[tuple[str, int, list[str]]] = []
    current_heading = ""
    current_level = 0
    current_lines: list[str] = []

    for line in lines:
        hm = _HEADING_RE.match(line)
        if hm:
            if current_lines or current_heading:
                sections.append((current_heading, current_level, current_lines))
            current_level = len(hm.group(1))
            current_heading = hm.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines or current_heading:
        sections.append((current_heading, current_level, current_lines))

    for heading, level, sec_lines in sections:
        if heading and _SKIP_SECTION_RE.search(heading):
            continue

        # Pass 1 within section: check if this section uses checkboxes.
        has_checkbox = any(_CHECKBOX_RE.match(ln) for ln in sec_lines)
        if has_checkbox:
            idx = 0
            while idx < len(sec_lines):
                cm = _CHECKBOX_RE.match(sec_lines[idx])
                if not cm:
                    idx += 1
                    continue
                mark, item_head = cm.group(1), cm.group(2)
                block = [item_head]
                idx += 1
                while idx < len(sec_lines):
                    nxt = sec_lines[idx]
                    if _CHECKBOX_RE.match(nxt) or _HEADING_RE.match(nxt):
                        break
                    if nxt.strip() == "" and idx + 1 < len(sec_lines) and _BULLET_RE.match(sec_lines[idx + 1]):
                        break
                    if nxt.strip():
                        block.append(nxt.strip())
                    idx += 1
                if mark == " ":
                    raw_title = item_head.split(" \u2014 ", 1)[0].split(": ", 1)[0]
                    if len(raw_title.strip()) < 10:
                        raw_title = item_head
                    add_task(raw_title, heading, "\n".join(block))
            continue

        # Pass 2: plain ### subsections without checkboxes (only ### level 3+,
        # so ## top-level intro/overview headings are not mistaken for tasks).
        if level < 3 or not heading:
            continue
        sec_text = "\n".join(sec_lines).strip()
        if not sec_text or _DONE_INLINE_RE.search(heading):
            continue

        # Collect top-level bullets if any exist; otherwise treat the ### section as one task.
        bullets: list[list[str]] = []
        idx = 0
        while idx < len(sec_lines):
            bm = _BULLET_RE.match(sec_lines[idx])
            if bm and not sec_lines[idx].startswith(("  ", "\t")):
                block = [bm.group(1)]
                idx += 1
                while idx < len(sec_lines):
                    nxt = sec_lines[idx]
                    if _BULLET_RE.match(nxt) and not nxt.startswith(("  ", "\t")):
                        break
                    if nxt.strip():
                        block.append(nxt.strip())
                    idx += 1
                bullets.append(block)
            else:
                idx += 1

        if bullets:
            for block in bullets:
                head_line = block[0]
                if _DONE_INLINE_RE.search(head_line):
                    continue
                if "design only" in head_line.lower():
                    continue
                raw_title = head_line.split(" (`", 1)[0].split(": ", 1)[0]
                if len(_clean_title(raw_title)) < 8:
                    raw_title = head_line
                add_task(raw_title, heading, "\n".join(block))
        else:
            add_task(heading, heading, sec_text)

    return tasks


def ensure_detached_worktree(repo_root: str, worktree_path: str) -> str:
    """Create a detached git worktree for a task if it does not already exist."""
    wt = Path(worktree_path)
    if (wt / ".git").exists():
        return str(wt)
    wt.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-C", repo_root, "worktree", "add", "--detach", str(wt), "HEAD"],
        capture_output=True,
        text=True, errors="replace",
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree add failed for {wt}: {proc.stderr.strip() or proc.stdout.strip()}")
    return str(wt)


def register_task_file(
    store: Store,
    *,
    path: str,
    repo_root: str,
    worktree_prefix: str | None = None,
    privacy: str = "dev",
    kind: str = "backend_agentic",
    harness: str = "opencode",
    model: str | None = None,
    lane: int = 3,
    priority: int = 3,
    max_concurrent: int = 2,
    enabled: bool = True,
) -> dict[str, Any]:
    """Insert or update a registered markdown task file."""
    resolved_path = str(Path(path).expanduser().resolve())
    resolved_repo = str(Path(repo_root).expanduser().resolve())
    now = utc_now_iso()
    existing = store.fetchone("SELECT id FROM task_files WHERE path=?", (resolved_path,))
    if existing is not None:
        tf_id = str(existing["id"])
        store.execute(
            """UPDATE task_files
               SET repo_root=?, worktree_prefix=?, privacy=?, kind=?, harness=?,
                   model=?, lane=?, priority=?, max_concurrent=?, enabled=?,
                   last_error=NULL, updated_at=?
               WHERE id=?""",
            (
                resolved_repo,
                worktree_prefix,
                privacy,
                kind,
                harness,
                model,
                lane,
                priority,
                max_concurrent,
                1 if enabled else 0,
                now,
                tf_id,
            ),
        )
    else:
        tf_id = new_id("tf")
        store.execute(
            """INSERT INTO task_files
               (id, path, repo_root, worktree_prefix, privacy, kind, harness,
                model, lane, priority, max_concurrent, enabled, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                tf_id,
                resolved_path,
                resolved_repo,
                worktree_prefix,
                privacy,
                kind,
                harness,
                model,
                lane,
                priority,
                max_concurrent,
                1 if enabled else 0,
                now,
                now,
            ),
        )
    row = store.fetchone("SELECT * FROM task_files WHERE id=?", (tf_id,))
    return dict(row) if row is not None else {"id": tf_id}


def summarize_task_file(store: Store, tf_row: dict[str, Any]) -> dict[str, Any]:
    counts = {"pending": 0, "dispatched": 0, "in_review": 0, "completed": 0, "failed": 0, "total": 0}
    rows = store.fetchall(
        "SELECT status, COUNT(*) AS n FROM task_file_items WHERE task_file_id=? GROUP BY status",
        (tf_row["id"],),
    )
    for r in rows:
        st = str(r["status"])
        n = int(r["n"])
        counts[st] = counts.get(st, 0) + n
        counts["total"] += n
    return {**tf_row, "enabled": bool(tf_row["enabled"]), "counts": counts}


def _stop_reason(store: Store, job_id: str) -> str:
    """Why a job last stopped, from its own events."""
    row = store.fetchone(
        "SELECT payload_json FROM job_events WHERE job_id=? AND type IN ('FAILED', 'JOB_NEEDS_HUMAN', 'REVIEWED')"
        " ORDER BY sequence DESC LIMIT 1",
        (job_id,),
    )
    try:
        payload = json.loads((row or {}).get("payload_json") or "{}")
        return str(payload.get("reason") or payload.get("note") or "")[:1000]
    except ValueError:
        return ""


def _sync_item(store: Store, item: dict[str, Any], job_id: str, jstate: str, now: str) -> None:
    """Make one item's status say what its job's state says.

    Conditional on the status and job it was read with, so a change made in
    the meantime (an operator's PATCH) is never overwritten.
    """
    status = str(item["status"])
    retries = int(item["retries"] or 0)
    new_job: str | None = job_id
    reason = item["last_reason"]
    auto = 0
    if jstate in COMPLETED_JOB_STATES:
        new, auto = "completed", 1
    elif jstate == "awaiting_review":
        new = "in_review"
    elif jstate in ACTIVE_JOB_STATES:
        new = "dispatched"
    elif jstate in FAILED_JOB_STATES or not jstate:
        reason = _stop_reason(store, job_id) or f"job ended {jstate or 'missing'}"
        if jstate == "needs_human" and _genuine_question(store, job_id):
            # A concrete question is on record: the UI question path keeps
            # surfacing this job and only a person's answer moves it. A
            # replacement run would only race the question.
            return
        if jstate in RETRY_JOB_STATES:
            # Retryable stop (failed, needs_human, rejected): the item goes
            # back to pending and runs again, with a cooldown that grows with
            # the retry count so a broken run cannot spin tightly. There is no
            # retry cap: while the task file is enabled the work keeps going.
            backoff_s = min(RETRY_BACKOFF_CAP_S, RETRY_BACKOFF_BASE_S * (retries + 1))
            new = "pending"
            retries += 1
            new_job = None
            next_retry_at = epoch_to_iso(time.time() + backoff_s)
            store.execute(
                "UPDATE task_file_items SET status=?, job_id=?, retries=?, last_reason=?, auto_completed=?,"
                " updated_at=?, next_retry_at=? WHERE id=? AND status=? AND job_id=?",
                (new, new_job, retries, reason, auto, now, next_retry_at, item["id"], status, job_id),
            )
            return
        # cancelled (or a job row that vanished): somebody's decision, not retried.
        new = "failed"
    else:
        return
    if not jstate and status == "completed":
        return  # the job row was pruned after it finished
    if new == status and auto == int(item["auto_completed"] or 0):
        return
    store.execute(
        "UPDATE task_file_items SET status=?, job_id=?, retries=?, last_reason=?, auto_completed=?, updated_at=?"
        " WHERE id=? AND status=? AND job_id=?",
        (new, new_job, retries, reason, auto, now, item["id"], status, job_id),
    )


def _genuine_question(store: Store, job_id: str) -> bool:
    """True when a needs_human job carries a concrete question for a person.

    Self-recovery records ``RECOVERY_EXHAUSTED`` when it has tried everything
    it can and a person's answer is the only way on. Routine stops do not
    carry the event and are retried like any other retryable stop.
    """
    return (
        store.fetchone(
            "SELECT 1 FROM job_events WHERE job_id=? AND type='RECOVERY_EXHAUSTED' LIMIT 1", (job_id,)
        )
        is not None
    )


def _git(worktree: str, *args: str) -> str:
    """One read-only git call for retry context; empty on any problem."""
    if not worktree:
        return ""
    try:
        proc = subprocess.run(
            ["git", "-C", worktree, *args], capture_output=True, text=True, errors="replace", timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _prior_runs(store: Store, task_file_id: str, worktree: str | None) -> list[str]:
    """Ids and states of earlier jobs of this item in its worktree, newest first."""
    if not worktree:
        return []
    rows = store.fetchall(
        "SELECT id, state FROM jobs WHERE requested_by=? AND worktree=? ORDER BY created_at DESC LIMIT 3",
        (f"taskfile:{task_file_id}", worktree),
    )
    return [f"{r['id']} ({r['state']})" for r in rows]


def _worktree_busy(store: Store, worktree: str) -> bool:
    marks = ",".join("?" for _ in ACTIVE_JOB_STATES)
    return store.fetchone(
        f"SELECT 1 FROM jobs WHERE worktree=? AND state IN ({marks}) LIMIT 1",
        (worktree, *sorted(ACTIVE_JOB_STATES)),
    ) is not None


def _brief_for(item: dict[str, Any], store: Store | None = None, worktree: str | None = None) -> str:
    """The stored brief plus retry guidance: which retry, why the last run stopped, how to change course."""
    brief = str(item["brief"])
    retries = int(item["retries"] or 0)
    if not retries:
        return brief
    reason = item.get("last_reason") or "no reason recorded"
    lines = [
        brief,
        f"This is retry {retries}. The previous run stopped: {reason}",
        "- Its commits and uncommitted files are still in this worktree. Review them first and build on what is correct.",
        "- Do not repeat the same failing loop: change approach, or split the task into smaller pieces.",
        "- Commit working progress early.",
    ]
    if store is not None:
        prior = _prior_runs(store, str(item["task_file_id"]), worktree)
        if prior:
            lines.append(f"- Prior runs of this item: {', '.join(prior)}.")
    commits = _git(worktree, "log", "--oneline", "-5")
    if commits:
        lines.append("- Recent commits in this worktree:\n" + "\n".join(f"  {c}" for c in commits.splitlines()))
    if retries >= 3:
        lines.append(
            "- This has stopped repeatedly: the task may be too large for a single run."
            " Split it and finish one piece per run."
        )
    if any(kw in reason.lower() for kw in ("provider", "credential", "api key", "timeout", "rate limit")):
        lines.append(
            "- The stop reason suggests a provider or credential problem; it may be transient."
            " Pick a different model or route if you can."
        )
    return "\n".join(lines)


def set_task_file_item(
    store: Store, task_file_id: str, item_id: str, *, status: str | None = None, job_id: str | None = None
) -> dict[str, Any] | None:
    """An operator's correction: link an item to a job and/or set its status."""
    updates, params = ["auto_completed=0", "updated_at=?"], [utc_now_iso()]
    if status is not None:
        updates.append("status=?")
        params.append(status)
        if status == "pending":
            updates.append("retries=0")
            updates.append("next_retry_at=NULL")
    if job_id is not None:
        updates.append("job_id=?")
        params.append(job_id)
    store.execute(
        f"UPDATE task_file_items SET {', '.join(updates)} WHERE id=? AND task_file_id=?",
        (*params, item_id, task_file_id),
    )
    row = store.fetchone(
        "SELECT id, title, status, job_id, retries, last_reason FROM task_file_items WHERE id=? AND task_file_id=?",
        (item_id, task_file_id),
    )
    return dict(row) if row is not None else None


def tick_task_file(
    store: Store,
    task_file_id: str,
    submit_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    retry_failed: bool = False,
    create_worktree: bool = True,
) -> dict[str, Any]:
    """Re-parse a markdown task file, sync job statuses, and dispatch up to max_concurrent."""
    row = store.fetchone("SELECT * FROM task_files WHERE id=?", (task_file_id,))
    if row is None:
        raise KeyError(task_file_id)
    tf = dict(row)
    now = utc_now_iso()
    md_path = Path(tf["path"])
    if not md_path.is_file():
        err = f"task file not found: {md_path}"
        store.execute(
            "UPDATE task_files SET last_tick_at=?, last_error=?, updated_at=? WHERE id=?",
            (now, err, now, task_file_id),
        )
        return {"task_file_id": task_file_id, "dispatched": [], "error": err}

    try:
        md_text = md_path.read_text(encoding="utf-8")
    except OSError as exc:
        err = f"could not read {md_path}: {exc}"
        store.execute(
            "UPDATE task_files SET last_tick_at=?, last_error=?, updated_at=? WHERE id=?",
            (now, err, now, task_file_id),
        )
        return {"task_file_id": task_file_id, "dispatched": [], "error": err}

    parsed = parse_markdown_tasks(md_text, source_label=md_path.name)
    parsed_keys = {t["task_key"] for t in parsed}

    # Sync existing items against jobs table.
    existing_items = store.fetchall(
        "SELECT * FROM task_file_items WHERE task_file_id=? ORDER BY created_at ASC",
        (task_file_id,),
    )
    existing_by_key = {str(r["task_key"]): dict(r) for r in existing_items}

    active_count = 0
    for item in existing_items:
        st = str(item["status"])
        job_id = item["job_id"]
        # An explicit retry_failed clears a terminal failure by hand.
        if retry_failed and st == "failed":
            store.execute(
                "UPDATE task_file_items SET status='pending', job_id=NULL, retries=0, next_retry_at=NULL,"
                " updated_at=? WHERE id=?",
                (now, item["id"]),
            )
            st = "pending"
            job_id = None
        revisit = st in ("dispatched", "in_review") or (st == "completed" and item["auto_completed"])
        if revisit and job_id:
            jrow = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            jstate = str(jrow["state"]) if jrow is not None else ""
            if jstate in ACTIVE_JOB_STATES:
                active_count += 1
            _sync_item(store, dict(item), str(job_id), jstate, now)
        elif st == "pending" and str(item["task_key"]) not in parsed_keys:
            # Task was checked off or removed from the .md file externally.
            store.execute(
                "UPDATE task_file_items SET status='completed', updated_at=? WHERE id=?",
                (now, item["id"]),
            )

    # Insert newly discovered tasks from the markdown file.
    for task in parsed:
        if task["task_key"] in existing_by_key:
            continue
        store.execute(
            """INSERT INTO task_file_items
               (id, task_file_id, task_key, title, brief, status, created_at, updated_at)
               VALUES (?,?,?,?,?,'pending',?,?)""",
            (new_id("tfi"), task_file_id, task["task_key"], task["title"], task["brief"], now, now),
        )

    dispatched: list[dict[str, Any]] = []
    last_error: str | None = None
    if tf["enabled"]:
        slots = max(0, int(tf["max_concurrent"] or 1) - active_count)
        if slots > 0:
            pending_rows = store.fetchall(
                "SELECT * FROM task_file_items WHERE task_file_id=? AND status='pending'"
                " AND (next_retry_at IS NULL OR next_retry_at <= ?) ORDER BY created_at ASC",
                (task_file_id, now),
            )
            repo_root = str(tf["repo_root"])
            prefix = tf.get("worktree_prefix") or str(
                Path(repo_root).parent / f"{Path(repo_root).name}-tf"
            )
            for pitem in pending_rows:
                if len(dispatched) >= slots:
                    break
                if create_worktree and _worktree_busy(store, f"{prefix}-{pitem['task_key'][:8]}"):
                    continue
                try:
                    wt_path = (
                        ensure_detached_worktree(repo_root, f"{prefix}-{pitem['task_key'][:8]}")
                        if create_worktree
                        else repo_root
                    )
                    payload: dict[str, Any] = {
                        "worktree": wt_path,
                        "brief": _brief_for(dict(pitem), store, wt_path),
                        "title": str(pitem["title"]),
                        "kind": str(tf["kind"] or "backend_agentic"),
                        "privacy": str(tf["privacy"] or "dev"),
                        "harness": str(tf["harness"] or "opencode"),
                        "lane": int(tf["lane"] if tf["lane"] is not None else 3),
                        "priority": int(tf["priority"] if tf["priority"] is not None else 3),
                        "requested_by": f"taskfile:{task_file_id}",
                    }
                    if tf.get("model"):
                        payload["model"] = str(tf["model"])
                    res = submit_fn(payload)
                    jid = str(res.get("job_id") or "")
                    if not jid:
                        raise RuntimeError(f"submit returned no job_id for {pitem['title']}")
                    store.execute(
                        "UPDATE task_file_items SET status='dispatched', job_id=?, worktree=?, next_retry_at=NULL,"
                        " updated_at=? WHERE id=?",
                        (jid, wt_path, utc_now_iso(), pitem["id"]),
                    )
                    dispatched.append({"item_id": pitem["id"], "title": pitem["title"], "job_id": jid})
                except Exception as exc:
                    log.exception("task_file %s failed to dispatch %s", task_file_id, pitem["title"])
                    last_error = str(exc)
                    break

    store.execute(
        "UPDATE task_files SET last_tick_at=?, last_error=?, updated_at=? WHERE id=?",
        (utc_now_iso(), last_error, utc_now_iso(), task_file_id),
    )
    return {
        "task_file_id": task_file_id,
        "parsed_count": len(parsed),
        "dispatched": dispatched,
        "error": last_error,
    }


def tick_all_task_files(
    store: Store,
    submit_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    create_worktree: bool = True,
) -> list[dict[str, Any]]:
    rows = store.fetchall("SELECT id FROM task_files WHERE enabled=1 ORDER BY created_at ASC")
    results: list[dict[str, Any]] = []
    for r in rows:
        try:
            results.append(tick_task_file(store, str(r["id"]), submit_fn, create_worktree=create_worktree))
        except Exception as exc:
            log.exception("tick_task_file failed for %s", r["id"])
            results.append({"task_file_id": str(r["id"]), "dispatched": [], "error": str(exc)})
    return results


def migrate_retry_exhausted_items(store: Store) -> dict[str, int]:
    """One-time migration to revive old retry-exhausted failed items.

    Converts items that were auto-failed due to retry exhaustion into pending
    status so they can resume automatic retry with the new cooldown mechanism.
    Items that are explicitly cancelled or disabled stay as failed.
    Returns counts: {converted, skipped_cancelled, skipped_disabled, skipped_recent}.
    """
    now = utc_now_iso()
    backoff_s = min(RETRY_BACKOFF_CAP_S, RETRY_BACKOFF_BASE_S * 1)  # First retry
    next_retry_at = epoch_to_iso(time.time() + backoff_s)

    results = {"converted": 0, "skipped_cancelled": 0, "skipped_disabled": 0, "skipped_recent": 0}

    # Get all failed items for enabled task files
    rows = store.fetchall(
        """SELECT tfi.id, tfi.task_file_id, tfi.task_key, tfi.title, tfi.retries, tfi.last_reason
           FROM task_file_items tfi
           JOIN task_files tf ON tfi.task_file_id = tf.id
           WHERE tfi.status = 'failed' AND tf.enabled = 1"""
    )

    for row in rows:
        item_id = str(row["id"])
        last_reason = str(row.get("last_reason") or "").lower()

        # Skip items that were explicitly cancelled
        if "cancelled" in last_reason or "disabled" in last_reason:
            results["skipped_cancelled"] += 1
            continue

        # Migrate: reset to pending with retry=1 and cooldown
        store.execute(
            "UPDATE task_file_items SET status='pending', job_id=NULL, retries=?, "
            " last_reason=?, next_retry_at=?, updated_at=? WHERE id=?",
            (1, last_reason if last_reason else "retry exhaustion", next_retry_at, now, item_id),
        )
        results["converted"] += 1

    return results


# =============================================================================
