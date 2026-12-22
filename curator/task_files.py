"""Markdown task-file feeder for the curator.

Points the curator at one or more markdown files (such as ``docs/PENDING_TASKS.md``)
and keeps dispatching pending tasks into detached worktrees until the file is
worked through, without duplicating items across ticks or restarts.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .store import Store, new_id, utc_now_iso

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
COMPLETED_JOB_STATES = frozenset({"done", "awaiting_review", "accepted"})
FAILED_JOB_STATES = frozenset({"failed", "cancelled"})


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
                    raw_title = item_head.split(" — ", 1)[0].split(": ", 1)[0]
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
        text=True,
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
    counts = {"pending": 0, "dispatched": 0, "completed": 0, "failed": 0, "total": 0}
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
        if retry_failed and st == "failed":
            store.execute(
                "UPDATE task_file_items SET status='pending', job_id=NULL, updated_at=? WHERE id=?",
                (now, item["id"]),
            )
            st = "pending"
            job_id = None
        if st == "dispatched" and job_id:
            jrow = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
            jstate = str(jrow["state"]) if jrow is not None else ""
            if jstate in COMPLETED_JOB_STATES:
                store.execute(
                    "UPDATE task_file_items SET status='completed', updated_at=? WHERE id=?",
                    (now, item["id"]),
                )
            elif jstate in FAILED_JOB_STATES:
                store.execute(
                    "UPDATE task_file_items SET status='failed', updated_at=? WHERE id=?",
                    (now, item["id"]),
                )
            elif jstate in ACTIVE_JOB_STATES:
                active_count += 1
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
                "SELECT * FROM task_file_items WHERE task_file_id=? AND status='pending' ORDER BY created_at ASC LIMIT ?",
                (task_file_id, slots),
            )
            repo_root = str(tf["repo_root"])
            prefix = tf.get("worktree_prefix") or str(
                Path(repo_root).parent / f"{Path(repo_root).name}-tf"
            )
            for pitem in pending_rows:
                try:
                    wt_path = (
                        ensure_detached_worktree(repo_root, f"{prefix}-{pitem['task_key'][:8]}")
                        if create_worktree
                        else repo_root
                    )
                    payload: dict[str, Any] = {
                        "worktree": wt_path,
                        "brief": str(pitem["brief"]),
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
                    jid = str(res["job_id"])
                    store.execute(
                        "UPDATE task_file_items SET status='dispatched', job_id=?, worktree=?, updated_at=? WHERE id=?",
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
