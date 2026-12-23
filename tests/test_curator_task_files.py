"""Unit tests for the curator markdown task-file feeder."""

from __future__ import annotations

from pathlib import Path

from curator.store import Store
from curator.task_files import parse_markdown_tasks, register_task_file, tick_task_file


def test_parse_markdown_tasks_checkboxes_and_sections():
    md = """# Backlog

## Shipped (2026-12-20)
- [ ] Should be ignored because section is Shipped

### Active Checklist
- [ ] Add dark-mode toggle \u2014 implement toggle in settings
  and persist preference.
- [x] Already finished item
- [ ] Fix timer resize bug

### Calendar policy (gateway + ui)
Implement per-user calendar ACLs with server-side capability flags.
"""
    tasks = parse_markdown_tasks(md, source_label="PENDING_TASKS.md")
    titles = [t["title"] for t in tasks]
    assert "Add dark-mode toggle" in titles
    assert "Fix timer resize bug" in titles
    assert "Calendar policy (gateway + ui)" in titles
    assert not any("Already finished" in t for t in titles)
    assert not any("Should be ignored" in t for t in titles)


def test_tick_task_file_dispatches_respecting_max_concurrent_and_completion(tmp_path: Path):
    db_path = tmp_path / "curator.db"
    store = Store(db_path)
    store.migrate()

    md_path = tmp_path / "PENDING_TASKS.md"
    md_path.write_text(
        """### Queue
- [ ] First task item
- [ ] Second task item
- [ ] Third task item
""",
        encoding="utf-8",
    )

    tf = register_task_file(
        store,
        path=str(md_path),
        repo_root=str(tmp_path),
        max_concurrent=2,
        privacy="dev",
    )

    counter = 0

    def fake_submit(payload: dict) -> dict:
        nonlocal counter
        counter += 1
        jid = f"job_test_{counter:04d}"
        store.execute(
            """INSERT INTO jobs (id, created_at, updated_at, requested_by, worktree, brief_path,
                                 kind, lane, priority, privacy, state)
               VALUES (?, '2026-12-21T00:00:00Z', '2026-12-21T00:00:00Z', 'test', ?, ?,
                       'backend_agentic', 3, 3, 'dev', 'running')""",
            (jid, str(tmp_path), "brief.md"),
        )
        return {"job_id": jid, "state": "queued"}

    res1 = tick_task_file(store, tf["id"], fake_submit, create_worktree=False)
    assert len(res1["dispatched"]) == 2
    assert res1["parsed_count"] == 3

    # Second tick while both are running dispatches nothing.
    res2 = tick_task_file(store, tf["id"], fake_submit, create_worktree=False)
    assert res2["dispatched"] == []

    # Mark first job done; third task should now dispatch.
    store.execute("UPDATE jobs SET state='done' WHERE id='job_test_0001'")
    res3 = tick_task_file(store, tf["id"], fake_submit, create_worktree=False)
    assert len(res3["dispatched"]) == 1
    assert res3["dispatched"][0]["title"] == "Third task item"

    # Re-ticking with all 3 dispatched/done never duplicates.
    res4 = tick_task_file(store, tf["id"], fake_submit, create_worktree=False)
    assert res4["dispatched"] == []
