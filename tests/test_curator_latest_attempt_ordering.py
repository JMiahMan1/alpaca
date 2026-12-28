"""Regression tests ensuring Curator API reports the active/newest attempt, not the highest attempt_number."""

from __future__ import annotations

from pathlib import Path

from curator.api import CuratorAPI
from curator.store import Store


def test_overview_and_log_tail_pick_newest_active_attempt_across_route_rotations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = Store(tmp_path / "curator.db")
    store.migrate()

    now1 = "2026-12-28T06:30:00+00:00"
    now2 = "2026-12-28T06:40:00+00:00"
    now3 = "2026-12-28T07:10:00+00:00"

    store.execute("INSERT INTO providers (id, adapter, created_at) VALUES ('local_proxy', 'openai', ?)", (now1,))
    store.execute("INSERT INTO providers (id, adapter, created_at) VALUES ('openrouter', 'openai', ?)", (now1,))
    store.execute("INSERT INTO models (id, created_at) VALUES ('local-qwen', ?)", (now1,))
    store.execute("INSERT INTO models (id, created_at) VALUES ('remote-flint', ?)", (now1,))
    store.execute(
        "INSERT INTO routes (id, provider_id, model_id, native_id, privacy_class, enabled, first_seen_at, last_seen_at) "
        "VALUES ('r_local', 'local_proxy', 'local-qwen', 'alpaca-local/Qwen4-35B-A3B', 'local', 1, ?, ?)",
        (now1, now1),
    )
    store.execute(
        "INSERT INTO routes (id, provider_id, model_id, native_id, privacy_class, enabled, first_seen_at, last_seen_at) "
        "VALUES ('r_remote', 'openrouter', 'remote-flint', 'openrouter/recursive/flint-v1.1:free', 'hosted', 1, ?, ?)",
        (now1, now1),
    )
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_rot', ?, 'running', ?, ?)",
        (str(tmp_path), now1, now3),
    )
    # Earlier route ran 3 attempts (attempt_number=3) and finished.
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, exit_code, error_class, result_class) "
        "VALUES ('att_old_local', 'job_rot', 'r_local', 3, ?, ?, 0, 'verification_failed', 'finished')",
        (now1, now2),
    )
    # Newer active route started at attempt_number=1 (ended_at IS NULL).
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, result_class) "
        "VALUES ('att_live_remote', 'job_rot', 'r_remote', 1, ?, NULL, 'running')",
        (now3,),
    )

    att_dir = Path("data/curator/jobs/job_rot/attempts")
    att_dir.mkdir(parents=True, exist_ok=True)
    (att_dir / "att_old_local.log").write_text("stale local log line\n", encoding="utf-8")
    (att_dir / "att_live_remote.log").write_text("live remote log line\n", encoding="utf-8")

    api = CuratorAPI(store)
    overview = api.jobs_overview(active_only=True)
    assert len(overview) == 1
    entry = overview[0]
    assert entry["model"] == "openrouter/recursive/flint-v1.1:free"
    assert entry["model_provider_id"] == "openrouter"
    assert entry["is_local_model"] is False
    assert entry["log_tail"] == ["live remote log line"]
