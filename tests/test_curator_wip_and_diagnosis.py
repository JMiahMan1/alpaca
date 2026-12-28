"""Regression tests for maintenance WIP commit rejection and diagnosis hardening."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

import curator.api as api_mod
from curator.api import CuratorAPI
from curator.store import record_route_failure
from curator.supervisor import MAINTENANCE_WIP_SUBJECT, WorkerReport
from tests.curator_fakes import (
    Clock,
    FakeHandle,
    FakeHarness,
    commit_file,
    git_head,
    init_worktree,
    route_row,
    seed_route,
    write_worker_report,
)
from tests.test_curator_reviewer import make_store
from tests.test_curator_supervisor import create_job, job_dir, make_supervisor, write_brief

REVIEW = json.dumps(
    {
        "verdict": "needs_fixes",
        "summary": "issue",
        "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}],
    }
)
DIAGNOSIS = json.dumps(
    {
        "came_back": [{"finding": "missing test", "why": "not added yet"}],
        "next_work": ["add test in a.py"],
        "summary": "One cause.",
    }
)


def test_maintenance_wip_head_is_rejected_by_verify_completion(tmp_path, monkeypatch):
    """A 'WIP: maintenance interrupt' commit must not pass verification as finished work."""
    monkeypatch.chdir(tmp_path)
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=wt)
    supervisor = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), Clock())
    job_id = create_job(supervisor, wt, write_brief(tmp_path))
    job = supervisor.job(job_id) or {}
    job["base_sha"] = git_head(wt)

    # Simulate maintenance drain committing dirty worktree state.
    Path(wt, "draft.py").write_text("x = 1\n", encoding="utf-8")
    supervisor.git(wt).commit(MAINTENANCE_WIP_SUBJECT, "Curator <curator@localhost>")
    wip_head = git_head(wt)
    report = write_worker_report(job_dir(tmp_path, job_id), commit_sha=wip_head)

    verified, reasons = supervisor.verify_completion(job, WorkerReport.load(report), "")
    assert verified is False
    assert any(MAINTENANCE_WIP_SUBJECT in r for r in reasons)

    # Once a real commit follows the WIP commit, verification succeeds.
    real_head = commit_file(wt, "draft.py", "x = 2\n", "fix: finish feature properly")
    report2 = write_worker_report(job_dir(tmp_path, job_id), commit_sha=real_head)
    verified2, reasons2 = supervisor.verify_completion(job, WorkerReport.load(report2), "")
    assert verified2 is True
    assert reasons2 == []


def _insert_review_job(store, job_id, wt, base):
    now = datetime.now(UTC).isoformat()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, 'awaiting_review', ?, ?, 'private', '', ?, ?)",
        (job_id, base, wt, now, now),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})


def test_diagnosis_emits_fallback_on_unparseable_avoids_busy_provider_and_skips_cooling(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    _insert_review_job(store, "job_d", wt, git_head(wt))

    r_cool = route_row("nvidia/cool-strong", family="nemotron", free=True, privacy_class="hosted", provider_id="nvidia")
    r_busy = route_row("orcarouter/busy-strong", family="glm-5.3", free=True, privacy_class="hosted", provider_id="orcarouter")
    r_free = route_row("opencode/free-strong", family="deepseek-v4.1-flash", free=True, privacy_class="hosted", provider_id="opencode")
    for row in (r_cool, r_busy, r_free):
        seed_route(
            store,
            str(row["id"]),
            provider_id=str(row["provider_id"]),
            native_id=str(row["native_id"]),
            model_id=str(row["model_id"]),
        )
    record_route_failure(
        store,
        str(r_cool["id"]),
        str(r_cool["model_id"]),
        str(r_cool["provider_id"]),
        None,
        "rate_limited",
        time.time(),
        detail="429",
    )

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda *_a, **_k: [r_cool, r_busy, r_free])
    monkeypatch.setattr("curator.turned_back.is_strong_reviewer", lambda _route: True)

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    # Another job already holds orcarouter.
    curator._reviewing["other_job"] = "orcarouter"

    asked: list[str] = []
    seen_during_call: list[str | None] = []

    def executor(route, _cwd, path):
        if "diagnosis-question" not in str(path):
            return REVIEW
        nid = str(route["native_id"])
        asked.append(nid)
        seen_during_call.append(curator._reviewing.get("job_d"))
        if nid == "opencode/free-strong":
            return "not json at all"
        return DIAGNOSIS

    curator.review_executor = executor
    queued: list[tuple[str, int, str | None]] = []

    def queue(job, brief_path, fixup_round, model=None):
        queued.append((brief_path, fixup_round, model))
        store.execute("UPDATE jobs SET state='awaiting_review' WHERE id='job_d'")

    for _ in range(3):
        result = curator.ai_review_job("job_d", on_queue_fixup=queue)

    assert result["diagnosis"] is True
    # Cooling route skipped; free provider tried before busy orcarouter provider.
    assert asked == ["opencode/free-strong", "orcarouter/busy-strong"]
    assert seen_during_call == ["opencode", "orcarouter"]
    assert "job_d" not in curator._reviewing
    fallbacks = [e["payload"] for e in store.events("job_d") if e["type"] == "AI_REVIEW_FALLBACK"]
    assert any(f["reviewer_model"] == "opencode/free-strong" and f["reason"] == "unparseable" for f in fallbacks)


def test_diagnosis_does_not_emit_fixup_queued_when_queue_raises(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    _insert_review_job(store, "job_qfail", wt, git_head(wt))

    r_ok = route_row("opencode/ok-strong", family="deepseek-v4.1-flash", free=True, privacy_class="hosted", provider_id="opencode")
    seed_route(
        store,
        str(r_ok["id"]),
        provider_id=str(r_ok["provider_id"]),
        native_id=str(r_ok["native_id"]),
        model_id=str(r_ok["model_id"]),
    )
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda *_a, **_k: [r_ok])
    monkeypatch.setattr("curator.turned_back.is_strong_reviewer", lambda _route: True)

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = lambda _route, _cwd, path: DIAGNOSIS if "diagnosis-question" in str(path) else REVIEW

    for _ in range(2):
        curator.ai_review_job(
            "job_qfail",
            on_queue_fixup=lambda *_a, **_k: store.execute("UPDATE jobs SET state='awaiting_review' WHERE id='job_qfail'"),
        )

    def broken_queue(*_a, **_k):
        raise RuntimeError("queue down")

    with pytest.raises(RuntimeError, match="queue down"):
        curator.ai_review_job("job_qfail", on_queue_fixup=broken_queue)

    diag_events = [
        e for e in store.events("job_qfail")
        if e["type"] == "AI_FIXUP_QUEUED" and (e.get("payload") or {}).get("diagnosis")
    ]
    assert diag_events == []
