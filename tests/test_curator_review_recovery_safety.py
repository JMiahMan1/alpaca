"""Regression tests for Curator Batch B: reviewer cooldowns, approval_counts, self_recovery, and state safety."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from curator import api as api_mod
from curator import self_recovery
from curator.api import CuratorAPI
from curator.probes import RouteProbeState
from curator.reviewer import approval_counts, rank_reviewer_routes
from curator.store import epoch_to_iso
from tests.curator_fakes import FakeHarness, git_head, init_worktree, route_row
from tests.test_curator_reviewer import FakeRoute, add_job, make_store


def test_last_resort_scan_skips_cooling_and_disabled_routes(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))

    r_cool = route_row("nvidia/cool-model", family="glm-5.3", free=True, privacy_class="hosted")
    r_disabled = route_row("nvidia/off-model", family="glm-5.3", free=True, privacy_class="hosted")
    r_disabled["enabled"] = False
    r_open = route_row("nvidia/open-model", family="glm-5.3", free=True, privacy_class="hosted")

    monkeypatch.setattr(curator.catalog, "routes", lambda: [r_cool, r_disabled, r_open])
    monkeypatch.setattr("curator.reviewer.select", lambda *_a, **_kw: None)
    monkeypatch.setattr("curator.reviewer.get_cooling_routes", lambda _s: {r_cool["id"]})

    job = {"id": "job_cool_scan", "privacy": "dev", "model": "author-model"}
    ranked = rank_reviewer_routes(curator, job, limit=5)
    assert [r["id"] for r in ranked] == [r_open["id"]]


def test_approval_counts_ignores_unhealthy_and_disabled_strong_routes(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))

    weak = route_row("nvidia/small-helper", family="small", free=True, privacy_class="hosted")
    dead_strong = route_row("nvidia/deepseek-v4.1-flash", family="deepseek-v4.1-flash", free=True, privacy_class="hosted")
    disabled_strong = route_row("orcarouter/z-ai/glm-5.3-flash-free", family="glm-5.3", free=True, privacy_class="hosted")
    disabled_strong["enabled"] = False

    monkeypatch.setattr(curator.catalog, "routes", lambda: [weak, dead_strong, disabled_strong])
    monkeypatch.setattr(
        curator,
        "_probe_states",
        lambda _routes: {
            weak["id"]: RouteProbeState(route_id=weak["id"], tool_state="ok", text_state="ok"),
            dead_strong["id"]: RouteProbeState(route_id=dead_strong["id"], tool_state="quota_exhausted", text_state="quota_exhausted"),
        },
    )

    job = {"id": "job_dead_strong", "privacy": "dev", "model": "author-model"}
    assert approval_counts(curator, job, weak) is True


def test_needs_review_stops_retrying_terminal_skips_and_backs_off_full_reviewers(tmp_path):
    store = make_store(tmp_path)
    now = time.time()
    old = epoch_to_iso(now - 600)

    for jid, ev_type, payload in (
        ("job_skip", "AI_REVIEW_SKIPPED", {"reason": "newer_job_exists"}),
        ("job_left", "AI_REVIEW_LEFT", {"rounds": 6}),
    ):
        store.execute(
            "INSERT INTO jobs (id, state, worktree, created_at, updated_at) VALUES (?, 'awaiting_review', '/tmp', ?, ?)",
            (jid, old, old),
        )
        store.append_event(jid, "ATTEMPT_STARTED", {"route_id": "r1"})
        store.append_event(jid, ev_type, payload)
        assert self_recovery.needs_review(store, {"id": jid, "updated_at": old}, now) is False

    # An unreadable review fallback is retried (the review itself fails a job it cannot read).
    jid = "job_unread"
    store.execute(
        "INSERT INTO jobs (id, state, worktree, created_at, updated_at) VALUES (?, 'awaiting_review', '/tmp', ?, ?)",
        (jid, old, old),
    )
    store.append_event(jid, "ATTEMPT_STARTED", {"route_id": "r1"})
    store.append_event(jid, "AI_REVIEW_FALLBACK", {"reason": "unreadable"})
    assert self_recovery.needs_review(store, {"id": jid, "updated_at": old}, now) is True

    # Backoff on repeated "reviewers full" prevents 60s head-of-line spin.
    jid = "job_full"
    store.execute(
        "INSERT INTO jobs (id, state, worktree, created_at, updated_at) VALUES (?, 'awaiting_review', '/tmp', ?, ?)",
        (jid, old, old),
    )
    store.append_event(jid, "ATTEMPT_STARTED", {"route_id": "r1"})
    for idx in range(3):
        ts = epoch_to_iso(now - 100 + idx)
        store.execute(
            "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at) VALUES (?, ?, 'AI_REVIEW_EXHAUSTED', ?, ?)",
            (jid, 10 + idx, json.dumps({"reason": "reviewers full"}), ts),
        )
    # After 3 full exhaustions, backoff is min(900, 60 * 2**2) = 240s; 98s ago is too soon.
    assert self_recovery.needs_review(store, {"id": jid, "updated_at": old}, now) is False
    assert self_recovery.needs_review(store, {"id": jid, "updated_at": old}, now + 200) is True


def test_self_recovery_decide_treats_landing_escalation_as_final(tmp_path):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("Task\n", encoding="utf-8")
    now = time.time()
    stamp = epoch_to_iso(now - 600)
    store.execute(
        "INSERT INTO jobs (id, state, worktree, brief_path, created_at, updated_at) VALUES ('job_land', 'needs_human', ?, ?, ?, ?)",
        (wt, str(brief), stamp, stamp),
    )
    store.append_event("job_land", "JOB_NEEDS_HUMAN", {"reason": "cannot land by itself after 3 tries"})
    job = store.fetchone("SELECT * FROM jobs WHERE id='job_land'")
    decision = self_recovery.decide(store, job, now, alive=lambda _j: False)
    assert decision.action == "wait"
    # "cannot land by itself" is no longer a permanent human stop; job auto-recovers


def test_reconcile_pushed_jobs_does_not_undo_post_review_escalation(tmp_path):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    t0 = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    t1 = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    t2 = (datetime.now(UTC) - timedelta(minutes=2)).isoformat()
    store.execute(
        "INSERT INTO jobs (id, state, worktree, base_sha, privacy, created_at, updated_at)"
        " VALUES ('job_esc', 'needs_human', ?, ?, 'dev', ?, ?)",
        (wt, base, t0, t2),
    )
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, created_at) VALUES ('job_esc', 1, 'ai_reviewed_committed', ?)",
        (t1,),
    )
    store.execute(
        "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at)"
        " VALUES ('job_esc', 2, 'JOB_NEEDS_HUMAN', ?, ?)",
        (json.dumps({"reason": "cannot land by itself"}), t2),
    )
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.reconcile_pushed_jobs(fetch=False)
    row = store.fetchone("SELECT state FROM jobs WHERE id='job_esc'")
    assert row["state"] == "needs_human"


def test_after_findings_does_not_emit_fixup_queued_when_callback_raises(tmp_path):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("Task\n", encoding="utf-8")
    job_id = add_job(store, state="awaiting_review", base_sha=git_head(wt), worktree=wt, brief_path=str(brief))
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    job = curator.job(job_id)

    def boom(*_a, **_kw):
        raise RuntimeError("queue unavailable")

    verdict = {"verdict": "needs_fixes", "summary": "bug", "issues": [{"severity": "high", "file": "a.py", "detail": "bad"}]}
    try:
        curator._after_findings(
            job, "strong-model", verdict, git_head(wt),
            auto_fixup=True, max_fixup_rounds=2, on_queue_fixup=boom, review_dir=wt,
        )
        raise AssertionError("expected boom")
    except RuntimeError:
        pass
    assert not [e for e in store.events(job_id) if e["type"] == "AI_FIXUP_QUEUED"]


def test_split_review_skips_route_cooled_during_part_one(tmp_path, monkeypatch):
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    for i in range(2):
        sub = Path(wt, "src")
        sub.mkdir(parents=True, exist_ok=True)
        (sub / f"big_{i}.py").write_text("".join(f"# {'x' * 55} {n}\n" for n in range(900)), encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "two big files"], cwd=wt, check=True)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    r1 = FakeRoute("orcarouter/z-ai/glm-5.3-flash-free", rating=9.0)
    r2 = FakeRoute("freepi/deepseek-v4.1-flash", rating=8.0)
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda *_a, **_kw: [r1, r2])
    monkeypatch.setattr(api_mod, "approval_counts", lambda *_a, **_kw: True)

    cooled: set[str] = set()
    monkeypatch.setattr(api_mod, "get_cooling_routes", lambda _s: set(cooled))

    calls: list[str] = []

    def fake_exec(route, _cwd, _path):
        nid = route["native_id"]
        calls.append(nid)
        if nid == r1["native_id"]:
            cooled.add(route["id"])
            raise api_mod.ReviewerRefused("capacity_limited", "Free model capacity is limited right now")
        return '{"verdict": "approved", "summary": "ok", "issues": []}'

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = fake_exec
    outcome = curator.ai_review_job(job_id, auto_fixup=False)
    assert outcome["status"] == "approved"
    # Part 1 tries r1 -> cools -> r2 approves; Part 2 skips cooled r1 and goes straight to r2.
    assert calls == [r1["native_id"], r2["native_id"], r2["native_id"]]
