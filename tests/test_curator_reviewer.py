"""Unit tests for curator.reviewer: route selection, verdict parsing,
pushed-commit reconciliation, and the bounded AI fixup loop."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from curator.api import CuratorAPI, LocalProbeBusy
from curator.reviewer import (
    MAX_AI_FIXUP_ROUNDS,
    build_fixup_brief,
    build_review_prompt,
    collect_review_context,
    parse_review_verdict,
    select_reviewer_route,
)
from curator.store import Store, utc_now_iso
from tests.curator_fakes import FakeHarness, commit_file, git_head, init_worktree

# ------------------------------------------------------------------ fakes

class FakeRoute:
    """A minimal route row exposing native_id, rating, health, free."""

    def __init__(self, native_id: str, rating: float = 0.0, health: str = "ok",
                 free: bool = True, privacy_class: str = "hosted",
                 concurrency_group: str = ""):
        self.native_id = native_id
        self.rating = rating
        self.health = health
        self.free = free
        self.privacy_class = privacy_class
        self.concurrency_group = concurrency_group

    def get(self, key, default=None):
        return getattr(self, key, default)


class FakeSelection:
    def __init__(self, ranked):
        self.ranked = [FakeRanked(r) for r in ranked]


class FakeRanked:
    def __init__(self, route):
        self.route = route


class FakeCatalog:
    def __init__(self, routes):
        self._routes = routes

    def routes(self):
        return list(self._routes)


class FakeSupervisor:
    def __init__(self):
        self.scores = {}


class FakeCurator:
    def __init__(self, store, routes=None, select_result=None):
        self.store = store
        self.catalog = FakeCatalog(routes or [])
        self._select_result = select_result
        self.supervisor = FakeSupervisor()

    def _probe_states(self, routes):
        return {}


def make_store(tmp_path):
    store = Store(tmp_path / "curator.db")
    return store


def add_job(store, state="awaiting_review", base_sha="abc123", worktree="/tmp/wt", privacy="private",
            brief_path=""):
    stamp = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("job_1", state, base_sha, worktree, privacy, brief_path, stamp, stamp),
    )
    return "job_1"


def add_commit_event(store, job_id, sha):
    store.append_event(job_id, "COMMIT", {"sha": sha})


# ------------------------------------------------------------------ select_reviewer_route

def test_select_reviewer_route_prefers_independent_high_rated_model(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    worker_model = "qwen3-30b--q4_k_m"
    # policy.select() returns ranked highest-rated-healthy first: worker first,
    # then the highest-rated independent reviewer, then lower-rated ones.
    routes = [
        FakeRoute(worker_model, rating=9.0),            # the worker: must be skipped
        FakeRoute("reviewer-b--q4_k_m", rating=8.5),     # highest-rated independent
        FakeRoute("reviewer-a--q4_k_m", rating=5.0),     # healthy but lower rated
    ]

    def fake_select(store, constraints, routes, probe_states, scores):
        return FakeSelection(routes)

    import curator.reviewer as reviewer
    monkeypatch.setattr(reviewer, "select", fake_select)

    curator = FakeCurator(store, routes=routes)
    job = {"model": worker_model, "privacy": "private"}
    chosen = select_reviewer_route(curator, job)
    assert chosen is not None
    assert chosen.native_id == "reviewer-b--q4_k_m"
    assert chosen.native_id != worker_model


def test_select_reviewer_route_never_leaks_hosted_when_private(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    worker_model = "qwen3-30b--q4_k_m"
    routes = [
        FakeRoute(worker_model, rating=9.0, privacy_class="local", free=True),
        FakeRoute("hosted-reviewer--q4_k_m", rating=8.5, privacy_class="hosted", free=True),
        FakeRoute("local-reviewer--q4_k_m", rating=7.0, privacy_class="local", free=True),
    ]

    def fake_select(store, constraints, routes, probe_states, scores):
        return FakeSelection([])  # policy.select returns nothing -> fallback scan

    import curator.reviewer as reviewer
    monkeypatch.setattr(reviewer, "select", fake_select)

    curator = FakeCurator(store, routes=routes)
    job = {"model": worker_model, "privacy": "private"}
    chosen = select_reviewer_route(curator, job)
    assert chosen is not None
    assert chosen.privacy_class == "local"
    assert chosen.native_id == "local-reviewer--q4_k_m"


def test_select_reviewer_route_falls_back_to_only_healthy_route(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    worker_model = "qwen3-30b--q4_k_m"
    routes = [FakeRoute(worker_model, rating=4.0)]

    def fake_select(store, constraints, routes, probe_states, scores):
        return FakeSelection(routes)

    import curator.reviewer as reviewer
    monkeypatch.setattr(reviewer, "select", fake_select)

    curator = FakeCurator(store, routes=routes)
    job = {"model": worker_model, "privacy": "private"}
    chosen = select_reviewer_route(curator, job)
    assert chosen is not None
    assert chosen.native_id == worker_model


def test_select_reviewer_route_returns_none_when_no_healthy_route(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    routes = [FakeRoute("r1", health="rate_limited"), FakeRoute("r2", health="unavailable")]

    def fake_select(store, constraints, routes, probe_states, scores):
        return FakeSelection(routes)

    import curator.reviewer as reviewer
    monkeypatch.setattr(reviewer, "select", fake_select)

    curator = FakeCurator(store, routes=routes)
    job = {"model": "x", "privacy": "private"}
    assert select_reviewer_route(curator, job) is None


# ------------------------------------------------------------------ _run_reviewer

def _recording_executor(calls):
    def factory(harness, cwd):
        def probe(native_id, prompt, timeout, _cwd):
            calls.append((native_id, prompt, timeout, _cwd))
            class Result:
                stdout = "reviewer-ready\n"
            return Result()
        return probe
    return factory


def test_run_reviewer_uses_positional_args(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    calls = []
    monkeypatch.setattr("curator.probes.harness_executor", _recording_executor(calls))

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
    route = FakeRoute("reviewer-x--q4_k_m", rating=8.0, privacy_class="local", free=True,
                      concurrency_group="local:single-gpu")
    wt = str(tmp_path / "wt")
    result = api._run_reviewer(route, wt, "brief.md", None, "base")
    assert result == "reviewer-ready\n"
    assert len(calls) == 1
    native_id, prompt, timeout, cwd = calls[0]
    assert native_id == "reviewer-x--q4_k_m"
    assert "## Brief" in prompt and "## Git diff" in prompt
    assert timeout == 120.0
    assert cwd == wt


def test_run_reviewer_local_guard_busy_when_lock_held(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    monkeypatch.setattr("curator.probes.harness_executor", _recording_executor([]))

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
    route = FakeRoute("reviewer-x--q4_k_m", rating=8.0, privacy_class="local", free=True,
                      concurrency_group="local:single-gpu")
    wt = str(tmp_path / "wt")

    lock = api._probe_lock_for("local:single-gpu")
    assert lock.acquire(blocking=False)
    try:
        try:
            api._run_reviewer(route, wt, "brief.md", None, "base")
            raise AssertionError("expected LocalProbeBusy")
        except LocalProbeBusy:
            pass
    finally:
        lock.release()

    result = api._run_reviewer(route, wt, "brief.md", None, "base")
    assert result == "reviewer-ready\n"


def test_run_reviewer_hosted_route_not_gated_by_local_lock(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    monkeypatch.setattr("curator.probes.harness_executor", _recording_executor([]))

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
    route = FakeRoute("hosted-reviewer", rating=8.0, privacy_class="hosted", free=True,
                      concurrency_group="account:openrouter")
    wt = str(tmp_path / "wt")

    lock = api._probe_lock_for("local:single-gpu")
    assert lock.acquire(blocking=False)
    try:
        result = api._run_reviewer(route, wt, "brief.md", None, "base")
        assert result == "reviewer-ready\n"
    finally:
        lock.release()


# ------------------------------------------------------------------ parse_review_verdict

def test_parse_review_verdict_clean_json():
    raw = '{"verdict": "approved", "summary": "looks good", "issues": []}'
    out = parse_review_verdict(raw)
    assert out["verdict"] == "approved"
    assert out["summary"] == "looks good"
    assert out["issues"] == []


def test_parse_review_verdict_fenced_json():
    raw = "```json\n{\"verdict\": \"needs_fixes\", \"summary\": \"typo\", \"issues\": [{\"severity\": \"high\", \"file\": \"a.py\", \"detail\": \"fix a\"}]}\n```"
    out = parse_review_verdict(raw)
    assert out["verdict"] == "needs_fixes"
    assert out["summary"] == "typo"
    assert len(out["issues"]) == 1
    assert out["issues"][0]["file"] == "a.py"
    assert out["issues"][0]["severity"] == "high"
    assert out["issues"][0]["detail"] == "fix a"


def test_parse_review_verdict_fail_closed_on_junk():
    assert parse_review_verdict("garbage no json here")["verdict"] == "unparseable"
    assert parse_review_verdict("")["verdict"] == "unparseable"
    assert parse_review_verdict("{not valid json")["verdict"] == "unparseable"
    # Invalid verdict string is rejected, never falsely approved.
    assert parse_review_verdict('{"verdict": "maybe", "summary": "x", "issues": []}')["verdict"] == "unparseable"


# ------------------------------------------------------------------ collect_review_context / build_review_prompt / build_fixup_brief

def test_collect_review_context_reads_brief_diff_log_and_report(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "brief.md").write_text("the brief", encoding="utf-8")
    (wt / "report.json").write_text('{"test_counts": {"pytest": 3}}', encoding="utf-8")
    ctx = collect_review_context(str(wt), "base", str(wt / "brief.md"), str(wt / "report.json"))
    assert ctx["brief"] == "the brief"
    assert ctx["report"] == {"test_counts": {"pytest": 3}}


def test_build_review_prompt_is_strict_json_only():
    ctx = {"brief": "b", "diff": "d", "log": "l", "report": {}}
    prompt = build_review_prompt(ctx)
    assert "STRICT JSON only" in prompt
    assert '"verdict"' in prompt
    assert '"issues"' in prompt


def test_build_fixup_brief_cites_brief_and_issues():
    job = {"brief": "original brief here"}
    verdict = {"verdict": "needs_fixes", "summary": "typo", "issues": [
        {"severity": "high", "file": "src/a.py", "detail": "fix the typo"},
        {"severity": "low", "file": "src/b.py", "detail": "minor"},
    ]}
    brief = build_fixup_brief(job, "reviewer-x", verdict)
    assert "original brief here" in brief
    assert "[high] src/a.py: fix the typo" in brief
    assert "[low] src/b.py: minor" in brief
    assert "Keep all prior commits" in brief
    assert "Re-run the project's tests" in brief


# ------------------------------------------------------------------ reconcile_pushed_jobs

def _make_bare_origin(tmp_path):
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    return str(origin)


def _push_commit(worktree, origin, remote_name="origin", branch="main"):
    subprocess.run(["git", "remote", "add", remote_name, origin], cwd=worktree, check=True)
    subprocess.run(["git", "push", "-q", remote_name, f"HEAD:refs/heads/{branch}"], cwd=worktree, check=True)


def test_reconcile_pushed_jobs_marks_pushed_job_done(tmp_path, monkeypatch):
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    # Commit ahead of base and push to origin/main.
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    assert sha != base
    _push_commit(wt, origin)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    add_commit_event(store, job_id, sha)

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.reconcile_pushed_jobs()

    assert result["checked"] == 1
    assert result["reconciled"] == 1
    job = result["jobs"][0]
    assert job["job_id"] == job_id
    assert job["commit"] == sha[:9]
    assert job["remote_ref"] == "origin/main"
    assert job["decision"] == "committed_and_pushed"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    review = store.fetchone("SELECT decision FROM reviews WHERE job_id=?", (job_id,))
    assert review["decision"] == "committed_and_pushed"


def test_reconcile_pushed_jobs_keeps_existing_approved_review(tmp_path, monkeypatch):
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    _push_commit(wt, origin)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    add_commit_event(store, job_id, sha)
    # Pre-existing approved AI review.
    r = utc_now_iso()
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?, 1, 'ai_reviewed_committed', ?, ?)",
        (job_id, json.dumps({"note": "ok"}), r),
    )

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.reconcile_pushed_jobs()
    assert result["reconciled"] == 1
    assert result["jobs"][0]["decision"] == "kept_ai_review"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"


def test_reconcile_pushed_jobs_unpushed_stays_awaiting_review(tmp_path, monkeypatch):
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    # Commit locally but do NOT push.
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    add_commit_event(store, job_id, sha)

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.reconcile_pushed_jobs()
    assert result["checked"] == 1
    assert result["reconciled"] == 0
    assert result["jobs"] == []
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "awaiting_review"


# ------------------------------------------------------------------ ai_review_job

def _fake_reviewer(raw_output):
    def executor(route, worktree, brief_path):
        return raw_output
    return executor


def test_ai_review_job_approved_marks_done(tmp_path):
    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha="abc123", worktree=str(tmp_path / "wt"))

    curator = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
    # Bypass route selection: inject a reviewer directly.
    import curator.api as api_mod
    orig = api_mod.select_reviewer_route
    api_mod.select_reviewer_route = lambda c, j: FakeRoute("reviewer-x--q4_k_m", rating=8.0)
    try:
        curator.review_executor = _fake_reviewer(
            '{"verdict": "approved", "summary": "all good", "issues": []}'
        )
        result = curator.ai_review_job(job_id)
    finally:
        api_mod.select_reviewer_route = orig

    assert result["status"] == "approved"
    assert result["reviewer_model"] == "reviewer-x--q4_k_m"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    review = store.fetchone("SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,))
    assert review["decision"] == "ai_reviewed_committed"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_APPROVED" in events


def test_ai_review_job_issues_found_noted_and_leaves_awaiting_review(tmp_path):
    store = make_store(tmp_path)
    wt = str(tmp_path / "wt")
    Path(wt).mkdir()
    job_id = add_job(store, state="awaiting_review", base_sha="abc123", worktree=wt)

    import curator.api as api_mod
    orig = api_mod.select_reviewer_route
    api_mod.select_reviewer_route = lambda c, j: FakeRoute("reviewer-y--q4_k_m", rating=7.0)
    try:
        curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
        curator.review_executor = _fake_reviewer(
            '{"verdict": "needs_fixes", "summary": "typo", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
        )
        result = curator.ai_review_job(job_id, auto_fixup=True, on_queue_fixup=None)
    finally:
        api_mod.select_reviewer_route = orig

    assert result["status"] == "issues_noted"
    assert result["reviewer_model"] == "reviewer-y--q4_k_m"
    assert len(result["issues"]) == 1
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "awaiting_review"
    review = store.fetchone("SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,))
    assert review["decision"] == "ai_issues_found"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_FINDINGS" in events
    assert "AI_FIXUP_QUEUED" not in events


def test_ai_review_job_queues_fixup_up_to_max_rounds_then_escalates(tmp_path):
    store = make_store(tmp_path)
    wt = str(tmp_path / "wt")
    Path(wt).mkdir()
    job_id = add_job(store, state="awaiting_review", base_sha="abc123", worktree=wt)

    import curator.api as api_mod
    orig = api_mod.select_reviewer_route
    api_mod.select_reviewer_route = lambda c, j: FakeRoute("reviewer-z--q4_k_m", rating=6.0)

    queued = []
    def on_queue_fixup(job, brief_path, fixup_round):
        queued.append((job["id"], brief_path, fixup_round))

    try:
        curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
        curator.review_executor = _fake_reviewer(
            '{"verdict": "needs_fixes", "summary": "typo", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
        )
        # Round 1: queues fixup.
        r1 = curator.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=MAX_AI_FIXUP_ROUNDS,
                                   on_queue_fixup=on_queue_fixup)
        assert r1["status"] == "fixup_queued"
        assert r1["round"] == 1
        assert len(queued) == 1

        # Simulate a prior AI_FIXUP_QUEUED event for round 1, then round 2 queues again.
        store.append_event(job_id, "AI_FIXUP_QUEUED", {"reviewer_model": "reviewer-z--q4_k_m", "fixup_round": 1, "issues": []})
        r2 = curator.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=MAX_AI_FIXUP_ROUNDS,
                                   on_queue_fixup=on_queue_fixup)
        assert r2["status"] == "fixup_queued"
        assert r2["round"] == 2
        assert len(queued) == 2

        # Simulate prior round 2 event: now at MAX, escalates to issues_noted (no third queue).
        store.append_event(job_id, "AI_FIXUP_QUEUED", {"reviewer_model": "reviewer-z--q4_k_m", "fixup_round": 2, "issues": []})
        r3 = curator.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=MAX_AI_FIXUP_ROUNDS,
                                   on_queue_fixup=on_queue_fixup)
        assert r3["status"] == "issues_noted"
        assert len(queued) == 2  # no third fixup queued
    finally:
        api_mod.select_reviewer_route = orig

    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "awaiting_review"


def test_ai_review_job_no_reviewer_available(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha="abc123", worktree="/tmp/wt")

    import curator.api as api_mod
    orig = api_mod.select_reviewer_route
    api_mod.select_reviewer_route = lambda c, j: None
    try:
        curator = CuratorAPI(store, harness=FakeHarness(worktree="/tmp/wt"))
        result = curator.ai_review_job(job_id)
    finally:
        api_mod.select_reviewer_route = orig

    assert result == {"status": "no_reviewer_available", "reviewer_model": None}


def test_ai_review_job_no_verified_commit(tmp_path):
    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha="", worktree="/tmp/wt")
    curator = CuratorAPI(store, harness=FakeHarness(worktree="/tmp/wt"))
    result = curator.ai_review_job(job_id)
    assert result == {"status": "no_verified_commit", "reviewer_model": None}

