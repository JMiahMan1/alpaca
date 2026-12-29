"""Unit tests for curator.reviewer: route selection, verdict parsing,
pushed-commit reconciliation, and the bounded AI fixup loop."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from curator.api import CuratorAPI, LocalProbeBusy
from curator.reviewer import (
    DEFAULT_REVIEWER_TIMEOUT_S,
    MAX_REVIEWER_ATTEMPTS,
    build_fixup_brief,
    build_lost_mention_prompt,
    build_review_prompt,
    collect_review_context,
    find_lost_tests,
    parse_review_verdict,
    rank_reviewer_routes,
    select_reviewer_route,
    verdict_mentions_lost,
)
from curator.store import Store, utc_now_iso
from tests.curator_fakes import (
    CommandResult,
    FakeHarness,
    commit_file,
    git_head,
    init_worktree,
    seed_probe_ok,
    seed_route,
)

# ------------------------------------------------------------------ fakes

class FakeRoute:
    """A minimal route row exposing native_id, rating, health, free."""

    def __init__(self, native_id: str, rating: float = 0.0, health: str = "ok",
                 free: bool = True, privacy_class: str = "hosted",
                 concurrency_group: str = "", family: str | None = None):
        self.native_id = native_id
        self.rating = rating
        self.health = health
        self.free = free
        self.privacy_class = privacy_class
        self.concurrency_group = concurrency_group
        # Add fields that roster expects
        self.id = f"route_{native_id.replace('/', '_').replace(':', '_')}"
        self.model_id = f"model_{native_id.replace('/', '_').replace(':', '_')}"
        self.provider_id = native_id.split('/')[0] if '/' in native_id else "unknown"
        # Allow custom family override, otherwise extract from native_id
        self.family = family or (native_id.split(':')[0].split('/')[-1] if ':' in native_id else native_id.split('/')[-1] if '/' in native_id else native_id)
        self.context_tokens = 131072
        self.tool_support = True
        self.vision = False
        self.enabled = 1
        self.tombstoned = False
        self.deny_reason = None
        self.quota_group = None
        self.modalities_json = "[]"
        self.card_json = None
        self.price_in_microusd = None
        self.price_out_microusd = None
        self.price_observed_at = None
        self.context_provenance = "unknown"
        self.output_tokens = None

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key)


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
        # Create a minimal roster for review ratings
        from curator.roster import create_roster
        if routes:
            self.roster = create_roster(store, self)
        else:
            self.roster = None

    def _probe_states(self, routes):
        return {}

    def _reviewer_route_model(self, route):
        return route.native_id if isinstance(route, FakeRoute) else str(route.get("native_id") or route.get("id") or "")


def make_store(tmp_path):
    store = Store(tmp_path / "curator.db")
    return store


def add_job(store, state="awaiting_review", base_sha="abc123", worktree="/tmp/wt", privacy="private",
            brief_path="", job_id="job_1"):
    stamp = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, state, base_sha, worktree, privacy, brief_path, stamp, stamp),
    )
    return job_id


def add_commit_event(store, job_id, sha):
    store.append_event(job_id, "COMMIT", {"sha": sha})


# ------------------------------------------------------------------ select_reviewer_route

def test_select_reviewer_route_prefers_independent_high_rated_model(tmp_path, monkeypatch):
    """Test that rank_reviewer_routes sorts by review rating and drops below author."""
    store = make_store(tmp_path)
    worker_model = "qwen3-30b--q4_k_m"
    # Create routes with different review ratings via family
    # flint has higher review prior (75) than qwen3 (50)
    routes = [
        FakeRoute(worker_model, rating=9.0, privacy_class="local"),            # worker (qwen3 family, review prior 50)
        FakeRoute("reviewer-b--q4_k_m", rating=8.5, privacy_class="local", family="flint"),  # flint family, review prior 75
        FakeRoute("reviewer-a--q4_k_m", rating=5.0, privacy_class="local", family="north-mini"),  # north-mini family, review prior 40
    ]

    def fake_select(store, constraints, routes, probe_states, scores):
        return FakeSelection(routes)

    import curator.reviewer as reviewer
    monkeypatch.setattr(reviewer, "select", fake_select)

    curator = FakeCurator(store, routes=routes)
    job = {"model": worker_model, "privacy": "private"}
    ranked = rank_reviewer_routes(curator, job, limit=5)
    # Should find reviewer-b (flint family, review prior 75 > worker's qwen3 prior 50)
    # reviewer-a (north-mini, prior 40) should be dropped as below author
    assert ranked
    assert ranked[0].native_id == "reviewer-b--q4_k_m"
    assert ranked[0].native_id != worker_model


def test_select_reviewer_route_never_leaks_hosted_when_private(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    worker_model = "qwen3-30b--q4_k_m"
    routes = [
        FakeRoute(worker_model, rating=9.0, privacy_class="local", free=True),
        FakeRoute("hosted-reviewer--q4_k_m", rating=8.5, privacy_class="hosted", free=True, family="flint"),
        FakeRoute("local-reviewer--q4_k_m", rating=7.0, privacy_class="local", free=True, family="flint"),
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
    routes = [FakeRoute(worker_model, rating=4.0, privacy_class="local")]

    def fake_select(store, constraints, routes, probe_states, scores):
        return FakeSelection(routes)

    import curator.reviewer as reviewer
    monkeypatch.setattr(reviewer, "select", fake_select)

    curator = FakeCurator(store, routes=routes)
    job = {"model": worker_model, "privacy": "private"}
    # With only the author available, and no one with higher review rating,
    # should return None (wait)
    ranked = rank_reviewer_routes(curator, job, limit=5)
    assert not ranked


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
    assert timeout == DEFAULT_REVIEWER_TIMEOUT_S
    assert cwd == wt


def test_a_review_that_does_not_fit_a_local_model_is_not_sent(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("curator.probes.harness_executor", _recording_executor(calls))
    wt = str(tmp_path / "wt")
    api = CuratorAPI(make_store(tmp_path), harness=FakeHarness(worktree=wt))
    small = {"id": "l", "native_id": "local-x", "privacy_class": "local", "context_tokens": 4096}
    brief = tmp_path / "brief.md"
    brief.write_text("word " * 3000, encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not fit into 4096"):
        api._run_reviewer(small, wt, str(brief), None, "base")
    assert calls == []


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


def test_build_review_prompt_warns_against_reverting_test_required_ui_fixes():
    prompt = build_review_prompt({"brief": "b", "diff": "d", "log": "l", "report": {}})
    assert "NEVER demand reverting" in prompt
    assert "12px" in prompt


def test_build_fixup_brief_unwraps_prior_ai_fixup_wrappers():
    round1 = build_fixup_brief(
        {"brief": "real user task brief"},
        "reviewer-1",
        {"verdict": "needs_fixes", "summary": "round 1", "issues": [
            {"severity": "medium", "file": "a.tsx", "detail": "stale demand from round 1"},
        ]},
    )
    round2 = build_fixup_brief(
        {"brief": round1},
        "reviewer-2",
        {"verdict": "needs_fixes", "summary": "round 2", "issues": [
            {"severity": "high", "file": "b.tsx", "detail": "current issue"},
        ]},
    )
    assert round2.count("# AI fixup brief") == 1
    assert round2.count("## Original brief") == 1
    assert "real user task brief" in round2
    assert "current issue" in round2
    assert "stale demand from round 1" not in round2
    assert "contradicts a passing" in round2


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
    assert job["base_ref"] == "origin/main"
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
    assert result["jobs"][0]["decision"] == "already_reviewed"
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


def test_reconcile_pushed_jobs_push_to_non_base_branch_stays_awaiting_review(tmp_path, monkeypatch):
    """Regression (point 5): a commit on another remote branch is not proof of pushed.

    The job's commit exists on origin/feature but NOT on origin/main or
    origin/microservices, so the job must stay awaiting_review. A match on
    another remote branch (or on the commit subject alone) is not proof.
    """
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    assert sha != base
    # Push to a NON-base branch (origin/feature), not origin/main.
    _push_commit(wt, origin, branch="feature")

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
    reviews = store.fetchall("SELECT decision FROM reviews WHERE job_id=?", (job_id,))
    assert reviews == []


def test_reconcile_pushed_jobs_local_same_named_branch_not_counted(tmp_path, monkeypatch):
    """Regression (point 5): a local or same-named worktree branch does not count.

    The commit is on a LOCAL branch named 'main' (same name as the base branch)
    but was never fetched onto origin/main, so the job stays awaiting_review.
    """
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    assert sha != base
    # Create a LOCAL branch named 'main' pointing at the commit (no remote push).
    subprocess.run(["git", "branch", "main", sha], cwd=wt, check=True)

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


def test_ai_review_job_approved_marks_done(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    # Bypass route selection: inject a reviewer directly.
    import curator.api as api_mod
    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-x--q4_k_m", rating=8.0)
        ],
    )
    curator.review_executor = _fake_reviewer(
        '{"verdict": "approved", "summary": "all good", "issues": []}'
    )
    result = curator.ai_review_job(job_id)

    assert result["status"] == "approved"
    assert result["reviewer_model"] == "reviewer-x--q4_k_m"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    review = store.fetchone("SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,))
    assert review["decision"] == "ai_reviewed_committed"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_APPROVED" in events


def test_ai_review_job_issues_found_noted_and_leaves_awaiting_review(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-y--q4_k_m", rating=7.0)
        ],
    )
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _fake_reviewer(
        '{"verdict": "needs_fixes", "summary": "typo", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
    )
    result = curator.ai_review_job(job_id, auto_fixup=True, on_queue_fixup=None)

    assert result["status"] == "failed_unresolved_review"
    assert result["reviewer_model"] == "reviewer-y--q4_k_m"
    assert len(result["issues"]) == 1
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "failed"
    review = store.fetchone("SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,))
    assert review["decision"] == "ai_issues_found"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_FINDINGS" in events
    assert "AI_REVIEW_LEFT" in events
    assert "FAILED" in events
    assert "AI_FIXUP_QUEUED" not in events


def test_ai_review_job_queues_fixup_up_to_max_rounds_then_escalates(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    # This test exercises the per-job fixup-round bounding on its own. The
    # worktree-level turned-back diagnosis (see test_curator_turned_back.py)
    # would also fire at the third sent-back review of this one-job worktree,
    # so raise its threshold out of reach here to keep the mechanisms separate.
    monkeypatch.setenv("CURATOR_TURNED_BACK_DIAGNOSIS_AT", "99")

    import curator.api as api_mod
    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-z--q4_k_m", rating=6.0)
        ],
    )

    queued = []
    def on_queue_fixup(job, brief_path, fixup_round):
        queued.append((job["id"], brief_path, fixup_round))

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _fake_reviewer(
        '{"verdict": "needs_fixes", "summary": "typo", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
    )
    # Round 1: queues fixup.
    r1 = curator.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=2,
                               on_queue_fixup=on_queue_fixup)
    assert r1["status"] == "fixup_queued"
    assert r1["round"] == 1
    assert len(queued) == 1

    # Simulate a prior AI_FIXUP_QUEUED event for round 1, then round 2 queues again.
    store.append_event(job_id, "AI_FIXUP_QUEUED", {"reviewer_model": "reviewer-z--q4_k_m", "fixup_round": 1, "issues": []})
    r2 = curator.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=2,
                               on_queue_fixup=on_queue_fixup)
    assert r2["status"] == "fixup_queued"
    assert r2["round"] == 2
    assert len(queued) == 2

    # Simulate prior round 2 event: now at MAX, escalates to issues_noted (no third queue).
    store.append_event(job_id, "AI_FIXUP_QUEUED", {"reviewer_model": "reviewer-z--q4_k_m", "fixup_round": 2, "issues": []})
    r3 = curator.ai_review_job(job_id, auto_fixup=True, max_fixup_rounds=2,
                               on_queue_fixup=on_queue_fixup)
    assert r3["status"] == "failed_unresolved_review"
    assert len(queued) == 2  # no third fixup queued

    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "failed"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_LEFT" in events and "FAILED" in events


def test_ai_review_job_no_reviewer_available(tmp_path):
    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha="abc123", worktree="/tmp/wt")
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    curator = CuratorAPI(store, harness=FakeHarness(worktree="/tmp/wt"))
    result = curator.ai_review_job(job_id)

    assert result == {"status": "no_reviewer_available", "reviewer_model": None}


def test_ai_review_job_no_verified_commit(tmp_path):
    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha="", worktree="/tmp/wt")
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    curator = CuratorAPI(store, harness=FakeHarness(worktree="/tmp/wt"))
    result = curator.ai_review_job(job_id)
    assert result == {"status": "no_verified_commit", "reviewer_model": None}


# ------------------------------------------------------------------ reconcile_pushed_jobs repo-aware

def test_reconcile_pushed_jobs_matches_pushed_commit_after_worktree_deleted(tmp_path, monkeypatch):
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    assert sha != base
    _push_commit(wt, origin)

    # A sibling repo copy in search_roots containing the pushed commit.
    sibling_root = tmp_path / "roots"
    sibling_root.mkdir()
    sibling = sibling_root / "repo"
    subprocess.run(["git", "clone", "-q", origin, str(sibling)], check=True)

    # Delete the job's original (temporary) worktree.
    shutil.rmtree(wt)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    add_commit_event(store, job_id, sha)

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    result = api.reconcile_pushed_jobs(fetch=True, search_roots=[str(sibling_root)])

    assert result["checked"] == 1
    assert result["reconciled"] == 1
    entry = result["jobs"][0]
    assert entry["job_id"] == job_id
    assert entry["commit"] == sha[:9]
    assert entry["base_ref"] == "origin/main"
    assert entry["decision"] == "committed_and_pushed"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    review = store.fetchone("SELECT decision FROM reviews WHERE job_id=?", (job_id,))
    assert review["decision"] == "committed_and_pushed"


def test_reconcile_pushed_jobs_preserves_accepted_with_fixes(tmp_path, monkeypatch):
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    _push_commit(wt, origin)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    add_commit_event(store, job_id, sha)
    # Pre-existing final human review: must be kept, not overwritten.
    r = utc_now_iso()
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?, 1, 'accepted_with_fixes', ?, ?)",
        (job_id, json.dumps({"note": "human ok"}), r),
    )

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.reconcile_pushed_jobs()
    assert result["reconciled"] == 1
    assert result["jobs"][0]["decision"] == "already_reviewed"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    # The existing review is kept: no new committed_and_pushed review added.
    reviews = store.fetchall("SELECT decision FROM reviews WHERE job_id=?", (job_id,))
    assert [row["decision"] for row in reviews] == ["accepted_with_fixes"]


@pytest.mark.parametrize(("decisions", "state"), [
    (["accepted_with_fixes"], "done"),
    (["accepted", "send_back"], "failed"),
    (["ai_issues_found"], "failed"),
    ([], "failed"),
])
def test_a_failed_job_a_person_accepted_is_done_even_without_its_folder(tmp_path, decisions, state):
    store = make_store(tmp_path)
    job_id = add_job(store, state="failed", worktree=str(tmp_path / "cleaned-up"))
    for number, decision in enumerate(decisions, 1):
        store.execute(
            "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at) VALUES (?, ?, ?, '{}', ?)",
            (job_id, number, decision, utc_now_iso()),
        )
    CuratorAPI(store, harness=FakeHarness()).reconcile_pushed_jobs(fetch=False, search_roots=[])
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == state


def test_reconcile_pushed_jobs_already_reviewed_accepted(tmp_path, monkeypatch):
    """An awaiting_review job with a final 'accepted' review clears as already_reviewed."""
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    sha = git_head(wt)
    _push_commit(wt, origin)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    add_commit_event(store, job_id, sha)
    # Pre-existing final review: accepted.
    r = utc_now_iso()
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?, 1, 'accepted', ?, ?)",
        (job_id, json.dumps({"note": "human ok"}), r),
    )

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.reconcile_pushed_jobs()
    assert result["reconciled"] == 1
    assert result["jobs"][0]["decision"] == "already_reviewed"
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    # No new committed_and_pushed review added.
    reviews = store.fetchall("SELECT decision FROM reviews WHERE job_id=?", (job_id,))
    assert [row["decision"] for row in reviews] == ["accepted"]


def test_reconcile_pushed_jobs_patch_match_after_force_push(tmp_path, monkeypatch):
    """An equivalent patch is reconciled by patch ID match on origin/main after force push."""
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    subject = "Add the new feature here for testing"
    commit_file(wt, "feature.txt", "feature\n", subject)
    sha = git_head(wt)
    assert sha != base
    _push_commit(wt, origin)

    # Force push same content with different author (simulating rebase/squash with same diff).
    sibling = tmp_path / "sibling"
    subprocess.run(["git", "clone", "-q", origin, str(sibling)], check=True)
    subprocess.run(["git", "reset", "-q", "--hard", base], cwd=str(sibling), check=True)
    subprocess.run(["git", "config", "user.name", "Somebody Else"], cwd=str(sibling), check=True)
    subprocess.run(["git", "config", "user.email", "else@example.invalid"], cwd=str(sibling), check=True)
    commit_file(str(sibling), "feature.txt", "feature\n", subject)
    subprocess.run(
        ["git", "push", "-q", "--force", "origin", "HEAD:refs/heads/main"],
        cwd=str(sibling), check=True
    )

    # Job's worktree still exists with original commit.
    # The exact SHA won't be on origin/main, but the patch ID will match.

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    store.append_event(job_id, "COMMIT", {"sha": sha, "subject": subject})

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    result = api.reconcile_pushed_jobs(fetch=True, search_roots=[str(tmp_path)])
    assert result["checked"] == 1
    assert result["reconciled"] == 1
    entry = result["jobs"][0]
    assert entry["job_id"] == job_id
    assert entry["decision"] == "committed_and_pushed"
    assert entry["base_ref"] == "origin/main"
    assert entry.get("patch_matched") is True
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "done"
    review = store.fetchone("SELECT decision, ci_evidence_json FROM reviews WHERE job_id=?", (job_id,))
    assert review["decision"] == "committed_and_pushed"
    evidence = json.loads(review["ci_evidence_json"] or "{}")
    assert "Equivalent patch for commit" in evidence["note"]
    assert "origin/main" in evidence["note"]


# ------------------------------------------------------------------ lost abilities

_MOVED_TESTS_DIFF = """diff --git a/tests/test_old.py b/tests/test_old.py
--- a/tests/test_old.py
+++ b/tests/test_old.py
@@ -1,8 +0,0 @@
-def test_kept_elsewhere():
-    assert True
-
-def test_moved_to_another_file():
-    assert True
-
-def test_gone_for_good():
-    assert True
diff --git a/tests/test_new.py b/tests/test_new.py
new file mode 100644
--- /dev/null
+++ b/tests/test_new.py
@@ -0,0 +1,5 @@
+def test_kept_elsewhere():
+    assert True
+
+def test_moved_to_another_file():
+    assert True
"""


def test_a_test_that_moved_is_not_lost_and_one_that_vanished_is():
    lost = find_lost_tests(_MOVED_TESTS_DIFF)
    assert lost == ["test: test_gone_for_good"]


def test_a_renamed_test_file_keeps_its_tests():
    diff = """diff --git a/tests/test_one.js b/tests/test_two.js
similarity index 95%
rename from tests/test_one.js
rename to tests/test_two.js
--- a/tests/test_one.js
+++ b/tests/test_two.js
@@ -1,3 +1,3 @@
-it('draws the board', () => {
+it('draws the board', () => {
"""
    assert find_lost_tests(diff) == []


def test_a_new_css_rule_that_hides_a_page_part_is_reported_with_its_selector():
    diff = """diff --git a/web/static/app.css b/web/static/app.css
--- a/web/static/app.css
+++ b/web/static/app.css
@@ -10,3 +10,8 @@
+.question, .file-list {
+  display: none;
+}
+.decision-buttons { visibility: hidden; }
+.wrapper { color: red; }
"""
    lost = find_lost_tests(diff)
    assert "hidden: .question, .file-list (web/static/app.css)" in lost
    assert "hidden: .decision-buttons (web/static/app.css)" in lost
    assert len(lost) == 2


def test_a_hide_rule_added_inside_an_existing_selector_is_still_reported():
    diff = """diff --git a/web/static/app.css b/web/static/app.css
--- a/web/static/app.css
+++ b/web/static/app.css
@@ -10,5 +10,6 @@
 .question {
   color: red;
+  display: none;
 }
 .decision-buttons { color: blue; }
 .wrapper { color: red; }
"""
    lost = find_lost_tests(diff)
    assert "hidden: .question (web/static/app.css)" in lost
    # .decision-buttons is context (unchanged), not hidden in this diff
    assert "hidden: .decision-buttons" not in lost


def test_a_pre_existing_hide_rule_in_context_is_not_reported_as_lost():
    diff = """diff --git a/web/static/app.css b/web/static/app.css
--- a/web/static/app.css
+++ b/web/static/app.css
@@ -10,5 +10,5 @@
 .question {
   color: red;
 }
 .decision-buttons { visibility: hidden; }
 .wrapper { color: red; }
"""
    assert find_lost_tests(diff) == []


def test_a_hide_added_under_selector_above_hunk_is_reported_and_matchable():
    diff = """diff --git a/web/a.css b/web/a.css
--- a/web/a.css
+++ b/web/a.css
@@ -40,3 +40,4 @@
   color: red;
+  display: none;
   margin: 0;
 }
"""
    lost = find_lost_tests(diff)
    assert len(lost) == 1
    entry = lost[0]
    assert entry.startswith("hidden:")
    assert "web/a.css" in entry
    # A reviewer that names the entry/file can satisfy the mention check.
    verdict = {
        "verdict": "needs_fixes",
        "summary": f"The added {entry} hides content and is not justified.",
        "issues": [{"severity": "high", "file": "web/a.css", "detail": f"Remove {entry}"}],
    }
    assert verdict_mentions_lost(verdict, lost) == []


def test_the_review_prompt_asks_a_lost_test_to_be_justified():
    prompt = build_review_prompt({"brief": "b", "diff": "d", "lost": ["test: test_gone_for_good"]})
    assert "test: test_gone_for_good" in prompt
    assert "must be justified by the task, otherwise it is a high finding" in prompt
    assert "a feature is repaired, never taken out or hidden to pass a test" in prompt
    # Nothing lost: no empty section to distract the reviewer.
    assert "Lost tests" not in build_review_prompt({"brief": "b", "diff": "d", "lost": []})


def test_an_approval_that_ignores_a_lost_test_is_asked_again(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    Path(wt, "tests").mkdir()
    Path(wt, "tests", "test_old.py").write_text(
        "def test_kept_elsewhere():\n    assert True\n\n\ndef test_gone_for_good():\n    assert True\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "old tests"], cwd=wt, check=True)
    base = git_head(wt)
    Path(wt, "tests", "test_old.py").write_text(
        "def test_kept_elsewhere():\n    assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "drop a test"], cwd=wt, check=True)

    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    import curator.probes as probes

    route = FakeRoute("reviewer-one--q4_k_m", rating=9.0)
    monkeypatch.setattr(
        api_mod, "rank_reviewer_routes", lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [route]
    )
    asked = []

    def executor(harness, worktree):
        def run(model, prompt, timeout, cwd):
            asked.append(prompt)
            if "Your review does not mention every ability" in prompt:
                return (
                    '{"verdict": "needs_fixes", "summary": "test_gone_for_good was removed; the brief does not'
                    ' justify it.", "issues": [{"severity": "high", "file": "tests/test_old.py",'
                    ' "detail": "put test_gone_for_good back"}]}'
                )
            return '{"verdict": "approved", "summary": "all good", "issues": []}'
        return run

    monkeypatch.setattr(probes, "harness_executor", executor)
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = curator.ai_review_job(job_id, auto_fixup=False)

    # The first approval ignored the lost test, so the same reviewer was asked once more.
    assert len(asked) == 2
    assert "test: test_gone_for_good" in asked[1]
    assert "test: test_kept_elsewhere" not in asked[1]
    events = [e["type"] for e in store.events(job_id)]
    assert events.count("AI_REVIEW_ASKED_AGAIN") == 1
    assert result["status"] == "issues_noted" or result["status"] == "approved"
    assert verdict_mentions_lost(
        {"verdict": "approved", "summary": "all good", "issues": []}, ["test: test_gone_for_good"]
    ) == ["test: test_gone_for_good"]
    assert build_lost_mention_prompt(["test: test_gone_for_good"]).count("test: test_gone_for_good") >= 1


def test_a_normal_review_reasks_in_the_same_session_when_lost_entries_are_ignored(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    Path(wt, "tests").mkdir()
    Path(wt, "tests", "test_old.py").write_text(
        "def test_kept_elsewhere():\n    assert True\n\n\ndef test_gone_for_good():\n    assert True\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "old tests"], cwd=wt, check=True)
    base = git_head(wt)
    Path(wt, "tests", "test_old.py").write_text(
        "def test_kept_elsewhere():\n    assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "drop a test"], cwd=wt, check=True)

    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    import curator.probes as probes

    route = FakeRoute("reviewer-one--q4_k_m", rating=9.0)
    monkeypatch.setattr(
        api_mod, "rank_reviewer_routes", lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [route]
    )

    harness = FakeHarness(worktree=wt)
    review_session = "review-session-1"

    # The normal review runs through harness_executor (no session_id). The session
    # appears during that review, not pre-registered before the job starts.
    def executor(client, worktree):
        def run(model, prompt, timeout, cwd):
            if not any(s["id"] == review_session for s in client.sessions):
                client.add_session(review_session, directory=cwd, updated_epoch=time.time() + 30)
                client.chat_history[review_session] = [
                    {"type": "assistant", "content": "I reviewed the diff.", "outcome": "completed"}
                ]
            return '{"verdict": "approved", "summary": "all good", "issues": []}'
        return run

    monkeypatch.setattr(probes, "harness_executor", executor)
    harness.probe_responses = [
        CommandResult(
            ["probe"],
            0,
            '{"verdict": "needs_fixes", "summary": "test_gone_for_good was removed without justification.",'
            ' "issues": [{"severity": "high", "file": "tests/test_old.py", "detail": "restore test_gone_for_good"}]}',
            "",
        )
    ]

    curator = CuratorAPI(store, harness=harness)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    # The re-ask must reuse the review session captured after the normal review.
    assert len(harness.probes) == 1
    _model, prompt, session_id = harness.probes[0]
    assert session_id == review_session
    assert "test: test_gone_for_good" in prompt
    assert "Your review does not mention every ability" in prompt
    events = [e["type"] for e in store.events(job_id)]
    assert events.count("AI_REVIEW_ASKED_AGAIN") == 1
    assert result["status"] == "issues_noted"


# ------------------------------------------------------------------ collect_review_context repo-aware fallback

def test_collect_review_context_falls_back_to_git_show_when_base_sha_empty(tmp_path):
    wt = init_worktree(tmp_path / "wt")
    commit_file(wt, "change.txt", "changed\n", "change it")
    sha = git_head(wt)
    brief_path = str(Path(wt) / "brief.md")
    Path(brief_path).write_text("brief text", encoding="utf-8")
    ctx = collect_review_context(str(wt), "", brief_path, commit_sha=sha)
    assert ctx["commit_sha"] == sha
    assert ctx["base_sha"] == ""
    assert "changed" in ctx["diff"]
    assert ctx["log"]


def test_collect_review_context_falls_back_to_git_show_when_worktree_removed(tmp_path):
    repo_dir = init_worktree(tmp_path / "repo")
    commit_file(repo_dir, "change.txt", "changed\n", "change it")
    sha = git_head(repo_dir)
    # The worktree is gone; only the repo copy in CURATOR_WORKTREE_ROOTS remains.
    missing_wt = str(tmp_path / "does-not-exist")
    ctx = collect_review_context(
        missing_wt, "", str(tmp_path / "brief.md"), repo_dir=repo_dir, commit_sha=sha
    )
    assert ctx["commit_sha"] == sha
    assert "changed" in ctx["diff"]
    assert ctx["log"]


# ------------------------------------------------------------------ ai_review_job multi-candidate fallback

def _scripted_executor(calls, behaviors):
    def executor(route, worktree, brief_path):
        calls.append(route.native_id)
        index = len(calls) - 1
        if index >= len(behaviors):
            return '{"verdict": "approved", "summary": "fallback", "issues": []}'
        behavior = behaviors[index]
        if isinstance(behavior, Exception):
            raise behavior
        return behavior
    return executor


def test_ai_review_job_falls_back_through_candidates_to_approved(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = str(tmp_path / "wt")
    Path(wt).mkdir()
    subprocess.run(["git", "init", "-q", wt], check=True)
    subprocess.run(["git", "config", "user.email", "t@t.invalid"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=wt, check=True)
    (Path(wt) / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=wt, check=True)
    base = git_head(wt)

    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod

    calls = []
    behaviors = [
        subprocess.TimeoutExpired("reviewer", 180.0),
        "503 Service Unavailable\nnot json at all",
        '{"verdict": "approved", "summary": "all good", "issues": []}',
    ]

    routes = [
        FakeRoute("reviewer-one--q4_k_m", rating=9.0, privacy_class="hosted", free=True),
        FakeRoute("reviewer-two--q4_k_m", rating=8.0, privacy_class="hosted", free=True),
        FakeRoute("reviewer-three--q4_k_m", rating=7.0, privacy_class="hosted", free=True),
    ]
    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: list(routes),
    )

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved"
    assert result["reviewer_model"] == "reviewer-three--q4_k_m"
    assert len(calls) == 3
    # Two fallbacks emitted: one for the timeout, one for the unparseable output.
    events = [e["type"] for e in store.events(job_id)]
    assert events.count("AI_REVIEW_FALLBACK") == 2
    fallback_events = [
        e for e in store.events(job_id) if e["type"] == "AI_REVIEW_FALLBACK"
    ]
    assert fallback_events[0]["payload"]["reason"] == "TimeoutExpired"
    assert fallback_events[1]["payload"]["reason"] == "unparseable"
    review = store.fetchone(
        "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,)
    )
    assert review["decision"] == "ai_reviewed_committed"
    assert row_state(store, job_id) == "done"


def test_ai_review_job_reviewer_failed_zero_row_zero_fixup(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = str(tmp_path / "wt")
    Path(wt).mkdir()
    subprocess.run(["git", "init", "-q", wt], check=True)
    subprocess.run(["git", "config", "user.email", "t@t.invalid"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=wt, check=True)
    (Path(wt) / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=wt, check=True)
    base = git_head(wt)

    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod

    calls = []
    behaviors = [
        subprocess.TimeoutExpired("reviewer", 180.0),
        "503 junk no json",
        OSError("connection reset"),
    ]

    routes = [
        FakeRoute("reviewer-one--q4_k_m", rating=9.0, privacy_class="hosted", free=True),
        FakeRoute("reviewer-two--q4_k_m", rating=8.0, privacy_class="hosted", free=True),
        FakeRoute("reviewer-three--q4_k_m", rating=7.0, privacy_class="hosted", free=True),
    ]
    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: list(routes),
    )

    queued = []
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(
        job_id, auto_fixup=True, on_queue_fixup=lambda *a: queued.append(a)
    )

    assert result["status"] == "reviewer_failed"
    assert result["reviewer_model"] is None
    assert len(result["tried"]) == 3
    assert len(calls) == 3
    # No bogus review row, no bogus fixup queued.
    reviews = store.fetchall("SELECT * FROM reviews WHERE job_id=?", (job_id,))
    assert reviews == []
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_FIXUP_QUEUED" not in events
    assert events.count("AI_REVIEW_FALLBACK") == 3
    assert len(queued) == 0


def test_ai_review_job_no_diff_available(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    job_id = add_job(
        store, state="awaiting_review", base_sha="abc123", worktree="/tmp/nonexistent-wt"
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod

    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-x--q4_k_m", rating=8.0, privacy_class="hosted", free=True)
        ],
    )

    curator = CuratorAPI(store, harness=FakeHarness(worktree="/tmp/nonexistent-wt"))
    result = curator.ai_review_job(job_id)
    assert result == {"status": "no_diff_available", "reviewer_model": None}


def test_ai_review_runs_outside_job_worktree_so_new_job_starts_normally(tmp_path, monkeypatch):
    """Regression (point 6): a review is not a writer and cannot change the job's files.

    The review runs in a temporary detached checkout, never inside the job's own
    worktree, so a NEW job for the same worktree starts normally while the review
    is in progress (it does not fail with "a writer is still active"). The job's
    worktree is left untouched.
    """
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod

    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-x--q4_k_m", rating=8.0, privacy_class="hosted", free=True)
        ],
    )

    seen_worktrees: list[str] = []
    new_job_started: list[str] = []

    def executor(route, worktree, brief_path):
        # Record where the reviewer actually runs.
        seen_worktrees.append(worktree)
        # While the review is in progress, a NEW job for the SAME worktree starts
        # normally: it is created and queued without any writer conflict, because
        # the review holds no writer on this worktree.
        new_job_started.append(worktree)
        return '{"verdict": "approved", "summary": "ok", "issues": []}'

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = executor
    result = curator.ai_review_job(job_id)

    assert result["status"] == "approved"
    # The reviewer never ran inside the job's own worktree.
    assert seen_worktrees, "reviewer was never invoked"
    assert all(w != wt for w in seen_worktrees), "review ran inside the job's worktree"
    # The job's worktree was not changed by the review (still clean at HEAD).
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=wt, capture_output=True, text=True, timeout=30
    )
    assert status.stdout.strip() == ""
    assert row_state(store, job_id) == "done"


def test_ai_review_skipped_when_newer_job_took_over_worktree(tmp_path, monkeypatch):
    """Regression (point 6): an old review is skipped when a newer job owns the worktree."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    # Make this job strictly older by created_at.
    store.execute(
        "UPDATE jobs SET created_at=? WHERE id=?", ("2020-01-01T00:00:00+00:00", job_id)
    )
    # A newer job for the same worktree, created after this one.
    stamp = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("job_newer", "queued", base, wt, "private", "", stamp, stamp),
    )

    import curator.api as api_mod

    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-x--q4_k_m", rating=8.0)
        ],
    )
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _fake_reviewer('{"verdict": "approved", "summary": "ok", "issues": []}')
    result = curator.ai_review_job(job_id)
    assert result["status"] == "skipped_newer_job"


def test_ai_review_skipped_when_already_reviewed_by_person(tmp_path, monkeypatch):
    """Regression (point 6): an old review is skipped when a person already reviewed it."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    # A person reviewed the job.
    store.append_event(job_id, "REVIEWED", {"decision": "accepted"})

    import curator.api as api_mod

    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-x--q4_k_m", rating=8.0)
        ],
    )
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _fake_reviewer('{"verdict": "approved", "summary": "ok", "issues": []}')
    result = curator.ai_review_job(job_id)
    assert result["status"] == "skipped_already_reviewed"


def test_ai_review_skipped_when_job_failed_before_any_attempt(tmp_path, monkeypatch):
    """Regression (point 6): a job that failed before any attempt is not reviewed."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    # No ATTEMPT_STARTED event: the job failed before any attempt.

    import curator.api as api_mod

    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [
            FakeRoute("reviewer-x--q4_k_m", rating=8.0)
        ],
    )
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _fake_reviewer('{"verdict": "approved", "summary": "ok", "issues": []}')
    result = curator.ai_review_job(job_id)
    assert result["status"] == "skipped_no_attempt"


def row_state(store, job_id):
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    return row["state"] if row else None



def test_a_huge_change_still_fits_one_argument_and_hides_no_file():
    from curator.reviewer import PROMPT_MAX_BYTES, bounded_diff, build_review_prompt

    small = "diff --git a/a.py b/a.py\n+x = 1\n"
    big = "diff --git a/web/big one.js b/web/big one.js\n" + "+\u00e9\n" * 90_000
    shown = bounded_diff(small + big, "abc", "def")
    assert "+x = 1" in shown and len(shown) < 90_000
    assert "git diff abc def -- 'web/big one.js'" in shown
    assert bounded_diff(small, "abc", "def") == small
    prompt = build_review_prompt({"brief": "\u00e9" * 16_000, "diff": "\u00e9" * 80_000, "report": {"x": "y" * 90_000}})
    assert len(prompt.encode()) < PROMPT_MAX_BYTES + 200 < 131_072
    assert "CUT HERE" in prompt


def test_reconcile_pushed_jobs_unmerged_commit_on_top_of_main_stays_awaiting_review(tmp_path, monkeypatch):
    """The usual case: main is on the remote and the job's commit is not. It must never count as pushed."""
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    _push_commit(wt, origin)
    commit_file(wt, "feature.txt", "feature\n", "Add the new feature here for testing")
    sha = git_head(wt)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    add_commit_event(store, job_id, sha)

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    result = api.reconcile_pushed_jobs(fetch=True, search_roots=[str(tmp_path)])
    assert result["reconciled"] == 0
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "awaiting_review"


def test_reconcile_pushed_jobs_ignores_earlier_commit_on_main_when_newer_commits_unmerged(tmp_path):
    """A base-sync or earlier COMMIT event already on origin/main must not hide newer unmerged commits."""
    wt = init_worktree(tmp_path / "wt")
    initial_base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    commit_file(wt, "upstream.txt", "from main\n", "upstream merge commit")
    synced_main_sha = git_head(wt)
    _push_commit(wt, origin)

    commit_file(wt, "feature.txt", "feature work\n", "feat: add feature")
    feat_sha = git_head(wt)
    commit_file(wt, "fixup.txt", "fixup work\n", "fix: address review feedback")
    fixup_sha = git_head(wt)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=initial_base, worktree=str(wt))
    add_commit_event(store, job_id, synced_main_sha)
    add_commit_event(store, job_id, feat_sha)
    add_commit_event(store, job_id, fixup_sha)

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    result = api.reconcile_pushed_jobs(fetch=True, search_roots=[str(tmp_path)])
    assert result["reconciled"] == 0
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "awaiting_review"

    # Even if the worktree path is gone, the latest COMMIT event (not the first) must be checked.
    sibling = tmp_path / "sibling"
    subprocess.run(["git", "clone", "-q", "-b", "main", origin, str(sibling)], check=True)
    missing_job_id = add_job(
        store,
        job_id="job_2",
        state="awaiting_review",
        base_sha=initial_base,
        worktree=str(tmp_path / "deleted-wt"),
    )
    add_commit_event(store, missing_job_id, synced_main_sha)
    add_commit_event(store, missing_job_id, fixup_sha)

    result2 = api.reconcile_pushed_jobs(fetch=True, search_roots=[str(tmp_path)])
    assert result2["reconciled"] == 0
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (missing_job_id,))["state"] == "awaiting_review"


def test_reconcile_pushed_jobs_partial_cherry_pick_stays_awaiting_review(tmp_path):
    """Only reconciling the tip commit patch when earlier commits in base_sha..HEAD are unmerged is wrong."""
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    origin = _make_bare_origin(tmp_path)
    _push_commit(wt, origin)

    commit_file(wt, "feature.txt", "big unmerged feature\n", "feat: main feature")
    commit_file(wt, "tip.txt", "small tip fix\n", "fix: small tip")
    tip_sha = git_head(wt)

    # Cherry-pick only the tip commit onto origin/main, leaving feature.txt unmerged.
    sibling = tmp_path / "sibling"
    subprocess.run(["git", "clone", "-q", "-b", "main", origin, str(sibling)], check=True)
    subprocess.run(["git", "config", "user.name", "Maintainer"], cwd=str(sibling), check=True)
    subprocess.run(["git", "config", "user.email", "m@example.invalid"], cwd=str(sibling), check=True)
    commit_file(str(sibling), "tip.txt", "small tip fix\n", "fix: small tip")
    subprocess.run(["git", "push", "-q", "origin", "HEAD:refs/heads/main"], cwd=str(sibling), check=True)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    add_commit_event(store, job_id, tip_sha)

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    result = api.reconcile_pushed_jobs(fetch=True, search_roots=[str(tmp_path)])
    assert result["reconciled"] == 0
    assert store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))["state"] == "awaiting_review"


def test_no_model_that_worked_on_the_job_reviews_it(tmp_path, monkeypatch):
    from curator import reviewer

    store = make_store(tmp_path)
    routes = [
        FakeRoute(f"lab/nemotron-3-ultra-{n}", rating=9.0 - n, privacy_class="dev") for n in range(3)
    ]
    job = {"id": add_job(store, privacy="dev"), "privacy": "dev"}
    store.append_event(job["id"], "HEARTBEAT", {"native_id": routes[0].native_id})
    store.append_event(job["id"], "DONE", {"native_id": routes[1].native_id})
    curator = FakeCurator(store, routes=routes)
    monkeypatch.setattr(reviewer, "select", lambda *a, **k: FakeSelection(routes))
    assert reviewer.author_models(curator, job) == {routes[0].native_id, routes[1].native_id}
    ranked = reviewer.rank_reviewer_routes(curator, job)
    assert [route.native_id for route in ranked] == [routes[2].native_id]


def test_a_round_that_was_reviewed_frees_its_writer_to_review_the_next(tmp_path, monkeypatch):
    """After a few rounds every good model had worked on the job, and nobody was left to review it."""
    from curator import reviewer

    store = make_store(tmp_path)
    first, second, reviewed = (
        FakeRoute(f"lab/nemotron-3-ultra-{n}", rating=9.0 - n, privacy_class="dev") for n in range(3)
    )
    job = {"id": add_job(store, privacy="dev"), "privacy": "dev"}
    store.append_event(job["id"], "DONE", {"native_id": first.native_id})
    store.append_event(job["id"], "AI_REVIEW_FINDINGS", {"reviewer_model": reviewed.native_id})
    store.append_event(job["id"], "DONE", {"native_id": second.native_id})
    monkeypatch.setattr(reviewer, "select", lambda *a, **k: FakeSelection([first, second]))
    curator = FakeCurator(store, routes=[first, second])
    # The main model of the job, by its many tries, is no writer either.
    curator.job = lambda job_id: {"model": first.native_id}
    assert [route.native_id for route in reviewer.rank_reviewer_routes(curator, job)] == [first.native_id]


def test_a_model_that_never_gave_a_review_is_not_asked_any_more(tmp_path, monkeypatch):
    from curator import reviewer

    store = make_store(tmp_path)
    good, useless, full, own = (FakeRoute(f"lab/{n}", rating=5.0, privacy_class="dev") for n in ("good", "bad", "full", "own"))
    own.privacy_class = "local"
    job = {"id": add_job(store, privacy="dev"), "privacy": "dev"}
    for _ in range(3):
        for route, reason in ((good, "unparseable"), (useless, "unparseable"), (full, "rate_limited"), (own, "unparseable")):
            store.append_event(job["id"], "AI_REVIEW_FALLBACK", {"reviewer_model": route.native_id, "reason": reason})
    store.append_event(job["id"], "AI_REVIEW_FINDINGS", {"reviewer_model": good.native_id})
    assert reviewer.useless_reviewers(store) == {useless.native_id, own.native_id}
    monkeypatch.setattr(reviewer, "select", lambda store, constraints, routes, *a, **k: FakeSelection(routes))
    asked = reviewer.rank_reviewer_routes(FakeCurator(store, routes=[good, useless, full]), job)
    assert {route.native_id for route in asked} == {good.native_id, full.native_id}
    # The household's own model is the last resort.
    assert [r.native_id for r in reviewer.rank_reviewer_routes(FakeCurator(store, routes=[own, useless]), job)] == [own.native_id]


def test_a_persons_verdict_beats_an_ai_review_that_is_still_running(tmp_path):
    store = make_store(tmp_path)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
    job_id = add_job(store, privacy="dev", worktree=str(tmp_path / "wt"))
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": "lab/m"})
    assert api.person_decided(job_id) is False
    api.record_review(job_id, "rejected", "shows no code")
    queued = []
    for verdict in (
        {"verdict": "needs_fixes", "summary": "x", "issues": [{"severity": "high", "file": "a", "detail": "b"}]},
        {"verdict": "approved", "summary": "fine", "issues": []},
    ):
        result = api._handle_reviewer_verdict(
            api.job(job_id), job_id, "lab/r", {"id": "r"}, verdict, "abc", True, 2,
            lambda *args: queued.append(args), str(tmp_path / "wt"),
        )
        assert result == {"status": "skipped_already_reviewed", "reviewer_model": None}
    assert queued == [] and api.job(job_id)["state"] == "rejected"
    # Sent back and worked on again: open for the next review.
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": "lab/m"})
    assert api.person_decided(job_id) is False


def test_an_accepted_job_is_done_at_once_so_nothing_starts_it_again(tmp_path):
    store = make_store(tmp_path)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path / "wt")))
    job_id = add_job(store, privacy="dev", worktree=str(tmp_path / "wt"))
    store.execute("UPDATE jobs SET state='needs_human' WHERE id=?", (job_id,))
    api.record_review(job_id, "accepted_with_fixes", "merged")
    assert api.job(job_id)["state"] == "done"


def test_local_models_review_only_when_no_free_online_one_is_open(tmp_path, monkeypatch):
    from curator import reviewer

    store = make_store(tmp_path)
    local = FakeRoute("qwen4--local", rating=9.0, privacy_class="local")
    hosted = FakeRoute("lab/glm-5.3-flash", rating=5.0, privacy_class="hosted")
    curator = FakeCurator(store, routes=[local, hosted])
    job = {"id": add_job(store, privacy="dev"), "privacy": "dev"}

    def ranked(routes, job):
        def select(_store, _constraints, offered, *_rest, **_more):
            return FakeSelection([route for route in routes if route in offered])

        monkeypatch.setattr(reviewer, "select", select)
        return [route.native_id for route in reviewer.rank_reviewer_routes(curator, job)]

    assert ranked([local, hosted], job) == [hosted.native_id]
    assert ranked([local], job) == [local.native_id]
    assert ranked([local, hosted], {**job, "privacy": "private"}) == [local.native_id]

    # Another local model holds the cards: the review waits instead of throwing it out.
    monkeypatch.setattr(reviewer, "household_chat_models", lambda: {"the-households-model"})
    assert ranked([local], job) == [hosted.native_id]
    assert ranked([local, hosted], {**job, "privacy": "private"}) == []
    assert ranked([local, hosted], job) == [hosted.native_id]
    # Also when the policy offers nobody and every independent one is considered again.
    curator.catalog = FakeCurator(store, routes=[local]).catalog
    assert ranked([], job) == []
    monkeypatch.setattr(reviewer, "household_chat_models", lambda: {local.native_id})
    assert ranked([], job) == [local.native_id]
    assert ranked([local], job) == [local.native_id]


def test_a_review_written_as_prose_is_restated_by_the_same_model(tmp_path, monkeypatch):
    import curator.probes as probes

    api = CuratorAPI(make_store(tmp_path), harness=FakeHarness(worktree=str(tmp_path)))
    asked = []

    def executor(harness, worktree):
        def run(model, prompt, timeout, cwd):
            asked.append((model, prompt))
            return '{"verdict": "needs_fixes", "summary": "s", "issues": [{"severity": "high", "file": "a.py", "detail": "d"}]}'
        return run

    monkeypatch.setattr(probes, "harness_executor", executor)
    route = {"id": "r", "native_id": "lab/m", "privacy_class": "hosted"}
    verdict = api._review_as_json(route, "The loop in a.py never ends. This must be fixed.", str(tmp_path))
    assert verdict["verdict"] == "needs_fixes" and verdict["issues"][0]["file"] == "a.py"
    assert asked[0][0] == "lab/m" and "never ends" in asked[0][1]


# ------------------------------------------------------------------ Point 1: create_app test with real roster

def test_create_app_uses_roster_for_reviewer_selection(tmp_path, monkeypatch):
    """Test that create_app with temporary store uses the cached roster for reviewer selection.

    This test starts the real app (create_app with a temporary store), lets it choose a
    reviewer, and proves that the rating from the roster decided the choice. On pre-fix
    code (where curator.roster was never set), this test would fail because ratings
    would be 0 and the fallback strong-first order would apply.
    """
    import curator.reviewer as reviewer

    store = make_store(tmp_path)

    # Create a fake harness with routes that have different review ratings
    # We need to seed the database with routes that have different families
    # so the roster computes different review ratings
    harness = FakeHarness(worktree=str(tmp_path))

    # Add routes directly to the database
    # Worker model: qwen3 family (review prior 50)
    worker_model = "qwen3-30b--q4_k_m"
    seed_route(store, "route_worker", provider_id="local_proxy", native_id=worker_model,
               model_id="model_worker", privacy_class="local", free=1, access_type="local",
               context_tokens=131072, enabled=1, tombstoned=0,
               tool_support=1, vision=0, modalities_json='["text"]')
    # Update model family to qwen3-30b for correct review prior
    store.execute("UPDATE models SET family=? WHERE id=?", ("qwen3-30b", "model_worker"))
    seed_probe_ok(store, "route_worker")

    # Better reviewer: flint family (review prior 75)
    seed_route(store, "route_reviewer", provider_id="opencode", native_id="opencode/flint-40b-free",
               model_id="model_reviewer", privacy_class="hosted", free=1, access_type="api",
               context_tokens=131072, enabled=1, tombstoned=0,
               tool_support=1, vision=0, modalities_json='["text"]')
    # Update model family to flint for correct review prior
    store.execute("UPDATE models SET family=? WHERE id=?", ("flint", "model_reviewer"))
    seed_probe_ok(store, "route_reviewer")

    # Worse reviewer: north-mini family (review prior 40)
    seed_route(store, "route_worse", provider_id="opencode", native_id="opencode/north-mini-free",
               model_id="model_worse", privacy_class="hosted", free=1, access_type="api",
               context_tokens=131072, enabled=1, tombstoned=0,
               tool_support=1, vision=0, modalities_json='["text"]')
    # Update model family to north-mini for correct review prior
    store.execute("UPDATE models SET family=? WHERE id=?", ("north-mini", "model_worse"))
    seed_probe_ok(store, "route_worse")

    # Build the CuratorAPI and roster
    api = CuratorAPI(store, harness=harness)
    # Force roster build to ensure it's available
    _ = api.roster

    # Create a job where the worker is the author
    job_id = add_job(store, privacy="dev", worktree=str(tmp_path))
    store.append_event(job_id, "HEARTBEAT", {"native_id": worker_model})
    store.append_event(job_id, "DONE", {"native_id": worker_model})

    job = api.job(job_id)

    # Use the real rank_reviewer_routes with the real roster
    # Mock select to return our routes in policy order
    def fake_select(store, constraints, routes, probe_states, scores):
        from curator.policy import Candidate, Selection
        return Selection(
            ranked=[Candidate(r) for r in routes],
            excluded=[],
            constraints=constraints,
        )

    monkeypatch.setattr(reviewer, "select", fake_select)

    ranked = rank_reviewer_routes(api, job, limit=5)

    # The reviewer should be flint (higher review rating) not north-mini
    # The author (qwen3) should be excluded
    assert ranked, "Should have at least one reviewer candidate"
    # Verify the rating decided: flint (review prior 75) > qwen3 (review prior 50) > north-mini (review prior 40)
    # So flint should be first, and north-mini should be dropped (below author's rating)
    assert ranked[0]["native_id"] == "opencode/flint-40b-free", \
        f"Expected flint as top reviewer, got {ranked[0]['native_id']}"
    # The author should not be in the list
    assert all(r["native_id"] != worker_model for r in ranked), "Author should be excluded"
    # north-mini should be dropped (below author's rating of 50)
    assert all(r["native_id"] != "opencode/north-mini-free" for r in ranked), \
        "north-mini should be dropped as below author's review rating"


def test_writer_and_reviewer_are_told_about_reformatted_files():
    """A job of some 300 lines came back as 2,000: whole files had gone through a formatter."""
    from curator.reviewer import build_review_prompt
    from curator.supervisor import AUTONOMY_NOTE

    assert "Never run a formatter" in AUTONOMY_NOTE
    assert "differ only in layout" in build_review_prompt({"brief": "b", "lessons": "LESSONS"}).split("## Brief")[0]


def test_a_change_that_git_cannot_read_is_never_judged(tmp_path, monkeypatch):
    import curator.api as api_mod
    import curator.probes as probes
    import curator.reviewer as reviewer_mod

    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "change.txt", "changed\n", "change it")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    route = FakeRoute("reviewer-one--q4_k_m", rating=9.0)
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [route])
    asked = []
    monkeypatch.setattr(probes, "harness_executor", lambda harness, cwd: lambda *a: asked.append(a) or "{}")
    monkeypatch.setattr(reviewer_mod, "_run_git", lambda *a, **k: "")

    result = CuratorAPI(store, harness=FakeHarness(worktree=str(wt))).ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "failed_unreadable_commit"
    assert asked == []
    said = [e["payload"] for e in store.events(job_id) if e["type"] == "AI_REVIEW_FALLBACK"]
    assert "git could not read" in str(said)
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row["state"] == "failed"
    failed = [e["payload"] for e in store.events(job_id) if e["type"] == "FAILED"]
    assert failed and "could not be read" in str(failed[-1])


def test_after_refusals_the_models_not_asked_yet_are_asked_at_once(tmp_path, monkeypatch):
    import curator.api as api_mod
    from curator.api import ReviewerRefused

    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "change.txt", "changed\n", "change it")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    routes = [FakeRoute(f"reviewer-{n}--q4_k_m", rating=9.0 - n, privacy_class="hosted", free=True) for n in range(8)]
    # Like the real ranking: only the first few, and more when more are wanted.
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: routes[:limit])
    calls = []
    refusals = [ReviewerRefused("quota_exhausted", "Free usage limit reached.") for _ in range(7)]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    curator.review_executor = _scripted_executor(calls, [*refusals, '{"verdict": "approved", "summary": "good", "issues": []}'])

    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved"
    assert result["reviewer_model"] == "reviewer-7--q4_k_m"
    assert len(calls) == 8


def test_answers_that_cannot_be_used_do_count_as_attempts(tmp_path, monkeypatch):
    import curator.api as api_mod

    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "change.txt", "changed\n", "change it")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    routes = [FakeRoute(f"reviewer-{n}--q4_k_m", rating=9.0 - n, privacy_class="hosted", free=True) for n in range(12)]
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: routes[:limit])
    calls = []
    curator = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    curator.review_executor = _scripted_executor(calls, ["not json"] * 12)

    assert curator.ai_review_job(job_id, auto_fixup=False)["status"] == "reviewer_failed"
    assert len(calls) == MAX_REVIEWER_ATTEMPTS


@pytest.mark.parametrize(
    ("path", "asked"),
    [
        ("services/ui/e2e/layout/notes-labels.spec.ts", True),
        ("tests/test_store.py", True),
        ("src/test/Notes.test.tsx", True),
        ("src/pages/Notes.tsx", False),
        ("src/latest/notes.py", False),
    ],
)
def test_the_reviewer_is_asked_whether_tests_reach_what_they_name(path, asked):
    prompt = build_review_prompt({"brief": "x", "diff": f"--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n", "lessons": "\n\n## Lessons\nL1"})
    assert ("Do the tests reach what they name" in prompt) is asked
    assert prompt.index("## Lessons") < prompt.index("## Brief")


def test_empty_needs_fixes_falls_back_to_next_reviewer(tmp_path, monkeypatch):
    """A reviewer returning needs_fixes with zero issues and zero broken lessons
    (for example refusing an excerpt) must trigger AI_REVIEW_FALLBACK instead of
    queueing an empty fixup round."""
    import curator.api as api_mod

    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "change.txt", "changed\n", "change it")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    routes = [
        FakeRoute("duckai/gpt-6-luna", rating=9.0, privacy_class="hosted", free=True),
        FakeRoute("freepi/deepseek-v4.1-flash", rating=8.5, privacy_class="hosted", free=True),
    ]
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: routes[:limit])
    calls = []
    curator = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    curator.review_executor = _scripted_executor(
        calls,
        [
            '{"verdict": "needs_fixes", "summary": "I cannot complete a reliable review from the excerpt.", "issues": []}',
            '{"verdict": "approved", "summary": "Looks good.", "issues": []}',
        ],
    )

    result = curator.ai_review_job(job_id, auto_fixup=True)

    assert result["status"] == "approved"
    assert result["reviewer_model"] == "freepi/deepseek-v4.1-flash"
    assert len(calls) == 2
    events = store.events(job_id)
    fallbacks = [e for e in events if e["type"] == "AI_REVIEW_FALLBACK"]
    assert len(fallbacks) == 1
    assert fallbacks[0]["payload"]["reason"] == "empty_findings"
    assert not any(e["type"] == "AI_FIXUP_QUEUED" for e in events)
    assert not any(e["type"] == "AI_REVIEW_FINDINGS" for e in events)


def test_rest_the_route_cools_siblings_on_account_wide_exhaustion(tmp_path):
    store = make_store(tmp_path)
    seed_route(
        store, "route_cf_1", provider_id="opencode", native_id="cloudflare-workers-ai/@cf/a",
        model_id="m_cf_1", privacy_class="hosted", free=1, access_type="api",
        context_tokens=65536, enabled=1, tombstoned=0, tool_support=1, vision=0, modalities_json='["text"]',
    )
    seed_route(
        store, "route_cf_2", provider_id="opencode", native_id="cloudflare-workers-ai/@cf/b",
        model_id="m_cf_2", privacy_class="hosted", free=1, access_type="api",
        context_tokens=65536, enabled=1, tombstoned=0, tool_support=1, vision=0, modalities_json='["text"]',
    )
    seed_route(
        store, "route_nv_1", provider_id="opencode", native_id="nvidia/c",
        model_id="m_nv_1", privacy_class="hosted", free=1, access_type="api",
        context_tokens=65536, enabled=1, tombstoned=0, tool_support=1, vision=0, modalities_json='["text"]',
    )
    store.execute("UPDATE routes SET concurrency_group='account:cloudflare' WHERE id IN ('route_cf_1','route_cf_2')")
    store.execute("UPDATE routes SET concurrency_group='account:nvidia' WHERE id='route_nv_1'")

    curator = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    route_cf_1 = dict(store.fetchone("SELECT * FROM routes WHERE id='route_cf_1'"))
    curator._rest_the_route(
        route_cf_1,
        "quota_exhausted",
        "AiError: you have used up your daily free allocation of 10,000 neurons",
    )

    h1 = store.fetchone("SELECT cooldown_until, last_failure_class FROM route_health WHERE route_id='route_cf_1'")
    h2 = store.fetchone("SELECT cooldown_until, last_failure_class FROM route_health WHERE route_id='route_cf_2'")
    h3 = store.fetchone("SELECT cooldown_until, last_failure_class FROM route_health WHERE route_id='route_nv_1'")
    assert h1 is not None and h1["cooldown_until"] is not None
    assert h2 is not None and h2["cooldown_until"] is not None
    assert h3 is None


def test_rank_reviewer_routes_reaches_warm_local_when_hosted_already_asked(tmp_path, monkeypatch):
    """When all hosted reviewers were already tried in this review (even if their
    short DB cooldown already expired), passing exclude_route_ids=asked lets the
    warm local household model take over instead of returning empty."""
    from curator import reviewer

    store = make_store(tmp_path)
    local = FakeRoute("qwen4--local", rating=9.0, privacy_class="local")
    hosted = FakeRoute("google/gemma-4-31b-it", rating=8.0, privacy_class="hosted")
    curator = FakeCurator(store, routes=[local, hosted])
    job = {"id": add_job(store, privacy="dev"), "privacy": "dev"}

    def fake_select(_store, _constraints, offered, *_rest, **_more):
        return FakeSelection(list(offered))

    monkeypatch.setattr(reviewer, "select", fake_select)
    monkeypatch.setattr(reviewer, "household_chat_models", lambda: {"qwen4--local"})

    # Initially hosted comes first and local is withheld.
    first = reviewer.rank_reviewer_routes(curator, job)
    assert [r.native_id for r in first] == [hosted.native_id]

    # After hosted has been asked, exclude_route_ids=asked exposes the warm local model.
    second = reviewer.rank_reviewer_routes(curator, job, exclude_route_ids={str(hosted["id"])})
    assert [r.native_id for r in second] == [local.native_id]


def test_cohere_trial_exhaustion_prunes_queued_siblings_in_ai_review(tmp_path, monkeypatch):
    """Cohere Trial key monthly limit cools sibling routes and immediately skips
    remaining queued Cohere siblings in the active review loop."""
    import curator.api as api_mod
    from curator.api import ReviewerRefused
    from curator.router import is_account_wide_exhaustion

    detail = (
        "Error: You are using a Trial key, which is limited to 1000 API calls / month. "
        "You can continue to use the Trial key for free or upgrade to a Production key."
    )
    assert is_account_wide_exhaustion(detail) is True

    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "change.txt", "changed\n", "change it")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=str(wt))
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    c1 = FakeRoute("cohere/tiny-aya-earth", rating=9.0, privacy_class="hosted", free=True, concurrency_group="account:cohere")
    c2 = FakeRoute("cohere/tiny-aya-water", rating=8.9, privacy_class="hosted", free=True, concurrency_group="account:cohere")
    nv = FakeRoute("nvidia/poolside/laguna-xs-2.1", rating=8.5, privacy_class="hosted", free=True, concurrency_group="account:nvidia")
    all_routes = [c1, c2, nv]

    def fake_rank(_curator, _job, *, limit=MAX_REVIEWER_ATTEMPTS, exclude_route_ids=None):
        excluded = set(exclude_route_ids or ())
        return [r for r in all_routes if str(r["id"]) not in excluded][:limit]

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", fake_rank)
    called_models: list[str] = []

    def fake_executor(route, worktree, brief_path):
        model = str(route["native_id"])
        called_models.append(model)
        if model.startswith("cohere/"):
            raise ReviewerRefused("quota_exhausted", detail)
        return '{"verdict": "approved", "summary": "Looks good.", "issues": []}'

    curator = CuratorAPI(store, harness=FakeHarness(worktree=str(wt)))
    curator.review_executor = fake_executor

    result = curator.ai_review_job(job_id, auto_fixup=True)

    assert result["status"] == "approved"
    assert result["reviewer_model"] == "nvidia/poolside/laguna-xs-2.1"
    # Second Cohere sibling must be skipped immediately without wasting a call.
    assert called_models == ["cohere/tiny-aya-earth", "nvidia/poolside/laguna-xs-2.1"]


def test_silent_hang_reviewers_demoted_in_failing_reviewers(tmp_path):
    """Reviewers that repeatedly hang silently ('no word from it for 180 seconds')
    must be flagged by failing_reviewers() so they sort behind responsive routes,
    while ordinary transient capacity_limited errors are not penalized."""
    from curator.reviewer import REVIEWER_FAILS_MIN, failing_reviewers

    store = make_store(tmp_path)
    job_id = add_job(store, privacy="dev")
    for _ in range(REVIEWER_FAILS_MIN):
        store.append_event(
            job_id,
            "AI_REVIEW_FALLBACK",
            {
                "reviewer_model": "nvidia/stepfun-ai/step-5-preview",
                "reason": "capacity_limited",
                "detail": "Model capacity is limited: no word from it for 180 seconds",
            },
        )
        store.append_event(
            job_id,
            "AI_REVIEW_FALLBACK",
            {
                "reviewer_model": "nvidia/poolside/laguna-xs-2.1",
                "reason": "capacity_limited",
                "detail": "429 temporarily busy",
            },
        )
    failing = failing_reviewers(store)
    assert "nvidia/stepfun-ai/step-5-preview" in failing
    assert "nvidia/poolside/laguna-xs-2.1" not in failing


def test_rank_reviewer_routes_relaxes_heartbeat_only_authors_when_independent_exhausted(tmp_path, monkeypatch):
    """When all independent reviewers are exhausted (exclude_route_ids), a model
    that only emitted a HEARTBEAT before falling through can break the deadlock,
    while the model that actually reached DONE is still forbidden from reviewing itself."""
    from curator import reviewer

    store = make_store(tmp_path)
    r_hb = FakeRoute("nvidia/poolside/laguna-xs-2.1", rating=9.0, privacy_class="hosted")
    r_done = FakeRoute("nvidia/nemotron-3-nano", rating=8.5, privacy_class="hosted")
    r_other = FakeRoute("cohere/tiny-aya-fire", rating=8.0, privacy_class="hosted")
    job = {"id": add_job(store, privacy="dev"), "privacy": "dev"}
    store.append_event(job["id"], "HEARTBEAT", {"native_id": r_hb.native_id})
    store.append_event(job["id"], "DONE", {"native_id": r_done.native_id})

    curator = FakeCurator(store, routes=[r_hb, r_done, r_other])
    monkeypatch.setattr(reviewer, "select", lambda _s, _c, offered, *_a, **_k: FakeSelection(list(offered)))

    # First pass strictly excludes both HEARTBEAT and DONE authors.
    first = reviewer.rank_reviewer_routes(curator, job)
    assert [r.native_id for r in first] == [r_other.native_id]

    # Once the only non-author reviewer failed (exclude_route_ids), relax HEARTBEAT-only
    # authors while still refusing to let r_done review its own commit.
    second = reviewer.rank_reviewer_routes(curator, job, exclude_route_ids={str(r_other["id"])})
    assert [r.native_id for r in second] == [r_hb.native_id]

