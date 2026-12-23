"""Tests for turned-back review counting and diagnosis/needs_human escalation."""

import json
import pytest

from tests.test_curator_reviewer import make_store, add_job
from tests.curator_fakes import (
    FakeHarness, init_worktree, route_row,
)


def test_turned_back_count_across_jobs_same_worktree(tmp_path):
    """Count turned-back reviews goes across all jobs of one worktree."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt)

    # Create 3 jobs in the same worktree
    job_ids = []
    for i in range(3):
        job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
        store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
        job_ids.append(job_id)

    import curator.api as api_mod
    # Monkeypatch rank_reviewer_routes to return a single route
    api_mod.rank_reviewer_routes = lambda curator, job, *, limit=5: [
        route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
    ]

    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))

    # Run reviews that return ai_issues_found (turned_back count increments)
    for i, job_id in enumerate(job_ids):
        def review_exec(route, worktree, brief_path, _i=i):
            return ('{"verdict": "needs_fixes", "summary": f"issue {_i}", '
                    '"issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}')
        curator.review_executor = review_exec
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)
        assert result["status"] == "issues_noted", (
            f"Job {job_id} should end as issues_noted, got {result['status']}"
        )

    # Check that turned_back count is 3 across all jobs of this worktree
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt:
            assert job["turned_back"] == 3, (
                f"Job {job['id']} should have turned_back=3, got {job['turned_back']}"
            )
            # Also check the worktree-level count
            assert job.get("turned_back_worktree", 0) == 3, (
                f"Job {job['id']} should have turned_back_worktree=3, "
                f"got {job.get('turned_back_worktree')}"
            )

    # Verify the review decisions are all ai_issues_found
    for job_id in job_ids:
        review = store.fetchone(
            "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (job_id,)
        )
        assert review["decision"] == "ai_issues_found", (
            f"Job {job_id} latest review should be ai_issues_found, got {review['decision']}"
        )


def test_turned_back_resets_after_accepted_review(tmp_path):
    """Turned-back count resets after an accepted review."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt)

    # Create 2 jobs
    job_id1 = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id1, "ATTEMPT_STARTED", {"route_id": "test-route"})
    job_id2 = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id2, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    # First 2 rejections, then acceptance
    api_mod.rank_reviewer_routes = lambda curator, job, *, limit=5: [
        route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
    ]
    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))

    # Job 1: 2 rejections then acceptance
    def review_executor_needs_fixes(route, worktree, brief_path):
        return '{"verdict": "needs_fixes", "summary": "issue", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'

    def review_executor_approved(route, worktree, brief_path):
        return '{"verdict": "approved", "summary": "all good", "issues": []}'

    curator.review_executor = review_executor_needs_fixes
    result1a = curator.ai_review_job(job_id1, auto_fixup=False, on_queue_fixup=None)
    assert result1a["status"] == "issues_noted"
    curator.review_executor = review_executor_needs_fixes
    result1b = curator.ai_review_job(job_id1, auto_fixup=False, on_queue_fixup=None)
    assert result1b["status"] == "issues_noted"

    # Now accept job1
    curator.review_executor = review_executor_approved
    result1c = curator.ai_review_job(job_id1, auto_fixup=False, on_queue_fixup=None)
    assert result1c["status"] == "approved"

    # Count should reset for job1 (but job2 still has its count)
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["id"] == job_id1:
            assert job["turned_back"] == 0, (
                f"Job {job_id1} should have turned_back=0 after acceptance, "
                f"got {job['turned_back']}"
            )
        if job["id"] == job_id2:
            assert job["turned_back"] == 2, (
                f"Job {job_id2} should still have turned_back=2, got {job['turned_back']}"
            )


def test_third_turned_back_leads_to_diagnosis(tmp_path):
    """Third turned-back leads to diagnosis run."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt)

    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    call_count = [0]

    def mock_rank_routes(curator, job, *, limit=5):
        call_count[0] += 1
        if call_count[0] <= 3:
            return [route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]
        # On the 4th call (turned_back == 3 diagnosis), return a route
        return [route_row("reviewer-diag--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]

    api_mod.rank_reviewer_routes = mock_rank_routes

    def mock_review_executor(route, worktree, brief_path):
        call_count[0] += 1
        if call_count[0] <= 3:
            return '{"verdict": "needs_fixes", "summary": "issue", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
        # Diagnosis round: return JSON with came_back and next_work
        return '{"came_back": [{"finding": "memory leak", "why": "not properly freed"}], "next_work": ["optimize loop in utils.py"], "summary": "Found memory leak in utils"}'

    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    # Run 3 reviews that return ai_issues_found (incrementing turned_back)
    for _ in range(3):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)
        assert result["status"] == "issues_noted", (
            f"Expected issues_noted, got {result['status']}"
        )

    # Check that the diagnosis brief was written
    diag_path = __import__("pathlib", fromlist=["Path"]).Path(wt) / ".curator-reports" / "diagnosis-round-3.md"
    assert diag_path.exists(), f"Diagnosis brief should exist at {diag_path}"

    # Check the brief content
    diag_content = diag_path.read_text(encoding="utf-8")
    assert "came_back" in diag_content, "Diagnosis brief should contain came_back"
    assert "next_work" in diag_content, "Diagnosis brief should contain next_work"


def test_sixth_turned_back_leads_to_needs_human(tmp_path):
    """Sixth turned-back leads to needs_human state."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt)

    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    call_count = [0]

    def mock_rank_routes(curator, job, *, limit=5):
        call_count[0] += 1
        # Return routes for each of the 6 turns
        return [route_row(f"reviewer-{call_count[0]}--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]

    api_mod.rank_reviewer_routes = mock_rank_routes

    def mock_review_executor(route, worktree, brief_path):
        call_count[0] += 1
        # First 3: ai_issues_found
        if call_count[0] <= 3:
            return '{"verdict": "needs_fixes", "summary": "issue", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
        # Next 2: fixup rounds
        if call_count[0] <= 5:
            return '{"verdict": "needs_fixes", "summary": "issue", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'
        # 6th: should trigger needs_human
        return '{"verdict": "needs_fixes", "summary": "issue", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'

    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    # Run 6 reviews
    for _ in range(6):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)

    # After 6 turnbacks, the job should be needs_human
    assert curator.job(job_id)["state"] == "needs_human", (
        f"Job state should be needs_human after 6 turnbacks"
    )
    # Check the job state
    job_row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job_row["state"] == "needs_human", (
        f"Job state should be needs_human, got {job_row['state']}"
    )
    # Check the turned_back was reset
    turned_back_row = store.fetchone("SELECT turned_back FROM jobs WHERE id=?", (job_id,))
    assert turned_back_row["turned_back"] == 0, (
        f"turned_back should be reset to 0, got {turned_back_row['turned_back']}"
    )


def test_other_worktrees_untouched(tmp_path):
    """Other worktrees' jobs are not touched by turned_back counting."""
    store = make_store(tmp_path)

    # Create two worktrees
    wt1 = init_worktree(tmp_path / "wt1")
    wt2 = init_worktree(tmp_path / "wt2")
    base1 = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt1)
    base2 = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt2)

    # Create jobs in both worktrees
    job_id1 = add_job(store, state="awaiting_review", base_sha=base1, worktree=wt1)
    store.append_event(job_id1, "ATTEMPT_STARTED", {"route_id": "test-route"})
    job_id2 = add_job(store, state="awaiting_review", base_sha=base2, worktree=wt2)
    store.append_event(job_id2, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    api_mod.rank_reviewer_routes = lambda curator, job, *, limit=5: [
        route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
    ]

    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt1))

    # Run 3 rejections on job1
    def review_executor_needs_fixes(route, worktree, brief_path):
        return '{"verdict": "needs_fixes", "summary": "issue", "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]}'

    for _ in range(3):
        curator.ai_review_job(job_id1, auto_fixup=False, on_queue_fixup=None)

    # Job1 should have turned_back=3, job2 should be untouched (0)
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt1:
            assert job["turned_back"] == 3, (
                f"Job in wt1 should have turned_back=3, got {job['turned_back']}"
            )
        if job["worktree"] == wt2:
            assert job["turned_back"] == 0, (
                f"Job in wt2 should have turned_back=0 (untouched), got {job['turned_back']}"
            )
