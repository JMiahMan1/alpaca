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

    # Create 3 jobs in the same worktree with unique ids and staggered timestamps
    job_ids = []
    from datetime import datetime, timedelta, timezone
    base_time = datetime.now(timezone.utc)
    for i in range(3):
        job_id = f"job_{i}"
        # Stagger timestamps so each job is strictly older than the next
        stamp = (base_time + timedelta(seconds=i)).isoformat()
        store.execute(
            "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, "awaiting_review", base, wt, "private", "", stamp, stamp),
        )
        store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
        job_ids.append(job_id)

    # Directly insert review rows to simulate turned-back reviews
    # This tests the counting logic without going through ai_review_job
    from curator.store import utc_now_iso
    for i, job_id in enumerate(job_ids):
        review_time = (base_time + timedelta(seconds=10 + i)).isoformat()
        store.execute(
            "INSERT INTO reviews (job_id, round, decision, created_at)"
            " VALUES (?, ?, ?, ?)",
            (job_id, 1, "ai_issues_found", review_time),
        )

    # Check that turned_back count is 3 across all jobs of this worktree
    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt:
            assert job["turned_back"] == 3, (
                f"Job {job['id']} should have turned_back=3, got {job['turned_back']}"
            )


def test_turned_back_resets_after_accepted_review(tmp_path):
    """Turned-back count resets after an accepted review."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt)

    # Create 2 jobs with unique ids
    job_id1 = "job_1"
    stamp = __import__("curator.store", fromlist=["utc_now_iso"]).utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id1, "awaiting_review", base, wt, "private", "", stamp, stamp),
    )
    store.append_event(job_id1, "ATTEMPT_STARTED", {"route_id": "test-route"})

    job_id2 = "job_2"
    stamp2 = __import__("curator.store", fromlist=["utc_now_iso"]).utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id2, "awaiting_review", base, wt, "private", "", stamp2, stamp2),
    )
    store.append_event(job_id2, "ATTEMPT_STARTED", {"route_id": "test-route"})

    from datetime import datetime, timedelta, timezone
    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))

    # Insert 2 turned-back reviews for job_1
    base_time = datetime.now(timezone.utc)
    for i in range(2):
        review_time = (base_time + timedelta(seconds=10 + i)).isoformat()
        store.execute(
            "INSERT INTO reviews (job_id, round, decision, created_at)"
            " VALUES (?, ?, ?, ?)",
            (job_id1, i + 1, "ai_issues_found", review_time),
        )

    # Check that turned_back count is 2
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt:
            assert job["turned_back"] == 2, (
                f"Job {job['id']} should have turned_back=2, got {job['turned_back']}"
            )

    # Now insert an accepted review for job_1
    accepted_time = (base_time + timedelta(seconds=20)).isoformat()
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, created_at)"
        " VALUES (?, ?, ?, ?)",
        (job_id1, 3, "accepted", accepted_time),
    )

    # Count should reset for the worktree after acceptance
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt:
            assert job["turned_back"] == 0, (
                f"Job {job['id']} should have turned_back=0 after acceptance, "
                f"got {job['turned_back']}"
            )


def test_third_turned_back_leads_to_diagnosis(tmp_path):
    """Third turned-back leads to diagnosis run."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt)

    job_id = "job_diag"
    stamp = __import__("curator.store", fromlist=["utc_now_iso"]).utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, "awaiting_review", base, wt, "private", "", stamp, stamp),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    import curator.api as api_mod
    review_call_count = [0]

    def mock_rank_routes(curator, job, *, limit=5):
        # Always return the same route for simplicity
        return [route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]

    api_mod.rank_reviewer_routes = mock_rank_routes

    def mock_review_executor(route, worktree, brief_path):
        review_call_count[0] += 1
        if review_call_count[0] <= 3:
            import json
            return json.dumps({
                "verdict": "needs_fixes",
                "summary": "issue",
                "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]
            })
        # Diagnosis round: return JSON with came_back and next_work
        import json
        return json.dumps({
            "came_back": [{"finding": "memory leak", "why": "not properly freed"}],
            "next_work": ["optimize loop in utils.py"],
            "summary": "Found memory leak in utils"
        })

    from curator.api import CuratorAPI
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    # Run 3 reviews that return ai_issues_found (incrementing turned_back)
    for i in range(3):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)
        if i < 2:
            # First 2 reviews: issues_noted
            assert result["status"] == "issues_noted", (
                f"Expected issues_noted on review {i+1}, got {result['status']}"
            )
        else:
            # Third review: diagnosis + fixup_queued
            assert result["status"] == "fixup_queued", (
                f"Expected fixup_queued on review {i+1}, got {result['status']}"
            )
            assert result.get("diagnosis") is True, "Third review should be a diagnosis"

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

    job_id = "job_needs_human"
    stamp = __import__("curator.store", fromlist=["utc_now_iso"]).utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, "awaiting_review", base, wt, "private", "", stamp, stamp),
    )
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
    for i in range(6):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)
        if i == 2:
            # Third review: diagnosis + fixup_queued
            assert result["status"] == "fixup_queued", (
                f"Expected fixup_queued on review {i+1}, got {result['status']}"
            )
            assert result.get("diagnosis") is True, "Third review should be a diagnosis"
        elif i == 5:
            # Sixth review: needs_human
            assert result["status"] == "needs_human", (
                f"Expected needs_human on review {i+1}, got {result['status']}"
            )

    # After 6 turnbacks, the job should be needs_human
    assert curator.job(job_id)["state"] == "needs_human", (
        f"Job state should be needs_human after 6 turnbacks"
    )
    # Check the job state
    job_row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job_row["state"] == "needs_human", (
        f"Job state should be needs_human, got {job_row['state']}"
    )


def test_other_worktrees_untouched(tmp_path):
    """Other worktrees' jobs are not touched by turned_back counting."""
    store = make_store(tmp_path)

    # Create two worktrees
    wt1 = init_worktree(tmp_path / "wt1")
    wt2 = init_worktree(tmp_path / "wt2")
    base1 = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt1)
    base2 = __import__("tests.curator_fakes", fromlist=["git_head"]).git_head(wt2)

    # Create jobs in both worktrees with unique ids
    job_id1 = "job_wt1"
    stamp1 = __import__("curator.store", fromlist=["utc_now_iso"]).utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id1, "awaiting_review", base1, wt1, "private", "", stamp1, stamp1),
    )
    store.append_event(job_id1, "ATTEMPT_STARTED", {"route_id": "test-route"})

    job_id2 = "job_wt2"
    stamp2 = __import__("curator.store", fromlist=["utc_now_iso"]).utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id2, "awaiting_review", base2, wt2, "private", "", stamp2, stamp2),
    )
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
