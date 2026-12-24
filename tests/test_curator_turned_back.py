"""Tests for turned-back review counting and diagnosis/needs_human escalation."""

import json
from datetime import datetime, timedelta, timezone

from tests.test_curator_reviewer import make_store
from tests.curator_fakes import FakeHarness, init_worktree, route_row, git_head


def _insert_job(store, job_id, wt, base, *, state="awaiting_review", stamp=None):
    stamp = stamp or datetime.now(timezone.utc).isoformat()
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, state, base, wt, "private", "", stamp, stamp),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    return job_id


def _insert_review(store, job_id, round_num, decision, created_at):
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, created_at)"
        " VALUES (?, ?, ?, ?)",
        (job_id, round_num, decision, created_at),
    )


def test_turned_back_count_across_jobs_same_worktree(tmp_path):
    """Count turned-back reviews goes across all jobs of one worktree."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)

    base_time = datetime.now(timezone.utc)
    job_ids = []
    for i in range(3):
        job_id = f"job_{i}"
        stamp = (base_time + timedelta(seconds=i)).isoformat()
        _insert_job(store, job_id, wt, base, stamp=stamp)
        job_ids.append(job_id)

    for i, job_id in enumerate(job_ids):
        review_time = (base_time + timedelta(seconds=10 + i)).isoformat()
        _insert_review(store, job_id, 1, "ai_issues_found", review_time)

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
    base = git_head(wt)

    base_time = datetime.now(timezone.utc)
    job_id1 = _insert_job(store, "job_1", wt, base, stamp=(base_time + timedelta(seconds=0)).isoformat())
    job_id2 = _insert_job(store, "job_2", wt, base, stamp=(base_time + timedelta(seconds=1)).isoformat())

    for i in range(2):
        _insert_review(store, job_id1, i + 1, "ai_issues_found", (base_time + timedelta(seconds=10 + i)).isoformat())

    from curator.api import CuratorAPI

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt:
            assert job["turned_back"] == 2, f"Job {job['id']} should have turned_back=2, got {job['turned_back']}"

    _insert_review(store, job_id1, 3, "accepted", (base_time + timedelta(seconds=20)).isoformat())

    jobs = curator.jobs(limit=500)
    for job in jobs:
        if job["worktree"] == wt:
            assert job["turned_back"] == 0, (
                f"Job {job['id']} should have turned_back=0 after acceptance, got {job['turned_back']}"
            )


def test_third_turned_back_leads_to_diagnosis(tmp_path, monkeypatch):
    """Third turned-back leads to diagnosis run."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)

    job_id = "job_diag"
    _insert_job(store, job_id, wt, base)

    import curator.api as api_mod
    from curator.api import CuratorAPI

    def mock_rank_routes(curator, job, *, limit=5):
        return [route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", mock_rank_routes)

    def mock_review_executor(route, worktree, brief_path):
        # Diagnosis prompt is detected by file name.
        if "diagnosis-round-" in str(brief_path):
            return json.dumps({
                "came_back": [{"finding": "memory leak", "why": "not properly freed"}],
                "next_work": ["optimize loop in utils.py"],
                "summary": "Found memory leak in utils"
            })
        return json.dumps({
            "verdict": "needs_fixes",
            "summary": "issue",
            "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}],
        })

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    for i in range(3):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)
        if i < 2:
            assert result["status"] == "issues_noted", f"Expected issues_noted on review {i+1}, got {result}"
        else:
            assert result.get("diagnosis") is True, f"Third review should be a diagnosis, got {result}"
            assert result["status"] in {"diagnosis", "fixup_queued"}, result

    diag_path = __import__("pathlib").Path(wt) / ".curator-reports" / "diagnosis-round-3.md"
    assert diag_path.exists(), f"Diagnosis brief should exist at {diag_path}"
    diag_content = diag_path.read_text(encoding="utf-8")
    assert "memory leak" in diag_content or "came_back" in diag_content.lower()
    assert "optimize loop" in diag_content or "next_work" in diag_content.lower()


def test_sixth_turned_back_leads_to_needs_human(tmp_path, monkeypatch):
    """Sixth turned-back leads to needs_human state."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)

    job_id = "job_needs_human"
    _insert_job(store, job_id, wt, base)

    import curator.api as api_mod
    from curator.api import CuratorAPI

    def mock_rank_routes(curator, job, *, limit=5):
        return [route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", mock_rank_routes)

    def mock_review_executor(route, worktree, brief_path):
        if "diagnosis-round-" in str(brief_path):
            return json.dumps({
                "came_back": [{"finding": "recurring", "why": "not fixed"}],
                "next_work": ["fix the one thing"],
                "summary": "Diagnosis"
            })
        return json.dumps({
            "verdict": "needs_fixes",
            "summary": "issue",
            "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}],
        })

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    # 6 reviews total. 3rd triggers diagnosis. 6th triggers needs_human.
    results = []
    for i in range(6):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=None)
        results.append(result)

    assert results[2].get("diagnosis") is True, f"Third review should be diagnosis: {results[2]}"
    assert results[5]["status"] == "needs_human", f"Sixth review should be needs_human: {results[5]}"

    job_row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job_row["state"] == "needs_human", f"Job state should be needs_human, got {job_row['state']}"


def test_other_worktrees_untouched(tmp_path):
    """Other worktrees' jobs are not touched by turned_back counting."""
    store = make_store(tmp_path)

    wt1 = init_worktree(tmp_path / "wt1")
    wt2 = init_worktree(tmp_path / "wt2")
    base1 = git_head(wt1)
    base2 = git_head(wt2)

    base_time = datetime.now(timezone.utc)
    _insert_job(store, "job_a1", wt1, base1, stamp=(base_time + timedelta(seconds=0)).isoformat())
    _insert_job(store, "job_b1", wt2, base2, stamp=(base_time + timedelta(seconds=1)).isoformat())

    # 3 turned-back reviews on wt1 only
    for i in range(3):
        _insert_review(store, "job_a1", i + 1, "ai_issues_found", (base_time + timedelta(seconds=10 + i)).isoformat())

    from curator.api import CuratorAPI

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt1))
    jobs = curator.jobs(limit=500)
    by_id = {j["id"]: j for j in jobs}
    assert by_id["job_a1"]["turned_back"] == 3
    assert by_id["job_b1"]["turned_back"] == 0


def test_diagnosis_fixup_queues_with_stronger_model(tmp_path, monkeypatch):
    """The diagnosis queues the fixup preferring the strongest free non-author model."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)

    job_id = "job_diag_strong"
    _insert_job(store, job_id, wt, base)

    import curator.api as api_mod
    from curator.api import CuratorAPI

    def mock_rank_routes(curator, job, *, limit=5):
        return [route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted")]

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", mock_rank_routes)

    def mock_review_executor(route, worktree, brief_path):
        if "diagnosis-round-" in str(brief_path):
            return json.dumps({
                "came_back": [{"finding": "memory leak", "why": "not freed"}],
                "next_work": ["optimize loop"],
                "summary": "Found memory leak",
            })
        return json.dumps({
            "verdict": "needs_fixes",
            "summary": "issue",
            "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}],
        })

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    queued = []

    def on_queue_fixup(job, brief_path, fixup_round, model=None):
        queued.append((brief_path, fixup_round, model))

    result = None
    for _ in range(3):
        result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=on_queue_fixup)

    assert result.get("diagnosis") is True, f"Third review should be a diagnosis, got {result}"
    assert queued, "The diagnosis should queue the fixup"
    brief_path, _fixup_round, model = queued[0]
    assert "diagnosis-round-3.md" in str(brief_path)
    assert model == "reviewer-1--q4_k_m", (
        f"Fixup should prefer the strong free non-author model, got {model!r}"
    )


def test_diagnosis_first_raises_second_answers(tmp_path, monkeypatch):
    """First diagnosis candidate raises, second answers with valid diagnosis."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)

    job_id = "job_diag_fail"
    _insert_job(store, job_id, wt, base)

    import curator.api as api_mod
    from curator.api import CuratorAPI

    call_count = [0]

    def mock_rank_routes(curator, job, *, limit=5):
        # Return two candidates
        return [
            route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
            route_row("reviewer-2--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
        ]

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", mock_rank_routes)

    def mock_review_executor(route, worktree, brief_path):
        call_count[0] += 1
        if "diagnosis-round-" in str(brief_path):
            # First call (for first candidate) raises
            if call_count[0] == 1:
                raise RuntimeError("Model is throttled")
            # Second call (for second candidate) succeeds
            return json.dumps({
                "came_back": [{"finding": "memory leak", "why": "not freed"}],
                "next_work": ["optimize loop"],
                "summary": "Found memory leak"
            })
        return json.dumps({
            "verdict": "needs_fixes",
            "summary": "issue",
            "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}],
        })

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    queued = []

    def on_queue_fixup(job, brief_path, fixup_round, model=None):
        queued.append((brief_path, fixup_round, model))

    result = curator.ai_review_job(job_id, auto_fixup=False, on_queue_fixup=on_queue_fixup)

    assert result.get("diagnosis") is True, f"Third review should be a diagnosis, got {result}"
    assert queued, "The diagnosis should queue the fixup after trying second candidate"
    assert call_count[0] == 2, f"Should have tried 2 candidates, got {call_count[0]} calls"
    diag_content = queued[0][0].read_text(encoding="utf-8") if queued else ""
    assert "memory leak" in diag_content or "came_back" in diag_content.lower()


def test_diagnosis_all_fail_uses_original_issues(tmp_path, monkeypatch):
    """All diagnosis candidates fail, normal fixup gets the original issues."""
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)

    job_id = "job_diag_all_fail"
    _insert_job(store, job_id, wt, base)

    import curator.api as api_mod
    from curator.api import CuratorAPI

    def mock_rank_routes(curator, job, *, limit=5):
        # Return two candidates
        return [
            route_row("reviewer-1--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
            route_row("reviewer-2--q4_k_m", family="qwen3-30b", free=True, privacy_class="hosted"),
        ]

    monkeypatch.setattr(api_mod, "rank_reviewer_routes", mock_rank_routes)

    call_count = [0]

    def mock_review_executor(route, worktree, brief_path):
        call_count[0] += 1
        if "diagnosis-round-" in str(brief_path):
            # Both candidates return empty came_back and next_work
            return json.dumps({
                "came_back": [],
                "next_work": [],
                "summary": "Could not diagnose"
            })
        return json.dumps({
            "verdict": "needs_fixes",
            "summary": "issue summary",
            "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}],
        })

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = mock_review_executor

    queued = []

    def on_queue_fixup(job, brief_path, fixup_round, model=None):
        queued.append((brief_path, fixup_round, model))

    # With auto_fixup=True, when diagnosis fails, normal fixup should be queued
    # with the original issues, not an empty diagnosis brief
    result = curator.ai_review_job(job_id, auto_fixup=True, on_queue_fixup=on_queue_fixup)

    # Should have queued a fixup (not a diagnosis brief)
    assert queued, "Should have queued a fixup when diagnosis fails"
    # The brief should be a fixup-round, not a diagnosis-round
    brief_path = queued[0][0]
    assert "fixup-round-" in str(brief_path), f"Expected fixup-round brief, got {brief_path}"
    # The brief should contain the original issues
    brief_content = Path(brief_path).read_text(encoding="utf-8")
    assert "a.py" in brief_content, f"Original issue file should be in brief: {brief_content[:500]}"
    assert "fix it" in brief_content, f"Original issue detail should be in brief: {brief_content[:500]}"
    # No diagnosis brief should have been written
    diag_path = __import__("pathlib").Path(wt) / ".curator-reports" / "diagnosis-round-3.md"
    assert not diag_path.exists(), "Diagnosis brief should NOT be written when all candidates fail"
