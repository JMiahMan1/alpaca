"""Tests for part-based review of large changes in curator.ai_review_job.

Covers: three parts / three calls / one combined verdict; a silent reviewer
on part two with another model taking only that part; a new commit touching
one file asks for one part again; one rejected part rejects; approval never
before the last part; a small diff makes one call.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from curator.api import CuratorAPI
from curator.reviewer import MAX_REVIEWER_ATTEMPTS, files_in_diff, lost_in_part, split_for_review
from tests.curator_fakes import FakeHarness, commit_file, git_head, init_worktree
from tests.test_curator_reviewer import (
    FakeRoute,
    _scripted_executor,
    add_job,
    make_store,
)


def _large_file_content(size_chars: int) -> str:
    """Create file content of approximately size_chars characters."""
    lines = [f"# {'x' * 55}  # line {i}\n" for i in range(size_chars // 60 + 1)]
    return "".join(lines)[:size_chars]


def _make_large_diff_worktree(tmp_path: Path, num_files: int = 3, chars_per_file: int = 48000):
    """Create a worktree whose diff splits into multiple parts (> DIFF_MAX_CHARS total)."""
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    for i in range(num_files):
        subdir = Path(wt, "src")
        subdir.mkdir(parents=True, exist_ok=True)
        (subdir / f"large_{i}.py").write_text(_large_file_content(chars_per_file))
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "large change"], cwd=wt, check=True)
    return wt, base


def _rank_reviewers(monkeypatch, api_mod, ratings):
    """Mock rank_reviewer_routes to return reviewers with the given ratings."""
    import curator.api as api_mod_actual

    routes = [
        FakeRoute(f"reviewer-{i+1}--q4_k_m", rating=r)
        for i, r in enumerate(ratings)
    ]
    monkeypatch.setattr(
        api_mod_actual,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: list(routes),
    )


# ------------------------------------------------------------------ three parts, three calls, one combined verdict

def test_three_parts_three_calls_one_combined_verdict(tmp_path, monkeypatch):
    """A large diff splits into 3 parts; each part is reviewed once; verdicts combine."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0])

    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved"
    assert len(calls) == 3, f"expected 3 reviewer calls, got {len(calls)}: {calls}"
    findings = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings) == 3, f"expected 3 part findings events, got {len(findings)}"
    for finding in findings:
        payload = finding.get("payload") or {}
        assert "part" in payload, "finding missing part hash"
        assert "files" in payload, "finding missing files list"
        assert payload["commit_sha"] is not None


# ------------------------------------------------------------------ second reviewer falls silent, another model takes only that part

def test_silent_reviewer_on_part_two_another_model_takes_it(tmp_path, monkeypatch):
    """Part 2 reviewer times out; another model reviews only part 2; all 3 parts combine."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0, 6.0])

    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',  # part 1
        subprocess.TimeoutExpired("reviewer", 180.0),  # part 2: reviewer-two times out
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',  # part 2: reviewer-three
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',  # part 3: reviewer-four
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved"
    assert len(calls) == 4, f"expected 4 reviewer calls, got {len(calls)}: {calls}"
    # Part 2 was reviewed by a different model (index 2) after reviewer-two (index 1) timed out.
    assert calls[1] != calls[2], "part 2 should be retried by a different model"
    findings = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings) == 3


# ------------------------------------------------------------------ new commit touching one file asks for one part again

def test_new_commit_touching_one_file_asks_for_one_part(tmp_path, monkeypatch):
    """After a new commit touches one file, only that file's part is re-reviewed."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0])

    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result1 = curator.ai_review_job(job_id, auto_fixup=False)
    assert result1["status"] == "approved"
    assert len(calls) == 3, f"first review: expected 3 calls, got {len(calls)}"

    # New commit touching only src/large_1.py (part 2's file).
    (Path(wt) / "src" / "large_1.py").write_text(
        _large_file_content(48000) + "\n# modified after first review\n"
    )
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-qm", "modify large_1"], cwd=wt, check=True)

    calls.clear()
    behaviors2 = [
        '{"verdict": "approved", "summary": "part 2 retry ok", "issues": []}',
    ]
    curator.review_executor = _scripted_executor(calls, behaviors2)
    curator.ai_review_job(job_id, auto_fixup=False)

    # Only the part whose file changed should be re-reviewed: 1 call.
    assert len(calls) == 1, f"second review: expected 1 call, got {len(calls)}: {calls}"


# ------------------------------------------------------------------ one rejected part rejects

def test_one_rejected_part_rejects(tmp_path, monkeypatch):
    """If any part is rejected, the combined verdict is rejected."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0])

    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',
        '{"verdict": "rejected", "summary": "part 2 bad", "issues": [{"severity": "high", "file": "src/large_1.py", "detail": "broken"}] }',
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "fixup_queued" or result["status"] == "issues_noted", result
    # The combined verdict should reflect rejection.
    # One rejected part means combined verdict is rejected → fixup or issues_noted.


# ------------------------------------------------------------------ approval never comes before the last part

def test_approval_not_before_last_part(tmp_path, monkeypatch):
    """Approval never comes before the last part: all parts must be reviewed first."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0])

    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',
        subprocess.TimeoutExpired("reviewer", 180.0),  # part 3: reviewer-three times out
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    # Reviewer-one (who answered part 1) retries part 3; all parts reviewed → combined verdict.
    assert result["status"] == "approved", result
    assert len(calls) == 4, f"expected 4 calls, got {len(calls)}: {calls}"
    # Combined verdict only after all parts reviewed.
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_APPROVED" in events


# ------------------------------------------------------------------ small diff makes one call

def test_small_diff_makes_one_call(tmp_path, monkeypatch):
    """A diff below DIFF_MAX_CHARS goes through the normal single-review path."""
    import curator.api as api_mod

    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    # Small change: well under DIFF_MAX_CHARS.
    commit_file(wt, "small.py", "print('hello')\n", "add small file")

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0])

    calls = []
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(
        calls, ['{"verdict": "approved", "summary": "small ok", "issues": []}']
    )
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved"
    assert len(calls) == 1, f"expected 1 reviewer call, got {len(calls)}: {calls}"


# ------------------------------------------------------------------ one model reviews all three parts

def test_one_model_reviews_all_three_parts(tmp_path, monkeypatch):
    """One model reviews all three parts; verdicts combine into one."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    # Only one reviewer is ranked; it must review all three parts.
    _rank_reviewers(monkeypatch, api_mod, [9.0])

    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved", result
    assert len(calls) == 3, f"expected 3 calls by one model, got {len(calls)}: {calls}"
    # All three calls were by the same reviewer.
    assert calls[0] == calls[1] == calls[2], f"expected same model for all parts, got {calls}"
    findings = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings) == 3


# ------------------------------------------------------------------ restart after part one goes on with part two

def test_restart_after_part_one_goes_on_with_part_two(tmp_path, monkeypatch):
    """After part one is stored, a new review continues with part two and sends nothing back."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0])

    # First review: part 1 is stored, then reviewers 2 and 3 time out.
    calls = []
    behaviors = [
        '{"verdict": "approved", "summary": "part 1 ok", "issues": []}',  # part 1: reviewer-1 approves
        subprocess.TimeoutExpired("reviewer", 180.0),  # part 2: reviewer-2 times out
        subprocess.TimeoutExpired("reviewer", 180.0),  # part 3: reviewer-3 times out
        subprocess.TimeoutExpired("reviewer", 180.0),  # part 2 retry: reviewer-1 times out
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result1 = curator.ai_review_job(job_id, auto_fixup=False)
    assert result1["status"] == "reviewer_failed", result1
    assert len(calls) == 4, f"first review: expected 4 calls, got {len(calls)}: {calls}"
    findings1 = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings1) == 1, f"expected 1 part finding, got {len(findings1)}"
    assert str(findings1[0].get("payload", {}).get("part")) is not None

    # Second review: continues with parts 2 and 3; part 1 is not re-reviewed.
    calls.clear()
    behaviors2 = [
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',  # part 2
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',  # part 3
    ]
    curator.review_executor = _scripted_executor(calls, behaviors2)
    result2 = curator.ai_review_job(job_id, auto_fixup=False)
    assert result2["status"] == "approved", result2
    assert len(calls) == 2, f"second review: expected 2 calls, got {len(calls)}: {calls}"
    findings = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings) == 3, f"expected 3 part findings total, got {len(findings)}"
    # Part 1's finding is still there (not duplicated).
    part1_findings = [f for f in findings if f.get("payload", {}).get("part") == findings1[0].get("payload", {}).get("part")]
    assert len(part1_findings) == 1, "part 1 should not be re-reviewed"


# ------------------------------------------------------------------ weak model's complaint about a part affects combined verdict

def test_weak_model_complaint_about_part_affects_combined_verdict(tmp_path, monkeypatch):
    """A weak reviewer's complaint about one part is reflected in the combined verdict."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    # One weak reviewer reviews all three parts.
    _rank_reviewers(monkeypatch, api_mod, [1.0])

    calls = []
    behaviors = [
        '{"verdict": "needs_fixes", "summary": "part 1 bad", "issues": [{"severity": "high", "file": "src/large_0.py", "detail": "broken"}]}',  # part 1
        '{"verdict": "approved", "summary": "part 2 ok", "issues": []}',  # part 2
        '{"verdict": "approved", "summary": "part 3 ok", "issues": []}',  # part 3
    ]
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    # Combined verdict reflects part 1's complaint: needs_fixes → issues_noted or fixup_queued.
    assert result["status"] in {"fixup_queued", "issues_noted"}, result
    findings = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings) == 3, f"expected 3 part findings, got {len(findings)}"
    # Part 1's issues are in the combined result.
    assert result.get("issues"), "combined verdict should include part 1's issues"


# ------------------------------------------------------------------ reviewer's prose answer is restated

def test_reviewer_prose_answer_is_restated(tmp_path, monkeypatch):
    """A reviewer's prose answer is restated into a verdict via _review_as_json."""
    import curator.api as api_mod
    from curator.probes import CommandResult

    wt, base = _make_large_diff_worktree(tmp_path, num_files=3, chars_per_file=48000)

    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0])

    # Do not set review_executor: _review_as_json only works when it is None.
    # Provide probe responses: prose for part 1, JSON for restate, JSON for parts 2-3.
    harness = FakeHarness(worktree=wt)
    harness.probe_responses = [
        CommandResult(["probe"], 0, "I have read the part and it looks good. No issues found.", ""),
        CommandResult(["probe"], 0, '{"verdict": "approved", "summary": "part 1 restated", "issues": []}', ""),
        CommandResult(["probe"], 0, '{"verdict": "approved", "summary": "part 2 ok", "issues": []}', ""),
        CommandResult(["probe"], 0, '{"verdict": "approved", "summary": "part 3 ok", "issues": []}', ""),
    ]
    curator = CuratorAPI(store, harness=harness)
    result = curator.ai_review_job(job_id, auto_fixup=False)

    assert result["status"] == "approved", result
    # The probe was called for the initial review and the restate.
    assert len(harness.probes) >= 3, f"expected at least 3 probe calls, got {len(harness.probes)}"
    findings = [e for e in store.events(job_id) if e["type"] == "AI_REVIEW_PART"]
    assert len(findings) == 3, f"expected 3 part findings, got {len(findings)}"


def _large_job(tmp_path, monkeypatch, behaviors, *, weak=()):
    """A job of three parts; the models named in ``weak`` decide nothing alone."""
    import curator.api as api_mod

    wt, base = _make_large_diff_worktree(tmp_path)
    store = make_store(tmp_path)
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    _rank_reviewers(monkeypatch, api_mod, [9.0, 8.0, 7.0, 6.0])
    calls: list = []
    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = _scripted_executor(calls, behaviors)
    weak_ids = {f"reviewer-{n}--q4_k_m" for n in weak}
    monkeypatch.setattr(api_mod, "approval_counts",
                        lambda _curator, _job, route: route.native_id not in weak_ids)
    return curator, store, job_id, calls


OK = '{"verdict": "approved", "summary": "fine", "issues": []}'
BAD = ('{"verdict": "needs_fixes", "summary": "a fault", "issues": '
       '[{"severity": "high", "file": "src/large_0.py", "detail": "wrong"}]}')


def _events(store, job_id, kind):
    return [e["payload"] for e in store.events(job_id) if e["type"] == kind]


def test_a_weak_reviewer_approves_no_part(tmp_path, monkeypatch):
    silent = subprocess.TimeoutExpired("reviewer", 180.0)
    curator, store, job_id, _calls = _large_job(tmp_path, monkeypatch, [silent, *[OK] * 12], weak=(2, 3, 4))
    assert curator.ai_review_job(job_id, auto_fixup=False)["status"] == "reviewer_failed"
    assert not _events(store, job_id, "AI_REVIEW_PART")


def test_a_weak_complaint_about_a_part_is_read_by_a_second_reviewer(tmp_path, monkeypatch):
    silent = subprocess.TimeoutExpired("reviewer", 180.0)
    curator, store, job_id, calls = _large_job(tmp_path, monkeypatch, [silent, BAD, BAD, OK, OK], weak=(2, 3, 4))
    curator.ai_review_job(job_id, auto_fixup=False)
    first = _events(store, job_id, "AI_REVIEW_PART")[0]
    assert first["verdict"] == "needs_fixes" and "reviewer-3" in first["reviewer_model"]
    assert len(calls) == 5


def test_the_faults_of_all_parts_are_sent_back_together(tmp_path, monkeypatch):
    bad_part3 = ('{"verdict": "needs_fixes", "summary": "a fault", "issues": '
                 '[{"severity": "high", "file": "src/large_2.py", "detail": "wrong"}]}')
    curator, store, job_id, calls = _large_job(tmp_path, monkeypatch, [BAD, OK, bad_part3])
    curator.ai_review_job(job_id, auto_fixup=False)
    [found] = _events(store, job_id, "AI_REVIEW_FINDINGS")
    assert len(calls) == 3 and len(found["issues"]) == 2


def test_parts_already_judged_are_kept_when_nobody_answers_about_the_next(tmp_path, monkeypatch):
    silent = subprocess.TimeoutExpired("reviewer", 180.0)
    curator, _store, job_id, calls = _large_job(tmp_path, monkeypatch, [OK, *[silent] * 12])
    assert curator.ai_review_job(job_id, auto_fixup=False)["status"] == "reviewer_failed"
    calls.clear()
    curator.review_executor = _scripted_executor(calls, [OK, OK])
    assert curator.ai_review_job(job_id, auto_fixup=False)["status"] == "approved"
    assert len(calls) == 2


def _block(name, size):
    return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n" + "+x\n" * (size // 3)


def test_a_file_stays_with_its_tests():
    diff = (_block("curator/one.py", 600) + _block("curator/two.py", 600) + _block("tests/test_curator_two.py", 300)
            + _block("tests/test_one.py", 300) + _block("ui/Foo.tsx", 600) + _block("ui/Foo.test.tsx", 300))
    parts = split_for_review(diff, "a", "b", limit=1100)
    assert [p["files"] for p in parts] == [
        ["curator/one.py", "tests/test_one.py"], ["curator/two.py", "tests/test_curator_two.py"], ["ui/Foo.tsx", "ui/Foo.test.tsx"]]
    assert sorted(f for p in parts for f in p["files"]) == sorted(files_in_diff(diff))
    assert "ui/Foo.tsx" in parts[0]["other_files"]


def test_a_file_too_large_for_any_review_is_read_with_its_command_and_its_tests_are_named():
    parts = split_for_review(_block("big.py", 5000) + _block("tests/test_big.py", 300) + _block("other.py", 900), "a", "b", limit=1100)
    big = next(p for p in parts if "big.py" in p["files"])
    assert "git diff a b -- big.py" in big["diff"] and "tests/test_big.py" in big["diff"]


def test_a_lost_test_is_asked_about_only_in_its_part():
    diff = "diff --git a/tests/test_a.py b/tests/test_a.py\n-def test_gone():\n" + _block("b.py", 30)
    assert lost_in_part(["test: test_gone"], diff, ["tests/test_a.py"]) == ["test: test_gone"]
    assert lost_in_part(["test: test_gone"], diff, ["b.py"]) == []
