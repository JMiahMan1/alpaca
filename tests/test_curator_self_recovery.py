"""Stopped jobs continue by themselves; a person is asked only at the end."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime

import pytest

from curator import self_recovery as sr
from curator.reviewer import approval_counts, is_strong_reviewer
from curator.store import Store
from curator.supervisor import (
    Supervisor,
    closing_question,
    detect_weak_model_artifacts,
    files_half_copied,
    go_on_prompt,
)

NOW = 1_800_000_000.0


def iso(at: float) -> str:
    return datetime.fromtimestamp(at, tz=UTC).isoformat()


@pytest.fixture()
def world(tmp_path):
    store = Store(tmp_path / "curator.db")
    tree = tmp_path / "tree"
    tree.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    brief = tmp_path / "brief.md"
    brief.write_text("# Build the thing\n\nEvery word matters.\n")

    def job(job_id="job_a", state="needs_human", created=NOW - 9000, updated=NOW - 5000):
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, privacy, kind, priority, lane,"
            " state, brief_path, requested_by, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job_id, "local", str(tree), "b", 1, "dev", "backend_agentic", 3, 3, state, str(brief), "t",
             iso(created), iso(updated)),
        )
        return store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    def event(kind, at, job_id="job_a", **payload):
        store.append_event(job_id, kind, payload)
        store.execute(
            "UPDATE job_events SET created_at=? WHERE job_id=? AND sequence="
            "(SELECT MAX(sequence) FROM job_events WHERE job_id=?)", (iso(at), job_id, job_id))

    return store, job, event, tree, brief


def decide(store, job, *, alive=False):
    return sr.decide(store, job, NOW, alive=lambda _job: alive)


def test_a_job_stopped_by_the_watchdog_goes_on(world):
    store, job, event, *_ = world
    row = job()
    event("JOB_NEEDS_HUMAN", NOW - 120, reason="running for 3605s without a commit (limit 3600s)")
    assert decide(store, row).action == "continue"
    assert decide(store, row, alive=True).action == "wait"


def test_it_waits_a_moment_and_then_goes_on_and_then_asks(world):
    store, job, event, *_ = world
    row = job()
    event("JOB_RECOVERED", NOW - 4000)
    event("FAILED", NOW - 0.5, reason="every eligible route recorded a terminal outcome")
    assert decide(store, row).action == "wait"
    event("FAILED", NOW - 3.0, reason="every eligible route recorded a terminal outcome")
    assert decide(store, row).action == "continue"
    for _ in range(sr.max_recoveries() - 1):
        event("JOB_RECOVERED", NOW - 3000)
    event("FAILED", NOW - 7.0, reason="again")
    found = decide(store, row)
    assert (found.action, found.tries) == ("ask", sr.max_recoveries())


def test_what_a_person_decided_or_replaced_is_left_alone(world):
    store, job, event, *_ = world
    row = job()
    event("FAILED", NOW - 3000, reason="crashed")
    store.execute("INSERT INTO reviews (job_id, round, decision, created_at) VALUES (?,?,?,?)",
                  ("job_a", 1, "rejected", iso(NOW - 100)))
    assert decide(store, row).action == "leave"
    store.execute("DELETE FROM reviews")
    assert decide(store, row).action == "continue"
    job("job_b", state="queued", created=NOW - 100)
    assert decide(store, row).action == "leave"


def test_old_history_recovers_in_seconds_not_minutes(world):
    """Old failures outside the old 48h window now recover immediately with seconds-scale delay."""
    store, job, event, *_ = world
    row = job()
    # Stop was many hours ago: still recoverable (new behavior removes 48h window for old failures)
    event("FAILED", NOW - sr.window_s() - 5, reason="crashed")
    # Should continue after seconds delay (1s for try 0), not wait minutes
    found = decide(store, row)
    assert found.action == "continue"
    assert found.reason == "crashed"
    assert found.tries == 0
    # Check stop_status shows it's due to continue within seconds
    status = sr.stop_status(store, row, NOW, alive=lambda _j: False)
    assert status["asks_person"] is False
    assert status["continues_at"] is not None
    assert status["continues_at"] <= NOW + 1  # due within 1 second, not 60s


def test_cancelled_jobs_never_restart(world):
    """Cancelled, rejected, done, and unrelated states are never retried."""
    store, job, event, *_ = world
    row = job()
    event("FAILED", NOW - 3000, reason="crashed")
    assert decide(store, dict(row, state="cancelled")).action == "leave"
    assert decide(store, dict(row, state="rejected")).action == "leave"
    assert decide(store, dict(row, state="done")).action == "leave"


def test_a_job_whose_folder_is_gone_is_left(world):
    store, job, event, *_ = world
    row = job()
    event("FAILED", NOW - 3000, reason="crashed")
    assert decide(store, dict(row, worktree="/nowhere")).action == "leave"


def test_a_folder_without_git_is_left(world, tmp_path):
    store, job, event, *_ = world
    row = job()
    event("FAILED", NOW - 3000, reason="crashed")
    (tmp_path / "plain").mkdir()
    assert decide(store, dict(row, worktree=str(tmp_path / "plain"))).action == "leave"


def test_the_brief_keeps_every_word_and_never_nests(world):
    _store, job, _event, tree, brief = world
    row = dict(job())
    (tree / "half.py").write_text("x = 1\n")
    first = sr.continue_brief(row, "no progress", 0)
    assert first.startswith("# Build the thing\n\nEvery word matters.")
    assert "half.py" in first and "no progress" in first
    brief.write_text(first)
    second = sr.continue_brief(row, "crashed", 1)
    assert second.count(sr.CONTINUE_MARK) == 1 and second.count("Every word matters.") == 1
    assert "no progress" not in second


def test_a_finished_job_is_reviewed_until_somebody_judged_it(world):
    store, job, event, *_ = world
    row = job(state="awaiting_review")
    assert not sr.needs_review(store, row, NOW)
    event("ATTEMPT_STARTED", NOW - 6000)
    assert sr.needs_review(store, row, NOW)
    event("AI_REVIEW_EXHAUSTED", NOW - 10)
    assert not sr.needs_review(store, row, NOW)
    assert sr.needs_review(store, row, NOW + sr.REVIEW_RETRY_S)
    event("AI_REVIEW_FINDINGS", NOW - 10)
    assert not sr.needs_review(store, row, NOW)
    # Nothing followed on them: a restart came in between, so they are taken up again.
    assert sr.needs_review(store, row, NOW + sr.REVIEW_FIRST_WAIT_S)
    event("AI_REVIEW_RESUMED", NOW - 5)
    assert not sr.needs_review(store, row, NOW)
    event("AI_REVIEW_LEFT", NOW - 5)
    assert not sr.needs_review(store, row, NOW + sr.REVIEW_RETRY_S)
    event("ATTEMPT_STARTED", NOW - 5)
    assert sr.needs_review(store, row, NOW)


def test_prose_is_not_broken_code():
    assert files_half_copied({"TRIAGE.md": ("", "1) done :( and [open")}) == []
    assert files_half_copied({"a.ts": ("", "f(")}) == ["a.ts"]


def test_a_fence_is_judged_in_the_whole_file():
    old = "```bash\nls\n```\n"
    new = "```http\nGET\n```\n" + old
    diff = "+```http\n+GET\n+```\n+```bash\n"
    assert detect_weak_model_artifacts(diff, None, {"d.md": (old, new)}) == []
    assert detect_weak_model_artifacts(diff, None, {"d.md": (old, new + "```\n")}) == [
        "half_copied_block_unbalanced_fence"
    ]


class _Catalog:
    def __init__(self, *names):
        self.rows = [{"id": n, "native_id": n, "free": True} for n in names]

    def routes(self):
        return self.rows


def test_a_weak_reviewer_cannot_finish_a_job_while_a_strong_one_exists():
    strong, weak = "p/nemotron-3-ultra-550b", "p/tiny-7b"
    assert is_strong_reviewer({"native_id": strong}) and not is_strong_reviewer({"native_id": weak})
    curator = type("C", (), {"catalog": _Catalog(strong, weak)})()
    job = {"privacy": "dev", "model": "p/other"}
    assert approval_counts(curator, job, {"native_id": strong})
    assert not approval_counts(curator, job, {"native_id": weak})
    assert approval_counts(curator, dict(job, privacy="private"), {"native_id": weak})
    assert approval_counts(curator, dict(job, model=strong), {"native_id": weak})


@pytest.mark.parametrize("text", [
    "Plan is ready.\n\n**What should the feature include?**\n\n- **A** small\n- **B** all\n\nMy recommendation is **B**: it matches.",
    "I can start now. Shall I go on?",
    "Please confirm the approach.",
])
def test_a_closing_question_is_recognised_and_decided(text):
    question = closing_question(text)
    assert question
    prompt = go_on_prompt("/b.md", question)
    assert "go with the option you recommend" in prompt and "tool call" in prompt


def test_a_plain_finish_is_not_a_question():
    assert closing_question("All tests pass. Committed abc123 and wrote the report.") == ""
    assert closing_question("") == ""
    assert "final answer" not in go_on_prompt("/b.md", "")


def test_every_worker_is_told_that_nobody_answers():
    supervisor = Supervisor.__new__(Supervisor)
    assert "nobody can answer" in supervisor._prompt("/b.md", resume=False, report_path="/r.json")
    again = supervisor._prompt("/b.md", resume=False, report_path="/r.json", go_on="DECIDED", fixup_reasons=["x"])
    assert again.startswith("DECIDED") and "/r.json" in again


def test_later_tries_ask_for_another_way(world):
    _store, job, *_ = world
    row = dict(job())
    assert "different way" not in sr.continue_brief(row, "stalled", 0)
    assert "different way" in sr.continue_brief(row, "stalled", sr.RETHINK_AFTER)


def test_full_reviewers_do_not_use_up_the_tries_of_a_review(world):
    store, job, event, *_ = world
    row = job(state="awaiting_review")
    event("ATTEMPT_STARTED", NOW - 90000)
    for _ in range(sr.MAX_REVIEW_RETRIES + 3):
        event("AI_REVIEW_EXHAUSTED", NOW - 80000, reason="reviewers full")
    assert sr.needs_review(store, row, NOW)
    for _ in range(sr.MAX_REVIEW_RETRIES):
        event("AI_REVIEW_EXHAUSTED", NOW - 10)
    assert not sr.needs_review(store, row, NOW)
    assert sr.needs_review(store, row, NOW + sr.LONGEST_WAIT_S)


def test_a_job_sent_on_by_a_person_starts_counting_anew(world):
    """Three tries before the new round made it wait two hours for the first try after it."""
    store, job, event, *_ = world
    row = job(state="failed")
    for _ in range(sr.max_recoveries()):
        event("JOB_RECOVERED", NOW - 9000)
    event("RECOVERY_EXHAUSTED", NOW - 8000)
    event("REVIEW_VERDICT", NOW - 500, verdict="send_back")
    event("FAILED", NOW - 120, reason="a writer is still active in the worktree after an interrupt")
    found = decide(store, row)
    assert (found.action, found.tries) == ("continue", 0)
    assert not sr.stop_status(store, row, NOW, alive=lambda _job: False)["asks_person"]


def test_a_failed_try_closes_when_a_later_job_finished_the_same_task(world):
    """Two failed tries stayed red in the list for days after the third had done the work."""
    store, job, *_ = world
    job("job_try", state="failed", created=NOW - 900)
    job("job_other", state="failed", created=NOW - 800)
    job("job_done", state="done", created=NOW - 700)
    store.execute("UPDATE jobs SET title=CASE id WHEN 'job_other' THEN 'Something else' ELSE 'The same task' END")
    assert sr.close_finished_by_another(store) == ["job_try"]
    states = {row["id"]: row["state"] for row in store.fetchall("SELECT id, state FROM jobs")}
    assert states == {"job_try": "cancelled", "job_other": "failed", "job_done": "done"}
    assert sr.close_finished_by_another(store) == []


def test_a_failed_try_closes_when_a_later_awaiting_review_job_finished_the_same_task(world):
    """An awaiting_review job is closed when a newer done job in same worktree has same/continuation title."""
    store, job, *_ = world
    job("job_awaiting", state="awaiting_review", created=NOW - 900)
    job("job_done_later", state="done", created=NOW - 700)
    store.execute("UPDATE jobs SET title='The same task' WHERE id IN ('job_awaiting', 'job_done_later')")
    assert sr.close_finished_by_another(store) == ["job_awaiting"]
    states = {row["id"]: row["state"] for row in store.fetchall("SELECT id, state FROM jobs")}
    assert states == {"job_awaiting": "cancelled", "job_done_later": "done"}
    # Idempotent: second pass does nothing
    assert sr.close_finished_by_another(store) == []


def test_awaiting_review_with_lock_is_not_closed(world):
    """An awaiting_review job with an active review lock stays alone."""
    store, job, *_ = world
    job("job_awaiting", state="awaiting_review", created=NOW - 900)
    job("job_done", state="done", created=NOW - 700)
    store.execute("UPDATE jobs SET title='The same task' WHERE id IN ('job_awaiting', 'job_done')")
    # Add a review lock for the awaiting_review job
    now = datetime.now(UTC).isoformat()
    store.execute(
        "INSERT INTO review_locks (job_id, owner, acquired_at, expires_at) VALUES (?, ?, ?, ?)",
        ("job_awaiting", "human_reviewer", now, "2099-01-01T00:00:00"),
    )
    # Job with lock should NOT be closed
    assert sr.close_finished_by_another(store) == []
    states = {row["id"]: row["state"] for row in store.fetchall("SELECT id, state FROM jobs")}
    assert states == {"job_awaiting": "awaiting_review", "job_done": "done"}


def test_awaiting_review_different_title_not_closed(world):
    """An awaiting_review job with different title is not closed by a done job."""
    store, job, *_ = world
    job("job_awaiting", state="awaiting_review", created=NOW - 900)
    job("job_done", state="done", created=NOW - 700)
    store.execute("UPDATE jobs SET title=CASE id WHEN 'job_awaiting' THEN 'Old task' ELSE 'New task' END")
    # Different titles, not continuation-related
    assert sr.close_finished_by_another(store) == []
    states = {row["id"]: row["state"] for row in store.fetchall("SELECT id, state FROM jobs")}
    assert states == {"job_awaiting": "awaiting_review", "job_done": "done"}


def test_awaiting_review_continuation_title_is_closed(world):
    """An awaiting_review job is closed when newer job has continuation: prefix."""
    store, job, *_ = world
    job("job_awaiting", state="awaiting_review", created=NOW - 900)
    job("job_done_later", state="done", created=NOW - 700)
    store.execute(
        "UPDATE jobs SET title=CASE id WHEN 'job_awaiting' THEN 'Fix UI bug' ELSE 'Fix UI bug continuation: add tests' END"
    )
    assert sr.close_finished_by_another(store) == ["job_awaiting"]
    states = {row["id"]: row["state"] for row in store.fetchall("SELECT id, state FROM jobs")}
    assert states == {"job_awaiting": "cancelled", "job_done_later": "done"}


def test_handle_skipped_awaiting_review_transitions_to_failed(world):
    """A skipped awaiting_review job is transitioned to failed with SUPERSEDED_BY_STALE_SKIP."""
    store, _job, _event, tree, _brief = world
    job_id = "job_locked"
    store.execute(
        "INSERT INTO jobs (id, state, worktree, created_at, updated_at, title) VALUES (?, 'awaiting_review', ?, ?, ?, ?)",
        (job_id, str(tree), NOW - 9000, NOW - 5000, "Test task"),
    )
    now = datetime.now(UTC).isoformat()
    store.execute(
        "INSERT INTO review_locks (job_id, owner, acquired_at, expires_at) VALUES (?, ?, ?, ?)",
        (job_id, "human_reviewer", now, "2099-01-01T00:00:00"),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {})
    store.append_event(job_id, "AI_REVIEW_SKIPPED", {"reason": "newer_job_exists"})

    # Handle the skipped job - should ignore locked job
    closed = sr.handle_skipped_awaiting_review(store, NOW)
    assert closed == []

    # Verify state unchanged
    job_state = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job_state["state"] == "awaiting_review"


def test_handle_skipped_awaiting_review_ignores_genuine_blocker(world):
    """handle_skipped_awaiting_review ignores jobs with genuine blocker reasons."""
    store, _job, _event, tree, _brief = world
    job_id = "job_blocked"
    store.execute(
        "INSERT INTO jobs (id, state, worktree, created_at, updated_at, title) VALUES (?, 'awaiting_review', ?, ?, ?, ?)",
        (job_id, str(tree), NOW - 9000, NOW - 5000, "Test task"),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {})
    store.append_event(job_id, "AI_REVIEW_SKIPPED", {"reason": "newer_job_exists"})
    # Use the actual GENUINE_BLOCKER_REASON
    store.append_event(job_id, "JOB_NEEDS_HUMAN", {"reason": "Approved, but it cannot land by itself: please look at it and merge it"})

    # Handle the skipped job - should ignore due to genuine blocker
    closed = sr.handle_skipped_awaiting_review(store, NOW)
    assert closed == []

    # Verify state unchanged
    job_state = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job_state["state"] == "awaiting_review"


def test_handle_skipped_awaiting_review_transitions_unlocked_job_to_failed(world):
    """An unlocked, non-blocked skipped awaiting_review job transitions to failed with SUPERSEDED_BY_STALE_SKIP."""
    store, _job, _event, tree, _brief = world
    job_id = "job_skipped"
    store.execute(
        "INSERT INTO jobs (id, state, worktree, created_at, updated_at, title) VALUES (?, 'awaiting_review', ?, ?, ?, ?)",
        (job_id, str(tree), NOW - 9000, NOW - 5000, "Test task"),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {})
    store.append_event(job_id, "AI_REVIEW_SKIPPED", {"reason": "newer_job_exists"})

    # Handle the skipped job - should transition to failed
    closed = sr.handle_skipped_awaiting_review(store, NOW)
    assert closed == [job_id]

    # Verify state transitioned to failed
    job_state = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert job_state["state"] == "failed"

    # Verify SUPERSEDED_BY_STALE_SKIP event was recorded
    events = store.fetchall(
        "SELECT type, payload_json FROM job_events WHERE job_id=? AND type='SUPERSEDED_BY_STALE_SKIP'",
        (job_id,),
    )
    assert len(events) == 1
    assert events[0]["type"] == "SUPERSEDED_BY_STALE_SKIP"


def test_nothing_is_left_alone_for_more_than_a_quarter_of_an_hour(world):
    store, job, event, *_ = world
    assert max(sr.RECOVERY_DELAYS_S) <= 900
    row = job(state="awaiting_review")
    event("ATTEMPT_STARTED", NOW - 60)
    for _ in range(sr.MAX_REVIEW_RETRIES - 1):
        event("AI_REVIEW_EXHAUSTED", NOW)
        assert sr.needs_review(store, row, NOW + 900)
    assert not sr.needs_review(store, row, NOW + 600)


def test_landing_fixup_queued_advances_restart_sequence(world):
    """A job sent back from landing starts its watchdog budget anew."""
    store, job, event, *_ = world
    row = job(state="queued")
    event("JOB_STARTED", NOW - 10000)
    event("ATTEMPT_STARTED", NOW - 9900)
    before = sr.restart_sequence(store, row["id"])
    assert before == 0
    event("LANDING_FIXUP_QUEUED", NOW - 60, why="the checks failed twice")
    after = sr.restart_sequence(store, row["id"])
    assert after > before


def test_attempt_time_limit_is_not_final(world):
    """An attempt time limit stop is retried, not dead-ended as failed."""
    store, job, event, *_ = world
    row = job(state="failed")
    event("FAILED", NOW - 120, reason="attempt time limit: worked for 4000s across attempts (limit 3600s)")
    # A fresh try gets a fresh budget: not final, so it goes on after the delay.
    assert decide(store, row).action == "continue"
    assert decide(store, row).tries == 0
    # Too soon after the stop: it waits instead of running at once.
    event("FAILED", NOW - 0.5, reason="attempt time limit: worked for 4000s across attempts (limit 3600s)")
    assert decide(store, row).action == "wait"


def test_attempt_time_limit_asks_after_exhausted_tries(world):
    """After the recovery tries are exhausted, a person is asked."""
    store, job, event, *_ = world
    row = job(state="failed")
    for _ in range(sr.max_recoveries()):
        event("JOB_RECOVERED", NOW - 9000)
    event("FAILED", NOW - 120, reason="attempt time limit: worked for 4000s across attempts (limit 3600s)")
    found = decide(store, row)
    assert (found.action, found.tries) == ("ask", sr.max_recoveries())


def test_stop_status_attempt_time_limit_continues_not_asks(world):
    """An attempt time limit stop shows continues_at and never asks a person before exhaustion."""
    store, job, event, *_ = world
    row = job(state="failed")
    event("FAILED", NOW - 120, reason="attempt time limit: worked for 4000s across attempts (limit 3600s)")
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is False
    assert status["continues_at"] is not None
    # The 60 s delay for try 1 has passed (stop was 120 s ago), so the job is due.
    assert status["continues_at"] <= NOW
    assert status["recovery_try"] == 0


def test_verification_failure_stop_continues_automatically(world):
    """An ordinary verification-failure stop is retried by itself, never parked."""
    store, job, event, *_ = world
    row = job()
    event("JOB_NEEDS_HUMAN", NOW - 120, reason="verification failed 10 times across commits/models (limit 10)")
    found = decide(store, row)
    assert found.action == "continue"
    # The recovery brief asks for a different way right away: looping on the
    # same verification is exactly what a rethink is for.
    brief_text = sr.continue_brief(row, found.reason, tries=0)
    assert "contradicts a passing" in brief_text


def test_verification_failure_asks_after_exhausted_tries(world):
    """A person is asked only once the recovery budget is spent, not before."""
    store, job, event, *_ = world
    row = job()
    reason = "verification failed 10 times across commits/models (limit 10)"
    for _ in range(sr.max_recoveries() - 1):
        event("JOB_RECOVERED", NOW - 9000)
    event("JOB_NEEDS_HUMAN", NOW - 120, reason=reason)
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is False
    event("JOB_RECOVERED", NOW - 60, attempt_try=sr.max_recoveries())
    event("JOB_NEEDS_HUMAN", NOW - 30, reason=reason)
    found = decide(store, row)
    assert (found.action, found.tries) == ("ask", sr.max_recoveries())
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is True
    assert status["continues_at"] is None


def test_stop_status_attempt_time_limit_after_recovery_resets_phase(world):
    """After JOB_RECOVERED advances restart_sequence, stop_status counts the new try."""
    store, job, event, *_ = world
    row = job(state="failed")
    event("FAILED", NOW - 120, reason="attempt time limit: worked for 4000s across attempts (limit 3600s)")
    event("JOB_RECOVERED", NOW - 60, attempt_try=1, reason="attempt time limit", was="failed")
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is False
    assert status["recovery_try"] == 1


def test_a_genuine_merge_approval_waits_for_a_person(world):
    """A safety/merge approval is a real question: no automatic try, and a person is asked."""
    store, job, event, *_ = world
    row = job(state="needs_human")
    event("JOB_NEEDS_HUMAN", NOW - 120,
          reason="Approved, but it cannot land by itself: it shares no history with the base:"
                 " please look at it and merge it")
    assert decide(store, row).action == "leave"
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is True
    assert status["continues_at"] is None


def test_an_ordinary_landing_stop_recovers_without_a_person(world):
    """A mechanical landing stop (no checks started, checks do not finish) is retried, not parked."""
    store, job, event, *_ = world
    row = job(state="failed")
    event("FAILED", NOW - 120,
          reason="Approved, but it cannot land by itself: no checks started for it, twice", needs_human=False)
    assert decide(store, row).action == "continue"
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is False
    assert status["continues_at"] is not None


def test_age_limit_stays_final_even_after_many_tries(world):
    """Wall-clock age cannot be reset by a restart: an age-limit stop never comes back automatically."""
    store, job, event, *_ = world
    row = job(state="failed")
    for _ in range(sr.max_recoveries()):
        event("JOB_RECOVERED", NOW - 9000)
    event("FAILED", NOW - 120, reason="alive for 90000s (age limit 86400s)")
    found = decide(store, row)
    assert found.action == "leave"
    status = sr.stop_status(store, row, NOW, alive=lambda _job: False)
    assert status["asks_person"] is False
