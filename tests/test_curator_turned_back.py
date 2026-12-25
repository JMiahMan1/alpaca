"""Tests for turned-back review counting and diagnosis/needs_human escalation."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import curator.api as api_mod
from curator.api import CuratorAPI
from curator.turned_back import build_diagnosis_prompt, parse_diagnosis, turned_back_counts
from tests.curator_fakes import FakeHarness, git_head, init_worktree, route_row
from tests.test_curator_reviewer import make_store


def _insert_job(store, job_id, wt, base, *, state="awaiting_review", stamp=None):
    stamp = stamp or datetime.now(UTC).isoformat()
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

    base_time = datetime.now(UTC)
    job_ids = []
    for i in range(3):
        job_id = f"job_{i}"
        stamp = (base_time + timedelta(seconds=i)).isoformat()
        _insert_job(store, job_id, wt, base, stamp=stamp)
        job_ids.append(job_id)

    for i, job_id in enumerate(job_ids):
        review_time = (base_time + timedelta(seconds=10 + i)).isoformat()
        _insert_review(store, job_id, 1, "ai_issues_found", review_time)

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

    base_time = datetime.now(UTC)
    job_id1 = _insert_job(store, "job_1", wt, base, stamp=(base_time + timedelta(seconds=0)).isoformat())
    _insert_job(store, "job_2", wt, base, stamp=(base_time + timedelta(seconds=1)).isoformat())

    for i in range(2):
        _insert_review(store, job_id1, i + 1, "ai_issues_found", (base_time + timedelta(seconds=10 + i)).isoformat())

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


def test_only_the_same_folder_counts_and_a_new_direction_starts_again(tmp_path):
    store = make_store(tmp_path)
    one, two = init_worktree(tmp_path / "one"), init_worktree(tmp_path / "two")
    for job_id, folder in (("job_a", one), ("job_b", two)):
        _insert_job(store, job_id, folder, git_head(folder))
    start = datetime.now(UTC)

    def at(second):
        return (start + timedelta(seconds=second)).isoformat()

    for n in range(3):
        _insert_review(store, "job_a", n + 1, "ai_issues_found", at(n))
    assert turned_back_counts(store) == {one: 3}
    assert turned_back_counts(store, two) == {}
    _insert_review(store, "job_a", 4, "sent_back", at(4))
    assert turned_back_counts(store) == {}
    _insert_review(store, "job_a", 5, "rejected", at(5))
    assert turned_back_counts(store, one) == {one: 1}


REVIEW = json.dumps({"verdict": "needs_fixes", "summary": "issue",
                     "issues": [{"severity": "high", "file": "a.py", "detail": "fix it"}]})
DIAGNOSIS = json.dumps({"came_back": [{"finding": "memory leak", "why": "closed in one place only"}],
                        "next_work": ["close it in a.py"], "summary": "One cause."})


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A job, two reviewers, and a switch for what each says when asked for the cause."""

    class Work:
        def review(self, times=1, **options):
            for _ in range(times):
                self.result = self.curator.ai_review_job("job_x", on_queue_fixup=self.queue, **options)
            return self.result

        def queue(self, job, brief_path, fixup_round, model=None):
            self.queued.append((Path(brief_path).read_text(encoding="utf-8"), fixup_round, model))
            self.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id='job_x'")

    w = Work()
    w.said, w.asked, w.queued = {"strong-model": DIAGNOSIS, "other-model": DIAGNOSIS}, [], []
    w.store, w.folder = make_store(tmp_path), init_worktree(tmp_path / "wt")
    _insert_job(w.store, "job_x", w.folder, git_head(w.folder))
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda *_a, **_k: [
        route_row("other-model", family="small", free=True, privacy_class="hosted"),
        route_row("strong-model", family="qwen3-30b", free=True, privacy_class="hosted"),
    ])
    monkeypatch.setattr("curator.turned_back.is_strong_reviewer", lambda route: route["native_id"] == "strong-model")

    def answer(route, _cwd, path):
        if "diagnosis-question" not in str(path):
            return REVIEW
        w.asked.append(route["native_id"])
        said = w.said[route["native_id"]]
        if isinstance(said, Exception):
            raise said
        return said

    w.curator = CuratorAPI(w.store, harness=FakeHarness(worktree=w.folder))
    w.curator.review_executor = answer
    return w


def test_the_third_time_gets_the_cause_and_a_small_next_step(work):
    result = work.review(3)
    assert result["diagnosis"] is True
    assert [entry[2] for entry in work.queued] == [None, None, "strong-model"], "the model that found the cause does the work"
    brief = work.queued[-1][0]
    assert "closed in one place only" in brief
    assert "1. close it in a.py" in brief
    assert "Do ONLY the next step above" in brief and "Fix ONLY the issues" not in brief


def test_the_next_model_is_asked_when_one_cannot_say(work):
    work.said["strong-model"] = RuntimeError("throttled")
    assert work.review(3)["diagnosis"] is True
    assert work.asked == ["strong-model", "other-model"]
    assert work.queued[-1][2] == "other-model"


def test_without_a_diagnosis_the_usual_way_goes_on(work):
    work.said = {"strong-model": REVIEW, "other-model": "I do not know."}
    result = work.review(3, max_fixup_rounds=5)
    assert result["status"] == "fixup_queued" and "diagnosis" not in result
    assert "fix it" in work.queued[-1][0]


def test_the_cause_is_looked_for_again_when_nobody_could_say_the_first_time(work):
    work.said = {"strong-model": RuntimeError("throttled"), "other-model": RuntimeError("throttled")}
    assert "diagnosis" not in work.review(3, max_fixup_rounds=5)
    work.said = {"strong-model": DIAGNOSIS, "other-model": DIAGNOSIS}
    assert work.review(max_fixup_rounds=5)["diagnosis"] is True


def test_after_a_new_approach_two_more_fixups_then_a_person(work):
    work.review(5)
    assert [entry[1] for entry in work.queued] == [1, 2, 1, 1, 2]
    result = work.review()
    assert result["status"] == "needs_human"
    assert len(work.queued) == 5
    assert work.store.fetchone("SELECT state FROM jobs WHERE id='job_x'")["state"] == "needs_human"
    stop = [e for e in work.store.events("job_x") if e["type"] == "JOB_NEEDS_HUMAN"][-1]["payload"]
    assert "sent back too often" in stop["reason"]


def test_a_review_without_fixups_changes_nothing(work):
    for _ in range(7):
        assert work.review(auto_fixup=False)["status"] == "issues_noted"
    assert work.queued == [] and work.asked == []


def test_the_question_asks_for_the_cause_and_not_for_another_review():
    found = [{"summary": f"round {n}", "issues": [{"severity": "high", "file": "a.py", "detail": "leak"}]} for n in range(9)]
    prompt = build_diagnosis_prompt("Build it.", "abc", "def", found)
    assert "git diff abc..def" in prompt and "next_work" in prompt and '"verdict"' not in prompt
    assert "round 8" in prompt and "round 2" not in prompt


@pytest.mark.parametrize("raw,points", [
    (DIAGNOSIS, ["close it in a.py"]),
    (f"I looked at {{a.py}}.\n```json\n{DIAGNOSIS}\n```\nDone.", ["close it in a.py"]),
    ('{"next_work": ["1", "2", "3", "4"]}', ["1", "2", "3"]),
    ('{"next_work": []}', None),
    (REVIEW, None),
    ("", None),
])
def test_reading_the_answer(raw, points):
    found = parse_diagnosis(raw)
    assert (found["next_work"] if found else None) == points


def test_a_restart_while_the_cause_is_looked_for_loses_nothing(work, monkeypatch):
    """The curator restarted between the findings and the next step: the job then waited for ever."""
    from curator import self_recovery

    class Restart(BaseException):
        pass

    def stopped(*_args, **_kwargs):
        raise Restart

    work.review(2)
    with monkeypatch.context() as gone, pytest.raises(Restart):
        gone.setattr(CuratorAPI, "_change_the_approach", stopped)
        work.review()
    assert self_recovery.unanswered_findings(work.store, "job_x") is not None
    reviews = work.store.fetchone("SELECT COUNT(*) AS n FROM reviews")["n"]
    assert work.review()["diagnosis"] is True
    assert work.store.fetchone("SELECT COUNT(*) AS n FROM reviews")["n"] == reviews, "the review itself is not done twice"
    assert self_recovery.unanswered_findings(work.store, "job_x") is None


def test_reviews_side_by_side_ask_different_providers(work, monkeypatch):
    """Of reviewers that count alike the free provider goes first; one that counts more is still asked first."""
    monkeypatch.setattr(api_mod, "approval_counts", lambda _api, _job, route: route["native_id"] != "weak")
    routes = [{"native_id": "best", "provider": "one"}, {"native_id": "next", "provider": "two"},
              {"native_id": "weak", "provider": "three"}]

    def first_for(job_id):
        return work.curator._next_reviewer({"id": job_id}, list(routes))["native_id"]

    assert first_for("job_1") == "best"
    assert first_for("job_2") == "next"
    assert first_for("job_3") == "best", "every provider that counts is in use: the ranking decides"
    work.review()
    assert "job_x" not in work.curator._reviewing, "a finished review holds no provider"


@pytest.mark.parametrize("said", [REVIEW, json.dumps({"verdict": "approved", "summary": "fine", "issues": []}), "no verdict"])
def test_a_person_who_sends_the_job_back_meanwhile_is_not_overruled(work, said):
    asked = []

    def answer(route, _cwd, _path):
        asked.append(route["native_id"])
        work.store.execute("UPDATE jobs SET state='running' WHERE id='job_x'")
        return said

    work.curator.review_executor = answer
    assert work.review()["status"] == "skipped_moved_on"
    assert len(asked) == 1 and work.queued == []
    assert work.store.fetchone("SELECT state FROM jobs WHERE id='job_x'")["state"] == "running"
    assert work.store.fetchall("SELECT * FROM reviews WHERE job_id='job_x'") == []


def small(severity="low"):
    return json.dumps({"verdict": "needs_fixes", "summary": "tidy", "issues": [{"severity": severity, "file": "a.py", "detail": "unused"}]})


def test_small_remarks_after_serious_ones_are_one_more_turn_and_no_reason_to_stop(work):
    work.said = {"strong-model": RuntimeError("throttled"), "other-model": RuntimeError("throttled")}
    work.review(5, max_fixup_rounds=9)
    work.curator.review_executor = lambda *_a: small()
    assert work.review(max_fixup_rounds=2)["status"] == "fixup_queued"
    assert "unused" in work.queued[-1][0]
    assert work.review()["status"] == "approved", "its author had a turn at them"
    decisions = [row["decision"] for row in work.store.fetchall("SELECT decision FROM reviews WHERE job_id='job_x' ORDER BY round")]
    assert decisions[-2:] == ["ai_issues_found", "ai_reviewed_committed"], "what is left stays on the record"


def test_a_serious_fault_is_never_waved_through_as_small(work):
    work.curator.review_executor = lambda *_a: small()
    assert work.review()["status"] == "fixup_queued"
    work.curator.review_executor = lambda *_a: small("medium")
    assert work.review()["status"] == "fixup_queued"
    work.curator.review_executor = lambda *_a: small("")
    assert work.review()["status"] != "approved"


@pytest.mark.parametrize(("second", "status", "asked_n"), [
    (json.dumps({"verdict": "approved", "summary": "fine", "issues": []}), "approved", 2),
    (REVIEW, "fixup_queued", 2),
    (RuntimeError("throttled"), "fixup_queued", 2),
])
def test_a_weak_reviewers_complaint_needs_a_second_reviewer(work, monkeypatch, second, status, asked_n):
    """2026-12-25: a small model sent a finished job back for two missing imports that were there."""
    monkeypatch.setattr(api_mod, "approval_counts", lambda _api, _job, route: route["native_id"] == "strong-model")
    monkeypatch.setattr(CuratorAPI, "_next_reviewer", lambda _self, _job, routes: routes.pop(
        next((i for i, r in enumerate(routes) if r["native_id"] != "strong-model"), 0)))
    asked = []

    def answer(route, _cwd, _path):
        asked.append(route["native_id"])
        if route["native_id"] != "strong-model":
            return REVIEW
        if isinstance(second, Exception):
            raise second
        return second

    work.curator.review_executor = answer
    assert work.review()["status"] == status
    assert len(asked) == asked_n and asked[-1] == "strong-model"
    kinds = [event["type"] for event in work.store.events("job_x")]
    assert kinds.count("AI_REVIEW_WEAK") == 1
    assert kinds.count("AI_REVIEW_FINDINGS") == (status != "approved")
