"""A model that waits for its provider's limit is not silent, and a stuck reviewer is not waited for."""

from __future__ import annotations

import pytest

from curator.probes import classify_output
from curator.reviewer import (
    DEFAULT_REVIEWER_TIMEOUT_S,
    REVIEWER_MIN_TIMEOUT_S,
    failing_reviewers,
    reviewer_timeout,
)
from curator.router import MAX_COOLDOWN_S, cooldown_seconds
from curator.supervisor import provider_wait
from tests.test_curator_supervisor import (
    MODEL,
    Clock,
    create_job,
    event_types,
    finishing_worker,
    job_dir,
    local_route_row,
    make_supervisor,
    scripted_launcher,
    stalling_worker,
    write_brief,
)
from tests.test_curator_supervisor import (
    harness as harness,
)
from tests.test_curator_supervisor import (
    store as store,
)
from tests.test_curator_supervisor import (
    worktree as worktree,
)

DAY = ("Rate limit exceeded for model some-model (limit: 20 requests per day on Free Tier)."
       " Please retry in 8h21m or upgrade your tier at https://example.com/rate-limit.")


def waiting(text: str, at: float) -> dict:
    return {"id": "msg_1", "retry": {"attempt": 2, "at": at * 1000, "error": {"type": "provider.rate-limit", "message": text}}}


def test_a_daily_limit_with_an_upgrade_offer_is_a_limit_not_a_paid_model():
    outcome = classify_output(DAY, 1)
    assert outcome.state == "rate_limited"
    assert cooldown_seconds("rate_limited", DAY) == MAX_COOLDOWN_S
    assert classify_output("This model requires a paid plan", 1).state == "paid_only"
    assert classify_output("Rate limit: purchase credits, retry in 2h", 1).state != "rate_limited"


def test_a_model_the_provider_retired_is_not_asked_every_two_minutes():
    text = "This model models/old is no longer available to new users."
    assert classify_output(text, 1).state == "unavailable"
    assert cooldown_seconds("unavailable", text) == MAX_COOLDOWN_S


def test_only_a_long_wait_for_a_limit_counts():
    now = 1_800_000_000.0
    assert provider_wait(waiting(DAY, now + 5), now) == DAY
    minute = "Rate limit exceeded (5 requests per minute). Please retry in 20s"
    assert provider_wait(waiting(minute, now + 20), now) == ""
    assert provider_wait(waiting(minute, now + 900), now) == minute
    assert provider_wait(waiting("hello there", now + 900), now) == ""
    for message in (None, {}, {"retry": None}, {"retry": {}}, {"retry": {"at": "x", "error": "429 too many requests"}}):
        assert provider_wait(message, now) == ""


def test_the_supervisor_leaves_a_model_that_waits_for_its_daily_limit(store, worktree, harness, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock()
    behaviors: list = []
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, clock)
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    behaviors.append(stalling_worker(harness, worktree, [], "ses_wait", clock=clock))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))
    monkeypatch.setattr(supervisor, "_last_message", lambda job, state: waiting(DAY, clock() + 900))
    from types import SimpleNamespace as NS

    result = supervisor.run(job_id, NS(ranked=[NS(route=local_route_row(MODEL)), NS(route=local_route_row("other-model"))]))

    types = event_types(store, job_id)
    assert "PROVIDER_LIMIT_SEEN" in types and "SILENT_ROUTE" not in types and "STALLED" not in types
    assert result["fallthroughs"][0]["classification"] == "rate_limited"
    seen = next(e for e in store.events(job_id) if e["type"] == "PROVIDER_LIMIT_SEEN")
    assert seen["payload"]["quiet_s"] < 200
    assert launcher.calls[-1]["entry"].native_id == "other-model"
    assert result["status"] == "awaiting_review"


@pytest.fixture()
def job_r(store, harness, worktree, tmp_path) -> str:
    return create_job(make_supervisor(store, harness, scripted_launcher([]), Clock()), worktree, write_brief(tmp_path))


def _reviews(store, job_r: str, model: str, seconds: list[float]) -> None:
    for value in seconds:
        store.append_event(job_r, "AI_REVIEW_FINDINGS", {"reviewer_model": model, "seconds": value})


def test_a_reviewer_gets_time_by_its_own_pace(store, job_r):
    assert reviewer_timeout(store, "a/quick") == DEFAULT_REVIEWER_TIMEOUT_S
    _reviews(store, job_r, "a/quick", [20, 30, 40, 50, 60])
    _reviews(store, job_r, "a/steady", [100, 120, 150, 160, 170])
    _reviews(store, job_r, "a/slow", [300, 400, 500, 600, 700])
    assert reviewer_timeout(store, "a/quick") == REVIEWER_MIN_TIMEOUT_S
    assert reviewer_timeout(store, "a/steady") == 480
    assert reviewer_timeout(store, "a/slow") == DEFAULT_REVIEWER_TIMEOUT_S


def test_a_reviewer_that_mostly_fails_is_known(store, job_r):
    for _ in range(4):
        store.append_event(job_r, "AI_REVIEW_FALLBACK", {"reviewer_model": "a/dead", "reason": "TimeoutExpired"})
        store.append_event(job_r, "AI_REVIEW_FALLBACK", {"reviewer_model": "a/ours", "reason": "OSError"})
        store.append_event(job_r, "AI_REVIEW_FALLBACK", {"reviewer_model": "a/mixed", "reason": "unparseable"})
    _reviews(store, job_r, "a/mixed", [30, 30, 30, 30])
    assert failing_reviewers(store) == {"a/dead"}
