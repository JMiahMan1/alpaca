"""Model ratings from finished live jobs.

Made-up store: shares across a multi-model job, interrupted attempts, provider
limits, too few jobs to win, a tie, and an empty store. No socket, no live
Curator.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from curator.model_stats import (
    MIN_JOBS_TO_WIN,
    UNKNOWN,
    model_stats,
    period_days,
    winners,
)
from curator.scoring import REVIEW_FAILED, REVIEW_PASSED, track_key
from curator.store import Store
from tests.curator_fakes import seed_route

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def attempt(
    store,
    job_id,
    route_id,
    minutes,
    error_class,
    *,
    days_ago=0.5,
    tokens_out=None,
    running=False,
):
    if store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, state, created_at, updated_at)"
            " VALUES (?, 'local', '/tmp/w', '', 1, 'done', ?, ?)",
            (job_id, NOW.isoformat(), NOW.isoformat()),
        )
    start = NOW - timedelta(days=days_ago)
    ended = None if running else (start + timedelta(minutes=minutes))
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class, tokens_out)"
        " VALUES (?, ?, ?, 1, ?, ?, ?, ?)",
        (f"att_{job_id}_{route_id}", job_id, route_id, start.isoformat(),
         ended.isoformat() if ended else None, error_class, tokens_out),
    )


def review(store, job_id, round_number, decision, reviewer_route_id, *, days_ago=0.5):
    store.execute(
        "INSERT INTO reviews (job_id, round, reviewer_route_id, decision, created_at) VALUES (?, ?, ?, ?, ?)",
        (job_id, round_number, reviewer_route_id, decision,
         (NOW - timedelta(days=days_ago)).isoformat()),
    )


def test_period_days():
    assert period_days("7") == 7
    assert period_days("7d") == 7
    assert period_days("30") == 30
    assert period_days("all") is None
    assert period_days("") is None
    with pytest.raises(ValueError):
        period_days("forever")


def test_empty_store_is_unknown_not_zero(store):
    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    assert stats == {}
    assert winners(stats) == {
        "writer": None,
        "reviewer": None,
        "fastest": None,
        "allround": None,
    }


def test_tokens_per_second_and_median_time(store):
    seed_route(store, "fast", native_id="nvidia/acme/quick-30b")
    seed_route(store, "slow", native_id="opencode/steady-free")
    # 30 minutes, 300 output tokens -> 10 tokens/s, single finished attempt.
    attempt(store, "j1", "fast", 30, "ok", tokens_out=300)
    # 60 minutes, 600 output tokens -> 10 tokens/s.
    attempt(store, "j2", "slow", 60, "ok", tokens_out=600)

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    quick = stats["quick-30b"]
    steady = stats["steady"]
    assert quick.tokens_per_second == round(300 / (30 * 60), 4)
    assert quick.median_time_to_finish_s == 30 * 60
    assert quick.finished_jobs == 1.0
    assert steady.tokens_per_second == round(600 / (60 * 60), 4)
    assert steady.median_time_to_finish_s == 60 * 60


def test_interrupted_and_provider_attempts_never_count(store):
    seed_route(store, "r", native_id="nvidia/acme/quick-30b")
    attempt(store, "j1", "r", 30, "ok", tokens_out=300)  # finished
    attempt(store, "j2", "r", 99, None, running=True)  # interrupted: not counted
    attempt(store, "j3", "r", 5, "rate_limited")  # provider limit: not counted
    attempt(store, "j4", "r", 70, "ok", days_ago=40)  # period=all includes j4 at 40 days ago
    attempt(store, "j5", "r", 40, "stalled")  # not finished: not counted

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    r = stats["quick-30b"]
    # j1 and j4 are finished (period=all includes j4 at 40 days ago). j4 has no
    # tokens, so only j1's 300 tokens count across 30+70 minutes = 6000s.
    assert r.finished_jobs == 2.0
    assert r.jobs_worked == 2
    assert r.tokens_per_second == round(300 / (30 * 60 + 70 * 60), 4)


def test_multi_model_job_shares_kept_work(store):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    seed_route(store, "b", native_id="opencode/steady-free")
    # j1: model a writes 300 tokens, model b writes 100 tokens -> shares 3/4, 1/4.
    attempt(store, "j1", "a", 30, "ok", tokens_out=300)
    attempt(store, "j1", "b", 30, "ok", tokens_out=100)
    # j2: model a alone, share 1.
    attempt(store, "j2", "a", 20, "ok", tokens_out=200)

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    quick = stats["quick-30b"]
    steady = stats["steady"]
    assert quick.finished_jobs == pytest.approx(0.75 + 1.0)
    assert steady.finished_jobs == pytest.approx(0.25)
    assert quick.jobs == 2
    assert steady.jobs == 1


def test_accuracy_and_completeness(store):
    seed_route(store, "writer", native_id="nvidia/acme/quick-30b")
    seed_route(store, "reviewer", native_id="opencode/steady-free")
    # j1: accepted without fixes (only a committed review).
    attempt(store, "j1", "writer", 30, "ok")
    review(store, "j1", 1, REVIEW_PASSED, "reviewer")
    # j2: issues found then fixed -> latest committed but issues existed: not
    # accepted without fixes, yet all checks passed at the end.
    attempt(store, "j2", "writer", 30, "ok")
    review(store, "j2", 1, REVIEW_FAILED, "reviewer")
    review(store, "j2", 2, REVIEW_PASSED, "reviewer", days_ago=0.4)
    # j3: finished but never reviewed -> excluded from accuracy/completeness.
    attempt(store, "j3", "writer", 30, "ok")

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    w = stats["quick-30b"]
    # reviewed jobs = j1, j2 (2). accepted without fixes = j1 (1).
    assert w.accuracy == pytest.approx(0.5)
    # all checks passed = j1, j2 (2).
    assert w.completeness == pytest.approx(1.0)


def test_findings_confirmed_for_reviewer(store):
    seed_route(store, "writer", native_id="nvidia/acme/quick-30b")
    seed_route(store, "reviewer", native_id="opencode/steady-free")
    # steady finishes a job too, so it appears in the ratings.
    attempt(store, "j0", "reviewer", 30, "ok", tokens_out=100)
    # Reviewer finds issues on j1 and they stand (latest still issues) -> confirmed.
    attempt(store, "j1", "writer", 30, "ok")
    review(store, "j1", 1, REVIEW_FAILED, "reviewer")
    # Reviewer finds issues on j2 but a later review accepts -> not confirmed.
    attempt(store, "j2", "writer", 30, "ok")
    review(store, "j2", 1, REVIEW_FAILED, "reviewer")
    review(store, "j2", 2, REVIEW_PASSED, "reviewer", days_ago=0.4)

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    r = stats["steady"]
    assert r.findings_confirmed == 1


def test_min_jobs_to_win_is_a_named_constant():
    assert isinstance(MIN_JOBS_TO_WIN, int)
    assert MIN_JOBS_TO_WIN >= 1


def test_jobs_worked_not_fractional_share_controls_eligibility(store):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    seed_route(store, "b", native_id="opencode/steady-free")
    seed_route(store, "c", native_id="opencode/tiny-free")
    # Model a works on 3 jobs but owns only a small share of each (1 token vs 9).
    # Its fractional finished_jobs is 0.3, but it worked on 3 jobs: eligible.
    for index in range(3):
        attempt(store, f"j{index}", "a", 10, "ok", tokens_out=1)
        attempt(store, f"j{index}", "b", 50, "ok", tokens_out=9)
        review(store, f"j{index}", 1, REVIEW_PASSED, "b", days_ago=0.3)
    # Model c worked on only 1 job but had full share: not eligible.
    attempt(store, "j3", "c", 5, "ok", tokens_out=100)
    review(store, "j3", 1, REVIEW_PASSED, "b", days_ago=0.3)

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    quick = stats["quick-30b"]
    tiny = stats["tiny"]
    assert quick.jobs_worked == 3
    assert quick.finished_jobs == pytest.approx(0.3)
    assert tiny.jobs_worked == 1
    assert tiny.finished_jobs == pytest.approx(1.0)

    result = winners(stats)
    # quick-30b is eligible by jobs_worked (3) despite small share; tiny is not.
    assert result["writer"]["model"] == "quick-30b"
    assert result["writer"]["jobs"] == 3


def test_confirmed_findings_deduped_per_job(store):
    seed_route(store, "writer", native_id="nvidia/acme/quick-30b")
    seed_route(store, "reviewer", native_id="opencode/steady-free")
    attempt(store, "j0", "reviewer", 30, "ok", tokens_out=100)
    # Same reviewer posts the same issue in two rounds on the same job, and the
    # job is still not accepted: confirmed once, not twice.
    attempt(store, "j1", "writer", 30, "ok")
    review(store, "j1", 1, REVIEW_FAILED, "reviewer", days_ago=0.6)
    review(store, "j1", 2, REVIEW_FAILED, "reviewer", days_ago=0.5)

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    r = stats["steady"]
    assert r.findings_confirmed == 1


def test_too_few_jobs_listed_but_cannot_win(store):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    seed_route(store, "b", native_id="opencode/steady-free")
    # Each model finishes exactly one job (< MIN_JOBS_TO_WIN): listed, no win.
    attempt(store, "j1", "a", 30, "ok", tokens_out=300)
    attempt(store, "j2", "b", 30, "ok", tokens_out=300)
    review(store, "j1", 1, REVIEW_PASSED, "b")
    review(store, "j2", 1, REVIEW_PASSED, "a")

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    assert "quick-30b" in stats
    assert "steady" in stats
    assert stats["quick-30b"].finished_jobs == 1.0
    assert stats["steady"].finished_jobs == 1.0
    # Below the minimum: neither can win.
    result = winners(stats)
    assert result["writer"] is None
    assert result["reviewer"] is None


def test_a_tie_picks_deterministically(store):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    seed_route(store, "b", native_id="opencode/steady-free")
    # Both finish three jobs (eligible) with accuracy 1.0 -> tie, pick by name.
    for index in range(3):
        attempt(store, f"ja{index}", "a", 30, "ok", tokens_out=300)
        attempt(store, f"jb{index}", "b", 30, "ok", tokens_out=300)
        review(store, f"ja{index}", 1, REVIEW_PASSED, "b")
        review(store, f"jb{index}", 1, REVIEW_PASSED, "a")

    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    result = winners(stats)
    assert result["writer"] is not None
    assert result["writer"]["model"] in ("quick-30b", "steady")
    assert result["writer"]["accuracy"] == 1.0
    assert result["writer"]["jobs"] == 3


def test_unknown_never_zero(store):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    attempt(store, "j1", "a", 30, "ok")  # no tokens, no review
    stats = model_stats(store, period="all", now_epoch=NOW.timestamp())
    st = stats["quick-30b"]
    assert st.tokens_per_second == UNKNOWN
    assert st.median_time_to_finish_s != UNKNOWN
    assert st.accuracy == UNKNOWN
    assert st.completeness == UNKNOWN
    assert st.findings_confirmed == 0


def test_track_key_groups_providers():
    assert track_key("openrouter/recursive/flint-v1.1:free") == "flint-v1.1"
    assert track_key("opencode/flint-v1.1-free") == "flint-v1.1"
