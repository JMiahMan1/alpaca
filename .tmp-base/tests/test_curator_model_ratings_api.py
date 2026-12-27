"""GET /api/models/ratings: read-only model ratings from a made-up store.

Covers shares across a multi-model job, interrupted attempts, too few jobs
to win, a tie, and an empty store. No socket, no live Curator.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.model_stats import MIN_JOBS_TO_WIN, UNKNOWN
from curator.scoring import REVIEW_PASSED
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_route

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def attempt(store, job_id, route_id, minutes, error_class, *, days_ago=0.5, tokens_out=None, running=False, kind=None, anchor=None):
    if store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, kind, state, created_at, updated_at)"
            " VALUES (?, 'local', '/tmp/w', '', 1, ?, 'done', ?, ?)",
            (job_id, kind, NOW.isoformat(), NOW.isoformat()),
        )
    start = (anchor or NOW) - timedelta(days=days_ago)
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


def client(store, tmp_path):
    import os

    os.environ.pop("CURATOR_TOKEN", None)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    return TestClient(create_app(api, brief_dir=tmp_path / "briefs"))


def test_empty_store(store, tmp_path):
    body = client(store, tmp_path).get("/api/models/ratings").json()
    assert body["period"] == "all"
    assert body["count"] == 0
    assert body["min_jobs_to_win"] == MIN_JOBS_TO_WIN
    assert body["models"] == []
    assert body["winners"] == {
        "writer": None,
        "reviewer": None,
        "fastest": None,
        "allround": None,
    }


def test_basic_ratings_and_winners(store, tmp_path):
    seed_route(store, "fast", native_id="nvidia/acme/quick-30b")
    seed_route(store, "slow", native_id="opencode/steady-free")
    seed_route(store, "judge", native_id="nvidia/acme/judge-500b")
    attempt(store, "j1", "fast", 30, "ok", tokens_out=300)
    attempt(store, "j2", "slow", 60, "ok", tokens_out=600)
    review(store, "j1", 1, REVIEW_PASSED, "judge")
    review(store, "j2", 1, REVIEW_PASSED, "judge")

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    models = {m["model"]: m for m in body["models"]}
    # judge only reviewed, never finished work: not in "finished live jobs".
    assert set(models) == {"quick-30b", "steady"}
    quick = models["quick-30b"]
    assert quick["tokens_per_second"] == round(300 / (30 * 60), 4)
    assert quick["median_time_to_finish_s"] == 30 * 60
    assert quick["finished_jobs"] == 1.0
    # both finished jobs reviewed and accepted: accuracy and completeness known.
    assert quick["accuracy"] == 1.0
    assert quick["completeness"] == 1.0
    assert quick["findings_confirmed"] == 0
    # quick-30b never reviewed anything, so its review component is unknown.
    assert quick["all_round_score"] == UNKNOWN


def test_multi_model_job_shares(store, tmp_path):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    seed_route(store, "b", native_id="opencode/steady-free")
    # a writes 300 tokens, b writes 100 -> shares 3/4 and 1/4.
    attempt(store, "j1", "a", 30, "ok", tokens_out=300)
    attempt(store, "j1", "b", 30, "ok", tokens_out=100)
    attempt(store, "j2", "a", 20, "ok", tokens_out=200)

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    models = {m["model"]: m for m in body["models"]}
    assert models["quick-30b"]["finished_jobs"] == pytest.approx(1.75)
    assert models["steady"]["finished_jobs"] == pytest.approx(0.25)


def test_interrupted_and_provider_attempts_never_count(store, tmp_path):
    seed_route(store, "r", native_id="nvidia/acme/quick-30b")
    attempt(store, "j1", "r", 30, "ok", tokens_out=300)  # finished
    attempt(store, "j2", "r", 99, None, running=True)  # interrupted: not counted
    attempt(store, "j3", "r", 5, "rate_limited")  # provider limit: not counted

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    models = {m["model"]: m for m in body["models"]}
    assert models["quick-30b"]["finished_jobs"] == 1.0
    assert models["quick-30b"]["jobs_worked"] == 1


def test_too_few_jobs_listed_but_cannot_win(store, tmp_path):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    attempt(store, "j1", "a", 30, "ok", tokens_out=300)

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    models = {m["model"]: m for m in body["models"]}
    assert "quick-30b" in models
    assert models["quick-30b"]["finished_jobs"] == 1.0
    # 1 job < MIN_JOBS_TO_WIN: cannot win.
    assert body["winners"]["writer"] is None


def test_a_tie_picks_deterministically(store, tmp_path):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    seed_route(store, "b", native_id="opencode/steady-free")
    for index in range(3):
        attempt(store, f"ja{index}", "a", 30, "ok", tokens_out=300)
        attempt(store, f"jb{index}", "b", 30, "ok", tokens_out=300)
        review(store, f"ja{index}", 1, REVIEW_PASSED, "b")
        review(store, f"jb{index}", 1, REVIEW_PASSED, "a")

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    w = body["winners"]["writer"]
    assert w is not None
    assert w["model"] in ("quick-30b", "steady")
    assert w["accuracy"] == 1.0
    assert w["jobs"] == 3


def test_kind_filters_to_one_winner(store, tmp_path):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    attempt(store, "j1", "a", 30, "ok", tokens_out=300)
    review(store, "j1", 1, REVIEW_PASSED, "a")  # reviewer = same model here

    body = client(store, tmp_path).get("/api/models/ratings?period=all&kind=reviewer").json()
    assert set(body["winners"]) == {"reviewer"}


def test_bad_period_returns_422(store, tmp_path):
    response = client(store, tmp_path).get("/api/models/ratings?period=forever")
    assert response.status_code == 422


def test_bad_kind_returns_422(store, tmp_path):
    response = client(store, tmp_path).get("/api/models/ratings?kind=nonsense")
    assert response.status_code == 422


def test_hands_in_no_work_is_shown_per_model(store, tmp_path):
    seed_route(store, "lazy", native_id="opencode/lazy-40b-free")
    seed_route(store, "keen", native_id="opencode/keen-40b-free")
    # lazy: three real tries, all handing in nothing (7-day window, no
    # provider fault involved). keen: one idle try, too few to judge. The
    # attempts are anchored to now so they sit inside the live 7-day window.
    import time

    for index in range(3):
        attempt(store, f"jl{index}", "lazy", 30, "no_progress", kind="backend_agentic",
                anchor=datetime.fromtimestamp(time.time(), tz=UTC))
    attempt(store, "jk1", "keen", 30, "no_progress", kind="backend_agentic",
            anchor=datetime.fromtimestamp(time.time(), tz=UTC))

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    models = {m["model"]: m for m in body["models"]}
    assert models["lazy-40b"]["no_work"] == "3 of 3 tries"
    assert (models["lazy-40b"]["no_work_tries"], models["lazy-40b"]["no_work_count"]) == (3, 3)
    # Too few tries say "unknown", never 0: they are left out of the count.
    assert models["keen-40b"]["no_work"] == UNKNOWN
    assert models["keen-40b"]["no_work_tries"] == 0


def test_a_model_with_no_tries_reports_unknown_no_work(store, tmp_path):
    seed_route(store, "a", native_id="nvidia/acme/quick-30b")
    attempt(store, "j1", "a", 30, "ok", tokens_out=300)

    body = client(store, tmp_path).get("/api/models/ratings?period=all").json()
    models = {m["model"]: m for m in body["models"]}
    assert models["quick-30b"]["no_work"] == UNKNOWN
