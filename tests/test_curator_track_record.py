"""Ranking by our own jobs: how long each model took and how often it finished."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.scoring import (
    TrackRecord,
    job_track_record,
    rank_candidates,
    review_points,
    review_reference,
    track_key,
    track_points,
    track_reference,
)
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_route

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def attempt(store: Store, job_id: str, route_id: str, minutes: float, error_class: str | None,
            *, days_ago: float = 1.0, running: bool = False) -> None:
    if store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, state, created_at, updated_at)"
            " VALUES (?, 'local', '/tmp/w', '', 1, 'done', ?, ?)",
            (job_id, NOW.isoformat(), NOW.isoformat()),
        )
    start = NOW - timedelta(days=days_ago)
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class)"
        " VALUES (?, ?, ?, 1, ?, ?, ?)",
        (f"att_{job_id}_{route_id}_{minutes}_{error_class}", job_id, route_id, start.isoformat(),
         None if running else (start + timedelta(minutes=minutes)).isoformat(), error_class),
    )


def test_one_model_on_several_providers_shares_one_record():
    assert track_key("openrouter/recursive/flint-v1.1:free") == "flint-v1.1"
    assert track_key("opencode/flint-v1.1-free") == "flint-v1.1"
    assert track_key("orcarouter/z-ai/glm-5.3-flash-free") == track_key("nvidia/z-ai/glm-5.3-flash")


def test_the_record_counts_minutes_finishes_and_skips_provider_refusals(store):
    seed_route(store, "slow_a", native_id="openrouter/recursive/flint-v1.1:free")
    seed_route(store, "slow_b", native_id="opencode/flint-v1.1-free")
    seed_route(store, "fast", native_id="nvidia/z-ai/glm-5.3-flash")
    attempt(store, "j1", "slow_a", 30, "cancelled")
    attempt(store, "j2", "slow_b", 50, "ok")
    attempt(store, "j3", "slow_a", 5, "rate_limited")  # the provider said no: not the model
    attempt(store, "j4", "slow_a", 99, None, running=True)  # still running: not counted yet
    attempt(store, "j5", "slow_a", 70, "ok", days_ago=40)  # outside the window
    attempt(store, "j6", "fast", 8, "ok")
    attempt(store, "j7", "fast", 12, "ok")

    track = job_track_record(store, now_epoch=NOW.timestamp())

    flint = track["flint-v1.1"]
    assert (round(flint.minutes), flint.jobs, flint.finished) == (80, 2, 1)
    glm = track["glm-5.3-flash"]
    assert (round(glm.minutes), glm.jobs, glm.finished) == (20, 2, 2)


def test_a_model_that_finishes_nothing_is_not_counted_as_fast():
    reference = 60.0
    idle = TrackRecord("idle", minutes=10, jobs=1, finished=0)
    assert idle.expected_minutes(reference) == 70.0
    assert track_points(idle, reference) < 0
    assert track_points(None, reference) == 0.0


def test_the_typical_value_is_the_median_of_models_that_finished():
    track = {
        "a": TrackRecord("a", minutes=20, jobs=2, finished=2),   # 10 per finish
        "b": TrackRecord("b", minutes=300, jobs=3, finished=1),  # 300 per finish
        "c": TrackRecord("c", minutes=90, jobs=2, finished=1),   # 90 per finish
        "d": TrackRecord("d", minutes=500, jobs=4, finished=0),  # no finish: no say
    }
    assert track_reference(track) == 90.0
    assert track_reference({}) == 60.0


def route(route_id: str, native_id: str) -> dict:
    return {"id": route_id, "model_id": f"m_{route_id}", "native_id": native_id, "free": 1}


def test_a_slow_strong_model_ranks_below_a_fast_one_that_finishes():
    routes = [route("flint", "openrouter/recursive/flint-v1.1:free"), route("glm", "nvidia/z-ai/glm-5.3-flash")]
    proven = {"flint", "glm"}
    # Public scores alone put flint first for backend work.
    before = [c.route["id"] for c in rank_candidates(routes, {}, kind="backend_agentic", proven=proven)]
    assert before == ["flint", "glm"]

    track = {
        "flint-v1.1": TrackRecord("flint-v1.1", minutes=300, jobs=6, finished=1),
        "glm-5.3-flash": TrackRecord("glm-5.3-flash", minutes=40, jobs=4, finished=3),
        "iceman": TrackRecord("iceman", minutes=120, jobs=3, finished=2),
    }
    ranked = rank_candidates(routes, {}, kind="backend_agentic", proven=proven, track=track)
    assert [c.route["id"] for c in ranked] == ["glm", "flint"]
    glm_reasons = " ".join(ranked[0].reasons)
    assert "our jobs: 3 of 4 finished" in glm_reasons


def test_the_track_record_is_served(store, monkeypatch, tmp_path):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    seed_route(store, "fast", native_id="nvidia/z-ai/glm-5.3-flash")
    attempt(store, "j1", "fast", 8, "ok", days_ago=0.5)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))

    body = client.get("/api/track-record").json()

    assert body["window_days"] == 30
    assert body["models"][0]["model"] == "glm-5.3-flash"
    assert body["models"][0]["finished"] == 1


def review(store: Store, job_id: str, round_number: int, decision: str, *, days_ago: float = 0.5) -> None:
    store.execute(
        "INSERT INTO reviews (job_id, round, reviewer_route_id, decision, created_at) VALUES (?, ?, 'judge', ?, ?)",
        (job_id, round_number, decision, (NOW - timedelta(days=days_ago)).isoformat()),
    )


def test_a_verdict_counts_for_the_model_that_wrote_the_work(store):
    seed_route(store, "first", native_id="nvidia/acme/quick-30b")
    seed_route(store, "second", native_id="opencode/steady-free")
    seed_route(store, "judge", native_id="nvidia/acme/judge-500b")
    attempt(store, "j0", "judge", 5, "ok", days_ago=3)
    attempt(store, "j1", "first", 10, "ok", days_ago=3)
    review(store, "j1", 1, "ai_issues_found", days_ago=2.5)
    attempt(store, "j1", "second", 10, "ok", days_ago=2)
    attempt(store, "j1", "first", 1, "stalled", days_ago=1.9)  # handed nothing in: not its work
    review(store, "j1", 2, "ai_reviewed_committed", days_ago=1.5)
    review(store, "j1", 3, "rejected", days_ago=1)  # a person's decision has reasons of its own

    track = job_track_record(store, now_epoch=NOW.timestamp())

    assert (track["quick-30b"].judged, track["quick-30b"].passed) == (1, 0)
    assert (track["steady"].judged, track["steady"].passed) == (1, 1)
    assert track["judge-500b"].judged == 0


def test_work_that_passes_review_outranks_work_that_is_handed_in_quickly():
    routes = [route("quick", "nvidia/acme/quick-30b"), route("steady", "opencode/steady-free")]
    track = {
        "quick-30b": TrackRecord("quick-30b", minutes=50, jobs=20, finished=20, judged=10, passed=1),
        "steady": TrackRecord("steady", minutes=600, jobs=20, finished=20, judged=10, passed=8),
    }
    ranked = rank_candidates(routes, {}, kind="backend_agentic", proven={"quick", "steady"}, track=track)
    assert [c.route["id"] for c in ranked] == ["steady", "quick"]
    assert "our reviews: 8 of 10 passed" in " ".join(ranked[0].reasons)


def test_one_verdict_decides_little_and_none_decides_nothing():
    track = {"a": TrackRecord("a", judged=20, passed=10), "b": TrackRecord("b", judged=1, passed=0)}
    average = review_reference(track)
    assert -10 < review_points(track["b"], average) < 0
    assert review_points(TrackRecord("new"), average) == 0.0
    assert review_reference({}) == 0.5


def _routes_with_a_local_one():
    return [route("a", "one/laguna-xs-2.1:free"), route("b", "two/laguna-s-2.1:free"),
            {**route("home", "alpaca-local/home-model"), "privacy_class": "local"}]


def _order(track):
    return [c.route["id"] for c in rank_candidates(_routes_with_a_local_one(), {}, kind="backend_agentic", track=track)]


def test_a_local_model_goes_before_the_online_ones_it_beats():
    online = {"laguna-xs-2.1": TrackRecord("laguna-xs-2.1", minutes=100, jobs=10, finished=10, judged=10, passed=8),
              "laguna-s-2.1": TrackRecord("laguna-s-2.1", minutes=900, jobs=10, finished=10, judged=10, passed=8)}
    first, second = _order(online)[:2]
    assert _order(online)[-1] == "home", "without a record it stays behind the online ones"
    home = TrackRecord("home-model", minutes=200, jobs=10, finished=10, judged=10, passed=8)
    order = _order({**online, "home-model": home})
    assert order.index("home") < order.index("b"), "faster than this one"
    if first == "a":
        assert order == ["a", "home", "b"], "but not than that one"
    assert second


@pytest.mark.parametrize(("changes", "why"), [
    ({"finished": 2}, "two jobs prove nothing"),
    ({"passed": 0, "judged": 40}, "quick work that is always sent back is not quick"),
    ({"minutes": 9000}, "it is slower"),
])
def test_a_local_model_stays_behind_when(changes, why):
    online = {name: TrackRecord(name, minutes=300, jobs=10, finished=10, judged=10, passed=8) for name in ("laguna-xs-2.1", "laguna-s-2.1")}
    home = TrackRecord("home-model", **{"minutes": 100, "jobs": 10, "finished": 10, "judged": 10, "passed": 8, **changes})
    assert _order({**online, "home-model": home})[-1] == "home", why
