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
