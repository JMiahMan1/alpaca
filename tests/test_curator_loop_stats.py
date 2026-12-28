"""Loop tracking in model stats and automatic demotion of chronic loopers.

Covers loop_record(), loop_points(), TrackRecord.loops, model_stats() and
GET /api/models/ratings, policy.select() demotion/recovery, and Supervisor
runtime demotion plus balanced local fallback.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.model_stats import UNKNOWN, model_stats
from curator.policy import Constraints, bootstrap_scores, select
from curator.router import PlanEntry
from curator.scoring import (
    LOOP_MIN_TRIES,
    LOOP_RECOVERY_OK,
    job_track_record,
    loop_points,
    loop_record,
    rank_candidates,
)
from curator.server import create_app
from curator.store import Store
from curator.supervisor import Supervisor
from tests.curator_fakes import (
    FakeHarness,
    probe_states_for,
    route_row,
    seed_route,
)

NOW = datetime.now(UTC)
JOB_KIND = "backend_agentic"

DS = "opencode/deepseek-v4.1-flash-free"
KIMI = "nvidia/moonshotai/kimi-k3.1-pro"
LOOPY = "nvidia/thinkingmachines/loopy-40b"


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "curator.db")
    yield s
    s.close()


def seed_job(store: Store, job_id: str, kind: str = JOB_KIND) -> None:
    if store.fetchone("SELECT id FROM jobs WHERE id=?", (job_id,)) is None:
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, kind, state, created_at, updated_at)"
            " VALUES (?, 'local', '/tmp/w', '', 1, ?, 'done', ?, ?)",
            (job_id, kind, NOW.isoformat(), NOW.isoformat()),
        )


def attempt(
    store: Store,
    job_id: str,
    route_id: str,
    error_class: str | None,
    *,
    days_ago: float = 1.0,
    kind: str = JOB_KIND,
    attempt_number: int = 1,
    tokens_out: int | None = None,
) -> None:
    seed_job(store, job_id, kind)
    start = NOW - timedelta(days=days_ago)
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class, tokens_out)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            f"att_{job_id}_{route_id}_{attempt_number}_{days_ago}_{error_class}",
            job_id,
            route_id,
            attempt_number,
            start.isoformat(),
            (start + timedelta(minutes=8)).isoformat(),
            error_class,
            tokens_out,
        ),
    )


def test_loop_record_counts_only_determinate_ok_and_looping_on_public_kinds(store):
    attempt(store, "j1", "r1", "looping", days_ago=3.0)
    attempt(store, "j2", "r1", "looping", days_ago=2.0)
    attempt(store, "j3", "r1", "ok", days_ago=1.0)
    # Provider faults, verification failures, and non-work kinds must not dilute or count.
    attempt(store, "j4", "r1", "rate_limited", days_ago=1.0)
    attempt(store, "j5", "r1", "safety_blocked", days_ago=1.0)
    attempt(store, "j6", "r1", "verification_failed", days_ago=1.0)
    attempt(store, "j7", "r1", "stalled", days_ago=1.0)
    attempt(store, "j8", "r1", "looping", days_ago=1.0, kind="benchmark")
    attempt(store, "j9", "r1", "looping", days_ago=1.0, kind="test")
    attempt(store, "j10", "r1", "looping", days_ago=9.0)  # outside 7-day window

    records = loop_record(store, now_epoch=NOW.timestamp())
    rec = records["r1"]
    assert (rec.tries, rec.loops) == (3, 2)
    assert rec.rate == round(2 / 3, 4)
    assert rec.recent_ok_streak == 1
    assert rec.demoted is True  # 1 lucky finish does not erase chronic looping


def test_loop_record_unknown_below_min_tries_and_recovers_after_streak(store):
    attempt(store, "j1", "r_small", "looping", days_ago=2.0)
    attempt(store, "j2", "r_small", "looping", days_ago=1.0)
    rec_small = loop_record(store, now_epoch=NOW.timestamp())["r_small"]
    assert rec_small.tries == LOOP_MIN_TRIES - 1
    assert rec_small.rate == "unknown"
    assert rec_small.demoted is False
    assert loop_points(rec_small) == 0.0

    # Chronic looper that then finishes LOOP_RECOVERY_OK jobs cleanly in a row recovers.
    for idx in range(3):
        attempt(store, f"jl{idx}", "r_rec", "looping", days_ago=4.0 - 0.1 * idx)
    for idx in range(LOOP_RECOVERY_OK):
        attempt(store, f"jo{idx}", "r_rec", "ok", days_ago=1.0 - 0.1 * idx)
    rec_recovered = loop_record(store, now_epoch=NOW.timestamp())["r_rec"]
    assert rec_recovered.loops == 3
    assert rec_recovered.tries == 3 + LOOP_RECOVERY_OK
    assert rec_recovered.recent_ok_streak == LOOP_RECOVERY_OK
    assert rec_recovered.demoted is False


def test_loop_points_penalizes_partial_looper_in_ranking(store):
    clean = route_row("opencode/alpha-40b-free", family="alpha-40b")
    partial = route_row("opencode/beta-40b-free", family="beta-40b")
    for row in (clean, partial):
        seed_route(
            store,
            str(row["id"]),
            provider_id=str(row["provider_id"]),
            native_id=str(row["native_id"]),
            model_id=str(row["model_id"]),
        )
    # beta loops 2 of 5 tries (40%, below 50% hard demotion) -> still penalized in utility.
    for idx in range(2):
        attempt(store, f"bl{idx}", str(partial["id"]), "looping", days_ago=2.0 - 0.1 * idx)
    for idx in range(3):
        attempt(store, f"bo{idx}", str(partial["id"]), "ok", days_ago=1.0 - 0.1 * idx)

    loops = loop_record(store, now_epoch=NOW.timestamp())
    assert loops[str(partial["id"])].demoted is False
    assert loop_points(loops[str(partial["id"])]) < 0.0

    ranked = rank_candidates(
        [partial, clean],
        {},
        kind=JOB_KIND,
        proven={str(clean["id"]), str(partial["id"])},
        loops=loops,
    )
    assert [c.route["native_id"] for c in ranked] == [clean["native_id"], partial["native_id"]]
    assert any("loops: 2 of 5 tries" in r for r in ranked[1].reasons)


def test_track_record_and_model_stats_and_ratings_api_report_loops(store, tmp_path):
    seed_route(store, "r_nvidia", native_id="nvidia/acme/loopy-40b")
    seed_route(store, "r_or", native_id="openrouter/acme/loopy-40b:free")
    seed_route(store, "r_few", native_id="opencode/tiny-sample-free")

    # Split across two routes sharing the same model track_key -> 3 loops of 4 tries.
    attempt(store, "j1", "r_nvidia", "looping", days_ago=2.0)
    attempt(store, "j2", "r_nvidia", "looping", days_ago=1.5)
    attempt(store, "j3", "r_or", "looping", days_ago=1.0)
    attempt(store, "j4", "r_or", "ok", days_ago=0.5, tokens_out=200)
    # Fewer than LOOP_MIN_TRIES -> stays unknown.
    attempt(store, "j5", "r_few", "looping", days_ago=1.0)
    attempt(store, "j6", "r_few", "ok", days_ago=0.5, tokens_out=100)

    track = job_track_record(store, now_epoch=NOW.timestamp())
    assert track["loopy-40b"].loops == 3
    assert track["loopy-40b"].as_dict(60.0)["loops"] == 3

    stats = model_stats(store, period="7", now_epoch=NOW.timestamp())
    st = stats["loopy-40b"]
    assert (st.loop_count, st.loop_tries) == (3, 4)
    assert st.loop_rate == 0.75
    assert st.loops_display == "3 of 4 tries"
    assert stats["tiny-sample"].loops_display == UNKNOWN
    assert stats["tiny-sample"].loop_rate == UNKNOWN

    os.environ.pop("CURATOR_TOKEN", None)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))
    body = client.get("/api/models/ratings?period=7").json()
    by_model = {m["model"]: m for m in body["models"]}
    assert by_model["loopy-40b"]["loops"] == "3 of 4 tries"
    assert by_model["loopy-40b"]["loop_rate"] == 0.75
    assert (by_model["loopy-40b"]["loop_count"], by_model["loopy-40b"]["loop_tries"]) == (3, 4)
    assert by_model["tiny-sample"]["loops"] == UNKNOWN
    assert by_model["tiny-sample"]["loop_rate"] == UNKNOWN


def _seed_routes(store: Store, native_ids: list[tuple[str, str]]):
    rows = [route_row(nid, family=fam) for nid, fam in native_ids]
    for row in rows:
        seed_route(
            store,
            str(row["id"]),
            provider_id=str(row["provider_id"]),
            native_id=str(row["native_id"]),
            model_id=str(row["model_id"]),
        )
    return rows


def test_policy_select_demotes_chronic_looper_and_keeps_it_available_when_alone(store):
    routes = _seed_routes(
        store,
        [(DS, "deepseek-v4.1-flash"), (KIMI, "kimi-k3.1-pro"), (LOOPY, "loopy-40b")],
    )
    loopy_id = str(routes[2]["id"])
    for idx in range(3):
        attempt(store, f"jl{idx}", loopy_id, "looping", days_ago=1.0 + 0.1 * idx)

    selection = select(
        store,
        Constraints(kind=JOB_KIND, privacy="dev"),
        routes,
        probe_states_for(routes),
        bootstrap_scores(store, routes),
        purpose="agent_job",
        free_routes_for_certificate=routes,
    )
    ranked = [c.route["native_id"] for c in selection.ranked]
    assert ranked[-1] == LOOPY
    assert any(LOOPY in r and "keeps looping: 3 of 3 tries" in r for r in selection.reasons)

    # Alone on the roster: still gets the job immediately, never excluded.
    solo = select(
        store,
        Constraints(kind=JOB_KIND, privacy="dev"),
        [routes[2]],
        probe_states_for([routes[2]]),
        bootstrap_scores(store, [routes[2]]),
        purpose="agent_job",
        free_routes_for_certificate=[routes[2]],
    )
    assert [c.route["native_id"] for c in solo.ranked] == [LOOPY]

    # Explicitly requested: honored first.
    req = select(
        store,
        Constraints(kind=JOB_KIND, privacy="dev", requested_native_id=LOOPY),
        routes,
        probe_states_for(routes),
        bootstrap_scores(store, routes),
        purpose="agent_job",
        free_routes_for_certificate=routes,
    )
    assert req.ranked[0].route["native_id"] == LOOPY


def test_supervisor_demotes_recently_looping_routes_and_respects_keep(store, tmp_path):
    routes = _seed_routes(store, [(LOOPY, "loopy-40b"), (DS, "deepseek-v4.1-flash")])
    seed_job(store, "j_prev")
    seed_job(store, "j_next")
    # Two consecutive looping fallthroughs in the last 24h -> immediate runtime demotion.
    store.append_event(
        "j_prev",
        "ROUTE_FALLTHROUGH",
        {"native_id": LOOPY, "classification": "looping", "detail": "still looping"},
    )
    store.append_event(
        "j_prev",
        "ROUTE_FALLTHROUGH",
        {"native_id": LOOPY, "classification": "looping", "detail": "still looping"},
    )

    sup = Supervisor(store, FakeHarness(worktree=str(tmp_path)), lambda *a, **kw: None)
    plan = [
        PlanEntry(route=routes[0], provider=str(routes[0]["provider_id"])),
        PlanEntry(route=routes[1], provider=str(routes[1]["provider_id"])),
    ]
    assert LOOPY in sup._recently_looping()
    reordered = sup._demote_silent_routes("j_next", plan)
    assert [e.native_id for e in reordered] == [DS, LOOPY]
    events = [e for e in store.events("j_next") if e["type"] == "ROUTES_DEMOTED"]
    assert any(e["payload"]["reason"] == "keeps looping on recent jobs" for e in events)
    assert sup._demote_silent_routes("j_next", plan, keep=LOOPY) == plan

    # A route demoted by 7-day loop_record is also reported by _recently_looping().
    for idx in range(3):
        attempt(store, f"j_hist_{idx}", str(routes[1]["id"]), "looping", days_ago=2.0 + 0.1 * idx)
    assert DS in sup._recently_looping()
