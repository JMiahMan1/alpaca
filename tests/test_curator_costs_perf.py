"""The costs endpoints stay fast on a realistic-size dataset.

3,000 attempts over 1,200 routes and 489 jobs. resolve_commercial_rates runs
once per canonical model per batch, not once per attempt.
"""

from __future__ import annotations

import threading
import time

from curator.api import CuratorAPI
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_route

#: Well under 300 ms on an ordinary machine. A shared test machine took 317 once; a lookup
#: per attempt, the fault to catch, takes many times this.
BUDGET_MS = 1000


def _seed_perf_dataset(store, jobs=489, attempts_per_job=6, canonical_models=10, routes=1200):
    for i in range(routes):
        seed_route(
            store,
            f"route_{i}",
            provider_id="openrouter",
            native_id=f"openrouter/model-{i % canonical_models}",
            free=0,
            price_in_microusd=20000,
            price_out_microusd=60000,
            price_cache_read_microusd=5000,
            price_cache_write_microusd=10000,
            price_observed_at="2025-06-01T00:00:00+00:00",
            tombstoned=0,
            display_name=f"model-{i % canonical_models}",
            context_tokens=131072,
            enabled=1,
        )
    for j in range(jobs):
        store.execute(
            "INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (f"job_{j}", "/tmp/wt", "backend_agentic", "done",
             "2025-06-01T00:00:00+00:00", "2025-06-01T00:00:00+00:00"),
        )
        for a in range(attempts_per_job):
            i = j * attempts_per_job + a
            store.execute(
                """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
                   cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (f"att_{i}", f"job_{j}", f"route_{i % routes}", 1, f"ses_{i}",
                 "2025-06-01T10:00:00+00:00", 0, 1000, 500, 0, 0, 0),
            )


def test_costs_stays_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    _seed_perf_dataset(store)
    # The quickest of three: one slow moment of a shared CI machine says nothing about the code.
    elapsed_ms = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        result = api.costs()
        elapsed_ms = min(elapsed_ms, (time.perf_counter() - started) * 1000)
    assert result["overall"]["attempts"] == 2934  # 489 * 6 = 2934 (seeds attempted in 489 jobs)
    assert elapsed_ms < BUDGET_MS, f"costs() took {elapsed_ms:.0f} ms with 3,000 attempts and 1,200 routes"


def test_jobs_stays_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    _seed_perf_dataset(store)
    started = time.perf_counter()
    rows = api.jobs(limit=489)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert len(rows) == 489
    assert elapsed_ms < BUDGET_MS, f"jobs() took {elapsed_ms:.0f} ms with 3,000 attempts and 1,200 routes"


def test_the_costs_page_never_waits_for_a_renewal(tmp_path, monkeypatch):
    """The first caller waits once; an old answer is given at once and renewed behind it."""
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    _seed_perf_dataset(store, jobs=2, attempts_per_job=1, canonical_models=2, routes=2)
    asked = []
    slow = threading.Event()
    renewed = threading.Event()
    real = api._work_out_costs_base

    def work_out():
        asked.append(1)
        if len(asked) > 1:
            assert slow.wait(10)
        try:
            return real()
        finally:
            if len(asked) > 1:
                renewed.set()

    monkeypatch.setattr(api, "_work_out_costs_base", work_out)
    assert api.costs(max_age_s=60)["overall"]["attempts"] == 2
    assert api.costs(group="day", max_age_s=60)["overall"]["attempts"] == 2
    assert len(asked) == 1
    at, value = api._costs_base_kept
    api._costs_base_kept = (at - 120, value)
    _seed_more = "INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at, tokens_in, tokens_out)"
    store.execute(_seed_more + " VALUES ('att_x','job_0','route_0',2,'ses_x','2025-06-01T11:00:00+00:00',10,5)")
    # The renewal is held up, yet both callers get the last answer, and only one renewal runs.
    assert api.costs(max_age_s=60)["overall"]["attempts"] == 2
    assert api.costs(max_age_s=60)["overall"]["attempts"] == 2
    slow.set()
    assert renewed.wait(10)
    deadline = time.monotonic() + 10
    while api.costs(max_age_s=60)["overall"]["attempts"] != 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert api.costs(max_age_s=60)["overall"]["attempts"] == 3
    assert len(asked) == 2
    # Asked for without an age, the costs are worked out on the spot.
    assert api.costs()["overall"]["attempts"] == 3
    assert len(asked) == 3
