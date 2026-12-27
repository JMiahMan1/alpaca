"""The supervisor records cost_microusd only for routes that are really paid.

cost_microusd is the column for money actually paid. A free, free-tier, or
local route costs nothing even when the catalog lists a commercial price for
the same model, so the supervisor must write 0 there. The would-have-cost
estimate lives in its own column and is not touched by this rule.
"""

from __future__ import annotations

from typing import Any

import pytest

from curator.router import PlanEntry, Router
from curator.store import Store, utc_now_iso
from curator.supervisor import AttemptState, Supervisor, SupervisorConfig
from tests.curator_fakes import Clock, FakeHarness, scripted_launcher, seed_probe_ok, seed_route


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def _supervisor(store: Store, harness: FakeHarness) -> Supervisor:
    return Supervisor(
        store,
        harness,
        scripted_launcher([]),
        router=Router(sleep=lambda _seconds: None),
        leases=None,
        clock=Clock(),
        sleep=lambda seconds: None,
        config=SupervisorConfig(poll_s=60),
    )


def _capture(store: Store, tmp_path: Any, route_overrides: dict[str, Any]) -> dict[str, Any]:
    """Seed one attempt on a route with the given overrides, capture tokens, return the row."""
    route = seed_route(
        store,
        "route_cap",
        provider_id=str(route_overrides.get("provider_id") or "openrouter"),
        native_id=str(route_overrides.get("native_id") or "openrouter/capture-model"),
        context_tokens=131072,
        enabled=1,
        tombstoned=0,
        **route_overrides,
    )
    seed_probe_ok(store, "route_cap")
    stamp = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        ("job_cap", str(tmp_path), "backend_agentic", "done", stamp, stamp),
    )
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("att_cap", "job_cap", "route_cap", 1, "ses_cap", stamp, 0, 0, 0, 0, 0, 0),
    )

    harness = FakeHarness(worktree=str(tmp_path))
    harness.add_session("ses_cap", str(tmp_path))
    harness.sessions[-1]["tokens"] = {
        "input": 1000,
        "output": 500,
        "reasoning": 0,
        "cache": {"read": 0, "write": 0},
    }

    supervisor = _supervisor(store, harness)
    state = AttemptState(
        attempt_id="att_cap",
        entry=PlanEntry(route=route, provider=str(route.get("provider_id") or "openrouter")),
        session_id="ses_cap",
    )
    job = {"id": "job_cap", "harness": "opencode", "worktree": str(tmp_path)}
    supervisor._capture_attempt_tokens(job, state)
    row = store.fetchone("SELECT * FROM attempts WHERE id='att_cap'")
    assert row is not None
    return dict(row)


COMMERCIAL_PRICE = {"price_in_microusd": 20000, "price_out_microusd": 60000}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"free": 1, **COMMERCIAL_PRICE}, id="free_with_commercial_price"),
        pytest.param({"free": 0, "free_tier": 1, **COMMERCIAL_PRICE}, id="free_tier_with_commercial_price"),
        pytest.param({"free": 0, "privacy_class": "local", **COMMERCIAL_PRICE}, id="local_with_commercial_price"),
    ],
)
def test_not_really_paid_routes_keep_cost_microusd_at_zero(store, tmp_path, overrides):
    row = _capture(store, tmp_path, overrides)
    assert row["cost_microusd"] == 0


def test_paid_route_with_prices_records_what_it_cost(store, tmp_path):
    row = _capture(store, tmp_path, {"free": 0, **COMMERCIAL_PRICE})
    # 1000 in * 20000 microusd/1M + 500 out * 60000 microusd/1M = 20 + 30 = 50 microusd
    assert row["cost_microusd"] == 50
    assert row["tokens_in"] == 1000
    assert row["tokens_out"] == 500


def test_paid_route_without_prices_stays_zero(store, tmp_path):
    row = _capture(store, tmp_path, {"free": 0})
    assert row["cost_microusd"] == 0
