"""A local model shows what the hosted model it was made from would have cost."""

from __future__ import annotations

import pytest

from curator.pricing import base_model_key, calculate_incremental_costs, resolve_commercial_rates


def _route(native_id: str, price_in: int | None = None, price_out: int | None = None, **over) -> dict:
    return {
        "id": native_id, "native_id": native_id, "provider_id": native_id.split("/", 1)[0], "free": 0, "tombstoned": 0,
        "price_in_microusd": price_in, "price_out_microusd": price_out, **over,
    }


ROUTES = [
    _route("alpaca-local/Acme4-35B-A3B-UD-Q4_K_XL", provider_id="local_proxy", free=1),
    _route("openrouter/acme/acme4-35b-a3b", 30_000, 150_000),
    _route("huggingface/Acme/Acme4-35B-A3B", 20_000, 150_000),
    _route("orcarouter/acme/acme4-35b-a3b:tee", 10_000, 90_000),
    _route("nvidia/acme/acme4-35b-a3b", 0, 0, free=1),
    _route("openrouter/acme/acme4-9b", 1_000, 1_000),
]


@pytest.mark.parametrize(("local", "hosted"), [
    ("alpaca-local/Acme4-35B-A3B-UD-Q4_K_XL", "openrouter/acme/acme4-35b-a3b"),
    ("alpaca-local/acme3-6-35b-a3b-ud-iq4-nl-mtp", "openrouter/acme/acme3.6-35b-a3b"),
    ("local-server/Acme3.6-35B-A3B-MTP-GGUF/Acme3.6-35B-A3B-UD-Q4_K_M", "huggingface/Acme/Acme3.6-35B-A3B"),
    ("alpaca-local/inkling-2-mini:nvfp4", "openrouter/thinkingmachines/inkling-2-mini"),
    ("alpaca-local/acme2.5-vl:7b@gpu", "openrouter/acme/acme2.5-vl-7b"),
])
def test_a_packed_file_and_its_hosted_model_have_the_same_key(local, hosted):
    assert base_model_key(local) == base_model_key(hosted)


@pytest.mark.parametrize(("one", "other"), [
    ("alpaca-local/acme3.5-9b", "openrouter/acme/acme3.5-27b"),
    ("alpaca-local/bonsai-2.5-27b:pq2_0-mtp", "openrouter/prism/bonsai-2-27b"),
    ("alpaca-local/kimi-k3-UD-Q4_K_M", "openrouter/moon/kimi-k2"),
    ("alpaca-local/glm-5", "openrouter/z-ai/glm-4"),
])
def test_another_size_or_version_is_not_the_same_model(one, other):
    assert base_model_key(one) != base_model_key(other)


def test_the_lowest_price_anyone_charges_is_used():
    found = resolve_commercial_rates("alpaca-local/Acme4-35B-A3B-UD-Q4_K_XL", ROUTES)
    assert found["rate_kind"] == "base"
    assert found["representative"]["native_id"] == "orcarouter/acme/acme4-35b-a3b:tee"
    assert found["representative"]["price_in_microusd"] == 10_000


def test_a_local_model_nobody_hosts_stays_unpriced():
    assert resolve_commercial_rates("alpaca-local/homemade-7b-Q4_K_M", ROUTES)["rate_kind"] == "unpriced"


def test_a_hosted_model_is_never_priced_by_a_packing_match():
    assert resolve_commercial_rates("openrouter/acme/acme4-35b-a3b-q4", ROUTES)["rate_kind"] == "unpriced"


def test_a_local_job_shows_the_cost_it_saved():
    rows = calculate_incremental_costs([{
        "id": "a", "session_id": "s", "started_at": "2026-12-23T00:00:00+00:00",
        "route_id": "alpaca-local/Acme4-35B-A3B-UD-Q4_K_XL", "tokens_in": 2_000_000, "tokens_out": 1_000_000,
        "cost_microusd": 0,
    }], ROUTES)
    assert rows[0]["actual_cost_microusd"] == 0
    assert rows[0]["would_have_cost_microusd"] == 110_000
