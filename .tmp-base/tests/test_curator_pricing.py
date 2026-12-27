"""Tests for curator.pricing cost calculation helpers."""

from __future__ import annotations

import pytest

from curator.pricing import (
    _incremental_tokens_for_session,
    calculate_cost_microusd,
    calculate_incremental_costs,
    canonical_model_key,
    resolve_commercial_rates,
)


def _make_attempt(**overrides) -> dict:
    base = {
        "id": "att_1",
        "job_id": "job_1",
        "route_id": "route_1",
        "attempt_number": 1,
        "session_id": None,
        "started_at": "2025-01-01T00:00:00+00:00",
        "tokens_in": 100,
        "tokens_out": 50,
        "tokens_reasoning": 0,
        "tokens_cache_read": 0,
        "tokens_cache_write": 0,
        "cost_microusd": 0,
        "estimated_cost_microusd": None,
        "estimated_cost_source": None,
        "estimated_rate_kind": None,
    }
    base.update(overrides)
    # If tokens_in/out are explicitly set to None, also clear the others
    if base.get("tokens_in") is None and base.get("tokens_out") is None:
        base["tokens_reasoning"] = None
        base["tokens_cache_read"] = None
        base["tokens_cache_write"] = None
    return base


def _make_route(**overrides) -> dict:
    base = {
        "id": "route_1",
        "provider_id": "openrouter",
        "native_id": "openrouter/qwen3-30b-a3b",
        "free": 0,
        "price_in_microusd": 20000,  # $0.02/1M
        "price_out_microusd": 60000,  # $0.06/1M
        "price_cache_read_microusd": 5000,
        "price_cache_write_microusd": 10000,
        "price_observed_at": "2025-01-01T00:00:00+00:00",
        "tombstoned": 0,
        "display_name": "Qwen3-30B-A3B",
        "context_tokens": 131072,
        "context_provenance": "card",
        "tool_support": 1,
        "vision": 0,
        "modalities_json": '["text"]',
        "card_json": "{}",
        "last_seen_at": "2025-01-01T00:00:00+00:00",
        "enabled": 1,
    }
    base.update(overrides)
    return base


class TestIncrementalTokensForSession:
    """Tests for _incremental_tokens_for_session."""

    def test_single_attempt_no_session(self):
        attempts = [_make_attempt(session_id=None, tokens_in=100, tokens_out=50)]
        result = _incremental_tokens_for_session(attempts)
        assert len(result) == 1
        assert result[0] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}

    def test_two_attempts_different_sessions(self):
        attempts = [
            _make_attempt(session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(session_id="sess_2", tokens_in=200, tokens_out=100, started_at="2025-01-01T01:00:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        assert result[0] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}
        assert result[1] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}

    def test_growing_tokens_same_session(self):
        attempts = [
            _make_attempt(session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(session_id="sess_1", tokens_in=300, tokens_out=150, started_at="2025-01-01T01:00:00+00:00"),
            _make_attempt(session_id="sess_1", tokens_in=500, tokens_out=250, started_at="2025-01-01T02:00:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        assert result[0] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}
        assert result[1] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}
        assert result[2] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}

    def test_equal_tokens_same_session(self):
        attempts = [
            _make_attempt(session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T01:00:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        assert result[0] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}
        assert result[1] == {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}

    def test_dropping_tokens_same_session(self):
        """When cumulative tokens drop, the session was reset; count the full new value."""
        attempts = [
            _make_attempt(session_id="sess_1", tokens_in=500, tokens_out=250, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T01:00:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        assert result[0] == {"input": 500, "output": 250, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 750}
        # Session dropped -> count whole new value
        assert result[1] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}

    def test_mixed_sessions(self):
        """Multiple sessions interleaved; each tracked independently."""
        attempts = [
            _make_attempt(id="a1", session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(id="a2", session_id="sess_2", tokens_in=200, tokens_out=100, started_at="2025-01-01T00:30:00+00:00"),
            _make_attempt(id="a3", session_id="sess_1", tokens_in=300, tokens_out=150, started_at="2025-01-01T01:00:00+00:00"),
            _make_attempt(id="a4", session_id="sess_2", tokens_in=400, tokens_out=200, started_at="2025-01-01T01:30:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        # sess_1: 100->300 (incremental 200), sess_2: 200->400 (incremental 200)
        assert result[0] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}
        assert result[1] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}
        assert result[2] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}
        assert result[3] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}

    def test_missing_tokens_returns_none(self):
        attempts = [
            _make_attempt(session_id="sess_1", tokens_in=None, tokens_out=None),
            _make_attempt(session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T01:00:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        assert result[0] is None
        # Second attempt has tokens, first didn't - count whole second
        assert result[1] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}

    def test_order_by_started_at_not_input_order(self):
        """Attempts should be ordered by started_at, not input list order."""
        attempts = [
            _make_attempt(id="a2", session_id="sess_1", tokens_in=300, tokens_out=150, started_at="2025-01-01T01:00:00+00:00"),
            _make_attempt(id="a1", session_id="sess_1", tokens_in=100, tokens_out=50, started_at="2025-01-01T00:00:00+00:00"),
        ]
        result = _incremental_tokens_for_session(attempts)
        # First in time (a1): 100, 50
        # Second in time (a2): 300-100=200, 150-50=100
        assert result[1] == {"input": 100, "output": 50, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 150}
        assert result[0] == {"input": 200, "output": 100, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 300}


class TestCalculateIncrementalCosts:
    """Tests for calculate_incremental_costs."""

    def test_single_attempt_priced(self):
        attempt = _make_attempt(tokens_in=1000, tokens_out=500)
        route = _make_route()
        results = calculate_incremental_costs([attempt], [route])
        assert len(results) == 1
        r = results[0]
        assert r["tokens"] == {"input": 1000, "output": 500, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 1500}
        # 1000 * 20000 + 500 * 60000 = 20,000,000 + 30,000,000 = 50,000,000 microusd = $0.05
        # Wait: calculate_cost_microusd divides by 1_000_000
        # (1000 * 20000 + 500 * 60000) / 1_000_000 = (20M + 30M) / 1M = 50
        assert r["would_have_cost_microusd"] == 50
        assert r["rate_kind"] == "exact"

    def test_growing_session_priced_per_increment(self):
        attempts = [
            _make_attempt(id="a1", session_id="sess_1", tokens_in=1000, tokens_out=500, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(id="a2", session_id="sess_1", tokens_in=3000, tokens_out=1500, started_at="2025-01-01T01:00:00+00:00"),
        ]
        route = _make_route()
        results = calculate_incremental_costs(attempts, [route])
        # a1: 1000 in, 500 out -> 50 microusd
        # a2 incremental: 2000 in, 1000 out -> 2000*20000 + 1000*60000 = 40M + 60M = 100M / 1M = 100 microusd
        assert results[0]["would_have_cost_microusd"] == 50
        assert results[1]["would_have_cost_microusd"] == 100
        assert results[0]["tokens"] == {"input": 1000, "output": 500, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 1500}
        assert results[1]["tokens"] == {"input": 2000, "output": 1000, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 3000}

    def test_model_change_inside_session(self):
        """When model changes within a session, each attempt priced at its own model."""
        route1 = _make_route(id="route_1", native_id="openrouter/model-a", price_in_microusd=20000, price_out_microusd=60000)
        route2 = _make_route(id="route_2", native_id="openrouter/model-b", price_in_microusd=30000, price_out_microusd=90000)
        attempts = [
            _make_attempt(id="a1", session_id="sess_1", route_id="route_1", tokens_in=1000, tokens_out=500, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(id="a2", session_id="sess_1", route_id="route_2", tokens_in=3000, tokens_out=1500, started_at="2025-01-01T01:00:00+00:00"),
        ]
        results = calculate_incremental_costs(attempts, [route1, route2])
        # a1 at model-a rates: 50 microusd
        # a2 incremental at model-b rates: 2000*30000 + 1000*90000 = 60M + 90M = 150M / 1M = 150 microusd
        assert results[0]["would_have_cost_microusd"] == 50
        assert results[1]["would_have_cost_microusd"] == 150
        assert results[0]["model"] == "openrouter/model-a"
        assert results[1]["model"] == "openrouter/model-b"

    def test_job_with_two_sessions(self):
        """A job that continues across two separate sessions."""
        route = _make_route()
        attempts = [
            _make_attempt(id="a1", session_id="sess_1", tokens_in=1000, tokens_out=500, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(id="a2", session_id="sess_1", tokens_in=3000, tokens_out=1500, started_at="2025-01-01T01:00:00+00:00"),
            _make_attempt(id="a3", session_id="sess_2", tokens_in=500, tokens_out=250, started_at="2025-01-01T02:00:00+00:00"),
        ]
        results = calculate_incremental_costs(attempts, [route])
        # sess_1: a1=50, a2=100
        # sess_2: a3=whole=500*20000+250*60000=10M+15M=25M/1M=25
        assert results[0]["would_have_cost_microusd"] == 50
        assert results[1]["would_have_cost_microusd"] == 100
        assert results[2]["would_have_cost_microusd"] == 25

    def test_unpriced_model(self):
        """Model with no commercial rate returns unpriced."""
        route = _make_route(price_in_microusd=None, price_out_microusd=None, free=1)
        attempt = _make_attempt(tokens_in=1000, tokens_out=500)
        results = calculate_incremental_costs([attempt], [route])
        assert results[0]["would_have_cost_microusd"] is None
        assert results[0]["rate_kind"] == "unpriced"

    def test_missing_tokens(self):
        """Attempt with no token fields returns None tokens."""
        attempt = _make_attempt(tokens_in=None, tokens_out=None)
        route = _make_route()
        results = calculate_incremental_costs([attempt], [route])
        assert results[0]["tokens"] is None
        assert results[0]["would_have_cost_microusd"] is None

    def test_sum_matches_overall_total(self):
        """The sum of incremental costs must equal the cost of the final cumulative tokens."""
        route = _make_route()
        attempts = [
            _make_attempt(id="a1", session_id="sess_1", tokens_in=1000, tokens_out=500, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(id="a2", session_id="sess_1", tokens_in=3000, tokens_out=1500, started_at="2025-01-01T01:00:00+00:00"),
            _make_attempt(id="a3", session_id="sess_1", tokens_in=5000, tokens_out=2500, started_at="2025-01-01T02:00:00+00:00"),
        ]
        results = calculate_incremental_costs(attempts, [route])
        # Sum of incremental: 50 + 100 + 100 = 250
        # Final cumulative: 5000*20000 + 2500*60000 = 100M + 150M = 250M / 1M = 250
        total_incremental = sum(r["would_have_cost_microusd"] or 0 for r in results)
        assert total_incremental == 250

    def test_drop_then_grow(self):
        """Session drops, then grows again - each segment counted correctly."""
        route = _make_route()
        attempts = [
            _make_attempt(id="a1", session_id="sess_1", tokens_in=5000, tokens_out=2500, started_at="2025-01-01T00:00:00+00:00"),
            _make_attempt(id="a2", session_id="sess_1", tokens_in=1000, tokens_out=500, started_at="2025-01-01T01:00:00+00:00"),  # drop
            _make_attempt(id="a3", session_id="sess_1", tokens_in=3000, tokens_out=1500, started_at="2025-01-01T02:00:00+00:00"),  # grow from new baseline
        ]
        results = calculate_incremental_costs(attempts, [route])
        # a1: 5000,2500 -> 250
        # a2: drop -> whole 1000,500 -> 50
        # a3: incremental from 1000,500 to 3000,1500 -> 2000,1000 -> 100
        assert results[0]["would_have_cost_microusd"] == 250
        assert results[1]["would_have_cost_microusd"] == 50
        assert results[2]["would_have_cost_microusd"] == 100
        total = sum(r["would_have_cost_microusd"] or 0 for r in results)
        # Final cumulative is 3000,1500 = 150, but we count a1(250) + a2(50) + a3(100) = 400
        # This is correct because the session was reset - the work was done twice
        assert total == 400


class TestCostCalculationEdgeCases:
    """Edge cases for cost calculation."""

    def test_reasoning_tokens_priced_as_output(self):
        route = _make_route()
        attempt = _make_attempt(tokens_in=1000, tokens_out=500, tokens_reasoning=200)
        results = calculate_incremental_costs([attempt], [route])
        # reasoning priced at output rate
        # 1000*20000 + (500+200)*60000 = 20M + 42M = 62M / 1M = 62
        assert results[0]["would_have_cost_microusd"] == 62

    def test_cache_tokens_priced_separately(self):
        route = _make_route(price_cache_read_microusd=5000, price_cache_write_microusd=10000)
        attempt = _make_attempt(tokens_in=1000, tokens_out=500, tokens_cache_read=200, tokens_cache_write=100)
        results = calculate_incremental_costs([attempt], [route])
        # 1000*20000 + 500*60000 + 200*5000 + 100*10000 = 20M + 30M + 1M + 1M = 52M / 1M = 52
        assert results[0]["would_have_cost_microusd"] == 52

    def test_zero_tokens(self):
        route = _make_route()
        attempt = _make_attempt(tokens_in=0, tokens_out=0)
        results = calculate_incremental_costs([attempt], [route])
        assert results[0]["would_have_cost_microusd"] is None


class TestCostMicrousdField:
    """Tests for cost_microusd field being properly set."""

    def test_cost_microusd_for_paid_route(self):
        """cost_microusd should be set to computed cost for paid routes."""
        route = _make_route()  # free=0 by default, has prices -> paid
        routes = [route]
        rate_info = resolve_commercial_rates("openrouter/qwen3-30b-a3b", routes)
        representative = rate_info.get("representative")
        # Paid route should have a representative
        assert representative is not None, "Paid route should have a representative"
        tokens = {"input": 1000, "output": 500, "reasoning": 0, "cache_read": 0, "cache_write": 0}
        estimated_cost = calculate_cost_microusd(tokens, representative)
        # cost_microusd should equal estimated_cost for paid routes
        cost_microusd = estimated_cost if representative else 0
        assert cost_microusd == estimated_cost
        assert cost_microusd == 50  # 1000*20000 + 500*60000 = 50M / 1M = 50

    def test_cost_microusd_for_free_route(self):
        """cost_microusd should be 0 for free routes."""
        route = _make_route(free=1)  # explicitly free
        routes = [route]
        rate_info = resolve_commercial_rates("openrouter/qwen3-30b-a3b", routes)
        representative = rate_info.get("representative")
        # Free route should NOT have a representative
        assert representative is None, "Free route should not have a representative"
        tokens = {"input": 1000, "output": 500, "reasoning": 0, "cache_read": 0, "cache_write": 0}
        estimated_cost = calculate_cost_microusd(tokens, representative)
        # cost_microusd should be 0 for free routes
        cost_microusd = estimated_cost if representative else 0
        assert cost_microusd == 0
        assert representative is None


class TestCanonicalModelKey:
    """Tests for canonical_model_key to ensure pricing matches work."""

    def test_strips_provider_prefix(self):
        assert canonical_model_key("openrouter/qwen3-30b-a3b") == "qwen3-30b-a3b"
        # nvidia/ is a provider prefix, z-ai/ is an org prefix - both stripped
        assert canonical_model_key("nvidia/z-ai/glm-5.3-flash") == "glm-5.3-flash"

    def test_strips_org_prefix(self):
        assert canonical_model_key("deepseek-ai/deepseek-v3") == "deepseek-v3"
        assert canonical_model_key("qwen/qwen3-30b-a3b") == "qwen3-30b-a3b"

    def test_normalizes_colon(self):
        assert canonical_model_key("deepseek-v4.1-flash:1214") == "deepseek-v4.1-flash-1214"

    def test_strips_variant_suffixes(self):
        assert canonical_model_key("model:free") == "model"
        assert canonical_model_key("model-free") == "model"
        assert canonical_model_key("model:batch") == "model"


def _offer(native_id, price_in, price_out, cache_read=None):
    return {"id": native_id, "provider_id": native_id.split("/")[0], "native_id": native_id, "free": 0,
            "price_in_microusd": price_in, "price_out_microusd": price_out, "price_cache_read_microusd": cache_read}


@pytest.mark.parametrize(("free_name", "sold_as"), [
    ("nvidia/nvidia/nemotron-3.5-lightning-30b-a3b", "openrouter/nvidia/nemotron-3.5-lightning"),
    ("nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b", "huggingface/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"),
    ("alpaca-local/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S", "huggingface/Qwen/Qwen4-35B-A3B"),
])
def test_a_free_model_gets_the_price_of_the_same_model_under_another_name(free_name, sold_as):
    found = resolve_commercial_rates(free_name, [_offer(sold_as, 10, 20)])
    assert found["representative"]["native_id"] == sold_as


@pytest.mark.parametrize("other", ["openrouter/qwen/qwen3.5-9b", "openrouter/qwen/qwen3.5-coder-27b", "openrouter/qwen/qwen3.6"])
def test_another_size_or_another_model_lends_no_price(other):
    assert resolve_commercial_rates("nvidia/qwen/qwen3.5-27b", [_offer(other, 10, 20)])["representative"] is None


def test_text_read_before_is_never_free_when_no_price_is_listed():
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 1_000_000, "cache_write": 0}
    assert calculate_cost_microusd(tokens, _offer("a/b", 20_000, 150_000)) == 20_000
    assert calculate_cost_microusd(tokens, _offer("a/b", 20_000, 150_000, 5_000)) == 5_000


def _run(number, started, ended, read, route="free"):
    return {"id": number, "session_id": "s", "route_id": route, "started_at": started, "ended_at": ended,
            "tokens_in": 0, "tokens_out": 0, "tokens_reasoning": 0, "tokens_cache_read": read, "tokens_cache_write": 0}


def test_the_lowest_price_is_the_lowest_for_what_the_run_really_used():
    """The provider with the lower list price can cost four times as much for text read before."""
    routes = [{"id": "free", "provider_id": "nvidia", "native_id": "nvidia/m-1", "free": 1},
              _offer("huggingface/m-1", 100_000, 400_000, 80_000), _offer("openrouter/m-1", 150_000, 470_000, 20_000)]
    [cost] = calculate_incremental_costs([_run(1, "1", "2", 1_000_000)], routes)
    assert (cost["would_have_cost_microusd"], cost["rate_source"]) == (20_000, "openrouter/m-1")


def test_a_stuck_run_closed_late_does_not_count_the_session_twice():
    runs = [_run(1, "10:00", "10:10", 100), _run(2, "10:11", "12:00", 300), _run(3, "10:20", "10:30", 200)]
    costs = calculate_incremental_costs(runs, [])
    assert [c["tokens"]["total"] for c in costs] == [100, 100, 100]
