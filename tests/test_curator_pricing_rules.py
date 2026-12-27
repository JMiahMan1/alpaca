"""Pricing sync, token/cost accounting, and model detail API."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.catalog import (
    HttpResponse,
    discover_openrouter_public,
)
from curator.pricing import (
    calculate_cost_microusd,
    canonical_model_key,
    extract_session_tokens,
    family_model_key,
    parse_opencode_cost_microusd,
    parse_openrouter_price_microusd,
    resolve_commercial_rates,
)
from curator.server import create_app
from curator.store import Store, utc_now_iso
from tests.curator_fakes import FakeHarness, seed_probe_ok, seed_route


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def test_canonical_key_normalization():
    assert canonical_model_key("openrouter/deepseek/deepseek-v4.1-flash-1214:free") == "deepseek-v4.1-flash-1214"
    assert canonical_model_key("openrouter/qwen/qwen-3.5-9b:free") == "qwen-3.5-9b"
    assert canonical_model_key("deepseek-v4.1-flash:1214") == "deepseek-v4.1-flash-1214"
    assert canonical_model_key("~google/gemini-helium-latest") == "gemini-helium-latest"
    assert canonical_model_key("cloudflare-workers-ai/@cf/meta/llama-3.1-8b-instruct") == "llama-3.1-8b-instruct"
    assert canonical_model_key("nvidia/moonshotai/kimi-k3.1-pro") == "kimi-k3.1-pro"


def test_family_model_key_strips_snapshot_tags():
    assert family_model_key("deepseek-v4.1-flash-1214") == "deepseek-v4.1-flash"
    assert family_model_key("gemini-helium-latest") == "gemini-helium"
    assert family_model_key("model-20250101") == "model"
    assert family_model_key("model-preview") == "model"


def test_parse_opencode_cost_microusd_list_and_dict():
    cost = [{"input": 0.02, "output": 0.15, "cache": {"read": 0.01, "write": 0}}]
    parsed = parse_opencode_cost_microusd(cost)
    assert parsed["input"] == 20000
    assert parsed["output"] == 150000
    assert parsed["cache_read"] == 10000
    assert parsed["cache_write"] == 0

    parsed2 = parse_opencode_cost_microusd({"input": 0, "output": 0, "cache": {"read": 0, "write": 0}})
    assert parsed2["input"] == 0
    assert parsed2["output"] == 0
    assert parsed2["cache_read"] == 0


def test_parse_openrouter_price_microusd():
    # USD per token -> micro-USD per 1M tokens
    assert parse_openrouter_price_microusd("0.00000002") == 20000
    assert parse_openrouter_price_microusd(0) == 0
    assert parse_openrouter_price_microusd("-1") is None
    assert parse_openrouter_price_microusd("nope") is None
    assert parse_openrouter_price_microusd(None) is None


def test_resolve_commercial_rates_exact_family_and_unpriced():
    routes = [
        {"id": "r1", "provider_id": "openrouter", "native_id": "openrouter/qwen/qwen3-35b-a3b:free", "free": 1, "tombstoned": 0},
        {"id": "r2", "provider_id": "openrouter", "native_id": "openrouter/qwen/qwen3-35b-a3b", "free": 0, "tombstoned": 0,
         "price_in_microusd": 20000, "price_out_microusd": 150000, "price_cache_read_microusd": 10000, "price_cache_write_microusd": 0,
         "price_observed_at": "2026-01-01T00:00:00Z"},
        {"id": "r3", "provider_id": "nvidia", "native_id": "nvidia/qwen/qwen3-35b-a3b", "free": 0, "tombstoned": 0,
         "price_in_microusd": 30000, "price_out_microusd": 200000, "price_cache_read_microusd": None, "price_cache_write_microusd": None,
         "price_observed_at": "2026-01-01T00:00:00Z"},
    ]
    exact = resolve_commercial_rates("openrouter/qwen/qwen3-35b-a3b:free", routes)
    assert exact["rate_kind"] == "exact"
    assert exact["canonical_key"] == "qwen3-35b-a3b"
    assert exact["representative"]["provider_id"] == "openrouter"
    assert len(exact["paid_providers"]) == 2
    assert len(exact["free_providers"]) == 1

    # Family fallback when no exact paid match.
    routes2 = [
        {"id": "r1", "provider_id": "openrouter", "native_id": "openrouter/deepseek/deepseek-v4.1-flash-1214:free", "free": 1, "tombstoned": 0},
        {"id": "r2", "provider_id": "openrouter", "native_id": "openrouter/deepseek/deepseek-v4.1-flash-1017", "free": 0, "tombstoned": 0,
         "price_in_microusd": 20000, "price_out_microusd": 200000, "price_observed_at": "2026-01-01T00:00:00Z"},
    ]
    fam = resolve_commercial_rates("openrouter/deepseek/deepseek-v4.1-flash-1214:free", routes2)
    assert fam["rate_kind"] == "family"
    assert fam["representative"]["native_id"] == "openrouter/deepseek/deepseek-v4.1-flash-1017"

    # Unpriced
    routes3 = [
        {"id": "r1", "provider_id": "opencode", "native_id": "opencode/some-model-free", "free": 1, "tombstoned": 0},
    ]
    unpriced = resolve_commercial_rates("opencode/some-model-free", routes3)
    assert unpriced["rate_kind"] == "unpriced"
    assert unpriced["representative"] is None
    assert len(unpriced["free_providers"]) == 1


def test_calculate_cost_microusd_math():
    tokens = {"input": 1000, "output": 500, "reasoning": 100, "cache_read": 2000, "cache_write": 0}
    rate = {"price_in_microusd": 20000, "price_out_microusd": 150000, "price_cache_read_microusd": 10000, "price_cache_write_microusd": 5000}
    # (1000*20000 + (500+100)*150000 + 2000*10000 + 0*5000) / 1_000_000
    # = (20_000_000 + 90_000_000 + 20_000_000 + 0) / 1_000_000 = 130
    assert calculate_cost_microusd(tokens, rate) == 130
    assert calculate_cost_microusd(tokens, None) is None
    assert calculate_cost_microusd({"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}, rate) is None


def test_extract_session_tokens_shapes():
    detail = {"data": {"tokens": {"input": 96589, "output": 4396, "reasoning": 5690, "cache": {"read": 359040, "write": 0}}}}
    assert extract_session_tokens(detail) == {
        "input": 96589, "output": 4396, "reasoning": 5690, "cache_read": 359040, "cache_write": 0,
        "total": 465715,
    }
    # top-level
    detail2 = {"tokens": {"input": 1, "output": 2, "reasoning": 3, "cache": {"read": 4, "write": 5}}}
    assert extract_session_tokens(detail2)["cache_write"] == 5
    assert extract_session_tokens({}) is None
    assert extract_session_tokens(None) is None


def test_discover_openrouter_public_parses_and_is_failure_tolerant():
    payload = {
        "data": [
            {
                "id": "qwen/qwen3-35b-a3b:free",
                "name": "Qwen 3 35B A3B",
                "description": "desc",
                "context_length": 131072,
                "top_provider": {"max_completion_tokens": 8192},
                "pricing": {"prompt": "0", "completion": "0", "input_cache_read": "0", "input_cache_write": "0"},
                "architecture": {"modality": "text->text"},
                "supported_parameters": ["tools", "temperature"],
                "created": 1700000000,
            },
            {
                "id": "deepseek/deepseek-v4.1-flash",
                "name": "DeepSeek V4.1 Flash",
                "context_length": 64000,
                "pricing": {"prompt": "0.00000002", "completion": "0.00000015", "input_cache_read": "-1"},
            },
        ]
    }

    def fake_get(url, headers=None, timeout=20.0):
        return HttpResponse(200, json.dumps(payload), {})

    routes, report = discover_openrouter_public(fake_get)
    assert report.errors == []
    assert report.count == 2
    by_id = {r.native_id: r for r in routes}
    free = by_id["openrouter/qwen/qwen3-35b-a3b:free"]
    assert free.free is True
    assert free.price_in_microusd == 0
    assert free.price_out_microusd == 0
    card = json.loads(free.card_json)
    assert card["name"] == "Qwen 3 35B A3B"
    assert card["source"] == "openrouter"
    assert card["context_tokens"] == 131072
    assert card["output_tokens"] == 8192

    paid = by_id["openrouter/deepseek/deepseek-v4.1-flash"]
    assert paid.free is False
    assert paid.price_in_microusd == 20000
    assert paid.price_out_microusd == 150000
    assert paid.price_cache_read_microusd is None  # -1 treated as None

    # failure tolerant
    def boom(url, headers=None, timeout=20.0):
        raise RuntimeError("nope")
    routes2, report2 = discover_openrouter_public(boom)
    assert routes2 == []
    assert report2.errors


def test_refresh_catalog_does_not_call_openrouter_public_when_hermetic(store, tmp_path, monkeypatch):
    # Ensure hermetic refresh path does not do network.
    called = {"n": 0}

    def fake_public(http_get, *, url="https://openrouter.ai/api/v1/models"):
        called["n"] += 1
        return [], type("R", (), {"source": "openrouter_public", "count": 0, "errors": [], "observed_at": ""})()

    monkeypatch.setattr("curator.catalog.discover_openrouter_public", fake_public)
    monkeypatch.setenv("CURATOR_NO_ONLINE", "1")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    # engines passed => hermetic/local-only per brief
    api.refresh_catalog(engines=[("main", "http://127.0.0.1:1")])
    assert called["n"] == 0
    # also when NO_ONLINE is set without engines
    api.refresh_catalog()
    assert called["n"] == 0


def test_api_jobs_cost_fields_and_summary(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    harness = FakeHarness(worktree=str(tmp_path))
    api = CuratorAPI(store, harness=harness)
    app = create_app(api)
    client = TestClient(app)

    # Seed routes: free route and paid equivalent
    free_native = "openrouter/qwen/qwen3-35b-a3b:free"
    paid_native = "openrouter/qwen/qwen3-35b-a3b"
    seed_route(store, "rfree", provider_id="openrouter", native_id=free_native, free=1, access_type="api")
    seed_route(store, "rpaid", provider_id="openrouter", native_id=paid_native, free=0, access_type="api",
               price_in_microusd=20000, price_out_microusd=150000, price_cache_read_microusd=10000,
               price_observed_at=utc_now_iso())
    seed_probe_ok(store, "rfree")

    # Create job and attempt with tokens
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority, lane, focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at, supervisor_version, supervisor_hash, requested_model, min_context, needs_vision, small_fix, owner_scope, harness, title)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("job_1", "local", str(tmp_path), "", 1, None, "private", "backend_agentic", 3, 3, 0, "done",
         "/tmp/brief.md", "sha", "test", now, now, "v", "h", None, None, 0, 0, None, "opencode", "t"),
    )
    store.execute(
        "INSERT INTO attempts (id, job_id, selection_id, route_id, account_id, org, attempt_number, transport_retry, stall_restart, session_id, process_group, fencing_token, started_at, ended_at, exit_code, error_class, result_class, cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write, estimated_cost_microusd, estimated_cost_source, estimated_rate_kind)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("att_1", "job_1", None, "rfree", None, None, 1, 0, 0, "ses_1", None, None, now, now, 0, None, "finished", 0,
         1000, 500, 100, 2000, 0, None, None, None),
    )

    r = client.get("/api/jobs")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 1
    job = body["jobs"][0]
    assert job["tokens"]["total"] == 3600
    assert job["actual_cost_usd"] == 0.0
    # dynamic computation should produce would_have_cost_usd
    assert job["would_have_cost_usd"] is not None
    assert job["would_have_cost_usd"] > 0
    assert job["would_have_cost_rate_kind"] in ("exact", "family")
    assert job["attempt_costs"][0]["tokens"]["input"] == 1000
    # The total of all jobs is worked out in the background: the first answer does not wait for it.
    until = time.monotonic() + 10
    while (cost := client.get("/api/jobs").json()["summary"]["cost"])["total_tokens"]["total"] == 0:
        assert time.monotonic() < until, "the total never arrived"
        time.sleep(0.02)
    assert cost["total_tokens"]["total"] == 3600
    assert cost["total_would_have_cost_usd"] > 0


def test_pricing_and_model_detail_endpoints(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    harness = FakeHarness(worktree=str(tmp_path))
    api = CuratorAPI(store, harness=harness)
    app = create_app(api)
    client = TestClient(app)

    free_native = "openrouter/qwen/qwen3-35b-a3b:free"
    paid_native = "openrouter/qwen/qwen3-35b-a3b"
    card = json.dumps({
        "name": "Qwen 3 35B A3B",
        "description": "A model",
        "context_tokens": 131072,
        "output_tokens": 8192,
        "capabilities": {"tools": True, "vision": False},
        "source": "openrouter",
    }, sort_keys=True)
    seed_route(store, "rfree", provider_id="openrouter", native_id=free_native, free=1, access_type="api", card_json=card, context_tokens=131072)
    seed_route(store, "rpaid", provider_id="openrouter", native_id=paid_native, free=0, access_type="api",
               price_in_microusd=20000, price_out_microusd=150000, price_cache_read_microusd=10000,
               price_observed_at=utc_now_iso(), card_json=card, context_tokens=131072)
    seed_probe_ok(store, "rfree")

    # pricing
    r = client.get("/api/pricing")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 1
    model = next(m for m in body["models"] if m["canonical_key"] == "qwen3-35b-a3b")
    assert model["cheapest_paid"]["provider_id"] == "openrouter"
    assert any(p["native_id"] == free_native for p in model["free_providers"])
    assert any(p["native_id"] == paid_native for p in model["paid_providers"])

    # model detail
    r = client.get("/api/models/detail", params={"model": free_native})
    assert r.status_code == 200
    detail = r.json()
    assert detail["model_card"]["canonical_key"] == "qwen3-35b-a3b"
    assert detail["model_card"]["name"] == "Qwen 3 35B A3B"
    assert detail["model_card"]["cheapest_paid"]["provider_id"] == "openrouter"
    assert isinstance(detail["live_usage"]["probes"], list)
    assert detail["live_usage"]["attempts_total"] == 0
    assert isinstance(detail["comparison"], list)
    assert any(row["aspect"] == "pricing" for row in detail["comparison"])
    assert any(row["aspect"] == "context_window" for row in detail["comparison"])

    # 404
    r = client.get("/api/models/detail", params={"model": "nope/not-real"})
    assert r.status_code == 404





def test_web_proxy_allowlist_for_pricing_and_model_detail():
    # Avoid importing the full Flask app; validate the allowlist source directly.
    import re
    from pathlib import Path

    source = Path("web/app.py").read_text(encoding="utf-8")

    # GET allowlist includes pricing and models/detail
    assert re.search(r"_CURATOR_GET\s*=.*pricing", source, re.S)
    assert re.search(r"_CURATOR_GET\s*=.*models/detail", source, re.S)

    # Model query param is validated safely (alnum + /_.:-@~+, max 200 chars, no traversal)
    m = re.search(r'_CURATOR_MODEL_RE\s*=\s*re\.compile\((r?"[^"]+")\)', source)
    assert m, "could not find _CURATOR_MODEL_RE"
    model_re = re.compile(eval(m.group(1)))
    assert model_re.fullmatch("openrouter/qwen/qwen3.5-9b:free")
    assert model_re.fullmatch("~google/gemini-helium-latest")
    assert not model_re.fullmatch("foo bar")
    assert not model_re.fullmatch("a" * 201)

    # proxy forwards model param for models/detail and blocks traversal
    assert 'sub == "models/detail"' in source
    assert 'params["model"] = model' in source
    assert '".." not in model' in source
