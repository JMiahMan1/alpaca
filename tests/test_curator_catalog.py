"""Catalog: discovery union, exact native IDs, tombstones, local routes."""

from __future__ import annotations

import json

from curator.catalog import (
    Catalog,
    DiscoveredRoute,
    discover_local,
    is_paid,
    parse_native_id,
    route_from_native,
)
from curator.harness import CommandResult
from curator.store import Store
from tests.curator_fakes import FakeHarness, FakeHttpResponse, FakeOnlineProvider


def test_native_id_prefix_maps_to_adapter_and_provider():
    assert parse_native_id("opencode/deepseek-v4.1-flash-free") == ("opencode_cli", "opencode", "deepseek-v4.1-flash-free")
    assert parse_native_id("nvidia/z-ai/glm-5.3-flash") == ("nvidia_nim", "nvidia", "z-ai/glm-5.3-flash")
    assert parse_native_id("openrouter/recursive/flint-v1.0:free") == (
        "openrouter_api",
        "openrouter",
        "recursive/flint-v1.0:free",
    )
    assert parse_native_id("cline-pass/cline-pass/deepseek-v4.1-flash-1017") == (
        "cline_pass_api",
        "cline_pass",
        "cline-pass/deepseek-v4.1-flash-1017",
    )


def test_paid_test_matches_the_reference_runner():
    assert is_paid("cline-pass/cline-pass/deepseek-v4.1-flash-1017")
    assert is_paid("openrouter/deepseek/deepseek-v4.1-flash-1017")
    assert not is_paid("openrouter/recursive/flint-v1.0:free")
    assert not is_paid("opencode/deepseek-v4.1-flash-free")
    assert not is_paid("nvidia/moonshotai/kimi-k3.1-pro")
    assert not is_paid("orcarouter/z-ai/glm-5.3-flash-free")


def test_route_ids_are_stable_and_opaque(tmp_path):
    store = Store(tmp_path / "curator.db")
    catalog = Catalog(store)
    first = route_from_native("opencode/flint-40b-free", context_tokens=131072, context_provenance="reported")
    second = route_from_native("opencode/flint-40b-free", context_tokens=262144, context_provenance="reported")
    assert first.route_id == second.route_id
    counts = catalog.reconcile([first])
    assert counts["inserted"] == 1
    counts = catalog.reconcile([second])
    assert counts["updated"] == 1 and counts["inserted"] == 0
    rows = store.fetchall("SELECT context_tokens FROM routes WHERE native_id='opencode/flint-40b-free'")
    assert rows[0]["context_tokens"] == 262144
    store.close()


def test_reconcile_tombstones_disappeared_routes_and_keeps_history(tmp_path):
    store = Store(tmp_path / "curator.db")
    catalog = Catalog(store)
    keep = route_from_native("opencode/deepseek-v4.1-flash-free", context_tokens=131072, context_provenance="reported")
    gone = route_from_native("orcarouter/z-ai/glm-5.3-flash-free", context_tokens=131072, context_provenance="reported")
    catalog.reconcile([keep, gone])
    counts = catalog.reconcile([keep])
    assert counts["tombstoned"] == 1
    live = catalog.routes()
    assert [row["native_id"] for row in live] == ["opencode/deepseek-v4.1-flash-free"]
    history = catalog.routes(include_tombstoned=True)
    assert len(history) == 2  # tombstoned, not deleted
    store.close()


def test_discover_opencode_keeps_exact_native_ids(tmp_path):
    store = Store(tmp_path / "curator.db")
    harness = FakeHarness()
    harness.api_data = {"data": [{"id": "opencode/deepseek-v4.1-flash-free", "context": 131072}]}
    routes, source = _discover(harness)
    assert source.count >= 1
    native_ids = [route.native_id for route in routes]
    assert "opencode/deepseek-v4.1-flash-free" in native_ids
    assert routes[0].provider == "opencode" and routes[0].adapter == "opencode_cli"
    store.close()


def _discover(harness):
    from curator.catalog import discover_opencode

    return discover_opencode(harness, cwd="/tmp", retry_delay=0)


def _v2_row(
    provider, model, *, cost_in=0, cost_out=0, context=131072, inputs=("text",), tools=True, enabled=True, base_url=""
):
    return {
        "settings": {"baseURL": base_url} if base_url else {},
        "id": model,
        "modelID": model,
        "providerID": provider,
        "name": model,
        "enabled": enabled,
        "capabilities": {"tools": tools, "input": list(inputs), "output": ["text"]},
        "cost": [{"input": cost_in, "output": cost_out, "cache": {"read": 0, "write": 0}}],
        "limit": {"context": context, "output": 8192},
    }


def test_discover_opencode_reads_the_v2_catalog_shape():
    harness = FakeHarness()
    harness.api_data = {
        "data": [
            _v2_row("opencode", "deepseek-v4.1-flash-free", context=1048576, inputs=("text", "image")),
            _v2_row("openrouter", "deepseek/deepseek-v4:free"),
            _v2_row("opencode", "old-model", enabled=False),
        ]
    }
    routes, source = _discover(harness)
    by_id = {route.native_id: route for route in routes}
    assert set(by_id) == {"opencode/deepseek-v4.1-flash-free", "openrouter/deepseek/deepseek-v4:free"}
    zen = by_id["opencode/deepseek-v4.1-flash-free"]
    assert zen.provider == "opencode" and zen.free
    assert zen.context_tokens == 1048576 and zen.output_tokens == 8192 and zen.vision
    assert by_id["openrouter/deepseek/deepseek-v4:free"].provider == "openrouter"
    assert source.count == 2


def test_a_priced_opencode_model_is_never_free():
    harness = FakeHarness()
    harness.api_data = {
        "data": [
            _v2_row("opencode", "claude-opus-5-5", cost_in=5, cost_out=25),
            _v2_row("nvidia", "some-model", cost_in=0.1),
            _v2_row("opencode", "big-pickle"),
        ]
    }
    routes, _ = _discover(harness)
    free = {route.native_id: route.free for route in routes}
    assert free == {"opencode/claude-opus-5-5": False, "nvidia/some-model": False, "opencode/big-pickle": True}


def test_discover_opencode_reads_again_when_a_cold_service_answers_empty():
    from curator.catalog import discover_opencode

    harness = FakeHarness()
    answers = [{"location": {}, "data": []}, {"data": [_v2_row("opencode", "big-pickle")]}]
    harness.api_get = lambda path, *, cwd: answers.pop(0)
    slept = []
    routes, source = discover_opencode(harness, cwd="/tmp", retry_delay=5.0, sleep=slept.append)
    assert slept == [5.0]
    assert [route.native_id for route in routes] == ["opencode/big-pickle"]
    assert source.errors == []


def test_local_discovery_is_first_class_and_never_off_box(tmp_path, monkeypatch):
    store = Store(tmp_path / "curator.db")
    catalog = Catalog(store)

    def http_get(url, headers=None, timeout=0.0):
        if url.endswith("/v1/models"):
            return FakeHttpResponse(200, json.dumps({"data": [{"id": "qwen3-30b--q4_k_m"}]}), {})
        if url.endswith("/models"):
            return FakeHttpResponse(
                200, json.dumps([{"id": "qwen3-30b--q4_k_m", "meta": {"n_ctx": 32768}}]), {}
            )
        if url.endswith("/props"):
            return FakeHttpResponse(200, json.dumps({"n_ctx": 32768}), {})
        return FakeHttpResponse(0, "", {})

    routes, report = discover_local(http_get, proxy_base_url="http://127.0.0.1:11434",
                                    engines=(("main", "http://127.0.0.1:8080"),))
    assert report.count == 1
    route = routes[0]
    assert route.native_id == "alpaca-local/qwen3-30b--q4_k_m"  # OpenCode-native prefixed reference
    assert route.free and route.is_local and route.privacy_class == "local"
    assert route.context_tokens == 32768 and route.context_provenance == "measured"
    counts = catalog.reconcile(routes)
    assert counts["inserted"] == 1
    stored = catalog.routes()[0]
    assert stored["privacy_class"] == "local" and stored["free"]
    store.close()


def test_local_discovery_reports_an_unreachable_proxy_without_losing_routes(tmp_path):
    store = Store(tmp_path / "curator.db")
    catalog = Catalog(store)
    hosted = route_from_native("opencode/flint-40b-free", context_tokens=131072, context_provenance="reported")
    catalog.reconcile([hosted])

    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(0, "connection refused", {})

    routes, report = discover_local(http_get)
    assert routes == []
    assert any("proxy /v1/models returned 0" in error for error in report.errors)
    live = catalog.routes()
    assert [row["native_id"] for row in live] == ["opencode/flint-40b-free"]
    # Discovery never tombstones on failure: only a reconcile without a route does.
    store.close()


def test_catalog_refresh_unions_every_source(tmp_path):
    store = Store(tmp_path / "curator.db")
    catalog = Catalog(store)
    harness = FakeHarness()

    def online_factory():
        return FakeOnlineProvider(
            [{"name": "openrouter/recursive/flint-v1.0:free", "provider": "openrouter", "free": True,
              "context_length": 65536}]
        )

    def http_get(url, headers=None, timeout=0.0):
        if url.endswith("/v1/models"):
            return FakeHttpResponse(200, json.dumps({"data": [{"id": "qwen3-30b--q4_k_m"}]}), {})
        return FakeHttpResponse(200, json.dumps({"n_ctx": 32768}), {})


    report = catalog.refresh(opencode_client=harness, opencode_cwd="/tmp",
                             online_provider_factory=online_factory, http_get=http_get)
    assert report.routes >= 3
    native_ids = {row["native_id"] for row in catalog.routes()}
    assert "opencode/deepseek-v4.1-flash-free" in native_ids
    assert "openrouter/recursive/flint-v1.0:free" in native_ids
    assert "alpaca-local/qwen3-30b--q4_k_m" in native_ids
    sources = {item.source for item in report.sources}
    assert {"opencode", "online_providers", "local"} <= sources
    store.close()


def test_route_from_native_marks_paid_and_free():
    free = route_from_native("opencode/deepseek-v4.1-flash-free", context_tokens=131072,
                            context_provenance="reported")
    paid = route_from_native("openrouter/deepseek/deepseek-v4.1-flash-1017",
                             context_tokens=131072, context_provenance="reported")
    assert free.free and not paid.free
    assert free.provider == "opencode" and paid.provider == "openrouter"


def test_vision_flag_from_native_id():
    vision = route_from_native("nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert vision.vision
    assert not route_from_native("opencode/flint-40b-free").vision


def test_command_result_shape_used_by_probes():
    result = CommandResult(["opencode", "run"], 0, "OK\n", "")
    assert result.returncode == 0
    assert "OK" in result.output


def test_opencode_providers_on_the_lan_are_not_hosted_routes():
    from curator.catalog import _route_from_opencode_entry

    lan = [
        _v2_row("local-server", "qwen3", base_url="http://localhost:11434/v1"),
        _v2_row("box", "qwen3", base_url="http://192.168.2.43:11434/v1"),
        _v2_row("nas", "qwen3", base_url="http://nas.local:8080/v1"),
    ]
    assert [_route_from_opencode_entry(row) for row in lan] == [None, None, None]
    home = _v2_row("jarvis-server", "qwen3", base_url="https://jarvis.example.com:11435/v1")
    assert _route_from_opencode_entry(home, skip_providers=frozenset({"jarvis-server"})) is None
    assert _route_from_opencode_entry(home, skip_providers=frozenset()) is not None
    hosted = _v2_row("opencode", "big-pickle", base_url="https://opencode.ai/inference/openai/v1")
    assert _route_from_opencode_entry(hosted).native_id == "opencode/big-pickle"


def test_private_provider_is_excluded_unless_allowlisted(monkeypatch):
    from curator.catalog import _route_from_opencode_entry

    monkeypatch.delenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", raising=False)
    duck = _v2_row("duckai", "gpt-6-luna", base_url="http://172.18.0.1:18081/v1")
    freepi = _v2_row("freepi", "some-model", base_url="https://inference.freepi.ai/v1")
    assert _route_from_opencode_entry(duck) is None
    assert _route_from_opencode_entry(freepi).native_id == "freepi/some-model"


def test_allowlisted_private_provider_is_discovered_with_hosted_privacy(monkeypatch):
    from curator.catalog import _route_from_opencode_entry

    monkeypatch.setenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", "duckai")
    duck = _v2_row("duckai", "gpt-6-luna", base_url="http://172.18.0.1:18081/v1")
    no_tools = _v2_row("duckai", "toolless", tools=False, base_url="http://172.18.0.1:18081/v1")
    other = _v2_row("sneaky-box", "qwen3", base_url="http://192.168.2.43:11434/v1")
    route = _route_from_opencode_entry(duck)
    assert route is not None
    assert route.native_id == "duckai/gpt-6-luna"
    # The OpenCode adapter/provider convention is unchanged for allowed rows.
    assert route.adapter == "opencode_cli" and route.provider == "opencode"
    assert route.free and route.tool_support
    # The privacy class stays hosted: only dev/hosted policy jobs may select it.
    assert route.privacy_class == "hosted" and not route.is_local
    assert not _route_from_opencode_entry(no_tools).tool_support
    assert _route_from_opencode_entry(other) is None


def test_discover_opencode_reads_the_allowlist_at_discovery_time(monkeypatch):
    from curator.catalog import discover_opencode

    # The env is set only now, long after the module was imported: the
    # allowlist must be read at discovery time, not cached at import.
    monkeypatch.setenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", "duckai")
    harness = FakeHarness()
    harness.api_data = {
        "data": [
            _v2_row("duckai", "gpt-6-luna", base_url="http://172.18.0.1:18081/v1"),
            _v2_row("box", "qwen3", base_url="http://192.168.2.43:11434/v1"),
        ]
    }
    routes, source = discover_opencode(harness, cwd="/tmp", retry_delay=0)
    assert [route.native_id for route in routes] == ["duckai/gpt-6-luna"]
    assert source.errors == []


def test_allowlist_entries_are_trimmed_case_insensitive_and_ignore_blanks(monkeypatch):
    from curator.catalog import _route_from_opencode_entry

    monkeypatch.setenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", " DuckAI ,, other-box ")
    duck = _v2_row("duckai", "gpt-6-luna", base_url="http://172.18.0.1:18081/v1")
    other = _v2_row("other-box", "m", base_url="http://10.0.0.5:8080/v1")
    assert _route_from_opencode_entry(duck) is not None
    assert _route_from_opencode_entry(other) is not None


def test_skip_provider_wins_over_the_allowlist(monkeypatch):
    from curator.catalog import _route_from_opencode_entry

    monkeypatch.setenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", "duckai")
    duck = _v2_row("duckai", "gpt-6-luna", base_url="http://172.18.0.1:18081/v1")
    assert _route_from_opencode_entry(duck, skip_providers=frozenset({"duckai"})) is None
    assert _route_from_opencode_entry(duck, skip_providers=frozenset()) is not None


def test_loopback_and_local_hostnames_stay_blocked_unless_allowlisted(monkeypatch):
    from curator.catalog import _route_from_opencode_entry

    monkeypatch.delenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", raising=False)
    rows = [
        ("loop", "http://127.0.0.1:18081/v1"),
        ("localhost", "http://localhost:11434/v1"),
        ("nas", "http://nas.local:8080/v1"),
        ("box", "http://box.lan:8080/v1"),
        ("svc", "http://svc.internal:8080/v1"),
        ("docker", "http://host.docker.internal:11434/v1"),
    ]
    for provider, url in rows:
        assert _route_from_opencode_entry(_v2_row(provider, "m", base_url=url)) is None, url
    # The allowlist opens exactly the listed providers, loopback included.
    monkeypatch.setenv("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", "loop,nas")
    assert _route_from_opencode_entry(_v2_row("loop", "m", base_url="http://127.0.0.1:18081/v1")) is not None
    assert _route_from_opencode_entry(_v2_row("nas", "m", base_url="http://nas.local:8080/v1")) is not None
    assert _route_from_opencode_entry(_v2_row("localhost", "m", base_url="http://localhost:11434/v1")) is None
    assert _route_from_opencode_entry(_v2_row("docker", "m", base_url="http://host.docker.internal:11434/v1")) is None


def test_local_discovery_uses_per_model_context_from_models(tmp_path):
    store = Store(tmp_path / "curator.db")

    def http_get(url, headers=None, timeout=0.0):
        if url.endswith("/v1/models"):
            return FakeHttpResponse(
                200,
                json.dumps(
                    {
                        "data": [
                            {"id": "Qwen4-35B-A3B-UD-Q4_K_XL"},
                            {"id": "qwen3-30b--q4_k_m"},
                        ]
                    }
                ),
                {},
            )
        if url.endswith("/models"):
            return FakeHttpResponse(
                200,
                json.dumps(
                    [
                        {"id": "Qwen4-35B-A3B-UD-Q4_K_XL", "meta": {"n_ctx": 65536}},
                        {"id": "qwen3-30b--q4_k_m", "meta": {"n_ctx": 32768}},
                    ]
                ),
                {},
            )
        return FakeHttpResponse(200, json.dumps({"n_ctx": 99999}), {})

    routes, report = discover_local(
        http_get, proxy_base_url="http://host.docker.internal:11434",
        engines=(("main", "http://127.0.0.1:8080"),),
    )
    assert report.count == 2
    by_id = {route.native_id: route for route in routes}
    qwen4 = by_id["alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"]
    assert qwen4.context_tokens == 65536 and qwen4.context_provenance == "measured"
    assert qwen4.display_name == "Qwen4-35B-A3B-UD-Q4_K_XL"
    assert qwen4.family == "Qwen4-35B-A3B-UD-Q4_K_XL"
    qwen3 = by_id["alpaca-local/qwen3-30b--q4_k_m"]
    assert qwen3.context_tokens == 32768
    catalog = Catalog(store)
    counts = catalog.reconcile(routes)
    assert counts["inserted"] == 2
    stored = {row["native_id"]: row for row in catalog.routes()}
    assert stored["alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"]["context_tokens"] == 65536
    store.close()


def test_a_picture_model_is_no_route_for_text_work():
    models = [
        {"id": "coder", "alpaca": {"capabilities": ["completion"]}},
        {"id": "says-nothing"},
        {"id": "painter", "alpaca": {"type": "image", "capabilities": ["image_generation"]}},
    ]

    def http_get(url, timeout=0.0, **_kw):
        if url.endswith("/v1/models"):
            return FakeHttpResponse(200, json.dumps({"data": models}), {})
        return FakeHttpResponse(0, "", {})

    routes, _report = discover_local(http_get)
    assert [r.native_id for r in routes] == ["alpaca-local/coder", "alpaca-local/says-nothing"]


def test_local_discovery_falls_back_to_props_global_ctx_when_models_missing(tmp_path):
    store = Store(tmp_path / "curator.db")

    def http_get(url, headers=None, timeout=0.0):
        if url.endswith("/v1/models"):
            return FakeHttpResponse(200, json.dumps({"data": [{"id": "Qwen4-35B-A3B-UD-Q4_K_XL"}]}), {})
        if url.endswith("/models"):
            return FakeHttpResponse(404, "not found", {})
        return FakeHttpResponse(200, json.dumps({"n_ctx": 65536}), {})

    routes, _ = discover_local(http_get, proxy_base_url="http://127.0.0.1:11434")
    assert routes[0].context_tokens == 65536
    assert routes[0].context_provenance == "reported"
    assert routes[0].native_id == "alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"
    store.close()


def test_engine_ctx_matches_latest_suffixed_id(tmp_path):
    store = Store(tmp_path / "curator.db")

    def http_get(url, headers=None, timeout=0.0):
        if url.endswith("/v1/models"):
            return FakeHttpResponse(
                200,
                json.dumps(
                    {
                        "data": [
                            {"id": "Qwen4-35B-A3B-UD-Q4_K_XL"},
                            {"id": "inkling-2-mini:nvfp4"},
                        ]
                    }
                ),
                {},
            )
        if url.endswith("/models"):
            # llama-server reports '...--latest' and '...--nvfp4' ids.
            return FakeHttpResponse(
                200,
                json.dumps(
                    [
                        {"id": "Qwen4-35B-A3B-UD-Q4_K_XL--latest", "meta": {"n_ctx": 65536}},
                        {"id": "inkling-2-mini--nvfp4", "meta": {"n_ctx": 8192}},
                    ]
                ),
                {},
            )
        return FakeHttpResponse(200, json.dumps({"n_ctx": 99999}), {})

    routes, report = discover_local(
        http_get, proxy_base_url="http://host.docker.internal:11434",
        engines=(("main", "http://127.0.0.1:8080"),),
    )
    assert report.count == 2
    by_id = {route.native_id: route for route in routes}
    qwen4 = by_id["alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"]
    assert qwen4.context_tokens == 65536 and qwen4.context_provenance == "measured"
    inkling = by_id["alpaca-local/inkling-2-mini:nvfp4"]
    assert inkling.context_tokens == 8192 and inkling.context_provenance == "measured"
    store.close()


def test_engine_ctx_registers_aliases_case_insensitively(tmp_path):
    from curator.catalog import _engine_ctx

    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(
            200,
            json.dumps([{"id": "Qwen4-35B-A3B-UD-Q4_K_XL--latest", "meta": {"n_ctx": 65536}}]),
            {},
        )

    per_model, _ = _engine_ctx(http_get, "http://127.0.0.1:8080")
    # Exact id, --latest stripped, and the lowercase fallback all resolve.
    assert per_model["Qwen4-35B-A3B-UD-Q4_K_XL--latest"] == 65536
    assert per_model["Qwen4-35B-A3B-UD-Q4_K_XL"] == 65536
    assert per_model["qwen4-35b-a3b-ud-q4_k_xl"] == 65536


def test_engine_ctx_registers_dash_to_colon_alias(tmp_path):
    from curator.catalog import _engine_ctx

    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(
            200,
            json.dumps([{"id": "inkling-2-mini--nvfp4", "meta": {"n_ctx": 8192}}]),
            {},
        )

    per_model, _ = _engine_ctx(http_get, "http://127.0.0.1:8080")
    assert per_model["inkling-2-mini--nvfp4"] == 8192
    assert per_model["inkling-2-mini:nvfp4"] == 8192


def test_prefixed_local_route_tombstones_stale_bare_route(tmp_path):
    store = Store(tmp_path / "curator.db")
    catalog = Catalog(store)

    # An old broken bare local_proxy route (no alpaca-local/ prefix).
    bare = DiscoveredRoute(
        adapter="local_proxy",
        provider="local_proxy",
        native_id="qwen3-30b--q4_k_m",
        free=True,
        access_type="local",
        display_name="qwen3-30b--q4_k_m",
        family="qwen3-30b--q4_k_m",
        context_tokens=32768,
        context_provenance="reported",
        privacy_class="local",
    )
    catalog.reconcile([bare])
    assert [row["native_id"] for row in catalog.routes()] == ["qwen3-30b--q4_k_m"]

    # A refresh now discovers the prefixed twin: the bare route is tombstoned.
    refreshed = DiscoveredRoute(
        adapter="local_proxy",
        provider="local_proxy",
        native_id="alpaca-local/qwen3-30b--q4_k_m",
        free=True,
        access_type="local",
        display_name="qwen3-30b--q4_k_m",
        family="qwen3-30b--q4_k_m",
        context_tokens=32768,
        context_provenance="measured",
        privacy_class="local",
    )
    counts = catalog.reconcile([refreshed])
    assert counts["tombstoned"] == 1
    live = catalog.routes()
    assert [row["native_id"] for row in live] == ["alpaca-local/qwen3-30b--q4_k_m"]
    history = catalog.routes(include_tombstoned=True)
    assert len(history) == 2  # tombstoned, not deleted
    tombstoned = [row for row in history if row["tombstoned"] == 1]
    assert [row["native_id"] for row in tombstoned] == ["qwen3-30b--q4_k_m"]
    store.close()


def test_engine_ctx_unwraps_the_llama_server_data_envelope():
    """Real llama-server /models returns {'data': [...]}; _engine_ctx unwraps it."""
    from curator.catalog import _engine_ctx

    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(
            200,
            json.dumps(
                {
                    "data": [
                        {
                            "id": "Qwen4-35B-A3B-UD-Q4_K_XL--latest",
                            "meta": {"n_ctx": 65536},
                            "status": {"args": {"ctx_size": 65536}},
                        }
                    ]
                }
            ),
            {},
        )

    per_model, _ = _engine_ctx(http_get, "http://127.0.0.1:8080")
    assert per_model["Qwen4-35B-A3B-UD-Q4_K_XL--latest"] == 65536


def test_engine_ctx_raw_list_shape_still_works():
    """A raw [...] /models payload is still handled."""
    from curator.catalog import _engine_ctx

    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(
            200,
            json.dumps([{"id": "Qwen4-35B-A3B-UD-Q4_K_XL--latest", "meta": {"n_ctx": 65536}}]),
            {},
        )

    per_model, _ = _engine_ctx(http_get, "http://127.0.0.1:8080")
    assert per_model["Qwen4-35B-A3B-UD-Q4_K_XL--latest"] == 65536


def test_engine_ctx_ctx_size_args_fallback_when_meta_missing():
    """Without meta.n_ctx, --ctx-size from item.status.args is the fallback."""
    from curator.catalog import _engine_ctx

    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(
            200,
            json.dumps(
                {
                    "data": [
                        {
                            "id": "Qwen4-35B-A3B-UD-Q4_K_XL--latest",
                            "status": {"args": ["--ctx-size", "65536", "--gpu-layers", "32"]},
                        }
                    ]
                }
            ),
            {},
        )

    per_model, _ = _engine_ctx(http_get, "http://127.0.0.1:8080")
    assert per_model["Qwen4-35B-A3B-UD-Q4_K_XL--latest"] == 65536
