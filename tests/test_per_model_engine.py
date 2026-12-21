import importlib.util
import json
import os
import pathlib
import tempfile
import time
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException, Request

with tempfile.TemporaryDirectory() as tmpdir:
    os.environ["GRAMMAR_REGISTRY_DIR"] = os.path.join(tmpdir, "grammars")
    os.environ["SCHEMA_REGISTRY_DIR"] = os.path.join(tmpdir, "schemas")
    MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-proxy.py"
    SPEC = importlib.util.spec_from_file_location("alpaca_proxy_engine", MODULE_PATH)
    alpaca_proxy = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(alpaca_proxy)


class MockResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class MockHTTPClient:
    def __init__(self, post_payload=None, get_payload=None, get_error=None, get_error_prefix=None):
        self.post_payload = post_payload or {}
        self.get_payload = get_payload or {}
        self.get_error = get_error
        self.get_error_prefix = get_error_prefix
        self.calls = []

    async def post(self, url, json=None, **kwargs):
        self.calls.append({"method": "POST", "url": url, "json": json})
        return MockResponse(self.post_payload)

    async def get(self, url, **kwargs):
        self.calls.append({"method": "GET", "url": url})
        if self.get_error is not None and (
            self.get_error_prefix is None or url.startswith(self.get_error_prefix)
        ):
            raise self.get_error
        return MockResponse(self.get_payload)

    async def aclose(self):
        return None


def make_request(path, payload=None):
    body = json.dumps(payload or {}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )


@pytest.fixture(autouse=True)
def _isolate_engines(tmp_path, monkeypatch):
    main_router = tmp_path / "main-router"
    prism_router = tmp_path / "prism-router"
    main_router.mkdir()
    prism_router.mkdir()
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(main_router))
    monkeypatch.setattr(alpaca_proxy, "PRISM_ROUTER_MODELS_DIR", str(prism_router))
    monkeypatch.setattr(alpaca_proxy, "LLAMA_SERVER_URL", "http://main.test:8080")
    monkeypatch.setattr(alpaca_proxy, "PRISM_LLAMA_SERVER_URL", "http://prism.test:8082")
    monkeypatch.setattr(alpaca_proxy, "_COMPLETED_REQUESTS_PATH", str(tmp_path / "completed.json"))
    monkeypatch.setattr(alpaca_proxy, "MODEL_ERRORS_FILE", str(tmp_path / "errors.jsonl"))
    monkeypatch.setattr(alpaca_proxy, "SLOTS_CACHE_DIR", str(tmp_path / "slots-cache"))
    for name, value in (
        ("find_slot_for_request", AsyncMock(return_value=0)),
        ("restore_slot_cache", AsyncMock(return_value=False)),
        ("save_slot_cache", AsyncMock(return_value=False)),
        ("wait_for_llama_server", AsyncMock(return_value=True)),
        ("wait_for_llama_server_or_restart", AsyncMock(return_value=True)),
        ("restart_llama_server", AsyncMock(return_value=True)),
    ):
        monkeypatch.setattr(alpaca_proxy, name, value)
    for name in ("active_requests", "queued_requests", "model_loading", "_slot_waiters", "_slot_capacity_cache"):
        monkeypatch.setattr(alpaca_proxy, name, type(getattr(alpaca_proxy, name))())
    yield
    alpaca_proxy.client_httpx = None


def test_engine_resolution_defaults_to_main_and_honours_prism_profile():
    proxy = alpaca_proxy
    assert proxy.engine_for_model("ordinary:q4") == proxy.ENGINE_MAIN
    assert proxy.engine_url_for_model("ordinary:q4") == proxy.LLAMA_SERVER_URL

    prism_router = pathlib.Path(proxy.PRISM_ROUTER_MODELS_DIR)
    (prism_router / "bonsai--ptq1_0.profile.json").write_text(json.dumps({"engine": "prism"}))
    (prism_router / "bad.profile.json").write_text(json.dumps({"engine": "banana"}))

    assert proxy.engine_for_backend_model("bonsai--ptq1_0") == proxy.ENGINE_PRISM
    assert proxy.engine_for_model("bonsai:ptq1_0") == proxy.ENGINE_PRISM
    assert proxy.engine_url_for_backend_model("bonsai--ptq1_0") == proxy.PRISM_LLAMA_SERVER_URL
    assert proxy.engine_for_model("bad") == proxy.ENGINE_MAIN


def test_gguf_file_size_mib_uses_file_on_disk(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x" * (2 * 1024 * 1024))
    assert alpaca_proxy.gguf_file_size_mib(str(gguf)) == 2.0
    assert alpaca_proxy.gguf_file_size_mib(str(tmp_path / "missing.gguf")) == 0.0


@pytest.mark.asyncio
async def test_chat_routes_a_prism_model_to_the_prism_engine(monkeypatch):
    proxy = alpaca_proxy
    prism_router = pathlib.Path(proxy.PRISM_ROUTER_MODELS_DIR)
    (prism_router / "router-backend.profile.json").write_text(json.dumps({"engine": "prism"}))

    monkeypatch.setattr(
        proxy,
        "ensure_model",
        AsyncMock(return_value={"backend_model": "router-backend", "engine": proxy.ENGINE_PRISM}),
    )
    monkeypatch.setattr(proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(proxy, "apply_keep_alive_policy", AsyncMock())
    http = MockHTTPClient(
        post_payload={
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
    )
    monkeypatch.setattr(proxy, "client_httpx", http)

    response = await proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "bonsai:ptq1_0",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
    )
    assert response.status_code == 200
    chat_calls = [call for call in http.calls if call["url"].endswith("/v1/chat/completions")]
    assert chat_calls
    assert chat_calls[0]["url"] == proxy.PRISM_LLAMA_SERVER_URL + "/v1/chat/completions"
    assert chat_calls[0]["json"]["model"] == "router-backend"


@pytest.mark.asyncio
async def test_openai_listing_merges_engines_and_tolerates_prism_down(monkeypatch):
    proxy = alpaca_proxy
    http = MockHTTPClient(
        get_payload={"data": [{"object": "model", "id": "ordinary--q4"}]},
        get_error=httpx.ConnectError("prism is down"),
        get_error_prefix=alpaca_proxy.PRISM_LLAMA_SERVER_URL,
    )
    monkeypatch.setattr(proxy, "client_httpx", http)
    monkeypatch.setattr(proxy, "iter_local_manifests", lambda: [])
    monkeypatch.setattr(proxy, "iter_local_sd_models", lambda: [])

    data = await proxy.openai_models()
    ids = [entry["id"] for entry in data["data"]]
    assert "ordinary:q4" in ids
    urls = [call["url"] for call in http.calls if call["method"] == "GET"]
    assert any(url.startswith(proxy.LLAMA_SERVER_URL) for url in urls)
    assert any(url.startswith(proxy.PRISM_LLAMA_SERVER_URL) for url in urls)


@pytest.mark.asyncio
async def test_loading_on_prism_unloads_the_resident_main_model(monkeypatch):
    proxy = alpaca_proxy

    class StopAfterUnload(Exception):
        pass

    monkeypatch.setattr(proxy, "MAX_LOADED_MODELS", 1)
    monkeypatch.setattr(
        proxy,
        "_other_engine_loaded_models",
        AsyncMock(return_value=[{"id": "main-old", "status": {"value": "loaded"}}]),
    )
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", AsyncMock(return_value=4096))
    unload = AsyncMock()
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock(side_effect=StopAfterUnload))

    resolved = {
        "backend_model": "bonsai--ptq1_0",
        "engine": proxy.ENGINE_PRISM,
        "router_models": [{"id": "bonsai--ptq1_0", "status": {"value": "loaded"}}],
        "entry": {"id": "bonsai--ptq1_0", "status": {"value": "loaded"}},
        "manifest_path": None,
        "manifest": {},
    }
    with pytest.raises(StopAfterUnload):
        await proxy._ensure_model_impl("bonsai:ptq1_0", resolved=resolved)

    unload.assert_awaited_once_with("unload", "main-old", engine=proxy.ENGINE_MAIN)


@pytest.mark.asyncio
async def test_best_effort_prism_listing_returns_empty_without_waiting(monkeypatch):
    proxy = alpaca_proxy
    http = MockHTTPClient(
        get_error=httpx.ConnectError("connection refused"),
        get_error_prefix=proxy.PRISM_LLAMA_SERVER_URL,
    )
    monkeypatch.setattr(proxy, "client_httpx", http)

    started = time.monotonic()
    entries = await proxy._fetch_router_models_best_effort(proxy.ENGINE_PRISM)
    assert time.monotonic() - started < 1.0
    assert entries == []
    proxy.wait_for_llama_server.assert_not_awaited()
    proxy.wait_for_llama_server_or_restart.assert_not_awaited()
    assert len([call for call in http.calls if call["method"] == "GET"]) == 1


@pytest.mark.asyncio
async def test_admin_runtime_is_fast_when_prism_is_down(monkeypatch):
    proxy = alpaca_proxy
    http = MockHTTPClient(
        get_error=httpx.ConnectError("connection refused"),
        get_error_prefix=proxy.PRISM_LLAMA_SERVER_URL,
    )
    monkeypatch.setattr(proxy, "client_httpx", http)
    monkeypatch.setattr(proxy, "iter_local_manifests", lambda: [])

    started = time.monotonic()
    runtime = await proxy.admin_runtime()
    assert time.monotonic() - started < 1.0
    assert runtime["loaded_models"] == []
    proxy.wait_for_llama_server.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_engine_argument_wins_over_payload_inference(monkeypatch):
    proxy = alpaca_proxy
    prism_router = pathlib.Path(proxy.PRISM_ROUTER_MODELS_DIR)
    (prism_router / "bonsai--q4.profile.json").write_text(json.dumps({"engine": "prism"}))
    http = MockHTTPClient()
    monkeypatch.setattr(proxy, "client_httpx", http)
    proxy.router_management_supported = None
    proxy.router_management_supported_by_engine.clear()

    await proxy.post_router_model_action(
        "unload", {"model": "bonsai:q4"}, engine=proxy.ENGINE_MAIN
    )
    post_url = next(call["url"] for call in http.calls if call["method"] == "POST")
    assert post_url.startswith(proxy.LLAMA_SERVER_URL)
    assert proxy.router_management_supported is True
    assert proxy.router_management_supported_by_engine[proxy.ENGINE_MAIN] is True
    assert proxy.router_management_supported_by_engine.get(proxy.ENGINE_PRISM) is None


@pytest.mark.asyncio
async def test_prism_404_does_not_flip_the_main_router_management_flag(monkeypatch):
    proxy = alpaca_proxy
    prism_router = pathlib.Path(proxy.PRISM_ROUTER_MODELS_DIR)
    (prism_router / "bonsai--q4.profile.json").write_text(json.dumps({"engine": "prism"}))

    class PrismNotFoundClient(MockHTTPClient):
        async def post(self, url, json=None, **kwargs):
            self.calls.append({"method": "POST", "url": url, "json": json})
            if url.startswith(proxy.PRISM_LLAMA_SERVER_URL):
                return MockResponse({}, status_code=404)
            return MockResponse(self.post_payload)

    monkeypatch.setattr(proxy, "client_httpx", PrismNotFoundClient())
    proxy.router_management_supported = True
    proxy.router_management_supported_by_engine.clear()
    proxy.router_management_supported_by_engine[proxy.ENGINE_MAIN] = True

    with pytest.raises(HTTPException) as exc:
        await proxy.post_router_model_action("unload", {"model": "bonsai:q4"})
    assert exc.value.status_code == 503
    assert proxy.router_management_supported is True
    assert proxy.router_management_supported_by_engine[proxy.ENGINE_MAIN] is True
    assert proxy.router_management_supported_by_engine[proxy.ENGINE_PRISM] is False


def test_basename_collision_does_not_route_another_repo_to_prism():
    proxy = alpaca_proxy
    prism_router = pathlib.Path(proxy.PRISM_ROUTER_MODELS_DIR)
    (prism_router / "hf.co_b_x--q4.profile.json").write_text(json.dumps({"engine": "prism"}))
    # Some ids are flattened with '/'→'--' in router filenames; check both forms.
    (prism_router / "hf.co--b--x--q4.profile.json").write_text(json.dumps({"engine": "prism"}))

    assert proxy.engine_for_model("hf.co/a/x:q4") == proxy.ENGINE_MAIN
    assert proxy.engine_for_model("hf.co/b/x:q4") == proxy.ENGINE_PRISM


@pytest.mark.asyncio
async def test_admin_slots_reports_offline_when_main_is_offline(monkeypatch):
    proxy = alpaca_proxy
    http = MockHTTPClient(
        get_error=httpx.ConnectError("connection refused"),
        get_error_prefix=proxy.LLAMA_SERVER_URL,
    )
    monkeypatch.setattr(proxy, "client_httpx", http)

    result = await proxy.admin_slots()
    assert result["status"] == "offline"
    assert "offline" in result["message"]
    assert result["slots"] == []
    assert result["total"] == 0


@pytest.mark.asyncio
async def test_optional_alt_engines_unconfigured_by_default(monkeypatch):
    for eng in (
        alpaca_proxy.ENGINE_BASALT,
        alpaca_proxy.ENGINE_STRATA,
        alpaca_proxy.ENGINE_IK_LLAMA,
        alpaca_proxy.ENGINE_PXA,
    ):
        assert eng in alpaca_proxy.VALID_ENGINES
        assert not alpaca_proxy.engine_is_configured(eng)
        assert not alpaca_proxy.engine_uses_gpu(eng)
        assert await alpaca_proxy._fetch_router_models_best_effort(eng) == []


@pytest.mark.asyncio
async def test_openai_protocol_engine_discovery_and_action_noop(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "BASALT_SERVER_URL", "http://basalt.test:8085")
    http = MockHTTPClient(get_payload={"data": [{"id": "qwen4-basalt-nvfp4"}]})
    alpaca_proxy.client_httpx = http

    assert alpaca_proxy.engine_is_configured(alpaca_proxy.ENGINE_BASALT)
    assert alpaca_proxy.engine_protocol(alpaca_proxy.ENGINE_BASALT) == "openai"
    assert alpaca_proxy.router_models_url_for_engine(alpaca_proxy.ENGINE_BASALT) == "http://basalt.test:8085/v1/models"

    models = await alpaca_proxy._fetch_router_models_best_effort(alpaca_proxy.ENGINE_BASALT)
    assert models == [{"id": "qwen4-basalt-nvfp4", "status": {"value": "loaded"}}]

    res = await alpaca_proxy.post_router_model_action(
        "load", "qwen4-basalt-nvfp4", engine=alpaca_proxy.ENGINE_BASALT
    )
    assert res["protocol"] == "openai"
    assert all(call["method"] != "POST" for call in http.calls)


def test_register_extra_engines_dynamic(monkeypatch):
    names = alpaca_proxy.register_extra_engines([
        {"name": "rusting-strata", "url": "http://localhost:8091", "protocol": "openai", "uses_gpu": True}
    ])
    assert "rusting-strata" in names
    assert alpaca_proxy.engine_is_configured("rusting-strata")
    assert alpaca_proxy.engine_url_for_engine("rusting-strata") == "http://localhost:8091"
    alpaca_proxy.ENGINE_TABLE.pop("rusting-strata", None)
    alpaca_proxy.register_extra_engines("")
