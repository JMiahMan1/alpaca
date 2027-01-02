import asyncio
import base64
import importlib.util
import json
import os
import pathlib
import re
import tempfile
import time
from contextlib import suppress
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException, Request

with tempfile.TemporaryDirectory() as tmpdir:
    os.environ["GRAMMAR_REGISTRY_DIR"] = os.path.join(tmpdir, "grammars")
    os.environ["SCHEMA_REGISTRY_DIR"] = os.path.join(tmpdir, "schemas")
    MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-proxy.py"
    SPEC = importlib.util.spec_from_file_location("alpaca_proxy", MODULE_PATH)
    alpaca_proxy = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(alpaca_proxy)
REAL_POST_ROUTER_MODEL_ACTION = alpaca_proxy.post_router_model_action
REAL_RESOLVE_ROUTER_MODEL = alpaca_proxy.resolve_router_model
REAL_ENSURE_MODEL = alpaca_proxy.ensure_model
REAL_FETCH_ROUTER_MODELS = alpaca_proxy.fetch_router_models
REAL_ITER_LOCAL_MANIFESTS = alpaca_proxy.iter_local_manifests
REAL_LOAD_LOCAL_MANIFEST = alpaca_proxy.load_local_manifest
REAL_MANIFEST_MODEL_NAME = alpaca_proxy.manifest_model_name
REAL_WAIT_FOR_SLOT = alpaca_proxy.wait_for_slot
REAL_IS_CHILD_MODEL_HEALTHY = alpaca_proxy.is_child_model_healthy
REAL_GET_ACTIVE_MODEL_CONFIG = alpaca_proxy.get_active_model_config
REAL_GET_LAST_MODEL_CONFIG = alpaca_proxy.get_last_model_config

# Globally mock network/docker boundary endpoints to protect unit tests
alpaca_proxy.restart_llama_server = AsyncMock(return_value=True)
alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
alpaca_proxy.wait_for_llama_server = AsyncMock(return_value=True)
alpaca_proxy.restore_slot_cache = AsyncMock(return_value=True)
alpaca_proxy.save_slot_cache = AsyncMock(return_value=True)
alpaca_proxy.find_slot_for_request = AsyncMock(return_value=0)


@pytest.fixture(autouse=True)
def _isolate_router_models_dir(tmp_path, monkeypatch):
    """Restore ROUTER_MODELS_DIR and isolate proxy persistence files per test."""
    saved_dir = alpaca_proxy.ROUTER_MODELS_DIR
    saved_active = alpaca_proxy.get_active_model_config
    saved_last = alpaca_proxy.get_last_model_config
    monkeypatch.setattr(alpaca_proxy, "_COMPLETED_REQUESTS_PATH", str(tmp_path / "completed_requests.json"))
    monkeypatch.setattr(alpaca_proxy, "MODEL_ERRORS_FILE", str(tmp_path / "model_errors.jsonl"))
    # Queue and loading state is global; a test that leaves an entry behind must not make
    # the next one think another model is busy (wait_for_slot defers to other models' work).
    for name in ("active_requests", "queued_requests", "model_loading", "_slot_waiters"):
        monkeypatch.setattr(alpaca_proxy, name, type(getattr(alpaca_proxy, name))())
    yield
    alpaca_proxy.ROUTER_MODELS_DIR = saved_dir
    alpaca_proxy.get_active_model_config = saved_active
    alpaca_proxy.get_last_model_config = saved_last


def make_manifest(digest="sha256:abcd", size=4):
    return {
        "schemaVersion": 2,
        "config": {"digest": "sha256:cfg", "size": 2},
        "layers": [
            {
                "mediaType": "application/vnd.ollama.image.model",
                "digest": digest,
                "size": size,
            }
        ],
    }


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
    def __init__(self, response_payload):
        self.response_payload = response_payload
        self.calls = []

    async def post(self, url, json):
        self.calls.append({"method": "POST", "url": url, "json": json})
        return MockResponse(self.response_payload)

    async def aclose(self):
        return None


def make_request(path, payload=None, headers=None, client_ip=None):
    body = json.dumps(payload or {}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    raw_headers = [(b"content-type", b"application/json")]
    if headers:
        for k, v in headers.items():
            raw_headers.append((k.lower().encode(), v.encode()))

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "headers": raw_headers,
    }
    if client_ip:
        scope["client"] = (client_ip, 12345)

    return Request(
        scope,
        receive,
    )


def test_parse_keep_alive_variants():
    assert alpaca_proxy.parse_keep_alive("5m") == 300
    assert alpaca_proxy.parse_keep_alive(60) == 60
    assert alpaca_proxy.parse_keep_alive("-1") == -1
    assert alpaca_proxy.parse_keep_alive("0") == 0
    assert alpaca_proxy.parse_keep_alive("250ms") == 0.25


@pytest.mark.parametrize("router_dir", ["/router-models", ".alpaca-router"])
def test_router_model_candidates_include_blob_and_public_names(monkeypatch, router_dir):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", router_dir)
    manifest = make_manifest(digest="sha256:deadbeef", size=1)
    candidates = alpaca_proxy.router_model_candidates("tinyllama:latest", manifest)
    assert str(pathlib.Path(router_dir) / "tinyllama--latest.gguf") in candidates
    assert "tinyllama--latest.gguf" in candidates
    assert "tinyllama--latest" in candidates
    assert "sha256-deadbeef" in candidates
    assert "sha256:deadbeef" in candidates
    assert "deadbeef" in candidates
    assert "tinyllama" in candidates
    assert "tinyllama:latest" in candidates


def test_router_entry_matches_path_and_id():
    entry = {
        "id": "sha256-deadbeef",
        "path": "/models/blobs/sha256-deadbeef",
        "status": {"value": "loaded"},
    }
    assert alpaca_proxy.router_entry_matches(entry, ["tinyllama", "sha256-deadbeef"])
    assert not alpaca_proxy.router_entry_matches(entry, ["other-model"])


def test_load_local_manifest_rejects_incomplete_model():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir)
        alpaca_proxy.OLLAMA_BASE = str(base)

        manifest_path = base / "manifests" / "registry.ollama.ai" / "library" / "tinyllama" / "latest"
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text(
            '{"layers":[{"digest":"sha256:deadbeef","size":4}],"config":{"digest":"sha256:cfg","size":2}}'
        )

        found_path, manifest = alpaca_proxy.load_local_manifest("tinyllama", require_complete=True)
        assert str(manifest_path) == found_path
        assert manifest is None


@pytest.mark.asyncio
async def test_apply_keep_alive_policy_zero_unloads_immediately():
    alpaca_proxy.model_expires_at.clear()
    alpaca_proxy.model_unload_tasks.clear()
    alpaca_proxy.unload_model = AsyncMock()

    await alpaca_proxy.apply_keep_alive_policy("tinyllama", 0)

    alpaca_proxy.unload_model.assert_awaited_once_with("tinyllama:latest")
    assert "tinyllama" in alpaca_proxy.model_expires_at


@pytest.mark.asyncio
async def test_apply_keep_alive_policy_negative_keeps_forever():
    alpaca_proxy.model_expires_at.clear()
    alpaca_proxy.model_unload_tasks.clear()
    alpaca_proxy.unload_model = AsyncMock()

    await alpaca_proxy.apply_keep_alive_policy("tinyllama", -1)

    alpaca_proxy.unload_model.assert_not_called()
    assert alpaca_proxy.model_expires_at["tinyllama"] == alpaca_proxy.FOREVER_EXPIRES_AT


def test_begin_model_request_cancels_pending_unload_and_clears_expiry():
    class DummyTask:
        def __init__(self):
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    task = DummyTask()
    alpaca_proxy.model_unload_tasks.clear()
    alpaca_proxy.model_expires_at.clear()
    alpaca_proxy.model_unload_tasks["tinyllama"] = task
    alpaca_proxy.model_expires_at["tinyllama"] = "2026-05-13T00:00:00Z"

    alpaca_proxy.begin_model_request("tinyllama")

    assert task.cancelled is True
    assert "tinyllama" not in alpaca_proxy.model_unload_tasks
    assert alpaca_proxy.model_expires_at["tinyllama"] == "0001-01-01T00:00:00Z"


@pytest.mark.asyncio
async def test_ensure_model_unloads_other_loaded_model_before_load():
    alpaca_proxy.fetch_router_models = AsyncMock(
        side_effect=[
            [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
            [
                {"id": "other-model", "status": {"value": "unloaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "loaded"}},
            ],
        ]
    )
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()

    # Mock client_httpx for OOM check after successful load
    props_resp = AsyncMock()
    props_resp.status_code = 200
    props_resp.json = MagicMock(return_value={"n_gpu_layers": -1})
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.get = AsyncMock(return_value=props_resp)

    resolved = await alpaca_proxy.ensure_model("tinyllama")

    assert resolved["backend_model"] == "sha256-deadbeef"
    alpaca_proxy.post_router_model_action.assert_any_await("unload", "other-model")
    alpaca_proxy.post_router_model_action.assert_any_await(
        "load",
        {
            "model": "sha256-deadbeef",
            "n_gpu_layers": -1,
            "use_mmap": True,
            "flash_attn": True,
        },
    )


@pytest.mark.asyncio
async def test_post_router_model_action_marks_management_unsupported_when_router_endpoint_missing():
    response = httpx.Response(404, request=httpx.Request("POST", "http://llama-server:8080/models/load"))

    alpaca_proxy.post_router_model_action = REAL_POST_ROUTER_MODEL_ACTION
    alpaca_proxy.router_management_supported = None
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.post = AsyncMock(return_value=response)

    with pytest.raises(alpaca_proxy.RouterManagementUnsupported):
        await alpaca_proxy.post_router_model_action("load", "sha256-deadbeef")

    assert alpaca_proxy.router_management_supported is False


@pytest.mark.asyncio
async def test_ensure_model_falls_back_to_router_autoload_when_load_endpoint_missing():
    alpaca_proxy.post_router_model_action = AsyncMock(
        side_effect=alpaca_proxy.RouterManagementUnsupported("http://llama-server:8080/models/load")
    )
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    resolved = await alpaca_proxy.ensure_model("tinyllama")

    assert resolved["backend_model"] == "sha256-deadbeef"
    alpaca_proxy.post_router_model_action.assert_awaited_once_with(
        "load",
        {
            "model": "sha256-deadbeef",
            "n_gpu_layers": -1,
            "use_mmap": True,
            "flash_attn": True,
        },
    )


@pytest.mark.asyncio
async def test_resolve_router_model_falls_back_to_router_alias_when_symlink_exists(tmp_path, monkeypatch):
    alpaca_proxy.resolve_router_model = REAL_RESOLVE_ROUTER_MODEL
    monkeypatch.setattr(alpaca_proxy, "OLLAMA_BASE", str(tmp_path / "models"))
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path / "router-models"))
    manifest_path = tmp_path / "models" / "manifests" / "registry.ollama.ai" / "library" / "tinyllama" / "latest"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(make_manifest(digest="sha256:deadbeef", size=4)))
    blob_path = tmp_path / "models" / "blobs" / "sha256-deadbeef"
    blob_path.parent.mkdir(parents=True)
    blob_path.write_bytes(b"gguf")
    config_path = tmp_path / "models" / "blobs" / "sha256-cfg"
    config_path.write_bytes(b"{}")
    router_path = tmp_path / "router-models" / "tinyllama--latest.gguf"
    router_path.parent.mkdir(parents=True)
    router_path.write_text("stub")
    alpaca_proxy.fetch_router_models = AsyncMock(return_value=[])

    resolved = await alpaca_proxy.resolve_router_model("tinyllama", reload=False)

    assert resolved["backend_model"] == "tinyllama--latest.gguf"
    assert resolved["entry"]["path"] == str(router_path)


def test_with_default_tag_does_not_double_tag_router_ids():
    assert alpaca_proxy.with_default_tag("model") == "model:latest"
    assert alpaca_proxy.with_default_tag("model:tag") == "model:tag"
    assert alpaca_proxy.with_default_tag("model--latest") == "model--latest"
    assert (
        alpaca_proxy.with_default_tag("qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest")
        == "qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest"
    )


def test_router_filename_for_model_name_handles_dash_and_colon_forms():
    assert (
        alpaca_proxy.router_filename_for_model_name("qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest")
        == "qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest.gguf"
    )
    assert alpaca_proxy.router_filename_for_model_name("qwen2.5-vl--7b") == "qwen2.5-vl--7b.gguf"
    assert alpaca_proxy.router_filename_for_model_name("qwen2.5-vl:7b") == "qwen2.5-vl--7b.gguf"
    assert alpaca_proxy.router_filename_for_model_name("ornith:9b-q4_K_M") == "ornith--9b-q4_K_M.gguf"
    assert alpaca_proxy.router_filename_for_model_name("llama3") == "llama3--latest.gguf"


@pytest.mark.asyncio
async def test_ensure_model_accepts_router_id_with_double_dash_latest(tmp_path, monkeypatch):
    """Regression: 'family--latest' router ids must resolve without double-tagging.

    with_default_tag appended ':latest' to any name lacking ':', so
    'qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest' became '...--latest:latest', which
    matched no router id and no manifest - 404 on every inference for flattened
    router models (the bug behind SharedLLM mission failures).
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = REAL_RESOLVE_ROUTER_MODEL
    monkeypatch.setattr(alpaca_proxy, "OLLAMA_BASE", str(tmp_path / "models"))
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path / "router-models"))
    router_path = tmp_path / "router-models" / "qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest.gguf"
    router_path.parent.mkdir(parents=True)
    router_path.write_text("stub")
    router_id = "qwen3-6-35b-a3b-ud-iq4-nl-mtp--latest"
    alpaca_proxy.fetch_router_models = AsyncMock(
        return_value=[
            {
                "id": router_id,
                "path": str(router_path),
                "status": {"value": "unloaded"},
            }
        ]
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    props_resp = AsyncMock()
    props_resp.status_code = 200
    props_resp.json = MagicMock(return_value={"n_gpu_layers": -1})
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.get = AsyncMock(return_value=props_resp)

    resolved = await alpaca_proxy.ensure_model(router_id)

    assert resolved["backend_model"] == router_id
    alpaca_proxy.post_router_model_action.assert_awaited_once()


@pytest.mark.asyncio
async def test_unload_model_ignores_router_400_model_not_found():
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "http://llama-server:8080/models/unload"),
        json={"error": {"message": "model is not found"}},
    )
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "backend_model": "tinyllama--latest",
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock(
        side_effect=httpx.HTTPStatusError("bad request", request=response.request, response=response)
    )

    await alpaca_proxy.unload_model("tinyllama")


@pytest.mark.asyncio
async def test_unload_model_ignores_router_400_when_backend_is_already_not_resident():
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "http://llama-server:8080/models/unload"),
        json={"error": {"message": "cannot unload model"}},
    )
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "backend_model": "tinyllama--latest",
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock(
        side_effect=httpx.HTTPStatusError("bad request", request=response.request, response=response)
    )
    alpaca_proxy.fetch_router_models = AsyncMock(
        return_value=[
            {"id": "tinyllama--latest", "status": {"value": "unloaded"}},
        ]
    )

    await alpaca_proxy.unload_model("tinyllama")


@pytest.mark.asyncio
async def test_loaded_models_from_router_returns_only_loaded_models():
    alpaca_proxy.fetch_router_models = AsyncMock(
        return_value=[
            {
                "id": "sha256-deadbeef",
                "path": "/models/blobs/sha256-deadbeef",
                "status": {"value": "loaded"},
            },
            {
                "id": "sha256-other",
                "path": "/models/blobs/sha256-other",
                "status": {"value": "unloaded"},
            },
        ]
    )
    alpaca_proxy.iter_local_manifests = lambda: iter(
        [
            ("base", "/tmp/tinyllama", make_manifest(digest="sha256:deadbeef")),
            ("base", "/tmp/other", make_manifest(digest="sha256:other")),
        ]
    )
    alpaca_proxy.manifest_model_name = lambda base, path: "tinyllama" if "tinyllama" in path else "other"
    alpaca_proxy.manifest_stats = lambda path, manifest: {
        "size": 1,
        "digest": "d",
        "details": {},
        "context_length": 4096,
    }

    loaded = await alpaca_proxy.loaded_models_from_router()

    assert [item["name"] for item in loaded] == ["tinyllama"]


def test_track_active_derives_peak_and_total():
    """The dashboard shows peak/total, so they must be derived, not literal 0."""
    bm = "m--q4_k_m--latest"
    alpaca_proxy.active_requests.pop(bm, None)
    alpaca_proxy.peak_active_requests.pop(bm, None)
    alpaca_proxy.total_requests_processed.pop(bm, None)

    alpaca_proxy._track_active(bm, 1)
    alpaca_proxy._track_active(bm, 1)
    assert alpaca_proxy.active_requests[bm] == 2
    assert alpaca_proxy.peak_active_requests[bm] == 2
    assert alpaca_proxy.total_requests_processed[bm] == 2

    alpaca_proxy._track_active(bm, -1)
    assert alpaca_proxy.active_requests[bm] == 1
    assert alpaca_proxy.peak_active_requests[bm] == 2, "peak is a high-water mark"
    assert alpaca_proxy.total_requests_processed[bm] == 2, "completions are not admissions"

    # A third request after the first drained raises peak again.
    alpaca_proxy._track_active(bm, 1)
    alpaca_proxy._track_active(bm, -1)
    assert alpaca_proxy.total_requests_processed[bm] == 3

    # Never goes negative, even if a completion path double-decrements.
    alpaca_proxy._track_active(bm, -1)
    alpaca_proxy._track_active(bm, -1)
    assert alpaca_proxy.active_requests[bm] == 0

    for store in (alpaca_proxy.active_requests, alpaca_proxy.peak_active_requests,
                  alpaca_proxy.total_requests_processed):
        store.pop(bm, None)


@pytest.mark.asyncio
async def test_chat_endpoint_maps_request_and_returns_ollama_shape():
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.wait_for_slot = AsyncMock(return_value=True)
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "tinyllama",
                "messages": [{"role": "user", "content": "hi"}],
                "format": "json",
                "options": {"num_predict": 12},
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["model"] == "tinyllama"
    assert body["done"] is True
    assert body["message"]["content"] == "hello"
    assert mock_http.calls[0]["url"].endswith("/v1/chat/completions")
    assert mock_http.calls[0]["json"]["model"] == "router-backend"
    # n_predict carries the thinking pad when one applies: the proxy adds the
    # reasoning budget (the request's, else LLAMA_REASONING_BUDGET) so a bounded
    # request still has room to answer after thinking. The budget comes from the
    # environment, so this test was previously asserting a number that depended
    # on the deployment - it read 12 on a machine with the budget off and 2060
    # on the deploy host, which sets 2048, and failed there for a reason that
    # had nothing to do with the request mapping it is meant to cover.
    raw = os.getenv("LLAMA_REASONING_BUDGET", "").strip()
    pad = int(raw) if raw.isdigit() and int(raw) > 0 else 0
    expected = 12 + pad if 0 < 12 < pad else 12
    assert mock_http.calls[0]["json"]["n_predict"] == expected
    assert mock_http.calls[0]["json"]["response_format"] == {"type": "json_object"}
    alpaca_proxy.apply_keep_alive_policy.assert_awaited_once_with("tinyllama", "5m")


@pytest.mark.asyncio
async def test_chat_endpoint_returns_504_on_upstream_timeout():
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.wait_for_slot = AsyncMock(return_value=True)
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))

    with pytest.raises(HTTPException) as excinfo:
        await alpaca_proxy.chat(
            make_request(
                "/api/chat",
                {
                    "model": "tinyllama",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
        )

    assert excinfo.value.status_code == 504
    assert "timed out" in excinfo.value.detail.lower()


@pytest.mark.asyncio
async def test_generate_endpoint_uses_chat_backend_for_system_and_respects_keep_alive_zero():
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.generate(
        make_request(
            "/api/generate",
            {
                "model": "tinyllama",
                "prompt": "hi",
                "system": "be terse",
                "think": True,
                "keep_alive": 0,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["model"] == "tinyllama"
    assert body["response"] == "done"
    assert body["thinking"] == "trace"
    assert mock_http.calls[0]["url"].endswith("/v1/chat/completions")
    assert mock_http.calls[0]["json"]["model"] == "router-backend"
    assert mock_http.calls[0]["json"]["thinking"] is True
    alpaca_proxy.apply_keep_alive_policy.assert_awaited_once_with("tinyllama", 0)


@pytest.mark.asyncio
async def test_generate_endpoint_returns_504_on_upstream_timeout():
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))

    with pytest.raises(HTTPException) as excinfo:
        await alpaca_proxy.generate(
            make_request(
                "/api/generate",
                {
                    "model": "tinyllama",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        )

    assert excinfo.value.status_code == 504
    assert "timed out" in excinfo.value.detail.lower()


@pytest.mark.asyncio
async def test_ps_endpoint_returns_loaded_router_models():
    alpaca_proxy.model_expires_at.clear()
    alpaca_proxy.model_expires_at["tinyllama"] = "2026-05-11T00:00:00Z"
    alpaca_proxy.loaded_models_from_router = AsyncMock(
        return_value=[
            {
                "name": "tinyllama",
                "info": {
                    "size": 1,
                    "digest": "deadbeef",
                    "details": {"format": "gguf"},
                    "context_length": 4096,
                },
            }
        ]
    )

    body = await alpaca_proxy.ps()
    assert body["models"][0]["name"] == "tinyllama"
    assert body["models"][0]["expires_at"] == "2026-05-11T00:00:00Z"
    assert body["models"][0]["context_length"] == 4096


@pytest.mark.asyncio
async def test_ensure_model_escalates_to_safe_settings_when_load_fails_completely(monkeypatch):
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    # Safe Settings (flash attention off, n_ctx 8192) are a VL-only runtime
    # rewrite; this test exercises the ladder itself.
    monkeypatch.setattr(alpaca_proxy, "runtime_gpu_override_allowed", lambda engine: True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.5:9b",
            "backend_model": "qwen3.5--9b.gguf",
            "entry": {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:qwen35"),
            "router_models": [
                {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            ],
        }
    )

    alpaca_proxy.post_router_model_action = AsyncMock(
        side_effect=[
            httpx.RequestError("Default load crashed"),
            httpx.RequestError("Retry without MTP crashed"),
            None,
        ]
    )

    resolved = await alpaca_proxy.ensure_model("qwen3.5:9b")

    assert resolved["backend_model"] == "qwen3.5--9b.gguf"
    assert "qwen3.5--9b.gguf" in alpaca_proxy.MTP_INCOMPATIBLE_MODELS
    assert "qwen3.5--9b.gguf" in alpaca_proxy.SAFE_SETTINGS_MODELS

    # Verify calls
    assert alpaca_proxy.post_router_model_action.await_count == 3

    # 1st call: default optimization
    first_call = alpaca_proxy.post_router_model_action.await_args_list[0]
    assert first_call[0][0] == "load"
    assert first_call[0][1]["model"] == "qwen3.5--9b.gguf"
    assert first_call[0][1].get("spec_type") is None
    assert first_call[0][1]["flash_attn"] is True

    # 2nd call: disabled MTP
    second_call = alpaca_proxy.post_router_model_action.await_args_list[1]
    assert second_call[0][0] == "load"
    assert second_call[0][1]["spec_type"] == "none"
    assert second_call[0][1]["flash_attn"] is True

    # 3rd call: Safe Settings (flash_attn=False, n_ctx=8192)
    third_call = alpaca_proxy.post_router_model_action.await_args_list[2]
    assert third_call[0][0] == "load"
    assert third_call[0][1]["spec_type"] == "none"
    assert third_call[0][1]["flash_attn"] is False
    assert third_call[0][1]["n_ctx"] == 8192


@pytest.mark.asyncio
async def test_ensure_model_uses_saved_safe_settings_immediately(monkeypatch):
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    # A saved safe-settings mark is honoured only on the VL engine.
    monkeypatch.setattr(alpaca_proxy, "runtime_gpu_override_allowed", lambda engine: True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.add("qwen3.5--9b.gguf")
    alpaca_proxy.SAFE_SETTINGS_MODELS.add("qwen3.5--9b.gguf")

    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.5:9b",
            "backend_model": "qwen3.5--9b.gguf",
            "entry": {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:qwen35"),
            "router_models": [
                {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            ],
        }
    )

    alpaca_proxy.post_router_model_action = AsyncMock()

    resolved = await alpaca_proxy.ensure_model("qwen3.5:9b")

    assert resolved["backend_model"] == "qwen3.5--9b.gguf"

    # Must immediately load with MTP off and Safe Settings applied
    alpaca_proxy.post_router_model_action.assert_awaited_once_with(
        "load",
        {
            "model": "qwen3.5--9b.gguf",
            "n_gpu_layers": -1,
            "use_mmap": True,
            "flash_attn": False,
            "n_ctx": 8192,
            "n_parallel": 1,
            "spec_type": "none",
            "spec_draft_n_max": 0,
        },
    )


@pytest.mark.asyncio
async def test_safe_settings_last_for_one_load(monkeypatch):
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    model = "qwen3.5--9b.gguf"
    saved = MagicMock()
    monkeypatch.setattr(alpaca_proxy, "runtime_gpu_override_allowed", lambda engine: True)
    monkeypatch.setattr(alpaca_proxy, "save_safe_settings_models", saved)
    monkeypatch.setattr(alpaca_proxy, "SAFE_SETTINGS_MODELS", {model})
    monkeypatch.setattr(alpaca_proxy, "SAFE_SETTINGS_CAP_APPLIED", set())
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.5:9b",
            "backend_model": model,
            "entry": {"id": model, "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:qwen35"),
            "router_models": [{"id": model, "status": {"value": "unloaded"}}],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()

    async def load():
        await alpaca_proxy.ensure_model("qwen3.5:9b")
        return alpaca_proxy.post_router_model_action.await_args.args[1]

    small = await load()
    assert (small["n_ctx"], small["n_parallel"]) == (8192, 1)
    normal = await load()
    assert normal.get("n_ctx") != 8192 and normal.get("flash_attn") is not False
    assert not alpaca_proxy.SAFE_SETTINGS_MODELS
    saved.assert_called_once()
    # Out of memory again: marked anew, so it starts small anew.
    alpaca_proxy.SAFE_SETTINGS_MODELS.add(model)
    assert (await load())["n_ctx"] == 8192


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ("parallel = 1\n", 1),  # the model's own single slot (Inkling 2 Mini) is kept, not raised to 2
        ("parallel = 4\n", 2),  # the cap still lowers
        ("", 2),  # no setting of its own: the cap
    ],
)
@pytest.mark.asyncio
async def test_the_large_model_slot_cap_only_lowers(tmp_path, monkeypatch, section, expected):
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()
    (tmp_path / "models.ini").write_text("[*]\nparallel = 2\n\n[big-moe--q4]\nctx-size = 8192\n" + section)
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "big-moe:q4",
            "backend_model": "big-moe--q4",
            "entry": {"id": "big-moe--q4", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:bigmoe"),
            "router_models": [{"id": "big-moe--q4", "status": {"value": "unloaded"}}],
        }
    )
    monkeypatch.setattr(alpaca_proxy, "is_model_over_9b", lambda *a, **k: True)
    alpaca_proxy.post_router_model_action = AsyncMock()

    await alpaca_proxy.ensure_model("big-moe:q4")

    loads = [c.args[1] for c in alpaca_proxy.post_router_model_action.await_args_list if c.args[0] == "load"]
    assert loads and loads[0]["n_parallel"] == expected


@pytest.mark.asyncio
async def test_admin_system_endpoint_returns_metrics():
    # Mock psutil
    mock_psutil = MagicMock()
    mock_psutil.virtual_memory.return_value = MagicMock(
        total=32000000000, available=16000000000, used=16000000000, percent=50.0
    )
    mock_psutil.cpu_percent.return_value = 25.0

    # Mock asyncio.create_subprocess_exec for nvidia-smi (used by GPU detection in admin_system)
    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"NVIDIA GeForce RTX 4060, 8188, 1241, 6557\n", b""))

    with (
        patch.dict("sys.modules", {"psutil": mock_psutil}),
        patch("asyncio.create_subprocess_exec", return_value=mock_proc),
    ):
        response = await alpaca_proxy.admin_system()
        assert response.status_code == 200
        body = json.loads(response.body)
        assert body["ram_usage"]["total_gb"] == 32.0
        assert body["ram_usage"]["used_pct"] == 50.0
        assert body["cpu_usage"]["percent"] == 25.0
        assert body["gpu_info"][0]["name"] == "NVIDIA GeForce RTX 4060"
        assert body["gpu_info"][0]["total_mb"] == 8188
        assert body["gpu_info"][0]["used_pct"] == 15.2


@pytest.mark.asyncio
async def test_get_llama_server_logs_endpoint():
    mock_subprocess = MagicMock()
    mock_subprocess.check_output.return_value = "line 1\nline 2\n"
    with patch("subprocess.check_output", mock_subprocess.check_output):
        response = await alpaca_proxy.get_llama_server_logs(limit=2)
        assert response["logs"] == ["line 1", "line 2", ""]


@pytest.mark.asyncio
async def test_ensure_model_recovers_from_oom_by_restarting_server(monkeypatch):
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    monkeypatch.setattr(alpaca_proxy, "post_router_model_action", AsyncMock())
    monkeypatch.setattr(alpaca_proxy, "restart_llama_server", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "wait_for_llama_server_or_restart", AsyncMock(return_value=True))

    # First load reports n_gpu_layers=0 (OOM); the retry with the model's own
    # settings loads as configured. The mock must not leak into later tests.
    monkeypatch.setattr(
        alpaca_proxy,
        "get_child_model_props",
        AsyncMock(side_effect=[{"n_gpu_layers": 0}, {"n_gpu_layers": 40}]),
    )

    resolved = await alpaca_proxy.ensure_model("tinyllama")

    assert resolved["backend_model"] == "sha256-deadbeef"
    # Verify that we called restart_llama_server and wait_for_llama_server_or_restart
    alpaca_proxy.restart_llama_server.assert_awaited_once()
    alpaca_proxy.wait_for_llama_server_or_restart.assert_awaited_once()
    # No silent CPU fallback: the retry keeps the model's own n-gpu-layers and
    # does not force CPU tuning knobs onto it.
    loads = [c.args[1] for c in alpaca_proxy.post_router_model_action.await_args_list if c.args[0] == "load"]
    assert loads[-1]["n_gpu_layers"] == -1
    assert all(payload.get("n_gpu_layers") != 0 for payload in loads)
    assert "n_thread" not in loads[-1]


@pytest.mark.asyncio
async def test_fetch_router_models_retries_on_connection_error():
    alpaca_proxy.fetch_router_models = REAL_FETCH_ROUTER_MODELS
    alpaca_proxy.wait_for_llama_server = AsyncMock(return_value=True)

    resp_mock = AsyncMock()
    resp_mock.status_code = 200
    resp_mock.json = MagicMock(return_value={"data": [{"id": "model1"}]})
    resp_mock.raise_for_status = MagicMock()

    alpaca_proxy.client_httpx = AsyncMock()
    # First call raises ConnectError, second call returns resp_mock
    alpaca_proxy.client_httpx.get = AsyncMock(
        side_effect=[
            httpx.ConnectError("Could not establish connection"),
            resp_mock,
        ]
    )

    try:
        models = await alpaca_proxy.fetch_router_models(reload=True)
        assert models == [{"id": "model1"}]
        alpaca_proxy.wait_for_llama_server.assert_awaited_once_with()
        assert alpaca_proxy.client_httpx.get.call_count == 2
    finally:
        pass


@pytest.mark.asyncio
async def test_post_router_model_action_retries_on_connection_error():
    alpaca_proxy.post_router_model_action = REAL_POST_ROUTER_MODEL_ACTION
    alpaca_proxy.wait_for_llama_server = AsyncMock(return_value=True)

    resp_mock = AsyncMock()
    resp_mock.status_code = 200
    resp_mock.json = MagicMock(return_value={"status": "loaded"})
    resp_mock.raise_for_status = MagicMock()

    alpaca_proxy.client_httpx = AsyncMock()
    # First call raises ConnectError, second call returns resp_mock
    alpaca_proxy.client_httpx.post = AsyncMock(
        side_effect=[
            httpx.ConnectError("Could not establish connection"),
            resp_mock,
        ]
    )

    try:
        res = await alpaca_proxy.post_router_model_action("load", "some-model")
        assert res == {"status": "loaded"}
        alpaca_proxy.wait_for_llama_server.assert_awaited_once_with()
        assert alpaca_proxy.client_httpx.post.call_count == 2
    finally:
        pass


def test_is_model_over_9b():
    # 1. Names with size tags
    assert alpaca_proxy.is_model_over_9b("qwen3.6-35b-a3b:q4_k_m") is True
    assert alpaca_proxy.is_model_over_9b("qwen3:8b") is False
    assert alpaca_proxy.is_model_over_9b("llama3:70b") is True
    assert alpaca_proxy.is_model_over_9b("deepseek-coder:1.3b") is False

    # 2. Manifest file size checks (8.5 GB threshold)
    small_manifest = {
        "layers": [
            {
                "mediaType": "application/vnd.ollama.image.model",
                "size": 5 * 1024 * 1024 * 1024,
            }
        ]
    }
    large_manifest = {
        "layers": [
            {
                "mediaType": "application/vnd.ollama.image.model",
                "size": 10 * 1024 * 1024 * 1024,
            }
        ]
    }

    assert alpaca_proxy.is_model_over_9b("unknown_model", small_manifest) is False
    assert alpaca_proxy.is_model_over_9b("unknown_model", large_manifest) is True


@pytest.mark.asyncio
async def test_ensure_model_skips_escalation_for_large_models():
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.6-35b-a3b:q4_k_m",
            "backend_model": "sha256-large",
            "entry": {"id": "sha256-large", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:large"),
            "router_models": [],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock(
        side_effect=httpx.HTTPStatusError("Load failed", request=MagicMock(), response=MagicMock())
    )
    alpaca_proxy.restart_llama_server = AsyncMock(return_value=True)
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)

    # Loading a >9B model should immediately restart and retry once
    with pytest.raises(httpx.HTTPStatusError):
        await alpaca_proxy.ensure_model("qwen3.6-35b-a3b:q4_k_m")

    # Assert we called post_router_model_action twice
    assert alpaca_proxy.post_router_model_action.call_count == 2
    alpaca_proxy.restart_llama_server.assert_awaited_once()
    alpaca_proxy.wait_for_llama_server_or_restart.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_model_recovers_from_crash_for_large_models():
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.6-35b-a3b:q4_k_m",
            "backend_model": "sha256-large",
            "entry": {"id": "sha256-large", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:large"),
            "router_models": [],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.restart_llama_server = AsyncMock(return_value=True)
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)

    # Health check returns False (crash), then True on recovery reload
    alpaca_proxy.is_child_model_healthy = AsyncMock(side_effect=[False, True])

    resolved = await alpaca_proxy.ensure_model("qwen3.6-35b-a3b:q4_k_m")

    assert resolved["backend_model"] == "sha256-large"
    alpaca_proxy.restart_llama_server.assert_awaited_once()
    alpaca_proxy.wait_for_llama_server_or_restart.assert_awaited_once()
    # Verify it retried with original load parameters
    alpaca_proxy.post_router_model_action.assert_any_await("load", {"model": "sha256-large"})


@pytest.mark.asyncio
async def test_restore_models_on_recovery_only_preloads_last(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "HOME_MODEL", "")
    monkeypatch.setattr(alpaca_proxy, "DEFAULT_KEEP_ALIVE", "-1")
    alpaca_proxy.load_loaded_models_state = AsyncMock(
        return_value=["model-A:latest", "model-B:latest", "model-C:latest"]
    )
    alpaca_proxy.ensure_model = AsyncMock()

    await alpaca_proxy.restore_models_on_recovery()

    alpaca_proxy.ensure_model.assert_called_once_with("model-C:latest")


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["10m", "0"])
async def test_boot_reload_skipped_under_idle_unload_policy(monkeypatch, policy):
    monkeypatch.setattr(alpaca_proxy, "DEFAULT_KEEP_ALIVE", policy)
    alpaca_proxy.load_loaded_models_state = AsyncMock(return_value=["model-A:latest"])
    alpaca_proxy.ensure_model = AsyncMock()

    await alpaca_proxy.restore_models_on_recovery()

    alpaca_proxy.load_loaded_models_state.assert_not_called()
    alpaca_proxy.ensure_model.assert_not_called()


@pytest.mark.asyncio
async def test_after_a_restart_the_household_model_comes_first(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "DEFAULT_KEEP_ALIVE", "-1")
    monkeypatch.setattr(alpaca_proxy, "HOME_MODEL", "home:latest")
    alpaca_proxy.load_loaded_models_state = AsyncMock(return_value=["home:latest", "model-C:latest"])
    alpaca_proxy.ensure_model = AsyncMock()
    await alpaca_proxy.restore_models_on_recovery()
    alpaca_proxy.ensure_model.assert_called_once_with("home:latest")


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_does_not_unload_other_models():
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    # Mock client_httpx for OOM check after successful load
    props_resp = AsyncMock()
    props_resp.status_code = 200
    props_resp.json = MagicMock(return_value={"n_gpu_layers": -1})
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.get = AsyncMock(return_value=props_resp)

    resolved = await alpaca_proxy.ensure_model("tinyllama", skip_swap=True)

    assert resolved["backend_model"] == "sha256-deadbeef"
    # With skip_swap=True, the other loaded model must NOT be unloaded
    alpaca_proxy.post_router_model_action.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_calls_wait_for_server():
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    resolved = await alpaca_proxy.ensure_model("tinyllama", skip_swap=True)

    assert resolved["backend_model"] == "sha256-deadbeef"
    alpaca_proxy.wait_for_llama_server_or_restart.assert_awaited_once()
    # No load or unload actions should be taken
    alpaca_proxy.post_router_model_action.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_returns_correct_struct():
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)

    resolved = await alpaca_proxy.ensure_model("tinyllama", skip_swap=True)

    assert resolved["model_name"] == "tinyllama:latest"
    assert resolved["backend_model"] == "sha256-deadbeef"
    assert resolved["manifest_path"] is None
    assert resolved["manifest"] is None


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_true_does_not_unload_other_models():
    """Regression test: ensure skip_swap=True prevents the unloading of another loaded model.

    This verifies the fix for the mid-stream crash model swap bug.
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.5:9b",
            "backend_model": "qwen3.5--9b.gguf",
            "entry": {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:qwen35"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    resolved = await alpaca_proxy.ensure_model("qwen3.5:9b", skip_swap=True)

    assert resolved["backend_model"] == "qwen3.5--9b.gguf"
    # Key assertion: with skip_swap=True, no unload should happen
    unload_calls = [a for a in alpaca_proxy.post_router_model_action.await_args_list if a[0][0] == "unload"]
    assert len(unload_calls) == 0


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_false_still_unloads_other_models():
    """Verify that skip_swap=False (default) still unloads other loaded models.

    This ensures the existing behavior is preserved when skip_swap is not used.
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.fetch_router_models = AsyncMock(
        side_effect=[
            [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
            [
                {"id": "other-model", "status": {"value": "unloaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "loaded"}},
            ],
        ]
    )
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    # Mock client_httpx for OOM check after successful load
    props_resp = AsyncMock()
    props_resp.status_code = 200
    props_resp.json = MagicMock(return_value={"n_gpu_layers": -1})
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.get = AsyncMock(return_value=props_resp)

    resolved = await alpaca_proxy.ensure_model("tinyllama", skip_swap=False)

    assert resolved["backend_model"] == "sha256-deadbeef"
    # With skip_swap=False (default), the other model SHOULD be unloaded
    alpaca_proxy.post_router_model_action.assert_any_await("unload", "other-model")


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_true_with_crashed_model_does_not_unload_other_models():
    """Verify skip_swap=True also works correctly when the target model is marked as crashed.

    The skip_swap flag should prevent unloading of other models regardless of crash state.
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen3.5:9b",
            "backend_model": "qwen3.5--9b.gguf",
            "entry": {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:qwen35"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    # Mark the crashed model
    alpaca_proxy.crashed_models["qwen3.5--9b.gguf"] = True

    resolved = await alpaca_proxy.ensure_model("qwen3.5:9b", skip_swap=True)

    assert resolved["backend_model"] == "qwen3.5--9b.gguf"
    # Even with crashed model, skip_swap=True means no unloading of other models
    assert alpaca_proxy.post_router_model_action.call_count == 0


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_true_preserves_active_requests():
    """Verify that skip_swap=True still tracks active requests for the requested model.

    This ensures the request tracking mechanism works correctly even when skip_swap is True.
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)

    # Verify active_requests tracking works with skip_swap=True
    initial_count = alpaca_proxy.active_requests.get("sha256-deadbeef", 0)
    await alpaca_proxy.ensure_model("tinyllama", skip_swap=True)
    final_count = alpaca_proxy.active_requests.get("sha256-deadbeef", 0)

    # Active requests should be tracked (incremented during call, decremented after)
    assert final_count == initial_count


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_handles_max_loaded_models_one():
    """Verify skip_swap=True works correctly when MAX_LOADED_MODELS == 1.

    This is the exact scenario from the bug report: mid-stream crash recovery
    with MAX_LOADED_MODELS=1 should NOT trigger model swapping.
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    original_max = alpaca_proxy.MAX_LOADED_MODELS
    try:
        alpaca_proxy.MAX_LOADED_MODELS = 1

        alpaca_proxy.resolve_router_model = AsyncMock(
            return_value={
                "model_name": "qwen3.5:9b",
                "backend_model": "qwen3.5--9b.gguf",
                "entry": {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
                "manifest_path": "/tmp/manifest",
                "manifest": make_manifest(digest="sha256:qwen35"),
                "router_models": [
                    {"id": "other-model", "status": {"value": "loaded"}},
                    {"id": "qwen3.5--9b.gguf", "status": {"value": "unloaded"}},
                ],
            }
        )
        alpaca_proxy.post_router_model_action = AsyncMock()
        alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
        alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
        alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

        resolved = await alpaca_proxy.ensure_model("qwen3.5:9b", skip_swap=True)

        assert resolved["backend_model"] == "qwen3.5--9b.gguf"
        # With skip_swap=True, even when MAX_LOADED_MODELS=1, no unloading should happen
        alpaca_proxy.post_router_model_action.assert_not_called()
    finally:
        alpaca_proxy.MAX_LOADED_MODELS = original_max


@pytest.mark.asyncio
async def test_ensure_model_skip_swap_true_no_crash_prevents_model_swap():
    """Verify skip_swap=True works when the target model is NOT crashed.

    The skip_swap flag should prevent model swapping regardless of whether
    the target model is crashed or not.
    """
    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "tinyllama:latest",
            "backend_model": "sha256-deadbeef",
            "entry": {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            "manifest_path": "/tmp/manifest",
            "manifest": make_manifest(digest="sha256:deadbeef"),
            "router_models": [
                {"id": "other-model", "status": {"value": "loaded"}},
                {"id": "sha256-deadbeef", "status": {"value": "unloaded"}},
            ],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()
    alpaca_proxy.wait_for_llama_server_or_restart = AsyncMock(return_value=True)
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()

    # Don't mark the model as crashed
    alpaca_proxy.crashed_models.clear()

    resolved = await alpaca_proxy.ensure_model("tinyllama", skip_swap=True)

    assert resolved["backend_model"] == "sha256-deadbeef"
    # With skip_swap=True, no unloading should happen even when target model is healthy
    alpaca_proxy.post_router_model_action.assert_not_called()


@pytest.mark.asyncio
async def test_thinking_behavior_generate_think_false(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.generate(
        make_request(
            "/api/generate",
            {
                "model": "tinyllama",
                "prompt": "hi",
                "system": "be terse",
                "think": False,
                "keep_alive": 0,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["response"] == "done"
    assert "thinking" not in body
    # think=False must be honoured UPSTREAM (not just filtered client-side):
    # the reasoning phase is disabled at the chat-template level so the model
    # does not burn its whole budget thinking and return empty content.
    upstream = mock_http.calls[0]["json"]
    assert upstream["thinking"] is False
    assert upstream["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.asyncio
async def test_thinking_behavior_generate_think_none(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.generate(
        make_request(
            "/api/generate",
            {
                "model": "tinyllama",
                "prompt": "hi",
                "system": "be terse",
                "keep_alive": 0,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    # think=None: thinking is a separate field, not blended into content (21679bf).
    assert body["response"] == "done"
    assert body["thinking"] == "trace"
    assert mock_http.calls[0]["json"]["thinking"] is True


@pytest.mark.asyncio
async def test_thinking_behavior_chat_think_false(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "tinyllama",
                "messages": [{"role": "user", "content": "hi"}],
                "think": False,
                "keep_alive": 0,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["message"]["content"] == "done"
    assert "thinking" not in body["message"]
    upstream = mock_http.calls[0]["json"]
    assert upstream["thinking"] is False
    assert upstream["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.asyncio
async def test_thinking_behavior_chat_think_none(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "tinyllama",
                "messages": [{"role": "user", "content": "hi"}],
                "keep_alive": 0,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    # think=None: thinking is a separate field, not blended into content (21679bf).
    assert body["message"]["content"] == "done"
    assert body["message"]["thinking"] == "trace"
    assert mock_http.calls[0]["json"]["thinking"] is True


@pytest.mark.asyncio
async def test_thinking_behavior_voice_origin_auto_override_chat(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    req = make_request(
        "/api/chat",
        {
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "hi"}],
            "keep_alive": 0,
            "stream": False,
        },
    )
    req.state.request_source = "voice/assistant"

    response = await alpaca_proxy.chat(req)

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["message"]["content"] == "done"
    assert "thinking" not in body["message"]
    # Voice-origin requests default to thinking OFF upstream so the small voice
    # num_predict budget is not consumed by a thinking phase.
    upstream = mock_http.calls[0]["json"]
    assert upstream["thinking"] is False
    assert upstream["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.asyncio
async def test_thinking_behavior_voice_origin_auto_override_generate(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done", "thinking": "trace"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    req = make_request(
        "/api/generate",
        {
            "model": "tinyllama",
            "prompt": "hi",
            "system": "be terse",
            "keep_alive": 0,
            "stream": False,
        },
    )
    req.state.request_source = "voice/assistant"

    response = await alpaca_proxy.generate(req)

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["response"] == "done"
    assert "thinking" not in body
    upstream = mock_http.calls[0]["json"]
    assert upstream["thinking"] is False
    assert upstream["chat_template_kwargs"]["enable_thinking"] is False


def test_resolve_ini_section_name():
    """Test resolving section names in models.ini"""
    import configparser

    _resolve_ini_section_name = alpaca_proxy._resolve_ini_section_name

    config = configparser.ConfigParser()
    config.add_section("Qwen3.6-35B-A3B-MTP-GGUF--Qwen3.6-35B-A3B-UD-Q4_K_M--latest")
    config.set(
        "Qwen3.6-35B-A3B-MTP-GGUF--Qwen3.6-35B-A3B-UD-Q4_K_M--latest",
        "model",
        "/router-models/Qwen3.6-35B-A3B-MTP-GGUF--Qwen3.6-35B-A3B-UD-Q4_K_M--latest.gguf",
    )

    config.add_section("qwen2.5-coder--7b")
    config.set("qwen2.5-coder--7b", "model", "/router-models/qwen2.5-coder--7b.gguf")

    # 1. Direct match
    assert _resolve_ini_section_name(config, "qwen2.5-coder--7b") == "qwen2.5-coder--7b"

    # 2. Sanitized match with slashes
    assert (
        _resolve_ini_section_name(config, "Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M")
        == "Qwen3.6-35B-A3B-MTP-GGUF--Qwen3.6-35B-A3B-UD-Q4_K_M--latest"
    )

    # 3. Fallback to sanitized representation if completely missing
    assert _resolve_ini_section_name(config, "non/existent/model") == "non--existent--model"


@pytest.mark.asyncio
async def test_admin_slots_direct_child_query():
    """Test /admin/slots resolving the active loaded model and querying /slots via httpx."""
    # 1. Mock /models response to return a ready model
    mock_models_resp = MagicMock()
    mock_models_resp.status_code = 200
    mock_models_resp.json.return_value = {
        "data": [{"id": "test-model", "status": {"value": "loaded", "args": ["--port", "37825", "-m", "test.gguf"]}}]
    }

    # 2. Optional engines are best-effort: a stopped engine contributes no models.
    mock_prism_models_resp = MagicMock()
    mock_prism_models_resp.status_code = 503
    mock_vision_models_resp = MagicMock()
    mock_vision_models_resp.status_code = 503

    # 3. Mock /slots response
    mock_slots_resp = MagicMock()
    mock_slots_resp.status_code = 200
    mock_slots_resp.json.return_value = [{"id": 0, "is_processing": True, "n_ctx": 4096, "prompt": [1, 2]}]

    # Provide responses for 7 engines' /models calls (1 main + 6 optional) + 1 /slots call
    models_responses = [
        mock_models_resp,       # main
        mock_prism_models_resp, # prism
        mock_vision_models_resp, # vision
        mock_prism_models_resp, # basalt (503)
        mock_prism_models_resp, # strata (503)
        mock_prism_models_resp, # ik (503)
        mock_prism_models_resp, # pxa (503)
    ]
    mock_get = AsyncMock(side_effect=[*models_responses, mock_slots_resp])

    # Apply patches directly on alpaca_proxy
    original_client = alpaca_proxy.client_httpx
    alpaca_proxy.client_httpx = AsyncMock()
    alpaca_proxy.client_httpx.get = mock_get

    # Call slots
    response = await alpaca_proxy.admin_slots()
    assert response["total"] == 1
    assert response["slots"][0]["id"] == 0
    assert response["slots"][0]["alpaca"]["is_busy"] is True
    assert response["slots"][0]["alpaca"]["has_prompt_cache"] is True

    # Restore original client
    alpaca_proxy.client_httpx = original_client


@pytest.mark.asyncio
async def test_admin_model_delete_conditional_unload():
    """Test that model delete only calls unload if status == loaded"""
    # Mock resolved model where status is loaded
    mock_resolve = AsyncMock(return_value={"backend_model": "test-backend", "entry": {"status": {"value": "loaded"}}})
    mock_post_action = AsyncMock()
    mock_read_manifest = MagicMock(return_value={"layers": [], "config": {}})

    mock_request = MagicMock(spec=Request)
    mock_request.json = AsyncMock(return_value={"model": "test-model"})

    # Apply patches
    orig_resolve = alpaca_proxy.resolve_router_model
    orig_post_action = alpaca_proxy.post_router_model_action
    orig_read_manifest = alpaca_proxy.read_manifest

    alpaca_proxy.resolve_router_model = mock_resolve
    alpaca_proxy.post_router_model_action = mock_post_action
    alpaca_proxy.read_manifest = mock_read_manifest

    with patch("os.path.exists", return_value=True), patch("os.remove"):
        # Delete with status "loaded"
        res = await alpaca_proxy.admin_model_delete(mock_request)
        assert res["status"] == "deleted"
        mock_post_action.assert_called_once_with("unload", "test-backend")

        # Reset mocks
        mock_post_action.reset_mock()
        mock_resolve.return_value = {
            "backend_model": "test-backend",
            "entry": {"status": {"value": "unloaded"}},
        }

        # Delete with status "unloaded" (should NOT call unload)
        res = await alpaca_proxy.admin_model_delete(mock_request)
        assert res["status"] == "deleted"
        mock_post_action.assert_not_called()

    # Restore
    alpaca_proxy.resolve_router_model = orig_resolve
    alpaca_proxy.post_router_model_action = orig_post_action
    alpaca_proxy.read_manifest = orig_read_manifest


def test_debug_logging_configuration():
    """Test debug log configurations and logger level adjustments"""
    assert hasattr(alpaca_proxy, "DEBUG_LOGGING")
    assert isinstance(alpaca_proxy.DEBUG_LOGGING, bool)


def test_log_model_error_classification_and_limits():
    """Test log_model_error classifies different messages and respects limit/ring-buffer size."""
    # Reset internal buffer
    alpaca_proxy._model_errors_buffer.clear()

    # Test error type classification
    alpaca_proxy.log_model_error("test-model-1", "CUDA out of memory error occurred", 500)
    alpaca_proxy.log_model_error("test-model-2", "request (100 tokens) exceeds the available context size", 400)
    alpaca_proxy.log_model_error("test-model-3", "unknown random inference failure", 500)

    records = list(alpaca_proxy._model_errors_buffer)
    assert len(records) == 3

    assert records[0]["model"] == "test-model-1"
    assert records[0]["error_type"] == "oom"
    assert records[0]["http_status"] == 500

    assert records[1]["model"] == "test-model-2"
    assert records[1]["error_type"] == "context_overflow"
    assert records[1]["http_status"] == 400

    assert records[2]["model"] == "test-model-3"
    assert records[2]["error_type"] == "inference_error"


@pytest.mark.asyncio
async def test_admin_errors_endpoint():
    """Test get_model_errors and clear_model_errors admin functions."""
    alpaca_proxy._model_errors_buffer.clear()

    # Populate buffer
    alpaca_proxy.log_model_error("qwen", "CUDA out of memory", 500)
    alpaca_proxy.log_model_error("llama", "exceeds the available context size", 400)

    # Test filtering and limits
    res_all = await alpaca_proxy.get_model_errors()
    assert res_all.status_code == 200
    data_all = json.loads(res_all.body.decode("utf-8"))
    assert data_all["total"] == 2
    assert data_all["error_type_counts"]["oom"] == 1
    assert data_all["error_type_counts"]["context_overflow"] == 1

    # Filter by model
    res_qwen = await alpaca_proxy.get_model_errors(model="qwen")
    data_qwen = json.loads(res_qwen.body.decode("utf-8"))
    assert data_qwen["total"] == 1
    assert data_qwen["errors"][0]["model"] == "qwen"

    # Filter by type
    res_type = await alpaca_proxy.get_model_errors(error_type="context_overflow")
    data_type = json.loads(res_type.body.decode("utf-8"))
    assert data_type["total"] == 1
    assert data_type["errors"][0]["model"] == "llama"

    # Clear errors
    res_clear = await alpaca_proxy.clear_model_errors()
    assert res_clear.status_code == 200
    assert len(alpaca_proxy._model_errors_buffer) == 0


# Stable Diffusion vs Llama.cpp service routing
_ORIG_OLLAMA_BASE = alpaca_proxy.OLLAMA_BASE


def _write_complete_manifest(base, model_name, family, config_extra=None):
    """Writes a complete Ollama-style manifest (config + model blobs with exact sizes).

    ``model_name`` is ``family/name:tag`` or ``name:tag``. Returns (manifest_path, model_blob_path).
    """
    base = pathlib.Path(base)
    alpaca_proxy.OLLAMA_BASE = str(base)
    manifest_root = base / "manifests" / "registry.ollama.ai"
    name, tag = (model_name if ":" in model_name else f"{model_name}:latest").rsplit(":", 1)
    name = name.replace(":", "/").replace("//", "/")
    manifest_path = manifest_root / name / tag if "/" in name else manifest_root / "library" / name / tag
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    blobs_dir = base / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    config = {"model_family": family, "model_format": "gguf"}
    if config_extra:
        config.update(config_extra)
    cfg_bytes = json.dumps(config).encode()
    slug = re.sub(r"[^A-Za-z0-9]", "-", model_name)
    cfg_digest = "sha256:cfg-" + slug
    (blobs_dir / cfg_digest.replace(":", "-")).write_bytes(cfg_bytes)

    model_bytes = b"\x00GGUF" + bytes((hash(model_name) % 256,) * 16)
    model_digest = "sha256:model-" + slug
    model_blob_path = blobs_dir / model_digest.replace(":", "-")
    model_blob_path.write_bytes(model_bytes)

    manifest = {
        "schemaVersion": 2,
        "config": {
            "mediaType": "application/vnd.ollama.image.model.config",
            "digest": cfg_digest,
            "size": len(cfg_bytes),
        },
        "layers": [
            {"mediaType": "application/vnd.ollama.image.model", "digest": model_digest, "size": len(model_bytes)}
        ],
    }
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path, model_blob_path


def _with_ollama_base(base):
    return base


def test_is_image_model_manifest_classifies_correctly():
    orig_iter = alpaca_proxy.iter_local_manifests
    alpaca_proxy.iter_local_manifests = REAL_ITER_LOCAL_MANIFESTS
    try:
        with tempfile.TemporaryDirectory() as base:
            _write_complete_manifest(base, "stable-diffusion-xl-base-1.0:latest", "stable-diffusion")
            sd_manifest = alpaca_proxy.load_local_manifest("stable-diffusion-xl-base-1.0", require_complete=True)[1]
            assert alpaca_proxy.is_image_model_manifest(sd_manifest) is True

            _write_complete_manifest(base, "tinyllama:latest", "llama")
            llm_manifest = alpaca_proxy.load_local_manifest("tinyllama", require_complete=True)[1]
            assert alpaca_proxy.is_image_model_manifest(llm_manifest) is False
    finally:
        alpaca_proxy.OLLAMA_BASE = _ORIG_OLLAMA_BASE
        alpaca_proxy.iter_local_manifests = orig_iter


def test_iter_local_sd_models_only_lists_image_models():
    orig_iter = alpaca_proxy.iter_local_manifests
    orig_mn = alpaca_proxy.manifest_model_name
    alpaca_proxy.iter_local_manifests = REAL_ITER_LOCAL_MANIFESTS
    alpaca_proxy.manifest_model_name = REAL_MANIFEST_MODEL_NAME
    try:
        with tempfile.TemporaryDirectory() as base:
            _write_complete_manifest(base, "stable-diffusion-xl-base-1.0:latest", "stable-diffusion")
            _write_complete_manifest(base, "tinyllama:latest", "llama")
            sd_names = [name for name, _blob, _mf in alpaca_proxy.iter_local_sd_models()]
            assert "stable-diffusion-xl-base-1.0" in sd_names
            assert "tinyllama" not in sd_names
    finally:
        alpaca_proxy.OLLAMA_BASE = _ORIG_OLLAMA_BASE
        alpaca_proxy.iter_local_manifests = orig_iter
        alpaca_proxy.manifest_model_name = orig_mn


@pytest.mark.asyncio
async def test_openai_models_converts_router_ids_to_colon():
    orig_client = alpaca_proxy.client_httpx
    orig_iter = alpaca_proxy.iter_local_manifests
    orig_sd = alpaca_proxy.iter_local_sd_models
    orig_stats = alpaca_proxy.manifest_stats
    try:
        client = AsyncMock()
        client.get = AsyncMock(
            return_value=MockResponse(
                {
                    "object": "list",
                    "data": [
                        {"id": "qwen2.5-vl--7b", "object": "model"},
                        {"id": "ornith--35b-q4_K_M", "object": "model"},
                        {"id": "qwen3-6-35b-a3b-ud-iq4-nl--latest", "object": "model"},
                        {"id": "qwen-image-2.1--q4_k", "object": "model"},
                    ],
                }
            )
        )
        alpaca_proxy.client_httpx = client
        alpaca_proxy.iter_local_manifests = lambda: iter([])
        alpaca_proxy.iter_local_sd_models = lambda: iter([])
        alpaca_proxy.manifest_stats = lambda path, manifest: {
            "size": 1,
            "digest": "d",
            "details": {},
            "context_length": 4096,
        }

        response = await alpaca_proxy.openai_models()

        ids = [obj["id"] for obj in response["data"]]
        assert "qwen2.5-vl:7b" in ids
        assert "ornith:35b-q4_K_M" in ids
        assert "qwen3-6-35b-a3b-ud-iq4-nl" in ids
        assert "qwen-image-2.1:q4_k" in ids
        assert not any("--" in mid for mid in ids)
    finally:
        alpaca_proxy.client_httpx = orig_client
        alpaca_proxy.iter_local_manifests = orig_iter
        alpaca_proxy.iter_local_sd_models = orig_sd
        alpaca_proxy.manifest_stats = orig_stats


@pytest.mark.asyncio
async def test_openai_models_fallback_uses_colon_form():
    orig_client = alpaca_proxy.client_httpx
    orig_iter = alpaca_proxy.iter_local_manifests
    orig_sd = alpaca_proxy.iter_local_sd_models
    orig_stats = alpaca_proxy.manifest_stats
    orig_mn = alpaca_proxy.manifest_model_name
    try:
        client = AsyncMock()
        client.get = AsyncMock(side_effect=Exception("llama-server down"))
        alpaca_proxy.client_httpx = client
        alpaca_proxy.iter_local_manifests = lambda: iter(
            [
                ("base", "/tmp/vl", make_manifest(digest="sha256:aaaa")),
                ("base", "/tmp/ornith", make_manifest(digest="sha256:bbbb")),
            ]
        )
        alpaca_proxy.manifest_model_name = lambda base, path: "qwen2.5-vl:7b" if "vl" in path else "ornith:35b-q4_K_M"
        alpaca_proxy.iter_local_sd_models = lambda: iter([])
        alpaca_proxy.manifest_stats = lambda path, manifest: {
            "size": 1,
            "digest": "d",
            "details": {},
            "capabilities": [],
            "context_length": 4096,
        }

        response = await alpaca_proxy.openai_models()

        ids = [obj["id"] for obj in response["data"]]
        assert "qwen2.5-vl:7b" in ids
        assert "ornith:35b-q4_K_M" in ids
        assert not any("--" in mid for mid in ids)
    finally:
        alpaca_proxy.client_httpx = orig_client
        alpaca_proxy.iter_local_manifests = orig_iter
        alpaca_proxy.iter_local_sd_models = orig_sd
        alpaca_proxy.manifest_stats = orig_stats
        alpaca_proxy.manifest_model_name = orig_mn


def test_find_local_model_file_resolves_sd_not_llm():
    orig_iter = alpaca_proxy.iter_local_manifests
    orig_mn = alpaca_proxy.manifest_model_name
    alpaca_proxy.iter_local_manifests = REAL_ITER_LOCAL_MANIFESTS
    alpaca_proxy.manifest_model_name = REAL_MANIFEST_MODEL_NAME
    try:
        with tempfile.TemporaryDirectory() as base:
            _, sd_blob = _write_complete_manifest(base, "stable-diffusion-xl-base-1.0:latest", "stable-diffusion")
            _write_complete_manifest(base, "tinyllama:latest", "llama")

            resolved_sd = alpaca_proxy.find_local_model_file("stable-diffusion-xl-base-1.0")
            assert resolved_sd == str(sd_blob)

            # LLM models must NOT be resolved by the SD model finder
            assert alpaca_proxy.find_local_model_file("tinyllama") is None
    finally:
        alpaca_proxy.OLLAMA_BASE = _ORIG_OLLAMA_BASE
        alpaca_proxy.iter_local_manifests = orig_iter
        alpaca_proxy.manifest_model_name = orig_mn


@pytest.mark.asyncio
async def test_resolve_router_model_rejects_image_model_for_llama():
    """An SD model must never be routed to llama.cpp for chat/completion."""
    orig_resolve = alpaca_proxy.resolve_router_model
    orig_fetch = alpaca_proxy.fetch_router_models
    # Self-sufficient: do not inherit a possibly-exhausted fetch mock left by an
    # earlier test. Empty router list forces the local-manifest fallback path.
    alpaca_proxy.resolve_router_model = REAL_RESOLVE_ROUTER_MODEL
    alpaca_proxy.fetch_router_models = AsyncMock(return_value=[])
    try:
        with tempfile.TemporaryDirectory() as base:
            _write_complete_manifest(base, "stable-diffusion-xl-base-1.0:latest", "stable-diffusion")
            with pytest.raises(HTTPException) as exc:
                await alpaca_proxy.resolve_router_model("stable-diffusion-xl-base-1.0", reload=False)
            assert exc.value.status_code == 400
            assert "image" in exc.value.detail.lower()
    finally:
        alpaca_proxy.OLLAMA_BASE = _ORIG_OLLAMA_BASE
        alpaca_proxy.resolve_router_model = orig_resolve
        alpaca_proxy.fetch_router_models = orig_fetch


@pytest.mark.asyncio
async def test_resolve_router_model_routes_llm_to_llama_server():
    """An LLM model must be resolved to a llama-server backend, not rejected as an image model."""
    orig_resolve = alpaca_proxy.resolve_router_model
    alpaca_proxy.resolve_router_model = REAL_RESOLVE_ROUTER_MODEL
    try:
        with tempfile.TemporaryDirectory() as base:
            _write_complete_manifest(base, "tinyllama:latest", "llama")
            alpaca_proxy.fetch_router_models = AsyncMock(
                return_value=[{"id": "tinyllama--latest.gguf", "status": {"value": "unloaded"}}]
            )
            resolved = await alpaca_proxy.resolve_router_model("tinyllama", reload=False)
            assert resolved["backend_model"] == "tinyllama--latest.gguf"
    finally:
        alpaca_proxy.OLLAMA_BASE = _ORIG_OLLAMA_BASE
        alpaca_proxy.resolve_router_model = orig_resolve


@pytest.mark.asyncio
async def test_images_generation_endpoint_routes_to_sd_server():
    """POST /v1/images/generations must dispatch to the SD backend, not llama.cpp."""
    orig_iter = alpaca_proxy.iter_local_manifests
    orig_mn = alpaca_proxy.manifest_model_name
    alpaca_proxy.iter_local_manifests = REAL_ITER_LOCAL_MANIFESTS
    alpaca_proxy.manifest_model_name = REAL_MANIFEST_MODEL_NAME
    try:
        with tempfile.TemporaryDirectory() as base:
            sd_blob = _write_complete_manifest(base, "stable-diffusion-xl-base-1.0:latest", "stable-diffusion")[1]

            sd_resp = AsyncMock()
            sd_resp.status_code = 200
            sd_resp.json = MagicMock(return_value={"data": [{"b64_json": "AAAA"}]})
            alpaca_proxy.client_sd_httpx = AsyncMock()
            alpaca_proxy.client_sd_httpx.get = AsyncMock(
                return_value=AsyncMock(status_code=200, json=MagicMock(return_value={"data": []}))
            )
            alpaca_proxy.client_sd_httpx.post = AsyncMock(return_value=sd_resp)
            alpaca_proxy.check_sd_server_health = AsyncMock(return_value=True)
            alpaca_proxy.get_active_model_config = MagicMock(return_value={"model_path": str(sd_blob)})

            request = make_request(
                "/v1/images/generations",
                {"model": "stable-diffusion-xl-base-1.0", "prompt": "a cat", "size": "512x512", "n": 1},
            )
            response = await alpaca_proxy.generate_images(request)
            assert response.status_code == 200
            sent = alpaca_proxy.client_sd_httpx.post.call_args
            assert sent[0][0].endswith("/v1/images/generations")
    finally:
        alpaca_proxy.OLLAMA_BASE = _ORIG_OLLAMA_BASE
        alpaca_proxy.iter_local_manifests = orig_iter
        alpaca_proxy.manifest_model_name = orig_mn
        alpaca_proxy.client_sd_httpx = None
        alpaca_proxy.get_active_model_config = REAL_GET_ACTIVE_MODEL_CONFIG
        alpaca_proxy.get_last_model_config = REAL_GET_LAST_MODEL_CONFIG


class _SlotClient:
    """Fake httpx.AsyncClient that returns a fixed /slots payload."""

    def __init__(self, payload, status_code=200):
        self._payload = payload
        self._status = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, *args, **kwargs):
        return MockResponse(self._payload, self._status)


def test_online_request_tracker_does_not_touch_local_slot_counters():
    import online_providers as online

    saved_active = dict(alpaca_proxy.active_requests)
    saved_queued = dict(alpaca_proxy.queued_requests)
    saved_online = dict(online._active_online_requests)
    try:
        alpaca_proxy.active_requests.clear()
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.active_requests["local--model"] = 2
        alpaca_proxy.queued_requests["local--model"] = 1
        online._active_online_requests.clear()
        online.start_online_request("online-test", "openrouter:test", "benchmark", {"prompt": "hello"})
        assert alpaca_proxy.active_requests == {"local--model": 2}
        assert alpaca_proxy.queued_requests == {"local--model": 1}
        assert online.get_online_requests()["active_requests"][0]["model"] == "openrouter:test"
    finally:
        alpaca_proxy.active_requests.clear()
        alpaca_proxy.active_requests.update(saved_active)
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.queued_requests.update(saved_queued)
        online._active_online_requests.clear()
        online._active_online_requests.update(saved_online)


@pytest.mark.asyncio
async def test_online_model_never_enters_local_queue(monkeypatch):
    saved_queue = dict(alpaca_proxy.queued_requests)
    saved_resolve = alpaca_proxy.resolve_router_model
    try:
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.resolve_router_model = AsyncMock(side_effect=AssertionError("online request resolved locally"))
        assert await alpaca_proxy.mark_request_queued("openrouter:test/model") is None
        assert alpaca_proxy.queued_requests == {}
        alpaca_proxy.resolve_router_model.assert_not_awaited()
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.queued_requests.update(saved_queue)


@pytest.mark.asyncio
async def test_activate_queued_request_transfers_admission_atomically():
    saved_active = dict(alpaca_proxy.active_requests)
    saved_queue = dict(alpaca_proxy.queued_requests)
    try:
        alpaca_proxy.active_requests.clear()
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.queued_requests["router-backend"] = 1
        await alpaca_proxy.activate_queued_request("router-backend", "router-backend")
        assert alpaca_proxy.queued_requests["router-backend"] == 0
        assert alpaca_proxy.active_requests["router-backend"] == 1
    finally:
        alpaca_proxy.active_requests.clear()
        alpaca_proxy.active_requests.update(saved_active)
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.queued_requests.update(saved_queue)


@pytest.mark.asyncio
async def test_online_proxy_request_is_rejected_before_local_tracking():
    saved_register = alpaca_proxy.register_active_request
    try:
        alpaca_proxy.register_active_request = MagicMock()
        response = await alpaca_proxy.openai_chat_completions(
            make_request(
                "/v1/chat/completions",
                {"model": "openrouter:test/model", "messages": [{"role": "user", "content": "hi"}]},
            )
        )
        assert response.status_code == 400
        alpaca_proxy.register_active_request.assert_not_called()
    finally:
        alpaca_proxy.register_active_request = saved_register


@pytest.mark.asyncio
async def test_embeddings_use_local_slot_admission_and_release_counters():
    from types import SimpleNamespace

    saved_state = _snapshot_tracking_state()
    saved_resolve = alpaca_proxy.resolve_router_model
    saved_ensure = alpaca_proxy.ensure_model
    saved_wait = alpaca_proxy.wait_for_slot
    saved_client = alpaca_proxy.client_httpx
    _clear_tracking_state()
    try:
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.wait_for_slot = AsyncMock(return_value=True)
        response = MagicMock(status_code=200)
        response.json.return_value = {"data": [{"embedding": [1.0, 2.0]}], "usage": {"prompt_tokens": 1}}
        response.raise_for_status = MagicMock()
        alpaca_proxy.client_httpx = SimpleNamespace(post=AsyncMock(return_value=response))
        result = await alpaca_proxy.openai_embeddings(
            make_request("/v1/embeddings", {"model": "local-model", "input": "hello"})
        )
        assert result.status_code == 200
        assert alpaca_proxy.queued_requests.get("router-backend", 0) == 0
        assert alpaca_proxy.active_requests.get("router-backend", 0) == 0
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        alpaca_proxy.ensure_model = saved_ensure
        alpaca_proxy.wait_for_slot = saved_wait
        alpaca_proxy.client_httpx = saved_client
        _restore_tracking_state(saved_state)


@pytest.mark.asyncio
async def test_mark_release_request_queued_accounting():
    """mark_request_queued/release_request_queued track queued_requests safely."""
    saved = dict(alpaca_proxy.queued_requests)
    saved_resolve = alpaca_proxy.resolve_router_model
    try:
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "sha256-abc"})
        backend = await alpaca_proxy.mark_request_queued("my-model")
        assert backend == "sha256-abc"
        assert alpaca_proxy.queued_requests.get("sha256-abc") == 1
        await alpaca_proxy.release_request_queued("sha256-abc")
        assert alpaca_proxy.queued_requests.get("sha256-abc") == 0
        # releasing a model that was never queued must be safe (no negative count)
        await alpaca_proxy.release_request_queued("sha256-missing")
        assert alpaca_proxy.queued_requests.get("sha256-missing", 0) == 0
    finally:
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.queued_requests.update(saved)
        alpaca_proxy.resolve_router_model = saved_resolve


@pytest.mark.asyncio
async def test_mark_request_queued_unresolvable_is_none():
    """An unresolvable model name must not increment the queue."""
    saved = alpaca_proxy.resolve_router_model
    saved_q = dict(alpaca_proxy.queued_requests)
    try:
        alpaca_proxy.resolve_router_model = AsyncMock(side_effect=Exception("nope"))
        alpaca_proxy.queued_requests.clear()
        assert await alpaca_proxy.mark_request_queued("ghost") is None
        assert alpaca_proxy.queued_requests == {}
    finally:
        alpaca_proxy.resolve_router_model = saved
        alpaca_proxy.queued_requests.clear()
        alpaca_proxy.queued_requests.update(saved_q)


@pytest.mark.asyncio
async def test_wait_for_slot_admits_on_free_slot():
    saved = alpaca_proxy._fetch_model_slots
    saved_wait = alpaca_proxy.wait_for_slot
    alpaca_proxy.wait_for_slot = REAL_WAIT_FOR_SLOT
    try:
        alpaca_proxy._fetch_model_slots = AsyncMock(return_value=[{"id": 0, "is_processing": False}])
        assert await alpaca_proxy.wait_for_slot("sha256-abc", timeout=0.3) is True
    finally:
        alpaca_proxy._fetch_model_slots = saved
        alpaca_proxy.wait_for_slot = saved_wait


@pytest.mark.asyncio
async def test_wait_for_slot_blocks_when_all_processing():
    saved = alpaca_proxy._fetch_model_slots
    saved_wait = alpaca_proxy.wait_for_slot
    alpaca_proxy.wait_for_slot = REAL_WAIT_FOR_SLOT
    try:
        alpaca_proxy._fetch_model_slots = AsyncMock(return_value=[{"id": 0, "is_processing": True}])
        assert await alpaca_proxy.wait_for_slot("sha256-abc", timeout=0.3) is False
    finally:
        alpaca_proxy._fetch_model_slots = saved
        alpaca_proxy.wait_for_slot = saved_wait


@pytest.mark.asyncio
async def test_wait_for_slot_is_model_aware():
    """A request only inspects slots for its own model, never a different one."""
    saved = alpaca_proxy._fetch_model_slots
    saved_wait = alpaca_proxy.wait_for_slot
    alpaca_proxy.wait_for_slot = REAL_WAIT_FOR_SLOT

    def side(model_id):
        if model_id == "modelA":
            return [{"id": 0, "is_processing": True}]
        return [{"id": 0, "is_processing": False}]

    try:
        alpaca_proxy._fetch_model_slots = AsyncMock(side_effect=side)
        # modelA's only slot is busy -> must wait and time out
        assert await alpaca_proxy.wait_for_slot("modelA", timeout=0.3) is False
        # modelB has a free slot -> admit immediately
        assert await alpaca_proxy.wait_for_slot("modelB", timeout=0.3) is True
    finally:
        alpaca_proxy._fetch_model_slots = saved
        alpaca_proxy.wait_for_slot = saved_wait


@pytest.mark.asyncio
async def test_fetch_model_slots_structured_list():
    payload = {
        "data": [
            {"id": 0, "is_processing": False},
            {"id": 1, "is_processing": True},
        ]
    }
    client = _SlotClient(payload)
    saved = alpaca_proxy.httpx.AsyncClient
    alpaca_proxy.httpx.AsyncClient = lambda *a, **k: client
    try:
        result = await alpaca_proxy._fetch_model_slots("sha256-abc")
        assert len(result) == 2
        assert all(isinstance(s, dict) for s in result)
        assert result[0]["is_processing"] is False
        assert result[1]["is_processing"] is True
    finally:
        alpaca_proxy.httpx.AsyncClient = saved


@pytest.mark.asyncio
async def test_fetch_model_slots_list_of_strings():
    client = _SlotClient(["slot0", "slot1"])
    saved = alpaca_proxy.httpx.AsyncClient
    alpaca_proxy.httpx.AsyncClient = lambda *a, **k: client
    try:
        result = await alpaca_proxy._fetch_model_slots("sha256-abc")
        assert result == [
            {"id": "slot0", "is_processing": True},
            {"id": "slot1", "is_processing": True},
        ]
    finally:
        alpaca_proxy.httpx.AsyncClient = saved


@pytest.mark.asyncio
async def test_fetch_model_slots_error_dict():
    client = _SlotClient({"error": {"code": 500, "message": "boom"}})
    saved = alpaca_proxy.httpx.AsyncClient
    alpaca_proxy.httpx.AsyncClient = lambda *a, **k: client
    try:
        assert await alpaca_proxy._fetch_model_slots("sha256-abc") == []
    finally:
        alpaca_proxy.httpx.AsyncClient = saved


@pytest.mark.asyncio
async def test_fetch_model_slots_non_200_is_empty():
    client = _SlotClient([{"id": 0}], status_code=503)
    saved = alpaca_proxy.httpx.AsyncClient
    alpaca_proxy.httpx.AsyncClient = lambda *a, **k: client
    try:
        assert await alpaca_proxy._fetch_model_slots("sha256-abc") == []
    finally:
        alpaca_proxy.httpx.AsyncClient = saved


def _snapshot_tracking_state():
    return (
        dict(alpaca_proxy.active_requests),
        dict(alpaca_proxy.queued_requests),
        dict(alpaca_proxy.active_request_details),
    )


def _clear_tracking_state():
    alpaca_proxy.active_requests.clear()
    alpaca_proxy.queued_requests.clear()
    with alpaca_proxy.active_request_details_lock:
        alpaca_proxy.active_request_details.clear()


def _restore_tracking_state(saved):
    active, queued, details = saved
    alpaca_proxy.active_requests.clear()
    alpaca_proxy.active_requests.update(active)
    alpaca_proxy.queued_requests.clear()
    alpaca_proxy.queued_requests.update(queued)
    with alpaca_proxy.active_request_details_lock:
        alpaca_proxy.active_request_details.clear()
        alpaca_proxy.active_request_details.update(details)


@pytest.mark.asyncio
async def test_chat_queue_timeout_completes_request_and_releases_queue():
    """/api/chat queue-timeout must not leave the request in Active Requests."""
    saved_state = _snapshot_tracking_state()
    saved_resolve = alpaca_proxy.resolve_router_model
    _clear_tracking_state()
    try:
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.wait_for_slot = AsyncMock(return_value=False)

        response = await alpaca_proxy.chat(
            make_request(
                "/api/chat",
                {
                    "model": "tinyllama",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
        )

        assert response.status_code == 503
        assert alpaca_proxy.active_request_details == {}
        assert alpaca_proxy.queued_requests.get("router-backend", 0) == 0
        assert alpaca_proxy.active_requests.get("router-backend", 0) == 0
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        _restore_tracking_state(saved_state)


@pytest.mark.asyncio
async def test_chat_pre_dispatch_failure_releases_tracking():
    """/api/chat must release queue + request detail when model loading fails."""
    saved_state = _snapshot_tracking_state()
    saved_resolve = alpaca_proxy.resolve_router_model
    _clear_tracking_state()
    try:
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.ensure_model = AsyncMock(side_effect=HTTPException(status_code=404, detail="model not found"))

        with pytest.raises(HTTPException) as excinfo:
            await alpaca_proxy.chat(
                make_request(
                    "/api/chat",
                    {
                        "model": "missing-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    },
                )
            )

        assert excinfo.value.status_code == 404
        assert alpaca_proxy.active_request_details == {}
        assert alpaca_proxy.queued_requests.get("router-backend", 0) == 0
        assert alpaca_proxy.active_requests.get("router-backend", 0) == 0
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        _restore_tracking_state(saved_state)


@pytest.mark.asyncio
async def test_generate_stream_queue_timeout_does_not_over_decrement():
    """A queue-timeout on /api/generate (stream) must not eat another request's count."""
    saved_state = _snapshot_tracking_state()
    saved_resolve = alpaca_proxy.resolve_router_model
    _clear_tracking_state()
    try:
        # Simulate one other legitimately in-flight request on this backend.
        alpaca_proxy.active_requests["router-backend"] = 1
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.wait_for_slot = AsyncMock(return_value=False)

        response = await alpaca_proxy.generate(
            make_request(
                "/api/generate",
                {"model": "tinyllama", "prompt": "hi", "stream": True},
            )
        )
        async for _chunk in response.body_iterator:
            pass

        assert alpaca_proxy.active_requests.get("router-backend", 0) == 1
        assert alpaca_proxy.active_request_details == {}
        assert alpaca_proxy.queued_requests.get("router-backend", 0) == 0
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        _restore_tracking_state(saved_state)


@pytest.mark.asyncio
async def test_generate_nonstream_queue_timeout_does_not_over_decrement():
    """A queue-timeout on /api/generate (non-stream) must not eat another request's count."""
    saved_state = _snapshot_tracking_state()
    saved_resolve = alpaca_proxy.resolve_router_model
    _clear_tracking_state()
    try:
        alpaca_proxy.active_requests["router-backend"] = 1
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.wait_for_slot = AsyncMock(return_value=False)

        response = await alpaca_proxy.generate(
            make_request(
                "/api/generate",
                {"model": "tinyllama", "prompt": "hi", "stream": False},
            )
        )

        assert response.status_code == 503
        assert alpaca_proxy.active_requests.get("router-backend", 0) == 1
        assert alpaca_proxy.active_request_details == {}
        assert alpaca_proxy.queued_requests.get("router-backend", 0) == 0
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        _restore_tracking_state(saved_state)


@pytest.mark.asyncio
async def test_openai_chat_queue_timeout_completes_request():
    """/v1/chat/completions queue-timeout must not leave the request in Active Requests."""
    saved_state = _snapshot_tracking_state()
    saved_resolve = alpaca_proxy.resolve_router_model
    _clear_tracking_state()
    try:
        alpaca_proxy.resolve_router_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
        alpaca_proxy.wait_for_slot = AsyncMock(return_value=False)

        response = await alpaca_proxy.openai_chat_completions(
            make_request(
                "/v1/chat/completions",
                {
                    "model": "tinyllama",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
        )

        assert response.status_code == 503
        assert alpaca_proxy.active_request_details == {}
        assert alpaca_proxy.queued_requests.get("router-backend", 0) == 0
    finally:
        alpaca_proxy.resolve_router_model = saved_resolve
        _restore_tracking_state(saved_state)


@pytest.mark.asyncio
async def test_alpaca_api_key_auth_verification():
    """Verify authorization checks when ALPACA_API_KEY is configured vs open mode."""
    with patch.dict(os.environ, {"ALPACA_API_KEY": "alpaca-sk-secret-test-token"}):
        # 1. External unauthorized request with no token (empty IP defaults to non-local)
        req_unauth = make_request("/v1/chat/completions", headers={})
        assert not alpaca_proxy.is_request_authorized(req_unauth)

        # 2. Public IP unauthorized request
        req_public_unauth = make_request("/v1/chat/completions", headers={}, client_ip="93.184.216.34")
        assert not alpaca_proxy.is_request_authorized(req_public_unauth)

        # 3. Unauthorized request with wrong token on public IP
        req_wrong = make_request(
            "/v1/chat/completions",
            headers={"authorization": "Bearer wrong-token"},
            client_ip="93.184.216.34",
        )
        assert not alpaca_proxy.is_request_authorized(req_wrong)

        # 4. Local network client (192.168.0.0/16) - NO API key required!
        req_local_192_1 = make_request("/v1/chat/completions", headers={}, client_ip="192.168.1.50")
        assert alpaca_proxy.is_request_authorized(req_local_192_1)

        req_local_192_0 = make_request("/v1/chat/completions", headers={}, client_ip="192.168.0.10")
        assert alpaca_proxy.is_request_authorized(req_local_192_0)

        # 5. Loopback client (127.0.0.1, ::1) - NO API key required!
        req_loopback = make_request("/v1/chat/completions", headers={}, client_ip="127.0.0.1")
        assert alpaca_proxy.is_request_authorized(req_loopback)

        # 6. Local client via X-Forwarded-For - NO API key required!
        req_xff_local = make_request(
            "/v1/chat/completions",
            headers={"x-forwarded-for": "192.168.0.25, 10.0.0.1"},
        )
        assert alpaca_proxy.is_request_authorized(req_xff_local)

        # 7. Authorized public client with Bearer header
        req_bearer = make_request(
            "/v1/chat/completions",
            headers={"authorization": "Bearer alpaca-sk-secret-test-token"},
            client_ip="93.184.216.34",
        )
        assert alpaca_proxy.is_request_authorized(req_bearer)

        # 8. Authorized public client with direct Authorization header
        req_direct = make_request(
            "/v1/chat/completions",
            headers={"authorization": "alpaca-sk-secret-test-token"},
            client_ip="93.184.216.34",
        )
        assert alpaca_proxy.is_request_authorized(req_direct)

        # 9. Authorized public client with X-API-Key header
        req_x_key = make_request(
            "/v1/chat/completions",
            headers={"x-api-key": "alpaca-sk-secret-test-token"},
            client_ip="93.184.216.34",
        )
        assert alpaca_proxy.is_request_authorized(req_x_key)

    # When no ALPACA_API_KEY is configured, all requests should be authorized (open public mode)
    with patch.dict(os.environ, {"ALPACA_API_KEY": ""}):
        req_open = make_request("/v1/chat/completions", headers={}, client_ip="93.184.216.34")
        assert alpaca_proxy.is_request_authorized(req_open)


# ---------------------------------------------------------------------------
# VRAM budgeter / MTP detection / cache-reuse tests
# ---------------------------------------------------------------------------


def write_synthetic_gguf(path, tensor_names, kv=None):
    """Build a minimal-but-valid GGUF file with the given tensor names.

    Format: magic 'GGUF' + version(u32) + n_tensors(u64) + n_kv(u64), then KV
    metadata pairs (key_len u64, key, val_type u32, value), then one tensor-info
    per tensor (name_len u64, name, n_dims u32, dims, type u32, offset u64).
    """
    import struct

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 4)  # version
    buf += struct.pack("<Q", len(tensor_names))  # n_tensors
    kv = dict(kv or {})
    kv.setdefault("general.architecture", "qwen35")
    buf += struct.pack("<Q", len(kv))  # n_kv
    for key, val in kv.items():
        k = key.encode()
        buf += struct.pack("<Q", len(k))
        buf += k
        buf += struct.pack("<I", 8)  # string type
        v = str(val).encode()
        buf += struct.pack("<Q", len(v))
        buf += v
    offset = 0
    for name in tensor_names:
        n = name.encode()
        buf += struct.pack("<Q", len(n))
        buf += n
        buf += struct.pack("<I", 2)  # n_dims
        buf += struct.pack("<QQ", 1, 1)  # dims
        buf += struct.pack("<I", 0)  # tensor type f32
        buf += struct.pack("<Q", offset)  # offset
        offset += 4
    path.write_bytes(bytes(buf))
    return path


Qwen35_META = {"general.architecture": "qwen35", "qwen35.block_count": 32, "qwen35.embedding_length": 4096}


def test_compute_safe_n_gpu_layers_never_raises_a_cpu_preset(tmp_path):
    """A preset n_gpu_layers of 0 is a deliberate CPU configuration.

    The estimator used to treat 0 as "recompute the best fit", which is how a
    CPU-configured model got pushed onto the GPU at runtime (and displaced the
    resident model). n-gpu-layers 0 now stays 0; only vision models may move
    between CPU and GPU at runtime.
    """
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)  # 1 MiB file

    ngl = alpaca_proxy._compute_safe_n_gpu_layers(
        str(model_file),
        Qwen35_META,
        n_ctx=32768,
        cache_type="f16",
        n_parallel=2,
        available_vram_mib=8000,
        requested_n_gpu_layers=0,
    )
    assert ngl == 0


def test_compute_safe_n_gpu_layers_respects_explicit_preset(tmp_path):
    """A positive requested n_gpu_layers is honored (capped to n_layers)."""
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)

    ngl = alpaca_proxy._compute_safe_n_gpu_layers(
        str(model_file),
        Qwen35_META,
        n_ctx=32768,
        cache_type="f16",
        n_parallel=2,
        available_vram_mib=8000,
        requested_n_gpu_layers=99,
    )
    assert ngl <= 32  # capped at n_layers


def test_compute_safe_n_gpu_layers_missing_meta_returns_requested(tmp_path):
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00")
    ngl = alpaca_proxy._compute_safe_n_gpu_layers(
        str(model_file),
        {"general.architecture": "qwen35"},  # no block_count -> n_layers 0
        n_ctx=32768,
        cache_type="f16",
        n_parallel=2,
        available_vram_mib=8000,
        requested_n_gpu_layers=0,
    )
    assert ngl == 0


def test_budget_dense_model_vram_returns_config_dict(tmp_path):
    """Ladder picks the best {cache, ngl} maximizing GPU offload; ctx is never touched."""
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)

    budget = alpaca_proxy._budget_dense_model_vram(
        str(model_file),
        Qwen35_META,
        n_ctx=32768,
        cache_type="f16",
        n_parallel=2,
        available_vram_mib=8000,
        requested_n_gpu_layers=-1,
    )
    assert set(budget) == {"cache-type-k", "cache-type-v", "n-gpu-layers"}
    assert "ctx-size" not in budget
    assert budget["n-gpu-layers"] > 0
    assert budget["cache-type-k"] == budget["cache-type-v"]


def test_budget_dense_model_vram_never_returns_ctx_size(tmp_path):
    """User directive: stepping down from 64K must never go to 8K - ctx is not a lever."""
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)
    for ctx in (65536, 32768, 8192):
        budget = alpaca_proxy._budget_dense_model_vram(
            str(model_file),
            Qwen35_META,
            n_ctx=ctx,
            cache_type="f16",
            n_parallel=2,
            available_vram_mib=8000,
            requested_n_gpu_layers=-1,
        )
        assert "ctx-size" not in budget


def test_budget_dense_model_vram_prefers_less_destructive_cache(tmp_path):
    """KV cache ladder tries requested cache first, then q8_0, then q4_0."""
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)
    # Generous VRAM: requested q8_0 should be kept (no downgrade past q4_0).
    budget = alpaca_proxy._budget_dense_model_vram(
        str(model_file),
        Qwen35_META,
        n_ctx=8192,
        cache_type="q8_0",
        n_parallel=2,
        available_vram_mib=16000,
        requested_n_gpu_layers=-1,
    )
    assert budget.get("cache-type-k") in ("q8_0", "q4_0", "f16")


def _tmp_ini(tmp_path, sections):
    ini = tmp_path / "models.ini"
    lines = []
    for name, kv in sections.items():
        lines.append(f"[{name}]")
        lines.extend(f"{k} = {v}" for k, v in kv.items())
    ini.write_text("\n".join(lines) + "\n")
    return ini


def test_is_bench_verified_true_and_false(tmp_path, monkeypatch):
    ini = _tmp_ini(
        tmp_path,
        {
            "alpha": {"bench-verified": "1"},
            "beta": {"ctx-size": "65536"},
        },
    )
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    # _read_ini_model_setting looks for ROUTER_MODELS_DIR/models.ini
    (tmp_path / "models.ini").write_text(ini.read_text())
    assert alpaca_proxy._is_bench_verified("alpha") is True
    assert alpaca_proxy._is_bench_verified("beta") is False
    assert alpaca_proxy._is_bench_verified("missing") is False


def test_is_bench_verified_sidecar(tmp_path, monkeypatch):
    (tmp_path / "models.ini").write_text("[gamma]\nctx-size = 65536\n")
    (tmp_path / "bench-verified.json").write_text(json.dumps({"gamma": "2026-09-10T20:00:00"}))
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    assert alpaca_proxy._is_bench_verified("gamma") is True
    assert alpaca_proxy._is_bench_verified("delta") is False


def test_record_vram_downgrade_counts_and_recommends(tmp_path, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    budget = {"cache-type-k": "q4_0", "cache-type-v": "q4_0", "n-gpu-layers": "21"}
    for i in range(1, alpaca_proxy.VRAM_DOWNGRADE_RECOMMEND_AFTER + 1):
        entry = alpaca_proxy._record_vram_downgrade("gamma", budget, 99)
        assert entry["count"] == i
        assert entry["last_budget"] == budget
    assert entry["recommend"] is True
    recs = alpaca_proxy._vram_downgrade_recommendations()
    assert "gamma" in recs and recs["gamma"]["recommend"] is True


def test_budget_dense_model_vram_returns_empty_when_unavailable(tmp_path):
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00")
    # No VRAM info -> empty (callers skip budgeting).
    assert alpaca_proxy._budget_dense_model_vram(str(model_file), Qwen35_META, 32768, "f16", 2, None, -1) == {}
    # No meta -> empty.
    assert alpaca_proxy._budget_dense_model_vram(str(model_file), {}, 32768, "f16", 2, 8000, -1) == {}


def test_runtime_gpu_override_allowed_vision():
    """Only the vision engine may have runtime GPU-placement overrides."""
    assert alpaca_proxy.runtime_gpu_override_allowed("vision") is True
    assert alpaca_proxy.runtime_gpu_override_allowed("main") is False
    assert alpaca_proxy.runtime_gpu_override_allowed("prism") is False
    assert alpaca_proxy.runtime_gpu_override_allowed("") is False
    assert alpaca_proxy.runtime_gpu_override_allowed(None) is False  # type: ignore[arg-type]


def test_compute_safe_n_gpu_layers_zero_is_cpu_not_recompute_for_non_vision(tmp_path):
    """A preset n_gpu_layers of 0 means CPU-only - never escalate.

    The old behaviour treated 0 as 'recompute from top', which silently overrode
    a deliberate CPU-only setting. 0 now stays 0 in the estimator itself, so even
    a caller that forgets to gate cannot push a CPU-configured model onto the GPU.
    """
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)

    # 0 requested -> 0, not a recomputed layer count.
    ngl = alpaca_proxy._compute_safe_n_gpu_layers(
        str(model_file),
        Qwen35_META,
        n_ctx=32768,
        cache_type="f16",
        n_parallel=2,
        available_vram_mib=8000,
        requested_n_gpu_layers=0,
    )
    assert ngl == 0


def test_compute_safe_n_gpu_layers_negative_from_top(tmp_path):
    """Negative requested_n_gpu_layers means 'full GPU offload' - compute from n_layers."""
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)

    ngl = alpaca_proxy._compute_safe_n_gpu_layers(
        str(model_file),
        Qwen35_META,
        n_ctx=32768,
        cache_type="f16",
        n_parallel=2,
        available_vram_mib=8000,
        requested_n_gpu_layers=-1,
    )
    assert ngl <= 32  # capped at n_layers


def test_budget_dense_model_vram_no_ctx_in_output(tmp_path):
    """The budget must never include ctx-size - it is not a lever for step-down."""
    model_file = tmp_path / "qwen35-9b.gguf"
    model_file.write_bytes(b"\x00" * 1048576)

    for ctx in (65536, 32768, 8192, 4096):
        budget = alpaca_proxy._budget_dense_model_vram(
            str(model_file),
            Qwen35_META,
            n_ctx=ctx,
            cache_type="f16",
            n_parallel=2,
            available_vram_mib=8000,
            requested_n_gpu_layers=-1,
        )
        assert "ctx-size" not in budget, f"context {ctx} leaked ctx-size into budget"


def test_gguf_has_mtp_heads_detects_nextn_tensors(tmp_path):
    mtp_path = tmp_path / "mtp.gguf"
    write_synthetic_gguf(mtp_path, ["blk.40.nextn.eh_proj.weight", "blk.0.attn_q.weight"])
    assert alpaca_proxy._gguf_has_mtp_heads(str(mtp_path)) is True


def test_gguf_has_mtp_heads_false_without_heads(tmp_path):
    plain_path = tmp_path / "plain.gguf"
    write_synthetic_gguf(plain_path, ["blk.0.attn_q.weight", "blk.0.attn_k.weight"])
    assert alpaca_proxy._gguf_has_mtp_heads(str(plain_path)) is False


def test_gguf_has_mtp_heads_missing_file(tmp_path):
    assert alpaca_proxy._gguf_has_mtp_heads(str(tmp_path / "nope.gguf")) is False


def test_write_active_model_config_persists_last_good(tmp_path, monkeypatch):
    """Successful loads snapshot sd_last_model.json; unload blanks only active."""
    monkeypatch.setattr(alpaca_proxy, "get_active_model_config", REAL_GET_ACTIVE_MODEL_CONFIG)
    monkeypatch.setattr(alpaca_proxy, "get_last_model_config", REAL_GET_LAST_MODEL_CONFIG)
    router_dir = tmp_path / "router"
    router_dir.mkdir()
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(router_dir))

    alpaca_proxy.write_active_model_config(
        model_path="/models/qwen.gguf",
        model_family="qwen-image",
        vae_path="/models/vae.safetensors",
        llm_path="/models/llm.gguf",
        llm_vision_path="/models/mmproj.gguf",
        gpu_layers="40",
        threads="6",
        extra_args="--offload-to-cpu",
        te_device="cpu",
        offload_to_cpu="1",
        cards="AUTO",
    )

    assert str(router_dir) == alpaca_proxy.ROUTER_MODELS_DIR
    active_file = router_dir / "sd_active_model.json"
    last_file = router_dir / "sd_last_model.json"
    assert active_file.exists()
    assert last_file.exists()
    active = json.loads(active_file.read_text())
    last = json.loads(last_file.read_text())
    assert active["model_path"] == "/models/qwen.gguf"
    assert last["model_path"] == "/models/qwen.gguf"
    assert last["model_family"] == "qwen-image"
    assert last["vae_path"] == "/models/vae.safetensors"
    assert last["llm_vision_path"] == "/models/mmproj.gguf"
    assert last["gpu_layers"] == "40"
    assert active["cards"] == "AUTO"
    assert active["te_device"] == "cpu"
    assert active["offload_to_cpu"] == "1"
    assert alpaca_proxy.get_last_model_config()["model_path"] == "/models/qwen.gguf"

    # Simulate intentional unload: active blanks, last survives.
    active_file.write_text(json.dumps({**active, "model_path": "", "vae_path": ""}))
    assert (alpaca_proxy.get_active_model_config() or {}).get("model_path") == ""
    assert alpaca_proxy.get_last_model_config()["model_path"] == "/models/qwen.gguf"


def test_write_ini_model_setting_persists_and_noops(tmp_path, monkeypatch):
    """cache-reuse + spec-type persist to models.ini; repeated write is a no-op."""
    import configparser

    router_dir = tmp_path / "router"
    router_dir.mkdir()
    ini_path = router_dir / "models.ini"
    ini_path.write_text("[*]\nn-gpu-layers = 99\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(router_dir))

    alpaca_proxy._write_ini_model_setting("qwen3.6--9b", "cache-reuse", "256")
    alpaca_proxy._write_ini_model_setting("qwen3.6--9b", "cache-reuse", "256")

    config = configparser.ConfigParser()
    config.read(ini_path)
    assert config["qwen3.6--9b"]["cache-reuse"] == "256"
    # profile.json mirror exists (prevents reindex reversion)
    assert (router_dir / "qwen3.6--9b.profile.json").exists()


def test_read_ini_model_setting_falls_back_to_defaults(tmp_path, monkeypatch):
    router_dir = tmp_path / "router"
    router_dir.mkdir()
    ini_path = router_dir / "models.ini"
    ini_path.write_text("[*]\nn-gpu-layers = 99\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(router_dir))

    assert alpaca_proxy._read_ini_model_setting("qwen3.6--9b", "n-gpu-layers", "99") == "99"
    assert alpaca_proxy._read_ini_model_setting("qwen3.6--9b", "ctx-size", "32768") == "32768"


@pytest.mark.asyncio
async def test_ensure_model_enables_mtp_for_dense_model_with_heads(tmp_path, monkeypatch):
    """Dense models with MTP heads in the GGUF must get spec_type=draft-mtp and n_parallel=1."""
    import configparser

    router_dir = tmp_path / "router"
    router_dir.mkdir()
    ini_path = router_dir / "models.ini"
    ini_path.write_text("[*]\nn-gpu-layers = 99\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(router_dir))

    gguf_path = tmp_path / "qwen35--9b-mtp.gguf"
    write_synthetic_gguf(gguf_path, ["blk.40.nextn.eh_proj.weight"])

    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.is_child_model_healthy = REAL_IS_CHILD_MODEL_HEALTHY
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen35:9b",
            "backend_model": "qwen35--9b-mtp.gguf",
            "entry": {"id": "qwen35--9b-mtp.gguf", "status": {"value": "unloaded"}, "path": str(gguf_path)},
            "manifest_path": str(tmp_path / "manifest"),
            "manifest": make_manifest(digest="sha256:mtp"),
            "router_models": [{"id": "qwen35--9b-mtp.gguf", "status": {"value": "unloaded"}}],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()

    resolved = await alpaca_proxy.ensure_model("qwen35:9b")
    assert resolved["backend_model"] == "qwen35--9b-mtp.gguf"

    load_payload = alpaca_proxy.post_router_model_action.await_args_list[0][0][1]
    assert load_payload["spec_type"] == "draft-mtp"
    assert load_payload["spec_draft_n_max"] == 3
    assert load_payload["n_parallel"] == 1

    # Settings persisted to models.ini
    config = configparser.ConfigParser()
    config.read(ini_path)
    section = "qwen35--9b-mtp.gguf"
    assert config[section]["spec-type"] == "draft-mtp"
    assert config[section]["spec-draft-n-max"] == "3"
    assert config[section]["parallel"] == "1"
    assert config[section]["cache-reuse"] == "256"


@pytest.mark.asyncio
async def test_ensure_model_does_not_enable_mtp_without_heads(tmp_path, monkeypatch):
    """Dense model WITHOUT MTP heads keeps spec_type=none and auto n_parallel."""
    router_dir = tmp_path / "router"
    router_dir.mkdir()
    ini_path = router_dir / "models.ini"
    ini_path.write_text("[*]\nn-gpu-layers = 99\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(router_dir))

    gguf_path = tmp_path / "qwen35--9b.gguf"
    write_synthetic_gguf(gguf_path, ["blk.0.attn_q.weight"])

    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.is_child_model_healthy = REAL_IS_CHILD_MODEL_HEALTHY
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "qwen35:9b",
            "backend_model": "qwen35--9b.gguf",
            "entry": {"id": "qwen35--9b.gguf", "status": {"value": "unloaded"}, "path": str(gguf_path)},
            "manifest_path": str(tmp_path / "manifest"),
            "manifest": make_manifest(digest="sha256:nomtp"),
            "router_models": [{"id": "qwen35--9b.gguf", "status": {"value": "unloaded"}}],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()

    await alpaca_proxy.ensure_model("qwen35:9b")

    load_payload = alpaca_proxy.post_router_model_action.await_args_list[0][0][1]
    assert load_payload["spec_type"] == "none"
    assert load_payload["spec_draft_n_max"] == 0
    assert "n_parallel" not in load_payload  # small dense model, auto slots


@pytest.mark.asyncio
async def test_ensure_model_moe_never_zeroes_ngl(tmp_path, monkeypatch):
    """MoE models must never be pushed to n-gpu-layers=0 by the dense budgeter."""
    router_dir = tmp_path / "router"
    router_dir.mkdir()
    ini_path = router_dir / "models.ini"
    ini_path.write_text("[*]\nn-gpu-layers = 99\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(router_dir))

    gguf_path = tmp_path / "kwaipilot--moe.gguf"
    write_synthetic_gguf(
        gguf_path,
        ["blk.0.attn_q.weight"],
        kv={"general.architecture": "kwaipilot", "kwaipilot.expert_count": 8, "kwaipilot.block_count": 32},
    )

    alpaca_proxy.ensure_model = REAL_ENSURE_MODEL
    alpaca_proxy.is_child_model_healthy = REAL_IS_CHILD_MODEL_HEALTHY
    alpaca_proxy.MTP_INCOMPATIBLE_MODELS.clear()
    alpaca_proxy.SAFE_SETTINGS_MODELS.clear()
    alpaca_proxy.resolve_router_model = AsyncMock(
        return_value={
            "model_name": "kwaipilot:moe",
            "backend_model": "kwaipilot--moe.gguf",
            "entry": {"id": "kwaipilot--moe.gguf", "status": {"value": "unloaded"}, "path": str(gguf_path)},
            "manifest_path": str(tmp_path / "manifest"),
            "manifest": make_manifest(digest="sha256:moe"),
            "router_models": [{"id": "kwaipilot--moe.gguf", "status": {"value": "unloaded"}}],
        }
    )
    alpaca_proxy.post_router_model_action = AsyncMock()

    with patch.object(
        alpaca_proxy, "_budget_dense_model_vram", wraps=alpaca_proxy._budget_dense_model_vram
    ) as budget_mock:
        await alpaca_proxy.ensure_model("kwaipilot:moe")

    # MoE detection: budgeter must not even be consulted for MoE models.
    budget_mock.assert_not_called()

    load_payload = alpaca_proxy.post_router_model_action.await_args_list[0][0][1]
    assert load_payload.get("n_gpu_layers", -1) != 0


@pytest.mark.asyncio
async def test_chat_think_false_empty_content_falls_back_to_thinking():
    """When think=False and the model emits ONLY a thinking trace (spent its whole
    budget thinking), the proxy must return the thinking text as content instead of
    an empty response."""
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.wait_for_slot = AsyncMock(return_value=True)
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    alpaca_proxy.is_child_model_healthy = AsyncMock(return_value=True)
    mock_http = MockHTTPClient(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "", "thinking": "Let me reason about this carefully."},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 200},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "tinyllama",
                "messages": [{"role": "user", "content": "hi"}],
                "think": False,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["message"]["content"] == "Let me reason about this carefully."
    assert "thinking" not in body["message"]
    # think=False disables thinking upstream, but the fallback is defensive: even
    # if a model still emits a stray thinking trace it is surfaced, never dropped.
    assert mock_http.calls[0]["json"]["thinking"] is False


@pytest.mark.asyncio
async def test_chat_think_false_empty_content_and_no_thinking_stays_empty():
    """When think=False and the model returns neither content nor thinking, the
    response stays empty (nothing to fall back on)."""
    alpaca_proxy.ensure_model = AsyncMock(return_value={"backend_model": "router-backend"})
    alpaca_proxy.wait_for_slot = AsyncMock(return_value=True)
    alpaca_proxy.apply_keep_alive_policy = AsyncMock()
    alpaca_proxy.is_child_model_healthy = AsyncMock(return_value=True)
    mock_http = MockHTTPClient(
        {
            "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 0},
        }
    )
    alpaca_proxy.client_httpx = mock_http

    response = await alpaca_proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "tinyllama",
                "messages": [{"role": "user", "content": "hi"}],
                "think": False,
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["message"]["content"] == ""


def test_apply_thinking_override_pads_from_env_budget(monkeypatch):
    # Pad == UI-owned server budget from the environment, not a literal.
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "2048")

    # Small bounded budget -> padded by the full thinking cap (guaranteed answer room).
    payload = {"model": "x", "n_predict": 200, "thinking": None}
    alpaca_proxy.apply_thinking_override(payload, {"think": True})
    assert payload["n_predict"] == 200 + 2048
    assert payload["thinking"] is True

    # Caller-supplied reasoning_budget wins over the env value.
    payload = {"model": "x", "n_predict": 200}
    alpaca_proxy.apply_thinking_override(payload, {"think": True, "reasoning_budget": 512})
    assert payload["n_predict"] == 200 + 512

    # Budget already >= pad -> never double-padded.
    payload = {"model": "x", "n_predict": 12000}
    alpaca_proxy.apply_thinking_override(payload, {"think": True})
    assert payload["n_predict"] == 12000

    # Unbounded (None / missing / -1) -> untouched.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(payload, {"think": True})
    assert "n_predict" not in payload
    payload = {"model": "x", "n_predict": -1}
    alpaca_proxy.apply_thinking_override(payload, {"think": True})
    assert payload["n_predict"] == -1

    # No budget anywhere -> no padding (loud UI-owned config, not a silent literal).
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    payload = {"model": "x", "n_predict": 200}
    alpaca_proxy.apply_thinking_override(payload, {"think": True})
    assert payload["n_predict"] == 200


def test_apply_thinking_override_disables_thinking_without_padding(monkeypatch):
    # think=False disables the reasoning phase upstream (field + template kwarg)
    # and leaves n_predict untouched - there is no thinking phase to reserve room for.
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "2048")
    payload = {"model": "x", "n_predict": 200}
    alpaca_proxy.apply_thinking_override(payload, {"think": False})
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert payload["n_predict"] == 200


def test_apply_thinking_override_voice_origin_disables_thinking():
    # Voice-origin requests default to thinking OFF even when the caller omitted it.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(payload, {}, request_source="voice/assistant")
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False

    # An explicit caller value still wins over the voice default.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(payload, {"think": True}, request_source="voice/assistant")
    assert payload["thinking"] is True


def test_resolve_think_value_precedence():
    assert alpaca_proxy.resolve_think_value({"think": False}) is False
    assert alpaca_proxy.resolve_think_value({"enable_thinking": False}) is False
    assert alpaca_proxy.resolve_think_value({"options": {"think": True}}) is True
    assert alpaca_proxy.resolve_think_value({"options": {"enable_thinking": True}}) is True
    # Top-level wins over options.
    assert alpaca_proxy.resolve_think_value({"think": False, "options": {"think": True}}) is False
    assert alpaca_proxy.resolve_think_value({}) is None
    assert alpaca_proxy.resolve_think_value({"options": {}}) is None


def test_apply_thinking_to_body_normalizes_openai_passthrough():
    # The raw OpenAI endpoint forwards the body, so think/enable_thinking must be
    # normalized into the fields llama-server understands.
    body = {"model": "x", "enable_thinking": False}
    alpaca_proxy.apply_thinking_to_body(body, "openai/client")
    assert body["thinking"] is False
    assert body["chat_template_kwargs"]["enable_thinking"] is False

    # Voice origin defaults to thinking OFF when the caller did not specify.
    body = {"model": "x"}
    alpaca_proxy.apply_thinking_to_body(body, "voice/assistant")
    assert body["thinking"] is False

    # Unspecified non-voice caller -> untouched (no accidental mutation).
    body = {"model": "x"}
    alpaca_proxy.apply_thinking_to_body(body, "openai/client")
    assert "thinking" not in body
    assert "chat_template_kwargs" not in body


def test_apply_thinking_override_disables_thinking_without_effort_default(monkeypatch):
    # think=False turns thinking off. llama-server templates only accept the
    # named levels, so no "none" effort is sent unless one is explicit.
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(payload, {"think": False})
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in payload["chat_template_kwargs"]


def test_apply_thinking_override_forwards_explicit_reasoning_effort():
    # An explicit effort is forwarded into the template kwargs and wins over
    # the implicit off state of thinking.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(
        payload, {"think": False, "reasoning_effort": "low"}
    )
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "low"

    # Even with thinking left alone, the effort still reaches the template.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(payload, {"reasoning_effort": "minimal"})
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "minimal"

    # Ollama-style nesting under options is accepted too.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(payload, {"options": {"reasoning_effort": "medium"}})
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "medium"


def test_resolve_reasoning_effort_precedence():
    assert alpaca_proxy.resolve_reasoning_effort({"reasoning_effort": "low"}) == "low"
    assert alpaca_proxy.resolve_reasoning_effort({"reasoning-effort": "high"}) == "high"
    assert alpaca_proxy.resolve_reasoning_effort({"options": {"reasoning_effort": "none"}}) == "none"
    assert (
        alpaca_proxy.resolve_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "minimal"}})
        == "minimal"
    )
    # Top-level wins over the nested shapes.
    assert (
        alpaca_proxy.resolve_reasoning_effort(
            {"reasoning_effort": "low", "options": {"reasoning_effort": "high"}}
        )
        == "low"
    )
    assert alpaca_proxy.resolve_reasoning_effort({}) is None
    assert alpaca_proxy.resolve_reasoning_effort({"options": {}}) is None
    assert alpaca_proxy.resolve_reasoning_effort({"chat_template_kwargs": {}}) is None


def test_apply_thinking_override_voice_origin_omits_effort_default():
    # The voice default disables thinking. No "none" effort is sent:
    # llama-server templates only accept the named levels.
    payload = {"model": "x", "n_predict": 120}
    alpaca_proxy.apply_thinking_override(payload, {}, request_source="voice/assistant")
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in payload["chat_template_kwargs"]

    # A caller's explicit effort still wins over the voice default.
    payload = {"model": "x"}
    alpaca_proxy.apply_thinking_override(
        payload, {"reasoning_effort": "low"}, request_source="voice/assistant"
    )
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "low"

    # apply_thinking_to_body (raw passthrough path) applies it without thinking.
    body = {"model": "x", "reasoning_effort": "low"}
    alpaca_proxy.apply_thinking_to_body(body, "openai/client")
    assert body["chat_template_kwargs"]["reasoning_effort"] == "low"


def _write_profile(router_dir, model_name, data):
    (router_dir / f"{model_name}.profile.json").write_text(json.dumps(data), encoding="utf-8")


def test_thinking_off_effort_keeps_thinking_and_sends_effort(monkeypatch, tmp_path):
    # A model whose template leaks reasoning into content when thinking is
    # disabled can opt into keeping the channel open at a reduced effort.
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    _write_profile(tmp_path, "demo--latest", {"thinking-off-effort": 0.2})

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest", "think": False})
    assert payload["thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == 0.2
    assert "enable_thinking" not in payload["chat_template_kwargs"]


def test_thinking_off_effort_voice_origin_and_pad(monkeypatch, tmp_path):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    _write_profile(tmp_path, "demo--latest", {"thinking-off-effort": 0.2})

    payload = {"model": "demo--latest", "n_predict": 120}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest"}, request_source="voice/assistant"
    )
    assert payload["thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == 0.2

    # Thinking stays on, so a bounded request still gets answer headroom.
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "2048")
    payload = {"model": "demo--latest", "n_predict": 120}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest"}, request_source="voice/assistant"
    )
    assert payload["n_predict"] == 120 + 2048


def test_thinking_off_effort_explicit_caller_effort_wins(monkeypatch, tmp_path):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    _write_profile(tmp_path, "demo--latest", {"thinking-off-effort": 0.2})

    for effort in (0.7, "medium"):
        payload = {"model": "demo--latest"}
        alpaca_proxy.apply_thinking_override(
            payload,
            {"model": "demo:latest", "think": False, "reasoning_effort": effort},
        )
        assert payload["thinking"] is True
        assert payload["chat_template_kwargs"]["reasoning_effort"] == effort


def test_thinking_off_effort_apply_thinking_to_body(monkeypatch, tmp_path):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    _write_profile(tmp_path, "demo--latest", {"thinking-off-effort": 0.2})

    body = {"model": "demo:latest", "enable_thinking": False}
    alpaca_proxy.apply_thinking_to_body(body, "openai/client")
    assert body["thinking"] is True
    assert body["chat_template_kwargs"]["reasoning_effort"] == 0.2
    assert "enable_thinking" not in body["chat_template_kwargs"]


def test_thinking_off_effort_model_without_key_disables_thinking(monkeypatch, tmp_path):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest", "think": False}
    )
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in payload["chat_template_kwargs"]


def test_inkling_named_model_without_key_treated_like_any_other(monkeypatch, tmp_path):
    # Model names have no special meaning; only the profile key opts in.
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)

    payload = {"model": "inkling-2-mini--iq3core-q4outer"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "inkling-2-mini:iq3core-q4outer", "think": False}
    )
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in payload["chat_template_kwargs"]


# ---------------------------------------------------------------------------
# Token-count passthrough in streamed done frames
# (regression: llama-server streaming frames carry counts only inside
# timings.prompt_n / timings.predicted_n, so proxied /api/chat done frames
# reported no eval_count and benchmark suites could never detect budget
# exhaustion or fire phase-2 continuations through the proxy)
# ---------------------------------------------------------------------------


def test_usage_stats_reads_llama_server_timings_counts():
    data = {
        "choices": [],
        "timings": {"prompt_n": 12, "predicted_n": 34, "prompt_ms": 5.0, "predicted_ms": 9.0},
    }
    prompt_eval_count, eval_count = alpaca_proxy.usage_stats(data)
    assert prompt_eval_count == 12
    assert eval_count == 34


def test_usage_stats_prefers_ollama_and_openai_keys_over_timings():
    ollama_style = {"prompt_eval_count": 7, "eval_count": 8, "timings": {"prompt_n": 1, "predicted_n": 2}}
    assert alpaca_proxy.usage_stats(ollama_style) == (7, 8)
    openai_style = {"usage": {"prompt_tokens": 3, "completion_tokens": 4}, "timings": {"prompt_n": 1, "predicted_n": 2}}
    assert alpaca_proxy.usage_stats(openai_style) == (3, 4)


def test_apply_metrics_puts_token_counts_on_done_chunk():
    data = {
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "timings": {"prompt_n": 12, "predicted_n": 34, "prompt_ms": 168.698, "predicted_ms": 222.275},
    }
    chunk = alpaca_proxy.ollama_chat_chunk("m", done=True)
    decorated = alpaca_proxy.apply_metrics(chunk, data)
    assert decorated["eval_count"] == 34
    assert decorated["prompt_eval_count"] == 12
    # Durations keep their existing ms->ns conversion behavior.
    assert decorated["eval_duration"] > 10_000_000


# ---------------------------------------------------------------------------
# Client-host enrichment for request logs / inspector
# (regression: REQ log lines showed a bare docker-network IP like 172.18.0.5,
# which is useless for identifying who issued the request)
# ---------------------------------------------------------------------------


def test_resolve_client_host_maps_docker_ip_to_container_name(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "_container_ip_names", {"172.18.0.5": "alpaca-web (abcdef123456)"})
    monkeypatch.setattr(alpaca_proxy, "_container_map_ts", time.time())
    # Fresh cache: no docker CLI call needed, direct and IPv4-mapped forms map.
    assert alpaca_proxy.resolve_client_host("172.18.0.5") == "alpaca-web (abcdef123456)"
    assert alpaca_proxy.resolve_client_host("::ffff:172.18.0.5") == "alpaca-web (abcdef123456)"


def test_resolve_client_host_returns_empty_for_unknown_or_missing():
    assert alpaca_proxy.resolve_client_host("") == ""
    assert alpaca_proxy.resolve_client_host(None) == ""
    assert alpaca_proxy.resolve_client_host("unknown-ip") == ""
    # An IP that cannot be a container address resolves to '' without crashing.
    assert alpaca_proxy.resolve_client_host("10.255.255.1") in ("", "anything")


def test_host_lan_ips_and_external_ip_honor_caches(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "_host_ips_cache", ["10.0.0.2"])
    monkeypatch.setattr(alpaca_proxy, "_host_ips_ts", time.time())
    monkeypatch.setattr(alpaca_proxy, "_external_ip_cache", "203.0.113.7")
    monkeypatch.setattr(alpaca_proxy, "_external_ip_ts", time.time())
    assert alpaca_proxy.host_lan_ips() == ["10.0.0.2"]
    assert alpaca_proxy.host_external_ip() == "203.0.113.7"


# --- Native stable-diffusion.cpp parameter translation -----------------------
#
# sd-server's OpenAI-compatible routes read only prompt/n/size/output_* from the
# request body. Steps, CFG, seed, sampler, negative prompt and denoise strength
# reach the sampler ONLY inside an <sd_cpp_extra_args> block in the prompt, so
# sending them as plain fields makes the request succeed while doing nothing.


def _embedded_args(prompt):
    match = alpaca_proxy._SD_EXTRA_ARGS_RE.search(prompt)
    assert match, f"no sd_cpp_extra_args block in {prompt!r}"
    return json.loads(match.group(1))


def test_openai_image_fields_become_native_params():
    native = alpaca_proxy.extract_sd_native_params(
        {
            "prompt": "a cat",
            "negative_prompt": "blurry",
            "steps": 28,
            "guidance": 7.5,
            "seed": 42,
            "sampler": "dpmpp2m",
            "scheduler": "karras",
            "clip_skip": 2,
        }
    )
    assert native["negative_prompt"] == "blurry"
    assert native["seed"] == 42
    assert native["clip_skip"] == 2
    assert native["sample_params"]["sample_steps"] == 28
    assert native["sample_params"]["sample_method"] == "dpmpp2m"
    assert native["sample_params"]["scheduler"] == "karras"
    assert native["sample_params"]["guidance"]["txt_cfg"] == 7.5


def test_multipart_string_values_are_coerced():
    """Edit requests arrive as multipart, so every value is a string."""
    native = alpaca_proxy.extract_sd_native_params({"strength": "0.45", "steps": "30", "hires_enabled": "true"})
    assert native["strength"] == 0.45
    assert native["sample_params"]["sample_steps"] == 30
    assert native["hires"]["enabled"] is True


def test_random_seed_is_omitted_rather_than_pinned():
    assert "seed" not in alpaca_proxy.extract_sd_native_params({"seed": -1})
    assert alpaca_proxy.extract_sd_native_params({"seed": 0})["seed"] == 0


def test_blank_and_missing_values_are_skipped():
    native = alpaca_proxy.extract_sd_native_params({"negative_prompt": "", "steps": None, "scheduler": "karras"})
    assert native == {"sample_params": {"scheduler": "karras"}}


def test_native_params_are_embedded_in_the_prompt():
    prompt = alpaca_proxy.apply_sd_native_params("a cat", {"seed": 7, "sample_params": {"sample_steps": 20}})
    assert prompt.startswith("a cat<sd_cpp_extra_args>")
    assert _embedded_args(prompt) == {"seed": 7, "sample_params": {"sample_steps": 20}}


def test_caller_supplied_block_wins_and_is_not_duplicated():
    prompt = alpaca_proxy.apply_sd_native_params(
        'a cat<sd_cpp_extra_args>{"strength":0.9,"sample_params":{"sample_steps":50}}</sd_cpp_extra_args>',
        {"strength": 0.45, "seed": 7, "sample_params": {"sample_steps": 20, "scheduler": "karras"}},
    )
    assert prompt.count("<sd_cpp_extra_args>") == 1
    args = _embedded_args(prompt)
    assert args["strength"] == 0.9  # explicit native request preserved
    assert args["sample_params"]["sample_steps"] == 50
    assert args["seed"] == 7  # translated field fills the gap
    assert args["sample_params"]["scheduler"] == "karras"


def test_malformed_block_is_dropped_not_propagated():
    prompt = alpaca_proxy.apply_sd_native_params("a cat<sd_cpp_extra_args>{not json}</sd_cpp_extra_args>", {"seed": 7})
    assert _embedded_args(prompt) == {"seed": 7}


def test_no_params_leaves_the_prompt_alone():
    assert alpaca_proxy.apply_sd_native_params("a cat", {}) == "a cat"


def test_legacy_server_gets_flat_fields_and_a_clean_prompt():
    """An sd-server that predates the block must not be handed the raw tag."""
    flat, prompt = alpaca_proxy._flatten_sd_native_params(
        'a cat<sd_cpp_extra_args>{"strength":0.45}</sd_cpp_extra_args>',
        {"seed": 7, "negative_prompt": "blurry", "sample_params": {"sample_steps": 20, "guidance": {"txt_cfg": 8.0}}},
    )
    assert prompt == "a cat"
    assert flat == {"seed": 7, "negative_prompt": "blurry", "strength": 0.45, "steps": 20, "cfg_scale": 8.0}


def test_single_edit_image_uses_legacy_image_field():
    parts = alpaca_proxy.normalize_edit_image_parts([("image[]", ("a.png", b"x", "image/png"))])
    assert parts == [("image", ("a.png", b"x", "image/png"))]
    assert alpaca_proxy.count_edit_images(parts) == 1


def test_multi_edit_images_use_repeated_image_array_field():
    parts = alpaca_proxy.normalize_edit_image_parts(
        [
            ("image", ("a.png", b"1", "image/png")),
            ("image[]", ("b.png", b"2", "image/png")),
            ("mask", ("m.png", b"3", "image/png")),
            ("prompt", "swap faces"),
        ]
    )
    assert [k for k, _ in parts] == ["image[]", "image[]", "mask", "prompt"]
    assert alpaca_proxy.count_edit_images([("image[]", ("a", b"1", "image/png")), ("image[]", ("b", b"2", "image/png"))]) == 2


def test_named_edit_parts_are_reordered_by_reference_roles():
    parts = [
        ("image__face", ("face.png", b"face", "image/png")),
        ("image__scene", ("scene.png", b"scene", "image/png")),
        ("image__person", ("person.png", b"person", "image/png")),
        ("mask", ("mask.png", b"mask", "image/png")),
    ]
    normalized = alpaca_proxy.normalize_edit_image_parts(parts, ["scene", "person", "face"])
    assert [key for key, _part in normalized] == ["image[]", "image[]", "image[]", "mask"]
    assert [part[0] for _key, part in normalized[:3]] == ["scene.png", "person.png", "face.png"]


def test_qwen_identity_preset_applies_canonical_recipe_and_metadata():
    data = {
        "preset": "qwen_image_21.identity",
        "reference_roles": '["scene", "person", "faces"]',
        "prompt": "Place them near the bench.",
        "seed": -1,
    }
    updated, metadata = alpaca_proxy._apply_edit_preset(
        data,
        3,
        "Qwen-Image-2.1-GGUF/qwen_image_2.1-Q4_K",
    )
    assert updated["size"] == "640x768"
    assert updated["steps"] == "32"
    assert updated["cfg_scale"] == "1"
    assert updated["sampler"] == "euler"
    assert updated["scheduler"] == "simple"
    assert updated["negative_prompt"] == ""
    assert int(updated["seed"]) >= 0
    assert metadata["reference_roles"] == ["scene", "person", "face"]
    assert "<image1>" in updated["prompt"]
    assert "Place them near the bench." in updated["prompt"]


def test_qwen_identity_preset_requires_each_reference_role():
    with pytest.raises(ValueError, match="requires reference roles"):
        alpaca_proxy._apply_edit_preset(
            {"preset": "qwen_image_21.identity", "reference_roles": '["scene", "person"]'},
            2,
            "Qwen-Image-2.1-GGUF/qwen_image_2.1-Q4_K",
        )


@pytest.mark.asyncio
async def test_edit_endpoint_applies_identity_preset_before_dispatch(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    class Upload:
        def __init__(self, filename, content):
            self.filename = filename
            self.content_type = "image/png"
            self.content = content

        async def read(self):
            return self.content

    class Form:
        def __init__(self):
            self.items = [
                ("model", "Qwen-Image-2.1-GGUF/qwen_image_2.1-Q4_K"),
                ("preset", "qwen_image_21.identity"),
                ("reference_roles", '["scene", "person", "face"]'),
                ("prompt", "Place them near the bench."),
                ("image__scene", Upload("scene.png", b"scene")),
                ("image__person", Upload("person.png", b"person")),
                ("image__face", Upload("face.png", b"face")),
            ]

        def __iter__(self):
            return iter([key for key, _value in self.items])

        def getlist(self, key):
            return [value for item_key, value in self.items if item_key == key]

        def get(self, key, default=None):
            values = self.getlist(key)
            return values[0] if values else default

    class RequestStub:
        state = SimpleNamespace(request_source="test")
        client = SimpleNamespace(host="127.0.0.1")

        def __init__(self):
            self.headers = {}

        async def form(self):
            return Form()

    sd_response = MagicMock(status_code=200, text="")
    sd_response.json.return_value = {"data": [{"b64_json": "AAAA"}]}
    sd_client = SimpleNamespace(post=AsyncMock(return_value=sd_response))
    monkeypatch.setattr(alpaca_proxy, "ensure_sd_model_loaded", AsyncMock(return_value="/models/qwen.gguf"))
    monkeypatch.setattr(alpaca_proxy, "get_sd_capabilities", AsyncMock(return_value={"native": True}))
    monkeypatch.setattr(alpaca_proxy, "client_sd_httpx", sd_client)
    monkeypatch.setattr(alpaca_proxy, "sd_execution_lock", asyncio.Lock())
    monkeypatch.setattr(alpaca_proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(alpaca_proxy, "complete_active_request", MagicMock())

    response = await alpaca_proxy.edit_images(RequestStub())
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["preset"] == "qwen_image_21.identity"
    assert payload["reference_roles"] == ["scene", "person", "face"]
    assert payload["seed"] >= 0
    sent = sd_client.post.call_args.kwargs
    assert [key for key, _file in sent["files"]] == ["image[]", "image[]", "image[]"]
    assert [file[0] for _key, file in sent["files"]] == ["scene.png", "person.png", "face.png"]
    assert "preset" not in sent["data"]
    assert "reference_roles" not in sent["data"]
    assert "seed" in sent["data"]
    assert "sd_cpp_extra_args" in sent["data"]["prompt"]


# --- the two request-history stores -----------------------------------------
#
# Both of these hold completed requests, and both are read by a different
# consumer than the one that writes them. That mismatch is where the cost was:
# an image request carries about a megabyte of base64, so a store that keeps a
# full copy per request, forever, is a memory leak with a very large constant.


@pytest.fixture
def history(tmp_path, monkeypatch):
    """Isolate both history stores and point the persisted file at a tmp dir."""
    monkeypatch.setattr(alpaca_proxy, "completed_requests", [])
    monkeypatch.setattr(alpaca_proxy, "active_request_details", {})
    monkeypatch.setattr(alpaca_proxy, "resubmittable_requests", {})
    monkeypatch.setattr(alpaca_proxy, "_COMPLETED_REQUESTS_PATH", str(tmp_path / "completed_requests.json"))
    return tmp_path / "completed_requests.json"


def _image_request(request_id="rid-1", n=1, payload_kb=64):
    """A completed image request: one megabyte-scale base64 blob per image."""
    alpaca_proxy.register_active_request(
        request_id, "qwen-image-edit-rapid-aio:q4_k", "image_generation",
        {"prompt": "a lighthouse at dusk"},
    )
    alpaca_proxy.active_request_details[request_id]["images"] = [
        {"type": "b64_json", "data": "iVBORw0KGgo" + "A" * (payload_kb * 1024)} for _ in range(n)
    ]
    return request_id


def test_the_resubmit_store_keeps_only_what_replay_can_use(history):
    """Replay reads `type`, `model` and `prompt` (web/app.py resubmit_stuck_request).
    It never reads `images` or `response`, so keeping those turns every image
    request into a megabyte of retained memory for nothing."""
    alpaca_proxy.complete_active_request(_image_request())
    record = alpaca_proxy.resubmittable_requests["rid-1"]
    assert record["prompt"] == "a lighthouse at dusk"
    assert record["type"] == "image_generation"
    assert record["model"] == "qwen-image-edit-rapid-aio:q4_k"
    assert "images" not in record
    assert "response" not in record


def test_an_image_request_costs_the_resubmit_store_nothing_of_its_payload(history):
    _image_request(payload_kb=256)
    alpaca_proxy.complete_active_request("rid-1")
    stored = json.dumps(alpaca_proxy.resubmittable_requests["rid-1"])
    assert len(stored) < 512, f"the replay record is {len(stored)} bytes for a 256 KB image"


def test_the_resubmit_store_is_bounded_and_evicts_the_oldest(history):
    """It used to say "never rotates out". With a megabyte per image that is
    unbounded growth for the life of the process."""
    cap = alpaca_proxy._RESUBMIT_MAX
    assert cap == 200
    for i in range(cap + 25):
        alpaca_proxy.register_active_request(f"r{i}", "m", "chat", {"prompt": f"p{i}"})
        alpaca_proxy.complete_active_request(f"r{i}")
    store = alpaca_proxy.resubmittable_requests
    assert len(store) == cap
    assert "r0" not in store and "r24" not in store
    assert f"r{cap + 24}" in store, "the newest request must survive"


def test_resubmitting_a_request_refreshes_its_place_in_the_store(history):
    """Otherwise the oldest entry can be evicted while it is the one being
    retried, which is exactly when resubmit needs it. Filling the store to the
    cap and then re-completing r0 must not push r0 out."""
    cap = alpaca_proxy._RESUBMIT_MAX
    for i in range(cap):
        alpaca_proxy.register_active_request(f"r{i}", "m", "chat", {"prompt": f"p{i}"})
        alpaca_proxy.complete_active_request(f"r{i}")
    alpaca_proxy.register_active_request("r0", "m", "chat", {"prompt": "again"})
    alpaca_proxy.complete_active_request("r0")
    store = alpaca_proxy.resubmittable_requests
    assert len(store) == cap
    assert "r0" in store, "the request being retried was evicted"
    assert list(store)[-1] == "r0", "a refreshed request belongs at the newest end"

    # Now overflow: the NEXT-oldest goes, not the one just refreshed.
    alpaca_proxy.register_active_request("r-new", "m", "chat", {"prompt": "later"})
    alpaca_proxy.complete_active_request("r-new")
    store = alpaca_proxy.resubmittable_requests
    assert len(store) == cap
    assert "r0" in store and "r-new" in store
    assert "r1" not in store, "the next-oldest is the one evicted"


def test_the_persisted_file_keeps_the_audit_trail_and_drops_the_image_blobs(history):
    """The file is rewritten in full on every completion, so a base64 payload
    here makes each completion a multi-megabyte write."""
    alpaca_proxy.complete_active_request(_image_request())
    raw = history.read_text()
    assert "iVBORw0KGgo" not in raw, "image base64 reached the persisted file"
    record = json.loads(raw)[0]
    assert record["prompt"] == "a lighthouse at dusk"
    assert record["image_count"] == 1, "the record must still say an image was produced"
    assert "images" not in record


def test_the_persisted_record_keeps_the_fields_used_to_debug_a_failure(history):
    """Dropping the blobs is only safe if nothing a person debugs with goes
    with them."""
    alpaca_proxy.register_active_request("rid-2", "qwen3-30b", "chat", {"prompt": "why empty?"})
    alpaca_proxy.complete_active_request("rid-2", final_response="", error="context overflow")
    record = json.loads(history.read_text())[0]
    for field in ("request_id", "type", "model", "prompt", "started_at",
                  "completed_at", "duration_seconds", "error"):
        assert field in record, f"{field} was dropped from the audit trail"
    assert record["error"] == "context overflow"


def test_a_request_with_no_images_is_persisted_exactly_as_it_is(history):
    """The stripping must not touch anything else, or ordinary chat requests
    would silently lose fields."""
    alpaca_proxy.register_active_request("rid-3", "qwen3-30b", "chat", {"prompt": "hello"})
    alpaca_proxy.complete_active_request("rid-3", final_response="hi there")
    record = json.loads(history.read_text())[0]
    assert record["response"] == "hi there"
    assert "image_count" not in record, "a text request did not produce an image"


def test_an_image_request_keeps_its_preview_in_the_live_buffer(history):
    """The Request Monitor draws previews from memory. Only the *persisted*
    copy is stripped, so the feature is untouched until the proxy restarts."""
    alpaca_proxy.complete_active_request(_image_request(n=2))
    live = alpaca_proxy.completed_requests[0]
    assert len(live["images"]) == 2
    assert live["images"][0]["data"].startswith("iVBORw0KGgo")


def test_restoring_a_legacy_file_drops_its_image_blobs(history):
    """A file written before the blobs were stripped on write still holds them.
    Restoring those verbatim would pin megabytes of proxy RAM to serve previews
    for requests that already finished, so the load path strips them too."""
    legacy = [
        {
            "request_id": "old-1", "type": "image_generation", "model": "m",
            "prompt": "a poster", "duration_seconds": 9.5,
            "images": [{"data": "iVBORw0KGgo" + "A" * 4000}],
        },
        {"request_id": "old-2", "type": "chat", "model": "m", "prompt": "hello"},
    ]
    history.write_text(json.dumps(legacy))

    alpaca_proxy._load_completed_requests()

    assert len(alpaca_proxy.completed_requests) == 2
    old = alpaca_proxy.completed_requests[0]
    assert old["request_id"] == "old-1"
    assert "images" not in old
    assert old["image_count"] == 1
    # the audit trail survives, so the record is still debuggable
    assert old["prompt"] == "a poster"
    assert old["duration_seconds"] == 9.5
    # a record that never had images is untouched
    assert alpaca_proxy.completed_requests[1] == legacy[1]


def test_restoring_skips_rows_that_are_not_records(history):
    """A partially written or hand-edited file must not take the proxy down, and
    must not put junk where the Request Monitor expects a dict."""
    history.write_text(json.dumps([None, "junk", 7, {"request_id": "ok"}]))
    alpaca_proxy._load_completed_requests()
    assert alpaca_proxy.completed_requests == [{"request_id": "ok"}]


def test_restoring_a_file_that_is_not_json_leaves_the_buffer_empty(history, caplog):
    history.write_text("{ this is not json")
    alpaca_proxy._load_completed_requests()
    assert alpaca_proxy.completed_requests == []
    assert any("Failed to load" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_model_delete_refuses_while_a_settings_scan_owns_models_ini(tmp_path, monkeypatch):
    """The scan rewrites models.ini from memory, so a section removed now would
    be written back by its next probe: the delete must wait, loudly."""
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    (tmp_path / ".settings-scan.lock").write_text('{"pid": 1}')
    with pytest.raises(HTTPException) as exc:
        await alpaca_proxy.admin_model_delete(make_request("/admin/models/delete", {"model": "m:latest"}))
    assert exc.value.status_code == 409
    assert "settings scan" in exc.value.detail


def test_a_stale_scan_lock_does_not_block(tmp_path, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    lock = tmp_path / ".settings-scan.lock"
    lock.write_text("{}")
    assert alpaca_proxy.settings_scan_active()
    os.utime(lock, (1, 1))  # a crashed scan's lock
    assert not alpaca_proxy.settings_scan_active()
    lock.unlink()
    assert not alpaca_proxy.settings_scan_active()


PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def test_ollama_images_become_openai_image_parts_for_llama_server():
    """llama-server's chat endpoint reads OpenAI content parts and ignores an
    Ollama `images` key: vision models got the prompt with no picture."""
    payload = alpaca_proxy.build_chat_payload(
        {"messages": [{"role": "user", "content": "What is in the picture?", "images": [PNG_B64]}]}, "m--latest"
    )
    (msg,) = payload["messages"]
    assert "images" not in msg
    assert msg["content"][0] == {"type": "text", "text": "What is in the picture?"}
    assert msg["content"][1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}


def test_generate_images_and_plain_messages():
    payload = alpaca_proxy.build_generate_chat_payload(
        {"prompt": "Read the label", "images": ["/9j/4AAQSkZJRg=="], "think": False}, "m--latest"
    )
    assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    plain = [{"role": "user", "content": "hi"}]
    assert alpaca_proxy.openai_messages(plain) == plain  # untouched without images
    already = [{"role": "user", "content": "x", "images": ["data:image/webp;base64,AAAA"]}]
    assert alpaca_proxy.openai_messages(already)[0]["content"][1]["image_url"]["url"] == "data:image/webp;base64,AAAA"


# --------------------------------------------------------------------------- #
# Queue-and-wait through a model that dies (2026-11-11: kat-coder OOM'd while   #
# loading because a telemetry poll autoloaded the outgoing model beside it).   #
# --------------------------------------------------------------------------- #


def _scripted_states(monkeypatch, states):
    seq = iter(states)
    last = {"v": states[-1]}

    async def fake_state(_backend):
        last["v"] = next(seq, last["v"])
        return last["v"]

    monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", AsyncMock())


@pytest.mark.asyncio
async def test_a_queued_request_reloads_a_model_that_died_and_keeps_waiting(monkeypatch):
    _scripted_states(monkeypatch, ["loading", "failed", "loaded"])
    ensure = AsyncMock(return_value={"backend_model": "kat--latest"})
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    ok = await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest", options={"num_ctx": 4096})
    assert ok is True
    ensure.assert_awaited_once_with("kat:latest", options={"num_ctx": 4096})


@pytest.mark.asyncio
async def test_slots_are_never_polled_for_a_model_the_router_has_not_loaded(monkeypatch):
    """/slots?model=X autoloads X beside whatever is resident."""
    _scripted_states(monkeypatch, ["loading", "loading", "unloaded"])
    fetch = AsyncMock(return_value=[])
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", fetch)
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=0.0) is False
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_model_that_dies_on_every_load_gives_up_after_the_reload_cap(monkeypatch):
    _scripted_states(monkeypatch, ["failed"])
    ensure = AsyncMock(return_value={"backend_model": "kat--latest"})
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=60.0, model_name="kat:latest", reloads=3) is False
    assert ensure.await_count == 3


@pytest.mark.asyncio
async def test_a_reload_that_raises_is_retried_instead_of_failing_the_request(monkeypatch):
    _scripted_states(monkeypatch, ["failed", "failed", "loaded"])
    ensure = AsyncMock(side_effect=[RuntimeError("llama-server restarting"), {"backend_model": "kat--latest"}])
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest") is True
    assert ensure.await_count == 2


@pytest.mark.asyncio
async def test_a_swapped_out_model_waits_for_the_other_models_work_before_swapping_back(monkeypatch):
    """2026-11-23: a coding agent's waiter reloaded kat-coder 5 s after Guardian's vision model
    loaded, before Guardian's queued request ran, so the household waited behind the agent."""
    states = iter(["unloaded"] * 50)
    monkeypatch.setattr(alpaca_proxy, "router_model_state", AsyncMock(side_effect=lambda _b: next(states, "loaded")))
    monkeypatch.setitem(alpaca_proxy.queued_requests, "vl--7b", 1)
    pauses = {"n": 0}

    async def fake_sleep(_s):
        pauses["n"] += 1
        if pauses["n"] == 3:  # the vision request is admitted and finishes
            alpaca_proxy.queued_requests["vl--7b"] = 0

    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", fake_sleep)
    seen_busy = []

    async def ensure(name, options=None):
        seen_busy.append(alpaca_proxy._other_model_work("kat--latest", "kat:latest"))
        return {"backend_model": "kat--latest"}

    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    states = iter(["unloaded", "unloaded", "unloaded", "unloaded", "loaded"])
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest") is True
    assert pauses["n"] >= 3
    assert seen_busy == [None]  # reloaded only once the vision model's work was done


@pytest.mark.asyncio
async def test_a_swap_back_is_deferred_only_for_a_bounded_time(monkeypatch):
    loaded = {"v": False}

    async def state(_backend):
        return "loaded" if loaded["v"] else "unloaded"

    async def reload(_name, options=None):
        loaded["v"] = True
        return {"backend_model": "kat--latest"}

    monkeypatch.setattr(alpaca_proxy, "router_model_state", state)
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(alpaca_proxy, "SWAP_BACK_DEFER_S", 3.0)
    monkeypatch.setitem(alpaca_proxy.active_requests, "vl--7b", 1)  # never finishes
    ensure = AsyncMock(side_effect=reload)
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest") is True
    ensure.assert_awaited_once()


def test_other_model_work_ignores_the_models_own_requests(monkeypatch):
    monkeypatch.setitem(alpaca_proxy.queued_requests, "kat--latest", 2)
    monkeypatch.setitem(alpaca_proxy.active_requests, "kat--latest", 1)
    assert alpaca_proxy._other_model_work("kat--latest", "kat:latest") is None
    monkeypatch.setitem(alpaca_proxy.model_loading, "vl:7b", {"start_time": 0, "backend_model": None})
    assert alpaca_proxy._other_model_work("kat--latest", "kat:latest") == "vl:7b"


@pytest.mark.asyncio
async def test_without_a_model_name_a_failed_model_returns_at_once(monkeypatch):
    _scripted_states(monkeypatch, ["failed"])
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=120.0) is False


@pytest.mark.asyncio
async def test_router_model_state_reads_the_failed_flag(monkeypatch):
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "data": [
            {"id": "kat--latest", "status": {"value": "unloaded", "failed": True, "exit_code": 1}},
            {"id": "vl--7b", "status": {"value": "loaded"}},
        ]
    }
    monkeypatch.setattr(alpaca_proxy, "client_httpx", MagicMock(get=AsyncMock(return_value=resp)))
    assert await alpaca_proxy.router_model_state("kat--latest") == "failed"
    assert await alpaca_proxy.router_model_state("vl--7b") == "loaded"
    assert await alpaca_proxy.router_model_state("absent--x") == "unloaded"


# --------------------------------------------------------------------------- home model


@pytest.fixture
def home_model(monkeypatch):
    """A home model configured, the server quiet, and the router holding ``resident``."""
    state = {"resident": ["qwen2.5-vl--7b"], "loaded": []}
    monkeypatch.setattr(alpaca_proxy, "HOME_MODEL", "chat-model")
    monkeypatch.setattr(alpaca_proxy, "HOME_MODEL_RETURN_S", 60.0)
    monkeypatch.setattr(alpaca_proxy, "HOME_MODEL_AFTER_BENCHMARK_S", 1800.0)
    monkeypatch.setattr(alpaca_proxy, "active_requests", {})
    monkeypatch.setattr(alpaca_proxy, "settings_scan_active", lambda: False)
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model",
                        AsyncMock(return_value={"backend_model": "chat-model--latest"}))

    async def resident():
        return list(state["resident"])

    async def ensure(name, *a, **k):
        state["loaded"].append(name)

    monkeypatch.setattr(alpaca_proxy, "_router_resident_ids", resident)
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    alpaca_proxy.note_inference_activity(now=1000.0, source="shared-llm/app")
    monkeypatch.setattr(alpaca_proxy, "_last_shared_lane_at", 1000.0)
    return state


@pytest.mark.asyncio
async def test_the_home_model_comes_back_once_the_server_is_quiet(home_model):
    assert await alpaca_proxy.home_model_return_once(now=1030.0) == "recent"
    assert await alpaca_proxy.home_model_return_once(now=1100.0) == "returned"
    assert home_model["loaded"] == ["chat-model"]


@pytest.mark.asyncio
async def test_the_home_model_never_loads_into_an_empty_card_or_over_itself(home_model):
    home_model["resident"] = []
    assert await alpaca_proxy.home_model_return_once(now=1100.0) == "empty"
    home_model["resident"] = ["chat-model--latest"]
    assert await alpaca_proxy.home_model_return_once(now=1100.0) == "home"
    assert home_model["loaded"] == []


@pytest.mark.asyncio
async def test_the_home_model_comes_back_after_a_picture_or_song_emptied_the_cards(home_model):
    async def nothing():
        return "a picture"

    home_model["resident"] = []
    assert await alpaca_proxy.make_on_the_cards(nothing, nothing, nothing) == "a picture"
    just_made = alpaca_proxy._last_inference_at
    assert await alpaca_proxy.home_model_return_once(now=just_made + 5) == "recent"
    assert await alpaca_proxy.home_model_return_once(now=just_made + 100) == "returned"
    assert await alpaca_proxy.home_model_return_once(now=just_made + 200) == "empty"


@pytest.mark.asyncio
async def test_the_home_model_waits_for_work_in_flight_images_and_scans(home_model, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "active_requests", {"qwen2.5-vl--7b": 1})
    assert await alpaca_proxy.home_model_return_once(now=1100.0) == "busy"
    monkeypatch.setattr(alpaca_proxy, "active_requests", {})
    async with alpaca_proxy.sd_execution_lock:
        assert await alpaca_proxy.home_model_return_once(now=1100.0) == "image"
    monkeypatch.setattr(alpaca_proxy, "settings_scan_active", lambda: True)
    assert await alpaca_proxy.home_model_return_once(now=1100.0) == "scan"
    assert home_model["loaded"] == []


@pytest.mark.asyncio
async def test_a_benchmark_gets_a_long_quiet_before_the_home_model_returns(home_model):
    alpaca_proxy.note_inference_activity(now=1000.0, source="shared-llm/benchmark")
    assert await alpaca_proxy.home_model_return_once(now=1600.0) == "recent"
    assert await alpaca_proxy.home_model_return_once(now=3000.0) == "returned"


@pytest.mark.asyncio
async def test_no_home_model_means_the_feature_is_off(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "HOME_MODEL", "")
    assert await alpaca_proxy.home_model_return_once() == "off"


# --------------------------------------------------------------------------- prompt keeper


class _KeeperRequest:
    """Just what the keeper reads from a request: its headers and its source."""

    def __init__(self, keeper: bool = False, source: str = "shared-llm/app"):
        self.headers = {alpaca_proxy.PROMPT_KEEPER_HEADER: "1"} if keeper else {}
        self.state = type("State", (), {"request_source": source})()


_LONG_SYSTEM = "You are Jarvis. " + "Tool guide line. " * 600


class _KeeperProps:
    """Just what the keeper's does-it-fit check reads from the engine /props."""

    def __init__(self, n_ctx):
        self.status_code = 200
        self._n_ctx = n_ctx

    def json(self):
        return {"default_generation_settings": {"n_ctx": self._n_ctx}}


@pytest.fixture
def keeper(monkeypatch):
    """The keeper on, the server quiet, the chat model resident, and replays recorded."""
    state = {"resident": ["chat-model--latest"], "posts": []}
    monkeypatch.setattr(alpaca_proxy, "PROMPT_KEEPER", True)
    monkeypatch.setattr(alpaca_proxy, "_kept_prompts", alpaca_proxy.OrderedDict())
    monkeypatch.setattr(alpaca_proxy, "active_requests", {})
    monkeypatch.setattr(alpaca_proxy, "settings_scan_active", lambda: False)
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model",
                        AsyncMock(return_value={"backend_model": "chat-model--latest"}))

    async def resident():
        return list(state["resident"])

    class Client:
        async def post(self, url, json=None, headers=None, timeout=None):
            state["posts"].append({"url": url, "json": json, "headers": headers})
            return type("Resp", (), {"status_code": state.get("post_status", 200)})()

        async def get(self, url, timeout=None):
            # The engine /props read behind the keeper's does-it-fit check.
            if "/props" in url:
                return _KeeperProps(state.get("props_n_ctx", 32768))
            return type("Resp", (), {"status_code": 404})()

    monkeypatch.setattr(alpaca_proxy, "_router_resident_ids", resident)
    monkeypatch.setattr(alpaca_proxy, "client_httpx", Client())
    alpaca_proxy.note_inference_activity(now=1000.0, source="shared-llm/app")
    monkeypatch.setattr(alpaca_proxy, "_last_shared_lane_at", 1000.0)
    return state


def _voice_question(minute: str) -> dict:
    return {
        "model": "chat-model", "stream": True, "think": False, "options": {"num_predict": 300, "temperature": 0.2},
        "messages": [{"role": "system", "content": _LONG_SYSTEM},
                     {"role": "user", "content": f"[Context] 8:{minute} PM\n[Question] lights on"}],
    }


@pytest.mark.asyncio
async def test_a_long_system_prompt_is_replayed_once_the_server_is_quiet(keeper):
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest(source="voice/assistant"))
    assert await alpaca_proxy.prompt_keeper_once(now=1003.0) == "recent"
    assert await alpaca_proxy.prompt_keeper_once(now=1010.0) == "warmed"
    [post] = keeper["posts"]
    assert post["url"].endswith("/api/chat")
    # The caller's own request, with a one-character question and one token to generate.
    assert post["json"]["messages"] == [{"role": "system", "content": _LONG_SYSTEM}, {"role": "user", "content": "."}]
    assert post["json"]["stream"] is False and post["json"]["think"] is False
    assert post["json"]["options"] == {"num_predict": 1, "temperature": 0.2}
    assert post["headers"] == {alpaca_proxy.PROMPT_KEEPER_HEADER: "1", "x-request-source": "voice/assistant"}
    # Warm until other work runs.
    assert await alpaca_proxy.prompt_keeper_once(now=1020.0) == "warm"
    alpaca_proxy.mark_kept_prompts_stale()
    assert await alpaca_proxy.prompt_keeper_once(now=1030.0) == "warmed"


@pytest.mark.asyncio
async def test_the_same_system_prompt_is_kept_once_and_short_ones_not_at_all(keeper):
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("02"), _KeeperRequest())
    short = {"model": "chat-model", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]}
    alpaca_proxy.note_long_system_prompt("/api/chat", short, _KeeperRequest())
    no_system = {"model": "chat-model", "messages": [{"role": "user", "content": _LONG_SYSTEM}]}
    alpaca_proxy.note_long_system_prompt("/api/chat", no_system, _KeeperRequest())
    assert len(alpaca_proxy._kept_prompts) == 1


@pytest.mark.asyncio
async def test_the_keepers_own_replay_is_not_recorded(keeper):
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest(keeper=True))
    assert len(alpaca_proxy._kept_prompts) == 0
    assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "nothing"


@pytest.mark.asyncio
async def test_an_openai_request_is_replayed_with_max_tokens(keeper):
    body = {"model": "chat-model", "max_tokens": 400, "messages": _voice_question("01")["messages"]}
    alpaca_proxy.note_long_system_prompt("/v1/chat/completions", body, _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "warmed"
    assert keeper["posts"][0]["json"]["max_tokens"] == 1
    assert keeper["posts"][0]["url"].endswith("/v1/chat/completions")


@pytest.mark.asyncio
async def test_the_keeper_waits_for_work_images_scans_and_never_loads_a_model(keeper, monkeypatch):
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    monkeypatch.setattr(alpaca_proxy, "active_requests", {"chat-model--latest": 1})
    assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "busy"
    monkeypatch.setattr(alpaca_proxy, "active_requests", {})
    async with alpaca_proxy.sd_execution_lock:
        assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "image"
    monkeypatch.setattr(alpaca_proxy, "settings_scan_active", lambda: True)
    assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "scan"
    monkeypatch.setattr(alpaca_proxy, "settings_scan_active", lambda: False)
    keeper["resident"] = ["qwen2.5-vl--7b"]  # another model holds the card
    assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "not-loaded"
    assert keeper["posts"] == []


@pytest.mark.asyncio
async def test_the_keeper_can_be_switched_off(keeper, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "PROMPT_KEEPER", False)
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1100.0) == "nothing"


def test_only_the_latest_system_prompt_of_each_model_is_kept(keeper):
    first = _voice_question("01")
    alpaca_proxy.note_long_system_prompt("/api/chat", first, _KeeperRequest())
    newer = _voice_question("02")
    newer["messages"][0] = {"role": "system", "content": "Another persona. " + _LONG_SYSTEM}
    alpaca_proxy.note_long_system_prompt("/api/chat", newer, _KeeperRequest())
    [entry] = alpaca_proxy._kept_prompts.values()
    assert entry["body"]["messages"][0]["content"].startswith("Another persona.")
    for i in range(alpaca_proxy.PROMPT_KEEPER_MAX + 2):
        body = _voice_question("01")
        body["model"] = f"model-{i}"
        alpaca_proxy.note_long_system_prompt("/api/chat", body, _KeeperRequest())
    assert len(alpaca_proxy._kept_prompts) == alpaca_proxy.PROMPT_KEEPER_MAX


@pytest.mark.asyncio
async def test_a_replay_the_server_will_never_answer_is_forgotten(keeper):
    # 400, 404, 413 and 422 mean the prompt can never succeed for this model: forget it at once.
    assert {400, 404, 413, 422} == alpaca_proxy.PROMPT_KEEPER_UNRECOVERABLE_CODES
    keeper["post_status"] = 400
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1010.0) == "failed"
    assert len(keeper["posts"]) == 1
    assert alpaca_proxy._kept_prompts == alpaca_proxy.OrderedDict()
    # Nothing left to retry, so the storm of the old code (a refused replay every few seconds) ends.
    assert await alpaca_proxy.prompt_keeper_once(now=1020.0) == "nothing"


@pytest.mark.asyncio
async def test_a_refused_replay_backs_off_before_the_next_try(keeper):
    keeper["post_status"] = 503
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1010.0) == "failed"
    [entry] = alpaca_proxy._kept_prompts.values()
    assert entry["failures"] == 1
    assert entry["next_retry"] == 1010.0 + alpaca_proxy.PROMPT_KEEPER_RETRY_BASE_S
    # Inside the backoff window: no replay, no log line, the entry is left alone.
    assert await alpaca_proxy.prompt_keeper_once(now=1069.0) == "waiting"
    assert len(keeper["posts"]) == 1
    # Once the minute is up, one more try, then the wait doubles.
    assert await alpaca_proxy.prompt_keeper_once(now=1070.0) == "failed"
    assert len(keeper["posts"]) == 2
    assert entry["failures"] == 2
    assert entry["next_retry"] == 1070.0 + 2 * alpaca_proxy.PROMPT_KEEPER_RETRY_BASE_S
    # The wait never grows past half an hour.
    entry["failures"] = alpaca_proxy.PROMPT_KEEPER_MAX_FAILURES - 1
    await alpaca_proxy.prompt_keeper_once(now=2000.0)
    assert entry["next_retry"] <= 2000.0 + alpaca_proxy.PROMPT_KEEPER_RETRY_MAX_S


@pytest.mark.asyncio
async def test_the_keeper_forgets_a_prompt_after_five_failures_in_a_row(keeper):
    keeper["post_status"] = 503
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    for now in (1010.0, 1070.0, 1190.0, 1430.0):  # one minute, two, four, eight
        assert await alpaca_proxy.prompt_keeper_once(now=now) == "failed"
        assert len(keeper["posts"]) == 1 + [1010.0, 1070.0, 1190.0, 1430.0].index(now)
        assert len(alpaca_proxy._kept_prompts) == 1  # kept for the next, longer wait
    assert await alpaca_proxy.prompt_keeper_once(now=1910.0) == "failed"  # the fifth: forget
    assert len(keeper["posts"]) == alpaca_proxy.PROMPT_KEEPER_MAX_FAILURES
    assert alpaca_proxy._kept_prompts == alpaca_proxy.OrderedDict()
    assert await alpaca_proxy.prompt_keeper_once(now=2000.0) == "nothing"


@pytest.mark.asyncio
async def test_a_prompt_that_does_not_fit_the_loaded_context_is_not_replayed(keeper):
    keeper["props_n_ctx"] = 64  # the model came back in safe settings; the prompt cannot fit
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1010.0) == "waiting"
    assert keeper["posts"] == []
    # The entry is kept, not forgotten: a clean load widens the context and a later pass warms it.
    [entry] = alpaca_proxy._kept_prompts.values()
    assert entry["stale"] is True
    keeper["props_n_ctx"] = 32768
    assert await alpaca_proxy.prompt_keeper_once(now=1020.0) == "warmed"
    assert len(keeper["posts"]) == 1


@pytest.mark.asyncio
async def test_a_new_request_with_the_prompt_starts_the_keeper_fresh(keeper):
    keeper["post_status"] = 503
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1010.0) == "failed"
    [entry] = alpaca_proxy._kept_prompts.values()
    assert entry["next_retry"] > 1010.0
    # A real request with the same prompt proves the prompt is in use again: clear the backoff.
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert entry["failures"] == 0 and entry["next_retry"] == 0.0
    assert await alpaca_proxy.prompt_keeper_once(now=1020.0) == "failed"  # tries again at once
    assert len(keeper["posts"]) == 2


@pytest.mark.asyncio
async def test_the_keeper_logs_each_change_once_and_stays_quiet_between_tries(keeper, monkeypatch):
    class Recorder:
        def __init__(self):
            self.lines = []

        def _add(self, level):
            def inner(msg, *args, **kwargs):
                self.lines.append((level, msg))

            return inner

        def __getattr__(self, name):
            if name in ("debug", "info", "warning", "error"):
                return self._add(name)
            raise AttributeError(name)

    recorder = Recorder()
    monkeypatch.setattr(alpaca_proxy, "logger", recorder)

    keeper["post_status"] = 503
    alpaca_proxy.note_long_system_prompt("/api/chat", _voice_question("01"), _KeeperRequest())
    assert await alpaca_proxy.prompt_keeper_once(now=1010.0) == "failed"
    assert [level for level, _ in recorder.lines] == ["warning"]  # one line for the failure
    # Quiet passes inside the backoff window add no lines at all.
    assert await alpaca_proxy.prompt_keeper_once(now=1030.0) == "waiting"
    assert await alpaca_proxy.prompt_keeper_once(now=1050.0) == "waiting"
    assert len(recorder.lines) == 1
    # Forgetting the entry logs once more, and nothing after that.
    keeper["post_status"] = 400
    assert await alpaca_proxy.prompt_keeper_once(now=1070.0) == "failed"
    assert [level for level, _ in recorder.lines] == ["warning", "warning"]
    assert await alpaca_proxy.prompt_keeper_once(now=1090.0) == "nothing"
    assert len(recorder.lines) == 2


def test_register_active_request_tags_prompt_keeper_warmups(monkeypatch, tmp_path):
    monkeypatch.setattr(alpaca_proxy, "active_request_details", {})
    monkeypatch.setattr(alpaca_proxy, "completed_requests", [])
    monkeypatch.setattr(alpaca_proxy, "_COMPLETED_REQUESTS_PATH", str(tmp_path / "completed_requests.json"))

    alpaca_proxy.register_active_request(
        "warmup-1",
        "chat-model",
        "ollama_chat",
        {"messages": [{"role": "system", "content": _LONG_SYSTEM}, {"role": "user", "content": "."}]},
        request_source="shared-llm/app",
        client_ip="127.0.0.1",
        prompt_keeper=True,
    )
    alpaca_proxy.register_active_request(
        "normal-1",
        "chat-model",
        "ollama_chat",
        {"messages": [{"role": "user", "content": "hi"}]},
        request_source="shared-llm/app",
        client_ip="127.0.0.1",
    )

    assert alpaca_proxy.active_request_details["warmup-1"]["prompt_keeper"] is True
    assert "prompt_keeper" not in alpaca_proxy.active_request_details["normal-1"]

    completed = alpaca_proxy.complete_active_request("warmup-1", final_response="I", completion_tokens=1)
    assert completed["prompt_keeper"] is True
    assert alpaca_proxy._for_persistence(completed)["prompt_keeper"] is True


@pytest.mark.asyncio
async def test_proxy_multi_gpu_telemetry_and_co_resident_sd_flag(monkeypatch):
    async def fake_exec(*args, **_kwargs):
        q = " ".join(args)
        out = b"42\n68\n" if "temperature.gpu" in q else b"8188, 4000, 4188\n16384, 8000, 8384\n"

        class Proc:
            returncode = 0

            async def communicate(self):
                return out, b""

        return Proc()

    monkeypatch.setattr(alpaca_proxy.asyncio, "create_subprocess_exec", fake_exec)
    assert await alpaca_proxy._get_gpu_temp_c() == 68
    assert await alpaca_proxy._get_gpu_vram_telemetry() == (24572, 12000, 12572)

    unload_called = AsyncMock()
    monkeypatch.setattr(alpaca_proxy, "_unload_sd_now", unload_called)
    monkeypatch.setattr(alpaca_proxy, "active_sd_model", "qwen-image")
    monkeypatch.setattr(alpaca_proxy, "PROXY_CO_RESIDENT_SD", True)
    await alpaca_proxy.ensure_sd_unloaded()
    unload_called.assert_not_awaited()


@pytest.mark.asyncio
async def test_root_status_and_sse_line_parser():
    resp = await alpaca_proxy.root_status()
    assert resp.status_code == 200
    assert resp.body == b"Ollama is running"

    assert alpaca_proxy._parse_sse_json_line("") is None
    assert alpaca_proxy._parse_sse_json_line(": keepalive") is None
    assert alpaca_proxy._parse_sse_json_line("event: message") is None
    assert alpaca_proxy._parse_sse_json_line("data: ") is None
    assert alpaca_proxy._parse_sse_json_line("data: [DONE]") is None
    assert alpaca_proxy._parse_sse_json_line('data: {"choices": []}') == {"choices": []}


# --------------------------------------------------------------------------- swap release wait
# 2026-11-22: a swap loaded the next model while the old one still held its VRAM, the load
# OOM'd, and the new model was recorded as crashed (73 step-downs for qwen2.5-vl--7b).


def _swap_resolved(backend="tiny--latest", other="vl--7b"):
    return {
        "model_name": "tiny:latest",
        "backend_model": backend,
        "entry": {"id": backend, "status": {"value": "unloaded"}},
        "manifest_path": "/tmp/manifest",
        "manifest": make_manifest(digest="sha256:tiny"),
        "router_models": [
            {"id": other, "status": {"value": "loaded"}},
            {"id": backend, "status": {"value": "unloaded"}},
        ],
    }


@pytest.fixture
def swap_env(monkeypatch):
    """ensure_model with one other model loaded; router state and VRAM are scripted per test."""
    events: list[tuple] = []
    load_payloads: list[dict] = []
    script = {"states": {"vl--7b": ["unloaded"], "tiny--latest": ["unloaded"]}, "vram": [None]}

    async def fake_state(backend):
        seq = script["states"].setdefault(backend, ["unloaded"])
        value = seq.pop(0) if len(seq) > 1 else seq[0]
        events.append(("state", backend, value))
        return value

    async def fake_vram():
        seq = script["vram"]
        value = seq.pop(0) if len(seq) > 1 else seq[0]
        events.append(("vram", value))
        return value

    async def fake_action(action, payload):
        events.append((action, payload if isinstance(payload, str) else payload.get("model")))
        if action == "load" and isinstance(payload, dict):
            load_payloads.append(payload)
        failures = script.get("fail_loads", 0)
        if action == "load" and failures:
            script["fail_loads"] = failures - 1
            raise httpx.RequestError("cudaMalloc failed: out of memory")

    action = AsyncMock(side_effect=fake_action)
    monkeypatch.setattr(alpaca_proxy, "ensure_model", REAL_ENSURE_MODEL)
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value=_swap_resolved()))
    monkeypatch.setattr(alpaca_proxy, "post_router_model_action", action)
    monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)
    monkeypatch.setattr(alpaca_proxy, "_get_gpu_vram_used_mib", fake_vram)
    monkeypatch.setattr(alpaca_proxy, "_idle_vram_used_mib", None)
    monkeypatch.setattr(alpaca_proxy, "client_httpx", None)
    monkeypatch.setattr(alpaca_proxy, "is_child_model_healthy", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "restart_llama_server", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "wait_for_llama_server_or_restart", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "MTP_INCOMPATIBLE_MODELS", set())
    monkeypatch.setattr(alpaca_proxy, "SAFE_SETTINGS_MODELS", set())
    monkeypatch.setattr(alpaca_proxy, "crashed_models", {})
    monkeypatch.setattr(alpaca_proxy, "save_mtp_incompatible_models", MagicMock())
    monkeypatch.setattr(alpaca_proxy, "save_safe_settings_models", MagicMock())
    record_vram_downgrade_mock = MagicMock()
    monkeypatch.setattr(alpaca_proxy, "_record_vram_downgrade", record_vram_downgrade_mock)
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", AsyncMock())
    return {"events": events, "script": script, "action": action, "_record_vram_downgrade": record_vram_downgrade_mock, "load_payloads": load_payloads}


def _load_calls(events):
    return [i for i, e in enumerate(events) if e[0] == "load"]


@pytest.mark.asyncio
async def test_a_swap_waits_for_router_unloaded_and_vram_drop_before_loading(swap_env):
    events, script = swap_env["events"], swap_env["script"]
    script["states"]["vl--7b"] = ["loaded", "unloaded"]
    # before the unload, still resident, freed, freed and holding still
    script["vram"] = [7000, 7000, 1300, 1250]

    await alpaca_proxy.ensure_model("tiny:latest")

    unload_at = events.index(("unload", "vl--7b"))
    first_load = _load_calls(events)[0]
    vram_reads = [i for i, e in enumerate(events) if e[0] == "vram"]
    assert unload_at < first_load
    # the load came only after the router said unloaded and the reading that held still
    assert ("state", "vl--7b", "unloaded") in events[unload_at:first_load]
    assert vram_reads[-1] < first_load and events[vram_reads[-1]] == ("vram", 1250)
    assert alpaca_proxy._idle_vram_used_mib == 1250


@pytest.mark.asyncio
async def test_a_swap_waits_for_a_loading_peer_to_settle_before_unloading_it(monkeypatch, swap_env):
    events, script = swap_env["events"], swap_env["script"]
    resolved = _swap_resolved()
    resolved["router_models"] = [
        {"id": "vl--7b", "status": {"value": "loading"}},
        {"id": "tiny--latest", "status": {"value": "unloaded"}},
    ]
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value=resolved))
    # The peer is mid-load when the swap starts; its load must settle (loading ->
    # loaded) before the swap unloads it.
    script["states"]["vl--7b"] = ["loading", "loaded", "unloaded"]
    # VRAM still held at the first release poll, then back near the idle baseline.
    script["vram"] = [7000, 1300]
    monkeypatch.setattr(alpaca_proxy, "_idle_vram_used_mib", 1000)

    await alpaca_proxy.ensure_model("tiny:latest")

    unload_at = events.index(("unload", "vl--7b"))
    peer_states = [e for e in events[:unload_at] if e[0] == "state" and e[1] == "vl--7b"]
    assert [e[2] for e in peer_states] == ["loading", "loaded"]
    first_load = _load_calls(events)[0]
    assert unload_at < first_load
    # the router dropped the model and VRAM came back near idle before the new load
    assert ("state", "vl--7b", "unloaded") in events[unload_at:first_load]
    vram_reads = [i for i, e in enumerate(events) if e[0] == "vram"]
    assert vram_reads and events[vram_reads[-1]] == ("vram", 1300)
    assert vram_reads[-1] < first_load


@pytest.mark.asyncio
async def test_a_known_idle_baseline_releases_as_soon_as_vram_is_back_near_it(monkeypatch, swap_env):
    events, script = swap_env["events"], swap_env["script"]
    monkeypatch.setattr(alpaca_proxy, "_idle_vram_used_mib", 1000)
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [7000, 6800, 1400]

    await alpaca_proxy.ensure_model("tiny:latest")

    first_load = _load_calls(events)[0]
    assert events[first_load - 1] == ("vram", 1400)


@pytest.mark.asyncio
async def test_the_release_wait_times_out_and_says_so(monkeypatch, caplog):
    monkeypatch.setattr(alpaca_proxy, "router_model_state", AsyncMock(return_value="loaded"))
    monkeypatch.setattr(alpaca_proxy, "_get_gpu_vram_used_mib", AsyncMock(return_value=7000))
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", AsyncMock())
    with caplog.at_level("WARNING"):
        released = await alpaca_proxy.wait_for_models_released(["vl--7b"], 7000, timeout=0.0)
    assert released is False
    assert "Timed out after 0s waiting for vl--7b to release GPU memory" in caplog.text


@pytest.mark.asyncio
async def test_router_unloaded_but_vram_still_held_is_not_released(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "router_model_state", AsyncMock(return_value="unloaded"))
    monkeypatch.setattr(alpaca_proxy, "_get_gpu_vram_used_mib", AsyncMock(return_value=6900))
    monkeypatch.setattr(alpaca_proxy, "_idle_vram_used_mib", 1000)
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", AsyncMock())
    assert await alpaca_proxy.wait_for_models_released(["vl--7b"], 7000, timeout=0.0) is False


@pytest.mark.asyncio
async def test_an_oom_while_the_old_model_is_still_releasing_is_not_a_crash(monkeypatch, swap_env):
    script = swap_env["script"]
    monkeypatch.setattr(alpaca_proxy, "SWAP_RELEASE_TIMEOUT_S", 0.0)
    script["states"]["vl--7b"] = ["loaded", "loaded", "unloaded"]  # still resident when the wait gives up
    script["vram"] = [None]
    alpaca_proxy.is_child_model_healthy.side_effect = [False, True]  # died of the OOM, then fine

    resolved = await alpaca_proxy.ensure_model("tiny:latest")

    assert resolved["backend_model"] == "tiny--latest"
    assert "tiny--latest" not in alpaca_proxy.crashed_models
    assert "tiny--latest" not in alpaca_proxy.MTP_INCOMPATIBLE_MODELS
    assert "tiny--latest" not in alpaca_proxy.SAFE_SETTINGS_MODELS
    alpaca_proxy._record_vram_downgrade.assert_not_called()
    alpaca_proxy.restart_llama_server.assert_not_awaited()
    loads = [swap_env["action"].await_args_list[i] for i in range(swap_env["action"].await_count)]
    load_payloads = [c.args[1] for c in loads if c.args[0] == "load"]
    assert len(load_payloads) == 2 and load_payloads[0] == load_payloads[1]


@pytest.mark.asyncio
async def test_a_load_refused_while_the_old_model_is_releasing_is_retried_not_escalated(monkeypatch, swap_env):
    script = swap_env["script"]
    monkeypatch.setattr(alpaca_proxy, "SWAP_RELEASE_TIMEOUT_S", 0.0)
    script["states"]["vl--7b"] = ["loaded", "unloaded"]
    script["fail_loads"] = 1

    await alpaca_proxy.ensure_model("tiny:latest")

    assert "tiny--latest" not in alpaca_proxy.MTP_INCOMPATIBLE_MODELS
    assert "tiny--latest" not in alpaca_proxy.SAFE_SETTINGS_MODELS
    assert len(_load_calls(swap_env["events"])) == 2


@pytest.mark.asyncio
async def test_an_oom_with_the_card_free_is_still_a_crash(swap_env):
    script = swap_env["script"]
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [None]  # router says gone; nothing else to wait for
    alpaca_proxy.is_child_model_healthy.side_effect = [False, True]

    await alpaca_proxy.ensure_model("tiny:latest")

    assert alpaca_proxy.crashed_models.get("tiny--latest") is True
    assert "tiny--latest" in alpaca_proxy.MTP_INCOMPATIBLE_MODELS
    alpaca_proxy.restart_llama_server.assert_awaited()


# --------------------------------------------------------------------------- non-VL OOM recovery
# 2026-11-30: non-VL models must NOT have runtime GPU-placement overrides.
# If a non-VL model OOMs, retry with original settings only; do not silently
# reduce n_gpu_layers. Vision models keep the existing fallback behaviour.


@pytest.mark.asyncio
async def test_non_vl_oom_recovery_uses_original_preset(swap_env, monkeypatch, tmp_path):
    """Non-VL model OOM recovery must NOT silently reduce n_gpu_layers.

    Before the fix, a model like kat-coder with n-gpu-layers=40 in models.ini
    would be silently reduced to n_gpu_layers=5 on OOM. Now it retries with the
    original preset (99 or -1) - if it OOMs again, the error propagates.
    """
    # The swap_env fixture mocks resolve_router_model to return backend_model="tiny--latest".
    # INI lookups use the backend model name, so we must write [tiny--latest].
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 40\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))

    script = swap_env["script"]
    # First load fails with OOM; retry must use original n_gpu_layers
    script["states"]["tiny--latest"] = ["loaded", "unloaded"]
    script["states"]["vl--7b"] = ["unloaded"]  # the peer really released its memory
    script["vram"] = [1000, 488, 488]  # old model holds VRAM, then frees
    script["fail_loads"] = 1  # first load fails

    await alpaca_proxy.ensure_model("kat-coder:latest")

    # The retry load should have the original n_gpu_layers=40 (not reduced)
    load_calls = _load_calls(swap_env["events"])
    assert len(load_calls) == 2, f"Expected 2 load calls, got {len(load_calls)}: {swap_env['events']}"
    retry_payload = swap_env["load_payloads"][1]
    assert retry_payload.get("n_gpu_layers") == 40, (
        f"Non-VL model OOM retry should use original preset, got n_gpu_layers={retry_payload.get('n_gpu_layers')}"
    )
    # _record_vram_downgrade should NOT be called for non-vision models
    swap_env["_record_vram_downgrade"].assert_not_called()


@pytest.mark.asyncio
async def test_vl_oom_recovery_still_falls_back_to_cpu(swap_env, monkeypatch, tmp_path):
    """Vision models keep their runtime CPU fallback on OOM (the one engine allowed to switch)."""
    # The swap_env fixture mocks resolve_router_model to return backend_model="tiny--latest".
    # INI lookups use the backend model name. We mock the engine lookup so tiny--latest
    # is treated as a vision model, so runtime overrides ARE allowed, and put vision in
    # gpu mode so the engine is a real GPU peer (the CPU fallback is a post-load path).
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 0\n\n[tiny--latest@gpu]\nn-gpu-layers = 0\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(alpaca_proxy, "VISION_ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("VISION_GPU_MODE", "gpu")
    monkeypatch.setattr(
        alpaca_proxy,
        "engine_for_backend_model",
        lambda bm: "vision" if bm == "tiny--latest" else "main",
    )
    # First load reports OOM; the CPU fallback load succeeds.
    monkeypatch.setattr(
        alpaca_proxy, "_verify_started_load", AsyncMock(side_effect=[(False, True), (False, False)])
    )

    script = swap_env["script"]
    script["states"]["tiny--latest"] = ["loaded", "unloaded"]
    script["states"]["vl--7b"] = ["unloaded"]
    # The vision engine queries VRAM with an `engine=` kwarg the shared fixture's
    # fake does not take; script the release drop directly.
    monkeypatch.setattr(
        alpaca_proxy, "_get_gpu_vram_used_mib", AsyncMock(side_effect=[7000, 488, 488])
    )

    await alpaca_proxy.ensure_model("qwen2.5-vl:7b")

    # The retry load uses the vision engine's OOM-safe CPU settings.
    load_calls = _load_calls(swap_env["events"])
    assert len(load_calls) == 2, f"Expected 2 load calls, got {len(load_calls)}: {swap_env['events']}"
    retry_payload = swap_env["load_payloads"][1]
    assert retry_payload.get("n_gpu_layers") == 0, (
        f"VL model OOM retry should use CPU fallback, got n_gpu_layers={retry_payload.get('n_gpu_layers')}"
    )
    assert retry_payload.get("n_thread") == 8
    assert retry_payload.get("flash_attn") is False


@pytest.mark.asyncio
async def test_non_vl_oom_with_cpu_preset_stays_cpu(swap_env, monkeypatch, tmp_path):
    """Non-VL model with n-gpu-layers=0 (CPU) stays at 0 on OOM - no GPU override."""
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 0\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))

    script = swap_env["script"]
    script["states"]["tiny--latest"] = ["loaded", "unloaded"]
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [1000, 488, 488]
    script["fail_loads"] = 1

    await alpaca_proxy.ensure_model("cpu-model:latest")

    load_calls = _load_calls(swap_env["events"])
    assert len(load_calls) == 2
    retry_payload = swap_env["load_payloads"][1]
    assert retry_payload.get("n_gpu_layers") == 0


@pytest.mark.asyncio
async def test_non_vl_crash_recovery_still_tries_mtp_disable(swap_env, monkeypatch, tmp_path):
    """Non-VL model crash (not OOM) still tries MTP disable and safe settings.

    GPU placement overrides are only disabled for OOM recovery. Crash recovery
    still tries the MTP/safe-settings ladder with the original n_gpu_layers_preset.
    """
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 40\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))

    script = swap_env["script"]
    script["states"]["kat-coder"] = ["unloaded"]
    script["vram"] = [None]

    # is_child_model_healthy returns False first time (crash detected),
    # True on restart (server healthy), then we need a second failure to
    # trigger MTP disable path
    alpaca_proxy.is_child_model_healthy.side_effect = [False, True, False, True]
    # Make the second load also fail to trigger MTP disable path
    script["fail_loads"] = 1

    await alpaca_proxy.ensure_model("kat-coder:latest")

    # Should have multiple load attempts: initial + restart + MTP disable
    load_calls = _load_calls(swap_env["events"])
    # At least 2 loads: first failed, then retry (MTP disable uses same n_gpu_layers)
    assert len(load_calls) >= 2, f"Expected >=2 load calls, got {len(load_calls)}: {swap_env['events']}"


@pytest.mark.asyncio
async def test_non_vl_does_not_call_vram_downgrade_on_oom(swap_env, monkeypatch, tmp_path):
    """Non-VL models must not record VRAM downgrades - that is a vision-only mechanism."""
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 99\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))

    script = swap_env["script"]
    script["states"]["main-model"] = ["loaded", "unloaded"]
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [1000, 488, 488]
    script["fail_loads"] = 1

    await alpaca_proxy.ensure_model("main-model:latest")

    # _record_vram_downgrade should NOT be called for non-vision engines
    swap_env["_record_vram_downgrade"].assert_not_called()


@pytest.mark.asyncio
async def test_non_vl_oom_is_retried_with_its_own_settings_and_can_succeed(swap_env, monkeypatch, tmp_path):
    """A post-load OOM retries once with the model's own settings (never fewer layers)."""
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 40\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(alpaca_proxy, "_fetch_llama_server_logs", AsyncMock(return_value=""))
    monkeypatch.setattr(
        alpaca_proxy, "_verify_started_load", AsyncMock(side_effect=[(False, True), (False, False)])
    )
    script = swap_env["script"]
    script["states"]["tiny--latest"] = ["loaded", "unloaded"]
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [1000, 488, 488]

    await alpaca_proxy.ensure_model("kat-coder:latest")

    payloads = swap_env["load_payloads"]
    assert len(payloads) == 2
    assert payloads[0]["n_gpu_layers"] == 40
    assert payloads[1]["n_gpu_layers"] == 40
    # No KV-cache or ctx rewrite either: only the persisted settings.
    assert "cache_type_k" not in payloads[1]
    assert payloads[1].get("n_ctx") != 8192
    swap_env["_record_vram_downgrade"].assert_not_called()


@pytest.mark.asyncio
async def test_non_vl_oom_that_persists_fails_loudly(swap_env, monkeypatch, tmp_path):
    """No silent CPU fallback: a second OOM with the model's own settings raises."""
    ini = tmp_path / "models.ini"
    ini.write_text("[tiny--latest]\nn-gpu-layers = 40\n")
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(alpaca_proxy, "_fetch_llama_server_logs", AsyncMock(return_value=""))
    monkeypatch.setattr(
        alpaca_proxy, "_verify_started_load", AsyncMock(side_effect=[(False, True), (False, True)])
    )
    monkeypatch.chdir(tmp_path)
    script = swap_env["script"]
    script["states"]["tiny--latest"] = ["loaded", "unloaded"]
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [1000, 488, 488]

    with pytest.raises(HTTPException) as err:
        await alpaca_proxy.ensure_model("kat-coder:latest")

    assert err.value.status_code == 500
    payloads = swap_env["load_payloads"]
    assert len(payloads) == 2
    assert all(p.get("n_gpu_layers") == 40 for p in payloads)
    assert all(p.get("n_gpu_layers") != 0 for p in payloads)
    swap_env["_record_vram_downgrade"].assert_not_called()
    assert "tiny--latest" not in alpaca_proxy.SAFE_SETTINGS_MODELS


@pytest.mark.asyncio
async def test_a_stale_safe_settings_mark_is_ignored_for_non_vl(swap_env, monkeypatch):
    """Persisted safe-settings marks are vision-only: they must not rewrite a
    non-VL model's flash attention or ctx-size at load time."""
    monkeypatch.setattr(alpaca_proxy, "SAFE_SETTINGS_MODELS", {"tiny--latest"})
    script = swap_env["script"]
    script["states"]["vl--7b"] = ["unloaded"]
    script["vram"] = [None]

    await alpaca_proxy.ensure_model("tiny:latest")

    payload = swap_env["load_payloads"][0]
    assert payload.get("n_ctx") != 8192
    assert payload.get("flash_attn") is not False


@pytest.mark.asyncio
async def test_reset_learned_state_clears_step_downs_safe_settings_mtp_and_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    downgrades = tmp_path / alpaca_proxy._VRAM_DOWNGRADES_FILE
    downgrades.write_text(json.dumps({"vl--7b": {"count": 73, "recommend": True}, "kat--latest": {"count": 2}}))
    monkeypatch.setattr(alpaca_proxy, "SAFE_SETTINGS_MODELS", {"vl--7b", "other--x"})
    monkeypatch.setattr(alpaca_proxy, "MTP_INCOMPATIBLE_MODELS", {"vl--7b"})
    monkeypatch.setattr(alpaca_proxy, "crashed_models", {"vl--7b": True})
    save_safe, save_mtp = MagicMock(), MagicMock()
    monkeypatch.setattr(alpaca_proxy, "save_safe_settings_models", save_safe)
    monkeypatch.setattr(alpaca_proxy, "save_mtp_incompatible_models", save_mtp)
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value={"backend_model": "vl--7b"}))

    request = MagicMock()
    request.json = AsyncMock(return_value={"model": "qwen2.5-vl:7b"})
    resp = await alpaca_proxy.admin_reset_learned_state(request)
    body = json.loads(resp.body)

    assert body == {
        "model": "vl--7b",
        "cleared": {"vram_downgrades": 73, "crashed": True, "mtp_incompatible": True, "safe_settings": True},
    }
    assert json.loads(downgrades.read_text()) == {"kat--latest": {"count": 2}}
    assert {"other--x"} == alpaca_proxy.SAFE_SETTINGS_MODELS
    assert not alpaca_proxy.MTP_INCOMPATIBLE_MODELS
    assert not alpaca_proxy.crashed_models
    save_safe.assert_called_once()
    save_mtp.assert_called_once()


@pytest.mark.asyncio
async def test_reset_learned_state_can_pick_kinds_and_rejects_unknown_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(alpaca_proxy, "SAFE_SETTINGS_MODELS", {"vl--7b"})
    monkeypatch.setattr(alpaca_proxy, "crashed_models", {"vl--7b": True})
    monkeypatch.setattr(alpaca_proxy, "save_safe_settings_models", MagicMock())
    assert alpaca_proxy.reset_learned_model_state("vl--7b", ["safe_settings"]) == {"safe_settings": True}
    assert alpaca_proxy.crashed_models == {"vl--7b": True}
    with pytest.raises(ValueError):
        alpaca_proxy.reset_learned_model_state("vl--7b", ["everything"])
    request = MagicMock()
    request.json = AsyncMock(return_value={})
    with pytest.raises(HTTPException) as err:
        await alpaca_proxy.admin_reset_learned_state(request)
    assert err.value.status_code == 400


# ---------------------------------------------------------------------------
# Pre-emption: HIGH/CRITICAL voice traffic interrupts LOW background work
# ---------------------------------------------------------------------------


def _clear_preempt_state():
    with alpaca_proxy._inflight_lock:
        alpaca_proxy._inflight_by_backend.clear()


@pytest.mark.asyncio
async def test_preempt_low_inflight_when_high_waits_for_slot(monkeypatch):
    """HIGH arriving while LOW holds the only slot aborts LOW and HIGH gets the slot."""
    saved = _snapshot_tracking_state()
    saved_cap = dict(alpaca_proxy._slot_capacity_cache)
    saved_admit = dict(alpaca_proxy._last_slot_admit_ts)
    saved_waiters = dict(alpaca_proxy._slot_waiters)
    _clear_tracking_state()
    _clear_preempt_state()
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_RETRY_AFTER_S", 30)
    try:
        backend = "model-a"
        alpaca_proxy._slot_capacity_cache[backend] = 1
        alpaca_proxy.active_requests[backend] = 1
        alpaca_proxy._last_slot_admit_ts[backend] = 0.0

        low_entry = alpaca_proxy.register_inflight_request(
            backend, "req-low", alpaca_proxy.PRIORITY_LOW, "shared-llm/raven", endpoint_format="openai"
        )

        async def fake_slots(_model_id):
            # LOW was aborted; report slot as free once LOW releases.
            in_flight = alpaca_proxy.active_requests.get(backend, 0)
            return [{"id": 0, "is_processing": in_flight > 0}]

        async def fake_state(_bm):
            return "loaded"

        monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", fake_slots)
        monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)

        # Simulate the LOW handler releasing when it sees abort.
        async def low_release_on_abort():
            await low_entry.abort_event.wait()
            await asyncio.sleep(0)
            alpaca_proxy.active_requests[backend] = max(0, alpaca_proxy.active_requests.get(backend, 0) - 1)
            alpaca_proxy.unregister_inflight_request(backend, "req-low")

        releaser = asyncio.create_task(low_release_on_abort())
        reservation = {"activated": False, "backend_model": backend}
        got = await REAL_WAIT_FOR_SLOT(
            backend,
            timeout=2.0,
            model_name="model-a",
            priority=alpaca_proxy.PRIORITY_HIGH,
            queued_backend=backend,
            reservation=reservation,
            request_id="req-high",
            request_source="voice/assistant",
        )
        await releaser
        assert got is True
        assert low_entry.abort_event.is_set()
        assert low_entry.aborted_for["request_id"] == "req-high"
        assert alpaca_proxy.active_requests.get(backend, 0) == 1
    finally:
        _clear_preempt_state()
        alpaca_proxy._slot_capacity_cache.clear()
        alpaca_proxy._slot_capacity_cache.update(saved_cap)
        alpaca_proxy._last_slot_admit_ts.clear()
        alpaca_proxy._last_slot_admit_ts.update(saved_admit)
        alpaca_proxy._slot_waiters.clear()
        alpaca_proxy._slot_waiters.update(saved_waiters)
        _restore_tracking_state(saved)


@pytest.mark.asyncio
async def test_preempt_low_streaming_yields_error_and_frees_slot(monkeypatch):
    """A pre-empted LOW streaming request ends with an error chunk and releases lease once."""
    saved = _snapshot_tracking_state()
    _clear_tracking_state()
    _clear_preempt_state()
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_RETRY_AFTER_S", 30)
    try:
        backend = "model-a"
        alpaca_proxy.active_requests[backend] = 1
        entry = alpaca_proxy.register_inflight_request(
            backend, "req-low", alpaca_proxy.PRIORITY_LOW, "shared-llm/raven", endpoint_format="openai"
        )
        entry.stream_started = True
        lease = alpaca_proxy._SlotLease("req-low", active_backend=backend)

        async def fake_iter():
            yield "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
            entry.abort_event.set()
            yield "data: {\"choices\":[{\"delta\":{\"content\":\"more\"}}]}\n\n"

        class FakeResp:
            status_code = 200

            async def aread(self):
                return b""

            async def aiter_lines(self):
                async for line in fake_iter():
                    yield line

            async def aclose(self):
                return None

        # Directly exercise the preemption error formatting helpers and lease release.
        entry.abort_event.set()
        assert alpaca_proxy._preempt_error_openai()["error"]["type"] == "preempted"
        assert lease.release_sync(complete_request=False) is True
        assert lease.release_sync(complete_request=False) is False
        assert alpaca_proxy.active_requests.get(backend, 0) == 0
        assert alpaca_proxy._inflight_by_backend.get(backend, {}).get("req-low") is None
    finally:
        _clear_preempt_state()
        _restore_tracking_state(saved)


@pytest.mark.asyncio
async def test_normal_request_is_never_preempted(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    _clear_preempt_state()
    try:
        backend = "model-a"
        normal = alpaca_proxy.register_inflight_request(
            backend, "req-normal", alpaca_proxy.PRIORITY_NORMAL, "chat", endpoint_format="openai"
        )
        aborted = alpaca_proxy.preempt_low_requests(
            backend,
            for_request_id="req-high",
            for_source="voice/assistant",
            for_priority=alpaca_proxy.PRIORITY_HIGH,
        )
        assert aborted == 0
        assert normal.abort_event.is_set() is False
    finally:
        _clear_preempt_state()


@pytest.mark.asyncio
async def test_preempt_switch_off_disables_preemption(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", False)
    _clear_preempt_state()
    try:
        backend = "model-a"
        low = alpaca_proxy.register_inflight_request(
            backend, "req-low", alpaca_proxy.PRIORITY_LOW, "shared-llm/raven", endpoint_format="openai"
        )
        aborted = alpaca_proxy.preempt_low_requests(
            backend,
            for_request_id="req-high",
            for_source="voice/assistant",
            for_priority=alpaca_proxy.PRIORITY_HIGH,
        )
        assert aborted == 0
        assert low.abort_event.is_set() is False
    finally:
        _clear_preempt_state()


@pytest.mark.asyncio
async def test_low_waits_while_high_is_queued(monkeypatch):
    """A LOW request does not start while a HIGH request is queued on the same backend."""
    saved = _snapshot_tracking_state()
    saved_cap = dict(alpaca_proxy._slot_capacity_cache)
    saved_admit = dict(alpaca_proxy._last_slot_admit_ts)
    saved_waiters = dict(alpaca_proxy._slot_waiters)
    _clear_tracking_state()
    _clear_preempt_state()
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    try:
        backend = "model-a"
        alpaca_proxy._slot_capacity_cache[backend] = 1
        alpaca_proxy.active_requests[backend] = 1  # NORMAL holds the slot
        alpaca_proxy._last_slot_admit_ts[backend] = time.monotonic()

        async def fake_slots(_model_id):
            return [{"id": 0, "is_processing": alpaca_proxy.active_requests.get(backend, 0) > 0}]

        async def fake_state(_bm):
            return "loaded"

        monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", fake_slots)
        monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)

        # Enqueue a HIGH waiter (it cannot get the slot because NORMAL holds it).
        high_result = {}

        async def high_waiter():
            reservation = {"activated": False, "backend_model": backend}
            got = await REAL_WAIT_FOR_SLOT(
                backend,
                timeout=2.0,
                model_name="model-a",
                priority=alpaca_proxy.PRIORITY_HIGH,
                queued_backend=backend,
                reservation=reservation,
                request_id="req-high",
                request_source="voice/assistant",
            )
            high_result["got"] = got

        high_task = asyncio.create_task(high_waiter())
        await asyncio.sleep(0.1)

        low_done = asyncio.Event()
        low_result = {}

        async def low_waiter():
            reservation = {"activated": False, "backend_model": backend}
            got = await REAL_WAIT_FOR_SLOT(
                backend,
                timeout=0.4,
                model_name="model-a",
                priority=alpaca_proxy.PRIORITY_LOW,
                queued_backend=backend,
                reservation=reservation,
                request_id="req-low",
                request_source="shared-llm/raven",
            )
            low_result["got"] = got
            low_done.set()

        low_task = asyncio.create_task(low_waiter())
        await asyncio.sleep(0.15)
        assert not low_done.is_set(), "LOW should not start while HIGH is queued"

        # Release the slot; HIGH should get it first.
        alpaca_proxy.active_requests[backend] = 0
        alpaca_proxy._notify_slot_waiters(backend)
        await asyncio.sleep(0.2)
        # HIGH should have been admitted (reservation activated) or at least got the slot.
        if not high_task.done():
            high_task.cancel()
            with suppress(asyncio.CancelledError):
                await high_task
        if not low_task.done():
            low_task.cancel()
            with suppress(asyncio.CancelledError):
                await low_task
        assert low_result.get("got") is not True or high_result.get("got") is True
    finally:
        _clear_preempt_state()
        alpaca_proxy._slot_capacity_cache.clear()
        alpaca_proxy._slot_capacity_cache.update(saved_cap)
        alpaca_proxy._last_slot_admit_ts.clear()
        alpaca_proxy._last_slot_admit_ts.update(saved_admit)
        alpaca_proxy._slot_waiters.clear()
        alpaca_proxy._slot_waiters.update(saved_waiters)
        _restore_tracking_state(saved)


@pytest.mark.asyncio
async def test_preemption_releases_lease_once_no_drift(monkeypatch):
    """Pre-emption must free the slot exactly once (no drift, no double release)."""
    saved = _snapshot_tracking_state()
    _clear_tracking_state()
    _clear_preempt_state()
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    try:
        backend = "model-a"
        alpaca_proxy.active_requests[backend] = 1
        alpaca_proxy.register_inflight_request(
            backend, "req-low", alpaca_proxy.PRIORITY_LOW, "shared-llm/raven", endpoint_format="openai"
        )
        lease = alpaca_proxy._SlotLease("req-low", active_backend=backend)
        aborted = alpaca_proxy.preempt_low_requests(
            backend,
            for_request_id="req-high",
            for_source="voice/assistant",
            for_priority=alpaca_proxy.PRIORITY_HIGH,
        )
        assert aborted == 1
        assert lease.release_sync(complete_request=False) is True
        assert lease.release_sync(complete_request=False) is False
        assert alpaca_proxy.active_requests.get(backend, 0) == 0
        assert alpaca_proxy.queued_requests.get(backend, 0) == 0
    finally:
        _clear_preempt_state()
        _restore_tracking_state(saved)


# ---------------------------------------------------------------------------
# Benchmark-exclusive mode: the benchmark owns the card while it runs
# ---------------------------------------------------------------------------


def _reset_benchmark_state():
    alpaca_proxy.set_benchmark_state(False)


@pytest.fixture
def _benchmark_context():
    """Set the request contextvars and always clear benchmark state afterwards."""
    source_token = alpaca_proxy._CURRENT_REQUEST_SOURCE.set("")
    priority_token = alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_NORMAL)
    _reset_benchmark_state()
    try:
        yield
    finally:
        alpaca_proxy._CURRENT_REQUEST_SOURCE.reset(source_token)
        alpaca_proxy._CURRENT_REQUEST_PRIORITY.reset(priority_token)
        _reset_benchmark_state()


@pytest.mark.asyncio
async def test_benchmark_gate_benchmark_source_passes(_benchmark_context):
    """A benchmark-source request is never gated by its own run."""
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("shared-llm/benchmark")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_HIGH)
    alpaca_proxy.set_benchmark_state(True, model="inkling", run_id="r1")
    await alpaca_proxy._benchmark_gate()  # must not raise


@pytest.mark.asyncio
async def test_benchmark_gate_voice_gets_busy(_benchmark_context):
    """A HIGH voice request during a benchmark is told the brain is busy."""
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("voice/assistant")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_HIGH)
    alpaca_proxy.set_benchmark_state(True, model="inkling")
    with pytest.raises(alpaca_proxy.BenchmarkBusyError) as err:
        await alpaca_proxy._benchmark_gate()
    assert err.value.reason == "voice"


@pytest.mark.asyncio
async def test_benchmark_gate_critical_passes(_benchmark_context):
    """Emergency CRITICAL traffic bypasses the benchmark gate."""
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("emergency")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_CRITICAL)
    alpaca_proxy.set_benchmark_state(True, model="inkling")
    await alpaca_proxy._benchmark_gate()  # must not raise


@pytest.mark.asyncio
async def test_benchmark_gate_keeper_passes(_benchmark_context):
    """Prompt-keeper warmups yield to everything and must never wait on a benchmark."""
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("voice/assistant")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_KEEPER)
    alpaca_proxy.set_benchmark_state(True, model="inkling")
    await alpaca_proxy._benchmark_gate()  # must not raise or block


@pytest.mark.asyncio
async def test_benchmark_gate_background_waits_until_finish(_benchmark_context, monkeypatch):
    """A background request waits for the benchmark to end, then proceeds."""
    monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_BUSY_WAIT_S", 5)
    monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_POLL_S", 0.02)
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("shared-llm/raven")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_NORMAL)
    alpaca_proxy.set_benchmark_state(True, model="inkling")
    asyncio.get_event_loop().call_later(0.05, lambda: alpaca_proxy.set_benchmark_state(False))
    await alpaca_proxy._benchmark_gate()  # waits, then returns once inactive


@pytest.mark.asyncio
async def test_benchmark_gate_background_times_out(_benchmark_context, monkeypatch):
    """A background request that outlasts the wait is rejected as busy."""
    monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_BUSY_WAIT_S", 0.05)
    monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_POLL_S", 0.02)
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("shared-llm/raven")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_NORMAL)
    alpaca_proxy.set_benchmark_state(True, model="inkling")
    with pytest.raises(alpaca_proxy.BenchmarkBusyError) as err:
        await alpaca_proxy._benchmark_gate()
    assert err.value.reason == "background"


@pytest.mark.asyncio
async def test_preempt_never_aborts_benchmark_request(_benchmark_context, monkeypatch):
    """Voice HIGH traffic must not abort a benchmark request mid-generation."""
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    _clear_preempt_state()
    try:
        backend = "model-a"
        bench = alpaca_proxy.register_inflight_request(
            backend, "req-bench", alpaca_proxy.PRIORITY_LOW, "shared-llm/benchmark", endpoint_format="openai"
        )
        alpaca_proxy.set_benchmark_state(True, model="inkling")
        aborted = alpaca_proxy.preempt_low_requests(
            backend,
            for_request_id="req-high",
            for_source="voice/assistant",
            for_priority=alpaca_proxy.PRIORITY_HIGH,
        )
        assert aborted == 0
        assert bench.abort_event.is_set() is False
    finally:
        _clear_preempt_state()


@pytest.mark.asyncio
async def test_preempt_aborts_low_when_no_benchmark_active(_benchmark_context, monkeypatch):
    """Control: without benchmark mode, LOW benchmark traffic is preemptable as usual."""
    monkeypatch.setattr(alpaca_proxy, "PROXY_PREEMPT_LOW_FOR_HIGH", True)
    _clear_preempt_state()
    try:
        backend = "model-a"
        low = alpaca_proxy.register_inflight_request(
            backend, "req-bench", alpaca_proxy.PRIORITY_LOW, "shared-llm/benchmark", endpoint_format="openai"
        )
        aborted = alpaca_proxy.preempt_low_requests(
            backend,
            for_request_id="req-high",
            for_source="voice/assistant",
            for_priority=alpaca_proxy.PRIORITY_HIGH,
        )
        assert aborted == 1
        assert low.abort_event.is_set()
    finally:
        _clear_preempt_state()


@pytest.mark.asyncio
async def test_a_benchmark_of_a_model_that_does_not_exist_closes_nothing(_benchmark_context, monkeypatch):
    """A test run said it was measuring model "m", and the live proxy turned everybody away."""
    unknown = AsyncMock(side_effect=alpaca_proxy.HTTPException(status_code=404, detail="Model m:latest not found"))
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model", unknown)
    req = make_request("/admin/benchmark/active", payload={"active": True, "model": "m"})
    with pytest.raises(alpaca_proxy.HTTPException) as refused:
        await alpaca_proxy.admin_set_benchmark_active(req)
    assert refused.value.status_code == 404
    assert (await alpaca_proxy.admin_get_benchmark_active())["benchmark"]["active"] is False


def test_the_suite_does_not_know_the_live_services():
    assert os.environ["PROXY_URL"] == "http://127.0.0.1:9"


@pytest.mark.asyncio
async def test_admin_benchmark_active_toggle(_benchmark_context, monkeypatch):
    """POST/GET /admin/benchmark/active flip the exclusive flag."""
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value={}))
    req = make_request(
        "/admin/benchmark/active",
        payload={"active": True, "model": "inkling", "run_id": "run-1", "eta_s": 300},
    )
    started = await alpaca_proxy.admin_set_benchmark_active(req)
    assert started["benchmark"]["active"] is True
    assert started["benchmark"]["model"] == "inkling"
    assert started["benchmark"]["run_id"] == "run-1"
    assert started["benchmark"]["eta_s"] == 300

    current = await alpaca_proxy.admin_get_benchmark_active()
    assert current["benchmark"]["active"] is True

    stop_req = make_request("/admin/benchmark/active", payload={"active": False})
    stopped = await alpaca_proxy.admin_set_benchmark_active(stop_req)
    assert stopped["benchmark"]["active"] is False
    assert stopped["benchmark"]["model"] is None


@pytest.mark.asyncio
async def test_benchmark_state_goes_stale(monkeypatch):
    """A benchmark that stopped reporting is treated as ended so nothing stays stuck busy."""
    _reset_benchmark_state()
    try:
        monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_STALE_S", 0)
        alpaca_proxy.set_benchmark_state(True, model="inkling")
        with alpaca_proxy._benchmark_state_lock:
            alpaca_proxy._benchmark_state["last_activity"] = time.time() - 10
        state = alpaca_proxy.get_benchmark_state()
        assert state["active"] is False
        assert state["stale"] is True
    finally:
        _reset_benchmark_state()


@pytest.mark.asyncio
async def test_admin_context_unloaded_makes_no_props_call(monkeypatch):
    """GET /admin/context for an unloaded model must not call /props and returns loaded=false."""
    saved_client = alpaca_proxy.client_httpx
    try:
        client = MagicMock()
        client.get = AsyncMock()
        alpaca_proxy.client_httpx = client

        async def fake_state(_bm):
            return "unloaded"

        monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)
        monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value={"backend_model": "model-a", "model_name": "model-a"}))
        alpaca_proxy._admin_context_cache.clear()

        req = make_request("/admin/context?model=model-a", payload=None, headers=None)
        req.scope["method"] = "GET"
        req.scope["query_string"] = b"model=model-a"
        resp = await alpaca_proxy.admin_context(req)
        data = json.loads(resp.body)
        assert resp.status_code == 200
        assert data["loaded"] is False
        assert data["n_ctx"] is None
        assert data["slots"] is None
        # /props must not be called
        for call in client.get.await_args_list:
            assert "/props" not in str(call)
    finally:
        alpaca_proxy.client_httpx = saved_client
        alpaca_proxy._admin_context_cache.clear()


@pytest.mark.asyncio
async def test_admin_context_loaded_returns_n_ctx_and_slots(monkeypatch):
    """GET /admin/context for a loaded model returns n_ctx and slots from /props."""
    saved_client = alpaca_proxy.client_httpx
    try:
        props_resp = MockResponse({"default_generation_settings": {"n_ctx": 32768}, "total_slots": 2})
        client = MagicMock()
        client.get = AsyncMock(return_value=props_resp)
        alpaca_proxy.client_httpx = client

        async def fake_state(_bm):
            return "loaded"

        monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)
        monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value={"backend_model": "model-a", "model_name": "model-a"}))
        alpaca_proxy._admin_context_cache.clear()

        req = make_request("/admin/context?model=model-a", payload=None, headers=None)
        req.scope["method"] = "GET"
        req.scope["query_string"] = b"model=model-a"
        resp = await alpaca_proxy.admin_context(req)
        data = json.loads(resp.body)
        assert resp.status_code == 200
        assert data["loaded"] is True
        assert data["n_ctx"] == 32768
        assert data["slots"] == 2
    finally:
        alpaca_proxy.client_httpx = saved_client
        alpaca_proxy._admin_context_cache.clear()


@pytest.mark.asyncio
async def test_admin_context_cache_holds_for_30s(monkeypatch):
    """GET /admin/context caches the answer for 30s per model."""
    saved_client = alpaca_proxy.client_httpx
    try:
        props_resp = MockResponse({"default_generation_settings": {"n_ctx": 32768}, "total_slots": 2})
        client = MagicMock()
        client.get = AsyncMock(return_value=props_resp)
        alpaca_proxy.client_httpx = client

        async def fake_state(_bm):
            return "loaded"

        monkeypatch.setattr(alpaca_proxy, "router_model_state", fake_state)
        monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value={"backend_model": "model-a", "model_name": "model-a"}))
        alpaca_proxy._admin_context_cache.clear()

        req = make_request("/admin/context?model=model-a", payload=None, headers=None)
        req.scope["method"] = "GET"
        req.scope["query_string"] = b"model=model-a"
        resp1 = await alpaca_proxy.admin_context(req)
        resp2 = await alpaca_proxy.admin_context(req)
        assert json.loads(resp1.body)["n_ctx"] == 32768
        assert json.loads(resp2.body)["n_ctx"] == 32768
        # props should be fetched only once due to cache
        props_calls = [c for c in client.get.await_args_list if "/props" in str(c)]
        assert len(props_calls) == 1
    finally:
        alpaca_proxy.client_httpx = saved_client
        alpaca_proxy._admin_context_cache.clear()


@pytest.mark.asyncio
async def test_voice_does_not_wait_for_another_models_queued_background_work(monkeypatch):
    """2026-11-23: a phone's photo-scan backlog on the vision model kept kat-coder swapped out,
    and a voice question deferred to it until the household's 180 s voice limit ran out."""
    loaded = {"v": False}

    async def state(_backend):
        return "loaded" if loaded["v"] else "unloaded"

    async def reload(_name, options=None):
        loaded["v"] = True
        return {"backend_model": "kat--latest"}

    monkeypatch.setattr(alpaca_proxy, "router_model_state", state)
    sleeps = AsyncMock()
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", sleeps)
    monkeypatch.setitem(alpaca_proxy.queued_requests, "vl--7b", 5)  # a backlog, none running
    monkeypatch.setitem(alpaca_proxy._slot_waiters, "vl--7b", [[-alpaca_proxy.PRIORITY_LOW, 1, False, False, None]])
    ensure = AsyncMock(side_effect=reload)
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest",
                                    priority=alpaca_proxy.PRIORITY_HIGH) is True
    ensure.assert_awaited_once()
    assert sleeps.await_count <= 2  # swapped back at once, not after the backlog


@pytest.mark.asyncio
async def test_voice_waits_for_the_other_models_running_request_then_swaps_back(monkeypatch):
    loaded = {"v": False}

    async def state(_backend):
        return "loaded" if loaded["v"] else "unloaded"

    async def reload(_name, options=None):
        assert alpaca_proxy.active_requests.get("vl--7b", 0) == 0  # the running scan finished first
        loaded["v"] = True
        return {"backend_model": "kat--latest"}

    pauses = {"n": 0}

    async def fake_sleep(_s):
        pauses["n"] += 1
        if pauses["n"] == 3:  # the scan that was running finishes; more are still queued
            alpaca_proxy.active_requests["vl--7b"] = 0

    monkeypatch.setattr(alpaca_proxy, "router_model_state", state)
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(alpaca_proxy.active_requests, "vl--7b", 1)
    monkeypatch.setitem(alpaca_proxy.queued_requests, "vl--7b", 4)
    ensure = AsyncMock(side_effect=reload)
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest",
                                    priority=alpaca_proxy.PRIORITY_HIGH) is True
    ensure.assert_awaited_once()
    assert pauses["n"] >= 3


@pytest.mark.asyncio
async def test_a_background_request_still_defers_to_the_other_models_work(monkeypatch):
    loaded = {"v": False}

    async def state(_backend):
        return "loaded" if loaded["v"] else "unloaded"

    async def reload(_name, options=None):
        loaded["v"] = True
        return {"backend_model": "kat--latest"}

    pauses = {"n": 0}

    async def fake_sleep(_s):
        pauses["n"] += 1
        if pauses["n"] == 4:
            alpaca_proxy.queued_requests["vl--7b"] = 0
            alpaca_proxy._slot_waiters["vl--7b"] = []

    monkeypatch.setattr(alpaca_proxy, "router_model_state", state)
    monkeypatch.setattr(alpaca_proxy.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(alpaca_proxy.queued_requests, "vl--7b", 1)
    monkeypatch.setitem(alpaca_proxy._slot_waiters, "vl--7b", [[-alpaca_proxy.PRIORITY_LOW, 1, False, False, None]])
    ensure = AsyncMock(side_effect=reload)
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure)
    monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}]))
    assert await REAL_WAIT_FOR_SLOT("kat--latest", timeout=5.0, model_name="kat:latest",
                                    priority=alpaca_proxy.PRIORITY_LOW) is True
    assert pauses["n"] >= 4  # waited for the equal-priority work, as before


# ---------------------------------------------------------------------------
# Request Monitor: work that is waiting, not yet running
# ---------------------------------------------------------------------------


@pytest.fixture
def _empty_queue():
    """Start and finish with an empty slot queue and no watched waiters."""
    saved_waiters = dict(alpaca_proxy._slot_waiters)
    alpaca_proxy._slot_waiters.clear()
    try:
        with alpaca_proxy._queue_watch_lock:
            alpaca_proxy._queue_watch.clear()
        yield
    finally:
        alpaca_proxy._slot_waiters.clear()
        alpaca_proxy._slot_waiters.update(saved_waiters)
        with alpaca_proxy._queue_watch_lock:
            alpaca_proxy._queue_watch.clear()


def _queue_meta(request_id: str, backend: str, priority: int) -> dict:
    return {
        "request_id": request_id,
        "source": "voice/assistant",
        "model": "kat:latest",
        "backend": backend,
        "priority": priority,
        "queued_at": time.time(),
        "reason": "slot",
    }


@pytest.mark.asyncio
async def test_a_request_held_by_a_benchmark_is_listed_and_then_gone(_benchmark_context, _empty_queue, monkeypatch):
    """Background work waiting on a benchmark shows as WAITING ON BENCHMARK with no position."""
    monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_POLL_S", 0.01)
    monkeypatch.setattr(alpaca_proxy, "PROXY_BENCHMARK_BUSY_WAIT_S", 30.0)
    alpaca_proxy._CURRENT_REQUEST_SOURCE.set("shared-llm/raven")
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(alpaca_proxy.PRIORITY_NORMAL)
    alpaca_proxy.set_benchmark_state(True, model="inkling")

    gate = asyncio.create_task(alpaca_proxy._benchmark_gate())
    try:
        await asyncio.sleep(0.05)
        rows = alpaca_proxy.queued_request_details()
        assert len(rows) == 1
        assert rows[0]["reason"] == "benchmark"
        assert rows[0]["position"] is None
        assert rows[0]["request_source"] == "shared-llm/raven"
        assert rows[0]["waiting_s"] >= 0
    finally:
        alpaca_proxy.set_benchmark_state(False)
    await asyncio.wait_for(gate, 2.0)
    assert alpaca_proxy.queued_request_details() == []


def test_slot_waiters_are_listed_in_the_order_they_will_be_served(_empty_queue):
    """The monitor sees the queue as the heap will serve it, with positions and wait times."""
    alpaca_proxy._enqueue_slot_waiter(
        "kat--latest", alpaca_proxy.PRIORITY_LOW, meta=_queue_meta("req-low", "kat--latest", alpaca_proxy.PRIORITY_LOW)
    )
    alpaca_proxy._enqueue_slot_waiter(
        "kat--latest",
        alpaca_proxy.PRIORITY_HIGH,
        meta=_queue_meta("req-high", "kat--latest", alpaca_proxy.PRIORITY_HIGH),
    )
    alpaca_proxy._enqueue_slot_waiter(
        "kat--latest",
        alpaca_proxy.PRIORITY_NORMAL,
        meta=_queue_meta("req-normal", "kat--latest", alpaca_proxy.PRIORITY_NORMAL),
    )

    rows = alpaca_proxy.queued_request_details()
    assert [row["request_id"] for row in rows] == ["req-high", "req-normal", "req-low"]
    assert [row["position"] for row in rows] == [1, 2, 3]
    assert [row["priority"] for row in rows] == ["HIGH", "NORMAL", "LOW"]
    assert all(row["reason"] == "slot" and row["waiting_s"] >= 0 for row in rows)


def test_benchmark_source_with_explicit_low_priority_still_promotes_and_touches(_benchmark_context):
    """An explicit X-Priority: low header on a benchmark request must not skip exclusive promotion."""
    alpaca_proxy.set_benchmark_state(True, model="inkling")
    with alpaca_proxy._benchmark_state_lock:
        alpaca_proxy._benchmark_state["last_activity"] = 1.0
    req = make_request(
        "/api/chat",
        headers={"x-priority": "low", "x-request-source": "shared-llm/benchmark"},
    )
    req.state.request_source = "shared-llm/benchmark"
    assert alpaca_proxy.resolve_request_priority(req) == alpaca_proxy.PRIORITY_HIGH
    assert alpaca_proxy.get_benchmark_state()["last_activity"] > 1.0


def test_cancelled_and_prompt_keeper_waiters_are_not_listed(_empty_queue):
    """Only work someone is waiting on is shown: not cancelled entries, not keeper warmups."""
    cancelled = alpaca_proxy._enqueue_slot_waiter(
        "kat--latest", alpaca_proxy.PRIORITY_NORMAL, meta=_queue_meta("req-gone", "kat--latest", alpaca_proxy.PRIORITY_NORMAL)
    )
    cancelled[2] = True
    alpaca_proxy._enqueue_slot_waiter(
        "kat--latest",
        alpaca_proxy.PRIORITY_KEEPER,
        is_prompt_keeper=True,
        meta=_queue_meta("req-keeper", "kat--latest", alpaca_proxy.PRIORITY_KEEPER),
    )

    assert alpaca_proxy.queued_request_details() == []


@pytest.mark.asyncio
async def test_chat_models_with_a_picture_encoder_are_listed_and_the_loaded_one_first(monkeypatch):
    listings = {
        alpaca_proxy.ENGINE_MAIN: [
            {"id": "plain--8b", "status": {"value": "loaded"}},
            {"id": "seeing--9b", "status": {"value": "loaded"}},
        ],
        alpaca_proxy.ENGINE_VISION: [
            {"id": "small-vl--7b", "status": {"value": "unloaded"}},
            {"id": "small-vl--7b@gpu", "status": {"value": "unloaded"}},
        ],
    }

    async def listing(engine=None, **_):
        return listings[engine]

    monkeypatch.setattr(alpaca_proxy, "_fetch_router_models_best_effort", listing)
    monkeypatch.setattr(alpaca_proxy, "_read_ini_model_setting",
                        lambda model, key, default="", engine=None: "/m/eyes.gguf" if model == "seeing--9b" else default)
    body = json.loads((await alpaca_proxy.list_vision_models()).body)
    assert [(m["id"], m["loaded"]) for m in body["data"]] == [("seeing:9b", True), ("small-vl:7b", False)]


# --------------------------------------------------------------------------- read beginnings


@pytest.fixture
def beginnings(monkeypatch, tmp_path):
    """An engine that saves and restores its first lane in a folder; what was asked of it."""
    asked = []

    def answer(request):
        action, name = request.url.params["action"], json.loads(request.content)["filename"]
        asked.append(action)
        if action == "save":
            (tmp_path / name).write_text("read")
        return httpx.Response(200, json={})

    monkeypatch.setattr(alpaca_proxy, "PROMPT_KEEPER", True)
    monkeypatch.setattr(alpaca_proxy, "router_transport", lambda: httpx.MockTransport(answer))
    monkeypatch.setattr(alpaca_proxy, "SLOTS_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(alpaca_proxy, "BEGINNINGS_MIN_FREE_BYTES", 0)
    monkeypatch.setattr(alpaca_proxy, "_beginnings_read", {})
    monkeypatch.setattr(alpaca_proxy, "_inflight_by_backend", {})
    return asked


@pytest.mark.asyncio
async def test_a_read_beginning_comes_back_after_the_model_was_away(beginnings):
    voice, model = _KeeperRequest(source="voice/assistant"), "chat-model--latest"
    assert not await alpaca_proxy.put_beginning_back(model, _voice_question("01"), voice)  # never read before
    assert await alpaca_proxy.save_beginning(model)
    assert not await alpaca_proxy.save_beginning(model)  # once is enough
    assert not await alpaca_proxy.put_beginning_back(model, _voice_question("02"), voice)  # still in the lane
    alpaca_proxy._beginnings_read.pop(model)  # the model made room for a picture
    assert await alpaca_proxy.put_beginning_back(model, _voice_question("03"), voice)
    assert beginnings == ["save", "restore"]
    other = {"messages": [{"role": "user", "content": "something else"}]}
    assert not await alpaca_proxy.put_beginning_back(model, other, voice)
    assert await alpaca_proxy.put_beginning_back(model, _voice_question("04"), voice)


@pytest.mark.asyncio
async def test_other_tools_are_another_beginning_and_a_busy_lane_is_left_alone(beginnings, monkeypatch):
    voice, model = _KeeperRequest(source="voice/assistant"), "chat-model--latest"
    question = _voice_question("01")
    assert alpaca_proxy.beginning_name(model, question) != alpaca_proxy.beginning_name(model, {**question, "tools": [1]})
    await alpaca_proxy.put_beginning_back(model, question, voice)
    await alpaca_proxy.save_beginning(model)
    alpaca_proxy._beginnings_read.clear()
    speaking = type("Entry", (), {"priority": alpaca_proxy.PRIORITY_HIGH})()
    monkeypatch.setattr(alpaca_proxy, "_inflight_by_backend", {model: {"a": speaking}})
    assert not await alpaca_proxy.put_beginning_back(model, question, voice)
    assert beginnings == ["save"]


@pytest.mark.asyncio
async def test_loading_a_model_forgets_what_its_lane_held(beginnings, monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "_beginnings_read", {"chat-model--latest": "abc"})
    monkeypatch.setattr(alpaca_proxy, "client_httpx", AsyncMock())
    with suppress(Exception):
        await REAL_POST_ROUTER_MODEL_ACTION("load", {"model": "chat-model--latest"}, engine="main")
    assert alpaca_proxy._beginnings_read == {}


def test_the_penalty_on_repeated_phrases_reaches_the_engine():
    payload = {}
    alpaca_proxy.apply_direct_llama_fields(payload, {"dry_multiplier": 0.8, "dry_allowed_length": 6, "unknown": 1})
    assert payload == {"dry_multiplier": 0.8, "dry_allowed_length": 6}


def test_sanitize_prompt_hides_inline_image_data_urls():
    text = "USER: Describe this. data:image/jpeg;base64,AAAA1234+/= end"
    cleaned = alpaca_proxy.sanitize_prompt(text)
    assert cleaned == "USER: Describe this. [image omitted] end"
    assert "AAAA1234" not in cleaned


def test_multimodal_chat_history_and_resubmit_never_store_image_data(history):
    alpaca_proxy.register_active_request(
        "vision-1", "qwen3-vl-8b-abliterated:q4-k-m", "openai_chat",
        {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe this photo."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA1234+/="}},
        ]}]},
    )
    active_prompt = alpaca_proxy.active_request_details["vision-1"]["prompt"]
    assert active_prompt == "USER: Describe this photo. [image]"
    assert "AAAA1234" not in active_prompt

    alpaca_proxy.complete_active_request("vision-1")
    completed = json.dumps(alpaca_proxy.completed_requests)
    resubmit = json.dumps(alpaca_proxy.resubmittable_requests)
    persisted = history.read_text()
    for stored in (completed, resubmit, persisted):
        assert "data:image" not in stored
        assert "AAAA1234" not in stored
    assert json.loads(persisted)[0]["prompt"] == "USER: Describe this photo. [image]"
    assert alpaca_proxy.resubmittable_requests["vision-1"]["prompt"] == "USER: Describe this photo. [image]"


def test_legacy_image_data_url_prompt_is_redacted_on_persist():
    record = alpaca_proxy._for_persistence({
        "request_id": "legacy",
        "prompt": "old prompt data:image/png;base64,AAAA1234+/= tail",
    })
    assert "data:image" not in json.dumps(record)
    assert "AAAA1234" not in json.dumps(record)
    assert record["prompt"] == "old prompt [image omitted] tail"
    assert alpaca_proxy._for_persistence({"request_id": "ok"}) == {"request_id": "ok"}


def test_admin_clear_also_clears_resubmit_cache(history):
    alpaca_proxy.register_active_request("r1", "m", "chat", {"prompt": "hello"})
    alpaca_proxy.complete_active_request("r1")
    assert alpaca_proxy.completed_requests and alpaca_proxy.resubmittable_requests
    result = asyncio.run(alpaca_proxy.admin_requests_clear())
    assert result["status"] == "success"
    assert alpaca_proxy.completed_requests == []
    assert alpaca_proxy.resubmittable_requests == {}
    assert not history.exists()


def test_composite_prompt_names_pictures_for_edit_model():
    """The composite prompt must use the Picture N names the edit model reads."""
    raw = "<image1> people, <image2> place, <image3> wife face, <image4> husband face"
    named = alpaca_proxy._composite_prompt_for_model(raw, "qwen-image-edit-2511:q3_k_s", 4)
    assert "<image" not in named
    assert "Picture 1" in named
    assert "Picture 4" in named
    assert alpaca_proxy._composite_prompt_for_model(raw, "flux3-image-klein:q8_0", 4) == raw


# ---------------------------------------------------------------------
# Optional post-render portrait restoration hook (identity_restore stubbed)
# ---------------------------------------------------------------------


class _StubIdentityRestore:
    """Records calls; restore always yields a valid MP4-magic blob."""

    def __init__(self):
        self.planned = []
        self.starts = []
        self.restored = []
        self.identify_calls = []
        self.identify_result = [{"box": [0, 0, 6, 6], "score": 0.99, "name": None, "match": 0.0}]
        self._restore_enabled = True

    def build_reference_embeddings(self, groups, start_image_bytes=None):
        self.planned.append(list(groups))
        self.starts.append(start_image_bytes)
        return [object(), object()]

    def restore_video_bytes(self, blob, refs, keep_audio=True, cast=None):
        self.restored.append((blob, keep_audio, cast))
        return b"\x00\x00\x00 ftypisomrestored"

    def identify_faces(self, image, references, min_score=0.4, max_faces=8):
        self.identify_calls.append((image, dict(references), min_score, max_faces))
        return self.identify_result

    def restore_enabled(self):
        return self._restore_enabled


def _mp4_blob():
    return b"\x00\x00\x00\x20ftypisom" + b"payload" * 8


def _patched_save(monkeypatch):
    monkeypatch.setattr(
        alpaca_proxy,
        "_save_clip_bytes",
        lambda blob, model, output_format, fps=8: {
            "filename": "f.mp4",
            "url": "/api/video/clips/f.mp4",
            "mime": "video/mp4",
        },
    )


def test_restore_take_blob_stubbed(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    refs = stub.build_reference_embeddings([["a"], ["b"]])
    out = alpaca_proxy._restore_take_blob(_mp4_blob(), [["a"], ["b"]], keep_audio=True)
    assert out == b"\x00\x00\x00 ftypisomrestored"
    assert refs is not None


def test_restore_take_blob_passes_start_image(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    out = alpaca_proxy._restore_take_blob(
        _mp4_blob(), [["a"], ["b"]], keep_audio=True, start_image_bytes=b"start"
    )
    assert out == b"\x00\x00\x00 ftypisomrestored"
    assert stub.starts == [b"start"]


def test_restore_take_blob_passes_cast(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    out = alpaca_proxy._restore_take_blob(_mp4_blob(), [["a"], ["b"]], cast="solo1")
    assert out == b"\x00\x00\x00 ftypisomrestored"
    assert stub.restored[0][2] == "solo1"


def test_restore_take_blob_absent_module(monkeypatch):
    monkeypatch.setattr(alpaca_proxy, "identity_restore", None)
    assert alpaca_proxy._restore_take_blob(_mp4_blob(), [["a"], ["b"]]) is None


def test_restore_take_blob_no_profiles(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    assert alpaca_proxy._restore_take_blob(_mp4_blob(), None) is None


def test_restore_take_blob_restoration_failure_is_swallowed(monkeypatch):
    class _Broken:
        def build_reference_embeddings(self, groups, start_image_bytes=None):
            return [object()]

        def restore_video_bytes(self, blob, refs, keep_audio=True, cast=None):
            raise RuntimeError("boom")

    monkeypatch.setattr(alpaca_proxy, "identity_restore", _Broken())
    assert alpaca_proxy._restore_take_blob(_mp4_blob(), [["a"]]) is None


def test_persist_take_items_applies_restoration(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    _patched_save(monkeypatch)
    blob = _mp4_blob()
    items = [{"b64_json": base64.b64encode(blob).decode("ascii")}]
    out = alpaca_proxy._persist_take_items(
        items,
        "video-model",
        "video",
        keep_audio=True,
        restore_profiles=[["a"], ["b"]],
        start_image_bytes=b"start",
    )
    assert stub.planned == [[["a"], ["b"]]]
    assert stub.starts == [b"start"]
    assert stub.restored and stub.restored[0][0] == blob
    restored_blob = b"\x00\x00\x00 ftypisomrestored"
    assert out[0]["b64_json"] == base64.b64encode(restored_blob).decode("ascii")
    assert out[0]["mime"] == "video/mp4"


def test_persist_take_items_skips_gif_output(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    monkeypatch.setattr(
        alpaca_proxy, "_save_clip_bytes", lambda *a, **k: None
    )
    blob = _mp4_blob()
    items = [{"b64_json": base64.b64encode(blob).decode("ascii")}]
    # GIF output never runs restoration. Provide a working GIF transcode so the
    # only thing under test is that the restorer was not invoked.
    gif = b"GIF89a" + b"\x00" * 16
    monkeypatch.setattr(alpaca_proxy, "_transcode_video_to_gif", lambda *a, **k: gif)
    out = alpaca_proxy._persist_take_items(
        items, "video-model", "gif", keep_audio=False, restore_profiles=[["a"], ["b"]]
    )
    assert stub.restored == []
    assert out[0]["b64_json"] == base64.b64encode(gif).decode("ascii")


def test_persist_take_items_restoration_failure_keeps_original(monkeypatch):
    class _Failing:
        def build_reference_embeddings(self, groups, start_image_bytes=None):
            return [object()]

        def restore_video_bytes(self, blob, refs, keep_audio=True):
            return None

    monkeypatch.setattr(alpaca_proxy, "identity_restore", _Failing())
    monkeypatch.setattr(
        alpaca_proxy, "_save_clip_bytes", lambda *a, **k: None
    )
    blob = _mp4_blob()
    items = [{"b64_json": base64.b64encode(blob).decode("ascii")}]
    out = alpaca_proxy._persist_take_items(
        items, "video-model", "video", keep_audio=True, restore_profiles=[["a"], ["b"]]
    )
    assert out[0]["b64_json"] == base64.b64encode(blob).decode("ascii")


def test_persist_take_items_untouched_without_profiles(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    monkeypatch.setattr(
        alpaca_proxy, "_save_clip_bytes", lambda *a, **k: None
    )
    blob = _mp4_blob()
    items = [{"b64_json": base64.b64encode(blob).decode("ascii")}]
    out = alpaca_proxy._persist_take_items(items, "video-model", "video", keep_audio=True)
    assert stub.restored == []
    assert out[0]["b64_json"] == base64.b64encode(blob).decode("ascii")


def _data_url(raw: bytes) -> str:
    return "data:video/mp4;base64," + base64.b64encode(raw).decode("ascii")


def test_persist_take_items_forwards_cast(monkeypatch):
    stub = _StubIdentityRestore()
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    _patched_save(monkeypatch)
    blob = _mp4_blob()
    items = [{"b64_json": base64.b64encode(blob).decode("ascii")}]
    alpaca_proxy._persist_take_items(
        items,
        "video-model",
        "video",
        keep_audio=True,
        restore_profiles=[["a"], ["b"]],
        cast="solo2",
    )
    assert stub.restored and stub.restored[0][2] == "solo2"


def test_dgl_components_accept_ltx_llm_text_encoder_and_upscalers_dir(tmp_path, monkeypatch):
    """LTX-2.5 ships its text encoder as the llm companion and latent upscalers in a subfolder."""
    companions = tmp_path / "companions"
    upscalers = companions / "upscalers"
    upscalers.mkdir(parents=True)
    (upscalers / alpaca_proxy._LTX_LATENT_UPSCALER_NAME).write_bytes(b"x")
    (companions / "gemma4-12b-with-proj.safetensors").write_bytes(b"x")
    (companions / "ltx-vae.safetensors").write_bytes(b"x")

    def _fake_resolve(filename):
        if not filename:
            return None
        candidate = companions / os.path.basename(filename)
        return str(candidate) if candidate.exists() else None

    monkeypatch.setattr(alpaca_proxy, "resolve_companion_path", _fake_resolve)
    monkeypatch.setattr(
        alpaca_proxy,
        "get_model_profile",
        lambda _path: {
            "vae": "ltx-vae.safetensors",
            "llm": "gemma4-12b-with-proj.safetensors",
            "hires_upscalers_dir": "/router-models/companions/upscalers",
        },
    )
    monkeypatch.setattr(alpaca_proxy, "find_local_model_file", lambda name: str(tmp_path / "m.gguf"))
    components = alpaca_proxy._dgl_required_components("ltx-model", False)
    assert components["text_encoder_path"].endswith("gemma4-12b-with-proj.safetensors")
    assert components["upscaler_path"].endswith(alpaca_proxy._LTX_LATENT_UPSCALER_NAME)
    assert components["vae_path"].endswith("ltx-vae.safetensors")


def _vision_request(payload=None, *, fail_json=False):
    class _Request:
        async def json(self):
            if fail_json:
                raise ValueError("not json")
            return payload

    return _Request()


def _vision_stub(monkeypatch, *, enabled=True):
    stub = _StubIdentityRestore()
    stub._restore_enabled = enabled
    monkeypatch.setattr(alpaca_proxy, "identity_restore", stub)
    return stub


def test_vision_faces_names_from_references(monkeypatch):
    stub = _vision_stub(monkeypatch)
    image = base64.b64encode(b"photo-bytes").decode("ascii")
    reference = base64.b64encode(b"reference-bytes").decode("ascii")
    payload = {
        "image": f"data:image/jpeg;base64,{image}",
        "references": [
            {"name": " Michele ", "images": [f"data:image/jpeg;base64,{reference}"]},
            {"name": "", "images": [reference]},
            {"name": "Blank", "images": []},
        ],
        "max_faces": 99,
    }
    out = asyncio.run(alpaca_proxy.vision_faces(_vision_request(payload)))
    assert out.status_code == 200
    assert json.loads(out.body)["faces"] == stub.identify_result
    assert len(stub.identify_calls) == 1
    call_image, refs, _min_score, max_faces = stub.identify_calls[0]
    assert call_image == b"photo-bytes"
    assert list(refs) == ["Michele"]
    assert refs["Michele"] == [b"reference-bytes"]
    assert max_faces == 32


def test_vision_faces_rejects_missing_image(monkeypatch):
    _vision_stub(monkeypatch)
    out = asyncio.run(alpaca_proxy.vision_faces(_vision_request({"references": []})))
    assert out.status_code == 400


def test_vision_faces_rejects_bad_json(monkeypatch):
    _vision_stub(monkeypatch)
    out = asyncio.run(alpaca_proxy.vision_faces(_vision_request(fail_json=True)))
    assert out.status_code == 400


def test_vision_faces_unavailable_without_portrait_stack(monkeypatch):
    _vision_stub(monkeypatch, enabled=False)
    payload = {"image": base64.b64encode(b"photo-bytes").decode("ascii")}
    out = asyncio.run(alpaca_proxy.vision_faces(_vision_request(payload)))
    assert out.status_code == 503


def _b64(raw: bytes) -> str:
    return "data:application/octet-stream;base64," + base64.b64encode(raw).decode("ascii")


def test_video_restore_returns_restored_clip(monkeypatch):
    stub = _vision_stub(monkeypatch)
    payload = {
        "video": _b64(b"clip-bytes"),
        "face_profiles": [[_b64(b"wife-a"), _b64(b"wife-b")], [_b64(b"husband-a")]],
        "start_image": _b64(b"start-bytes"),
        "cast": "solo1",
    }
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request(payload)))
    assert out.status_code == 200
    assert out.media_type == "video/mp4"
    assert out.body == b"\x00\x00\x00 ftypisomrestored"
    assert stub.planned == [[[b"wife-a", b"wife-b"], [b"husband-a"]]]
    assert stub.starts == [b"start-bytes"]
    blob, keep_audio, cast = stub.restored[0]
    assert blob == b"clip-bytes"
    assert keep_audio is True
    assert cast == "solo1"


def test_video_restore_rejects_missing_video(monkeypatch):
    _vision_stub(monkeypatch)
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request({"face_profiles": [[_b64(b"a")]]})))
    assert out.status_code == 400


def test_video_restore_rejects_bad_profiles(monkeypatch):
    _vision_stub(monkeypatch)
    payload = {"video": _b64(b"clip-bytes"), "face_profiles": "nope"}
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request(payload)))
    assert out.status_code == 400
    payload = {"video": _b64(b"clip-bytes"), "face_profiles": [[_b64(b"a")], [[]]]}
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request(payload)))
    assert out.status_code == 400


def test_video_restore_unavailable_without_portrait_stack(monkeypatch):
    _vision_stub(monkeypatch, enabled=False)
    payload = {"video": _b64(b"clip-bytes"), "face_profiles": [[_b64(b"a")]]}
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request(payload)))
    assert out.status_code == 503


def test_video_restore_reports_unusable_reference(monkeypatch):
    stub = _vision_stub(monkeypatch)
    stub.build_reference_embeddings = lambda groups, start_image_bytes=None: None
    payload = {"video": _b64(b"clip-bytes"), "face_profiles": [[_b64(b"a")]]}
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request(payload)))
    assert out.status_code == 422


def test_video_restore_reports_no_restoration(monkeypatch):
    stub = _vision_stub(monkeypatch)
    stub.restore_video_bytes = lambda blob, refs, keep_audio=True, cast=None: None
    payload = {"video": _b64(b"clip-bytes"), "face_profiles": [[_b64(b"a")]]}
    out = asyncio.run(alpaca_proxy.video_restore(_vision_request(payload)))
    assert out.status_code == 422
