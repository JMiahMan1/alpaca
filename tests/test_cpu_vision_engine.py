from __future__ import annotations

import configparser
import importlib.util
import json
import logging
import os
import pathlib
import re
import tempfile
import time
from typing import ClassVar
from unittest.mock import AsyncMock

import pytest
import yaml
from fastapi import Request

REPO = pathlib.Path(__file__).resolve().parents[1]


def _load_proxy():
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="alpaca-proxy-vision-"))
    os.environ["GRAMMAR_REGISTRY_DIR"] = str(scratch / "grammar")
    os.environ["SCHEMA_REGISTRY_DIR"] = str(scratch / "schema")
    path = REPO / "alpaca-proxy.py"
    spec = importlib.util.spec_from_file_location("alpaca_proxy_vision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


proxy = _load_proxy()
REAL_SAVE_SLOT_CACHE = proxy.save_slot_cache


def _load_puller():
    path = REPO / "alpaca-puller.py"
    spec = importlib.util.spec_from_file_location("alpaca_puller_vision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


puller = _load_puller()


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
        self.calls = []
        self.post_payload = post_payload
        self.get_payload = get_payload if get_payload is not None else {}
        self.get_error = get_error
        self.get_error_prefix = get_error_prefix or ""

    async def post(self, url, json=None, **kwargs):
        self.calls.append({"method": "POST", "url": str(url), "json": json})
        return MockResponse(self.post_payload)

    async def get(self, url, params=None, timeout=None, **kwargs):
        self.calls.append({"method": "GET", "url": str(url), "params": params})
        if self.get_error and str(url).startswith(self.get_error_prefix):
            raise self.get_error
        return MockResponse(self.get_payload)

    async def stream(self, method, url, **kwargs):
        raise NotImplementedError

    async def aclose(self):
        return None


class CacheClient:
    instances: ClassVar[list[CacheClient]] = []

    def __init__(self, **kwargs):
        self.calls = []
        self.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, *, params=None, json=None, **kwargs):
        self.calls.append(("POST", str(url), params, json))
        return MockResponse({"ok": True})


def make_request(path, payload=None):
    body = json.dumps(payload or {}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(b"content-type", b"application/json")],
    }
    return Request(scope, receive)


@pytest.fixture
def proxy_env(tmp_path, monkeypatch):
    state = {
        "main_router": tmp_path / "main-router",
        "prism_router": tmp_path / "prism-router",
        "vision_router": tmp_path / "vision-router",
        "main_cache": tmp_path / "main-cache",
        "prism_cache": tmp_path / "prism-cache",
        "vision_cache": tmp_path / "vision-cache",
    }
    for key in (
        "main_router",
        "prism_router",
        "vision_router",
        "main_cache",
        "prism_cache",
        "vision_cache",
    ):
        state[key].mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(proxy, "ROUTER_MODELS_DIR", state["main_router"])
    monkeypatch.setattr(proxy, "PRISM_ROUTER_MODELS_DIR", state["prism_router"])
    monkeypatch.setattr(proxy, "VISION_ROUTER_MODELS_DIR", state["vision_router"])
    monkeypatch.setattr(proxy, "LLAMA_SERVER_URL", "http://main.test:8080")
    monkeypatch.setattr(proxy, "PRISM_LLAMA_SERVER_URL", "http://prism.test:8082")
    monkeypatch.setattr(proxy, "VISION_LLAMA_SERVER_URL", "http://vision.test:8084")
    monkeypatch.setattr(proxy, "SLOTS_CACHE_DIR", state["main_cache"])
    monkeypatch.setattr(proxy, "PRISM_SLOTS_CACHE_DIR", state["prism_cache"])
    monkeypatch.setattr(proxy, "VISION_SLOTS_CACHE_DIR", state["vision_cache"])
    monkeypatch.setattr(proxy, "_COMPLETED_REQUESTS_PATH", tmp_path / "completed.jsonl")
    monkeypatch.setattr(proxy, "MODEL_ERRORS_FILE", tmp_path / "errors.jsonl")
    monkeypatch.setenv("VISION_GPU_MODE", "cpu")
    for name in ("find_slot_for_request", "restore_slot_cache", "save_slot_cache",
                 "wait_for_llama_server", "wait_for_llama_server_or_restart",
                 "restart_llama_server"):
        monkeypatch.setattr(proxy, name, AsyncMock(return_value=True))
    proxy._profile_engine_cache.clear()
    proxy._profile_value_cache.clear()
    for name in ("active_requests", "queued_requests", "model_loading",
                 "_slot_waiters", "_slot_capacity_cache"):
        getattr(proxy, name).clear()
    proxy._vision_gpu_residents.clear()
    proxy._vision_gpu_sections.clear()
    proxy._cpu_samples.clear()
    proxy.client_httpx = None
    yield state
    proxy.client_httpx = None


def write_profile(router, stem, engine):
    (router / f"{stem}.profile.json").write_text(json.dumps({"engine": engine}))


def resident_entry(model_id, engine=None):
    entry = {"id": model_id, "status": {"value": "loaded"}}
    if engine:
        entry["_engine"] = engine
    return entry


@pytest.mark.asyncio
async def test_vision_gpu_modes(proxy_env, monkeypatch):
    assert proxy.ENGINE_VISION in proxy.VALID_ENGINES
    assert proxy.engine_spec(proxy.ENGINE_VISION)["uses_gpu"] is False

    monkeypatch.delenv("VISION_GPU_MODE", raising=False)
    assert proxy.vision_gpu_mode() == "auto"
    assert proxy.engine_uses_gpu(proxy.ENGINE_VISION) is False
    assert proxy.ENGINE_VISION not in proxy.gpu_engines()

    monkeypatch.setenv("VISION_GPU_MODE", "nonsense")
    assert proxy.vision_gpu_mode() == "auto"

    monkeypatch.setenv("VISION_GPU_MODE", "cpu")
    assert proxy.engine_uses_gpu(proxy.ENGINE_VISION) is False
    assert proxy.ENGINE_VISION not in proxy.gpu_engines()

    monkeypatch.setenv("VISION_GPU_MODE", "gpu")
    assert proxy.engine_uses_gpu(proxy.ENGINE_VISION) is True
    assert proxy.ENGINE_VISION in proxy.gpu_engines()

    monkeypatch.setenv("VISION_GPU_MODE", "auto")
    proxy._vision_gpu_residents.add("eye--q4")
    assert proxy.engine_uses_gpu(proxy.ENGINE_VISION) is True
    assert proxy.ENGINE_VISION in proxy.gpu_engines()


@pytest.mark.asyncio
async def test_vision_profile_resolves_to_vision_url(proxy_env):
    stem = "eye--q4"
    (proxy_env["vision_router"] / f"{stem}.gguf").touch()
    write_profile(proxy_env["vision_router"], stem, "vision")
    proxy._profile_engine_cache.clear()

    assert proxy.engine_for_backend_model(stem) == proxy.ENGINE_VISION
    assert proxy.engine_for_model("eye:q4") == proxy.ENGINE_VISION
    assert proxy.engine_url_for_backend_model(stem) == "http://vision.test:8084"


@pytest.mark.asyncio
async def test_chat_with_image_forwards_to_vision_engine(proxy_env, monkeypatch):
    stem = "eye--q4"
    (proxy_env["vision_router"] / f"{stem}.gguf").touch()
    write_profile(proxy_env["vision_router"], stem, "vision")
    proxy._profile_engine_cache.clear()

    monkeypatch.setattr(
        proxy,
        "ensure_model",
        AsyncMock(return_value={"backend_model": stem, "engine": proxy.ENGINE_VISION}),
    )
    monkeypatch.setattr(proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(proxy, "apply_keep_alive_policy", AsyncMock())
    http = MockHTTPClient(
        post_payload={
            "choices": [
                {"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
    )
    proxy.client_httpx = http

    response = await proxy.chat(
        make_request(
            "/api/chat",
            {
                "model": "eye:q4",
                "messages": [
                    {
                        "role": "user",
                        "content": "what is here?",
                        "images": ["data:image/png;base64,iVBOR"],
                    }
                ],
                "stream": False,
            },
        )
    )

    assert response.status_code == 200
    posts = [c for c in http.calls if c["method"] == "POST" and c["url"].endswith("/v1/chat/completions")]
    assert posts
    assert posts[0]["url"] == "http://vision.test:8084/v1/chat/completions"
    parts = posts[0]["json"]["messages"][0]["content"]
    assert any(part.get("type") == "image_url" for part in parts)


@pytest.mark.asyncio
async def test_vision_engine_never_probes_or_evicts_another_engine(proxy_env):
    class NoGetClient:
        async def get(self, *args, **kwargs):
            raise AssertionError("a CPU-only engine must not probe router models")

    proxy.client_httpx = NoGetClient()
    assert await proxy._other_engine_loaded_models(proxy.ENGINE_VISION) == []


@pytest.mark.asyncio
async def test_main_peer_probe_only_touches_gpu_engines(proxy_env):
    http = MockHTTPClient(
        get_payload={"data": [resident_entry("prism--q4", proxy.ENGINE_PRISM)]}
    )
    proxy.client_httpx = http

    peers = await proxy._other_engine_loaded_models(proxy.ENGINE_MAIN)

    assert [p["id"] for p in peers] == ["prism--q4"]
    gets = [c["url"] for c in http.calls if c["method"] == "GET"]
    assert gets
    assert all("prism.test:8082" in url for url in gets)
    assert not any("vision.test:8084" in url for url in gets)


@pytest.mark.asyncio
async def test_main_peer_probe_includes_loading_entries(proxy_env):
    http = MockHTTPClient(
        get_payload={"data": [resident_entry("prism--q4", proxy.ENGINE_PRISM), {"id": "prism--q3", "status": {"value": "loading"}}]}
    )
    proxy.client_httpx = http

    peers = await proxy._other_engine_loaded_models(proxy.ENGINE_MAIN)

    assert [p["id"] for p in peers] == ["prism--q4", "prism--q3"]


@pytest.mark.asyncio
async def test_vram_eviction_never_touches_vision(proxy_env, monkeypatch):
    async def main_models(reload=False):
        assert reload is True
        return [resident_entry("main--old", proxy.ENGINE_MAIN)]

    async def optional_models(engine, reload=False, timeout=None):
        assert engine == proxy.ENGINE_PRISM
        return [resident_entry("prism--old", proxy.ENGINE_PRISM)]

    unload = AsyncMock()
    restart_optional = AsyncMock()
    monkeypatch.setattr(proxy, "fetch_router_models", main_models)
    monkeypatch.setattr(proxy, "_fetch_router_models_best_effort", optional_models)
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "restart_llama_server", AsyncMock())
    monkeypatch.setattr(proxy, "wait_for_llama_server_or_restart", AsyncMock(return_value=True))
    monkeypatch.setattr(proxy, "_restart_engine", restart_optional)
    monkeypatch.setattr(proxy, "_wait_or_restart_engine", AsyncMock())

    await proxy._evict_llama_vram()

    assert all("vision" not in str(call) for call in unload.await_args_list)
    assert restart_optional.await_args_list == [((proxy.ENGINE_PRISM,), {}), ((proxy.ENGINE_PRISM,), {})][:1]


@pytest.mark.asyncio
async def test_admin_vram_clear_ignores_cpu_only_vision(proxy_env, monkeypatch):
    unload = AsyncMock()
    restart_optional = AsyncMock()
    monkeypatch.setattr(proxy, "unload_sd_model", AsyncMock())
    monkeypatch.setattr(proxy, "fetch_router_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(proxy, "_fetch_router_models_best_effort", AsyncMock(return_value=[]))
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "restart_llama_server", AsyncMock())
    monkeypatch.setattr(proxy, "wait_for_llama_server_or_restart", AsyncMock(return_value=True))
    monkeypatch.setattr(proxy, "_restart_engine", restart_optional)
    monkeypatch.setattr(proxy, "_wait_or_restart_engine", AsyncMock())

    response = await proxy.admin_vram_clear()

    assert response["status"] == "success"
    assert response["restarted_engines"] == []
    assert unload.await_count == 0
    assert restart_optional.await_count == 0
    assert all("vision" not in str(call) for call in unload.await_args_list)


class StopHere(Exception):
    pass


def _resolved(engine, backend_model="main--q4"):
    return {
        "backend_model": backend_model,
        "engine": engine,
        "router_models": [],
        "entry": resident_entry(backend_model, engine),
        "manifest_path": pathlib.Path("/does/not/matter.gguf"),
        "manifest": {"config": {}},
    }


@pytest.mark.asyncio
async def test_gpu_load_ignores_stale_vision_peer(proxy_env, monkeypatch):
    unload = AsyncMock()
    vram = AsyncMock(return_value=100)
    monkeypatch.setattr(proxy, "MAX_LOADED_MODELS", 1)
    monkeypatch.setattr(
        proxy,
        "_other_engine_loaded_models",
        AsyncMock(return_value=[resident_entry("vision--q4", proxy.ENGINE_VISION)]),
    )
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", vram)
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock())
    monkeypatch.setattr(proxy, "_is_healthy_for_engine", AsyncMock(side_effect=StopHere()))

    with pytest.raises(StopHere):
        await proxy._ensure_model_impl("m:q", resolved=_resolved(proxy.ENGINE_MAIN))

    assert unload.await_count == 0
    assert vram.await_count == 1


@pytest.mark.asyncio
async def test_vision_load_does_not_evict_gpu_resident(proxy_env, monkeypatch):
    unload = AsyncMock()
    vram = AsyncMock(return_value=100)
    monkeypatch.setattr(proxy, "MAX_LOADED_MODELS", 1)
    monkeypatch.setattr(
        proxy,
        "_other_engine_loaded_models",
        AsyncMock(return_value=[resident_entry("prism--q4", proxy.ENGINE_PRISM)]),
    )
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", vram)
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock())
    monkeypatch.setattr(proxy, "_is_healthy_for_engine", AsyncMock(side_effect=StopHere()))

    with pytest.raises(StopHere):
        await proxy._ensure_model_impl("eye:q4", resolved=_resolved(proxy.ENGINE_VISION, "eye--q4"))

    assert unload.await_count == 0
    assert vram.await_count == 0


@pytest.fixture
def puller_env(tmp_path, monkeypatch):
    state = {
        "models": tmp_path / "models",
        "main_router": tmp_path / "main-router",
        "prism_router": tmp_path / "prism-router",
        "vision_router": tmp_path / "vision-router",
    }
    for key in state:
        state[key].mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(puller, "MODELS_DIR", state["models"])
    monkeypatch.setattr(puller, "ROUTER_MODELS_DIR", state["main_router"])
    monkeypatch.setattr(puller, "PRISM_ROUTER_MODELS_DIR", state["prism_router"])
    monkeypatch.setattr(puller, "VISION_ROUTER_MODELS_DIR", state["vision_router"])
    monkeypatch.setenv("VISION_ROUTER_MODELS_DIR", str(state["vision_router"]))
    monkeypatch.setenv("VISION_GPU_MODE", "cpu")
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_MAIN)
    yield state


def write_gguf(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\0" * 64)


def add_local_manifest(models, name="eye"):
    blobs = models / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / "sha256-solo").write_bytes(b"GGUF" + b"\0" * 64)
    config_text = json.dumps({"model_type": "llama"})
    (blobs / "sha256-cfg").write_text(config_text)
    manifest = {
        "schemaVersion": 2,
        "config": {"digest": "sha256:cfg", "size": len(config_text.encode())},
        "layers": [{"digest": "sha256:solo", "size": 68, "mediaType": puller.MODEL_LAYER_MEDIA_TYPE}],
    }
    path = models / "manifests" / "registry.ollama.ai" / "library" / name / "latest"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest))


def test_vision_reindex_is_isolated_and_cpu_only(puller_env, monkeypatch):
    add_local_manifest(puller_env["models"], "eye")
    # Explicit engine markers are what make a model visible to a non-main
    # reindex; unannotated models are main-only by design.
    write_profile(puller_env["vision_router"], "eye--latest", puller.ENGINE_VISION)
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_VISION)

    puller.main(["reindex", "--engine", "vision"])

    assert (puller_env["vision_router"] / "eye--latest.gguf").exists()
    assert not (puller_env["main_router"] / "eye--latest.gguf").exists()
    assert not (puller_env["prism_router"] / "eye--latest.gguf").exists()
    ini = (puller_env["vision_router"] / "models.ini").read_text()
    assert "n-gpu-layers = 0" in ini
    assert "n-gpu-layers = 99" not in ini


def test_vision_auto_reindex_writes_hidden_gpu_twin(puller_env, monkeypatch):
    monkeypatch.setenv("VISION_GPU_MODE", "auto")
    add_local_manifest(puller_env["models"], "eye")
    write_profile(puller_env["vision_router"], "eye--latest", puller.ENGINE_VISION)
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_VISION)

    puller.main(["reindex", "--engine", "vision"])

    public_link = puller_env["vision_router"] / "eye--latest.gguf"
    assert public_link.exists()
    assert not (puller_env["vision_router"] / "eye--latest@gpu.gguf").exists()
    ini = (puller_env["vision_router"] / "models.ini").read_text()
    assert "[eye--latest]" in ini
    assert "[eye--latest@gpu]" in ini
    public_section = ini.split("[eye--latest]\n", 1)[1].split("\n[", 1)[0]
    gpu_section = ini.split("[eye--latest@gpu]\n", 1)[1]
    assert "n-gpu-layers = 0" in public_section
    assert "n-gpu-layers = 99" in gpu_section
    assert "model = " in gpu_section


def test_migration_moves_only_the_model_and_keeps_companions(puller_env, monkeypatch):
    add_local_manifest(puller_env["models"], "eye")
    source = puller_env["models"] / "partials" / "eye.gguf"
    write_gguf(source)
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_MAIN)
    puller.main(["import", str(source), "--name", "eye:latest", "--keep-source"])

    companions = puller_env["main_router"] / "companions"
    companions.mkdir(parents=True, exist_ok=True)
    companion = companions / "mmproj-F16.gguf"
    companion.write_bytes(b"projector")

    main_link = puller_env["main_router"] / "eye--latest.gguf"
    assert main_link.exists()
    main_profile = puller.engine_profile_path(main_link)
    assert main_profile.exists()

    puller.main(["migrate", "eye:latest", "--to", "vision"])

    assert not main_link.exists()
    assert not main_profile.exists()
    vision_link = puller_env["vision_router"] / "eye--latest.gguf"
    assert vision_link.exists()
    vision_profile = puller.engine_profile_path(vision_link)
    assert json.loads(vision_profile.read_text()).get("engine") == "vision"
    assert companion.read_bytes() == b"projector"


def add_companion_model(main_router, stem="qwen2.5-vl--7b"):
    """Reproduce the live shape: GGUF + mmproj in companions/, relative link, pinned CPU profile."""
    companions = main_router / "companions"
    companions.mkdir(parents=True, exist_ok=True)
    gguf = companions / "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf"
    write_gguf(gguf)
    projector = companions / "mmproj-F16.gguf"
    projector.write_bytes(b"projector")
    link = main_router / f"{stem}.gguf"
    os.symlink(f"companions/{gguf.name}", link)
    link.parent.joinpath(f"{stem}.profile.json").write_text(
        json.dumps({"mmproj": "/router-models/companions/mmproj-F16.gguf", "n-gpu-layers": "0"})
    )
    return link


def test_companion_model_migrates_to_vision_with_container_link(puller_env, monkeypatch):
    monkeypatch.setenv("VISION_GPU_MODE", "auto")
    link = add_companion_model(puller_env["main_router"])
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_MAIN)

    puller.main(["migrate", "qwen2.5-vl:7b", "--to", "vision"])

    vision_link = puller_env["vision_router"] / "qwen2.5-vl--7b.gguf"
    assert vision_link.is_symlink()
    # Absolute so the vision container resolves it inside its own file tree.
    assert os.readlink(vision_link) == "/router-models/companions/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf"
    assert not link.is_symlink()
    assert not (puller_env["main_router"] / "qwen2.5-vl--7b.profile.json").exists()
    vision_profile = puller.engine_profile_path(vision_link)
    assert json.loads(vision_profile.read_text()).get("engine") == "vision"
    ini = (puller_env["vision_router"] / "models.ini").read_text()
    public_section = ini.split("[qwen2.5-vl--7b]\n", 1)[1].split("\n[", 1)[0]
    assert "model = /router-models-vision/qwen2.5-vl--7b.gguf" in public_section
    assert "mmproj = /router-models/companions/mmproj-F16.gguf" in public_section
    # A profile-pinned CPU layer count stays on the public section only; the
    # hidden twin keeps its GPU layers even though the profile pins "0".
    assert "n-gpu-layers = 0" in public_section
    gpu_section = ini.split("[qwen2.5-vl--7b@gpu]\n", 1)[1]
    assert "n-gpu-layers = 99" in gpu_section
    assert (puller_env["main_router"] / "companions" / "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf").exists()
    assert (puller_env["main_router"] / "companions" / "mmproj-F16.gguf").exists()


def test_failed_companion_migrate_restores_main_link_and_profile(puller_env, monkeypatch):
    link = add_companion_model(puller_env["main_router"])
    original_profile = json.loads((puller_env["main_router"] / "qwen2.5-vl--7b.profile.json").read_text())
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_MAIN)

    def boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(puller, "update_models_ini", boom)

    rc = puller.main(["migrate", "qwen2.5-vl:7b", "--to", "vision"])

    assert rc == 1
    # The source engine kept the model exactly as it was.
    assert link.is_symlink()
    assert os.readlink(link) == "companions/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf"
    assert json.loads((puller_env["main_router"] / "qwen2.5-vl--7b.profile.json").read_text()) == original_profile
    assert not (puller_env["vision_router"] / "qwen2.5-vl--7b.gguf").exists()
    assert not (puller_env["vision_router"] / "qwen2.5-vl--7b.profile.json").exists()


def test_manifest_model_migrates_to_vision_unchanged(puller_env, monkeypatch):
    add_local_manifest(puller_env["models"], "eye")
    source = puller_env["models"] / "partials" / "eye.gguf"
    write_gguf(source)
    monkeypatch.setattr(puller, "_ENGINE", puller.ENGINE_MAIN)
    puller.main(["import", str(source), "--name", "eye:latest", "--keep-source"])
    main_link = puller_env["main_router"] / "eye--latest.gguf"
    original_target = os.readlink(main_link)
    assert "blobs" in original_target

    rc = puller.main(["migrate", "eye:latest", "--to", "vision"])

    assert rc == 0
    assert not main_link.exists()
    vision_link = puller_env["vision_router"] / "eye--latest.gguf"
    assert vision_link.is_symlink()
    assert os.readlink(vision_link) == original_target
    ini = (puller_env["vision_router"] / "models.ini").read_text()
    assert "[eye--latest]" in ini


def test_companion_migrate_to_prism_is_refused(puller_env):
    link = add_companion_model(puller_env["main_router"])

    rc = puller.main(["migrate", "qwen2.5-vl:7b", "--to", "prism"])

    assert rc == 1
    assert link.is_symlink()
    assert (puller_env["main_router"] / "qwen2.5-vl--7b.profile.json").exists()
    assert not (puller_env["prism_router"] / "qwen2.5-vl--7b.gguf").exists()


def _env(service):
    env = service.get("environment", {})
    if isinstance(env, dict):
        return {str(k): str(v) for k, v in env.items()}
    return dict(part.split("=", 1) for part in env)


def _entrypoint(service):
    value = service.get("entrypoint", "")
    if isinstance(value, str):
        return value
    return " ".join(str(part) for part in value)


def test_compose_adds_mode_switchable_vision_without_touching_other_services():
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    services = compose["services"]
    main = services["llama-server"]
    vision = services["llama-server-vision"]

    assert vision["build"]["dockerfile"] == main["build"]["dockerfile"]
    assert vision.get("image") == main.get("image")
    assert "profiles" not in vision
    assert "depends_on" not in vision
    for name, service in services.items():
        depends = service.get("depends_on") or {}
        assert "llama-server-vision" not in depends, name

    env = _env(vision)
    assert "${VISION_GPU_MODE:-auto}" in env["VISION_GPU_MODE"]
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "NVIDIA_VISIBLE_DEVICES" not in env
    reservations = vision.get("deploy", {}).get("resources", {}).get("reservations") or {}
    devices = reservations.get("devices") or []
    assert any(
        device.get("driver") == "cdi"
        and device.get("device_ids") == ["${GPU_SECONDARY:-nvidia.com/gpu=all}"]
        and "gpu" in (device.get("capabilities") or [])
        for device in devices
    )

    assert "127.0.0.1:8084:8084" in vision.get("ports", [])
    volumes = vision.get("volumes", [])
    assert any(".alpaca-router-vision:/router-models-vision" in v for v in volumes)
    # Companions stay in the main router's dir; the vision engine mounts them
    # read-only at the path migrated profiles reference.
    assert any(".alpaca-router/companions:/router-models/companions:ro" in v for v in volumes)
    assert any(".slots-cache-vision:/slots-cache" in v for v in volumes)
    assert vision.get("mem_limit") == "16g"

    entry = _entrypoint(vision)
    assert "/bin/sh" in entry
    assert "$${VISION_GPU_MODE:-auto}" in entry
    assert 'CUDA_VISIBLE_DEVICES=""' in entry
    assert "/app/llama-server" in entry
    assert "--port 8084" in entry
    assert "--models-preset /router-models-vision/models.ini" in entry
    assert "--threads " in entry and "${VISION_THREADS:-6}" in entry
    assert "llama-server-flags.py" not in entry
    assert "llama-server-entrypoint.sh" not in entry


def _compose_duration_seconds(value: str) -> int:
    """Parse a compose duration (30s, 10m) into seconds."""
    match = re.fullmatch(r"(\d+)([smh])", str(value))
    assert match, f"not a compose duration: {value!r}"
    return int(match.group(1)) * {"s": 1, "m": 60, "h": 3600}[match.group(2)]


def test_each_engine_probes_the_port_it_serves_on():
    """A healthcheck must aim at the port the engine actually serves.

    The shared llama.cpp server image ships HEALTHCHECK CMD ["curl", "-f",
    "http://localhost:8080/health"] (upstream .devops/cuda.Dockerfile, server
    stage). llama-server serves on that default port and may keep the image's
    check; llama-server-vision serves 8084 and needs its own probe (Docker
    kept reporting it unhealthy while it served requests fine). Prism's image
    (Dockerfile.llama-server-prism, plain nvidia/cuda) carries no HEALTHCHECK
    at all, so compose adds none.
    """
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    services = compose["services"]

    def serve_port(name: str) -> int:
        entry = _entrypoint(services[name])
        match = re.search(r"--port\s+(\d+)", entry)
        # No explicit port means the llama.cpp default: the image exports
        # LLAMA_ARG_PORT=8080 and llama-server-flags.py writes --port 8080.
        return int(match.group(1)) if match else 8080

    def probe_urls(name: str) -> list[str]:
        check = services[name].get("healthcheck") or {}
        parts = check.get("test")
        if isinstance(parts, str):
            parts = [parts]
        if not parts:
            return []
        return re.findall(r"https?://\S+", " ".join(str(part) for part in parts))

    # Whatever probe an engine carries (compose here, or a copied image's
    # HEALTHCHECK), it must aim at the port that engine serves.
    for name in ("llama-server", "llama-server-vision", "llama-server-prism"):
        port = serve_port(name)
        for url in probe_urls(name):
            found = re.search(r"://localhost:(\d+)/", url)
            assert found, f"{name} healthcheck probe {url!r} is not a localhost URL"
            assert int(found.group(1)) == port, (
                f"{name} serves on {port} but its healthcheck probes {url!r}"
            )

    vision = services["llama-server-vision"]
    check = vision.get("healthcheck") or {}
    urls = probe_urls("llama-server-vision")
    assert urls, (
        "llama-server-vision needs its own healthcheck: it reuses the main "
        "llama.cpp image, whose shipped check probes 8080 while this engine serves 8084"
    )
    assert any(":8084/health" in url for url in urls)
    assert not any(":8080/" in url for url in urls), urls
    # The build args share Dockerfile.llama-server, whose upstream base image
    # ships a bare HEALTHCHECK CMD, so Docker defaults apply: 30s / 30s / 3.
    assert check["interval"] == "30s"
    assert check["timeout"] == "30s"
    assert check["retries"] == 3
    # In cpu/auto mode the CPU public section loads over CPU and /health
    # answers 503 until the model is up: a load takes minutes on this
    # hardware, so the start period must cover one.
    assert _compose_duration_seconds(check["start_period"]) >= 300

    # Main keeps the image's own 8080 check: do not override it with anything
    # else, and do confirm the check's port still matches what main serves.
    assert services["llama-server"].get("healthcheck") is None
    flags = (REPO / "llama-server-flags.py").read_text()
    assert re.search(r'"--port",\s*"8080"', flags), (
        "llama-server-flags.py no longer serves 8080; the copied image's "
        "HEALTHCHECK probes that default and must be revisited"
    )

    # Prism pins the leave-it decision: its image has no HEALTHCHECK directive
    # and compose must not silently start probing (or probe the wrong port).
    # If the base image ever gains one, its port must be updated here.
    assert "HEALTHCHECK" not in (REPO / "Dockerfile.llama-server-prism").read_text()
    assert services["llama-server-prism"].get("healthcheck") is None
    assert serve_port("llama-server-prism") == 8082


def test_vision_documentation_and_runtime_state_are_declared():
    gitignore = (REPO / ".gitignore").read_text()
    env_example = (REPO / ".env.example").read_text()
    assert ".alpaca-router-vision/*" in gitignore
    assert ".slots-cache-vision/" in gitignore
    assert "VISION_LLAMA_SERVER_URL=http://localhost:8084" in env_example
    assert "VISION_ROUTER_MODELS_DIR=.alpaca-router-vision" in env_example
    assert "VISION_GPU_MODE=auto" in env_example
    assert "VISION_CPU_BUSY_PERCENT=75" in env_example
    assert "VISION_CPU_BUSY_WINDOW_S=10" in env_example
    assert "VISION_THREADS=6" in env_example


@pytest.mark.asyncio
async def test_vision_slot_cache_has_its_own_dir_and_prune_sweeps_it(proxy_env, monkeypatch):
    stem = "eye--q4"
    (proxy_env["vision_router"] / f"{stem}.gguf").touch()
    write_profile(proxy_env["vision_router"], stem, "vision")
    proxy._profile_engine_cache.clear()
    monkeypatch.setattr(proxy, "SLOTS_CACHE_MIN_FREE_BYTES", 0)
    CacheClient.instances.clear()
    monkeypatch.setattr(proxy.httpx, "AsyncClient", CacheClient)

    await REAL_SAVE_SLOT_CACHE(stem, stem, 0)
    # llama-server writes the checkpoint into the engine's mounted cache dir.
    (proxy_env["vision_cache"] / f"conv_{stem}.bin").write_bytes(b"x" * 1024)

    assert CacheClient.instances
    call = CacheClient.instances[0].calls[0]
    assert call[1] == "http://vision.test:8084/slots/0"
    assert call[2] == {"action": "save"}
    assert (proxy_env["vision_cache"] / f"conv_{stem}.bin").exists()
    assert list(proxy_env["main_cache"].glob("conv_*.bin")) == []
    assert list(proxy_env["prism_cache"].glob("conv_*.bin")) == []

    for i in range(3):
        p = proxy_env["vision_cache"] / f"conv_old-{i}.bin"
        p.write_bytes(b"x" * 1024)
        os.utime(p, (time.time() - 30 + i, time.time() - 30 + i))
    monkeypatch.setattr(proxy, "SLOTS_CACHE_MAX_BYTES", 1500)
    monkeypatch.setattr(proxy, "SLOTS_CACHE_MAX_FILES", 15)

    proxy.prune_all_slot_caches()

    assert len(list(proxy_env["vision_cache"].glob("conv_*.bin"))) <= 1


def _patch_auto_decision(
    monkeypatch,
    *,
    residents=None,
    free_mib=8192,
    needed_mib=4000,
    cpu_busy=False,
):
    monkeypatch.setenv("VISION_GPU_MODE", "auto")
    monkeypatch.setattr(proxy, "_gpu_engine_residents", AsyncMock(return_value=list(residents or [])))
    monkeypatch.setattr(proxy, "_get_available_vram_mib", AsyncMock(return_value=free_mib))
    monkeypatch.setattr(proxy, "_vision_model_file_mib", lambda *args, **kwargs: needed_mib)
    monkeypatch.setattr(proxy, "cpu_is_busy", lambda now=None: cpu_busy)


@pytest.mark.asyncio
async def test_auto_vision_uses_gpu_when_the_card_is_free(proxy_env, monkeypatch):
    _patch_auto_decision(monkeypatch)

    variant, reason = await proxy._choose_vision_variant("eye--q4", proxy.ENGINE_VISION, {})

    assert (variant, reason) == ("gpu", "GPU free")


@pytest.mark.asyncio
async def test_auto_vision_stays_on_cpu_when_gpu_busy_and_cpu_calm(proxy_env, monkeypatch):
    _patch_auto_decision(
        monkeypatch,
        residents=[resident_entry("main--q4", proxy.ENGINE_MAIN)],
        cpu_busy=False,
    )

    variant, reason = await proxy._choose_vision_variant("eye--q4", proxy.ENGINE_VISION, {})

    assert variant == "cpu"
    assert "GPU busy" in reason
    assert "CPU busy" not in reason


@pytest.mark.asyncio
async def test_auto_vision_uses_gpu_when_gpu_busy_but_cpu_busy_too(proxy_env, monkeypatch):
    _patch_auto_decision(
        monkeypatch,
        residents=[resident_entry("main--q4", proxy.ENGINE_MAIN)],
        cpu_busy=True,
    )

    variant, reason = await proxy._choose_vision_variant("eye--q4", proxy.ENGINE_VISION, {})

    assert variant == "gpu"
    assert "CPU busy" in reason


@pytest.mark.asyncio
async def test_auto_vision_never_displaces_gpu_work_in_flight(proxy_env, monkeypatch):
    _patch_auto_decision(
        monkeypatch,
        residents=[resident_entry("main--q4", proxy.ENGINE_MAIN)],
        cpu_busy=True,
    )
    proxy.active_requests["main--q4"] = 1

    variant, reason = await proxy._choose_vision_variant("eye--q4", proxy.ENGINE_VISION, {})

    assert variant == "cpu"
    assert "GPU busy" in reason


@pytest.mark.asyncio
async def test_auto_vision_checks_the_existing_vram_margin(proxy_env, monkeypatch):
    # 8000 MiB * 90% = 7200 MiB budget; 7000 MiB model + 256 MiB overhead does not fit.
    _patch_auto_decision(monkeypatch, free_mib=8000, needed_mib=7000)

    variant, reason = await proxy._choose_vision_variant("eye--q4", proxy.ENGINE_VISION, {})

    assert variant == "cpu"
    assert reason.startswith("VRAM short")
    assert "7256" not in reason  # the margin, not just raw MiB, decided it


def test_cpu_busy_helper_ignores_old_samples(proxy_env):
    proxy._cpu_samples.clear()
    assert proxy.cpu_is_busy() is False

    proxy._cpu_samples.append((time.time() - 60, 99.0))
    assert proxy.cpu_is_busy() is False

    proxy._cpu_samples.append((time.time(), 99.0))
    assert proxy.cpu_is_busy() is True


def test_vision_vram_estimate_includes_the_projector(proxy_env, monkeypatch):
    model = proxy_env["vision_router"] / "eye--q4.gguf"
    write_gguf(model)
    companions = proxy_env["vision_router"] / "companions"
    companions.mkdir(parents=True, exist_ok=True)
    projector = companions / "mmproj-F16.gguf"
    projector.write_bytes(b"x" * 1024)
    def ini_setting(_model, key, _default="", engine=None):
        return str(projector) if key == "mmproj" else str(model)

    monkeypatch.setattr(proxy, "_read_ini_model_setting", ini_setting)

    expected = proxy.gguf_file_size_mib(str(model)) + proxy.gguf_file_size_mib(str(projector))
    assert proxy._vision_model_file_mib("eye--q4", proxy.ENGINE_VISION) == pytest.approx(expected)


def test_vision_vram_estimate_ignores_unrelated_companions(proxy_env, monkeypatch):
    model = proxy_env["vision_router"] / "eye--q4.gguf"
    write_gguf(model)
    companions = proxy_env["vision_router"] / "companions"
    companions.mkdir(parents=True, exist_ok=True)
    projector = companions / "mmproj-eye.gguf"
    projector.write_bytes(b"x" * 1024)
    (companions / "mmproj-other-model.gguf").write_bytes(b"y" * 4096)

    def ini_setting(_model, key, _default="", engine=None):
        if key == "model":
            return str(model)
        if key == "mmproj":
            return str(projector)
        return ""

    monkeypatch.setattr(proxy, "_read_ini_model_setting", ini_setting)
    expected = proxy.gguf_file_size_mib(str(model)) + proxy.gguf_file_size_mib(str(projector))
    assert proxy._vision_model_file_mib("eye--q4", proxy.ENGINE_VISION) == pytest.approx(expected)


def test_vision_gpu_variant_uses_the_hidden_ini_section(proxy_env):
    config = configparser.ConfigParser()
    config.read_string(
        "[eye--q4]\nmodel = eye--q4.gguf\nn-gpu-layers = 0\n"
        "\n[eye--q4@gpu]\nmodel = eye--q4.gguf\nn-gpu-layers = 99\n"
    )

    assert proxy.vision_variant_section(config, "eye--q4", proxy.ENGINE_VISION, "cpu") == "eye--q4"
    assert proxy.vision_variant_section(config, "eye--q4", proxy.ENGINE_VISION, "gpu") == "eye--q4@gpu"


@pytest.mark.asyncio
async def test_recorded_unload_forgets_the_vision_gpu_variant(proxy_env, monkeypatch):
    monkeypatch.setattr(proxy, "load_loaded_models_state", AsyncMock(return_value=[]))
    monkeypatch.setattr(proxy, "save_loaded_models_state", AsyncMock())
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    await proxy.record_model_unloaded_by_backend_id("eye--q4")

    assert proxy._vision_gpu_residents == set()
    assert proxy._vision_gpu_sections == {}


@pytest.mark.asyncio
async def test_auto_vision_load_logs_one_variant_line(proxy_env, monkeypatch, caplog):
    monkeypatch.setenv("VISION_GPU_MODE", "auto")
    monkeypatch.setattr(proxy, "_choose_vision_variant", AsyncMock(return_value=("gpu", "GPU free")))
    monkeypatch.setattr(proxy, "_other_engine_loaded_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", AsyncMock(return_value=100))
    monkeypatch.setattr(proxy, "post_router_model_action", AsyncMock())
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock())
    monkeypatch.setattr(proxy, "_is_healthy_for_engine", AsyncMock(side_effect=StopHere()))
    caplog.set_level(logging.INFO, logger=proxy.logger.name)

    with pytest.raises(StopHere):
        await proxy._ensure_model_impl("eye:q4", resolved=_resolved(proxy.ENGINE_VISION, "eye--q4"))

    lines = [record.message for record in caplog.records if record.message.startswith("Vision load ")]
    assert lines == ["Vision load eye--q4: gpu (GPU free)"]
    assert proxy.vision_variant_for("eye--q4") == "gpu"


@pytest.mark.asyncio
async def test_gpu_mode_vision_is_a_full_gpu_peer(proxy_env, monkeypatch):
    monkeypatch.setenv("VISION_GPU_MODE", "gpu")
    unload = AsyncMock()
    vram = AsyncMock(return_value=100)
    monkeypatch.setattr(proxy, "MAX_LOADED_MODELS", 1)
    monkeypatch.setattr(
        proxy,
        "_other_engine_loaded_models",
        AsyncMock(return_value=[resident_entry("prism--q4", proxy.ENGINE_PRISM)]),
    )
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", vram)
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock())
    monkeypatch.setattr(proxy, "_is_healthy_for_engine", AsyncMock(side_effect=StopHere()))

    with pytest.raises(StopHere):
        await proxy._ensure_model_impl("eye:q4", resolved=_resolved(proxy.ENGINE_VISION, "eye--q4"))

    assert unload.await_count == 1
    assert unload.await_args.args == ("unload", "prism--q4")
    assert unload.await_args.kwargs == {"engine": proxy.ENGINE_PRISM}
    assert vram.await_count == 1


def test_learned_settings_on_hidden_variant_leave_the_public_profile_alone(proxy_env):
    ini = proxy_env["vision_router"] / "models.ini"
    ini.write_text(
        "[eye--q4]\nmodel = eye--q4.gguf\nn-gpu-layers = 0\n"
        "\n[eye--q4@gpu]\nmodel = eye--q4.gguf\nn-gpu-layers = 99\n"
    )
    profile = proxy_env["vision_router"] / "eye--q4.profile.json"
    original = {"engine": proxy.ENGINE_VISION, "n-gpu-layers": 0}
    profile.write_text(json.dumps(original))
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    proxy._write_ini_model_setting(
        "eye--q4",
        "n-gpu-layers",
        9,
        engine=proxy.ENGINE_VISION,
        section_suffix=proxy.vision_variant_suffix("eye--q4"),
    )

    text = ini.read_text()
    public_section = text.split("[eye--q4]\n", 1)[1].split("\n[", 1)[0]
    gpu_section = text.split("[eye--q4@gpu]\n", 1)[1]
    assert "n-gpu-layers = 0" in public_section
    assert "n-gpu-layers = 9" in gpu_section
    assert json.loads(profile.read_text()) == original


@pytest.mark.asyncio
async def test_vision_vram_estimate_refuses_ambiguous_same_named_companions(proxy_env, monkeypatch):
    """Two models share `mmproj-F16.gguf`; only the section's own file counts."""
    model = proxy_env["vision_router"] / "eye--q4.gguf"
    with model.open("wb") as handle:
        handle.truncate(64 * 1024 * 1024)
    vision_companions = proxy_env["vision_router"] / "companions"
    main_companions = proxy_env["main_router"] / "companions"
    vision_companions.mkdir(parents=True, exist_ok=True)
    main_companions.mkdir(parents=True, exist_ok=True)
    projector = vision_companions / "mmproj-F16.gguf"
    projector.write_bytes(b"p" * 1024)
    (main_companions / "mmproj-F16.gguf").write_bytes(b"x" * 4096)

    section_projector = ""

    def _setting(_section, key, default="", engine=None):
        if key == "model":
            return str(model)
        if key == "mmproj":
            return section_projector
        return default

    monkeypatch.setattr(proxy, "_read_ini_model_setting", _setting)
    # Two same-named companions are ambiguous: never guess one of them.
    assert proxy._vision_model_file_mib("eye--q4", "vision") == pytest.approx(64.0)

    section_projector = str(projector)
    expected = proxy.gguf_file_size_mib(str(model)) + proxy.gguf_file_size_mib(str(projector))
    assert proxy._vision_model_file_mib("eye--q4", "vision") == pytest.approx(expected)


@pytest.mark.asyncio
async def test_public_name_recorded_unload_forgets_the_vision_gpu_variant(proxy_env, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(proxy, "load_loaded_models_state", AsyncMock(return_value={}))
    monkeypatch.setattr(proxy, "save_loaded_models_state", AsyncMock())
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    await proxy.record_model_unloaded("eye:q4")
    assert not proxy._vision_gpu_residents
    assert not proxy._vision_gpu_sections


@pytest.mark.asyncio
async def test_expiry_unload_forgets_the_vision_gpu_variant(proxy_env, monkeypatch):
    from unittest.mock import AsyncMock

    unload = AsyncMock()
    monkeypatch.setattr(proxy, "resolve_router_model", AsyncMock(return_value=_resolved("vision", "eye--q4")))
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "load_loaded_models_state", AsyncMock(return_value={}))
    monkeypatch.setattr(proxy, "save_loaded_models_state", AsyncMock())
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    await proxy.unload_model_later("eye:q4", 0)
    unload.assert_awaited_once()
    assert not proxy._vision_gpu_residents
    assert not proxy._vision_gpu_sections


@pytest.mark.asyncio
async def test_router_poller_sees_vision_variant_gone(proxy_env, monkeypatch):
    monkeypatch.setattr(proxy, "router_model_state", AsyncMock(return_value="unloaded"))
    monkeypatch.setattr(proxy, "ensure_model", AsyncMock(side_effect=StopHere()))
    monkeypatch.setattr(proxy, "_other_model_work", lambda *args, **kwargs: None)
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    # With no reloads the poller gives up immediately, but it must first
    # forget the variant it saw vanish.
    result = await proxy.wait_for_slot(
        "eye--q4", model_name="eye:q4", timeout=5.0, reloads=0, reconcile_interval=0.01
    )
    assert result is False
    assert not proxy._vision_gpu_residents
    assert not proxy._vision_gpu_sections


@pytest.mark.asyncio
async def test_cross_engine_unload_forgets_the_vision_gpu_variant(proxy_env, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("VISION_GPU_MODE", "gpu")
    monkeypatch.setattr(proxy, "MAX_LOADED_MODELS", 1)
    monkeypatch.setattr(
        proxy,
        "_other_engine_loaded_models",
        AsyncMock(return_value=[resident_entry("eye--q4", "vision")]),
    )
    monkeypatch.setattr(proxy, "load_loaded_models_state", AsyncMock(return_value={}))
    monkeypatch.setattr(proxy, "save_loaded_models_state", AsyncMock())
    monkeypatch.setattr(proxy, "post_router_model_action", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock())
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", AsyncMock(return_value=100))
    monkeypatch.setattr(proxy, "_is_healthy_for_engine", AsyncMock(side_effect=StopHere()))
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    with pytest.raises(StopHere):
        await proxy._ensure_model_impl("main:q4", resolved=_resolved("main", "main--q4"))
    assert not proxy._vision_gpu_residents
    assert not proxy._vision_gpu_sections


@pytest.mark.asyncio
async def test_crash_recovery_unload_forgets_the_vision_gpu_variant(proxy_env, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("VISION_GPU_MODE", "gpu")
    unload = AsyncMock()
    monkeypatch.setattr(proxy, "_verify_started_load", AsyncMock(return_value=(True, False)))
    # Force the load path (a healthy already-loaded model skips verification).
    monkeypatch.setattr(proxy, "router_entry_status", lambda *a, **k: "unloaded")
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "_other_engine_loaded_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock())
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", AsyncMock(return_value=100))

    class StopRecovery(BaseException):
        pass

    def _stop_after_unload(*args, **kwargs):
        raise StopRecovery()

    # BaseException escapes the recovery `except Exception` so the test stops
    # right after the crash unload, without writing failed-config files.
    monkeypatch.setattr(proxy, "is_model_moe", _stop_after_unload)
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    with pytest.raises(StopRecovery):
        await proxy._ensure_model_impl("eye:q4", resolved=_resolved("vision", "eye--q4"))
    unload.assert_awaited_with("unload", "eye--q4")
    assert not proxy._vision_gpu_residents
    assert not proxy._vision_gpu_sections


@pytest.mark.asyncio
async def test_home_model_return_forgets_the_vision_gpu_variant(proxy_env, monkeypatch):
    from unittest.mock import AsyncMock

    ensure = AsyncMock()
    monkeypatch.setattr(proxy, "HOME_MODEL", "home:q4")
    monkeypatch.setattr(proxy, "_last_inference_at", 0)
    monkeypatch.setattr(proxy, "_last_inference_was_benchmark", False)
    monkeypatch.setattr(proxy, "note_inference_activity", lambda *a, **k: None)
    monkeypatch.setattr(
        proxy,
        "resolve_router_model",
        AsyncMock(return_value={"backend_model": "home--q4", "engine": "main"}),
    )
    monkeypatch.setattr(proxy, "_router_resident_ids", AsyncMock(return_value=["main--q4"]))
    monkeypatch.setattr(proxy, "ensure_model", ensure)
    proxy._vision_gpu_residents.add("eye--q4")
    proxy._vision_gpu_sections["eye--q4"] = proxy.GPU_VARIANT_SUFFIX

    result = await proxy.home_model_return_once(now=time.time() + 999)
    assert result == "returned"
    ensure.assert_awaited_once_with("home:q4")
    assert not proxy._vision_gpu_residents
    assert not proxy._vision_gpu_sections
