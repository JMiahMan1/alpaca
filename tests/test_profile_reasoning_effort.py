"""A model profile can set a default reasoning effort for proxy requests.

``reasoning-effort`` is a harness-only profile key: the proxy reads it from the
model's own engine directory and sends it as
``chat_template_kwargs.reasoning_effort`` when the caller supplied none. The
puller and the profile editor must keep it out of models.ini, because
llama-server's preset parser rejects unknown keys and crash-loops.
"""

import configparser
import importlib.util
import json
import os
import pathlib
import tempfile
from unittest.mock import AsyncMock

import pytest

with tempfile.TemporaryDirectory() as _tmp:
    os.environ.setdefault("GRAMMAR_REGISTRY_DIR", os.path.join(_tmp, "grammars"))
    os.environ.setdefault("SCHEMA_REGISTRY_DIR", os.path.join(_tmp, "schemas"))

_PROXY_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-proxy.py"
_PROXY_SPEC = importlib.util.spec_from_file_location("alpaca_proxy_profile_effort", _PROXY_PATH)
alpaca_proxy = importlib.util.module_from_spec(_PROXY_SPEC)
_PROXY_SPEC.loader.exec_module(alpaca_proxy)

_PULLER_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-puller.py"
_PULLER_SPEC = importlib.util.spec_from_file_location("alpaca_puller_profile_effort", _PULLER_PATH)
alpaca_puller = importlib.util.module_from_spec(_PULLER_SPEC)
_PULLER_SPEC.loader.exec_module(alpaca_puller)


@pytest.fixture
def routers(tmp_path, monkeypatch):
    """Isolate both engines' router dirs; no profile can leak across them."""
    main = tmp_path / "main-router"
    prism = tmp_path / "prism-router"
    main.mkdir()
    prism.mkdir()
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(main))
    monkeypatch.setattr(alpaca_proxy, "PRISM_ROUTER_MODELS_DIR", str(prism))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    return main, prism


def write_profile(router_dir, alias, data):
    (router_dir / f"{alias}.profile.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("default", ["medium", 0.7])
def test_profile_effort_is_forwarded_when_caller_sends_none(routers, default):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-effort": default})

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest"})

    # An effort alone must not turn thinking off: no enable_thinking=False.
    assert payload["thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == default
    assert "enable_thinking" not in payload["chat_template_kwargs"]


def test_caller_effort_wins_over_profile_default(routers):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-effort": "medium"})

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest", "reasoning_effort": "low"}
    )
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "low"

    # Nested (Ollama-shaped) caller effort wins too.
    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest", "options": {"reasoning_effort": "minimal"}}
    )
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "minimal"


def test_model_without_profile_key_is_unchanged(routers):
    main, _ = routers
    write_profile(main, "demo", {"ctx-size": "8192"})

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest"})
    assert "chat_template_kwargs" not in payload

    # The pre-existing think=False behaviour is intact without a default.
    payload = {"model": "demo--latest", "n_predict": 120}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest", "think": False})
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in payload["chat_template_kwargs"]

    # The OpenAI passthrough path (apply_thinking_to_body) stays untouched too.
    body = {"model": "demo:latest"}
    alpaca_proxy.apply_thinking_to_body(body, "openai/client")
    assert "chat_template_kwargs" not in body


def test_profile_default_is_read_from_the_models_own_engine(routers):
    main, prism = routers
    # Same alias in both routers: the engine marker decides which default wins.
    write_profile(main, "demo", {"reasoning-effort": "low"})
    write_profile(prism, "demo", {"engine": "prism", "reasoning-effort": "high"})

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest"})
    assert alpaca_proxy.engine_for_model("demo:latest") == "prism"
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "high"


def test_thinking_off_effort_profile_keeps_thinking(routers):
    main, _ = routers
    write_profile(main, "demo--latest", {"thinking-off-effort": 0.2})

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest", "think": False}
    )
    assert payload["thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == 0.2
    assert "enable_thinking" not in payload["chat_template_kwargs"]


def test_thinking_off_effort_profile_reasoning_effort_and_caller_win(routers):
    main, _ = routers
    # The profile's reasoning-effort default replaces the thinking-off-effort
    # fallback, and an explicit caller effort wins over both.
    write_profile(
        main,
        "demo--latest",
        {"thinking-off-effort": 0.2, "reasoning-effort": 0.7},
    )

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest", "think": False}
    )
    assert payload["thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == 0.7

    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload,
        {"model": "demo:latest", "think": False, "reasoning_effort": "medium"},
    )
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "medium"


def test_puller_never_writes_reasoning_effort_to_models_ini(tmp_path, monkeypatch):
    assert alpaca_puller._is_harness_only_profile_key("reasoning-effort")

    models = tmp_path / "models"
    router = tmp_path / "main-router"
    prism = tmp_path / "prism-router"
    for directory in (models, router, prism):
        directory.mkdir()
    monkeypatch.setattr(alpaca_puller, "MODELS_DIR", str(models))
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    monkeypatch.setattr(alpaca_puller, "PRISM_ROUTER_MODELS_DIR", str(prism))
    monkeypatch.setattr(alpaca_puller, "_ENGINE", alpaca_puller.ENGINE_MAIN)

    blob = models / "blobs" / "sha256-solo"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"GGUF" + b"\x00" * 64)
    config = models / "blobs" / "sha256-cfg"
    config.write_text("{}", encoding="utf-8")
    manifest = models / "manifests" / "registry.ollama.ai" / "library" / "demo" / "latest"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "config": {
                    "mediaType": "application/vnd.ollama.image.config",
                    "digest": "sha256:cfg",
                    "size": config.stat().st_size,
                },
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:solo",
                        "size": blob.stat().st_size,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    write_profile(router, "demo--latest", {"ctx-size": "8192", "reasoning-effort": "medium"})

    assert alpaca_puller.main(["reindex"]) == 0
    ini = (router / "models.ini").read_text(encoding="utf-8")
    assert "ctx-size = 8192" in ini
    assert "reasoning-effort" not in ini


def test_profile_editor_never_writes_reasoning_effort_to_models_ini(tmp_path, monkeypatch):
    from web.app import app

    ini = tmp_path / "models.ini"
    ini.write_text("[demo--latest]\nreasoning-effort = high\n", encoding="utf-8")
    monkeypatch.setattr("web.app.get_models_ini_path", lambda: ini)

    app.config["TESTING"] = True
    with app.test_client() as client:
        res = client.post(
            "/api/profiles/save",
            json={
                "section": "demo--latest",
                "settings": {"ctx-size": 8192, "reasoning-effort": "medium"},
            },
        )
    assert res.status_code == 200

    config = configparser.ConfigParser(delimiters=("=",))
    config.read(str(ini))
    assert config["demo--latest"]["ctx-size"] == "8192"
    # The key is harness-only: a previously written stale value is swept too.
    assert "reasoning-effort" not in config["demo--latest"]

    overlay = json.loads((tmp_path / "demo--latest.profile.json").read_text(encoding="utf-8"))
    assert overlay["reasoning-effort"] == "medium"


@pytest.mark.asyncio
async def test_sharedllm_benchmark_leaves_effort_to_the_profile(monkeypatch, tmp_path):
    """The benchmark posts no effort; the proxy must apply the profile default."""
    import web.shared_llm_benchmark as shared

    captured = {}

    class FakeResp:
        status_code = 200

        async def aread(self):
            return b""

        async def aiter_lines(self):
            yield json.dumps({"message": {"content": "ok"}, "done": True, "eval_count": 1})

    class FakeStream:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def __aenter__(self):
            return FakeResp()

        async def __aexit__(self, *args):
            return None

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def stream(self, method, url, **kwargs):
            captured["url"] = url
            return FakeStream(**kwargs)

    monkeypatch.setattr(shared.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(
        shared.context_awareness, "resolve_context_window", AsyncMock(return_value=8192)
    )
    monkeypatch.setattr(
        shared.context_awareness, "estimate_prompt_tokens", lambda messages, **kwargs: 8
    )
    monkeypatch.setattr(shared, "_model_temperature", lambda model: 0.7)

    bench = shared.SharedLLMModelBenchmark()
    result = await bench.query_model("demo:latest", True, "hello", max_tokens=32)

    assert result["success"] is True, result.get("error")
    assert captured["url"].endswith("/api/chat")
    payload = captured["json"]
    assert "reasoning_effort" not in payload
    assert "reasoning-effort" not in payload
    assert "chat_template_kwargs" not in payload
