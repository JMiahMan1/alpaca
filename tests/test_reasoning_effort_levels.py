"""A model profile can name the reasoning efforts its chat template accepts.

``reasoning-effort-levels`` is a harness-only profile key: when a model declares
it, the proxy maps numeric efforts (0..0.99) onto those named levels before
putting one in ``chat_template_kwargs.reasoning_effort``. Models without the key
keep numeric efforts exactly as before. Neither key may reach models.ini, whose
preset parser rejects unknown keys and crash-loops llama-server.
"""

import configparser
import importlib.util
import json
import logging
import os
import pathlib
import struct
import tempfile

import httpx
import jinja2
import pytest

with tempfile.TemporaryDirectory() as _tmp:
    os.environ.setdefault("GRAMMAR_REGISTRY_DIR", os.path.join(_tmp, "grammars"))
    os.environ.setdefault("SCHEMA_REGISTRY_DIR", os.path.join(_tmp, "schemas"))

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PROXY_SPEC = importlib.util.spec_from_file_location(
    "alpaca_proxy_effort_levels", _ROOT / "alpaca-proxy.py"
)
alpaca_proxy = importlib.util.module_from_spec(_PROXY_SPEC)
_PROXY_SPEC.loader.exec_module(alpaca_proxy)

_PULLER_SPEC = importlib.util.spec_from_file_location(
    "alpaca_puller_effort_levels", _ROOT / "alpaca-puller.py"
)
alpaca_puller = importlib.util.module_from_spec(_PULLER_SPEC)
_PULLER_SPEC.loader.exec_module(alpaca_puller)

LEVELS = ["low", "medium", "xhigh"]


@pytest.fixture
def router(tmp_path, monkeypatch):
    main = tmp_path / "main-router"
    main.mkdir()
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(main))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    alpaca_proxy._template_reasoning_cache.clear()
    alpaca_proxy._profile_value_cache.clear()
    alpaca_proxy._UNSUPPORTED_EFFORT_WARNED.clear()
    return main


def write_profile(router_dir, alias, data):
    (router_dir / f"{alias}.profile.json").write_text(json.dumps(data), encoding="utf-8")


def forwarded_effort(body, model="demo:latest", backend="demo--latest"):
    payload = {"model": backend}
    alpaca_proxy.apply_ollama_options(payload, body.get("options"))
    alpaca_proxy.apply_thinking_override(payload, {"model": model, **body})
    return payload.get("chat_template_kwargs", {}).get("reasoning_effort")


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        (0.2, "low"),
        (0.5, "medium"),
        (0.7, "xhigh"),
        (0.9, "xhigh"),
        ("0.5", "medium"),  # numeric strings count as numbers
        (0, "low"),  # clamp from below
        (-1, "low"),
        (1, "xhigh"),  # and from above (int(n * len) is already capped)
    ],
)
def test_numeric_effort_maps_to_named_levels(router, effort, expected):
    write_profile(router, "demo", {"reasoning-effort-levels": LEVELS})
    assert forwarded_effort({"reasoning_effort": effort}) == expected


@pytest.mark.parametrize("effort", ["low", "medium", "xhigh"])
def test_named_level_passes_through(router, effort):
    write_profile(router, "demo", {"reasoning-effort-levels": LEVELS})
    assert forwarded_effort({"reasoning_effort": effort}) == effort


def test_effort_in_options_and_nested_kwargs_is_mapped(router):
    write_profile(router, "demo", {"reasoning-effort-levels": LEVELS})
    assert forwarded_effort({"options": {"reasoning_effort": 0.5}}) == "medium"
    assert (
        forwarded_effort({"options": {"chat_template_kwargs": {"reasoning_effort": 0.9}}})
        == "xhigh"
    )


def test_invalid_string_is_dropped_and_logged_once(router, caplog):
    write_profile(router, "demo", {"reasoning-effort-levels": LEVELS})
    alpaca_proxy._UNSUPPORTED_EFFORT_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="alpaca-proxy"):
        assert forwarded_effort({"reasoning_effort": "turbo"}) is None
        assert forwarded_effort({"reasoning_effort": "turbo"}) is None
    warnings = [r.message for r in caplog.records if "Unsupported reasoning effort" in r.message]
    assert len(warnings) == 1
    assert "turbo" in warnings[0]


def test_invalid_string_falls_back_to_profile_default(router):
    write_profile(
        router,
        "demo",
        {"reasoning-effort-levels": LEVELS, "reasoning-effort": "medium"},
    )
    assert forwarded_effort({"reasoning_effort": "turbo"}) == "medium"


def test_numeric_profile_default_is_mapped(router):
    write_profile(
        router,
        "demo",
        {"reasoning-effort-levels": LEVELS, "reasoning-effort": 0.5},
    )
    assert forwarded_effort({}) == "medium"

    # Thinking disabled must not sneak an invalid "none" effort to this model.
    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest", "think": False})
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "medium"


def test_model_without_levels_key_keeps_numeric_efforts(router):
    write_profile(router, "demo", {"ctx-size": "8192"})
    assert forwarded_effort({"reasoning_effort": 0.9}) == 0.9
    assert forwarded_effort({"options": {"reasoning_effort": 0.2}}) == 0.2
    assert forwarded_effort({"reasoning_effort": "turbo"}) == "turbo"

    # The raw passthrough path is unchanged too.
    body = {"model": "demo:latest", "reasoning_effort": 0.9}
    alpaca_proxy.apply_thinking_to_body(body, "openai/client")
    assert body["chat_template_kwargs"]["reasoning_effort"] == 0.9


def test_inkling_named_model_without_profile_keys_has_no_special_case(router):
    # Model names have no special meaning; only profile keys change behaviour.
    model = "inkling-2-mini:iq3core-q4outer"
    backend = "inkling-2-mini--iq3core-q4outer"
    payload = {"model": backend}
    alpaca_proxy.apply_thinking_override(payload, {"model": model, "think": False})
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in payload["chat_template_kwargs"]

    assert forwarded_effort(
        {"think": False, "reasoning_effort": 0.7}, model=model, backend=backend
    ) == 0.7


def test_thinking_off_effort_maps_through_reasoning_effort_levels(router):
    write_profile(
        router,
        "demo",
        {"thinking-off-effort": 0.5, "reasoning-effort-levels": LEVELS},
    )
    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest", "think": False})
    assert payload["thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "medium"
    assert "enable_thinking" not in payload["chat_template_kwargs"]

    # An explicit caller effort still wins, and is mapped through the levels.
    payload = {"model": "demo--latest"}
    alpaca_proxy.apply_thinking_override(
        payload, {"model": "demo:latest", "think": False, "reasoning_effort": 0.9}
    )
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "xhigh"


def test_puller_reindex_never_writes_levels_to_models_ini(tmp_path, monkeypatch):
    assert alpaca_puller._is_harness_only_profile_key("reasoning-effort-levels")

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
    write_profile(
        router,
        "demo--latest",
        {"ctx-size": "8192", "reasoning-effort-levels": LEVELS},
    )

    assert alpaca_puller.main(["reindex"]) == 0
    ini = (router / "models.ini").read_text(encoding="utf-8")
    assert "ctx-size = 8192" in ini
    assert "reasoning-effort-levels" not in ini


def test_profile_editor_never_writes_levels_to_models_ini(tmp_path, monkeypatch):
    from web.app import LLAMA_PRESET_KEYS, app, split_preset_settings

    assert "reasoning-effort-levels" not in LLAMA_PRESET_KEYS
    preset, harness = split_preset_settings({"ctx-size": 8192, "reasoning-effort-levels": LEVELS})
    assert preset == {"ctx-size": 8192}
    assert harness == {"reasoning-effort-levels": LEVELS}

    ini = tmp_path / "models.ini"
    ini.write_text(
        "[demo--latest]\nreasoning-effort-levels = low\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("web.app.get_models_ini_path", lambda: ini)

    app.config["TESTING"] = True
    with app.test_client() as client:
        res = client.post(
            "/api/profiles/save",
            json={
                "section": "demo--latest",
                "settings": {"ctx-size": 8192, "reasoning-effort-levels": LEVELS},
            },
        )
    assert res.status_code == 200

    config = configparser.ConfigParser(delimiters=("=",))
    config.read(str(ini))
    assert config["demo--latest"]["ctx-size"] == "8192"
    assert "reasoning-effort-levels" not in config["demo--latest"]

    overlay = json.loads((tmp_path / "demo--latest.profile.json").read_text(encoding="utf-8"))
    assert overlay["reasoning-effort-levels"] == LEVELS


# ---------------------------------------------------------------------------
# Strict chat templates (Qwen4, Bonsai, Inkling), off-level handling,
# GGUF template auto-detection, and non-retryable Jinja 500 protection
# ---------------------------------------------------------------------------

# Exact validation logic from Qwen4-35B-A3B's GGUF chat template.
QWEN4_JINJA_TEMPLATE = """\
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- 'effort=' ~ effort -}}
"""

# Exact validation logic from Ternary Bonsai 2.5's GGUF chat template.
BONSAI_JINJA_TEMPLATE = """\
{%- if enable_thinking is undefined or enable_thinking is true -%}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') -%}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') -}}
    {%- endif -%}
    {{- 'effort=' ~ resolved_reasoning_effort -}}
{%- else -%}
    {{- 'effort=disabled' -}}
{%- endif -%}
"""

# Exact validation logic from Inkling 2 Mini's GGUF chat template.
INKLING_JINJA_TEMPLATE = """\
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- if eff is string -%}
    {%- set key = eff | trim -%}
    {%- if key not in effort_map -%}
        {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}
    {%- endif -%}
    {%- set num = effort_map[key] -%}
{%- else -%}
    {%- set num = eff | float -%}
    {%- if num < 0.0 or num > 0.99 -%}
        {{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}
    {%- endif -%}
{%- endif -%}
{{- 'effort=' ~ num -}}
"""


class _JinjaTemplateError(RuntimeError):
    pass


def _render_template(source: str, kwargs: dict | None) -> str:
    env = jinja2.Environment()

    def _raise_exception(msg):
        raise _JinjaTemplateError(str(msg))

    env.globals["raise_exception"] = _raise_exception
    tmpl = env.from_string(source)
    return tmpl.render(**(kwargs or {}))


def _write_minimal_gguf(path: pathlib.Path, chat_template: str) -> None:
    """Write a minimal valid GGUF v3 header containing only tokenizer.chat_template."""
    key = b"tokenizer.chat_template"
    val = chat_template.encode("utf-8")
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", 0)  # tensor_count
    buf += struct.pack("<Q", 1)  # metadata_kv_count
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    buf += struct.pack("<Q", len(val)) + val
    path.write_bytes(bytes(buf))


def _setup_split_qwen4_router(router_dir: pathlib.Path) -> tuple[str, str]:
    """Create a split-GGUF Qwen4 section in models.ini with NO reasoning profile keys."""
    model = "Qwen4-35B-A3B-UD-Q4_K_XL"
    backend = "Qwen4-35B-A3B-UD-Q4_K_XL--latest"
    gguf_name = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    _write_minimal_gguf(router_dir / gguf_name, QWEN4_JINJA_TEMPLATE)
    (router_dir / "models.ini").write_text(
        f"[{backend}]\nmodel = /router-models/{gguf_name}\nctx-size = 65536\n",
        encoding="utf-8",
    )
    write_profile(router_dir, backend, {"ctx-size": "65536", "parallel": "1"})
    return model, backend


def test_qwen4_template_autodetected_from_split_gguf_for_beloved_and_sharedllm(router):
    model, backend = _setup_split_qwen4_router(router)

    # 1. Beloved Bible Study / Bible / Reports / Geo: think=False, no reasoning_effort.
    beloved_body = {
        "model": model,
        "messages": [{"role": "user", "content": "Write today's study."}],
        "stream": False,
        "options": {"temperature": 0.35, "num_predict": 1800, "think": False, "enable_thinking": False},
        "think": False,
        "enable_thinking": False,
    }
    payload = alpaca_proxy.build_chat_payload(beloved_body, backend)
    assert payload["thinking"] is False
    assert payload["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off"}
    assert _render_template(QWEN4_JINJA_TEMPLATE, payload["chat_template_kwargs"]) == "effort=off"

    # 2. SharedLLM chat/voice/workspace with thinking off AND a numeric effort:
    #    must never send enable_thinking=false paired with an active effort (which raises).
    for numeric in (0.2, 0.5, 0.7, 0.9):
        chat_body = {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "think": False,
            "enable_thinking": False,
            "chat_template_kwargs": {"reasoning_effort": numeric},
        }
        payload = alpaca_proxy.build_chat_payload(chat_body, backend)
        assert payload["thinking"] is False
        assert payload["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off"}
        assert _render_template(QWEN4_JINJA_TEMPLATE, payload["chat_template_kwargs"]) == "effort=off"

    # 3. SharedLLM Raven/Workspace with thinking ON and numeric efforts:
    #    maps across active levels (low, high, xhigh) and never turns 0.2 into "off".
    expected_map = {0.2: "low", 0.5: "high", 0.7: "xhigh", 0.9: "xhigh"}
    for numeric, expected in expected_map.items():
        think_body = {
            "model": model,
            "messages": [{"role": "user", "content": "debug this"}],
            "stream": False,
            "think": True,
            "enable_thinking": True,
            "chat_template_kwargs": {"reasoning_effort": numeric},
        }
        payload = alpaca_proxy.build_chat_payload(think_body, backend)
        assert payload["thinking"] is True
        assert payload["chat_template_kwargs"]["reasoning_effort"] == expected
        assert _render_template(QWEN4_JINJA_TEMPLATE, payload["chat_template_kwargs"]) == f"effort={expected}"


def test_qwen4_openai_passthrough_sanitizes_none_medium_and_conflicts(router):
    model, _backend = _setup_split_qwen4_router(router)

    # External client sends reasoning_effort="none": maps to Qwen4's "off".
    body_none = {"model": model, "reasoning_effort": "none", "messages": []}
    alpaca_proxy.apply_thinking_to_body(body_none, "openai/client")
    assert body_none["chat_template_kwargs"]["reasoning_effort"] == "off"
    assert body_none["reasoning_effort"] == "off"
    assert _render_template(QWEN4_JINJA_TEMPLATE, body_none["chat_template_kwargs"]) == "effort=off"

    # External client sends unsupported "medium" in chat_template_kwargs with no think flag:
    # must still be stripped instead of short-circuiting and hitting llama-server.
    body_medium = {"model": model, "chat_template_kwargs": {"reasoning_effort": "medium"}, "messages": []}
    alpaca_proxy.apply_thinking_to_body(body_medium, "openai/client")
    assert "reasoning_effort" not in body_medium["chat_template_kwargs"]
    assert _render_template(QWEN4_JINJA_TEMPLATE, body_medium["chat_template_kwargs"]) == "effort=high"

    # External client sends top-level unsupported "medium": stripped cleanly.
    body_top = {"model": model, "reasoning_effort": "medium", "messages": []}
    alpaca_proxy.apply_thinking_to_body(body_top, "openai/client")
    assert "reasoning_effort" not in body_top
    assert _render_template(QWEN4_JINJA_TEMPLATE, body_top.get("chat_template_kwargs")) == "effort=high"

    # Conflicting enable_thinking=True + reasoning_effort="off": drops "off" instead of crashing.
    body_conflict = {
        "model": model,
        "think": True,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "off"},
        "messages": [],
    }
    alpaca_proxy.apply_thinking_to_body(body_conflict, "openai/client")
    assert _render_template(QWEN4_JINJA_TEMPLATE, body_conflict["chat_template_kwargs"]) == "effort=high"


def test_profile_levels_with_off_handles_think_false_and_numeric_efforts(router):
    # Even without a GGUF file on disk, declaring "off" in reasoning-effort-levels
    # routes think=False to "off" while mapping numeric efforts across active levels.
    write_profile(
        router,
        "demo",
        {"reasoning-effort-levels": ["off", "low", "high", "xhigh"], "reasoning-effort": "high"},
    )
    assert forwarded_effort({"reasoning_effort": 0.2}) == "low"
    assert forwarded_effort({"reasoning_effort": 0.5}) == "high"
    assert forwarded_effort({"reasoning_effort": 0.9}) == "xhigh"
    assert forwarded_effort({"reasoning_effort": "none"}) == "off"
    assert forwarded_effort({"reasoning_effort": "off"}) == "off"

    # think=False with no effort or with a numeric/default effort sends "off", never a conflict.
    for extra in ({}, {"reasoning_effort": 0.7}, {"reasoning_effort": "high"}):
        payload = {"model": "demo--latest"}
        alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest", "think": False, **extra})
        assert payload["thinking"] is False
        assert payload["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off"}
        assert _render_template(QWEN4_JINJA_TEMPLATE, payload["chat_template_kwargs"]) == "effort=off"


def test_bonsai_and_inkling_gguf_templates_render_without_profile_keys(router):
    # Bonsai: named levels ('xhigh', 'medium', 'low'), no 'off' level.
    _write_minimal_gguf(router / "bonsai--q2.gguf", BONSAI_JINJA_TEMPLATE)

    off_payload = alpaca_proxy.build_chat_payload(
        {"model": "bonsai:q2", "messages": [], "think": False}, "bonsai--q2"
    )
    assert off_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert _render_template(BONSAI_JINJA_TEMPLATE, off_payload["chat_template_kwargs"]) == "effort=disabled"

    on_payload = alpaca_proxy.build_chat_payload(
        {"model": "bonsai:q2", "messages": [], "think": True, "chat_template_kwargs": {"reasoning_effort": 0.5}},
        "bonsai--q2",
    )
    assert on_payload["chat_template_kwargs"]["reasoning_effort"] == "medium"
    assert _render_template(BONSAI_JINJA_TEMPLATE, on_payload["chat_template_kwargs"]) == "effort=medium"

    # Inkling: accepts numeric floats directly; GGUF inspection must not coerce them to strings.
    _write_minimal_gguf(router / "inkling--nvfp4.gguf", INKLING_JINJA_TEMPLATE)
    ink_payload = alpaca_proxy.build_chat_payload(
        {"model": "inkling:nvfp4", "messages": [], "chat_template_kwargs": {"reasoning_effort": 0.42}},
        "inkling--nvfp4",
    )
    assert ink_payload["chat_template_kwargs"]["reasoning_effort"] == 0.42
    assert _render_template(INKLING_JINJA_TEMPLATE, ink_payload["chat_template_kwargs"]) == "effort=0.42"


@pytest.mark.asyncio
async def test_jinja_500_is_classified_non_retryable_so_engine_is_not_restarted():
    req = httpx.Request("POST", "http://llama-server/v1/chat/completions")

    jinja_resp = httpx.Response(
        500,
        request=req,
        text=(
            '{"error":{"code":500,"message":"Error: Jinja Exception: '
            'Unexpected reasoning effort none. Supported efforts are xhigh, high, low and off."}}'
        ),
    )
    assert await alpaca_proxy._is_non_retryable_upstream_error(
        httpx.HTTPStatusError("500", request=req, response=jinja_resp)
    )

    bad_req_resp = httpx.Response(400, request=req, text='{"error":"prompt exceeds n_ctx"}')
    assert await alpaca_proxy._is_non_retryable_upstream_error(
        httpx.HTTPStatusError("400", request=req, response=bad_req_resp)
    )

    loading_resp = httpx.Response(500, request=req, text='{"error":"waiting for model to load"}')
    assert not await alpaca_proxy._is_non_retryable_upstream_error(
        httpx.HTTPStatusError("500", request=req, response=loading_resp)
    )

    crash_resp = httpx.Response(500, request=req, text='{"error":"internal server error"}')
    assert not await alpaca_proxy._is_non_retryable_upstream_error(
        httpx.HTTPStatusError("500", request=req, response=crash_resp)
    )


@pytest.mark.asyncio
async def test_chat_endpoint_does_not_restart_engine_on_jinja_500(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi import HTTPException
    from starlette.requests import Request

    jinja_body = (
        '{"error":{"code":500,"message":"Error: Jinja Exception: '
        'Unexpected reasoning effort none. Supported efforts are xhigh, high, low and off."}}'
    )
    req = httpx.Request("POST", "http://llama-server/v1/chat/completions")
    jinja_resp = httpx.Response(500, request=req, text=jinja_body)

    class _JinjaFailClient:
        def __init__(self):
            self.post_calls = 0

        async def post(self, url, json=None, **kwargs):
            self.post_calls += 1
            return jinja_resp

        def stream(self, method, url, json=None, **kwargs):
            self.post_calls += 1

            class _StreamCM:
                async def __aenter__(self):
                    return jinja_resp

                async def __aexit__(self, *_exc):
                    return False

            return _StreamCM()

    def _make_req(payload):
        raw = json.dumps(payload).encode("utf-8")

        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/chat",
            "headers": [(b"content-type", b"application/json")],
        }
        return Request(scope, receive)

    fake_http = _JinjaFailClient()
    restart_mock = AsyncMock()
    monkeypatch.setattr(alpaca_proxy, "client_httpx", fake_http)
    monkeypatch.setattr(alpaca_proxy, "_restart_engine", restart_mock)
    monkeypatch.setattr(
        alpaca_proxy,
        "ensure_model",
        AsyncMock(return_value={"backend_model": "demo--latest", "engine": "main"}),
    )
    monkeypatch.setattr(alpaca_proxy, "mark_request_queued", AsyncMock(return_value="demo--latest"))
    monkeypatch.setattr(alpaca_proxy, "wait_for_slot", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "activate_queued_request", AsyncMock())
    monkeypatch.setattr(alpaca_proxy, "restore_slot_cache", AsyncMock())

    # Non-streaming /api/chat: raises HTTP 500 immediately with 1 attempt and 0 restarts.
    with pytest.raises(HTTPException) as exc_info:
        await alpaca_proxy.chat(
            _make_req({"model": "demo:latest", "messages": [{"role": "user", "content": "hi"}], "stream": False})
        )
    assert exc_info.value.status_code == 500
    assert "Jinja Exception" in str(exc_info.value.detail)
    assert fake_http.post_calls == 1
    assert restart_mock.await_count == 0

    # Streaming /api/chat: emits error chunk immediately with 1 attempt and 0 restarts.
    fake_http.post_calls = 0
    stream_resp = await alpaca_proxy.chat(
        _make_req({"model": "demo:latest", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    )
    chunks = [chunk async for chunk in stream_resp.body_iterator]
    assert any("Jinja Exception" in str(c) for c in chunks)
    assert fake_http.post_calls == 1
    assert restart_mock.await_count == 0


def test_profile_editor_accepts_comma_separated_levels_and_exposes_ui_field(tmp_path, monkeypatch):
    from web.app import app

    ini = tmp_path / "models.ini"
    ini.write_text("[demo--latest]\nctx-size = 8192\n", encoding="utf-8")
    monkeypatch.setattr("web.app.get_models_ini_path", lambda: ini)

    app.config["TESTING"] = True
    with app.test_client() as client:
        res = client.post(
            "/api/profiles/save",
            json={
                "section": "demo--latest",
                "settings": {"ctx-size": 8192, "reasoning-effort-levels": "off, low, high, xhigh"},
            },
        )
    assert res.status_code == 200
    overlay = json.loads((tmp_path / "demo--latest.profile.json").read_text(encoding="utf-8"))
    assert overlay["reasoning-effort-levels"] == ["off", "low", "high", "xhigh"]
    assert "reasoning-effort-levels" not in ini.read_text(encoding="utf-8")

    html = (_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'name="reasoning-effort-levels"' in html
    assert '<option value="off">off</option>' in html
