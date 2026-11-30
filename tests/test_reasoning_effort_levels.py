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
import tempfile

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
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "none"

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
