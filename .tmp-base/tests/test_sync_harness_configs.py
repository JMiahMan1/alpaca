"""Focused tests for scripts/sync_harness_configs.py.

The sync used to only merge models.ini-derived ids into the opencode
local-server/ollama providers, so ids for models removed from models.ini
stayed selectable in the opencode UI forever, and a top-level
model/small_model ref pointing at a removed local model produced
"Model resolution failed ... not found" on every background call.

Verified here: syncing prunes stale ids, repairs/flags stale top-level
refs, never prunes when models.ini yields nothing, and stays idempotent.
Import-by-path (scripts/ is not a package on sys.path); hermetic: all IO
goes through tmp_path with monkeypatched module constants.
"""

from __future__ import annotations

import configparser
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def sync():
    return load_script("sync_harness_configs.py")


def write_ini(tmp_path: Path, sync, sections: dict[str, str] | None = None):
    """Write a minimal models.ini and point the module at it.

    The [*] section carries temperature/ctx-size defaults so sections only
    override what they care about (mirrors the real file's shape).
    """
    lines = ["[*]", "temperature = 0.7", "ctx-size = 8192"]
    for sec, extra in (sections or {}).items():
        lines.append(f"[{sec}]")
        lines.extend(extra.splitlines())
    ini = tmp_path / "models.ini"
    ini.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sync.INI = ini
    return ini


def build_models(sync, tmp_path: Path, sections: dict[str, str] | None = None):
    write_ini(tmp_path, sync, sections)
    return sync.build_provider_models(sync.read_ini())


@pytest.fixture()
def opencode_cfg(tmp_path, sync):
    """A small opencode config with valid + stale local model ids."""

    def _make(top: dict | None = None):
        data = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "local-server": {
                    "models": {
                        "qwen2.5-vl:7b": {"name": "Qwen2.5 Vl 7B"},
                        "ornith:35b-q4_K_M": {"name": "Ornith"},
                        "qwen2.5-coder:7b": {"name": "Qwen2.5 Coder"},
                    },
                },
                "ollama": {
                    "models": {
                        "qwen2.5-vl:7b": {"name": "Qwen2.5 Vl 7B"},
                        "qwen3:8b": {"name": "Qwen3"},
                    },
                },
                "openrouter": {"models": {"vendor/model:free": {"name": "Free"}}},
            },
        }
        if top:
            data.update(top)
        path = tmp_path / "opencode.jsonc"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        sync.OPENCODE = path
        return path

    return _make


def read_cfg(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_patch_opencode_prunes_stale_and_keeps_valid(sync, tmp_path, opencode_cfg):
    path = opencode_cfg()
    models = build_models(sync, tmp_path, {"qwen2.5-vl--7b": ""})
    sync.patch_opencode(models, apply=True)
    data = read_cfg(path)
    assert set(data["provider"]["local-server"]["models"]) == {"qwen2.5-vl--7b", "qwen2.5-vl:7b"}
    assert set(data["provider"]["ollama"]["models"]) == {"qwen2.5-vl--7b", "qwen2.5-vl:7b"}
    # merged entry derived from models.ini, limits/temperature intact
    entry = data["provider"]["local-server"]["models"]["qwen2.5-vl:7b"]
    assert entry["limit"]["context"] == 8192
    assert entry["options"]["temperature"] == 0.7
    # untouched provider stays untouched
    assert set(data["provider"]["openrouter"]["models"]) == {"vendor/model:free"}
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_patch_opencode_repairs_stale_top_level_with_replacement(sync, tmp_path, opencode_cfg):
    path = opencode_cfg(
        {
            "model": "local-server/ornith:35b-q4_K_M",
            "small_model": "local-server/qwen2.5-coder:7b",
        }
    )
    models = build_models(sync, tmp_path, {"qwen2.5-vl--7b": ""})
    sync.patch_opencode(
        models,
        apply=True,
        repairs={
            "model": "openrouter/vendor/model:free",
            "small_model": "nvidia/vendor/flash",
        },
    )
    data = read_cfg(path)
    assert data["model"] == "openrouter/vendor/model:free"
    assert data["small_model"] == "nvidia/vendor/flash"


def test_patch_opencode_flags_stale_top_level_without_replacement(sync, tmp_path, opencode_cfg, capsys):
    path = opencode_cfg(
        {
            "model": "local-server/ornith:35b-q4_K_M",
        }
    )
    models = build_models(sync, tmp_path, {"qwen2.5-vl--7b": ""})
    sync.patch_opencode(models, apply=True)
    out = capsys.readouterr().out
    assert "ornith:35b-q4_K_M" in out
    assert "--model" in out
    # flagged, not silently mutated
    assert read_cfg(path)["model"] == "local-server/ornith:35b-q4_K_M"


def test_patch_opencode_leaves_nonlocal_top_level_alone(sync, tmp_path, opencode_cfg):
    path = opencode_cfg({"model": "openrouter/vendor/model:free", "small_model": "nvidia/vendor/flash"})
    models = build_models(sync, tmp_path, {"qwen2.5-vl--7b": ""})
    sync.patch_opencode(models, apply=True)
    data = read_cfg(path)
    assert data["model"] == "openrouter/vendor/model:free"
    assert data["small_model"] == "nvidia/vendor/flash"


def test_patch_opencode_never_prunes_when_ini_yields_nothing(sync, tmp_path, opencode_cfg):
    path = opencode_cfg()
    before = path.read_text(encoding="utf-8")
    write_ini(tmp_path, sync, sections=None)  # [*] only: no model sections
    models = sync.build_provider_models(sync.read_ini())
    assert models == {}
    sync.patch_opencode(models, apply=True)
    assert path.read_text(encoding="utf-8") == before


def test_patch_opencode_idempotent(sync, tmp_path, opencode_cfg):
    path = opencode_cfg({"model": "local-server/ornith:35b-q4_K_M"})
    models = build_models(sync, tmp_path, {"qwen2.5-vl--7b": ""})
    sync.patch_opencode(models, apply=True, repairs={"model": "openrouter/vendor/model:free"})
    once = path.read_text(encoding="utf-8")
    sync.patch_opencode(models, apply=True, repairs={"model": "openrouter/vendor/model:free"})
    assert path.read_text(encoding="utf-8") == once


def test_patch_pi_replaces_ollama_provider(sync, tmp_path):
    pi = tmp_path / "settings.json"
    pi.write_text(
        json.dumps({"providers": {"ollama": {"baseURL": "http://localhost:11434/v1", "models": {"qwen3:8b": {}}}}}),
        encoding="utf-8",
    )
    sync.PI_SETTINGS = pi
    models = build_models(sync, tmp_path, {"qwen2.5-vl--7b": ""})
    sync.patch_pi(models, apply=True)
    data = json.loads(pi.read_text(encoding="utf-8"))
    assert set(data["providers"]["ollama"]["models"]) == {"qwen2.5-vl--7b", "qwen2.5-vl:7b"}
    assert data["providers"]["ollama"]["models"]["qwen2.5-vl:7b"]["temperature"] == 0.7
    assert pi.read_text(encoding="utf-8").endswith("\n")


def test_main_apply_end_to_end(sync, tmp_path, opencode_cfg, capsys):
    path = opencode_cfg({"model": "local-server/ornith:35b-q4_K_M", "small_model": "local-server/qwen2.5-coder:7b"})
    write_ini(tmp_path, sync, {"qwen2.5-vl--7b": ""})
    pi = tmp_path / "pi" / "settings.json"
    sync.PI_SETTINGS = pi
    sync.main(["--apply", "--model", "openrouter/vendor/model:free", "--small-model", "nvidia/vendor/flash"])
    data = read_cfg(path)
    assert set(data["provider"]["local-server"]["models"]) == {"qwen2.5-vl--7b", "qwen2.5-vl:7b"}
    assert data["model"] == "openrouter/vendor/model:free"
    assert data["small_model"] == "nvidia/vendor/flash"
    assert pi.exists()


def test_main_rejects_replacement_without_provider(sync, tmp_path):
    write_ini(tmp_path, sync, {"qwen2.5-vl--7b": ""})
    with pytest.raises(SystemExit):
        sync.main(["--model", "no-slash-model"])


def test_build_provider_models_requires_temperature(sync, tmp_path):
    ini = tmp_path / "models.ini"
    ini.write_text("[*]\nctx-size = 8192\n[some-model]\n", encoding="utf-8")
    sync.INI = ini
    c = configparser.ConfigParser(delimiters=("=",))
    c.read(str(ini))
    with pytest.raises(ValueError, match="temperature"):
        sync.build_provider_models(c)
