"""The prompt keeper's slot checkpoints belong to the engine that wrote them.

Prism's llama-server mounts ./.slots-cache-prism at its own /slots-cache. When
the proxy looked only in the main engine's dir it never restored those files and
never pruned them, so saves accumulated until the disk filled. All of this is
hermetic: the engines are fake HTTP clients and both cache dirs are temp paths.
"""

import importlib.util
import json
import logging
import os
import pathlib
import tempfile
import time
from types import SimpleNamespace
from typing import ClassVar

import pytest
import yaml

with tempfile.TemporaryDirectory() as tmpdir:
    os.environ["GRAMMAR_REGISTRY_DIR"] = os.path.join(tmpdir, "grammars")
    os.environ["SCHEMA_REGISTRY_DIR"] = os.path.join(tmpdir, "schemas")
    MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-proxy.py"
    SPEC = importlib.util.spec_from_file_location("alpaca_proxy_slot_cache", MODULE_PATH)
    proxy = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(proxy)

REPO = pathlib.Path(__file__).resolve().parents[1]


class FakeResponse:
    def __init__(self, payload=None):
        self._payload = payload if payload is not None else {}
        self.status_code = 200
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeClient:
    instances: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        self.calls = []
        self.__class__.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, params=None, json=None, **kwargs):
        self.calls.append(("POST", url, params, json))
        return FakeResponse()

    async def get(self, url, params=None, **kwargs):
        self.calls.append(("GET", url, params, None))
        return FakeResponse([{"id": 0, "is_processing": False}])


@pytest.fixture(autouse=True)
def _isolate_cache_dirs(tmp_path, monkeypatch):
    for name in ("main-router", "prism-router"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(proxy, "ROUTER_MODELS_DIR", str(tmp_path / "main-router"))
    monkeypatch.setattr(proxy, "PRISM_ROUTER_MODELS_DIR", str(tmp_path / "prism-router"))
    monkeypatch.setattr(proxy, "SLOTS_CACHE_DIR", str(tmp_path / "slots-cache"))
    monkeypatch.setattr(proxy, "PRISM_SLOTS_CACHE_DIR", str(tmp_path / "slots-cache-prism"))
    monkeypatch.setattr(proxy, "LLAMA_SERVER_URL", "http://main.test:8080")
    monkeypatch.setattr(proxy, "PRISM_LLAMA_SERVER_URL", "http://prism.test:8082")
    monkeypatch.setattr(proxy, "SLOTS_CACHE_MAX_BYTES", 6 * 1024**3)
    monkeypatch.setattr(proxy, "SLOTS_CACHE_MIN_FREE_BYTES", 10 * 1024**3)
    monkeypatch.setattr(proxy.httpx, "AsyncClient", FakeClient)
    FakeClient.instances = []
    yield tmp_path


def make_prism_model(name="prism-model--q4"):
    profile = pathlib.Path(proxy.PRISM_ROUTER_MODELS_DIR) / f"{name}.profile.json"
    profile.write_text(json.dumps({"engine": "prism"}), encoding="utf-8")
    return name


def checkpoint(cache_dir, name, size=1024, age_s=0):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"conv_{name}.bin"
    with path.open("wb") as handle:
        handle.truncate(size)
    when = time.time() - age_s
    os.utime(path, (when, when))
    return path


def test_engine_dirs_are_distinct_and_prism_profile_selects_its_own(tmp_path):
    model = make_prism_model()
    assert proxy.engine_for_backend_model(model) == proxy.ENGINE_PRISM
    assert proxy.engine_for_backend_model("ordinary--q4") == proxy.ENGINE_MAIN
    assert proxy.slots_cache_dir_for_engine(proxy.ENGINE_MAIN) == str(tmp_path / "slots-cache")
    assert proxy.slots_cache_dir_for_engine(proxy.ENGINE_PRISM) == str(tmp_path / "slots-cache-prism")


@pytest.mark.asyncio
async def test_prism_save_and_restore_use_the_prism_dir(tmp_path):
    model = make_prism_model()
    main_dir = tmp_path / "slots-cache"
    prism_dir = tmp_path / "slots-cache-prism"

    assert await proxy.save_slot_cache(model, "abc123", 3)
    assert os.path.isdir(prism_dir)
    assert not main_dir.exists()
    save_calls = FakeClient.instances[-1].calls
    assert save_calls == [
        (
            "POST",
            "http://prism.test:8082/slots/3",
            {"action": "save"},
            {"filename": "conv_abc123.bin", "model": model},
        )
    ]

    # A checkpoint in the main dir is not a checkpoint for a Prism model.
    checkpoint(main_dir, "abc123")
    client_count = len(FakeClient.instances)
    assert await proxy.restore_slot_cache(model, "abc123") is False
    assert len(FakeClient.instances) == client_count, "a missing Prism checkpoint must not start a restore"

    checkpoint(prism_dir, "abc123")
    assert await proxy.restore_slot_cache(model, "abc123") is True
    restore_calls = [call for call in FakeClient.instances[-1].calls if call[0] == "POST"]
    assert restore_calls[0][1] == "http://prism.test:8082/slots/0"
    assert restore_calls[0][2] == {"action": "restore"}
    assert restore_calls[0][3]["filename"] == "conv_abc123.bin"


@pytest.mark.asyncio
async def test_main_model_keeps_the_main_dir(tmp_path):
    model = "ordinary--q4"
    assert await proxy.save_slot_cache(model, "mainonly", 1)
    assert os.path.isdir(tmp_path / "slots-cache")
    assert not (tmp_path / "slots-cache-prism").exists()
    assert FakeClient.instances[-1].calls[0][1] == "http://main.test:8080/slots/1"

    checkpoint(tmp_path / "slots-cache", "mainonly")
    assert await proxy.restore_slot_cache(model, "mainonly") is True
    posts = [call for call in FakeClient.instances[-1].calls if call[0] == "POST"]
    assert posts[0][1] == "http://main.test:8080/slots/0"


def test_prune_caps_count_and_total_bytes_per_engine(tmp_path, monkeypatch):
    main_dir = tmp_path / "slots-cache"
    prism_dir = tmp_path / "slots-cache-prism"
    for i in range(17):
        checkpoint(main_dir, f"m{i:02d}", age_s=i)
    checkpoint(prism_dir, "untouched", age_s=100)

    proxy.prune_slots_cache(engine=proxy.ENGINE_MAIN)
    main_files = sorted(p.name for p in main_dir.glob("conv_*.bin"))
    assert len(main_files) == proxy.SLOTS_CACHE_MAX_FILES
    assert "conv_m00.bin" in main_files and "conv_m16.bin" not in main_files
    assert (prism_dir / "conv_untouched.bin").exists()

    for path in prism_dir.glob("conv_*.bin"):
        path.unlink()
    for i in range(6):
        checkpoint(prism_dir, f"p{i}", size=2 * 1024**2, age_s=i)
    monkeypatch.setattr(proxy, "SLOTS_CACHE_MAX_BYTES", 5 * 1024**2)
    proxy.prune_slots_cache(engine=proxy.ENGINE_PRISM)
    remaining = sorted(p.name for p in prism_dir.glob("conv_*.bin"))
    assert remaining == ["conv_p0.bin", "conv_p1.bin"]
    assert sum(p.stat().st_size for p in prism_dir.glob("conv_*.bin")) <= proxy.SLOTS_CACHE_MAX_BYTES


def test_startup_prune_sweeps_both_engine_dirs(tmp_path):
    for cache_dir in (tmp_path / "slots-cache", tmp_path / "slots-cache-prism"):
        for i in range(17):
            checkpoint(cache_dir, f"{cache_dir.name}-{i:02d}", age_s=i)
    proxy.prune_all_slot_caches()
    for cache_dir in (tmp_path / "slots-cache", tmp_path / "slots-cache-prism"):
        assert len(list(cache_dir.glob("conv_*.bin"))) == proxy.SLOTS_CACHE_MAX_FILES


@pytest.mark.asyncio
async def test_low_free_space_skips_the_save(tmp_path, monkeypatch, caplog):
    model = make_prism_model()
    monkeypatch.setattr(
        proxy.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=proxy.SLOTS_CACHE_MIN_FREE_BYTES - 1),
    )
    with caplog.at_level(logging.WARNING, logger="alpaca-proxy"):
        assert await proxy.save_slot_cache(model, "nospace", 2) is False
    assert FakeClient.instances == [], "no save request may be sent on a nearly full filesystem"
    assert not (tmp_path / "slots-cache-prism").joinpath("conv_nospace.bin").exists()
    assert "Skipping KV Cache save" in caplog.text


def test_compose_and_env_example_expose_the_new_knobs():
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    service = compose["services"]["alpaca-proxy"]
    assert "slots-cache-ram:/slots-cache" in service["volumes"]
    assert "./.slots-cache-prism:/slots-cache-prism" in service["volumes"]
    env = service["environment"]
    assert env["PRISM_SLOTS_CACHE_DIR"] == "/slots-cache-prism"
    assert "${PROXY_SLOTS_CACHE_MAX_GB" in env["PROXY_SLOTS_CACHE_MAX_GB"]
    assert "${PROXY_SLOTS_CACHE_MIN_FREE_GB" in env["PROXY_SLOTS_CACHE_MIN_FREE_GB"]

    example = (REPO / ".env.example").read_text(encoding="utf-8")
    assert "PROXY_SLOTS_CACHE_MAX_GB=6" in example
    assert "PROXY_SLOTS_CACHE_MIN_FREE_GB=10" in example
