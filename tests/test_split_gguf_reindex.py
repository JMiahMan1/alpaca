"""Split-GGUF models must keep their -00001-of-NNNNN.gguf path across reindex.

llama.cpp rejects split GGUFs loaded through a non-split filename such as
``Model--latest.gguf`` with ``invalid split file name``. Reindexing must point
the canonical ``[Model--latest]`` section at shard 1, remove any stale
non-split symlink, preserve the model's ``.profile.json`` settings, and never
emit standalone sections for secondary shards or duplicate shard entries.
"""

import configparser
import importlib.util
import json
import os
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PULLER_SPEC = importlib.util.spec_from_file_location(
    "alpaca_puller_split_gguf", _ROOT / "alpaca-puller.py"
)
alpaca_puller = importlib.util.module_from_spec(_PULLER_SPEC)
_PULLER_SPEC.loader.exec_module(alpaca_puller)


def _setup_split_model(tmp_path, monkeypatch, *, include_stale_nonsplit=True):
    models = tmp_path / "models"
    router = tmp_path / "main-router"
    prism = tmp_path / "prism-router"
    for directory in (models, router, prism):
        directory.mkdir()
    monkeypatch.setattr(alpaca_puller, "MODELS_DIR", str(models))
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    monkeypatch.setattr(alpaca_puller, "PRISM_ROUTER_MODELS_DIR", str(prism))
    monkeypatch.setattr(alpaca_puller, "_ENGINE", alpaca_puller.ENGINE_MAIN)

    blobs = models / "blobs"
    blobs.mkdir(parents=True)
    shard1_blob = blobs / "sha256-shard1"
    shard2_blob = blobs / "sha256-shard2"
    cfg_blob = blobs / "sha256-cfg"
    shard1_blob.write_bytes(b"GGUF" + b"\x00" * 64)
    shard2_blob.write_bytes(b"GGUF" + b"\x00" * 64)
    cfg_blob.write_text("{}", encoding="utf-8")

    model_name = "Qwen4-35B-A3B-UD-Q4_K_XL"
    manifest = models / "manifests" / "registry.ollama.ai" / "library" / model_name / "latest"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "config": {
                    "mediaType": "application/vnd.ollama.image.config",
                    "digest": "sha256:cfg",
                    "size": cfg_blob.stat().st_size,
                },
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:shard1",
                        "size": shard1_blob.stat().st_size,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    os.symlink(os.path.relpath(shard1_blob, router), router / f"{model_name}-00001-of-00002.gguf")
    os.symlink(os.path.relpath(shard2_blob, router), router / f"{model_name}-00002-of-00002.gguf")
    if include_stale_nonsplit:
        os.symlink(os.path.relpath(shard1_blob, router), router / f"{model_name}--latest.gguf")

    (router / f"{model_name}--latest.profile.json").write_text(
        json.dumps(
            {
                "ctx-size": "65536",
                "n-cpu-moe": "35",
                "override-tensor": "per_layer_token_embd=CPU",
                "parallel": "1",
            }
        ),
        encoding="utf-8",
    )
    return models, router, model_name


def test_split_gguf_reindex_uses_first_shard_and_drops_stale_nonsplit_link(tmp_path, monkeypatch):
    _models, router, model_name = _setup_split_model(tmp_path, monkeypatch, include_stale_nonsplit=True)

    assert alpaca_puller.main(["reindex"]) == 0
    # Reindex a second time to verify idempotence.
    assert alpaca_puller.main(["reindex"]) == 0

    assert not (router / f"{model_name}--latest.gguf").exists()
    assert not (router / f"{model_name}--latest.gguf").is_symlink()
    assert (router / f"{model_name}-00001-of-00002.gguf").is_symlink()
    assert (router / f"{model_name}-00002-of-00002.gguf").is_symlink()

    config = configparser.ConfigParser(delimiters=("=",))
    config.read(str(router / "models.ini"))

    canonical = f"{model_name}--latest"
    assert canonical in config
    assert f"{model_name}-00001-of-00002" not in config
    assert f"{model_name}-00002-of-00002" not in config
    assert config[canonical]["model"] == f"/router-models/{model_name}-00001-of-00002.gguf"
    assert config[canonical]["ctx-size"] == "65536"
    assert config[canonical]["n-cpu-moe"] == "35"
    assert config[canonical]["override-tensor"] == "per_layer_token_embd=CPU"
    assert config[canonical]["parallel"] == "1"


def test_link_only_split_gguf_never_indexes_secondary_shards(tmp_path, monkeypatch):
    models = tmp_path / "models"
    router = tmp_path / "main-router"
    prism = tmp_path / "prism-router"
    for directory in (models, router, prism):
        directory.mkdir()
    monkeypatch.setattr(alpaca_puller, "MODELS_DIR", str(models))
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    monkeypatch.setattr(alpaca_puller, "PRISM_ROUTER_MODELS_DIR", str(prism))
    monkeypatch.setattr(alpaca_puller, "_ENGINE", alpaca_puller.ENGINE_MAIN)

    (router / "LocalSplit-00001-of-00003.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (router / "LocalSplit-00002-of-00003.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (router / "LocalSplit-00003-of-00003.gguf").write_bytes(b"GGUF" + b"\x00" * 64)

    assert alpaca_puller.main(["reindex"]) == 0

    config = configparser.ConfigParser(delimiters=("=",))
    config.read(str(router / "models.ini"))
    assert "LocalSplit-00001-of-00003" in config
    assert "LocalSplit-00002-of-00003" not in config
    assert "LocalSplit-00003-of-00003" not in config
