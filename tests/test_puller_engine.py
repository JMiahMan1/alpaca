"""Per-model engine selection for the puller.

Prism models live in a second router directory with their own models.ini and
profile overlays. These tests use only temp dirs: no registry, no Docker, no
running stack. The CLI dispatcher is exercised end to end so the engine really
has to be selected before any router work happens.
"""

import configparser
import importlib.util
import json
import pathlib

import pytest

MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-puller.py"
SPEC = importlib.util.spec_from_file_location("alpaca_puller_engine", MODULE_PATH)
alpaca_puller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(alpaca_puller)


@pytest.fixture
def engines(monkeypatch, tmp_path):
    """Point the puller at isolated main/prism router dirs and a temp store."""
    models = tmp_path / "models"
    main_router = tmp_path / "main-router"
    prism_router = tmp_path / "prism-router"
    for directory in (models, main_router, prism_router):
        directory.mkdir()
    monkeypatch.setattr(alpaca_puller, "MODELS_DIR", str(models))
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(main_router))
    monkeypatch.setattr(alpaca_puller, "PRISM_ROUTER_MODELS_DIR", str(prism_router))
    monkeypatch.setattr(alpaca_puller, "_ENGINE", alpaca_puller.ENGINE_MAIN)
    return models, main_router, prism_router


def write_gguf(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\x00" * 64)


def add_local_manifest(models, name="tinyllama"):
    """A complete local manifest, as reindex_models expects to find."""
    digest = "sha256:solo"
    blob = models / "blobs" / digest.replace(":", "-")
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"GGUF" + b"\x00" * 64)
    config = models / "blobs" / "sha256-cfg"
    config.write_text("{}", encoding="utf-8")
    manifest_path = models / "manifests" / "registry.ollama.ai" / "library" / name / "latest"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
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
                        "digest": digest,
                        "size": blob.stat().st_size,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_import_engine_prism_writes_only_prism_router_files(engines, tmp_path):
    _models, main_router, prism_router = engines
    main_ini = main_router / "models.ini"
    main_ini.write_text("[*]\ntemperature = 0.6\n\n[old--latest]\nmodel = /router-models/old--latest.gguf\n")
    main_profile = main_router / "old--latest.profile.json"
    main_profile.write_text('{"thinking": "true"}')
    before_ini, before_profile = main_ini.read_bytes(), main_profile.read_bytes()

    source = tmp_path / "partials" / "prism-model.gguf"
    write_gguf(source)

    rc = alpaca_puller.main(
        ["import", str(source), "--name", "prism-model:test", "--engine", "prism", "--keep-source"]
    )

    assert rc == 0
    assert alpaca_puller.get_engine() == "prism"
    link = prism_router / "prism-model--test.gguf"
    assert link.is_symlink()
    assert link.resolve().read_bytes().startswith(b"GGUF")
    assert not (main_router / "prism-model--test.gguf").exists()

    prism_ini = (prism_router / "models.ini").read_text(encoding="utf-8")
    assert "[prism-model--test]" in prism_ini
    assert "model = /router-models-prism/prism-model--test.gguf" in prism_ini
    assert "engine" not in prism_ini
    profile = json.loads((prism_router / "prism-model--test.profile.json").read_text(encoding="utf-8"))
    assert profile == {"engine": "prism"}
    assert not (main_router / "prism-model--test.profile.json").exists()

    assert main_ini.read_bytes() == before_ini
    assert main_profile.read_bytes() == before_profile


def test_reindex_engine_prism_writes_only_prism_ini(engines):
    models, main_router, prism_router = engines
    add_local_manifest(models)
    # An existing prism profile's harness-only keys must not leak into the ini.
    (prism_router / "tinyllama--latest.profile.json").write_text(
        json.dumps({"ctx-size": "65536", "engine": "prism", "thinking": "true"}), encoding="utf-8"
    )
    main_ini = main_router / "models.ini"
    main_ini.write_text("[*]\ntemperature = 0.6\n", encoding="utf-8")
    before_ini = main_ini.read_bytes()

    rc = alpaca_puller.main(["reindex", "--engine", "prism"])

    assert rc == 0
    assert (prism_router / "tinyllama--latest.gguf").is_symlink()
    assert not (main_router / "tinyllama--latest.gguf").exists()
    ini = (prism_router / "models.ini").read_text(encoding="utf-8")
    assert "[tinyllama--latest]" in ini
    assert "model = /router-models-prism/tinyllama--latest.gguf" in ini
    assert "ctx-size = 65536" in ini
    assert "engine" not in ini
    assert "thinking" not in ini
    assert main_ini.read_bytes() == before_ini


def test_default_import_and_reindex_still_use_main_router(engines, tmp_path):
    models, main_router, prism_router = engines
    source = tmp_path / "partials" / "main-model.gguf"
    write_gguf(source)

    assert alpaca_puller.main(["import", str(source), "--name", "main-model:test", "--keep-source"]) == 0
    assert alpaca_puller.get_engine() == "main"
    assert (main_router / "main-model--test.gguf").is_symlink()
    assert "engine" not in json.loads((main_router / "main-model--test.profile.json").read_text())
    assert not (prism_router / "models.ini").exists()
    assert not list(prism_router.iterdir())

    add_local_manifest(models, name="another")
    assert alpaca_puller.main(["reindex"]) == 0
    assert (main_router / "another--latest.gguf").is_symlink()
    assert "model = /router-models/another--latest.gguf" in (main_router / "models.ini").read_text()
    assert not (prism_router / "another--latest.gguf").exists()


def test_main_reindex_skips_prism_only_models(engines):
    models, main_router, prism_router = engines
    add_local_manifest(models)
    add_local_manifest(models, name="mainkeeper")
    (prism_router / "tinyllama--latest.profile.json").write_text(
        json.dumps({"engine": "prism"}), encoding="utf-8"
    )

    assert alpaca_puller.main(["reindex"]) == 0
    assert not (main_router / "tinyllama--latest.gguf").exists()
    main_ini = (main_router / "models.ini").read_text(encoding="utf-8")
    assert "tinyllama" not in main_ini
    assert "mainkeeper" in main_ini


def test_prism_defaults_drop_main_only_preset_keys(engines):
    models, _main_router, prism_router = engines
    add_local_manifest(models)
    (prism_router / "tinyllama--latest.profile.json").write_text(
        json.dumps({"engine": "prism", "ctx-size": "65536"}), encoding="utf-8"
    )

    assert alpaca_puller.main(["reindex", "--engine", "prism"]) == 0
    ini = (prism_router / "models.ini").read_text(encoding="utf-8")
    defaults = ini.split("[*]", 1)[1].split("[", 1)[0]
    assert "kv-unified" not in defaults
    assert "slot-save-path" not in defaults
    assert "temperature = 0.6" in defaults
    assert "ctx-size = 65536" in ini


def test_slot_save_path_is_opt_in_per_model_section(engines):
    _models, main_router, _prism_router = engines
    blob = main_router / "blob.bin"
    blob.write_bytes(b"GGUF" + b"\x00" * 64)
    opt_in = [
        "Qwen4-35B-A3B-UD-Q4_K_XL--latest",
        "kwaipilot-kat-coder-v2-5-dev-iq4-nl--latest",
        "qwen3.5--9b",
        "qwen3.6-35b-a3b--q4_k_m",
        "bonsai--ptq1_0",
    ]
    opt_out = ["inkling-2-mini--iq3core-q4outer"]
    for alias in opt_in + opt_out:
        (main_router / f"{alias}.gguf").symlink_to("blob.bin")

    alpaca_puller.update_models_ini()
    ini = (main_router / "models.ini").read_text(encoding="utf-8")
    cp = configparser.ConfigParser(delimiters=("=",))
    cp.read_string(ini)
    assert "slot-save-path" not in dict(cp["*"])
    for alias in opt_in:
        assert cp.has_section(alias), alias
        assert cp[alias].get("slot-save-path") == "/slots-cache", alias
    for alias in opt_out:
        assert cp.has_section(alias), alias
        assert "slot-save-path" not in cp[alias], alias


def test_reindex_writes_profile_reasoning_preset_into_main_section(engines):
    models, main_router, _prism_router = engines
    add_local_manifest(models)
    (main_router / "tinyllama--latest.profile.json").write_text(
        json.dumps({"reasoning-budget": "8192", "reasoning-format": "deepseek"}), encoding="utf-8"
    )

    assert alpaca_puller.main(["reindex"]) == 0
    ini = (main_router / "models.ini").read_text(encoding="utf-8")
    assert "[tinyllama--latest]" in ini
    assert "reasoning-budget = 8192" in ini
    assert "reasoning-format = deepseek" in ini


def test_reindex_writes_profile_reasoning_preset_into_prism_section(engines):
    models, _main_router, prism_router = engines
    add_local_manifest(models)
    (prism_router / "tinyllama--latest.profile.json").write_text(
        json.dumps({"engine": "prism", "reasoning-budget": "8192", "reasoning-format": "deepseek"}),
        encoding="utf-8",
    )

    assert alpaca_puller.main(["reindex", "--engine", "prism"]) == 0
    ini = (prism_router / "models.ini").read_text(encoding="utf-8")
    assert "[tinyllama--latest]" in ini
    assert "reasoning-budget = 8192" in ini
    assert "reasoning-format = deepseek" in ini
    assert "engine" not in ini


def test_prism_ini_allow_list_keeps_reasoning_keys():
    """The fork rejects unknown preset keys; these two are real options."""
    assert {"reasoning-budget", "reasoning-format"} <= alpaca_puller.PRISM_INI_DEFAULT_KEYS


def test_reasoning_env_defaults_reach_every_engine_section(engines, monkeypatch, tmp_path):
    """The Settings-UI budget/format land in each engine's [*] defaults, not flags."""
    models, main_router, prism_router = engines
    vision_router = tmp_path / "vision-router"
    vision_router.mkdir()
    # A reindex only touches models whose profile declares this engine, so a
    # model can belong to one engine only: a distinct one for each.
    add_local_manifest(models, name="tinyllama")
    add_local_manifest(models, name="prism-model")
    add_local_manifest(models, name="vision-model")
    (prism_router / "prism-model--latest.profile.json").write_text(json.dumps({"engine": "prism"}), encoding="utf-8")
    (vision_router / "vision-model--latest.profile.json").write_text(json.dumps({"engine": "vision"}), encoding="utf-8")
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "2048")
    monkeypatch.setenv("LLAMA_REASONING_FORMAT", "deepseek")
    monkeypatch.delenv("VISION_ROUTER_MODELS_DIR", raising=False)
    monkeypatch.setattr(alpaca_puller, "VISION_ROUTER_MODELS_DIR", vision_router)

    assert alpaca_puller.main(["reindex"]) == 0
    assert alpaca_puller.main(["reindex", "--engine", "prism"]) == 0
    assert alpaca_puller.main(["reindex", "--engine", "vision"]) == 0

    ini_paths = [
        main_router / "models.ini",
        prism_router / "models.ini",
        vision_router / "models.ini",
    ]
    for ini_path in ini_paths:
        assert ini_path.exists()
        cp = configparser.ConfigParser(delimiters=("=",))
        cp.read(ini_path)
        assert "reasoning-budget" in cp["*"], ini_path.read_text(encoding="utf-8")
        assert cp["*"]["reasoning-budget"] == "2048"
        assert cp["*"]["reasoning-format"] == "deepseek"


def test_missing_reasoning_env_warns_but_still_writes_ini(engines, monkeypatch, capsys):
    """The one-shot indexer exits 0 even when the Settings-UI vars are absent."""
    models, main_router, _prism_router = engines
    add_local_manifest(models)
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    monkeypatch.delenv("LLAMA_REASONING_FORMAT", raising=False)

    assert alpaca_puller.main(["reindex"]) == 0
    err = capsys.readouterr().err
    assert "LLAMA_REASONING_BUDGET" in err and "LLAMA_REASONING_FORMAT" in err
    ini = (main_router / "models.ini").read_text(encoding="utf-8")
    assert "reasoning-budget" not in ini
    assert "reasoning-format" not in ini


def test_malformed_reasoning_budget_is_skipped_not_fatal(engines, monkeypatch, capsys):
    """A non-integer budget is dropped with a warning; a preset it would reject crash-loops."""
    models, main_router, _prism_router = engines
    add_local_manifest(models)
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "lots")
    monkeypatch.delenv("LLAMA_REASONING_FORMAT", raising=False)

    assert alpaca_puller.main(["reindex"]) == 0
    assert "not an integer" in capsys.readouterr().err
    ini = (main_router / "models.ini").read_text(encoding="utf-8")
    assert "reasoning-budget" not in ini


def test_engine_flag_defaults_to_main_and_rejects_unknown_engines():
    parser = alpaca_puller.build_parser()
    assert parser.parse_args(["reindex"]).engine == "main"
    assert parser.parse_args(["import", "x.gguf", "--name", "x:1", "--engine", "prism"]).engine == "prism"
    with pytest.raises(SystemExit):
        parser.parse_args(["reindex", "--engine", "unknown"])


def test_set_engine_rejects_unknown_engine():
    with pytest.raises(ValueError, match="Unknown engine"):
        alpaca_puller.set_engine("unknown")


def test_prism_router_dir_honors_env_override(engines, monkeypatch, tmp_path):
    _models, _main_router, _prism_router = engines
    override = tmp_path / "env-prism-router"
    monkeypatch.setenv("PRISM_ROUTER_MODELS_DIR", str(override))
    assert alpaca_puller.engine_router_dir("prism") == override
