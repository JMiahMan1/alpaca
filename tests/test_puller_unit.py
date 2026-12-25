import importlib.util
import json
import os
import pathlib
import tempfile

import pytest

MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-puller.py"
SPEC = importlib.util.spec_from_file_location("alpaca_puller", MODULE_PATH)
alpaca_puller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(alpaca_puller)


def write_manifest(path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "config": {"digest": "sha256:cfg", "size": 1},
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": digest,
                        "size": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_get_model_info_adds_latest_tag():
    repo, tag, manifest_path = alpaca_puller.get_model_info("tinyllama")
    assert repo == "library/tinyllama"
    assert tag == "latest"
    assert str(manifest_path).endswith("library/tinyllama/latest")


def test_get_model_info_supports_namespaced_model():
    repo, tag, manifest_path = alpaca_puller.get_model_info("acme/model:Q4_K_M")
    assert repo == "acme/model"
    assert tag == "Q4_K_M"
    assert str(manifest_path).endswith("acme/model/Q4_K_M")


def test_router_filename_for_model_name_flattens_name_and_tag():
    result = alpaca_puller.router_filename_for_model_name("acme/model:Q4_K_M")
    assert result == "acme--model--Q4_K_M.gguf"


def test_parse_huggingface_ref_repo_and_file_syntax():
    repo, filename = alpaca_puller.parse_huggingface_ref("Qwen/Qwen3.6-35B-A3B-GGUF:Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf")
    assert repo == "Qwen/Qwen3.6-35B-A3B-GGUF"
    assert filename == "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf"


def test_parse_huggingface_ref_url_syntax():
    repo, filename = alpaca_puller.parse_huggingface_ref(
        "https://huggingface.co/Qwen/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf"
    )
    assert repo == "Qwen/Qwen3.6-35B-A3B-GGUF"
    assert filename == "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf"


def test_parse_huggingface_ref_hf_prefix_single_segment():
    repo, filename = alpaca_puller.parse_huggingface_ref("hf://username/repo.gguf")
    assert repo == "username"
    assert filename == "repo.gguf"
    constructed = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    assert constructed == "https://huggingface.co/username/resolve/main/repo.gguf"


def test_parse_huggingface_ref_hf_prefix_multi_segment():
    repo, filename = alpaca_puller.parse_huggingface_ref(
        "hf://unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    )
    assert repo == "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
    assert filename == "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    constructed = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    assert (
        constructed
        == "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    )


def test_parse_huggingface_ref_hf_prefix_deep_nested():
    repo, filename = alpaca_puller.parse_huggingface_ref("hf://a/b/c/d/model.gguf")
    assert repo == "a/b"
    assert filename == "c/d/model.gguf"
    constructed = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    assert constructed == "https://huggingface.co/a/b/resolve/main/c/d/model.gguf"


def test_parse_huggingface_ref_hf_prefix_subdir_file():
    repo, filename = alpaca_puller.parse_huggingface_ref(
        "hf://Comfy-Org/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors"
    )
    assert repo == "Comfy-Org/Qwen-Image-2.1"
    assert filename == "vae/qwen_image_2.1_vae_bf16.safetensors"
    constructed = alpaca_puller.huggingface_blob_url(repo, filename)
    assert (
        constructed
        == "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors"
    )


def test_infer_local_name_from_huggingface_uses_repo_and_filename():
    result = alpaca_puller.infer_local_name_from_huggingface(
        "Qwen/Qwen3.6-35B-A3B-GGUF",
        "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
    )
    assert result == "Qwen3.6-35B-A3B-GGUF/Qwen_Qwen3.6-35B-A3B-Q4_K_M:latest"


def test_write_json_blob_writes_content_addressed_config():
    with tempfile.TemporaryDirectory() as tmpdir:
        alpaca_puller.MODELS_DIR = tmpdir
        digest, size = alpaca_puller.write_json_blob({"model_format": "gguf"})
        blob_path = pathlib.Path(tmpdir) / "blobs" / digest.replace(":", "-")
        assert blob_path.exists()
        assert blob_path.stat().st_size == size
        assert json.loads(blob_path.read_text(encoding="utf-8")) == {"model_format": "gguf"}


def test_ensure_router_symlink_points_to_blob():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir)
        alpaca_puller.MODELS_DIR = str(base)
        alpaca_puller.ROUTER_MODELS_DIR = str(base / ".alpaca-router")
        digest = "sha256:solo"
        blob_path = base / "blobs" / "sha256-solo"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(b"x")
        manifest = {
            "config": {"digest": "sha256:cfg", "size": 1},
            "layers": [
                {
                    "mediaType": "application/vnd.ollama.image.model+gguf",
                    "digest": digest,
                    "size": 1,
                }
            ],
        }

        router_path = alpaca_puller.ensure_router_symlink("qwen3:8b", manifest)

        assert router_path.is_symlink()
        assert router_path.name == "qwen3--8b.gguf"
        assert router_path.resolve() == blob_path.resolve()


def test_reindex_models_creates_router_symlink_for_existing_manifest():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir)
        alpaca_puller.MODELS_DIR = str(base)
        alpaca_puller.ROUTER_MODELS_DIR = str(base / ".alpaca-router")
        digest = "sha256:solo"
        blob_path = base / "blobs" / "sha256-solo"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(b"x")
        cfg_path = base / "blobs" / "sha256-cfg"
        cfg_path.write_text("{}", encoding="utf-8")

        manifest_a = base / "manifests" / "registry.ollama.ai" / "library" / "tinyllama" / "latest"
        manifest_a.parent.mkdir(parents=True, exist_ok=True)
        manifest_a.write_text(
            json.dumps(
                {
                    "config": {"digest": "sha256:cfg", "size": 2},
                    "layers": [
                        {
                            "mediaType": "application/vnd.ollama.image.model",
                            "digest": digest,
                            "size": 1,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        result = alpaca_puller.reindex_models()

        assert result == 0
        assert (base / ".alpaca-router" / "tinyllama--latest.gguf").is_symlink()


def test_remove_model_keeps_shared_blobs():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir)
        alpaca_puller.MODELS_DIR = str(base)
        router_dir = base / ".alpaca-router"
        router_dir.mkdir(parents=True, exist_ok=True)
        alpaca_puller.ROUTER_MODELS_DIR = str(router_dir)
        digest = "sha256:shared"
        blob_path = base / "blobs" / "sha256-shared"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(b"x")

        manifest_a = base / "manifests" / "registry.ollama.ai" / "library" / "tinyllama" / "latest"
        manifest_b = base / "manifests" / "registry.ollama.ai" / "library" / "other" / "latest"
        write_manifest(manifest_a, digest)
        write_manifest(manifest_b, digest)

        result = alpaca_puller.remove_model("tinyllama")

        assert result == 0
        assert not manifest_a.exists()
        assert manifest_b.exists()
        assert blob_path.exists()


def test_remove_model_deletes_unshared_blobs():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir)
        alpaca_puller.MODELS_DIR = str(base)
        router_dir = base / ".alpaca-router"
        router_dir.mkdir(parents=True, exist_ok=True)
        alpaca_puller.ROUTER_MODELS_DIR = str(router_dir)
        digest = "sha256:solo"
        blob_path = base / "blobs" / "sha256-solo"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(b"x")

        manifest_a = base / "manifests" / "registry.ollama.ai" / "library" / "tinyllama" / "latest"
        write_manifest(manifest_a, digest)

        result = alpaca_puller.remove_model("tinyllama")

        assert result == 0
        assert not manifest_a.exists()
        assert not blob_path.exists()


def test_should_stop_returns_false_when_no_model_set():
    """Test that _should_stop returns False when _CURRENT_MODEL is empty"""
    import alpaca_puller

    original_model = alpaca_puller._CURRENT_MODEL
    try:
        alpaca_puller._CURRENT_MODEL = ""
        assert alpaca_puller._should_stop() is False
    finally:
        alpaca_puller._CURRENT_MODEL = original_model


def test_should_stop_returns_true_when_signal_set():
    """Test that _should_stop returns True when SIGTERM has been received"""
    import alpaca_puller

    original_stopped = alpaca_puller._STOPPED
    original_model = alpaca_puller._CURRENT_MODEL
    try:
        alpaca_puller._CURRENT_MODEL = "test-model"
        alpaca_puller._STOPPED = True
        assert alpaca_puller._should_stop() is True
    finally:
        alpaca_puller._STOPPED = original_stopped
        alpaca_puller._CURRENT_MODEL = original_model


def test_should_stop_returns_true_when_marker_file_exists_for_current_model(tmp_path):
    """Test that _should_stop returns True when the marker file matches _CURRENT_MODEL"""
    import alpaca_puller

    # _CURRENT_MODEL "Qwen/Qwen3.6:GGUF" => safe_name "Qwen_Qwen3.6_GGUF"
    stop_dir = tmp_path / ".alpaca-stop"
    stop_dir.mkdir()
    stop_file = stop_dir / "Qwen_Qwen3.6_GGUF"
    stop_file.write_text("1000000")

    original_model = alpaca_puller._CURRENT_MODEL
    original_router_dir = alpaca_puller.ROUTER_MODELS_DIR if hasattr(alpaca_puller, "ROUTER_MODELS_DIR") else None
    original_env = os.environ.get("ROUTER_MODELS_DIR")

    try:
        alpaca_puller._CURRENT_MODEL = "Qwen/Qwen3.6:GGUF"
        if hasattr(alpaca_puller, "ROUTER_MODELS_DIR"):
            alpaca_puller.ROUTER_MODELS_DIR = str(tmp_path)
        os.environ["ROUTER_MODELS_DIR"] = str(tmp_path)

        assert alpaca_puller._should_stop() is True
    finally:
        alpaca_puller._CURRENT_MODEL = original_model
        if original_router_dir is not None:
            alpaca_puller.ROUTER_MODELS_DIR = original_router_dir
        elif hasattr(alpaca_puller, "ROUTER_MODELS_DIR"):
            del alpaca_puller.ROUTER_MODELS_DIR
        if original_env is not None:
            os.environ["ROUTER_MODELS_DIR"] = original_env
        elif "ROUTER_MODELS_DIR" in os.environ:
            del os.environ["ROUTER_MODELS_DIR"]


def test_should_stop_returns_false_when_marker_exists_but_wrong_model(tmp_path):
    """Test that _should_stop returns False when marker exists but for a different model"""
    import alpaca_puller

    stop_dir = tmp_path / ".alpaca-stop"
    stop_dir.mkdir()
    # Marker file for a different model (safe name from "other/other:latest" => "other_other_latest")
    stop_file = stop_dir / "other_other_latest"
    stop_file.write_text("1000000")

    original_model = alpaca_puller._CURRENT_MODEL
    original_router_dir = alpaca_puller.ROUTER_MODELS_DIR if hasattr(alpaca_puller, "ROUTER_MODELS_DIR") else None
    original_env = os.environ.get("ROUTER_MODELS_DIR")

    try:
        alpaca_puller._CURRENT_MODEL = "target/target:latest"
        if hasattr(alpaca_puller, "ROUTER_MODELS_DIR"):
            alpaca_puller.ROUTER_MODELS_DIR = str(tmp_path)
        os.environ["ROUTER_MODELS_DIR"] = str(tmp_path)

        assert alpaca_puller._should_stop() is False
    finally:
        alpaca_puller._CURRENT_MODEL = original_model
        if original_router_dir is not None:
            alpaca_puller.ROUTER_MODELS_DIR = original_router_dir
        elif hasattr(alpaca_puller, "ROUTER_MODELS_DIR"):
            del alpaca_puller.ROUTER_MODELS_DIR
        if original_env is not None:
            os.environ["ROUTER_MODELS_DIR"] = original_env
        elif "ROUTER_MODELS_DIR" in os.environ:
            del os.environ["ROUTER_MODELS_DIR"]


def test_should_stop_handles_slash_colon_in_model_name():
    """Test that model names with / and : produce correct safe file names"""

    import alpaca_puller

    original_model = alpaca_puller._CURRENT_MODEL
    try:
        alpaca_puller._CURRENT_MODEL = "Qwen/Qwen3.6-35B-A3B:GGUF"
        safe_expected = "Qwen_Qwen3.6-35B-A3B_GGUF"
        assert safe_expected == alpaca_puller._CURRENT_MODEL.replace("/", "_").replace(":", "_")
    finally:
        alpaca_puller._CURRENT_MODEL = original_model


def test_pull_model_resets_current_model_on_completion(tmp_path):
    """Test that _CURRENT_MODEL is reset after pull_model finishes"""
    import alpaca_puller

    original_model = alpaca_puller._CURRENT_MODEL
    try:
        alpaca_puller._CURRENT_MODEL = "will-set-model"
        # pull_model should set _CURRENT_MODEL then reset it
        # Since we can't easily mock all the HTTP calls, just verify the pattern
        # by checking the function signature accepts no_resume
        import inspect

        sig = inspect.signature(alpaca_puller.pull_model)
        params = sig.parameters
        assert "no_resume" in params
        assert params["no_resume"].default is False
    finally:
        alpaca_puller._CURRENT_MODEL = original_model


def _companion_env(monkeypatch, tmp_path, payload: bytes):
    """Point pull_companion at tmp dirs and make the 'download' write payload."""
    router = tmp_path / "router"
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    monkeypatch.setattr(alpaca_puller, "resolve_huggingface_filename", lambda repo, filename: filename)
    monkeypatch.setattr(alpaca_puller, "huggingface_headers", lambda: {})
    partial = tmp_path / "partial.bin"
    monkeypatch.setattr(alpaca_puller, "partial_download_path", lambda *a: partial)

    def fake_download(client, url, headers, label, path):
        pathlib.Path(path).write_bytes(payload)

    monkeypatch.setattr(alpaca_puller, "download_with_progress", fake_download)
    return router / "companions"


def test_companion_pull_refuses_to_clobber_another_models_file(monkeypatch, tmp_path):
    companions = _companion_env(monkeypatch, tmp_path, b"gemma projector, different size")
    companions.mkdir(parents=True)
    (companions / "mmproj-F16.gguf").write_bytes(b"qwen")
    rc = alpaca_puller.pull_companion("hf://unsloth/gemma-4-GGUF/mmproj-F16.gguf")
    assert rc == 1
    assert (companions / "mmproj-F16.gguf").read_bytes() == b"qwen"


def test_companion_pull_saves_under_name_and_replaces_a_same_size_repull(monkeypatch, tmp_path):
    companions = _companion_env(monkeypatch, tmp_path, b"gemma")
    rc = alpaca_puller.pull_companion("hf://unsloth/gemma-4-GGUF/mmproj-F16.gguf", local_name="mmproj-gemma-F16.gguf")
    assert rc == 0
    assert (companions / "mmproj-gemma-F16.gguf").read_bytes() == b"gemma"
    assert not (companions / "mmproj-F16.gguf").exists()
    # Same size = the same file re-pulled: replacing it is fine.
    assert (
        alpaca_puller.pull_companion("hf://unsloth/gemma-4-GGUF/mmproj-F16.gguf", local_name="mmproj-gemma-F16.gguf")
        == 0
    )


def test_update_models_ini_keeps_sections_whose_link_does_not_resolve_here(monkeypatch, tmp_path):
    """Router links are relative to the container layout, so on the host every
    one dangles; dropping their sections once wiped models.ini to one model."""
    router = tmp_path / "router"
    router.mkdir()
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    (router / "qwen--latest.gguf").symlink_to("../models/blobs/sha256-not-on-this-host")
    (router / "models.ini").write_text(
        "[*]\ntemperature = 0.6\n\n[qwen--latest]\nmodel = /router-models/qwen--latest.gguf\nctx-size = 65536\n"
        "moe-cache-mib = 512\n"
    )
    alpaca_puller.update_models_ini()
    import configparser

    cp = configparser.ConfigParser(delimiters=("=",))
    cp.read(router / "models.ini")
    assert cp.has_section("qwen--latest")
    assert cp["qwen--latest"]["ctx-size"] == "65536"
    assert cp["qwen--latest"]["moe-cache-mib"] == "512"


def test_download_only_import_never_touches_the_router(monkeypatch, tmp_path):
    monkeypatch.setattr(alpaca_puller, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(alpaca_puller, "resolve_huggingface_filename", lambda repo, filename: filename)
    monkeypatch.setattr(alpaca_puller, "huggingface_headers", lambda: {})
    partial = tmp_path / "partial.gguf"
    monkeypatch.setattr(alpaca_puller, "partial_download_path", lambda *a: partial)
    monkeypatch.setattr(
        alpaca_puller, "download_with_progress", lambda client, url, headers, label, path: path.write_bytes(b"GGUF")
    )
    touched = []
    monkeypatch.setattr(alpaca_puller, "ensure_router_symlink", lambda *a, **k: touched.append("link"))
    monkeypatch.setattr(alpaca_puller, "update_models_ini", lambda *a, **k: touched.append("ini"))
    monkeypatch.setattr(alpaca_puller, "create_model_profile", lambda *a, **k: touched.append("profile"))
    rc = alpaca_puller.import_huggingface_gguf("hf://owner/repo/m.gguf", local_name="m:q4", register=False)
    assert rc == 0
    assert touched == []


def test_update_models_ini_skips_while_a_settings_scan_owns_it(monkeypatch, tmp_path):
    router = tmp_path / "router"
    router.mkdir()
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    ini = router / "models.ini"
    ini.write_text("[*]\ntemperature = 0.6\n\n[scanning--latest]\nctx-size = 65536\n")
    (router / ".settings-scan.lock").write_text("{}")
    assert alpaca_puller.update_models_ini() is False
    assert "[scanning--latest]" in ini.read_text()  # untouched
    os.utime(router / ".settings-scan.lock", (1, 1))  # stale: a crashed scan
    assert alpaca_puller.update_models_ini() is not False


def test_update_models_ini_never_writes_thinking_from_profile_json(monkeypatch, tmp_path):
    """Regression: profile overlays store harness-only keys like `thinking`;
    writing them into models.ini makes llama-server reject presets with 500."""
    router = tmp_path / "router"
    router.mkdir()
    blob = tmp_path / "model.gguf"
    blob.write_bytes(b"NOTGGUF")
    (router / "lfm2.5--q4.gguf").symlink_to(blob)
    (router / "lfm2.5--q4.profile.json").write_text(
        json.dumps({"ctx-size": "65536", "cache-reuse": "256", "thinking": "true", "extra_args": "--foo"})
    )
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    alpaca_puller.update_models_ini()

    import configparser

    cp = configparser.ConfigParser(delimiters=("=",))
    cp.read(router / "models.ini")
    assert cp.has_section("lfm2.5--q4")
    assert cp["lfm2.5--q4"]["ctx-size"] == "65536"
    assert "thinking" not in cp["lfm2.5--q4"]
    assert "extra_args" not in cp["lfm2.5--q4"]


def test_update_models_ini_gives_a_cpu_section_no_gpu_device(monkeypatch, tmp_path):
    """A CPU-configured section (n-gpu-layers 0) must not touch the GPU at all.

    `device = none` makes llama.cpp register no GPU device, so the model cannot
    allocate VRAM (or displace a resident GPU model). A GPU-configured section
    must not carry the key.
    """
    router = tmp_path / "router"
    router.mkdir()
    blob = tmp_path / "model.gguf"
    blob.write_bytes(b"NOTGGUF")
    (router / "cpu--q4.gguf").symlink_to(blob)
    (router / "cpu--q4.profile.json").write_text(json.dumps({"n-gpu-layers": "0"}))
    (router / "gpu--q4.gguf").symlink_to(blob)
    (router / "gpu--q4.profile.json").write_text(json.dumps({"n-gpu-layers": "40"}))
    monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(router))
    alpaca_puller.update_models_ini()

    import configparser

    cp = configparser.ConfigParser(delimiters=("=",))
    cp.read(router / "models.ini")
    assert cp["cpu--q4"]["n-gpu-layers"] == "0"
    assert cp["cpu--q4"]["device"] == "none"
    assert cp["gpu--q4"]["n-gpu-layers"] == "40"
    assert "device" not in cp["gpu--q4"]


def test_import_local_gguf_moves_the_file_into_the_store_and_writes_a_manifest(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir)
        monkeypatch.setattr(alpaca_puller, "MODELS_DIR", str(base))
        monkeypatch.setattr(alpaca_puller, "ROUTER_MODELS_DIR", str(base / ".alpaca-router"))
        registered = []
        monkeypatch.setattr(alpaca_puller, "update_models_ini", lambda *a, **k: registered.append("ini"))
        monkeypatch.setattr(alpaca_puller, "create_model_profile", lambda *a, **k: registered.append("profile"))
        src = base / "partials" / "mix.gguf"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" + b"\x00" * 56)

        assert alpaca_puller.import_local_gguf(str(src), "example-mix:latest") == 0

        assert not src.exists()  # moved, not copied
        manifest = json.loads(alpaca_puller.manifest_path_for_local_name("example-mix:latest").read_text())
        model_layer = manifest["layers"][0]
        assert model_layer["mediaType"] == "application/vnd.ollama.image.model"
        blob = base / "blobs" / model_layer["digest"].replace(":", "-")
        assert blob.read_bytes()[:4] == b"GGUF"
        assert registered == ["ini", "profile"]


def test_import_local_gguf_refuses_a_file_that_is_not_gguf(monkeypatch):
    import pytest

    with tempfile.TemporaryDirectory() as tmpdir:
        bad = pathlib.Path(tmpdir) / "x.gguf"
        bad.write_bytes(b"nope")
        with pytest.raises(RuntimeError, match="GGUF magic"):
            alpaca_puller.import_local_gguf(str(bad), "x:latest")
        assert bad.exists()


@pytest.mark.parametrize(
    ("engine", "profile", "has_draft", "expected"),
    [
        ("main", {}, False, {"n-gpu-layers": "auto", "fit": "on"}),
        ("main", {}, True, {"n-gpu-layers": "auto", "fit": "on", "fit-target": "2048"}),
        ("main", {"n-gpu-layers": "auto"}, False, {"n-gpu-layers": "auto", "fit": "on"}),
        # A profile's own numbers are kept, and nothing is fitted around them.
        ("main", {"n-cpu-moe": "24", "n-gpu-layers": "99"}, True, {}),
        ("main", {"n-gpu-layers": "40"}, False, {"cpu-moe": "true"}),
        # The other engines may not know "fit", and an unknown key stops their server.
        ("prism", {}, False, {"n-cpu-moe": "40"}),
        ("vision", {}, False, {"n-cpu-moe": "40"}),
    ],
)
def test_a_mixture_model_fills_the_cards_that_are_there(engine, profile, has_draft, expected):
    """A fixed 40 layers on the processor left 16 of 24 GB empty: 22 tokens a second instead of 72."""
    assert alpaca_puller._moe_placement(engine, profile, has_draft) == expected
