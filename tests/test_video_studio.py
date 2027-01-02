"""Hermetic tests for the Video Studio feature.

Covers:
  - sd-entrypoint.sh video+audio companion flag generation
  - alpaca-proxy.py /v1/videos/* routes (generation, models, capabilities)
  - web/app.py /api/video/* routes and Video Studio UI markup
  - No live GPU or network sockets - the proxy module is loaded from disk and
    every upstream call is mocked.

The proxy lives in ``alpaca-proxy.py`` (a hyphen, so it is not importable as
``alpaca_proxy``); it is loaded here with importlib under the alias the tests
use. The web layer imports flask; those tests are skipped when flask is
not installed (pytest.importorskip).
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import image_loras

_LORA_HEADER = json.dumps({"blocks.0.lora_A.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
_LORA_FILE = len(_LORA_HEADER).to_bytes(8, "little") + _LORA_HEADER + b"\0\0"

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Load alpaca-proxy.py as a module (hyphenated filename needs importlib)
# ---------------------------------------------------------------------------


def _load_proxy_module():
    spec = importlib.util.spec_from_file_location("alpaca_proxy", REPO_ROOT / "alpaca-proxy.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["alpaca_proxy"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def proxy():
    return _load_proxy_module()


@pytest.fixture()
def proxy_client(proxy):
    from fastapi.testclient import TestClient

    return TestClient(proxy.app)


# ---------------------------------------------------------------------------
# 1. sd-entrypoint.sh video+audio companion flag generation
# ---------------------------------------------------------------------------

ENTRYPOINT = (REPO_ROOT / "sd-entrypoint.sh").read_text(encoding="utf-8")


def test_sd_entrypoint_reads_video_audio_companion_fields():
    """The entrypoint reads the video+audio companion fields from the active model config."""
    for field in ("audio_vae_path", "audio_encoder", "embeddings_connectors"):
        assert field in ENTRYPOINT, f"sd-entrypoint.sh never reads {field!r} from the model config"


def test_sd_entrypoint_passes_video_audio_flags_to_the_binary():
    """Each companion field becomes its sd-server flag on the command line."""
    assert 'CMD+=("--audio-vae" "$AUDIO_VAE_PATH")' in ENTRYPOINT
    assert 'CMD+=("--audio-encoder" "$AUDIO_ENCODER")' in ENTRYPOINT
    assert 'CMD+=("--embeddings-connectors" "$EMBEDDINGS_CONNECTORS")' in ENTRYPOINT


def test_sd_entrypoint_audio_flag_parsing_roundtrip(tmp_path):
    """Drive the real sd-entrypoint.sh and confirm it builds the audio companion flags."""
    import os
    import subprocess

    # Create real placeholder files so the entrypoint's existence checks pass.
    model_file = tmp_path / "test.gguf"
    model_file.write_bytes(b"fake")
    audio_vae_file = tmp_path / "audio_vae.gguf"
    audio_vae_file.write_bytes(b"fake")

    profile = {
        "model_path": str(model_file),
        "audio_vae_path": str(audio_vae_file),
        "audio_encoder": "musegen",
        "embeddings_connectors": "qwen2_vl",
    }
    config_path = tmp_path / "sd_active_model.json"
    config_path.write_text(json.dumps(profile), encoding="utf-8")

    # Fake sd-server binary: exits 0 and reports no devices (so no extra backend flags).
    fake_bin = tmp_path / "sd-server"
    fake_bin.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--list-devices" ]; then exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    # Run the real entrypoint script, but intercept only the binary resolution and
    # the final exec so we can capture the CMD array it built. All parsing and flag
    # construction logic comes from the real sd-entrypoint.sh.
    real_script = (REPO_ROOT / "sd-entrypoint.sh").read_text(encoding="utf-8")
    harness = real_script
    # Allow test to supply CONFIG_FILE and router dir without touching host paths.
    harness = harness.replace(
        'CONFIG_FILE="/router-models/sd_active_model.json"',
        'CONFIG_FILE="${CONFIG_FILE:-/router-models/sd_active_model.json}"',
        1,
    )
    harness = harness.replace(
        "mkdir -p /router-models/companions/lora /models/companions 2>/dev/null || true\n"
        "chmod -R 777 /router-models /models 2>/dev/null || true",
        'ROUTER_MODELS_DIR="${ROUTER_MODELS_DIR:-/router-models}"\n'
        'MODELS_DIR="${MODELS_DIR:-/models}"\n'
        'mkdir -p "$ROUTER_MODELS_DIR/companions/lora" "$MODELS_DIR/companions" 2>/dev/null || true\n'
        'chmod -R 777 "$ROUTER_MODELS_DIR" "$MODELS_DIR" 2>/dev/null || true',
        1,
    )
    # Allow a test-supplied binary to bypass hardware/build discovery.
    harness = harness.replace(
        'BINARY_PATH="$BUILD_DIR/bin/sd-server"',
        'BINARY_PATH="$BUILD_DIR/bin/sd-server"\n'
        'if [ -n "${SD_TEST_BINARY:-}" ] && [ -x "${SD_TEST_BINARY}" ]; then BINARY_PATH="$SD_TEST_BINARY"; SD_TEST_MODE=1; fi',
        1,
    )
    harness = harness.replace(
        'if [ -x "/sd.cpp/bin/sd-server" ]; then',
        'if [ -n "${SD_TEST_MODE:-}" ]; then\n'
        '    echo "[sd-entrypoint] Using test binary at $BINARY_PATH. Skipping compilation."\n'
        'elif [ -x "/sd.cpp/bin/sd-server" ]; then',
        1,
    )
    # Capture the CMD array instead of executing the server.
    harness = harness.replace(
        '# Run sd-server in the foreground but trap its exit so a failed model load\n'
        '# (e.g. incompatible GGUF) drops the container into an idle loop instead of\n'
        '# exiting and crash-looping under `restart: always`.\n'
        'set +e\n'
        '"${CMD[@]}" &\n'
        'SD_PID=$!\n'
        'wait "$SD_PID"\n'
        'SD_RC=$?\n'
        'set -e\n'
        'if [ "$SD_RC" -ne 0 ]; then\n'
        '    echo "[sd-entrypoint] sd-server exited with code $SD_RC. Entering idle loop (model may be incompatible or missing)."\n'
        '    idle 30\n'
        'fi',
        'if [ -n "${SD_TEST_CMD_OUT:-}" ]; then printf \'%s\\n\' "${CMD[@]}" > "$SD_TEST_CMD_OUT"; exit 0; fi\n'
        'set +e\n'
        '"${CMD[@]}" &\n'
        'SD_PID=$!\n'
        'wait "$SD_PID"\n'
        'SD_RC=$?\n'
        'set -e\n'
        'if [ "$SD_RC" -ne 0 ]; then\n'
        '    echo "[sd-entrypoint] sd-server exited with code $SD_RC. Entering idle loop (model may be incompatible or missing)."\n'
        '    idle 30\n'
        'fi',
        1,
    )

    harness_path = tmp_path / "sd-entrypoint-harness.sh"
    harness_path.write_text(harness, encoding="utf-8")
    harness_path.chmod(0o755)

    cmd_out = tmp_path / "cmd.txt"
    router_dir = tmp_path / "router-models"
    models_dir = tmp_path / "models"
    router_dir.mkdir()
    models_dir.mkdir()
    env = os.environ.copy()
    env.update(
        {
            "CONFIG_FILE": str(config_path),
            "ROUTER_MODELS_DIR": str(router_dir),
            "MODELS_DIR": str(models_dir),
            "SD_TEST_BINARY": str(fake_bin),
            "SD_TEST_CMD_OUT": str(cmd_out),
            # Prevent host-side side effects from the real script.
            "SD_CPU_THREADS": "2",
        }
    )
    result = subprocess.run(
        ["bash", str(harness_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, f"entrypoint failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert cmd_out.exists(), f"CMD was not captured.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    cmd_lines = cmd_out.read_text(encoding="utf-8").splitlines()
    # Confirm the real script parsed the config and built the audio flags.
    assert "--audio-vae" in cmd_lines
    assert cmd_lines[cmd_lines.index("--audio-vae") + 1] == str(audio_vae_file)
    assert "--audio-encoder" in cmd_lines
    assert cmd_lines[cmd_lines.index("--audio-encoder") + 1] == "musegen"
    assert "--embeddings-connectors" in cmd_lines
    assert cmd_lines[cmd_lines.index("--embeddings-connectors") + 1] == "qwen2_vl"
    # The model path from config is also threaded through.
    assert str(model_file) in cmd_lines


def test_sd_entrypoint_keeps_multi_gpu_backend_default():
    """Video models must not be pinned to one card: the all-devices backend stays."""
    assert "--backend diffusion=$all,te=$te_part,vae=$largest" in ENTRYPOINT
    assert "te_part=$all" in ENTRYPOINT


def test_sd_entrypoint_places_text_encoder_on_cpu_when_profile_asks(tmp_path):
    """A profile te_device=cpu moves the text reader out of the cards entirely."""
    model_file = tmp_path / "video.gguf"
    model_file.write_bytes(b"fake")
    config_path = tmp_path / "sd_active_model.json"
    config_path.write_text(json.dumps({"model_path": str(model_file), "te_device": "cpu"}), encoding="utf-8")
    import subprocess

    # Two fake cards with memory, newest design first ordering: 4060 then P100.
    fake_bin = tmp_path / "sd-server"
    fake_bin.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--list-devices" ]; then\n'
        '    echo "ggml_cuda_init: found 2 CUDA devices (Total VRAM: 23563 MiB):"\n'
        '    echo "  Device 0: Tesla P100-PCIE-16GB, compute capability 6.0, VMM: yes, VRAM: 15872 MiB"\n'
        '    echo "  Device 1: NVIDIA GeForce RTX 4060, compute capability 8.9, VMM: yes, VRAM: 7691 MiB"\n'
        "    printf 'CUDA0\\tTesla P100-PCIE-16GB\\n'\n"
        "    printf 'CUDA1\\tNVIDIA GeForce RTX 4060\\n'\n"
        "    exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    real_script = (REPO_ROOT / "sd-entrypoint.sh").read_text(encoding="utf-8")
    harness = real_script.replace('CONFIG_FILE="/router-models/sd_active_model.json"', 'CONFIG_FILE="${CONFIG_FILE:-/router-models/sd_active_model.json}"', 1)
    harness = harness.replace('BINARY_PATH="$BUILD_DIR/bin/sd-server"', 'BINARY_PATH="$BUILD_DIR/bin/sd-server"\nif [ -n "${SD_TEST_BINARY:-}" ] && [ -x "${SD_TEST_BINARY}" ]; then BINARY_PATH="$SD_TEST_BINARY"; SD_TEST_MODE=1; fi', 1)
    harness = harness.replace('if [ -x "/sd.cpp/bin/sd-server" ]; then', 'if [ -n "${SD_TEST_MODE:-}" ]; then\n    echo "[sd-entrypoint] Using test binary at $BINARY_PATH. Skipping compilation."\nelif [ -x "/sd.cpp/bin/sd-server" ]; then', 1)
    harness = harness.replace(
        "# Run sd-server in the foreground but trap its exit so a failed model load\n# (e.g. incompatible GGUF) drops the container into an idle loop instead of\n# exiting and crash-looping under `restart: always`.\nset +e\n",
        'if [ -n "${SD_TEST_CMD_OUT:-}" ]; then printf \'%s\\n\' "${CMD[@]}" > "$SD_TEST_CMD_OUT"; exit 0; fi\nset +e\n',
        1,
    )
    harness_path = tmp_path / "entrypoint-te-cpu.sh"
    harness_path.write_text(harness, encoding="utf-8")
    harness_path.chmod(0o755)

    cmd_out = tmp_path / "cmd.txt"
    env = os.environ.copy()
    env.update(
        {
            "CONFIG_FILE": str(config_path),
            "ROUTER_MODELS_DIR": str(tmp_path / "router-models"),
            "MODELS_DIR": str(tmp_path / "models"),
            "SD_TEST_BINARY": str(fake_bin),
            "SD_TEST_CMD_OUT": str(cmd_out),
            "SD_CPU_THREADS": "2",
        }
    )
    result = subprocess.run(["bash", str(harness_path)], capture_output=True, text=True, env=env, timeout=30)
    assert result.returncode == 0, f"entrypoint failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    cmd_lines = cmd_out.read_text(encoding="utf-8").splitlines()
    # The entrypoint adds the backend as separate words: the value follows the flag.
    assert "--backend" in cmd_lines
    assert cmd_lines[cmd_lines.index("--backend") + 1] == "diffusion=CUDA1&CUDA0,te=cpu,vae=CUDA0"
    assert "--params-backend" in cmd_lines
    assert cmd_lines[cmd_lines.index("--params-backend") + 1] == "te=cpu"


def test_sd_entrypoint_keeps_text_encoder_on_cards_by_default(tmp_path):
    """Without te_device the text reader stays on the cards (existing behavior)."""
    import subprocess

    model_file = tmp_path / "video.gguf"
    model_file.write_bytes(b"fake")
    config_path = tmp_path / "sd_active_model.json"
    config_path.write_text(json.dumps({"model_path": str(model_file)}), encoding="utf-8")

    fake_bin = tmp_path / "sd-server"
    fake_bin.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--list-devices" ]; then\n'
        '    echo "ggml_cuda_init: found 2 CUDA devices (Total VRAM: 23563 MiB):"\n'
        '    echo "  Device 0: Tesla P100-PCIE-16GB, compute capability 6.0, VMM: yes, VRAM: 15872 MiB"\n'
        '    echo "  Device 1: NVIDIA GeForce RTX 4060, compute capability 8.9, VMM: yes, VRAM: 7691 MiB"\n'
        "    printf 'CUDA0\\tTesla P100-PCIE-16GB\\n'\n"
        "    printf 'CUDA1\\tNVIDIA GeForce RTX 4060\\n'\n"
        "    exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    real_script = (REPO_ROOT / "sd-entrypoint.sh").read_text(encoding="utf-8")
    harness = real_script.replace('CONFIG_FILE="/router-models/sd_active_model.json"', 'CONFIG_FILE="${CONFIG_FILE:-/router-models/sd_active_model.json}"', 1)
    harness = harness.replace('BINARY_PATH="$BUILD_DIR/bin/sd-server"', 'BINARY_PATH="$BUILD_DIR/bin/sd-server"\nif [ -n "${SD_TEST_BINARY:-}" ] && [ -x "${SD_TEST_BINARY}" ]; then BINARY_PATH="$SD_TEST_BINARY"; SD_TEST_MODE=1; fi', 1)
    harness = harness.replace('if [ -x "/sd.cpp/bin/sd-server" ]; then', 'if [ -n "${SD_TEST_MODE:-}" ]; then\n    echo "[sd-entrypoint] Using test binary at $BINARY_PATH. Skipping compilation."\nelif [ -x "/sd.cpp/bin/sd-server" ]; then', 1)
    harness = harness.replace(
        "# Run sd-server in the foreground but trap its exit so a failed model load\n# (e.g. incompatible GGUF) drops the container into an idle loop instead of\n# exiting and crash-looping under `restart: always`.\nset +e\n",
        'if [ -n "${SD_TEST_CMD_OUT:-}" ]; then printf \'%s\\n\' "${CMD[@]}" > "$SD_TEST_CMD_OUT"; exit 0; fi\nset +e\n',
        1,
    )
    harness_path = tmp_path / "entrypoint-te-cards.sh"
    harness_path.write_text(harness, encoding="utf-8")
    harness_path.chmod(0o755)

    cmd_out = tmp_path / "cmd.txt"
    env = os.environ.copy()
    env.update(
        {
            "CONFIG_FILE": str(config_path),
            "ROUTER_MODELS_DIR": str(tmp_path / "router-models"),
            "MODELS_DIR": str(tmp_path / "models"),
            "SD_TEST_BINARY": str(fake_bin),
            "SD_TEST_CMD_OUT": str(cmd_out),
            "SD_CPU_THREADS": "2",
        }
    )
    result = subprocess.run(["bash", str(harness_path)], capture_output=True, text=True, env=env, timeout=30)
    assert result.returncode == 0, f"entrypoint failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    cmd_lines = cmd_out.read_text(encoding="utf-8").splitlines()
    assert "--backend" in cmd_lines
    assert cmd_lines[cmd_lines.index("--backend") + 1] == "diffusion=CUDA1&CUDA0,te=CUDA1&CUDA0,vae=CUDA0"


def _run_entrypoint_with_config(tmp_path, config, harness_name):
    """Shared entrypoint harness: fake two-card device list, capture the cmd."""
    import subprocess

    model_file = tmp_path / "video.gguf"
    model_file.write_bytes(b"fake")
    payload = {"model_path": str(model_file)}
    payload.update(config)
    config_path = tmp_path / "sd_active_model.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    fake_bin = tmp_path / "sd-server"
    fake_bin.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--list-devices" ]; then\n'
        '    echo "ggml_cuda_init: found 2 CUDA devices (Total VRAM: 23563 MiB):"\n'
        '    echo "  Device 0: Tesla P100-PCIE-16GB, compute capability 6.0, VMM: yes, VRAM: 15872 MiB"\n'
        '    echo "  Device 1: NVIDIA GeForce RTX 4060, compute capability 8.9, VMM: yes, VRAM: 7691 MiB"\n'
        "    printf 'CUDA0\\tTesla P100-PCIE-16GB\\n'\n"
        "    printf 'CUDA1\\tNVIDIA GeForce RTX 4060\\n'\n"
        "    exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    real_script = (REPO_ROOT / "sd-entrypoint.sh").read_text(encoding="utf-8")
    harness = real_script.replace('CONFIG_FILE="/router-models/sd_active_model.json"', 'CONFIG_FILE="${CONFIG_FILE:-/router-models/sd_active_model.json}"', 1)
    harness = harness.replace('BINARY_PATH="$BUILD_DIR/bin/sd-server"', 'BINARY_PATH="$BUILD_DIR/bin/sd-server"\nif [ -n "${SD_TEST_BINARY:-}" ] && [ -x "${SD_TEST_BINARY}" ]; then BINARY_PATH="$SD_TEST_BINARY"; SD_TEST_MODE=1; fi', 1)
    harness = harness.replace('if [ -x "/sd.cpp/bin/sd-server" ]; then', 'if [ -n "${SD_TEST_MODE:-}" ]; then\n    echo "[sd-entrypoint] Using test binary at $BINARY_PATH. Skipping compilation."\nelif [ -x "/sd.cpp/bin/sd-server" ]; then', 1)
    harness = harness.replace(
        "# Run sd-server in the foreground but trap its exit so a failed model load\n# (e.g. incompatible GGUF) drops the container into an idle loop instead of\n# exiting and crash-looping under `restart: always`.\nset +e\n",
        'if [ -n "${SD_TEST_CMD_OUT:-}" ]; then printf \'%s\\n\' "${CMD[@]}" > "$SD_TEST_CMD_OUT"; exit 0; fi\nset +e\n',
        1,
    )
    harness_path = tmp_path / harness_name
    harness_path.write_text(harness, encoding="utf-8")
    harness_path.chmod(0o755)
    cmd_out = tmp_path / "cmd.txt"
    env = os.environ.copy()
    env.update(
        {
            "CONFIG_FILE": str(config_path),
            "ROUTER_MODELS_DIR": str(tmp_path / "router-models"),
            "MODELS_DIR": str(tmp_path / "models"),
            "SD_TEST_BINARY": str(fake_bin),
            "SD_TEST_CMD_OUT": str(cmd_out),
            "SD_CPU_THREADS": "2",
        }
    )
    result = subprocess.run(["bash", str(harness_path)], capture_output=True, text=True, env=env, timeout=30)
    assert result.returncode == 0, f"entrypoint failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    return cmd_out.read_text(encoding="utf-8").splitlines()


def test_sd_entrypoint_offloads_weights_when_profile_asks(tmp_path):
    """A profile offload_to_cpu=1 streams the weights from RAM (upstream LTX guidance)."""
    cmd_lines = _run_entrypoint_with_config(tmp_path, {"offload_to_cpu": "1"}, "entrypoint-offload.sh")
    assert "--offload-to-cpu" in cmd_lines


def test_sd_entrypoint_keeps_weights_on_cards_by_default(tmp_path):
    """Without offload_to_cpu the weights stay resident on the cards."""
    cmd_lines = _run_entrypoint_with_config(tmp_path, {}, "entrypoint-resident.sh")
    assert "--offload-to-cpu" not in cmd_lines


def test_sd_entrypoint_names_the_card_a_profile_asks_for(tmp_path):
    """A profile cards override replaces the computed multi-card split."""
    cmd_lines = _run_entrypoint_with_config(tmp_path, {"cards": "CUDA0"}, "entrypoint-one-card.sh")
    backend = cmd_lines[cmd_lines.index("--backend") + 1]
    assert backend == "diffusion=CUDA0,te=CUDA0,vae=CUDA0"


def test_sd_entrypoint_names_the_card_and_moves_the_text_reader(tmp_path):
    """cards override plus te_device=cpu keeps the named card for drawing."""
    cmd_lines = _run_entrypoint_with_config(
        tmp_path, {"cards": "CUDA0", "te_device": "cpu"}, "entrypoint-one-card-cpu.sh"
    )
    backend = cmd_lines[cmd_lines.index("--backend") + 1]
    assert backend == "diffusion=CUDA0,te=cpu,vae=CUDA0"


def test_sd_entrypoint_streams_when_a_profile_selects_auto(tmp_path):
    """cards=AUTO emits no placement at all: the engine places and streams."""
    cmd_lines = _run_entrypoint_with_config(
        tmp_path, {"cards": "auto", "extra_args": "--offload-to-cpu"}, "entrypoint-auto.sh"
    )
    assert "--backend" not in cmd_lines
    assert "--offload-to-cpu" in cmd_lines


def test_sd_entrypoint_keeps_the_computed_split_without_cards(tmp_path):
    """Without a cards override the launcher still splits across every card."""
    cmd_lines = _run_entrypoint_with_config(tmp_path, {}, "entrypoint-split.sh")
    backend = cmd_lines[cmd_lines.index("--backend") + 1]
    assert backend == "diffusion=CUDA1&CUDA0,te=CUDA1&CUDA0,vae=CUDA0"


# ---------------------------------------------------------------------------
# 2. Native video parameter handling (pure functions in alpaca-proxy.py)
# ---------------------------------------------------------------------------


def test_extract_sd_video_native_params_coerces_and_nests(proxy):
    native = proxy.extract_sd_video_native_params(
        {
            "prompt": "a cat walking",
            "frames": "30",
            "fps": "8",
            "seed": "1337",
            "temporal_tiling": "2",
            "steps": 25,
            "sampler": "euler_a",
            "negative_prompt": "blurry",
            "output_format": "gif",
        }
    )
    assert native["frames"] == 30
    assert native["fps"] == 8
    assert native["seed"] == 1337
    assert native["temporal_tiling"] == 2
    assert native["sample_params"]["sample_steps"] == 25
    assert native["sample_params"]["sample_method"] == "euler_a"
    assert native["negative_prompt"] == "blurry"
    assert native["output_format"] == "gif"


def test_extract_sd_video_native_params_skips_empty_and_bad(proxy):
    native = proxy.extract_sd_video_native_params({"seed": "", "frames": None, "fps": "abc", "prompt": "x"})
    assert native == {}


def test_apply_sd_video_native_params_embeds_and_preserves(proxy):
    prompt = proxy.apply_sd_video_native_params("a cat walking", {"sample_params": {"sample_steps": 30}})
    assert prompt.startswith("a cat walking")
    assert "<sd_cpp_extra_args>" in prompt
    block = json.loads(prompt.split("<sd_cpp_extra_args>")[1].split("</sd_cpp_extra_args>")[0])
    assert block["sample_params"]["sample_steps"] == 30

    # An existing explicit block wins on conflicts and is not duplicated.
    prompt2 = proxy.apply_sd_video_native_params("walk<sd_cpp_extra_args>{\"seed\":7}</sd_cpp_extra_args>", {"seed": 9})
    assert prompt2.count("<sd_cpp_extra_args>") == 1
    block2 = json.loads(prompt2.split("<sd_cpp_extra_args>")[1].split("</sd_cpp_extra_args>")[0])
    assert block2["seed"] == 7


# ---------------------------------------------------------------------------
# 3. Proxy /v1/videos/* routes (hermetic: mocked client_sd_httpx, no sd-server)
# ---------------------------------------------------------------------------


def _mock_sd_client(proxy, monkeypatch, post_response=None, post_status=200, caps=None, job_response=None):
    client = MagicMock()

    async def _get(url, **kwargs):
        if url.endswith("/sdcpp/v1/capabilities") and caps is not None:
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = caps
            return resp
        if "/sdcpp/v1/jobs/" in url:
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = job_response if job_response is not None else post_response
            return resp
        raise RuntimeError("no sd-server in tests")

    async def _post(url, **kwargs):
        resp = MagicMock()
        resp.status_code = post_status
        if post_status >= 400:
            resp.text = "upstream failure"
        else:
            resp.json.return_value = post_response
        return resp

    client.get = AsyncMock(side_effect=_get)
    client.post = AsyncMock(side_effect=_post)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)
    return client


@pytest.fixture()
def stub_sd_load(proxy, monkeypatch):
    """Skip the real model load / request bookkeeping in generation tests."""

    async def _noop(*args, **kwargs):
        return None

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", _noop)
    monkeypatch.setattr(proxy, "let_people_go_first", _noop)
    monkeypatch.setattr(proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())


def test_list_video_models_returns_data(proxy_client, proxy, monkeypatch):
    client = _mock_sd_client(proxy, monkeypatch, post_response={"data": [{"id": "test-model"}]})

    async def _get_models(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": [{"id": "ltx-2", "object": "model"}]}
        return resp

    client.get = AsyncMock(side_effect=_get_models)
    resp = proxy_client.get("/v1/videos/models")
    assert resp.status_code == 200
    data = resp.json()
    assert "data" in data
    assert data["data"][0]["id"] == "ltx-2"


def test_list_video_models_capabilities_without_data_returns_video_list(proxy_client, proxy, monkeypatch):
    client = _mock_sd_client(proxy, monkeypatch, post_response={"data": []})

    async def _caps(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"current_mode": "video", "model": "ltx"}
        return resp

    client.get = AsyncMock(side_effect=_caps)
    monkeypatch.setattr(
        proxy,
        "iter_all_sd_models",
        lambda: [
            ("ltx-2.5-22b-distilled--q4_k_m", "blob-ltx", {"media_type": "video", "video_family": "ltx2"}),
            ("qwen-image-edit", "blob-image", {"media_type": "image"}),
        ],
    )
    resp = proxy_client.get("/v1/videos/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["current_mode"] == "video"
    assert [entry["id"] for entry in body["data"]] == ["ltx-2.5-22b-distilled--q4_k_m"]


def test_get_video_capabilities_native(proxy_client, proxy, monkeypatch):
    _mock_sd_client(
        proxy,
        monkeypatch,
        caps={"output_formats": ["video", "gif"], "max_frames": 240, "temporal_tiling": True},
    )
    resp = proxy_client.get("/v1/videos/capabilities")
    assert resp.status_code == 200
    data = resp.json()
    assert data["native"] is True
    assert "video" in data["output_formats"]
    assert "gif" in data["output_formats"]


def test_get_video_capabilities_unavailable_is_503(proxy_client, proxy, monkeypatch):
    _mock_sd_client(proxy, monkeypatch, caps=None)
    resp = proxy_client.get("/v1/videos/capabilities")
    assert resp.status_code == 503
    assert resp.json()["native"] is False


@pytest.mark.parametrize("output_format", ["video", "gif"])
def test_generate_video_forwards_payload_and_format(proxy_client, proxy, monkeypatch, stub_sd_load, output_format):
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-123", "object": "video", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2",
            "prompt": "a person walking",
            "output_format": output_format,
            "frames": 30,
            "fps": 8,
            "size": "512x512",
            "seed": 1337,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["data"][0]["b64_json"] == "fake"

    call = client.post.call_args
    # The native sd.cpp job endpoint; sd-server has no OpenAI-shaped video route.
    assert call.args[0].endswith("/sdcpp/v1/vid_gen")
    forwarded = call.kwargs["json"]
    # sd-server rejects string "model" with 400 invalid_model_config; model is already loaded.
    assert "model" not in forwarded
    assert "output_format" not in forwarded
    assert forwarded["width"] == 512
    assert forwarded["height"] == 512
    # LTX-2.x snaps frames to 8*k+1 (30 -> 33) and keeps prompt free of <sd_cpp_extra_args> text.
    assert forwarded["video_frames"] == 33
    assert forwarded["fps"] == 8
    assert forwarded["seed"] == 1337
    assert forwarded["prompt"] == "a person walking"
    assert "<sd_cpp_extra_args>" not in forwarded["prompt"]


def test_generate_video_polls_native_job(proxy_client, proxy, monkeypatch, stub_sd_load):
    """A queued job is followed at /sdcpp/v1/jobs/{id} until it completes."""
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "job-9", "status": "queued"},
        job_response={"id": "job-9", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post("/v1/videos/generations", json={"model": "m", "prompt": "x"})
    assert resp.status_code == 200
    assert resp.json()["data"][0]["b64_json"] == "fake"
    # The submit went to vid_gen and the job was polled by id.
    assert client.post.call_args.args[0].endswith("/sdcpp/v1/vid_gen")
    polled = [call.args[0] for call in client.get.call_args_list if "/sdcpp/v1/jobs/" in call.args[0]]
    assert polled and polled[0].endswith("/sdcpp/v1/jobs/job-9")


def test_generate_video_forwards_reference_and_keyframe_inputs(proxy_client, proxy, monkeypatch, stub_sd_load):
    """Ordered keyframes become adjacent init_image/end_image pairs; refs and audio pass through."""
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    keyframes = [
        "data:image/png;base64,AAAA",
        "data:image/png;base64,BBBB",
        "data:image/png;base64,CCCC",
    ]
    payload = {
        "model": "wan2.2-i2v",
        "prompt": "the subject turns around",
        "ref_images": ["data:image/png;base64,DDDD"],
        "ref_audios": ["data:audio/wav;base64,EEEE"],
        "keyframes": keyframes,
        "output_format": "gif",
    }
    resp = proxy_client.post("/v1/videos/generations", json=payload)
    assert resp.status_code == 200
    # Three keyframes stitch into two adjacent-pair segments, one job each.
    assert client.post.call_count == 2
    first, second = (call.kwargs["json"] for call in client.post.call_args_list)
    assert first["init_image"] == keyframes[0]
    assert first["end_image"] == keyframes[1]
    assert second["init_image"] == keyframes[1]
    assert second["end_image"] == keyframes[2]
    # Identity references and reference audio ride along on every segment.
    for forwarded in (first, second):
        assert forwarded["ref_images"] == payload["ref_images"]
        assert forwarded["ref_audios"] == payload["ref_audios"]
        # The keyframe list itself is the stitch plan, never a native field.
        assert "keyframes" not in forwarded


def test_generate_video_single_init_end_pair_is_one_take(proxy_client, proxy, monkeypatch, stub_sd_load):
    """Without keyframes the init/end pair goes out as one job, untouched."""
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"url": "/tmp/v.mp4"}]},
    )
    payload = {
        "model": "wan2.2-flf2v",
        "prompt": "the subject turns around",
        "init_image": "data:image/png;base64,AAAA",
        "end_image": "data:image/png;base64,BBBB",
        "ref_audios": ["data:audio/wav;base64,CCCC"],
    }
    resp = proxy_client.post("/v1/videos/generations", json=payload)
    assert resp.status_code == 200
    assert client.post.call_count == 1
    forwarded = client.post.call_args.kwargs["json"]
    assert forwarded["init_image"] == payload["init_image"]
    assert forwarded["end_image"] == payload["end_image"]
    assert forwarded["ref_audios"] == payload["ref_audios"]


def test_generate_video_upstream_error_is_502(proxy_client, proxy, monkeypatch, stub_sd_load):
    _mock_sd_client(proxy, monkeypatch, post_status=500)
    resp = proxy_client.post("/v1/videos/generations", json={"model": "m", "prompt": "x"})
    assert resp.status_code == 502


def test_generate_video_releases_gpu_slot_afterwards(proxy_client, proxy, monkeypatch, stub_sd_load):
    """GPU arbitration: the sd execution lock and the request counter are released after a request."""
    _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post("/v1/videos/generations", json={"model": "m", "prompt": "x"})
    assert resp.status_code == 200
    assert not proxy.sd_execution_lock.locked()
    assert proxy.active_sd_requests == 0


def test_plan_motion_stitch_pairs_adjacent_keyframes(proxy):
    """N ordered keyframes become N-1 start->end segments, in order."""
    segments = proxy.plan_motion_stitch(["data:image/png;base64,AAAA", "data:image/png;base64,BBBB", "data:image/png;base64,CCCC"])
    assert len(segments) == 2
    assert segments[0]["init_image"] == "data:image/png;base64,AAAA"
    assert segments[0]["end_image"] == "data:image/png;base64,BBBB"
    assert segments[1]["init_image"] == "data:image/png;base64,BBBB"
    assert segments[1]["end_image"] == "data:image/png;base64,CCCC"
    # One keyframe (or none) is not a stitch: the caller falls back to init/end.
    assert proxy.plan_motion_stitch(["data:image/png;base64,AAAA"]) == []
    assert proxy.plan_motion_stitch([]) == []


def test_stitch_frame_lists_drops_boundary_duplicates(proxy):
    """Each clip repeats the previous clip's last frame; the seam frame is emitted once."""
    stitched = proxy.stitch_frame_lists([[1, 2, 3], [3, 4, 5], [5, 6]])
    assert stitched == [1, 2, 3, 4, 5, 6]
    # Empty and None clips contribute nothing and never break the chain.
    assert proxy.stitch_frame_lists([[], None, [1, 2]]) == [1, 2]
    assert proxy.stitch_frame_lists([]) == []


# ---------------------------------------------------------------------------
# 3b. Regression guards for review findings (fixup-round-2 points 1-6)
# ---------------------------------------------------------------------------


def test_leave_picture_server_defined_once_and_not_a_stub():
    """Review finding: a second pass-body _leave_picture_server shadowed the real GPU release.

    The stub must never come back: exactly one definition may exist, and it must
    actually unload the sd model instead of being a no-op callback.
    """
    import ast

    source = (REPO_ROOT / "alpaca-proxy.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    defs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)) and node.name == "_leave_picture_server"
    ]
    assert len(defs) == 1, f"expected exactly one _leave_picture_server, found {len(defs)}"
    body = defs[0].body
    assert not (len(body) == 1 and isinstance(body[0], ast.Pass)), "_leave_picture_server is a pass stub again"
    called = {
        node.func.id
        for node in ast.walk(defs[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_unload_sd_now" in called, "_leave_picture_server no longer releases the sd model"


def test_proxy_video_routes_use_native_sd_server_endpoints():
    """Review finding: the proxy posted to /v1/videos/generations on sd-server and never polled.

    Video submit and job polling must use the native /sdcpp/v1/* routes; the
    OpenAI-shaped /v1/videos/* paths exist only as the proxy's own API surface.
    """
    import re

    source = (REPO_ROOT / "alpaca-proxy.py").read_text(encoding="utf-8")
    # Native submit and job polling are present.
    assert 'f"{sd_url}/sdcpp/v1/vid_gen"' in source
    assert 'f"{sd_url}/sdcpp/v1/jobs/{job_id}"' in source
    # No outbound sd-server POST targets an OpenAI-shaped video route.
    outbound = re.findall(r'client_sd_httpx\.post\(\s*(f?"[^"]*")', source)
    assert outbound, "no client_sd_httpx.post call sites found; this guard is stale"
    for url in outbound:
        assert "/v1/videos" not in url, f"proxy posts to sd-server {url}; only native /sdcpp/v1/* video routes are valid"


def test_stitch_takes_gif_output_encodes_animated_gif(proxy, monkeypatch, tmp_path):
    """Review finding: GIF output was missing; output_format gif must encode one animated GIF.

    Several takes whose blobs are PNG frames stitch into a single frame list
    (boundary duplicates dropped) and encode into one animated GIF on disk.
    """
    import base64
    import io

    pytest.importorskip("PIL", reason="GIF stitching needs Pillow")
    from PIL import Image

    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    def _png_b64(color):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    takes = [
        ([{"b64_json": _png_b64((255, 0, 0))}], {"id": "take-1"}),
        ([{"b64_json": _png_b64((0, 255, 0))}], {"id": "take-2"}),
    ]
    result = proxy._stitch_takes(takes, "wan2.2-flf2v", "gif", 8)
    assert result["stitched"] is True
    assert result["segments"] == 2
    item = result["data"][0]
    assert item["mime"] == "image/gif"
    raw = base64.b64decode(item["b64_json"])
    assert raw.startswith(b"GIF8")
    # The clip is saved in the clips directory and is a genuine two-frame GIF.
    saved = tmp_path / "video_clips" / item["filename"]
    assert saved.is_file()
    with Image.open(saved) as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 2


def test_stitch_takes_video_requires_ffmpeg(proxy, monkeypatch, tmp_path):
    """Point 6: video stitch must fail clearly when ffmpeg is missing, not return a GIF."""
    import base64
    import io

    pytest.importorskip("PIL", reason="frame blob needs Pillow")
    from PIL import Image

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(proxy.shutil, "which", lambda name: None)

    def _png_b64(color):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    takes = [
        ([{"b64_json": _png_b64((10, 20, 30))}], {"id": "v1"}),
        ([{"b64_json": _png_b64((30, 20, 10))}], {"id": "v2"}),
    ]
    with pytest.raises(proxy.HTTPException) as exc:
        proxy._stitch_takes(takes, "wan2.2-flf2v", "video", 8)
    assert exc.value.status_code == 503
    assert "ffmpeg" in str(exc.value.detail).lower()


def test_generate_video_keyframes_gif_stitches_end_to_end(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """Review finding: AI motion stitching across keyframes was missing.

    Ordered keyframes become one native vid_gen job per adjacent pair; with
    output_format gif the returned frames stitch into one animated GIF.
    """
    import base64
    import io

    pytest.importorskip("PIL", reason="GIF stitching needs Pillow")
    from PIL import Image

    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    def _png_b64(color):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # Each take answers with a distinct frame; the GIF encoder collapses
    # identical consecutive frames, so distinct frames keep the stitch visible.
    blobs = [_png_b64((200, 30, 30)), _png_b64((30, 200, 30))]
    state = {"n": 0}

    async def _post_distinct(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "id": "vid-1",
            "status": "completed",
            "data": [{"b64_json": blobs[state["n"] % len(blobs)]}],
        }
        state["n"] += 1
        return resp

    client = _mock_sd_client(proxy, monkeypatch)
    client.post = AsyncMock(side_effect=_post_distinct)
    keyframes = [
        "data:image/png;base64,AAAA",
        "data:image/png;base64,BBBB",
        "data:image/png;base64,CCCC",
    ]
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wan2.2-flf2v",
            "prompt": "the subject turns around",
            "keyframes": keyframes,
            "output_format": "gif",
            "fps": 8,
        },
    )
    assert resp.status_code == 200
    # One native job per adjacent keyframe pair, never an OpenAI-shaped route.
    assert client.post.call_count == 2
    for call in client.post.call_args_list:
        assert call.args[0].endswith("/sdcpp/v1/vid_gen")
    data = resp.json()
    assert data["stitched"] is True
    assert data["segments"] == 2
    item = data["data"][0]
    assert item["mime"] == "image/gif"
    raw = base64.b64decode(item["b64_json"])
    assert raw.startswith(b"GIF8")
    with Image.open(io.BytesIO(raw)) as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 2


def test_generate_video_forwards_size_to_vid_gen_body(proxy_client, proxy, monkeypatch, stub_sd_load):
    """Point 1: the web bridge sends 'size'; the proxy converts it to native width/height for sd-server."""
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "AAAA"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wan2.2-t2v", "prompt": "a cat", "size": "768x512"},
    )
    assert resp.status_code == 200
    posted = client.post.call_args.kwargs["json"]
    assert posted["width"] == 768
    assert posted["height"] == 512
    assert "size" not in posted
    assert "model" not in posted


def test_default_video_model_prefers_ltx_over_image_models(proxy, monkeypatch):
    """When callers omit model, /v1/videos/generations picks the installed video model, not flux."""
    monkeypatch.delenv("DEFAULT_VIDEO_MODEL", raising=False)
    monkeypatch.setattr(
        proxy,
        "iter_all_sd_models",
        lambda: [
            ("flux3-image-klein:q8_0", "/b/1", {}),
            ("qwen-image-edit-rapid-aio:q4_k", "/b/2", {}),
            ("ltx-2.5-22b-distilled--q4_k_m", "/b/3", {}),
        ],
    )
    assert proxy.default_video_model() == "ltx-2.5-22b-distilled--q4_k_m"


def test_generate_video_normalizes_raw_base64_and_single_keyframe_without_string_model(proxy_client, proxy, monkeypatch):
    """Beloved Gallery sends raw base64 keyframes without model; proxy must load LTX and send native vid_gen fields."""
    loaded: list[str] = []

    async def _fake_load(model_name):
        loaded.append(model_name)

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", _fake_load)
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock())
    monkeypatch.setattr(proxy, "get_sd_video_capabilities", AsyncMock(return_value={"supported": True}))
    monkeypatch.setattr(
        proxy,
        "iter_all_sd_models",
        lambda: [
            ("flux3-image-klein:q8_0", "/b/1", {}),
            ("ltx-2.5-22b-distilled--q4_k_m", "/b/2", {}),
        ],
    )
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-99", "status": "completed", "data": [{"b64_json": "AAAA"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "mode": "keyframes",
            "prompt": "gentle motion",
            "keyframes": ["/9j/rawjpegbytes"],
            "duration_seconds": 5.0,
        },
    )
    assert resp.status_code == 200
    assert loaded == ["ltx-2.5-22b-distilled--q4_k_m"]
    posted = client.post.call_args.kwargs["json"]
    assert "model" not in posted
    assert posted["init_image"] == "data:image/jpeg;base64,/9j/rawjpegbytes"
    assert posted["video_frames"] == 121
    assert posted["fps"] == 24
    assert "<sd_cpp_extra_args>" not in posted["prompt"]


def test_generate_video_single_take_persists_clip(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """Point 2: a normal single-take generation must be saved for the clips gallery."""
    import base64
    import io

    pytest.importorskip("PIL", reason="frame blob needs Pillow for a real PNG")
    from PIL import Image

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": png_b64}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wan2.2-t2v", "prompt": "a cat", "output_format": "video"},
    )
    assert resp.status_code == 200
    data = resp.json()
    item = data["data"][0]
    assert item.get("filename")
    assert item.get("url", "").startswith("/api/video/clips/")
    assert item.get("mime")
    saved = tmp_path / "video_clips" / item["filename"]
    assert saved.is_file()
    assert saved.read_bytes().startswith(b"\x89PNG")


def test_guess_container_recognizes_avi_and_webp(proxy):
    assert proxy._guess_container(b"RIFF\x00\x00\x00\x00AVI list") == (".avi", "video/x-msvideo")
    assert proxy._guess_container(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == (".webp", "image/webp")


def test_job_media_reads_sd_server_result_media_list(proxy):
    items = proxy._job_media(
        {
            "status": "completed",
            "result": {
                "media": [
                    {"name": "video", "mime_type": "video/x-msvideo", "b64_json": "QUFB"},
                ]
            },
        }
    )
    assert len(items) == 1
    assert items[0]["b64_json"] == "QUFB"
    assert items[0]["mime"] == "video/x-msvideo"


def test_persist_take_items_transcodes_avi_and_webm_to_mp4(proxy, tmp_path, monkeypatch):
    import base64

    monkeypatch.setenv("ALPACA_VIDEO_CLIPS_DIR", str(tmp_path / "video_clips"))
    avi_bytes = b"RIFF\x10\x00\x00\x00AVI fake-avi"
    webm_bytes = b"\x1aE\xdf\xa3fake-webm"
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42fake-mp4"
    seen_audio = []

    def fake_transcode(raw, suffix, keep_audio=True):
        seen_audio.append((suffix, keep_audio))
        return mp4_bytes if suffix in (".avi", ".webm") else None

    monkeypatch.setattr(proxy, "_transcode_video_to_mp4", fake_transcode)

    items_avi = proxy._persist_take_items(
        [{"b64_json": base64.b64encode(avi_bytes).decode("ascii")}],
        "ltx-2.5-22b-distilled--q4_k_m",
        "video",
        keep_audio=False,
    )
    assert len(items_avi) == 1
    assert items_avi[0]["mime"] == "video/mp4"
    assert items_avi[0]["filename"].endswith(".mp4")
    assert base64.b64decode(items_avi[0]["b64_json"]) == mp4_bytes

    items_webm = proxy._persist_take_items(
        [{"b64_json": base64.b64encode(webm_bytes).decode("ascii")}],
        "ltx-2.5-22b-distilled--q4_k_m",
        "video",
        keep_audio=True,
    )
    assert items_webm[0]["mime"] == "video/mp4"
    assert seen_audio == [(".avi", False), (".webm", True)]


def test_ltx_reference_photo_maps_to_init_image_and_matches_portrait_aspect(proxy_client, proxy, monkeypatch, stub_sd_load):
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (600, 900), (40, 80, 120)).save(buf, format="JPEG")
    raw_jpg_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    monkeypatch.setattr(
        proxy,
        "iter_all_sd_models",
        lambda: [("ltx-2.5-22b-distilled--q4_k_m", "/models/ltx.gguf", {})],
    )
    monkeypatch.setattr(
        proxy,
        "get_model_profile",
        lambda _blob: {
            "video_family": "ltx2",
            "video_defaults": {
                "steps": 8,
                "cfg_scale": 1.0,
                "sampling_method": "euler_a",
                "fps": 24,
                "video_frames": 49,
                "width": 768,
                "height": 512,
                "custom_sigmas": [1.0, 0.5, 0.0],
            },
        },
    )
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-ltx-1", "status": "completed", "data": [{"b64_json": "QUFB"}]},
    )

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "mode": "reference",
            "prompt": "Warm smile in soft morning light",
            "ref_images": [raw_jpg_b64],
            "duration_seconds": 3,
            "with_audio": True,
            "audio_prompt": "gentle morning birds and laughter",
        },
    )
    assert resp.status_code == 200
    forwarded = client.post.call_args.kwargs["json"]
    # LTX-2.5 uses init_image (not ref_images) so the photo is faithfully animated.
    assert forwarded["init_image"].startswith("data:image/jpeg;base64,")
    assert "ref_images" not in forwarded
    # Portrait 600x900 photo -> portrait video dimensions (height > width, multiples of 32).
    assert forwarded["height"] > forwarded["width"]
    assert forwarded["width"] % 32 == 0 and forwarded["height"] % 32 == 0
    assert forwarded["fps"] == 24
    # 3s * 24fps + 1 = 73 (8*9 + 1)
    assert forwarded["video_frames"] == 73
    assert forwarded["sample_params"]["sample_method"] == "euler_a"
    assert forwarded["sample_params"]["custom_sigmas"] == [1.0, 0.5, 0.0]
    assert forwarded["sample_params"]["guidance"]["txt_cfg"] == 1.0
    assert "<sd_cpp_extra_args>" not in forwarded["prompt"]
    assert "gentle morning birds and laughter" in forwarded["prompt"]


# ---------------------------------------------------------------------------
# 4. Web app /api/video/* bridge routes + Video Studio UI markup
# ---------------------------------------------------------------------------


@pytest.fixture()
def web():
    pytest.importorskip("flask", reason="flask is required for /api/video/* bridge tests")
    os.environ.setdefault("ALPACA_PROXY_URL", "http://127.0.0.1:11434")
    sys.path.insert(0, str(REPO_ROOT))
    from web.app import app

    app.config["TESTING"] = True
    return app


class _FakeResp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_video_models_api_forwards_to_proxy(web, monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _FakeResp(200, {"data": [{"id": "ltx-2", "object": "model"}]})

    monkeypatch.setattr("requests.get", fake_get)
    with web.test_client() as c:
        resp = c.get("/api/video/models")
    assert resp.status_code == 200
    assert resp.get_json()["data"][0]["id"] == "ltx-2"
    assert calls and calls[0].endswith("/v1/videos/models")


def test_video_capabilities_api_forwards_to_proxy(web, monkeypatch):
    monkeypatch.setattr(
        "requests.get",
        lambda url, **kwargs: _FakeResp(200, {"native": True, "output_formats": ["video", "gif"]}),
    )
    with web.test_client() as c:
        resp = c.get("/api/video/capabilities")
    assert resp.status_code == 200
    assert resp.get_json()["native"] is True


def test_video_generate_api_builds_json_payload(web, monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _FakeResp(200, {"id": "vid-1", "data": [{"url": "/tmp/v.mp4"}]})

    monkeypatch.setattr("requests.post", fake_post)
    with web.test_client() as c:
        resp = c.post(
            "/api/video/generate",
            json={
                "model": "wan2.2-i2v",
                "prompt": "AI motion stitch across keyframes",
                "output_format": "gif",
                "frames": 30,
                "fps": 8,
                "size": "768x512",
                "seed": 1337,
                "temporal_tiling": 2,
                "ref_images": ["data:image/png;base64,AAAA"],
                "keyframes": ["data:image/png;base64,BBBB", "data:image/png;base64,CCCC"],
            },
        )
    assert resp.status_code == 200
    url, kwargs = calls[0]
    assert url.endswith("/v1/videos/generations")
    json_body = kwargs["json"]
    assert json_body["output_format"] == "gif"
    assert json_body["model"] == "wan2.2-i2v"
    assert json_body["frames"] == 30
    assert json_body["fps"] == 8
    # Point 3/12: the bridge forwards the user-selected size as `size`
    # (the agreed key the proxy consumes).
    assert json_body["size"] == "768x512"
    assert "resolution" not in json_body
    assert json_body["temporal_tiling"] == 2
    assert json_body["keyframes"] == ["data:image/png;base64,BBBB", "data:image/png;base64,CCCC"]
    assert json_body["ref_images"] == ["data:image/png;base64,AAAA"]


def test_video_generate_api_roundtrip_resolution_forwards_to_proxy(web, monkeypatch):
    """Point 12: round-trip assertion that the forwarded body carries the
    requested size so the user-selected size control reaches sd-server."""
    captured = {}

    def fake_post(url, **kwargs):
        captured["json"] = kwargs.get("json")
        return _FakeResp(200, {"id": "vid-rt", "data": [{"url": "/tmp/v.mp4"}]})

    monkeypatch.setattr("requests.post", fake_post)
    with web.test_client() as c:
        resp = c.post(
            "/api/video/generate",
            json={
                "model": "wan2.2-i2v",
                "prompt": "round-trip resolution check",
                "output_format": "video",
                "frames": 24,
                "fps": 12,
                "size": "1024x576",
                "seed": 42,
                "temporal_tiling": 1,
            },
        )
    assert resp.status_code == 200
    assert captured["json"] is not None
    assert captured["json"]["size"] == "1024x576"
    assert captured["json"]["frames"] == 24
    assert captured["json"]["fps"] == 12
    assert captured["json"]["temporal_tiling"] == 1


def test_video_generate_api_reports_errors(web, monkeypatch):
    def boom(url, **kwargs):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("requests.post", boom)
    with web.test_client() as c:
        resp = c.post("/api/video/generate", json={"prompt": "x"})
    assert resp.status_code == 500
    assert "error" in resp.get_json()


def test_video_generate_api_maps_modes_and_forwards_extra_options(web, monkeypatch):
    calls = []

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"data": []}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Resp()

    monkeypatch.setattr("requests.post", fake_post)
    with web.test_client() as c:
        quick = c.post("/api/video/generate", json={
            "workflow": "ltx-quick-preview",
            "prompt": "Warm hello",
            "ref_images": ["data:image/png;base64,AAAA"],
        })
        story = c.post("/api/video/generate", json={
            "workflow": "ltx-story-keyframes",
            "prompt": "Gentle transition",
            "keyframes": ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
            "audio_prompt": "soft ambient music",
            "negative_prompt": "blurry",
            "duration_seconds": 4,
            "ephemeral": True,
            "mode": "stitch",
        })
    assert quick.status_code == 200
    assert story.status_code == 200
    quick_kwargs = calls[0][1]
    assert quick_kwargs["json"]["mode"] == "reference"
    assert quick_kwargs["headers"] == {"X-Beloved-Request": "1"}
    story_kwargs = calls[1][1]
    body = story_kwargs["json"]
    assert body["mode"] == "keyframes"
    assert body["audio_prompt"] == "soft ambient music"
    assert body["negative_prompt"] == "blurry"
    assert body["duration_seconds"] == 4
    assert body["ephemeral"] is True
    assert story_kwargs["headers"] == {"X-Beloved-Request": "1"}


def test_video_generate_api_forwards_json_not_multipart(web, monkeypatch):
    """Review point 7: the bridge sends one JSON body, never multipart files.

    The old multipart forward (data=form_data, files=files with 3-tuple
    values) made the proxy answer HTTP 400. The JSON body must carry the
    base64/data-URL strings for init_image, end_image, ref_audios and keep
    the numeric frames/fps/temporal_tiling knobs numeric.
    """
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _FakeResp(200, {"id": "vid-2", "data": []})

    monkeypatch.setattr("requests.post", fake_post)
    with web.test_client() as c:
        resp = c.post(
            "/api/video/generate",
            json={
                "model": "wan2.2-flf2v",
                "prompt": "motion",
                "init_image": "data:image/png;base64,AAAA",
                "end_image": "data:image/png;base64,BBBB",
                "ref_audios": ["data:audio/wav;base64,CCCC"],
                "frames": 24,
                "fps": 12,
                "temporal_tiling": 1,
            },
        )
    assert resp.status_code == 200
    url, kwargs = calls[0]
    assert url.endswith("/v1/videos/generations")
    # One JSON body; no multipart form/files kwargs at all.
    assert "json" in kwargs
    assert "files" not in kwargs
    assert "data" not in kwargs
    body = kwargs["json"]
    assert body["init_image"] == "data:image/png;base64,AAAA"
    assert body["end_image"] == "data:image/png;base64,BBBB"
    assert body["ref_audios"] == ["data:audio/wav;base64,CCCC"]
    # Numeric knobs stay numeric.
    assert body["frames"] == 24
    assert body["fps"] == 12
    assert body["temporal_tiling"] == 1


def test_video_routes_require_alpaca_proxy_url_env(web, monkeypatch):
    """Review point 9: the env var is the only proxy source; no silent fallback.

    Unset or blank ALPACA_PROXY_URL must fail with a clear 500 naming the
    variable, and no network call may happen instead of a hardcoded default.
    """
    import re as _re

    source = (REPO_ROOT / "web" / "app.py").read_text(encoding="utf-8")
    # No os.getenv("ALPACA_PROXY_URL", <default>) anywhere in the app.
    assert not _re.search(r'os\.getenv\(\s*"ALPACA_PROXY_URL"\s*,', source)

    def no_network(*args, **kwargs):
        raise AssertionError("network call must not happen without ALPACA_PROXY_URL")

    monkeypatch.setattr("requests.get", no_network)
    monkeypatch.setattr("requests.post", no_network)
    with web.test_client() as c:
        for path in ("/api/video/models", "/api/video/capabilities"):
            monkeypatch.delenv("ALPACA_PROXY_URL", raising=False)
            resp = c.get(path)
            assert resp.status_code == 500
            assert "ALPACA_PROXY_URL" in resp.get_json()["error"]
        monkeypatch.setenv("ALPACA_PROXY_URL", "   ")
        resp = c.get("/api/video/models")
        assert resp.status_code == 500
        assert "ALPACA_PROXY_URL" in resp.get_json()["error"]
        resp = c.post("/api/video/generate", json={"prompt": "x"})
        assert resp.status_code == 500
        assert "ALPACA_PROXY_URL" in resp.get_json()["error"]


def test_video_clips_list_serve_and_delete(web, tmp_path, monkeypatch):
    """The saved-clips gallery backend: list, serve, and delete real files."""
    import web.app as web_app

    monkeypatch.setattr(web_app, "VIDEO_CLIPS_DIR", tmp_path)
    (tmp_path / "clip-1.mp4").write_bytes(b"fakevideo")
    with web.test_client() as c:
        resp = c.get("/api/video/clips")
        assert resp.status_code == 200
        clips = resp.get_json()["clips"]
        assert any(item["filename"] == "clip-1.mp4" for item in clips)

        resp = c.get("/api/video/clips/clip-1.mp4")
        assert resp.status_code == 200
        assert resp.data == b"fakevideo"

        resp = c.delete("/api/video/clips/clip-1.mp4")
        assert resp.status_code == 200
        assert resp.get_json()["deleted"] is True
        assert not (tmp_path / "clip-1.mp4").exists()


def test_video_clips_missing_and_unsafe_names_are_404(web, tmp_path, monkeypatch):
    """Unknown clips and names that sanitize away never reach the filesystem."""
    import web.app as web_app

    monkeypatch.setattr(web_app, "VIDEO_CLIPS_DIR", tmp_path)
    with web.test_client() as c:
        assert c.get("/api/video/clips/nope.mp4").status_code == 404
        assert c.delete("/api/video/clips/nope.mp4").status_code == 404
        # Path separators and dots are stripped; the empty name is rejected.
        assert c.get("/api/video/clips/..").status_code in (404, 400)


def test_safe_clip_path_accepts_hex_names_and_rejects_separators(web, tmp_path, monkeypatch):
    """Point 3: clip names with hex chars (0-9, a-f) must resolve; real separators must not.

    The proxy saves clips as {stem}-{uuid4().hex[:10]}.mp4, so names containing
    '0' or 'x' must be accepted. Only NUL and path separators are unsafe.
    """
    import web.app as web_app

    monkeypatch.setattr(web_app, "VIDEO_CLIPS_DIR", tmp_path)
    # A realistic proxy-saved name (hex contains 0 and letters).
    good = "wan2-2-t2v-0a1b2c3d4e.mp4"
    (tmp_path / good).write_bytes(b"ok")
    resolved = web_app._safe_clip_path(good)
    assert resolved is not None
    assert resolved == (tmp_path / good).resolve()
    # Other names that legitimately contain 'x' or '0'.
    for name in ("clip-0.mp4", "render-2026.gif", "a-x.webm"):
        (tmp_path / name).write_bytes(b"x")
        assert web_app._safe_clip_path(name) == (tmp_path / name).resolve(), name
    # Real separators / traversal still rejected.
    for bad in ("../x.mp4", "a/b.mp4", "a\\b.mp4", ".hidden.mp4", ""):
        assert web_app._safe_clip_path(bad) is None, bad


def test_video_studio_tab_and_controls_in_markup():
    """Point 10: observable DOM behavior -- view-video is a sibling tab view and
    its controls are nested inside it (not grepped as raw strings).
    Uses a div-ID stack so nested divs cannot prematurely close the pane.
    """
    import html.parser

    class VideoPaneTracker(html.parser.HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.div_stack = []  # ids of open divs, in nesting order
            self.view_video_depth = None
            self.controls_inside = set()
            self.target_controls = {
                "video-ref-files",
                "video-keyframe-files",
                "video-output-video",
                "video-output-gif",
                "video-audio-toggle",
                "video-generate-btn",
                "video-preview",
                "video-progress",
                "video-workflow",                "video-model",

            }

        def handle_starttag(self, tag, attrs):
            attrs_dict = dict(attrs)
            vid = attrs_dict.get("id", "")
            if tag == "div":
                self.div_stack.append(vid)
                if vid == "view-video" and self.view_video_depth is None:
                    self.view_video_depth = len(self.div_stack) - 1
            # A control inside view-video: view-video is somewhere in the div stack.
            if "view-video" in self.div_stack and vid in self.target_controls:
                self.controls_inside.add(vid)

        def handle_endtag(self, tag):
            if tag == "div" and self.div_stack:
                self.div_stack.pop()

    html = (REPO_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    tracker = VideoPaneTracker()
    tracker.feed(html)
    assert tracker.view_video_depth is not None, "view-video div must exist in the DOM"
    assert len(tracker.controls_inside) == len(tracker.target_controls), (
        f"controls missing inside view-video: {tracker.target_controls - tracker.controls_inside}"
    )
    # The video tab button must exist as a nav control.
    assert 'data-tab="video"' in html
    # view-video must be a sibling tab view at the same depth as view-podcast,
    # view-requests, view-docs, etc. -- not nested inside another view.
    assert tracker.view_video_depth == 3, (
        f"view-video must be a top-level tab view at stack index 3, got {tracker.view_video_depth}"
    )


def test_video_generate_api_roundtrip_carries_requested_size(web, monkeypatch):
    """Behaviour: POST /api/video/generate forwards the requested size and returns
    the upstream payload (including mime) so the preview can use the returned MIME."""
    captured = {}

    def fake_post(url, **kwargs):
        captured["json"] = kwargs.get("json")
        return _FakeResp(200, {"id": "vid-rt", "data": [{"b64_json": "AAAA", "mime": "image/gif"}]})

    monkeypatch.setattr("requests.post", fake_post)
    with web.test_client() as c:
        resp = c.post(
            "/api/video/generate",
            json={
                "model": "wan2.2-i2v",
                "prompt": "round-trip resolution check",
                "output_format": "video",
                "frames": 24,
                "fps": 12,
                "size": "1024x576",
                "seed": 42,
                "temporal_tiling": 1,
            },
        )
    assert resp.status_code == 200
    body = resp.get_json()
    forwarded = captured["json"]
    assert forwarded["size"] == "1024x576"
    assert forwarded["frames"] == 24
    assert forwarded["fps"] == 12
    assert forwarded["temporal_tiling"] == 1
    # Response is passed through so the UI can read the returned MIME.
    assert body["data"][0]["mime"] == "image/gif"


# ---------------------------------------------------------------------------
# 3c. Regression guards for UI review findings (fixup-round-2 points 10-13)
# ---------------------------------------------------------------------------


def test_dashboard_preview_uses_returned_mime():
    """Behaviour: execute the real generateVideo() handler with a mocked DOM and
    fetch, then assert the preview element src is built from the returned MIME."""
    import subprocess

    js = (REPO_ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    start = js.index("async function generateVideo()")
    # Brace-match to extract the function.
    depth = 0
    end = start
    for i in range(start, len(js)):
        if js[i] == "{":
            depth += 1
        elif js[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    fn = js[start:end]
    assert "item.mime" in fn  # sanity: we extracted the right function

    harness = r"""
const elements = {};
function makeEl(id) {
  return elements[id] || (elements[id] = {
    id, value: '', textContent: '', disabled: false, style: {}, innerHTML: '',
    files: [], dataset: {},
    firstElementChild: { style: {} },
    appendChild(child) { this.children = this.children || []; this.children.push(child); this.lastChild = child; },
    addEventListener() {},
    querySelector() { return null; },
    querySelectorAll() { return []; },
  });
}
global.document = {
  getElementById(id) { return makeEl(id); },
  createElement(tag) { return { tagName: tag.toUpperCase(), style: {}, set src(v){ this._src=v; }, get src(){ return this._src; }, setAttribute(){}, appendChild(){} }; },
  querySelector() { return null; },
};
global.showToast = () => {};
global.videoToast = () => {};
global.fetch = async () => ({ ok: true, status: 200, json: async () => ({ data: [{ b64_json: 'QUJD', mime: 'image/gif' }] }) });
const videoState = { refs: [], keyframes: [], audio: null, busy: false, lastResult: null, selectedRef: -1, selectedKeyframe: -1 };
function videoEl(id) { return document.getElementById(id); }
function videoSetStatus() {}
function videoSetProgress() {}
function videoApplyMode() {}
const _noop = () => {};
const videoRerenderAll = _noop;
const videoLoadClips = async () => {};
"""
    harness += fn + r"""
;(async () => {
  // seed minimal inputs
  document.getElementById('video-prompt').value = 'a cat';
  document.getElementById('video-frames').value = '30';
  document.getElementById('video-fps').value = '8';
  document.getElementById('video-resolution').value = '512x512';
  document.getElementById('video-seed').value = '';
  document.getElementById('video-temporal-tiling').value = '0';
  document.getElementById('video-mode-ai').checked = true;
  document.getElementById('video-mode-stitch').checked = false;
  document.getElementById('video-output-gif').checked = true;
  document.getElementById('video-output-video').checked = false;
  await generateVideo();
  const preview = document.getElementById('video-preview');
  const child = preview.lastChild;
  const src = child ? (child._src || child.src || '') : '';
  console.log(JSON.stringify({ src, mime: (global.videoState||videoState).lastResult && (global.videoState||videoState).lastResult.mime, childTag: child && child.tagName }));
})().catch(e => { console.error(e); process.exit(2); });
"""
    proc = subprocess.run(["node", "--input-type=commonjs", "-e", harness], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"node harness failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    # last line of stdout is the JSON result
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    result = json.loads(lines[-1])
    assert result["mime"] == "image/gif"
    assert result["src"] == "data:image/gif;base64,QUJD"
    assert result["childTag"] == "IMG"


def test_index_html_helper_text_is_plain_not_malformed_tags():
    # Point 11: the old `<max 4 reference images supported</div>` / `<max 8 ...>`
    # malformed helper markup is gone; plain sentences replaced it.
    html = (REPO_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert "<max " not in html, "malformed <max ...> helper tags must not reappear"
    assert "Up to 4 reference images supported." in html
    assert "Up to 8 keyframes supported." in html


def test_index_html_video_panel_is_balanced_sibling():
    # Point 12: the Video Studio block must be a sibling of the other tab views,
    # not nested inside view-podcast, and the document div stack must balance.
    import html.parser

    class DivTracker(html.parser.HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.depth = 0
            self.opens = 0
            self.closes = 0
            self.view_depths = {}

        def handle_starttag(self, tag, attrs):
            if tag != "div":
                return
            self.depth += 1
            self.opens += 1
            vid = dict(attrs).get("id", "")
            if vid.startswith("view-") and vid not in self.view_depths:
                self.view_depths[vid] = self.depth - 1

        def handle_endtag(self, tag):
            if tag != "div":
                return
            self.depth -= 1
            self.closes += 1

    tracker = DivTracker()
    tracker.feed((REPO_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8"))
    assert tracker.opens == tracker.closes, (
        f"unbalanced div stack: {tracker.opens} opens vs {tracker.closes} closes"
    )
    # view-video must sit at the same nesting depth as its sibling tab views,
    # proving it is not swallowed by view-podcast.
    depths = {vid: tracker.view_depths.get(vid) for vid in ("view-podcast", "view-video", "view-requests", "view-docs")}
    assert all(d is not None for d in depths.values()), f"missing tab views: {depths}"
    assert len(set(depths.values())) == 1, f"tab views are not siblings: {depths}"


def test_index_html_video_status_chip_has_no_ellipsis():
    """Point 13: the video status chip must not use an ellipsis (brief char rules)."""
    html = (REPO_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert "loading video services..." not in html
    assert "loading video services\u2026" not in html
    # The chip keeps plain text; dashboard.js replaces it once capabilities load.
    assert "loading video services" in html


def test_podcast_target_words_input_restored():
    """Point 5: the Target words input must exist so the draft handler does not throw."""
    html = (REPO_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="podcast-words"' in html
    js = (REPO_ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    assert "podcast-words" in js


def test_video_keyframe_pane_click_browse_wired():
    """Behaviour: the keyframe pane has a file input and dropzone inside #view-video,
    and clicking the dropzone invokes the real wired handler which calls click() on
    the keyframe file input."""
    import html.parser
    import subprocess

    class PaneTracker(html.parser.HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.div_stack = []
            self.keyframe_input = None
            self.keyframe_dropzone = None

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            vid = attrs.get("id", "")
            if tag == "div":
                self.div_stack.append(vid)
            if "view-video" not in self.div_stack:
                return
            if tag == "input" and vid == "video-keyframe-files":
                self.keyframe_input = attrs
            if tag == "div" and vid == "video-keyframe-dropzone":
                self.keyframe_dropzone = attrs

        def handle_endtag(self, tag):
            if tag == "div" and self.div_stack:
                self.div_stack.pop()

    html = (REPO_ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    tracker = PaneTracker()
    tracker.feed(html)
    assert tracker.keyframe_input is not None, "keyframe file input must exist inside #view-video"
    assert tracker.keyframe_input.get("type") == "file"
    assert "image" in (tracker.keyframe_input.get("accept") or ""), "keyframe input must accept images"
    assert tracker.keyframe_dropzone is not None, "keyframe dropzone must exist inside #view-video"

    js = (REPO_ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    start = js.index("function wireVideoStudio()")
    depth = 0
    end = start
    for i in range(start, len(js)):
        if js[i] == "{":
            depth += 1
        elif js[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    fn = js[start:end]
    assert "keyInput" in fn

    harness = r"""
const elements = {};
function makeEl(id) {
  return elements[id] || (elements[id] = {
    id, value: '', textContent: '', disabled: false, style: {}, innerHTML: '',
    files: [], dataset: {}, checked: false,
    children: [],
    firstElementChild: { style: {} },
    appendChild(child) { this.children.push(child); this.lastChild = child; },
    listeners: {},
    addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); },
    dispatch(name, ev={}) { (this.listeners[name] || []).forEach(fn => fn({ target: this, preventDefault(){}, stopPropagation(){}, dataTransfer:{ files: [] }, ...ev })); },
    click() { this.clicked = (this.clicked || 0) + 1; },
    closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
  });
}
global.document = {
  getElementById(id) { return makeEl(id); },
  createElement(tag) { return makeEl('created-' + tag + '-' + Math.random()); },
  querySelector() { return null; },
};
global.showToast = () => {};
global.videoToast = () => {};
global.fetch = async () => ({ ok: true, status: 200, json: async () => ({}) });
global.loadVoiceClones = async () => {};
const videoState = { refs: [], keyframes: [], audio: null, busy: false, lastResult: null, selectedRef: -1, selectedKeyframe: -1 };
function videoEl(id) { return document.getElementById(id); }
function videoSetStatus() {}
function videoSetProgress() {}
function videoApplyMode() {}
function videoRerenderAll() {}
async function videoLoadClips() {}
async function videoFileToDataURL() { return 'data:image/png;base64,AAAA'; }
function videoMoveSelected() {}
function generateVideo() {}
function downloadVideoResult() {}
function videoClearAllClips() {}
"""
    harness += fn + r"""
;(() => {
  wireVideoStudio();
  const zone = document.getElementById('video-keyframe-dropzone');
  const input = document.getElementById('video-keyframe-files');
  zone.dispatch('click', { target: zone });
  console.log(JSON.stringify({ clicked: input.clicked || 0 }));
})();
"""
    proc = subprocess.run(["node", "--input-type=commonjs", "-e", harness], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"node harness failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    result = json.loads(lines[-1])
    assert result["clicked"] == 1


def test_video_helpers_toast_through_shared_handle():
    """Behaviour: execute the real videoDeleteClip() failure path in Node and
    assert the error surfaces through the module-scope videoToast handle.
    The top-level video helpers cannot see the closure-scoped showToast, so the
    closure bridges it onto videoToast; a bare showToast call here would throw
    a ReferenceError inside the catch block and reject the handler's promise."""
    import subprocess

    js = (REPO_ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    start = js.index("async function videoDeleteClip(")
    depth = 0
    end = start
    for i in range(start, len(js)):
        if js[i] == "{":
            depth += 1
        elif js[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    fn = js[start:end]
    assert "videoToast" in fn  # sanity: the helper routes through the shared handle

    harness = r"""
let calls = [];
global.videoToast = null;          // unset first: the handler must not throw
global.showToast = undefined;      // a bare showToast call would TypeError here
global.fetch = async () => ({ ok: false, status: 404, json: async () => ({ error: 'no such clip' }) });
async function videoLoadClips() {}
"""
    harness += fn + r"""
;(async () => {
  await videoDeleteClip('gone.mp4');          // must not throw with handle unset
  global.videoToast = (msg, type) => calls.push([msg, type]);
  await videoDeleteClip('gone.mp4');          // must toast through the handle
  console.log(JSON.stringify({ calls }));
})().catch(e => { console.error(e); process.exit(2); });
"""
    proc = subprocess.run(["node", "--input-type=commonjs", "-e", harness], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"node harness failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    result = json.loads(lines[-1])
    assert result["calls"] == [["no such clip", "error"]]


def test_ephemeral_video_skips_disk_and_redacts_history(proxy_client, proxy, monkeypatch, tmp_path):
    """Private Gallery clips marked ephemeral=True must never write to video_clips_dir or request history."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock(return_value=None))
    reg_mock = MagicMock()
    monkeypatch.setattr(proxy, "register_active_request", reg_mock)
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]},
    )

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "Secret private prompt",
            "ref_images": ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="],
            "duration_seconds": 3,
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data"][0]["b64_json"]
    assert "url" not in body["data"][0]
    assert "filename" not in body["data"][0]
    assert list(clips_dir.iterdir()) == []
    # Request history must NOT contain the private prompt or input photos.
    recorded_payload = reg_mock.call_args[0][3]
    assert recorded_payload.get("ephemeral") is True
    assert "prompt" not in recorded_payload
    assert "ref_images" not in recorded_payload


def test_multi_keyframe_divides_duration_and_adds_continuity_cue(proxy_client, proxy, monkeypatch, tmp_path):
    """3 keyframes with duration_seconds=5 produces two ~2.5s segments with a coherent seed and continuity cue."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    monkeypatch.setattr(proxy.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(proxy, "stitch_video_files", lambda _paths, out: (out.write_bytes(fake_mp4), out)[1])

    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]},
    )

    px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "keyframes",
            "prompt": "Gentle smile",
            "keyframes": [px, px, px],
            "duration_seconds": 5,
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200
    assert client.post.await_count == 2
    sent_0 = client.post.call_args_list[0].kwargs["json"]
    sent_1 = client.post.call_args_list[1].kwargs["json"]
    # 5s / 2 segments = 2.5s * 24fps + 1 = 61 -> snapped to 8k+1 = 65 frames per segment (NOT 121!)
    assert sent_0["video_frames"] == 65
    assert sent_1["video_frames"] == 65
    assert sent_0["seed"] == sent_1["seed"]
    assert "bridging naturally" in sent_0["prompt"]
    assert list(clips_dir.iterdir()) == []
    body = resp.json()
    assert "url" not in body["data"][0]
    assert "filename" not in body["data"][0]


def test_lost_take_is_retried_and_finished_takes_are_kept(proxy_client, proxy, monkeypatch, tmp_path):
    """sd-server evicted mid-take (a voice or song took the cards): only that take is redone."""
    import httpx

    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))
    monkeypatch.setattr(proxy, "_TAKE_RETRY_PAUSE_S", 0.0)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    monkeypatch.setattr(proxy.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(proxy, "stitch_video_files", lambda _paths, out: (out.write_bytes(fake_mp4), out)[1])

    posts = {"n": 0}

    async def _flaky_post(url, **kwargs):
        posts["n"] += 1
        # Take 1 ok, take 2 loses the server once, then succeeds.
        if posts["n"] == 2:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]}
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_flaky_post)
    client.get = AsyncMock()
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "keyframes",
            "prompt": "Smooth transition",
            "keyframes": [px, px, px],
            "duration_seconds": 4,
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200
    # 2 segments: take 1 once, take 2 twice (one lost + one retry) = 3 posts; take 1 was NOT redone.
    assert posts["n"] == 3


def test_multi_ref_reference_mode_composites_people_and_place_before_ltx(proxy_client, proxy, monkeypatch, tmp_path):
    """2+ ref_images in reference mode composite into one starting scene via Qwen image-edit before LTX-2.5."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    loaded_models: list[str] = []

    async def _fake_load(model_name):
        loaded_models.append(model_name)

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", _fake_load)
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))
    monkeypatch.setattr(proxy, "_default_scene_composite_model", lambda: "qwen-image-edit-rapid-aio:q4_k")
    monkeypatch.setattr(proxy, "get_sd_capabilities", AsyncMock(return_value=None))

    fake_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    composed_b64 = base64.b64encode(fake_png).decode("ascii")
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32

    calls: list[tuple[str, dict]] = []

    async def _fake_post(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/v1/images/edits"):
            resp.json.return_value = {"data": [{"b64_json": composed_b64}]}
        else:
            resp.json.return_value = {"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]}
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock()
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    px = "data:image/png;base64," + composed_b64
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "Walking hand in hand along the mountain trail",
            "ref_images": [px, px, px],
            "duration_seconds": 4,
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200
    assert len(calls) == 2
    assert calls[0][0].endswith("/v1/images/edits")
    assert len(calls[0][1]["files"]) == 3
    assert calls[1][0].endswith("/sdcpp/v1/vid_gen")
    vid_payload = calls[1][1]["json"]
    assert vid_payload["init_image"] == f"data:image/png;base64,{composed_b64}"
    assert "end_image" not in vid_payload
    assert loaded_models == ["qwen-image-edit-rapid-aio:q4_k", "ltx-2.5-22b-distilled:q4_k_m"]
    assert list(clips_dir.iterdir()) == []

# ---------------------------------------------------------------------------
# 3d. Video LoRA pass-through
# ---------------------------------------------------------------------------


def _make_video_lora_folder(tmp_path, monkeypatch, proxy):
    """Point ROUTER_MODELS_DIR at a temp lora folder holding video LoRAs."""
    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    monkeypatch.setattr(proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    return place


def _write_lora(place, name, notes):
    (place / f"{name}.safetensors").write_bytes(_LORA_FILE)
    (place / f"{name}.json").write_text(json.dumps(notes), encoding="utf-8")


def test_video_lora_is_sent_to_every_segment_take(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """A video: true LoRA reaches every per-segment take, including stitch retries."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "motion", {"label": "Motion", "video": True, "models": ["ltx"], "strength": 0.7})
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    keyframes = [
        "data:image/png;base64,AAAA",
        "data:image/png;base64,BBBB",
        "data:image/png;base64,CCCC",
    ]
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2",
            "prompt": "gentle motion",
            "keyframes": keyframes,
            "lora": ["motion:0.7"],
            "output_format": "gif",
        },
    )
    assert resp.status_code == 200, resp.text
    # Three keyframes stitch into two adjacent-pair segments, one native job each.
    assert client.post.call_count == 2
    for call in client.post.call_args_list:
        forwarded = call.kwargs["json"]
        assert call.args[0].endswith("/sdcpp/v1/vid_gen")
        assert forwarded["lora"] == [
            {"path": "motion.safetensors", "multiplier": 0.7}
        ]


def test_video_lora_without_video_flag_is_400(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """A LoRA that does not declare video: true is rejected on the video route before GPU is claimed."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "portrait", {"label": "Portrait", "models": ["ltx"], "strength": 0.5})
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["portrait"]},
    )
    assert resp.status_code == 400, resp.text
    assert "video" in resp.json()["detail"].lower()
    # The rejection happens before any model load or GPU claim: sd-server is never called.
    assert client.post.call_count == 0


def test_video_beloved_lora_requires_trusted_header(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """A beloved_only video LoRA is 403 without X-Beloved-Request and accepted with it."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "sweet", {"label": "Sweet", "video": True, "beloved_only": True, "models": ["ltx"], "strength": 0.6})
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    # Without the trusted header: 403, no model loaded / no GPU claimed.
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["sweet"]},
    )
    assert resp.status_code == 403, resp.text
    assert "beloved" in resp.json()["detail"].lower()
    # A JSON-payload boolean alone is not trusted: still 403.
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["sweet"], "beloved": True},
    )
    assert resp.status_code == 403, resp.text
    # Both rejections happened before any model load or GPU claim: sd-server was never called.
    assert client.post.call_count == 0
    # Only the sanctioned true/1 values are trusted; other truthy words are rejected
    # like a missing header, and the rejection happens before any sd-server call.
    for value in ("yes", "on"):
        resp = proxy_client.post(
            "/v1/videos/generations",
            json={"model": "ltx-2", "prompt": "x", "lora": ["sweet"]},
            headers={"X-Beloved-Request": value},
        )
        assert resp.status_code == 403, resp.text
    assert client.post.call_count == 0
    # With the trusted header: accepted and the lora entry is forwarded.
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["sweet"]},
        headers={"X-Beloved-Request": "1"},
    )
    assert resp.status_code == 200, resp.text
    forwarded = client.post.call_args.kwargs["json"]
    assert forwarded["lora"] == [
        {"path": "sweet.safetensors", "multiplier": 0.6}
    ]
    # The sanctioned values are matched case-insensitively.
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["sweet"]},
        headers={"X-Beloved-Request": "TrUe"},
    )
    assert resp.status_code == 200, resp.text


def test_video_lora_rejects_bad_inputs(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """Unknown name, strength out of range, model mismatch and more than 4 fail cleanly with 400."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    for index in range(5):
        _write_lora(place, f"lora{index}", {"label": f"Lora {index}", "video": True, "models": ["ltx"], "strength": 0.5})
    _write_lora(place, "wanonly", {"label": "WanOnly", "video": True, "models": ["wan"], "strength": 0.5})
    _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    base = {"model": "ltx-2", "prompt": "x"}
    assert proxy_client.post("/v1/videos/generations", json={**base, "lora": ["nope"]}).status_code == 400
    assert proxy_client.post("/v1/videos/generations", json={**base, "lora": ["lora0:9"]}).status_code == 400
    assert proxy_client.post("/v1/videos/generations", json={**base, "lora": ["lora0:notanumber"]}).status_code == 400
    # Model mismatch.
    assert proxy_client.post("/v1/videos/generations", json={**base, "lora": ["wanonly"]}).status_code == 400
    # More than four distinct LoRAs at once.
    assert proxy_client.post("/v1/videos/generations", json={**base, "lora": [f"lora{i}" for i in range(5)]}).status_code == 400
    # A caller cannot smuggle in a local path: only installed names resolve.
    assert proxy_client.post("/v1/videos/generations", json={**base, "lora": ["../../secret"]}).status_code == 400


def test_video_no_lora_keeps_native_payload_without_lora_key(proxy_client, proxy, monkeypatch, stub_sd_load):
    """An ordinary no-LoRA video request sends an identical payload with no lora key."""
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "frames": 30, "fps": 8},
    )
    assert resp.status_code == 200, resp.text
    forwarded = client.post.call_args.kwargs["json"]
    assert "lora" not in forwarded


def test_installed_preserves_video_and_beloved_metadata(tmp_path):
    """Point 2: image_loras.installed() preserves video and beloved_only metadata."""
    import json as _json
    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    # Video LoRA with both flags.
    (place / "v.safetensors").write_bytes(_LORA_FILE)
    notes = {"label": "V", "models": ["ltx"], "video": True, "beloved_only": True}
    (place / "v.json").write_text(_json.dumps(notes), encoding="utf-8")
    # Image LoRA without flags.
    (place / "p.safetensors").write_bytes(_LORA_FILE)
    (place / "p.json").write_text(_json.dumps({"label": "P", "models": ["ltx"]}), encoding="utf-8")
    got = {lora["name"]: lora for lora in image_loras.installed(place)}
    assert got["v"]["video"] is True
    assert got["v"]["beloved_only"] is True
    # A plain image LoRA has neither flag.
    assert got["p"]["video"] is False
    assert got["p"]["beloved_only"] is False


def test_video_installed_returns_only_video_allowed_loras(tmp_path):
    """Point 2: video_installed() is the explicit server-side video LoRA allowlist."""
    import json as _json
    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    (place / "v1.safetensors").write_bytes(_LORA_FILE)
    (place / "v1.json").write_text(_json.dumps({"label": "V1", "video": True}), encoding="utf-8")
    (place / "v2.safetensors").write_bytes(_LORA_FILE)
    (place / "v2.json").write_text(_json.dumps({"label": "V2", "video": True}), encoding="utf-8")
    (place / "p.safetensors").write_bytes(_LORA_FILE)
    (place / "p.json").write_text(_json.dumps({"label": "P", "video": False}), encoding="utf-8")
    (place / "n.safetensors").write_bytes(_LORA_FILE)
    (place / "n.json").write_text(_json.dumps({"label": "N"}), encoding="utf-8")
    names = {lora["name"] for lora in image_loras.video_installed(place)}
    assert names == {"v1", "v2"}


def test_choose_rejects_non_video_lora_on_video_route_but_not_on_image_route(tmp_path):
    """Point 2: choose() rejects non-video LoRAs on video route."""
    import json as _json

    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    (place / "v.safetensors").write_bytes(_LORA_FILE)
    (place / "v.json").write_text(_json.dumps({"label": "V", "models": ["ltx"], "video": True}), encoding="utf-8")
    (place / "p.safetensors").write_bytes(_LORA_FILE)
    (place / "p.json").write_text(_json.dumps({"label": "P", "models": ["ltx"]}), encoding="utf-8")
    # Not declared video: true -> cannot be used for video.
    with pytest.raises(ValueError, match="cannot be used for video"):
        image_loras.choose("p", place, "ltx-2", is_video=True)
    # Image route (is_video left at its default) is unchanged and accepts it.
    chosen = image_loras.choose("p", place, "ltx-2")
    assert len(chosen) == 1


def test_choose_rejects_beloved_lora_without_trusted_header_on_video_route(tmp_path):
    """Point 2: choose() rejects beloved LoRA without trusted header."""
    import json as _json
    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    (place / "v.safetensors").write_bytes(_LORA_FILE)
    (place / "v.json").write_text(_json.dumps({"label": "V", "video": True, "beloved_only": True}), encoding="utf-8")
    (place / "p.safetensors").write_bytes(_LORA_FILE)
    (place / "p.json").write_text(_json.dumps({"label": "P", "models": ["ltx"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="restricted to beloved"):
        image_loras.choose("v", place, "ltx-2", is_video=True)
    with pytest.raises(ValueError, match="restricted to beloved"):
        image_loras.choose("v", place, "ltx-2", is_video=True, is_beloved=False)
    # With the trusted header (is_beloved=True) the beloved LoRA is accepted.
    chosen = image_loras.choose("v", place, "ltx-2", is_video=True, is_beloved=True)
    assert len(chosen) == 1


def test_video_lora_model_mismatch_is_400(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """A video LoRA whose sidecar models do not match the requested video model is rejected cleanly."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "other", {"label": "Other", "video": True, "models": ["wan"], "strength": 0.5})
    _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["other"]},
    )
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"].lower()
    assert "does not work" in detail or "model" in detail


def test_video_lora_non_video_flag_still_works_on_image_route(proxy_client, proxy, monkeypatch, tmp_path):
    """A LoRA without video:true is rejected on the video route but remains usable on the image route."""
    import httpx as _httpx

    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "imgonly", {"label": "ImgOnly", "models": ["qwen-image"], "strength": 0.8})

    async def nothing(*_a, **_k):
        return None

    async def capabilities(*_a, **_k):
        return {"loras": []}

    class Engine:
        def __init__(self):
            self.calls = []

        async def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return _httpx.Response(200, json={"data": [{"b64_json": "AA=="}]})

    engine = Engine()
    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", nothing)
    monkeypatch.setattr(proxy, "get_sd_capabilities", capabilities)
    monkeypatch.setattr(proxy, "client_sd_httpx", engine)

    # Video route rejects it.
    video_resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": ["imgonly"]},
    )
    assert video_resp.status_code == 400, video_resp.text

    # Image route still accepts it (unchanged image behavior).
    image_resp = proxy_client.post(
        "/v1/images/generations",
        json={"model": "qwen-image-edit-2511:q3_k_s", "prompt": "a cat", "size": "512x512", "n": 1, "lora": ["imgonly"]},
    )
    assert image_resp.status_code == 200, image_resp.text
    assert len(engine.calls) == 1


def test_video_lora_fits_router_style_model_names(tmp_path):
    """Point 2: fits() works for router-style video model names and unstated models lists.

    A sidecar saying models: ["ltx"] must match the full router model ID such as
    ltx-2.5-22b-distilled--q4_k_m, and a sidecar that does not say models at all is let
    through, as it is for image models.
    """
    import json as _json

    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    (place / "drone.safetensors").write_bytes(_LORA_FILE)
    (place / "drone.json").write_text(
        _json.dumps({"label": "Drone", "models": ["ltx"], "video": True}), encoding="utf-8"
    )
    (place / "any.safetensors").write_bytes(_LORA_FILE)
    (place / "any.json").write_text(_json.dumps({"label": "Any", "video": True}), encoding="utf-8")

    router_name = "ltx-2.5-22b-distilled--q4_k_m"
    # A named family part matches the full router model ID.
    chosen = image_loras.choose("drone", place, router_name, is_video=True)
    assert [lora["name"] for lora in chosen] == ["drone"]
    # A sidecar without models is let through for any model.
    chosen = image_loras.choose("any", place, router_name, is_video=True)
    assert [lora["name"] for lora in chosen] == ["any"]


def test_video_lora_image_defaults_never_reach_the_video_payload(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """Point 2: a video LoRA's image-only defaults must not corrupt video sampling.

    The forwarded vid_gen payload with the LoRA must equal the no-LoRA payload in every
    field except the added "lora" key; steps and cfg_scale never appear at the top level.
    """
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(
        place,
        "drone",
        {
            "label": "Drone",
            "video": True,
            "models": ["ltx"],
            "strength": 0.6,
            "image_defaults": {"steps": 8, "cfg_scale": 1},
        },
    )
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    base = {"model": "ltx-2.5-22b-distilled--q4_k_m", "prompt": "sunset over the bay", "frames": 30, "fps": 8}

    with_lora = proxy_client.post("/v1/videos/generations", json={**base, "lora": ["drone"]})
    assert with_lora.status_code == 200, with_lora.text
    without_lora = proxy_client.post("/v1/videos/generations", json={**base, "lora": "none"})
    assert without_lora.status_code == 200, without_lora.text

    assert client.post.call_count == 2
    sent_with = client.post.call_args_list[0].kwargs["json"]
    sent_without = client.post.call_args_list[1].kwargs["json"]
    assert sent_with["lora"] == [
        {"path": "drone.safetensors", "multiplier": 0.6}
    ]
    # Every other field is identical to the ordinary no-LoRA video request.
    assert {k: v for k, v in sent_with.items() if k != "lora"} == sent_without
    # Image-only defaults never leak into the video payload.
    assert "steps" not in sent_with and "cfg_scale" not in sent_with


def test_video_lora_reaches_the_retried_take(proxy_client, proxy, monkeypatch, tmp_path):
    """A take lost to an sd-server eviction is redone, and the retry carries the lora list again."""
    import httpx

    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "motion", {"label": "Motion", "video": True, "models": ["ltx"], "strength": 0.7})
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))
    monkeypatch.setattr(proxy, "_TAKE_RETRY_PAUSE_S", 0.0)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    monkeypatch.setattr(proxy.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(proxy, "stitch_video_files", lambda _paths, out: (out.write_bytes(fake_mp4), out)[1])

    posts: list[dict] = []
    calls = {"n": 0}

    async def _flaky_post(url, **kwargs):
        calls["n"] += 1
        # Record every attempted take, the lost one too, then fail take 2 once.
        posts.append(kwargs["json"])
        if calls["n"] == 2:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]}
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_flaky_post)
    client.get = AsyncMock()
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "keyframes",
            "prompt": "Smooth transition",
            "keyframes": [px, px, px],
            "duration_seconds": 4,
            "ephemeral": True,
            "lora": ["motion:0.7"],
        },
    )
    assert resp.status_code == 200, resp.text
    # 2 segments: take 1 once, take 2 twice (one lost + one retry) = 3 posts.
    assert len(posts) == 3
    for forwarded in posts:
        assert forwarded["lora"] == [
            {"path": "motion.safetensors", "multiplier": 0.7}
        ]


def test_video_lora_words_are_kept_in_the_prompt(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """Point 2: prompt words a video LoRA brings along are preserved on the video route."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(
        place,
        "aerial",
        {"label": "Aerial", "video": True, "models": ["ltx"], "strength": 0.5, "words": "aerial drone shot:"},
    )
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "sunset over the bay", "lora": ["aerial"]},
    )
    assert resp.status_code == 200, resp.text
    forwarded = client.post.call_args.kwargs["json"]
    assert forwarded["prompt"].startswith("aerial drone shot:")
    assert "sunset over the bay" in forwarded["prompt"]

def test_generate_video_validates_face_profiles(proxy_client):
    """face_profiles shape and limit validation: invalid input -> 400, valid input is not rejected by validation."""
    _1px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    # Not a list at all.
    resp = proxy_client.post("/v1/videos/generations", json={"face_profiles": "not-a-list"})
    assert resp.status_code == 400

    # Too many spouse groups (> 2).
    resp = proxy_client.post("/v1/videos/generations", json={"face_profiles": [[_1px], [_1px], [_1px]]})
    assert resp.status_code == 400

    # Empty group.
    resp = proxy_client.post("/v1/videos/generations", json={"face_profiles": [[]]})
    assert resp.status_code == 400

    # Group with too many images (> 16).
    _seventeen = [_1px] * 17
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"face_profiles": [_seventeen]},
    )
    assert resp.status_code == 400

    # Empty image data inside a group.
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"face_profiles": [[_1px, ""]]},
    )
    assert resp.status_code == 400

    # Valid shapes (1 group, 2 groups) are not rejected by face_profiles validation.
    # They proceed past validation and fail later (404: no model installed), never 400 from validation.
    resp = proxy_client.post("/v1/videos/generations", json={"face_profiles": [[_1px]]})
    assert resp.status_code != 400
    resp = proxy_client.post("/v1/videos/generations", json={"face_profiles": [[_1px], [_1px]]})
    assert resp.status_code != 400


def test_generate_video_face_profiles_composes_start_frame_with_face_roles(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """face_profiles are forwarded into the Qwen start-frame composition as face references.

    The composed frame becomes the init image; face profiles are not sent raw to
    vid_gen and nothing is written to disk.
    """
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    composed = "data:image/png;base64,COMPOSED-START-FRAME"
    captured = {}

    async def _fake_compose(sd_url, ref_images, prompt_text, width, height, face_profiles=None, composition_prompt=None):
        captured["ref_images"] = list(ref_images)
        captured["face_profiles"] = face_profiles
        return composed

    monkeypatch.setattr(proxy, "_compose_reference_start_frame", _fake_compose)

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]},
    )

    face = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "the couple walks together",
            "ref_images": [_1px, _1px],
            "face_profiles": [[face], [face]],
            "output_format": "video",
        },
    )
    assert resp.status_code == 200
    # The composition was invoked with the profile face photos as face references.
    assert captured["ref_images"] == [_1px, _1px]
    assert captured["face_profiles"] == [[face], [face]]
    # The composed frame is the init image; face profiles are consumed client-side,
    # not forwarded raw to sd-server's vid_gen.
    vid_payload = client.post.call_args_list[-1].kwargs["json"]
    assert vid_payload["init_image"] == composed
    assert "face_profiles" not in vid_payload


def test_generate_video_keyframes_mode_uses_keyframes_directly_no_composition(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """keyframes mode: ordered keyframes become FLF2V init/end pairs; face_profiles are not composed (modes stay distinct)."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    composed_calls = 0

    async def _fake_compose(*args, **kwargs):
        nonlocal composed_calls
        composed_calls += 1
        raise AssertionError("composition must not run in keyframes mode")

    monkeypatch.setattr(proxy, "_compose_reference_start_frame", _fake_compose)

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]},
    )

    face = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "keyframes",
            "prompt": "the couple walks together",
            "keyframes": [_1px, _1px],
            "face_profiles": [[face], [face]],
            "output_format": "video",
        },
    )
    assert resp.status_code == 200
    assert composed_calls == 0, "keyframes mode must not compose face profiles into the leading keyframe"
    calls = [c.kwargs["json"] for c in client.post.call_args_list]
    # Two keyframes give one FLF2V segment: opening frame -> closing frame.
    assert len(calls) == 1
    assert calls[0]["init_image"] == _1px
    assert calls[0]["end_image"] == _1px
    assert "face_profiles" not in calls[0]


def test_generate_video_reference_composition_failure_returns_502_no_video(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """Reference-mode composition failure -> clear HTTP 502, no video generation, no keyframes/slideshow fallback."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))

    async def _failing_compose(*args, **kwargs):
        raise HTTPException(
            status_code=502,
            detail="Could not combine the selected photos into one starting scene: the picture server returned no image.",
        )

    monkeypatch.setattr(proxy, "_compose_reference_start_frame", _failing_compose)

    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"data": [{"b64_json": "fake"}]},
    )

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    face = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "the couple walks together",
            "ref_images": [_1px, _1px, _1px],
            "face_profiles": [[face], [face]],
            "output_format": "video",
        },
    )
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert "Could not combine" in body.get("detail", "")
    # Composition failure must not fall back to keyframes/morphing: no video job was submitted.
    assert not client.post.called


def test_generate_video_face_profiles_ephemeral_no_disk_no_face_in_record(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """ephemeral + face_profiles: nothing written to disk; face data redacted from the request monitor record."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))
    composed = "data:image/png;base64,COMPOSED-EPHEMERAL-START-FRAME"
    monkeypatch.setattr(proxy, "_compose_reference_start_frame", AsyncMock(return_value=composed))

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    face = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]},
    )
    reg_mock = MagicMock()
    monkeypatch.setattr(proxy, "register_active_request", reg_mock)
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "Secret private prompt",
            "ref_images": [_1px],
            "face_profiles": [[face]],
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data"][0]["b64_json"]
    assert "url" not in body["data"][0]
    assert "filename" not in body["data"][0]
    assert list(clips_dir.iterdir()) == []
    # Request history must not retain the private prompt, input photos, or face profiles.
    recorded_payload = reg_mock.call_args[0][3]
    assert recorded_payload.get("ephemeral") is True
    assert "prompt" not in recorded_payload
    assert "face_profiles" not in recorded_payload
    assert "ref_images" not in recorded_payload


def test_generate_video_beloved_lora_requires_header_and_forwards_to_vid_gen(
    proxy_client, proxy, monkeypatch, stub_sd_load
):
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-123", "object": "video", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    # sulphur_kissing (beloved-only) and better_human_motion_ltx are installed LoRAs,
    # so the beloved-only gate can be exercised without real LoRA files on disk.
    def _installed_loras(folder):
        return [
            {
                "name": "sulphur_kissing",
                "label": "Sulphur Kissing",
                "models": [],
                "strength": 0.7,
                "words": "",
                "with": [],
                "image_defaults": {},
                "change": "",
                "video": True,
                "beloved_only": True,
                "bytes": 1000,
                "about": "",
            },
            {
                "name": "better_human_motion_ltx",
                "label": "Better Human Motion LTX",
                "models": [],
                "strength": 0.6,
                "words": "",
                "with": [],
                "image_defaults": {},
                "change": "",
                "video": True,
                "beloved_only": False,
                "bytes": 1000,
                "about": "",
            },
        ]

    monkeypatch.setattr(proxy.image_loras, "installed", _installed_loras)
    denied = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "duration_seconds": 4, "with_audio": False, "output_format": "video", "lora": ["sulphur_kissing"]},
    )
    assert denied.status_code == 403
    assert not client.post.called

    resp = proxy_client.post(
        "/v1/videos/generations",
        headers={"X-Beloved-Request": "1"},
        json={
            "model": "ltx-2",
            "prompt": "x",
            "duration_seconds": 4,
            "with_audio": False,
            "output_format": "video",
            "lora": ["sulphur_kissing", "better_human_motion_ltx"],
        },
    )
    assert resp.status_code == 200, resp.text
    forwarded = client.post.call_args.kwargs["json"]
    assert forwarded["lora"] == [
        {"path": "sulphur_kissing.safetensors", "multiplier": 0.7},
        {"path": "better_human_motion_ltx.safetensors", "multiplier": 0.6},
    ]


def test_generate_video_rejects_image_lora_and_none(proxy_client, proxy, monkeypatch, stub_sd_load):
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-123", "object": "video", "status": "completed", "data": [{"b64_json": "fake"}]},
    )
    bad = proxy_client.post(
        "/v1/videos/generations",
        headers={"X-Beloved-Request": "1"},
        json={"model": "ltx-2", "prompt": "x", "lora": ["private_detail_v1"]},
    )
    assert bad.status_code == 400
    assert not client.post.called

    plain = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "ltx-2", "prompt": "x", "lora": "none"},
    )
    assert plain.status_code == 200, plain.text
    assert "lora" not in client.post.call_args.kwargs["json"]


# ---------------------------------------------------------------------------
# Reference-mode composition: both spouse faces, two-pass path, no slideshow
# ---------------------------------------------------------------------------

def _png_data_url(color: tuple[int, int, int]) -> str:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1, 1), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _reference_setup(proxy, monkeypatch, tmp_path, composite_model: str = "qwen-image-edit-rapid-aio:q4_k"):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    loaded_models: list[str] = []

    async def _fake_load(model_name):
        loaded_models.append(model_name)

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", _fake_load)
    monkeypatch.setattr(proxy, "let_people_go_first", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy, "register_active_request", MagicMock())
    monkeypatch.setattr(proxy, "complete_active_request", MagicMock())
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))
    monkeypatch.setattr(proxy, "_default_scene_composite_model", lambda: composite_model)
    monkeypatch.setattr(proxy, "get_sd_capabilities", AsyncMock(return_value=None))
    return loaded_models


def _reference_fake_client(composed_b64: str):
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    calls: list[tuple[str, dict]] = []

    async def _fake_post(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/v1/images/edits"):
            resp.json.return_value = {"data": [{"b64_json": composed_b64}]}
        else:
            resp.json.return_value = {"data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]}
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock()
    return client, calls, fake_mp4


def test_reference_single_photo_with_face_profiles_locks_both_faces(
    proxy_client, proxy, monkeypatch, tmp_path
):
    """Single reference photo plus face_profiles: one Qwen composition call locks both spouse faces (scene + both face photos)."""
    loaded_models = _reference_setup(proxy, monkeypatch, tmp_path)

    scene = _png_data_url((40, 80, 120))
    face_w = _png_data_url((255, 0, 0))
    face_h = _png_data_url((0, 255, 0))
    face_w_raw = base64.b64decode(face_w.split(",", 1)[1])
    face_h_raw = base64.b64decode(face_h.split(",", 1)[1])
    composed_b64 = base64.b64encode(b"composed-start-frame").decode("ascii")

    client, calls, _fake_mp4 = _reference_fake_client(composed_b64)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "the couple walks together",
            "composition_prompt": "App supplied composition prompt",
            "ref_images": [scene],
            "face_profiles": [[face_w], [face_h]],
            "duration_seconds": 4,
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    edit_calls = [c for c in calls if c[0].endswith("/v1/images/edits")]
    assert len(edit_calls) == 1, f"expected a single composition call, got {len(edit_calls)}"
    assert edit_calls[0][1]["data"]["prompt"] == "App supplied composition prompt"
    files = edit_calls[0][1]["files"]
    assert len(files) == 3, f"expected scene + both spouse faces, got {len(files)}"
    file_bytes = [part[1] for _key, part in files]
    assert face_w_raw in file_bytes, "wife face photo must reach the Qwen edit call"
    assert face_h_raw in file_bytes, "husband face photo must reach the Qwen edit call"
    vid_payload = next(c for c in calls if c[0].endswith("/sdcpp/v1/vid_gen"))[1]["json"]
    assert vid_payload["init_image"] == f"data:image/png;base64,{composed_b64}"
    assert "keyframes" not in vid_payload
    assert loaded_models == ["qwen-image-edit-rapid-aio:q4_k", "ltx-2.5-22b-distilled:q4_k_m"]


def test_reference_two_pass_composition_locks_both_spouse_faces(
    proxy_client, proxy, monkeypatch, tmp_path
):
    """More than four total references compose in two passes; both spouse face photos reach the Qwen edit calls."""
    _reference_setup(proxy, monkeypatch, tmp_path)

    scenes = [_png_data_url((40, 80, 120)), _png_data_url((60, 100, 140)), _png_data_url((80, 120, 160))]
    face_w = _png_data_url((255, 0, 0))
    face_h = _png_data_url((0, 255, 0))
    face_w_raw = base64.b64decode(face_w.split(",", 1)[1])
    face_h_raw = base64.b64decode(face_h.split(",", 1)[1])
    composed_b64 = base64.b64encode(b"composed-start-frame").decode("ascii")

    client, calls, _fake_mp4 = _reference_fake_client(composed_b64)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "prompt": "the couple walks together",
            "ref_images": scenes,
            "face_profiles": [[face_w], [face_h]],
            "duration_seconds": 4,
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    edit_calls = [c for c in calls if c[0].endswith("/v1/images/edits")]
    assert len(edit_calls) == 2, f"expected two composition passes, got {len(edit_calls)}"
    # Pass 2 edits the composed base scene with one face photo from each spouse group.
    pass2_files = edit_calls[1][1]["files"]
    pass2_bytes = [part[1] for _key, part in pass2_files]
    assert face_w_raw in pass2_bytes, "wife face photo must reach pass 2"
    assert face_h_raw in pass2_bytes, "husband face photo must reach pass 2"
    vid_payload = next(c for c in calls if c[0].endswith("/sdcpp/v1/vid_gen"))[1]["json"]
    assert vid_payload["init_image"] == f"data:image/png;base64,{composed_b64}"
    assert "keyframes" not in vid_payload
    assert "end_image" not in vid_payload


def test_compose_reference_chunking_never_duplicates_the_base(proxy, monkeypatch):
    """Four or more reference photos chain through the base once, with no duplicated base input."""
    import asyncio

    monkeypatch.setattr(proxy, "_default_scene_composite_model", lambda: "qwen-image-edit-rapid-aio:q4_k")
    calls: list[list[tuple[str, str]]] = []

    async def _fake_edit(sd_url, model, entries, prompt_text, width, height, composition_prompt=None):
        calls.append(list(entries))
        return "data:image/png;base64,YmFzZQ=="

    monkeypatch.setattr(proxy, "_composite_edit_call", _fake_edit)
    refs = [f"data:image/png;base64,cmVm{w}" for w in range(4)]
    faces = [["data:image/png;base64,d2lmZQ=="], ["data:image/png;base64,aHVzYg=="]]
    result = asyncio.run(proxy._compose_reference_start_frame("http://sd", refs, "the couple walks", 768, 512, faces))
    assert result == "data:image/png;base64,YmFzZQ=="
    # Pass 1 reads the four refs once; pass 2 adds both spouse faces. No third base-only pass.
    assert len(calls) == 2
    assert [role for role, _item in calls[0]] == ["scene", "scene", "scene", "scene"]
    assert [role for role, _item in calls[1]] == ["scene", "face", "face"]

    calls.clear()
    refs5 = [*refs, "data:image/png;base64,cmVmNA=="]
    asyncio.run(proxy._compose_reference_start_frame("http://sd", refs5, "the couple walks", 768, 512, faces))
    # First four refs -> base, base + fifth ref -> combined base, base + both faces.
    assert [len(call) for call in calls] == [4, 2, 3]
    assert [role for role, _item in calls[1]] == ["scene", "scene"]
    assert [role for role, _item in calls[2]] == ["scene", "face", "face"]


def test_best_face_reference_prefers_a_close_up_face(proxy):
    """When a saved profile mixes a distant photo and a close-up, composition uses the close-up."""
    pytest.importorskip("cv2")
    # OpenCV 5.x face detection mis-sizes close-ups that follow solid colours.
    import cv2

    if cv2.__version__.startswith("5"):
        pytest.skip("OpenCV 5.x face detection has issues with close-up images")

    import io
    from pathlib import Path as _Path

    from PIL import Image

    root = _Path(__file__).resolve().parent / "fixtures" / "faces"
    face = Image.open(root / "office.jpg").convert("RGB")

    def _url(picture):
        buf = io.BytesIO()
        picture.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    distant = Image.new("RGB", (900, 700), (120, 130, 140))
    distant.paste(face.resize((140, 140)), (60, 60))
    close_up = face.resize((420, 420))
    chosen = proxy._best_face_reference([_url(distant), _url(close_up)])
    assert chosen.startswith("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(chosen.split(",", 1)[1]))) as cropped:
        assert cropped.format == "JPEG"
        assert cropped.size == (512, 512)
    assert chosen != _url(close_up)

    no_face = Image.new("RGB", (200, 200), (90, 90, 90))
    chosen_close = proxy._best_face_reference([_url(no_face), _url(close_up)])
    assert chosen_close.startswith("data:image/jpeg;base64,")
    assert proxy._best_face_reference([_url(no_face)]) == _url(no_face)


# ---------------------------------------------------------------------------
# quality="high" two-stage LTX pipeline via sd-server DGL
# ---------------------------------------------------------------------------

_DGL_COMPONENTS = {
    "model_path": "/models/ltx-2.5-22b-distilled--q4_k_m.gguf",
    "vae_path": "/router-models/companions/ltx-vae.safetensors",
    "text_encoder_path": "/router-models/companions/t5xxl.safetensors",
    "upscaler_path": "/router-models/companions/lora/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "audio_vae_path": "/router-models/companions/audio_vae.safetensors",
}


def test_dgl_render_script_official_template_two_stage(proxy):
    """The script is the official two-stage template with request values substituted."""
    script = proxy._dgl_render_script(
        _DGL_COMPONENTS,
        [("/router-models/companions/lora/sulphur_kissing.safetensors", 0.8)],
        1152,
        768,
        49,
        24,
        1234,
        "the couple walks together",
        "input/web-uploads/beloved-first.png",
        None,
        "output/beloved-deadbeef.mp4",
    )
    # Official pipeline shape: draft, 2x latent upscale, refine at the last sigmas.
    assert "load_latent_upscaler" in script
    assert "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" in script
    assert "upscale_latent(upscaler, dit_to_vae_latents(vae, draft.video))" in script
    assert "sample_stage(vae_to_dit_latents(vae, upscaled), draft.audio, sigmas[-4:]" in script
    assert "seed = seed + 10000" in script and "seed = seed + 20000" in script
    assert (
        "sigmas = tensor::vector([1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0])"
        in script
    )
    # Request values landed in the var block only.
    assert 'model_path = "/models/ltx-2.5-22b-distilled--q4_k_m.gguf"' in script
    assert 'text_path = "/router-models/companions/t5xxl.safetensors"' in script
    assert 'vae_path = "/router-models/companions/ltx-vae.safetensors"' in script
    assert 'audio_vae_path = "/router-models/companions/audio_vae.safetensors"' in script
    assert (
        'hires_model_path = "/router-models/companions/lora/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"'
        in script
    )
    assert 'lora_paths = ["/router-models/companions/lora/sulphur_kissing.safetensors"]' in script
    assert "lora_strengths = [0.8]" in script
    assert 'first_frame_paths = ["input/web-uploads/beloved-first.png"]' in script
    assert "last_frame_paths = []" in script
    assert "first_frame_mode = 1" in script  # start frame replaces the first latent frame
    assert 'output_path = "output/beloved-deadbeef.mp4"' in script
    assert 'prompt = "the couple walks together"' in script
    assert "seed = 1234" in script
    assert "width = 1152" in script and "height = 768" in script
    assert "frames = 49" in script and "fps = 24" in script
    # Function-body locals with the same names are untouched.
    assert "width = size[0] * 32" in script
    # The conditioned frame is read from the uploaded server-side media.
    assert "image::load(spec.path)" in script


def test_dgl_render_script_escapes_prompt_and_conditions_both_ends(proxy):
    """A quoted, multi-line prompt survives; start+end frames use the template auto mode."""
    script = proxy._dgl_render_script(
        _DGL_COMPONENTS,
        [],
        640,
        640,
        33,
        12,
        7,
        'she said "hi"\nand waved',
        "input/web-uploads/a.png",
        "input/web-uploads/b.png",
        "output/beloved-x.mp4",
    )
    assert 'prompt = "she said \\"hi\\"\\nand waved"' in script
    assert 'first_frame_paths = ["input/web-uploads/a.png"]' in script
    assert 'last_frame_paths = ["input/web-uploads/b.png"]' in script
    assert "first_frame_mode = 0" in script  # auto: both ends condition
    assert "lora_paths = []" in script and "lora_strengths = []" in script
    # The template always muxes audio from the audio VAE.
    assert "audio_vae_decode" in script and "audio = output_audio" in script


def test_dgl_output_size_multiples_of_64_capped(proxy):
    """DGL output sides are multiples of 64, capped at 1280, near 0.9 MP at the input aspect."""
    w, h = proxy._dgl_output_size(768, 512)
    assert w % 64 == 0 and h % 64 == 0
    assert max(w, h) <= 1280
    w2, h2 = proxy._dgl_output_size(512, 768)  # portrait equivalent
    assert w2 % 64 == 0 and h2 % 64 == 0
    assert max(w2, h2) <= 1280


def test_dgl_output_size_reads_dimensions_from_image_value(proxy):
    """The init/end image overrides the given width/height with the image's own size."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1280, 640), (20, 40, 60)).save(buf, format="PNG")
    image_data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    w, h = proxy._dgl_output_size(768, 512, image_data_url)
    assert (w, h) == (1280, 704)  # snapped up to the 64-step grid

    buf = io.BytesIO()
    Image.new("RGB", (640, 1280), (20, 40, 60)).save(buf, format="PNG")
    portrait = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    w2, h2 = proxy._dgl_output_size(768, 512, portrait)
    assert (w2, h2) == (704, 1280)

    # A value that is not a real image leaves the requested size alone.
    w3, h3 = proxy._dgl_output_size(768, 512, "data:image/png;base64,not-real-png")
    assert (w3, h3) == proxy._dgl_output_size(768, 512)


def _dgl_route_setup(proxy, monkeypatch, tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "_video_profile_info", lambda _m: ({"fps": 24, "width": 768, "height": 512}, True))
    monkeypatch.setattr(proxy, "_dgl_required_components", lambda m, wa: dict(_DGL_COMPONENTS))


def test_generate_video_quality_high_routes_to_dgl(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """quality=high uploads the start frame, submits the template job, polls, and extracts MP4 media."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    mp4_b64 = base64.b64encode(fake_mp4).decode("ascii")
    calls: list[tuple[str, dict]] = []
    poll_state = {"n": 0}

    async def _fake_post(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/sdcpp/v1/media/upload"):
            # Encode the real server rule: the name must end in a supported
            # media extension that matches the uploaded header.
            name = kwargs["params"]["name"]
            ok_extensions = (".png", ".jpeg", ".jpg", ".gif", ".webp", ".mp4", ".webm", ".avi")
            if not name.endswith(ok_extensions):
                resp.status_code = 400
                resp.text = "Expected a PNG, JPEG, GIF, WebP, MP4, WebM, AVI, WAV, MP3, FLAC, or Ogg file name"
                return resp
            body = kwargs.get("content") or b""
            if name.endswith(".png") and not body.startswith(b"\x89PNG"):
                resp.status_code = 400
                resp.text = "expected a PNG file name for the uploaded header"
                return resp
            if name.endswith(".jpeg") and not body.startswith(b"\xff\xd8\xff"):
                resp.status_code = 400
                resp.text = "expected a JPEG file name for the uploaded header"
                return resp
            ext = name.rsplit(".", 1)[1]
            resp.json.return_value = {"root": "input", "path": f"web-uploads/beloved-first-abc.{ext}"}
        elif url.endswith("/sdcpp/v1/dgl/jobs"):
            resp.json.return_value = {"id": "dgl-job-1"}
        else:
            resp.json.return_value = {"data": [{"b64_json": mp4_b64}]}
        return resp

    async def _fake_get(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if "/jobs/dgl-job-1" in url:
            poll_state["n"] += 1
            if poll_state["n"] >= 2:
                resp.json.return_value = {
                    "status": "completed",
                    "result": {"media": [{"b64_json": mp4_b64, "mime_type": "video/mp4"}]},
                }
            else:
                resp.json.return_value = {"status": "queued"}
        else:
            resp.json.return_value = {"status": "queued"}
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock(side_effect=_fake_get)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "high",
            "prompt": "the couple walks together",
            "ref_images": [_1px],
            "with_audio": True,
            "output_format": "video",
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    # The start frame is uploaded as server-side media first.
    uploads = [c for c in calls if c[0].endswith("/sdcpp/v1/media/upload")]
    assert len(uploads) == 1
    assert uploads[0][1]["params"]["name"] == "beloved-first.png"
    dgl_posts = [c for c in calls if c[0].endswith("/sdcpp/v1/dgl/jobs")]
    assert len(dgl_posts) == 1
    assert "script" not in dgl_posts[0][1]["json"]  # the DGL API takes "source"
    script = dgl_posts[0][1]["json"]["source"]
    assert "load_latent_upscaler" in script
    assert "upscale_latent" in script
    assert "sigmas[-4:]" in script
    assert "make_rng(rng_type, seed = seed + 10000)" in script
    assert "seed + 20000" in script
    assert "image::load(spec.path)" in script
    assert "video::save" in script
    assert "input/web-uploads/beloved-first-abc.png" in script
    assert 'model_path = "/models/ltx-2.5-22b-distilled--q4_k_m.gguf"' in script
    assert any(c[0].endswith("/sdcpp/v1/jobs/dgl-job-1") for c in calls)
    # No native single-stage vid_gen call for quality=high.
    assert not any(c[0].endswith("/sdcpp/v1/vid_gen") for c in calls)
    body = resp.json()
    assert body["data"][0]["b64_json"]
    assert "url" not in body["data"][0]


def test_generate_video_quality_high_uploads_jpeg_frame_with_jpeg_extension(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """A JPEG start frame uploads under the jpeg spelling the media store expects."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="JPEG")
    jpeg_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    calls: list[tuple[str, dict]] = []

    async def _fake_post(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/sdcpp/v1/media/upload"):
            resp.json.return_value = {"root": "input", "path": "web-uploads/beloved-first-abc.jpeg"}
        else:
            resp.json.return_value = {"id": "dgl-job-3"}
        return resp

    async def _fake_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "/jobs/dgl-job-3" in url:
            resp.json.return_value = {
                "status": "completed",
                "result": {"media": [{"b64_json": base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode("ascii")}]},
            }
        else:
            resp.json.return_value = {"status": "queued"}
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock(side_effect=_fake_get)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "high",
            "prompt": "the couple walks together",
            "ref_images": [jpeg_url],
            "output_format": "video",
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    uploads = [c for c in calls if c[0].endswith("/sdcpp/v1/media/upload")]
    assert len(uploads) == 1
    assert uploads[0][1]["params"]["name"] == "beloved-first.jpeg"


def test_generate_video_quality_high_fetches_saved_output_when_result_has_no_media(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """When the finished job carries no inline media, the saved output file is fetched back."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    saved: dict[str, str] = {"path": ""}
    calls: list[tuple[str, dict]] = []

    async def _fake_post(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/sdcpp/v1/media/upload"):
            resp.json.return_value = {"root": "input", "path": "web-uploads/beloved-first-abc.png"}
        else:
            resp.json.return_value = {"id": "dgl-job-2"}
        return resp

    async def _fake_get(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        resp.status_code = 200
        if "/jobs/dgl-job-2" in url:
            resp.json.return_value = {"status": "completed", "result": {"type": "void"}}
        else:
            saved["path"] = kwargs.get("params", {}).get("path", "")
            resp.content = fake_mp4
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock(side_effect=_fake_get)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "high",
            "prompt": "the couple walks together",
            "ref_images": [_1px],
            "output_format": "video",
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert base64.b64decode(body["data"][0]["b64_json"]) == fake_mp4
    assert body["data"][0]["mime"] == "video/mp4"
    # The fetch hit the view endpoint for the saved output path.
    assert saved["path"], "the output file was never fetched"
    script = next(c for c in calls if c[0].endswith("/sdcpp/v1/dgl/jobs"))[1]["json"]["source"]
    wanted = script.split('output_path = "')[1].split('"')[0]
    assert saved["path"] == wanted.split("/", 1)[1]


def test_generate_video_quality_high_stitches_keyframe_segments(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """quality=high with keyframes renders one FLF2V take per adjacent pair and stitches them."""
    import io

    from PIL import Image

    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    mp4_b64 = base64.b64encode(fake_mp4).decode("ascii")
    scripts: list[str] = []
    uploads: list[str] = []

    def _png(color: tuple[int, int, int]) -> str:
        buf = io.BytesIO()
        Image.new("RGB", (2, 2), color).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    async def _fake_post(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/sdcpp/v1/media/upload"):
            # Same rule the real server enforces: supported extension, matching header.
            name = kwargs["params"]["name"]
            body = kwargs.get("content") or b""
            if not name.endswith((".png", ".jpeg", ".jpg", ".gif", ".webp")) or (
                name.endswith(".png") and not body.startswith(b"\x89PNG")
            ):
                resp.status_code = 400
                resp.text = "bad upload name"
                return resp
            uploads.append(name)
            resp.json.return_value = {"root": "input", "path": f"web-uploads/upload-{len(uploads)}.png"}
        elif url.endswith("/sdcpp/v1/dgl/jobs"):
            scripts.append(kwargs["json"]["source"])
            resp.json.return_value = {"id": f"dgl-job-{len(scripts)}"}
        else:
            resp.json.return_value = {"data": [{"b64_json": mp4_b64}]}
        return resp

    async def _fake_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "status": "completed",
            "result": {"media": [{"b64_json": mp4_b64, "mime_type": "video/mp4"}]},
        }
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock(side_effect=_fake_get)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    stitched: dict = {}

    def _fake_stitch(takes, model, output_format, fps, **kwargs):
        stitched["takes"] = takes
        stitched["kwargs"] = kwargs
        return {"id": "stitched", "object": "video", "model": model, "data": [{"b64_json": mp4_b64, "mime": "video/mp4"}]}

    monkeypatch.setattr(proxy, "_stitch_takes", _fake_stitch)

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "keyframes",
            "quality": "high",
            "prompt": "she turns toward the light",
            "keyframes": [_png((255, 0, 0)), _png((255, 0, 0)), _png((0, 0, 255))],
            # The app always sends the whole clip's frame count alongside the
            # duration: 97 frames must be divided across the two segments.
            "frames": 97,
            "duration_seconds": 4,
            "with_audio": True,
            "output_format": "video",
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mime"] == "video/mp4"
    assert body["data"][0]["b64_json"]
    # Two adjacent pairs -> two DGL jobs, and both frames of every take uploaded.
    assert len(scripts) == 2
    assert len(uploads) == 4
    first_paths = [re.search(r'(?m)^\s*first_frame_paths = \["([^"]+)"\]$', s).group(1) for s in scripts]
    assert first_paths[0] != first_paths[1]
    # Every take is anchored to its photos and carries the bridge cue.
    for script in scripts:
        assert "image::load(spec.path)" in script
        assert "Smooth, realistic continuous motion" in script
        assert re.search(r"(?m)^\s*frames = 49$", script), "frames were not divided across segments"
    # One coherent seed across the takes.
    seeds = [re.search(r"(?m)^\s*seed = (\d+)$", s).group(1) for s in scripts]
    assert seeds[0] == seeds[1]
    # The takes were stitched into one clip, not returned separately.
    assert len(stitched["takes"]) == 2
    assert stitched["kwargs"]["keep_audio"] is True


def test_generate_video_quality_high_composes_start_frame_from_face_profiles_only(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """A couple scene with no scene photo composes its start frame from the saved faces."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    mp4_b64 = base64.b64encode(fake_mp4).decode("ascii")
    scripts: list[str] = []
    uploads: list[str] = []
    composed: dict = {}

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )

    async def _fake_compose(sd_url, ref_images, prompt_text, width, height, *, face_profiles=None, composition_prompt=None):
        composed["ref_images"] = list(ref_images)
        composed["face_groups"] = [len(group) for group in (face_profiles or [])]
        composed["prompt"] = prompt_text
        return _1px

    monkeypatch.setattr(proxy, "_compose_reference_start_frame", _fake_compose)

    async def _fake_post(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/sdcpp/v1/media/upload"):
            uploads.append(kwargs["params"]["name"])
            resp.json.return_value = {"root": "input", "path": f"web-uploads/upload-{len(uploads)}.png"}
        elif url.endswith("/sdcpp/v1/dgl/jobs"):
            scripts.append(kwargs["json"]["source"])
            resp.json.return_value = {"id": f"dgl-job-{len(scripts)}"}
        else:
            resp.json.return_value = {"data": [{"b64_json": mp4_b64}]}
        return resp

    async def _fake_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "status": "completed",
            "result": {"media": [{"b64_json": mp4_b64, "mime_type": "video/mp4"}]},
        }
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock(side_effect=_fake_get)
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "high",
            "prompt": "the couple dances in the kitchen",
            "face_profiles": [[_1px], [_1px]],
            "output_format": "video",
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    # The start frame was composed from the two face groups alone.
    assert composed["ref_images"] == []
    assert composed["face_groups"] == [1, 1]
    assert composed["prompt"] == "the couple dances in the kitchen"
    # The composed still anchors the render as its first frame.
    assert len(uploads) == 1
    assert uploads[0] == "beloved-first.png"
    assert len(scripts) == 1
    assert re.search(r'(?m)^\s*first_frame_paths = \["input/web-uploads/upload-1\.png"\]$', scripts[0])
    body = resp.json()
    assert body["data"][0]["b64_json"]


def test_generate_video_quality_draft_stays_native_vid_gen(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """quality=draft (or missing) keeps the single-stage /sdcpp/v1/vid_gen path and never calls DGL."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    monkeypatch.setattr(proxy, "_dgl_required_components", lambda m, wa: (_ for _ in ()).throw(AssertionError("DGL must not be used for draft quality")))
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    client = _mock_sd_client(
        proxy,
        monkeypatch,
        post_response={"id": "vid-1", "status": "completed", "data": [{"b64_json": base64.b64encode(fake_mp4).decode("ascii")}]},
    )
    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "draft",
            "prompt": "the couple walks together",
            "ref_images": [_1px],
            "output_format": "video",
        },
    )
    assert resp.status_code == 200, resp.text
    assert any(c.kwargs["json"] is not None for c in client.post.call_args_list)
    assert any(c.args[0].endswith("/sdcpp/v1/vid_gen") for c in client.post.call_args_list)
    assert not any(c.args[0].endswith("/sdcpp/v1/dgl/jobs") for c in client.post.call_args_list)


def test_generate_video_quality_high_missing_component_returns_502(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """quality=high with a missing DGL component returns a clear HTTP 502, not a silent degrade."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    monkeypatch.setattr(
        proxy,
        "_dgl_required_components",
        lambda m, wa: (_ for _ in ()).throw(
            HTTPException(
                status_code=502,
                detail="quality=high DGL pipeline is missing installed component(s): latent upscaler ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors. Install it under the router models companions folder and reindex, or use quality=draft.",
            )
        ),
    )
    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "high",
            "prompt": "the couple walks together",
            "ref_images": [_1px],
            "output_format": "video",
        },
    )
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert "missing installed component" in body.get("detail", "")


def test_generate_video_quality_high_dgl_endpoint_missing_returns_502(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """quality=high when sd-server lacks the DGL endpoint returns a clear actionable HTTP 502."""
    _dgl_route_setup(proxy, monkeypatch, tmp_path)
    calls: list[tuple[str, dict]] = []

    async def _fake_post(url, **kwargs):
        calls.append((url, kwargs))
        resp = MagicMock()
        if url.endswith("/sdcpp/v1/media/upload"):
            resp.status_code = 200
            resp.json.return_value = {"root": "input", "path": "web-uploads/beloved-first-abc.png"}
        else:
            resp.status_code = 404
            resp.text = "Not Found"
        return resp

    client = MagicMock()
    client.post = AsyncMock(side_effect=_fake_post)
    client.get = AsyncMock()
    monkeypatch.setattr(proxy, "client_sd_httpx", client)

    _1px = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "ltx-2.5-22b-distilled:q4_k_m",
            "mode": "reference",
            "quality": "high",
            "prompt": "the couple walks together",
            "ref_images": [_1px],
            "output_format": "video",
        },
    )
    assert resp.status_code == 502, resp.text
    body = resp.json()
    detail = body.get("detail", "")
    assert "DGL" in detail or "dgl" in detail.lower()
    assert "404" not in detail  # actionable message, not a raw status leak
    assert not any(c[0].endswith("/sdcpp/v1/jobs/") for c in calls)


# ---------------------------------------------------------------------------
# 3e. WanGP render host (generic Alpaca video backend via its MCP service)
# ---------------------------------------------------------------------------

_WANGP_PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
_WANGP_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
_WANGP_MP4_B64 = base64.b64encode(_WANGP_MP4).decode("ascii")


def _wangp_png(color: tuple[int, int, int]) -> str:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _wangp_stub(proxy, monkeypatch, tmp_path, *, states=None, submit_error=None):
    """Replace the WanGP backend with an in-memory double; returns the recorded calls."""
    import wangp_backend

    clips_dir = tmp_path / "clips"
    clips_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(proxy, "video_clips_dir", lambda: clips_dir)
    monkeypatch.setattr(proxy, "_TAKE_RETRY_PAUSE_S", 0.0)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(proxy, "active_wangp_model", None)
    monkeypatch.setattr(proxy, "active_wangp_started_at", None)

    record: dict = {
        "uploads": [],
        "submits": [],
        "cancels": [],
        "progress": [],
        "prepared": 0,
        "prepared_at_submit": [],
        "active_at_prepare": [],
        "active_during_job": [],
        "clips_dir": clips_dir,
    }

    async def _prepare_cards():
        record["prepared"] += 1
        record["active_at_prepare"].append(proxy.active_wangp_model)

    async def _upload_media(filename, blob):
        record["uploads"].append((filename, blob))
        return f"@documents/uploads/x/{filename}"

    async def _submit(settings, request_id):
        record["submits"].append((settings, request_id))
        record["prepared_at_submit"].append(record["prepared"])
        if submit_error is not None:
            raise submit_error
        return f"job-{len(record['submits'])}"

    remaining = list(states or [])

    async def _job_state(job_id, wait_s=None):
        record["active_during_job"].append(proxy.active_wangp_model)
        state = remaining.pop(0) if remaining else {"done": True, "result": {"success": True}}
        if isinstance(state, Exception):
            raise state
        return {"job_id": job_id, **state}

    async def _fetch(state):
        if not (state.get("result") or {}).get("success"):
            return []
        return [{"b64_json": _WANGP_MP4_B64, "mime": "video/mp4", "output_format": "video"}]

    async def _cancel(job_id):
        record["cancels"].append(job_id)

    monkeypatch.setattr(proxy, "_prepare_wangp_cards", _prepare_cards)
    # make_on_the_cards listens on this event; each test gets its own so it binds
    # to that test's request loop instead of the loop of the previous test.
    monkeypatch.setattr(proxy, "_voice_heard", asyncio.Event())
    monkeypatch.setattr(wangp_backend, "upload_media", _upload_media)
    monkeypatch.setattr(wangp_backend, "submit_video_job", _submit)
    monkeypatch.setattr(wangp_backend, "job_state", _job_state)
    monkeypatch.setattr(wangp_backend, "fetch_result_media", _fetch)
    monkeypatch.setattr(wangp_backend, "cancel_job", _cancel)
    monkeypatch.setattr(
        proxy,
        "update_active_request_progress",
        lambda _rid, **kw: record["progress"].append(kw.get("response_chunk", "")),
    )
    return record


def test_generate_video_wangp_model_renders_through_service(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """A wangp/ model is driven through the WanGP service, tracked in the monitor, and stored."""
    calls = _wangp_stub(
        proxy,
        monkeypatch,
        tmp_path,
        states=[
            {"done": False, "progress": {"phase": "sampling", "status": "Sampling step 5/20"}},
            {"done": True, "result": {"success": True, "gallery_items": [{"media_id": "video:1"}]}},
        ],
    )
    loaded: list[str] = []

    async def _ensure(model):
        loaded.append(model)

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", _ensure)

    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "prompt": "she turns toward the window",
            "init_image": _WANGP_PNG,
            "seed": 1234,
            "fps": 16,
            "frames": 33,
            "size": "832x480",
            "with_audio": True,
            "output_format": "video",
            "ephemeral": False,
            "lora": ["motion-addon:0.7"],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"] == "wangp/i2v_2_2"
    assert body["data"][0]["b64_json"] == _WANGP_MP4_B64
    # sd-server is never asked to load anything for a WanGP render.
    assert loaded == []
    # The cards were drained through the proxy's arbitration before submitting.
    assert calls["prepared"] == 1
    assert calls["prepared_at_submit"] == [1]
    # The start frame was uploaded as a file the service can read.
    assert len(calls["uploads"]) == 1
    assert calls["uploads"][0][1] == base64.b64decode(_WANGP_PNG.split(",", 1)[1])
    # Settings carry the generic request's shape.
    settings, request_key = calls["submits"][0]
    assert settings["model_type"] == "i2v_2_2"
    assert settings["prompt"] == "she turns toward the window"
    assert settings["resolution"] == "832x480"
    assert settings["video_length"] == 33
    assert settings["seed"] == 1234
    assert settings["image_prompt_type"] == "S"
    assert settings["image_start"].startswith("@documents/uploads/")
    assert "image_end" not in settings
    assert settings["activated_loras"] == ["motion-addon.safetensors"]
    assert settings["loras_multipliers"] == "0.7"
    assert request_key.endswith("-0")
    # Progress lines reach the request registry the monitor reads.
    assert any("Sampling step 5/20" in chunk for chunk in calls["progress"])
    # The monitor saw the WanGP model and the finished request.
    assert proxy.register_active_request.call_args.args[1] == "wangp/i2v_2_2"
    assert proxy.complete_active_request.called
    # A non-ephemeral render lands in the clip store.
    assert len(list(calls["clips_dir"].iterdir())) == 1
    assert not proxy.sd_execution_lock.locked()
    # The monitor sees WanGP holding the card during the render, then idle.
    assert calls["active_at_prepare"] == ["wangp/i2v_2_2"]
    assert set(calls["active_during_job"]) == {"wangp/i2v_2_2"}
    assert proxy.active_wangp_model is None
    assert proxy.last_wangp_model == "wangp/i2v_2_2"


def test_generate_video_wangp_keyframes_stitch_segments(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """Ordered keyframes become adjacent start/end WanGP segments with one shared seed."""
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    stitched: dict = {}

    def _fake_stitch(takes, model, output_format, fps, **kwargs):
        stitched["takes"] = takes
        stitched["model"] = model
        return {
            "id": "stitched",
            "object": "video",
            "model": model,
            "data": [{"b64_json": _WANGP_MP4_B64, "mime": "video/mp4", "output_format": "video"}],
        }

    monkeypatch.setattr(proxy, "_stitch_takes", _fake_stitch)
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "mode": "keyframes",
            "prompt": "she turns toward the light",
            "keyframes": [_wangp_png((255, 0, 0)), _wangp_png((255, 0, 0)), _wangp_png((0, 0, 255))],
            "frames": 65,
            "duration_seconds": 4,
            "fps": 16,
            "output_format": "video",
            "ephemeral": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(calls["submits"]) == 2
    first, second = calls["submits"]
    for settings, _key in (first, second):
        assert settings["image_prompt_type"] == "SE"
        assert "Smooth, realistic continuous motion" in settings["prompt"]
        # 65 frames over two segments is 33 per take, not 65 each.
        assert settings["video_length"] == 33
    assert first[0]["image_start"] != second[0]["image_start"]
    assert first[0]["image_end"] and second[0]["image_end"]
    # Four uploads: keyframes 1,2 for the first pair and 2,3 for the second pair.
    assert len(calls["uploads"]) == 4
    assert calls["uploads"][1][1] == calls["uploads"][2][1]
    assert first[0]["seed"] == second[0]["seed"]
    assert first[1].endswith("-0") and second[1].endswith("-1")
    assert stitched["model"] == "wangp/i2v_2_2"
    assert len(stitched["takes"]) == 2


def test_generate_video_wangp_job_failure_is_502_and_cancels(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    calls = _wangp_stub(
        proxy,
        monkeypatch,
        tmp_path,
        states=[{"done": True, "result": {"success": False, "errors": [{"message": "CUDA out of memory"}]}}],
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wangp/i2v_2_2", "prompt": "x", "init_image": _WANGP_PNG},
    )
    assert resp.status_code == 502
    assert "CUDA out of memory" in resp.json()["detail"]
    assert calls["cancels"] == ["job-1"]
    assert proxy.complete_active_request.called
    assert proxy.active_wangp_model is None


def test_generate_video_wangp_unavailable_retries_then_503(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    import wangp_backend

    monkeypatch.setattr(proxy, "_TAKE_MAX_RETRIES", 1)
    calls = _wangp_stub(
        proxy, monkeypatch, tmp_path, submit_error=wangp_backend.WangpUnavailable("WanGP is not reachable")
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wangp/i2v_2_2", "prompt": "x", "init_image": _WANGP_PNG},
    )
    assert resp.status_code == 503
    assert "WanGP is not reachable" in resp.json()["detail"]
    # Both attempts submitted under distinct retry keys.
    assert len(calls["submits"]) == 2
    assert calls["submits"][0][1].endswith("-0")
    assert calls["submits"][1][1].endswith("-0-r1")


def test_generate_video_wangp_lost_take_resubmits_new_request_key(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    import wangp_backend

    calls = _wangp_stub(
        proxy,
        monkeypatch,
        tmp_path,
        states=[wangp_backend.WangpUnavailable("WanGP restarted before this render finished.")],
    )
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wangp/i2v_2_2", "prompt": "x", "init_image": _WANGP_PNG, "with_audio": True},
    )
    assert resp.status_code == 200, resp.text
    assert calls["submits"][0][1].endswith("-0")
    assert calls["submits"][1][1].endswith("-0-r1")
    assert calls["cancels"] == ["job-1"]


@pytest.mark.asyncio
async def test_generate_video_wangp_voice_retry_uses_fresh_request_key(proxy, monkeypatch, tmp_path):
    """A replayed render (same request id) must not reuse an earlier WanGP request key."""
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    kwargs = {
        "model_type": "i2v_2_2",
        "payload": {"prompt": "x"},
        "prompt_text": "x",
        "segments": [{"init_image": _WANGP_PNG, "end_image": None}],
        "width": 512,
        "height": 512,
        "video_frames": 33,
        "fps": 16,
        "loras": None,
        "with_audio": True,
        "ephemeral": True,
        "output_format": "video",
        "restore_profiles": None,
        "start_image_bytes": None,
        "cast": None,
    }
    await proxy._generate_video_wangp("voice-retry", **kwargs)
    await proxy._generate_video_wangp("voice-retry", **kwargs)
    keys = [key for _settings, key in calls["submits"]]
    assert len(keys) == 2
    assert keys[0] != keys[1]
    assert keys[0].endswith("-0") and keys[1].endswith("-0")


def test_generate_video_wangp_timeout_is_502_and_cancels(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    monkeypatch.setattr(proxy, "_WANGP_JOB_TIMEOUT_S", -1.0)
    calls = _wangp_stub(proxy, monkeypatch, tmp_path, states=[{"done": False, "progress": None}])
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wangp/i2v_2_2", "prompt": "x", "init_image": _WANGP_PNG},
    )
    assert resp.status_code == 502
    assert "timed out" in resp.json()["detail"].lower()
    assert calls["cancels"] == ["job-1"]


def test_generate_video_wangp_model_works_for_beloved_app_requests(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """The Beloved app hits Alpaca like any other client, so its headers must not block WanGP."""
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={"model": "wangp/i2v_2_2", "prompt": "x", "init_image": _WANGP_PNG, "with_audio": True},
        headers={"X-Beloved-Request": "1"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "wangp/i2v_2_2"
    assert len(calls["submits"]) == 1
    assert calls["submits"][0][0]["model_type"] == "i2v_2_2"
    assert proxy.register_active_request.call_args.args[1] == "wangp/i2v_2_2"


@pytest.mark.asyncio
async def test_prepare_wangp_cards_drains_language_models_then_unloads_picture(proxy, monkeypatch):
    order = []

    async def _evict():
        order.append("evict")

    async def _leave():
        order.append("leave")

    monkeypatch.setattr(proxy, "PROXY_CO_RESIDENT_SD", False)
    monkeypatch.setattr(proxy, "_evict_models_for_wangp", _evict)
    monkeypatch.setattr(proxy, "_leave_picture_server", _leave)
    await proxy._prepare_wangp_cards()
    assert order == ["evict", "leave"]


@pytest.mark.asyncio
async def test_evict_models_for_wangp_unloads_every_engine_model(proxy, monkeypatch):
    calls = []

    async def _residents():
        calls.append(("list",))
        return (
            [{"id": "main-model", "_engine": "main"}, {"id": "vision-model", "_engine": "vision"}]
            if [c for c in calls if c == ("list",)] == [("list",)]
            else []
        )

    async def _wait(backend, priority):
        calls.append(("wait", backend, priority))

    async def _post(action, payload, engine=None):
        calls.append(("unload", action, payload, engine))

    async def _record(backend):
        calls.append(("record", backend))

    async def _release(engine, models, before, timeout=None):
        calls.append(("release", engine, tuple(models)))

    async def _vram(engine=proxy.ENGINE_MAIN):
        calls.append(("vram", engine))
        return 1234

    monkeypatch.setattr(proxy, "_all_engine_residents", _residents)
    monkeypatch.setattr(proxy, "_wait_for_requests_to_finish", _wait)
    monkeypatch.setattr(proxy, "post_router_model_action", _post)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", _record)
    monkeypatch.setattr(proxy, "_wait_release_for_engine", _release)
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", _vram)
    monkeypatch.setattr(proxy, "engine_uses_gpu", lambda engine: engine == "main")

    await proxy._evict_models_for_wangp()

    # Each model's own requests finish before it is asked to unload.
    assert ("wait", "main-model", proxy.PRIORITY_NORMAL) in calls
    assert ("wait", "vision-model", proxy.PRIORITY_NORMAL) in calls
    assert ("unload", "unload", "main-model", "main") in calls
    assert ("unload", "unload", "vision-model", "vision") in calls
    assert ("record", "main-model") in calls
    assert ("record", "vision-model") in calls
    # Only the GPU engine needs a VRAM release wait.
    assert ("release", "main", ("main-model",)) in calls
    assert not any(c[0] == "release" and c[1] == "vision" for c in calls)


@pytest.mark.asyncio
async def test_evict_models_for_wangp_restarts_engine_when_gpu_model_stays(proxy, monkeypatch):
    restarted = []

    async def _residents():
        return [{"id": "stuck-model", "_engine": "main"}]

    async def _noop(*args, **kwargs):
        return None

    async def _vram(engine=proxy.ENGINE_MAIN):
        return 100

    async def _restart():
        restarted.append(True)

    monkeypatch.setattr(proxy, "_all_engine_residents", _residents)
    monkeypatch.setattr(proxy, "_wait_for_requests_to_finish", _noop)
    monkeypatch.setattr(proxy, "post_router_model_action", _noop)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", _noop)
    monkeypatch.setattr(proxy, "_wait_release_for_engine", _noop)
    monkeypatch.setattr(proxy, "_get_gpu_vram_used_mib", _vram)
    monkeypatch.setattr(proxy, "engine_uses_gpu", lambda engine: True)
    monkeypatch.setattr(proxy, "_evict_llama_vram", _restart)

    await proxy._evict_models_for_wangp()
    assert restarted == [True]


def test_wangp_runtime_state_reports_the_active_render(proxy, monkeypatch):
    import wangp_backend

    monkeypatch.setattr(wangp_backend, "is_enabled", lambda: True)
    monkeypatch.setattr(wangp_backend, "cached_available", lambda: True)
    monkeypatch.setattr(proxy, "active_wangp_model", "wangp/i2v_2_2")
    monkeypatch.setattr(proxy, "last_wangp_model", "wangp/i2v_2_2")
    monkeypatch.setattr(proxy, "wangp_total_renders", 7)
    state = proxy.wangp_runtime_state()
    assert state == {
        "enabled": True,
        "online": True,
        "active_model": "wangp/i2v_2_2",
        "last_model": "wangp/i2v_2_2",
        "active_requests": 1,
        "total_requests": 7,
    }


@pytest.mark.asyncio
async def test_wangp_cancelled_request_cancels_remote_job(proxy, monkeypatch, tmp_path):
    """A dropped client or voice interruption stops the WanGP job, not just the HTTP wait."""
    import wangp_backend

    calls = _wangp_stub(proxy, monkeypatch, tmp_path)

    async def _blocking_job_state(job_id, wait_s=None):
        await asyncio.Event().wait()

    monkeypatch.setattr(wangp_backend, "job_state", _blocking_job_state)
    task = asyncio.create_task(
        proxy._generate_video_wangp(
            "req-1",
            "i2v_2_2",
            {"prompt": "x"},
            "x",
            [{"init_image": _WANGP_PNG}],
            64,
            64,
            33,
            16,
            loras=None,
            with_audio=False,
            ephemeral=True,
            output_format="video",
            restore_profiles=None,
            start_image_bytes=None,
            cast=None,
        )
    )
    for _ in range(100):
        if calls["submits"]:
            break
        await asyncio.sleep(0.01)
    assert calls["submits"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls["cancels"] == ["job-1"]


def test_generate_video_wangp_lora_identifier_passes_through_unchanged(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    name = "soft_motion_v1.safetensors"
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "prompt": "x",
            "init_image": _WANGP_PNG,
            "with_audio": True,
            "lora": [{"name": name, "strength": 0.8}],
        },
    )
    assert resp.status_code == 200, resp.text
    settings = calls["submits"][0][0]
    assert settings["activated_loras"] == [name]
    assert settings["loras_multipliers"] == "0.8"


def test_generate_video_wangp_lora_never_reads_the_sd_lora_folder(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """A WanGP add-on is not an sd-server LoRA: the local folder is never consulted."""
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "motion", {"label": "Motion", "video": True, "models": ["ltx"], "strength": 0.7})
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "prompt": "x",
            "init_image": _WANGP_PNG,
            "with_audio": True,
            "lora": ["soft_motion_v1.safetensors:0.8"],
        },
    )
    assert resp.status_code == 200, resp.text
    assert calls["submits"][0][0]["activated_loras"] == ["soft_motion_v1.safetensors"]


def test_generate_video_wangp_rejects_path_like_lora(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "prompt": "x",
            "init_image": _WANGP_PNG,
            "lora": ["../other:0.5"],
        },
    )
    assert resp.status_code == 400
    assert "not valid" in resp.json()["detail"].lower()
    assert calls["submits"] == []


def test_image_loras_catalog_for_wangp_model_is_empty(proxy_client, proxy, monkeypatch, tmp_path):
    """The Gateway reads this catalog to pick add-ons: sd-server LoRAs must never appear for a WanGP model."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    place = _make_video_lora_folder(tmp_path, monkeypatch, proxy)
    _write_lora(place, "motion", {"label": "Motion", "video": True, "models": ["ltx"], "strength": 0.7})
    wangp_resp = proxy_client.get("/v1/images/loras", params={"model": "wangp/i2v_2_2"})
    assert wangp_resp.status_code == 200
    assert wangp_resp.json()["loras"] == []
    sd_resp = proxy_client.get("/v1/images/loras", params={"model": "ltx-2"})
    assert sd_resp.status_code == 200
    assert [lora["name"] for lora in sd_resp.json()["loras"]] == ["motion"]


def test_wangp_lora_notes_give_discreet_public_names(proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path):
    """The app only sees curated public add-on names; raw host identifiers stay server-side."""
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    data = tmp_path / "data"
    data.mkdir(parents=True)
    (data / "wangp_loras.json").write_text(
        json.dumps([
            {"file": "internal_motion_a.safetensors", "name": "soft_motion", "label": "Soft Motion", "strength": 0.6},
            {"file": "internal_motion_b.safetensors", "name": "film_look", "label": "Film Look", "strength": 0.5},
            {"file": "internal_unlisted.safetensors"},
        ]),
        encoding="utf-8",
    )
    catalog = proxy_client.get("/v1/images/loras", params={"model": "wangp/i2v_2_2"})
    assert catalog.status_code == 200
    loras = catalog.json()["loras"]
    assert [lora["name"] for lora in loras] == ["soft_motion", "film_look"]
    assert "internal_motion_a" not in catalog.text
    assert all(lora["video"] and lora["fits"] for lora in loras)
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "prompt": "x",
            "init_image": _WANGP_PNG,
            "with_audio": True,
            "lora": [{"name": "soft_motion", "strength": 0.8}, "film_look"],
        },
    )
    assert resp.status_code == 200, resp.text
    settings = calls["submits"][0][0]
    assert settings["activated_loras"] == ["internal_motion_a.safetensors", "internal_motion_b.safetensors"]
    assert settings["loras_multipliers"] == "0.8;0.5"


def test_wangp_lora_notes_bundle_matched_files_under_one_public_addon(
    proxy_client, proxy, monkeypatch, stub_sd_load, tmp_path
):
    """A grouped pair is one selectable add-on and expands to both files on the render host."""
    calls = _wangp_stub(proxy, monkeypatch, tmp_path)
    data = tmp_path / "data"
    data.mkdir(parents=True)
    (data / "wangp_loras.json").write_text(
        json.dumps([
            {
                "files": ["internal_high.safetensors", "internal_low.safetensors"],
                "name": "natural_motion",
                "label": "Natural Motion",
                "strength": 0.7,
            },
        ]),
        encoding="utf-8",
    )
    catalog = proxy_client.get("/v1/images/loras", params={"model": "wangp/i2v_2_2"})
    assert catalog.status_code == 200
    loras = catalog.json()["loras"]
    assert [(lora["name"], lora["label"]) for lora in loras] == [("natural_motion", "Natural Motion")]
    assert "internal_" not in catalog.text
    resp = proxy_client.post(
        "/v1/videos/generations",
        json={
            "model": "wangp/i2v_2_2",
            "prompt": "x",
            "init_image": _WANGP_PNG,
            "with_audio": True,
            "lora": ["natural_motion"],
        },
    )
    assert resp.status_code == 200, resp.text
    settings = calls["submits"][0][0]
    assert settings["activated_loras"] == ["internal_high.safetensors", "internal_low.safetensors"]
    assert settings["loras_multipliers"] == "0.7;0.7"


def test_video_models_catalog_merges_wangp_entries(proxy_client, proxy, monkeypatch):
    import wangp_backend

    async def _available():
        return True

    async def _catalog():
        return [{"id": "wangp/i2v_2_2", "object": "model", "owned_by": "wangp"}]

    monkeypatch.setattr(wangp_backend, "available", _available)
    monkeypatch.setattr(wangp_backend, "video_catalog", _catalog)
    client = _mock_sd_client(proxy, monkeypatch, post_response={"data": []})

    async def _get_models(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": [{"id": "ltx-2", "object": "model"}]}
        return resp

    client.get = AsyncMock(side_effect=_get_models)
    resp = proxy_client.get("/v1/videos/models")
    assert resp.status_code == 200
    assert [entry["id"] for entry in resp.json()["data"]] == ["ltx-2", "wangp/i2v_2_2"]


def test_video_models_catalog_without_sd_data_keeps_wangp_entries(proxy_client, proxy, monkeypatch):
    import wangp_backend

    async def _available():
        return True

    async def _catalog():
        return [{"id": "wangp/i2v_2_2", "object": "model", "owned_by": "wangp"}]

    monkeypatch.setattr(wangp_backend, "available", _available)
    monkeypatch.setattr(wangp_backend, "video_catalog", _catalog)
    _mock_sd_client(proxy, monkeypatch, caps={"current_mode": "video"})
    monkeypatch.setattr(
        proxy,
        "iter_all_sd_models",
        lambda: [("ltx-2", "blob", {"media_type": "video"})],
    )
    resp = proxy_client.get("/v1/videos/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["current_mode"] == "video"
    assert [entry["id"] for entry in body["data"]] == ["ltx-2", "wangp/i2v_2_2"]


def test_video_models_catalog_omits_wangp_when_catalog_fails(proxy_client, proxy, monkeypatch):
    import wangp_backend

    async def _available():
        return True

    async def _catalog():
        raise wangp_backend.WangpError("catalog failed")

    monkeypatch.setattr(wangp_backend, "available", _available)
    monkeypatch.setattr(wangp_backend, "video_catalog", _catalog)
    client = _mock_sd_client(proxy, monkeypatch, post_response={"data": []})

    async def _get_models(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": [{"id": "ltx-2", "object": "model"}]}
        return resp

    client.get = AsyncMock(side_effect=_get_models)
    resp = proxy_client.get("/v1/videos/models")
    assert resp.status_code == 200
    assert [entry["id"] for entry in resp.json()["data"]] == ["ltx-2"]


def test_video_workflows_api_lists_the_built_in_workflows(web):
    """The AI Video studio can discover its named workflows without the proxy up."""
    client = web.test_client()
    resp = client.get("/api/video/workflows")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["default"] == "ltx-quick-preview"
    ids = [item["id"] for item in data["workflows"]]
    assert ids == [
        "ltx-quick-preview",
        "ltx-best-quality",
        "ltx-photo-to-video",
        "ltx-story-keyframes",
        "ltx-with-sound",
    ]
    by_id = {item["id"]: item for item in data["workflows"]}
    assert by_id["ltx-quick-preview"]["quality"] == "draft"
    assert by_id["ltx-quick-preview"]["frames"] == 49
    assert by_id["ltx-best-quality"]["quality"] == "high"
    assert by_id["ltx-photo-to-video"]["requires_references"] == 1
    assert by_id["ltx-story-keyframes"]["mode"] == "stitch"
    assert by_id["ltx-with-sound"]["with_audio"] is True


def test_video_generate_applies_quick_preview_workflow_defaults(web, monkeypatch):
    captured = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"data": [{"url": "/tmp/out.mp4"}]}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    client = web.test_client()
    resp = client.post("/api/video/generate", json={"prompt": "A quiet morning", "workflow": "ltx-quick-preview"})
    assert resp.status_code == 200
    body = captured["json"]
    assert captured["url"].endswith("/v1/videos/generations")
    assert body["frames"] == 49
    assert body["fps"] == 24
    assert body["quality"] == "draft"
    assert "workflow" not in body
    assert "with_audio" not in body


def test_video_generate_workflow_defaults_can_be_overridden(web, monkeypatch):
    captured = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"data": []}

    def fake_post(url, **kwargs):
        captured["json"] = kwargs["json"]
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    client = web.test_client()
    resp = client.post("/api/video/generate", json={
        "prompt": "A walk in the park",
        "workflow": "ltx-best-quality",
        "frames": 33,
        "fps": 12,
        "quality": "draft",
        "temporal_tiling": 3,
    })
    assert resp.status_code == 200
    body = captured["json"]
    assert body["frames"] == 33
    assert body["fps"] == 12
    assert body["quality"] == "draft"
    assert body["temporal_tiling"] == 3


def test_video_generate_with_sound_workflow_enables_audio(web, monkeypatch):
    captured = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"data": []}

    def fake_post(url, **kwargs):
        captured["json"] = kwargs["json"]
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    client = web.test_client()
    resp = client.post("/api/video/generate", json={"prompt": "Evening rain", "workflow": "ltx-with-sound"})
    assert resp.status_code == 200
    body = captured["json"]
    assert body["frames"] == 49
    assert body["fps"] == 24
    assert body["with_audio"] is True


def test_video_generate_rejects_unknown_workflow(web, monkeypatch):
    calls = []
    monkeypatch.setattr("requests.post", lambda *a, **kw: calls.append((a, kw)))
    client = web.test_client()
    resp = client.post("/api/video/generate", json={"prompt": "Test", "workflow": "not-a-workflow"})
    assert resp.status_code == 400
    assert "Unknown video workflow" in resp.get_json()["error"]
    assert calls == []


def test_video_generate_without_workflow_keeps_original_payload_shape(web, monkeypatch):
    captured = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"data": []}

    def fake_post(url, **kwargs):
        captured["json"] = kwargs["json"]
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    client = web.test_client()
    resp = client.post("/api/video/generate", json={"prompt": "Just a test"})
    assert resp.status_code == 200
    body = captured["json"]
    assert body["frames"] == 30
    assert body["fps"] == 8
    assert body["temporal_tiling"] == 0
    assert "quality" not in body
    assert "with_audio" not in body
    assert "workflow" not in body


def test_video_workflow_controls_are_wired_in_dashboard_js():
    js = (REPO_ROOT / "web/static/js/dashboard.js").read_text(encoding="utf-8")
    assert "loadVideoWorkflows" in js
    assert "/api/video/workflows" in js
    assert "video-workflow" in js
    assert "videoApplyWorkflow" in js
    assert "body.workflow = videoState.workflow" in js



def test_video_generate_api_forwards_selected_loras(web, monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _FakeResp(200, {"status": "SUCCESS", "data": [{"url": "/tmp/lora.mp4"}]})

    monkeypatch.setattr("requests.post", fake_post)
    with web.test_client() as c:
        resp = c.post(
            "/api/video/generate",
            json={
                "workflow": "ltx-best-quality",
                "prompt": "A quiet walk together",
                "ref_images": ["data:image/png;base64,AAAA"],
                "lora": [{"name": "WarpedFunbags_I2V_LTXV25", "strength": 0.8}],
            },
        )
    assert resp.status_code == 200
    body = captured["json"]
    assert body["quality"] == "high"
    assert body["lora"] == [{"name": "WarpedFunbags_I2V_LTXV25", "strength": 0.8}]
    assert "workflow" not in body


def test_video_lora_controls_are_present_in_markup_and_dashboard_js():
    html = (REPO_ROOT / "web/templates/index.html").read_text(encoding="utf-8")
    for needle in ('id="video-lora-box"', 'id="video-lora-list"', 'id="video-lora-note"'):
        assert needle in html
    js = (REPO_ROOT / "web/static/js/dashboard.js").read_text(encoding="utf-8")
    for needle in ("loadVideoLoras", "/api/sd/loras?model=ltx-2.5", "videoState.selectedLoras", "body.lora = chosenLoras"):
        assert needle in js
    assert "!lora.beloved_only" not in js
    assert "lora && lora.video && lora.fits !== false" in js

def test_video_model_selector_and_model_forwarding_are_wired():
    html = (REPO_ROOT / "web/templates/index.html").read_text()
    js = (REPO_ROOT / "web/static/js/dashboard.js").read_text()
    assert 'id="video-model"' in html
    assert "fetch('/api/sd/models')" in js
    assert "function loadVideoModels" in js
    assert "id.includes('ltx-2.5')" in js
    assert js.count("body.model = videoState.model") == 1
    generate_start = js.index("async function generateVideo()")
    assert "if (videoState.model) body.model = videoState.model;" in js[generate_start:generate_start + 5000]


# --- LoRA/GIF native conversion and couple guard regressions ---

def _solid_gif_bytes(colors=("red", "blue")):
    from io import BytesIO

    from PIL import Image

    frames = [Image.new("RGB", (32, 32), color) for color in colors]
    buf = BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buf.getvalue()


def test_persist_take_items_converts_webm_to_real_gif(proxy, tmp_path, monkeypatch):
    gif_bytes = _solid_gif_bytes()
    webm_bytes = b"\x1aE\xdf\xa3fake-webm"
    calls = []

    def fake_to_gif(raw, suffix, fps=8):
        calls.append((raw, suffix, fps))
        return gif_bytes

    monkeypatch.setattr(proxy, "_transcode_video_to_gif", fake_to_gif)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    payload = [{"b64_json": base64.b64encode(webm_bytes).decode("ascii")}]

    ephemeral = proxy._persist_take_items(payload, "ltx-2.5", "gif", ephemeral=True, fps=12)
    assert calls == [(webm_bytes, ".webm", 12)]
    assert ephemeral[0]["mime"] == "image/gif"
    assert base64.b64decode(ephemeral[0]["b64_json"]) == gif_bytes
    assert "url" not in ephemeral[0] and "filename" not in ephemeral[0]

    saved = proxy._persist_take_items(payload, "ltx-2.5", "gif", ephemeral=False, fps=12)
    assert saved[0]["mime"] == "image/gif"
    assert saved[0]["filename"].endswith(".gif")
    saved_bytes = (tmp_path / "video_clips" / saved[0]["filename"]).read_bytes()
    assert saved_bytes == gif_bytes
    from PIL import Image
    with Image.open(tmp_path / "video_clips" / saved[0]["filename"]) as opened:
        assert opened.format == "GIF"
        assert getattr(opened, "n_frames", 1) == 2


def test_persist_take_items_gif_rejects_failed_conversion(proxy, monkeypatch):
    webm_bytes = b"\x1aE\xdf\xa3fake-webm"
    monkeypatch.setattr(proxy, "_transcode_video_to_gif", lambda *a, **k: None)
    with pytest.raises(proxy.HTTPException) as excinfo:
        proxy._persist_take_items(
            [{"b64_json": base64.b64encode(webm_bytes).decode("ascii")}],
            "ltx-2.5",
            "gif",
            ephemeral=True,
        )
    assert excinfo.value.status_code == 502
    assert "GIF conversion failed" in excinfo.value.detail


def test_transcode_video_to_gif_uses_ffmpeg_when_available(proxy, tmp_path):
    import shutil
    import subprocess

    from PIL import Image

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "tiny.avi"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=blue:s=32x32:d=0.5:r=8", "-c:v", "mpeg4", str(src)],
        check=True,
    )
    raw = src.read_bytes()
    out = proxy._transcode_video_to_gif(raw, ".avi", fps=8)
    assert out is not None and out.startswith(b"GIF8")
    with Image.open(__import__("io").BytesIO(out)) as opened:
        assert opened.format == "GIF"
        assert opened.size == (32, 32)
        assert getattr(opened, "n_frames", 1) >= 2


def test_frames_from_blob_decodes_video_for_gif_stitch(proxy, tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "tiny.avi"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=red:s=32x32:d=0.4:r=8", "-c:v", "mpeg4", str(src)],
        check=True,
    )
    raw = src.read_bytes()
    frames = proxy._frames_from_blob(raw, tmp_path, 0, fps=8)
    assert len(frames) >= 2
    assert all(path.suffix == ".png" and path.exists() for path in frames)


def test_stitch_takes_gif_from_video_takes_with_ffmpeg(proxy, tmp_path, monkeypatch):
    import shutil
    import subprocess

    from PIL import Image

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    takes = []
    for number, color in enumerate(("green", "blue"), start=1):
        src = tmp_path / f"take{number}.avi"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
             f"color=c={color}:s=32x32:d=0.4:r=8", "-c:v", "mpeg4", str(src)],
            check=True,
        )
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")
        takes.append(([{"b64_json": b64}], {"id": f"take-{number}"}))
    result = proxy._stitch_takes(takes, "ltx-2.5", "gif", 8)
    assert result["stitched"] is True
    assert result["segments"] == 2
    assert result["data"][0]["mime"] == "image/gif"
    raw = base64.b64decode(result["data"][0]["b64_json"])
    assert raw.startswith(b"GIF8")
    with Image.open(__import__("io").BytesIO(raw)) as opened:
        assert opened.format == "GIF"
        assert getattr(opened, "n_frames", 1) >= 2


def test_proxy_uses_caller_composition_prompt_without_hardcoded_couple_prompt(proxy):
    assert not hasattr(proxy, "_COMPOSITE_STILL_INSTRUCTION")
    assert not hasattr(proxy, "_composite_caption")
