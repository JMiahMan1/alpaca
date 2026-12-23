"""Hermetic packaging checks for the separate Prism llama.cpp engine.

Prism is an optional engine: the main llama-server and every service that
depends on it must keep working when Prism is down. These tests read the same
Dockerfile, compose file and metadata the deployment reads, so a broken port
mapping or a missing mount fails here rather than at container start. Nothing
here opens a socket or talks to Docker.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
COMPOSE_PATH = REPO / "docker-compose.yml"
DOCKERFILE_PATH = REPO / "Dockerfile.llama-server-prism"
GITIGNORE_PATH = REPO / ".gitignore"
ENV_EXAMPLE_PATH = REPO / ".env.example"
FLAGS_SCRIPT_PATH = REPO / "llama-server-flags.py"
MAIN_ENTRYPOINT_PATH = REPO / "llama-server-entrypoint.sh"
EXPECTED_STARTUP_FLAGS = "--host 0.0.0.0 --port 8080 --models-preset /router-models/models.ini"

PRISM_SERVICE = "llama-server-prism"
PRISM_TARBALL = (
    "https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    "prism-b12232-f702476/llama-prism-b12232-f702476-bin-linux-cuda-12.4-x64.tar.gz"
)


@pytest.fixture(scope="module")
def compose() -> dict:
    data = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and "services" in data
    return data


@pytest.fixture(scope="module")
def services(compose) -> dict:
    return compose["services"]


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return DOCKERFILE_PATH.read_text(encoding="utf-8")


def _env(service: dict) -> dict[str, str]:
    raw = service.get("environment") or {}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    return dict(str(item).split("=", 1) for item in raw)


def _volumes(service: dict) -> list[str]:
    return [str(v) for v in (service.get("volumes") or [])]


def _ports(service: dict) -> list[str]:
    return [str(p) for p in (service.get("ports") or [])]


def _entrypoint(service: dict) -> list[str]:
    raw = service.get("entrypoint") or []
    if isinstance(raw, str):
        return raw.split()
    return [str(part) for part in raw]


def test_dockerfile_pins_the_prism_release_tarball(dockerfile):
    """A moving URL could change flags or layout under an unrelated rebuild."""
    assert "FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04" in dockerfile
    assert f"ARG LLAMA_PRISM_TARBALL_URL={PRISM_TARBALL}" in dockerfile
    assert 'curl -fsSL "${LLAMA_PRISM_TARBALL_URL}" | tar -xz --strip-components=1 -C /prism' in dockerfile
    assert "ENV LD_LIBRARY_PATH=/prism" in dockerfile
    assert "WORKDIR /prism" in dockerfile
    assert "RUN test -x /prism/llama-server" in dockerfile


@pytest.mark.parametrize("dep", ["libgomp1", "curl", "ca-certificates"])
def test_dockerfile_installs_the_runtime_deps(dockerfile, dep):
    assert re.search(rf"\b{re.escape(dep)}\b", dockerfile), f"{dep} is missing from the Prism image"


def test_dockerfile_does_not_borrow_the_main_servers_build_tools(dockerfile):
    """Prism runs its own binary; the main entrypoint/flags are llama.cpp-upstream only."""
    assert "server-cuda12" not in dockerfile, "Prism must not float on the upstream server-cuda12 tag"
    assert "llama-server-entrypoint.sh" not in dockerfile
    assert "llama-server-flags.py" not in dockerfile


def test_compose_service_builds_the_prism_dockerfile(services):
    svc = services[PRISM_SERVICE]
    assert svc["container_name"] == PRISM_SERVICE
    assert svc["build"]["context"] == "."
    assert svc["build"]["dockerfile"] == "Dockerfile.llama-server-prism"


def test_prism_matches_the_main_servers_service_hygiene(services):
    svc = services[PRISM_SERVICE]
    assert svc["restart"] == "unless-stopped"
    assert svc.get("profiles") == ["prism"]
    assert svc["logging"]["driver"] == "local"
    assert svc["logging"]["options"] == {"max-size": "10m", "max-file": "3"}
    assert "IPC_LOCK" in svc["cap_add"]
    assert svc["ulimits"]["memlock"] == -1

    env = _env(svc)
    assert "${TZ" in env["TZ"]
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert str(env["GGML_CUDA_DISABLE_GRAPHS"]) == "1"
    assert str(env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"]) == "0"


def test_prism_memory_caps_agree_at_40g(services):
    svc = services[PRISM_SERVICE]
    assert str(svc["mem_limit"]).lower() == "40g"
    assert str(svc["deploy"]["resources"]["limits"]["memory"]).lower() == "40g"


def test_prism_reserves_all_gpus(services):
    devices = services[PRISM_SERVICE]["deploy"]["resources"]["reservations"]["devices"]
    want = ["${GPU_PRISM:-nvidia.com/gpu=all}"]
    assert any(d["driver"] == "cdi" and d.get("device_ids") == want and "gpu" in d["capabilities"] for d in devices)


def test_prism_publishes_host_8083_without_taking_the_audio_port(services):
    """audio-server owns host 8082; Prism listens there only inside compose."""
    prism_ports = _ports(services[PRISM_SERVICE])
    assert "127.0.0.1:8083:8082" in prism_ports
    assert "8082:8082" not in prism_ports
    assert "8082:8082" in _ports(services["audio-server"])

    claiming_8082 = [
        name
        for name, svc in services.items()
        if name != "audio-server" and any(port.split(":")[0] == "8082" for port in _ports(svc))
    ]
    assert not claiming_8082, f"these services also publish host 8082: {claiming_8082}"


def test_prism_mounts_its_own_models_and_router_dirs(services):
    volumes = _volumes(services[PRISM_SERVICE])
    assert "/usr/share/ollama/.ollama/models:/models:ro" in volumes
    assert "./.alpaca-router-prism:/router-models-prism" in volumes
    assert not any(v.startswith("./.alpaca-router:") for v in volumes)
    assert not any("llama-server-flags.py" in v or "llama-server-entrypoint.sh" in v for v in volumes)


def test_prism_mounts_a_slot_cache_separate_from_the_main_server(services):
    """Models that opt into slot-save-path = /slots-cache need this mount."""

    def mounts_at(volume: str, target: str) -> bool:
        return volume.split(":")[1:2] == [target]

    prism_mounts = [v for v in _volumes(services[PRISM_SERVICE]) if mounts_at(v, "/slots-cache")]
    assert len(prism_mounts) == 1, f"Prism needs exactly one mount at /slots-cache: {prism_mounts}"
    prism_host_path = prism_mounts[0].split(":", 1)[0]
    assert prism_host_path != "./.slots-cache", "Prism's saved slots must not mix with the main server's"

    main_mounts = [v for v in _volumes(services["llama-server"]) if mounts_at(v, "/slots-cache")]
    assert "slots-cache-ram:/slots-cache" in main_mounts
    assert prism_mounts[0] not in main_mounts


def test_prism_starts_the_binary_directly_with_explicit_flags(services):
    argv = _entrypoint(services[PRISM_SERVICE])
    assert argv[0] == "/prism/llama-server"
    assert not any("entrypoint.sh" in part or "flags.py" in part for part in argv)

    expected_values = {
        "--host": "0.0.0.0",
        "--port": "8082",
        "--models-dir": "/models",
        "--models-preset": "/router-models-prism/models.ini",
        "--models-max": "1",
    }
    for flag, value in expected_values.items():
        index = argv.index(flag)
        assert index + 1 < len(argv) and argv[index + 1] == value, f"{flag} is not followed by {value}"
    assert "--no-models-autoload" in argv
    assert "--jinja" in argv


def test_no_engine_passes_reasoning_flags_on_its_command_line(services):
    """A model's own reasoning-budget must be the budget its engine enforces.

    llama.cpp lets a server command line flag outrank a model's preset, so the
    two flags silently overrode every per-model reasoning-budget. They now live
    in models.ini [*] instead, and no engine may carry them on its argv.
    """
    for name in ("llama-server", PRISM_SERVICE, "llama-server-vision"):
        argv = _entrypoint(services[name])
        assert "--reasoning-budget" not in argv, f"{name} still passes --reasoning-budget"
        assert "--reasoning-format" not in argv, f"{name} still passes --reasoning-format"


def test_the_flags_script_no_longer_emits_reasoning_flags():
    text = FLAGS_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "--reasoning-budget" not in text
    assert "--reasoning-format" not in text


def _run_flags_script(**env_overrides: str | None) -> subprocess.CompletedProcess[str]:
    """Run the real script the way the main entrypoint does: python3, env in."""
    env = os.environ.copy()
    for name, value in env_overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return subprocess.run(
        ["python3", str(FLAGS_SCRIPT_PATH)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_the_main_engine_still_mounts_and_runs_its_flags_script(services):
    """The flags script is the main engine's only command: without it llama-server
    gets no --host/--port/--models-preset and every main engine model goes down.
    Pin the whole chain - compose mounts it, the entrypoint runs it."""
    volumes = _volumes(services["llama-server"])
    assert "./llama-server-flags.py:/scripts/llama-server-flags.py:ro" in volumes, (
        "the main engine lost its flags-script mount"
    )
    assert "./llama-server-entrypoint.sh:/scripts/llama-server-entrypoint.sh:ro" in volumes, (
        "the main engine lost its entrypoint mount"
    )
    script = MAIN_ENTRYPOINT_PATH.read_text(encoding="utf-8")
    assert "FLAGS=$(python3 /scripts/llama-server-flags.py)" in script
    assert "exec /app/llama-server $FLAGS" in script


def test_the_flags_script_still_emits_the_startup_flags():
    """Runs as the entrypoint does and checks what reaches llama-server: the host,
    port and models.ini preset, and never the reasoning flags."""
    result = _run_flags_script(LLAMA_REASONING_BUDGET="2048", LLAMA_REASONING_FORMAT="deepseek")
    assert result.returncode == 0, result.stderr
    assert result.stdout == EXPECTED_STARTUP_FLAGS + "\n"
    for flag in ("--reasoning-budget", "--reasoning-format"):
        assert flag not in result.stdout, "the script started emitting reasoning flags again"
    assert "[llama-flags]" in result.stderr
    assert "models.ini preset" in result.stderr


def test_the_flags_script_refuses_to_start_without_the_reasoning_budget():
    """The values stay required: the puller writes them into every engine's
    models.ini [*], and a stack started without them would generate an ini with
    no reasoning defaults. Unset they fail loudly here too."""
    result = _run_flags_script(LLAMA_REASONING_BUDGET=None, LLAMA_REASONING_FORMAT="deepseek")
    assert result.returncode != 0
    assert "LLAMA_REASONING_BUDGET" in result.stderr


def test_the_flags_script_refuses_a_non_integer_reasoning_budget():
    result = _run_flags_script(LLAMA_REASONING_BUDGET="soon", LLAMA_REASONING_FORMAT="deepseek")
    assert result.returncode != 0
    assert "not an integer" in result.stderr


def test_the_flags_script_refuses_to_start_without_the_reasoning_format():
    result = _run_flags_script(LLAMA_REASONING_BUDGET="2048", LLAMA_REASONING_FORMAT=None)
    assert result.returncode != 0
    assert "LLAMA_REASONING_FORMAT" in result.stderr


def test_every_service_that_generates_models_ini_requires_the_reasoning_defaults(services):
    """The puller writes both values into [*]; every service that runs it (the
    indexer, the proxy after a delete, the web settings panel) needs them, and
    a missing value must fail before start rather than generate a wrong ini."""
    generators = {
        "llama-server",
        PRISM_SERVICE,
        "llama-server-vision",
        "alpaca-indexer",
        "alpaca-proxy",
        "alpaca-web",
    }
    main_env = _env(services["llama-server"])
    for name in sorted(generators):
        env = _env(services[name])
        for var in ("LLAMA_REASONING_BUDGET", "LLAMA_REASONING_FORMAT"):
            assert ":?" in env[var], f"{name} must require {var}, got {env[var]!r}"
            assert env[var] == main_env[var], f"{name} must use main's {var} interpolation"


def test_main_still_starts_through_its_flags_entrypoint(services):
    main_argv = _entrypoint(services["llama-server"])
    assert main_argv[1].endswith("llama-server-entrypoint.sh")


def test_empty_prism_models_ini_is_present_for_a_clean_start():
    ini = REPO / ".alpaca-router-prism" / "models.ini"
    assert ini.is_file(), "the tracked empty models.ini placeholder is missing"
    assert ini.read_text(encoding="utf-8") == "", "the placeholder must start empty: compose mounts it read/write"


def test_proxy_reaches_prism_through_the_host_port(services):
    """The proxy uses the host network, so compose DNS and container ports are unreachable."""
    svc = services["alpaca-proxy"]
    assert svc["network_mode"] == "host"
    env = _env(svc)
    assert env["PRISM_LLAMA_SERVER_URL"] == "http://localhost:8083"
    assert env["PRISM_ROUTER_MODELS_DIR"] == "/router-models-prism"
    assert "./.alpaca-router-prism:/router-models-prism" in _volumes(svc)


def test_web_documents_prism_over_the_compose_network(services):
    """Visibility only: the dashboard's original endpoints must be untouched."""
    svc = services["alpaca-web"]
    env = _env(svc)
    assert env["PRISM_LLAMA_SERVER_URL"] == "http://llama-server-prism:8082"
    assert env["PRISM_ROUTER_MODELS_DIR"] == "/router-models-prism"
    assert "./.alpaca-router-prism:/router-models-prism" in _volumes(svc)

    assert env["OLLAMA_SERVER_URLS"] == "http://llama-server:8080"
    assert env["ROUTER_MODELS_DIR"] == "/router-models"
    assert env["MODELS_INI_PATH"] == "/router-models/models.ini"


def test_no_service_waits_for_prism(services):
    """The main models must work when Prism is down, and Prism must start alone."""
    for name, svc in services.items():
        depends_on = svc.get("depends_on") or {}
        assert PRISM_SERVICE not in depends_on, f"{name} depends on Prism"
    assert not services[PRISM_SERVICE].get("depends_on"), "Prism must not gate or be gated by other services"


def test_gitignore_ignores_prism_runtime_but_keeps_models_ini():
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    for rule in (".engines/", ".alpaca-router-prism/*", "!.alpaca-router-prism/models.ini"):
        assert rule in lines, f"{rule} is missing from .gitignore"
    assert lines.index("!.alpaca-router-prism/models.ini") > lines.index(".alpaca-router-prism/*")


@pytest.mark.parametrize(
    "line",
    [
        "PRISM_LLAMA_SERVER_URL=http://localhost:8083",
        "PRISM_ROUTER_MODELS_DIR=.alpaca-router-prism",
        "PRISM_LLAMA_DOCKER_CONTAINER=llama-server-prism",
    ],
)
def test_env_example_documents_the_prism_variables(line):
    example = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")
    assert re.search(rf"^{re.escape(line)}$", example, re.M), f"{line} is absent from .env.example"
