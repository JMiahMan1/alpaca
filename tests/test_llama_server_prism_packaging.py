"""Hermetic packaging checks for the separate Prism llama.cpp engine.

Prism is an optional engine: the main llama-server and every service that
depends on it must keep working when Prism is down. These tests read the same
Dockerfile, compose file and metadata the deployment reads, so a broken port
mapping or a missing mount fails here rather than at container start. Nothing
here opens a socket or talks to Docker.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
COMPOSE_PATH = REPO / "docker-compose.yml"
DOCKERFILE_PATH = REPO / "Dockerfile.llama-server-prism"
GITIGNORE_PATH = REPO / ".gitignore"
ENV_EXAMPLE_PATH = REPO / ".env.example"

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
    assert str(env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"]) == "1"


def test_prism_memory_caps_agree_at_40g(services):
    svc = services[PRISM_SERVICE]
    assert str(svc["mem_limit"]).lower() == "40g"
    assert str(svc["deploy"]["resources"]["limits"]["memory"]).lower() == "40g"


def test_prism_reserves_all_gpus(services):
    devices = services[PRISM_SERVICE]["deploy"]["resources"]["reservations"]["devices"]
    assert any(d["driver"] == "nvidia" and str(d["count"]) == "all" and "gpu" in d["capabilities"] for d in devices)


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
    """The fork inherits slot-save-path = /slots-cache, so no mount means no model loads."""

    def mounts_at(volume: str, target: str) -> bool:
        return volume.split(":")[1:2] == [target]

    prism_mounts = [v for v in _volumes(services[PRISM_SERVICE]) if mounts_at(v, "/slots-cache")]
    assert len(prism_mounts) == 1, f"Prism needs exactly one mount at /slots-cache: {prism_mounts}"
    prism_host_path = prism_mounts[0].split(":", 1)[0]
    assert prism_host_path != "./.slots-cache", "Prism's saved slots must not mix with the main server's"

    main_mounts = [v for v in _volumes(services["llama-server"]) if mounts_at(v, "/slots-cache")]
    assert "./.slots-cache:/slots-cache" in main_mounts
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


def test_prism_entrypoint_applies_the_same_reasoning_defaults_as_main(services):
    """The fork applies the budget at server start, not per request. Without
    these flags a Prism thinking model can reason without limit even though a
    profile asks for a bounded budget."""
    prism = services[PRISM_SERVICE]
    argv = _entrypoint(prism)
    for flag, var in (
        ("--reasoning-budget", "LLAMA_REASONING_BUDGET"),
        ("--reasoning-format", "LLAMA_REASONING_FORMAT"),
    ):
        index = argv.index(flag)
        assert index + 1 < len(argv), f"{flag} has no value"
        assert var in argv[index + 1], f"{flag} must read {var}, got {argv[index + 1]!r}"

    # Match main's strict interpolation, so a missing value fails loudly rather
    # than silently starting a server with an unbounded thinking phase.
    main_env = _env(services["llama-server"])
    prism_env = _env(prism)
    for var in ("LLAMA_REASONING_BUDGET", "LLAMA_REASONING_FORMAT"):
        assert ":?" in prism_env[var], f"{var} must be required, got {prism_env[var]!r}"
        assert prism_env[var] == main_env[var], f"Prism must use main's {var} interpolation"


def test_main_llama_server_still_gets_reasoning_defaults_from_its_flags_script(services):
    """The Prism change is additive: main keeps its flags.py entrypoint."""
    main_argv = _entrypoint(services["llama-server"])
    assert main_argv[1].endswith("llama-server-entrypoint.sh")
    assert not any("reasoning-budget" in part for part in main_argv)
    assert not any("reasoning-format" in part for part in main_argv)
    assert "--reasoning-budget" in (REPO / "llama-server-flags.py").read_text(encoding="utf-8")
    assert "--reasoning-format" in (REPO / "llama-server-flags.py").read_text(encoding="utf-8")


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
