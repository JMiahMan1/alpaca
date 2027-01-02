import asyncio
import base64
import contextvars
import heapq
import io
import ipaddress
import itertools
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

import image_loras
import wangp_backend

try:  # Optional post-render portrait restoration; the proxy boots fine without it.
    import identity_restore
except Exception:  # pragma: no cover - degraded path only
    identity_restore = None

# Precise logging setup with memory buffer
LOG_BUFFER = deque(maxlen=1000)


DEBUG_LOGGING = os.getenv("DEBUG", "0").lower() in ("1", "true", "yes") or os.getenv("DEBUG_LOGGING", "0").lower() in (
    "1",
    "true",
    "yes",
)


class DequeHandler(logging.Handler):
    def emit(self, record):
        LOG_BUFFER.append(self.format(record))


logger = logging.getLogger("alpaca-proxy")
logger.setLevel(logging.INFO)
if not DEBUG_LOGGING:
    logging.getLogger("httpx").setLevel(logging.WARNING)
if not logger.handlers:
    stream_handler = logging.StreamHandler()
    deque_handler = DequeHandler()
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - [%(request_id)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    stream_handler.setFormatter(formatter)
    deque_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(deque_handler)

    # Persistent, timestamped audit log so requests (incl. image generations)
    # are traceable across restarts instead of only living in the in-memory deque.
    try:
        _log_dir = os.getenv("DATA_DIR", "data")
        os.makedirs(_log_dir, exist_ok=True)
        _fh = RotatingFileHandler(
            os.path.join(_log_dir, "alpaca-proxy.log"),
            maxBytes=5_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        _fh.setFormatter(formatter)
        logger.addHandler(_fh)
    except Exception:
        pass


# Custom filter to ensure request_id is always present
class RequestIDFilter(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "request_id"):
            record.request_id = "N/A"
        return True


logger.addFilter(RequestIDFilter())

client_httpx = None
model_expires_at = {}
model_unload_tasks = {}
router_management_supported = None
# A 404 from one engine says nothing about the other. Main keeps the original
# module-level flag (read by admin responses); each engine has its own too.
router_management_supported_by_engine: dict[str, bool] = {}
router_model_lock = asyncio.Lock()
sd_execution_lock = asyncio.Lock()


# Configuration from environment and .env
def load_dotenv_custom():
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path("/app/.env"),
    ]
    for p in candidates:
        if p.is_file():
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, _, v = line.partition("=")
                            os.environ[k.strip()] = v.strip().strip("\"'")
            except Exception:
                pass


load_dotenv_custom()


def get_alpaca_api_key() -> str:
    """Retrieve active Alpaca Proxy API key from environment / .env."""
    key = os.getenv("ALPACA_API_KEY", "").strip()
    if not key:
        load_dotenv_custom()
        key = os.getenv("ALPACA_API_KEY", "").strip()
    return key


# Pre-defined local, private, and container subnets for instant authorization matching
LOCAL_SUBNETS = (
    ipaddress.ip_network("10.0.0.0/8"),  # RFC 1918 (Class A private LAN / VPN)
    ipaddress.ip_network("172.16.0.0/12"),  # RFC 1918 (Docker bridge & compose subnets: 172.16.0.0 - 172.31.255.255)
    ipaddress.ip_network("192.168.0.0/16"),  # RFC 1918 (Home / Office LAN: 192.168.0.0 - 192.168.255.255)
    ipaddress.ip_network("127.0.0.0/8"),  # IPv4 Loopback (127.0.0.1 - 127.255.255.255)
    ipaddress.ip_network("169.254.0.0/16"),  # IPv4 Link-Local
    ipaddress.ip_network("100.64.0.0/10"),  # RFC 6598 (CGNAT / Tailscale / WireGuard private mesh)
    ipaddress.ip_network("::1/128"),  # IPv6 Loopback
    ipaddress.ip_network("fe80::/10"),  # IPv6 Link-Local
    ipaddress.ip_network("fc00::/7"),  # IPv6 Unique Local Address (ULA / Docker IPv6 networks)
)

LOCAL_HOSTNAMES = frozenset(
    {
        "localhost",
        "testclient",
        "host.docker.internal",
        "gateway.docker.internal",
        "docker",
        "unix",
        "0.0.0.0",
    }
)


def get_client_ip(request: Request) -> str:
    """Extract client IP address or hostname from request, considering proxy headers."""
    # 1. Check X-Forwarded-For (the leftmost IP is the client)
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        parts = [ip.strip() for ip in xff.split(",")]
        if parts and parts[0]:
            return parts[0]

    # 2. Check X-Real-IP
    x_real = request.headers.get("x-real-ip", "").strip()
    if x_real:
        return x_real

    # 3. Check direct ASGI client host
    if request.client and request.client.host:
        return request.client.host.strip()

    return "unknown-ip"


# --------------------------------------------------------------------------- #
# Client identity enrichment                                                   #
#                                                                              #
# A bare docker IP (172.18.0.x) says nothing about WHO called. The proxy runs  #
# on the host network, so it can ask the local docker daemon for the           #
# container-name <-> IP mapping; host LAN / external IPs give the operator a   #
# stable frame of reference when triaging requests.                            #
# --------------------------------------------------------------------------- #

_CONTAINER_MAP_TTL = 30.0
_container_map_lock = threading.Lock()
_container_ip_names: dict[str, str] = {}
_container_map_ts = 0.0

_HOST_IPS_TTL = 60.0
_host_ips_cache: list[str] = []
_host_ips_ts = 0.0

_EXTERNAL_IP_TTL = 3600.0
_external_ip_cache = ""
_external_ip_ts = 0.0


def _docker_container_ip_map() -> dict[str, str]:
    """Best-effort map of container IP -> container name via the docker CLI."""
    global _container_ip_names, _container_map_ts
    now = time.time()
    with _container_map_lock:
        if _container_map_ts and now - _container_map_ts < _CONTAINER_MAP_TTL:
            return _container_ip_names
    try:
        ids = subprocess.run(
            ["docker", "ps", "-q"], capture_output=True, text=True, timeout=5, check=False
        ).stdout.split()
        mapping: dict[str, str] = {}
        if ids:
            fmt = "{{.ID}} {{.Name}} {{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}"
            out = subprocess.run(
                ["docker", "inspect", "--format", fmt, *ids],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    cid, name = parts[0][:12], parts[1].lstrip("/")
                    for ip in parts[2:]:
                        if ip:
                            mapping[ip] = f"{name} ({cid})"
        with _container_map_lock:
            _container_ip_names = mapping
            _container_map_ts = now
    except Exception:
        # docker CLI missing/unavailable (e.g. non-docker dev box): stale cache is fine.
        with _container_map_lock:
            _container_map_ts = now
    return _container_ip_names


def resolve_client_host(client_ip: str) -> str:
    """Human-readable client identity for an IP (docker container name) or ''."""
    if not client_ip or client_ip in ("unknown-ip", ""):
        return ""
    raw = client_ip.strip().lower()
    if raw.startswith("::ffff:"):
        raw = raw[7:]
    return _docker_container_ip_map().get(raw, "")


def host_lan_ips() -> list[str]:
    """LAN-facing IPs of this machine (cached)."""
    global _host_ips_cache, _host_ips_ts
    now = time.time()
    if _host_ips_cache and now - _host_ips_ts < _HOST_IPS_TTL:
        return _host_ips_cache
    ips: set[str] = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except Exception:
        pass
    with suppress(Exception):
        ips.add(socket.gethostbyname(socket.gethostname()))
    result = sorted(ips - {"127.0.0.1"})[:4]
    if result:
        _host_ips_cache, _host_ips_ts = result, now
    return result


def host_external_ip() -> str:
    """Public egress IP of this machine (cached 1h; '' when unavailable)."""
    global _external_ip_cache, _external_ip_ts
    now = time.time()
    if _external_ip_cache and now - _external_ip_ts < _EXTERNAL_IP_TTL:
        return _external_ip_cache
    try:
        with urllib.request.urlopen("https://api.ipify.org", timeout=3) as resp:
            ip = resp.read().decode("utf-8", "replace").strip()
            if ip and len(ip) <= 45:
                _external_ip_cache, _external_ip_ts = ip, now
    except Exception:
        pass
    return _external_ip_cache


def is_local_or_private_client(request: Request) -> bool:
    """Check if the requesting client is on any local/private network or Docker container.

    Exempts clients on:
    - Docker container subnets (172.16.0.0/12, e.g. 172.17.x, 172.18.x, 172.19.x, etc.)
    - Local network subnets (192.168.0.0/16, 10.0.0.0/8)
    - Loopback addresses (127.0.0.0/8, ::1)
    - Link-local addresses (169.254.0.0/16, fe80::/10)
    - Tailscale / Wireguard / CGNAT mesh networks (100.64.0.0/10)
    - IPv6 Unique Local Addresses (fc00::/7, fd00::/8)
    - Docker / local socket hostnames (localhost, host.docker.internal, docker, unix)
    """
    raw_ip = get_client_ip(request)
    if not raw_ip or raw_ip == "unknown-ip":
        return False

    raw_clean = raw_ip.strip().lower()
    if raw_clean in LOCAL_HOSTNAMES:
        return True

    # Handle IPv6-mapped IPv4 addresses (e.g. ::ffff:192.168.1.10 or ::ffff:172.18.0.4)
    if raw_clean.startswith("::ffff:"):
        raw_clean = raw_clean[7:]

    # Strip scope ID if present (e.g. fe80::1%eth0)
    if "%" in raw_clean:
        raw_clean = raw_clean.split("%")[0]

    try:
        ip_obj = ipaddress.ip_address(raw_clean)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
            return True
        return any(ip_obj in subnet for subnet in LOCAL_SUBNETS)
    except ValueError:
        return False


def is_request_authorized(request: Request) -> bool:
    """Verify incoming request against ALPACA_API_KEY (if configured).

    Clients on any local/private networks, loopback, or Docker containers
    do not require an API key to communicate with Alpaca.
    """
    # 0. Local / private network clients are automatically authorized without an API key
    if is_local_or_private_client(request):
        return True

    expected = get_alpaca_api_key()
    if not expected:
        return True  # Open / public mode

    # 1. Check Authorization header (Bearer <token> or direct token)
    auth = request.headers.get("authorization", "").strip()
    if auth:
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else auth
        if token == expected:
            return True

    # 2. Check X-API-Key or x-api-token header
    x_api_key = (request.headers.get("x-api-key") or request.headers.get("x-api-token") or "").strip()
    if x_api_key == expected:
        return True

    # 3. Check query param ?api_key=... or ?token=...
    try:
        q_key = (request.query_params.get("api_key") or request.query_params.get("token") or "").strip()
        if q_key == expected:
            return True
    except Exception:
        pass

    return False


LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://llama-server:8080")
OLLAMA_BASE = os.getenv("OLLAMA_BASE", "/models")
MODEL_NAMESPACE = os.getenv("MODEL_NAMESPACE", "registry.ollama.ai")
ENGINE_STARTUP_TIMEOUT_SECONDS = int(os.getenv("ENGINE_STARTUP_TIMEOUT_SECONDS", "300"))
API_VERSION = os.getenv("API_VERSION", "0.3.1")
DEFAULT_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "5m")
MAX_LOADED_MODELS = int(os.getenv("MAX_LOADED_MODELS", "1"))
# On single-GPU 8 GB setups LLM and SD cannot share VRAM; enable on multi-GPU
# hosts where they reside on separate cards or total VRAM comfortably fits both.
PROXY_CO_RESIDENT_SD = os.getenv("PROXY_CO_RESIDENT_SD", "").strip().lower() in ("1", "true", "yes", "on")
ROUTER_MODELS_URL = f"{LLAMA_SERVER_URL}/models"
ROUTER_MODELS_DIR = os.getenv("ROUTER_MODELS_DIR", "/router-models")
LLAMA_SERVER_CONNECT_TIMEOUT_SECONDS = float(os.getenv("LLAMA_SERVER_CONNECT_TIMEOUT_SECONDS", "60"))
LLAMA_SERVER_READ_TIMEOUT_SECONDS = os.getenv("LLAMA_SERVER_READ_TIMEOUT_SECONDS", "2400").strip()  # above the longest _first_answer_budget
# First-response watchdog for proxied chat completions. An engine that accepts a
# request but never answers (wedged generation, stalled decode) must fail the
# caller within this budget instead of parking the slot and every queued request
# behind it indefinitely. A long prompt gets more (_first_answer_budget). Mirrors LLAMA_SERVER_READ_TIMEOUT_SECONDS semantics:
# '', 'none', or '0' disables it (a startup warning is logged, because the proxy
# then has no bound at all on a wedged engine response).
_upstream_watchdog_raw = os.getenv("PROXY_UPSTREAM_RESPONSE_TIMEOUT_S", "600").strip()
UPSTREAM_RESPONSE_WATCHDOG_DISABLED = _upstream_watchdog_raw.lower() in ("", "none", "0", "0.0")
UPSTREAM_RESPONSE_TIMEOUT_S = 0.0 if UPSTREAM_RESPONSE_WATCHDOG_DISABLED else float(_upstream_watchdog_raw)
FOREVER_EXPIRES_AT = "9999-12-31T23:59:59Z"
LOADED_MODELS_STATE_FILE = os.path.join(ROUTER_MODELS_DIR, ".loaded-models.json")

# --------------------------------------------------------------------------- per-model engines
# Every existing model stays on the main engine. A profile that explicitly sets
# ``engine: prism`` or ``engine: vision`` routes a model to its own llama.cpp
# instance. The engine key is a harness-only profile key: it is never sent to
# llama-server as a preset and never written into models.ini.
#
# All engine-specific behaviour lives in ENGINE_TABLE. ``uses_gpu`` is the one
# capability that changes load/swap policy: main and Prism share the single GPU
# (so one model at a time). Vision is controlled by ``VISION_GPU_MODE``:
# ``cpu`` keeps it isolated beside the GPU engines, ``gpu`` makes it a normal
# GPU peer, and ``auto`` (the default) decides per load - GPU when free, CPU
# when a GPU model is busy, GPU again only when the CPU is overloaded too.
ENGINE_MAIN = "main"
ENGINE_PRISM = "prism"
ENGINE_VISION = "vision"
ENGINE_BASALT = "basalt"
ENGINE_STRATA = "strata"
ENGINE_IK_LLAMA = "ik_llama"
ENGINE_PXA = "pxa"
BUILTIN_ENGINES = (
    ENGINE_MAIN,
    ENGINE_PRISM,
    ENGINE_VISION,
    ENGINE_BASALT,
    ENGINE_STRATA,
    ENGINE_IK_LLAMA,
    ENGINE_PXA,
)
VALID_ENGINES = BUILTIN_ENGINES

PRISM_LLAMA_SERVER_URL = os.getenv("PRISM_LLAMA_SERVER_URL", "http://llama-server-prism:8082")
PRISM_ROUTER_MODELS_DIR = os.getenv("PRISM_ROUTER_MODELS_DIR", "/router-models-prism")
PRISM_LLAMA_DOCKER_CONTAINER = os.getenv("PRISM_LLAMA_DOCKER_CONTAINER", "llama-server-prism")

# The vision engine is optional: no other service waits for it, and an outage
# only makes vision models unavailable (never main/Prism models).
VISION_LLAMA_SERVER_URL = os.getenv("VISION_LLAMA_SERVER_URL", "http://llama-server-vision:8084")
VISION_ROUTER_MODELS_DIR = os.getenv("VISION_ROUTER_MODELS_DIR", "/router-models-vision")
VISION_LLAMA_DOCKER_CONTAINER = os.getenv("VISION_LLAMA_DOCKER_CONTAINER", "llama-server-vision")

# Optional alternative engines (default unconfigured = empty URL so existing
# stacks are unaffected until enabled via Compose profile or env URL).
BASALT_SERVER_URL = os.getenv("BASALT_SERVER_URL", "")
BASALT_ROUTER_MODELS_DIR = os.getenv("BASALT_ROUTER_MODELS_DIR", "/router-models-basalt")
BASALT_DOCKER_CONTAINER = os.getenv("BASALT_DOCKER_CONTAINER", "basalt-server")

STRATA_SERVER_URL = os.getenv("STRATA_SERVER_URL", "")
STRATA_ROUTER_MODELS_DIR = os.getenv("STRATA_ROUTER_MODELS_DIR", "/router-models-strata")
STRATA_DOCKER_CONTAINER = os.getenv("STRATA_DOCKER_CONTAINER", "strata-server")

IK_LLAMA_SERVER_URL = os.getenv("IK_LLAMA_SERVER_URL", "")
IK_LLAMA_ROUTER_MODELS_DIR = os.getenv("IK_LLAMA_ROUTER_MODELS_DIR", "/router-models-ik-llama")
IK_LLAMA_DOCKER_CONTAINER = os.getenv("IK_LLAMA_DOCKER_CONTAINER", "ik-llama-server")

PXA_SERVER_URL = os.getenv("PXA_SERVER_URL", "")
PXA_ROUTER_MODELS_DIR = os.getenv("PXA_ROUTER_MODELS_DIR", "/router-models-pxa")
PXA_DOCKER_CONTAINER = os.getenv("PXA_DOCKER_CONTAINER", "pxa-server")

VISION_GPU_MODES = ("auto", "cpu", "gpu")
GPU_VARIANT_SUFFIX = "@gpu"


def vision_gpu_mode() -> str:
    """The one vision capability setting. Read at call time so tests and runtime config agree."""
    mode = str(os.getenv("VISION_GPU_MODE", "auto") or "auto").strip().lower()
    return mode if mode in VISION_GPU_MODES else "auto"


# Auto-mode vision loads that chose the GPU variant. A CPU vision load never
# enters these sets, so it stays invisible to every GPU policy.
_vision_gpu_residents: set[str] = set()
_vision_gpu_sections: dict[str, str] = {}
_vision_choice_made = False  # True once this process chose a variant itself


def _vision_variant_key(model_id: str) -> str:
    """Normalise the ids callers use for a model to the resident-set form."""
    key = str(model_id).strip()
    # Unload callers variously pass a backend id, a router id with ``.gguf``,
    # a public ``name:quant``, or a hidden ``@gpu`` section. Normalise the
    # router/section decorations so every one of them finds the same entry.
    while True:
        if key.endswith(GPU_VARIANT_SUFFIX):
            key = key[: -len(GPU_VARIANT_SUFFIX)]
        elif key.endswith(".gguf"):
            key = key[: -len(".gguf")]
        else:
            return key


def forget_vision_variant(backend_model: str) -> None:
    """Forget which preset a vision model used when it is unloaded."""
    keys = {_vision_variant_key(backend_model)}
    # Public names reach unload_model()/the admin routes; the resident set
    # is keyed by backend id (``eye--q4``, not ``eye:q4`` or its .gguf).
    with suppress(Exception):
        keys.add(_vision_variant_key(router_model_id_for_name(backend_model)))
    for key in keys:
        _vision_gpu_residents.discard(key)
        _vision_gpu_sections.pop(key, None)


def vision_variant_for(backend_model: str) -> str:
    """Whether a vision model is currently running from its hidden GPU preset."""
    return "gpu" if backend_model in _vision_gpu_residents else "cpu"


class VisionVariantTransport(httpx.AsyncBaseTransport):
    """Speaks to the vision router with the preset that is really in use.

    The router lists a vision model twice: ``name`` (processor) and ``name@gpu``. Everything else
    in the proxy uses the public ``name``. Requests to the vision router get the ``@gpu`` name while
    that variant is chosen, and the model list shows one entry with the state of the copy in use.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport):
        self._inner = inner

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        target = httpx.URL(VISION_LLAMA_SERVER_URL)
        if (request.url.host, request.url.port) != (target.host, target.port):
            return await self._inner.handle_async_request(request)
        listing = request.method == "GET" and request.url.path.rstrip("/").endswith("/models")
        response = await self._inner.handle_async_request(await self._with_variant(request))
        if not listing or response.status_code != 200:
            return response
        body = await response.aread()
        await response.aclose()
        with suppress(ValueError):
            body = json.dumps(merge_vision_variants(json.loads(body))).encode()
        headers = [
            (k, v) for k, v in response.headers.items()
            if k.lower() not in ("content-length", "content-encoding", "transfer-encoding")
        ]
        return httpx.Response(200, headers=headers, content=body, extensions=response.extensions)

    async def _with_variant(self, request: httpx.Request) -> httpx.Request:
        url, content = request.url, await request.aread()
        name = url.params.get("model")
        if name and vision_variant_for(name) == "gpu":
            url = url.copy_set_param("model", name + GPU_VARIANT_SUFFIX)
        if content:
            with suppress(ValueError):
                payload = json.loads(content)
                name = payload.get("model") if isinstance(payload, dict) else None
                if isinstance(name, str) and vision_variant_for(name) == "gpu":
                    payload["model"] = name + GPU_VARIANT_SUFFIX
                    content = json.dumps(payload).encode()
        headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() != "content-length"]
        return httpx.Request(request.method, url, headers=headers, content=content, extensions=request.extensions)


def merge_vision_variants(listing: Any) -> Any:
    """One entry per vision model, carrying the state of the copy in use."""
    entries = listing.get("data") if isinstance(listing, dict) else None
    if not isinstance(entries, list):
        return listing
    twins = {str(e.get("id"))[: -len(GPU_VARIANT_SUFFIX)]: e for e in entries
             if str(e.get("id")).endswith(GPU_VARIANT_SUFFIX)}
    merged = []
    for entry in entries:
        name = str(entry.get("id"))
        if name.endswith(GPU_VARIANT_SUFFIX) and any(e.get("id") == name[: -len(GPU_VARIANT_SUFFIX)] for e in entries):
            continue
        twin = twins.get(name)
        if twin is not None:
            loaded = (twin.get("status") or {}).get("value") in ("loaded", "loading")
            # After a proxy restart the choice is forgotten while the copy still runs: take it up again.
            if loaded and not _vision_choice_made:
                _vision_gpu_residents.add(name)
                _vision_gpu_sections[name] = GPU_VARIANT_SUFFIX
            if vision_variant_for(name) == "gpu":
                entry = dict(entry, status=twin.get("status"), **({"meta": twin["meta"]} if "meta" in twin else {}))
        merged.append(entry)
    return dict(listing, data=merged)


def router_transport(**options: Any) -> httpx.AsyncBaseTransport:
    """How every request to a router leaves the proxy, from the shared client and short-lived ones."""
    return VisionVariantTransport(httpx.AsyncHTTPTransport(**options))


def new_router_client() -> httpx.AsyncClient:
    """The shared HTTP client for the llama.cpp routers."""
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=16)
    return httpx.AsyncClient(timeout=upstream_timeout(), transport=router_transport(limits=limits))


# Each spec names module globals rather than snapshotting their values: tests
# (and runtime config) patch LLAMA_SERVER_URL / ROUTER_MODELS_DIR / the Prism
# equivalents, and resolution must honour those patches at call time.
ENGINE_TABLE: dict[str, dict[str, Any]] = {
    ENGINE_MAIN: {
        "url_global": "LLAMA_SERVER_URL",
        "router_dir_global": "ROUTER_MODELS_DIR",
        "container_global": "_LLAMA_CONTAINER",
        "container_fallback": "llama-server",
        "uses_gpu": True,
        "protocol": "llamacpp",
        "optional": False,
    },
    ENGINE_PRISM: {
        "url_global": "PRISM_LLAMA_SERVER_URL",
        "router_dir_global": "PRISM_ROUTER_MODELS_DIR",
        "container_global": "PRISM_LLAMA_DOCKER_CONTAINER",
        "container_fallback": "llama-server-prism",
        "uses_gpu": True,
        "protocol": "llamacpp",
        "optional": True,
    },
    ENGINE_VISION: {
        "url_global": "VISION_LLAMA_SERVER_URL",
        "router_dir_global": "VISION_ROUTER_MODELS_DIR",
        "container_global": "VISION_LLAMA_DOCKER_CONTAINER",
        "container_fallback": "llama-server-vision",
        "uses_gpu": False,
        "protocol": "llamacpp",
        "optional": True,
    },
    ENGINE_BASALT: {
        "url_global": "BASALT_SERVER_URL",
        "router_dir_global": "BASALT_ROUTER_MODELS_DIR",
        "container_global": "BASALT_DOCKER_CONTAINER",
        "container_fallback": "basalt-server",
        "uses_gpu": True,
        "protocol": "openai",
        "optional": True,
    },
    ENGINE_STRATA: {
        "url_global": "STRATA_SERVER_URL",
        "router_dir_global": "STRATA_ROUTER_MODELS_DIR",
        "container_global": "STRATA_DOCKER_CONTAINER",
        "container_fallback": "strata-server",
        "uses_gpu": True,
        "protocol": "openai",
        "optional": True,
    },
    ENGINE_IK_LLAMA: {
        "url_global": "IK_LLAMA_SERVER_URL",
        "router_dir_global": "IK_LLAMA_ROUTER_MODELS_DIR",
        "container_global": "IK_LLAMA_DOCKER_CONTAINER",
        "container_fallback": "ik-llama-server",
        "uses_gpu": True,
        "protocol": "llamacpp",
        "optional": True,
    },
    ENGINE_PXA: {
        "url_global": "PXA_SERVER_URL",
        "router_dir_global": "PXA_ROUTER_MODELS_DIR",
        "container_global": "PXA_DOCKER_CONTAINER",
        "container_fallback": "pxa-server",
        "uses_gpu": True,
        "protocol": "openai",
        "optional": True,
    },
}
# Historical name kept for callers that just want the registry.
ENGINES = ENGINE_TABLE


def register_extra_engines(raw: str | list | dict | None = None) -> tuple[str, ...]:
    """Register custom llama.cpp/OpenAI-compatible engines from ``ALPACA_EXTRA_ENGINES``."""
    global VALID_ENGINES
    raw_val = os.getenv("ALPACA_EXTRA_ENGINES", "") if raw is None else raw
    entries: list[dict[str, Any]] = []
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, dict):
                for name, cfg in parsed.items():
                    if isinstance(cfg, dict):
                        entries.append({"name": name, **cfg})
            elif isinstance(parsed, list):
                entries.extend(item for item in parsed if isinstance(item, dict))
        except Exception as exc:
            logger.warning(f"Invalid ALPACA_EXTRA_ENGINES JSON ignored: {exc}")
    elif isinstance(raw_val, dict):
        for name, cfg in raw_val.items():
            if isinstance(cfg, dict):
                entries.append({"name": name, **cfg})
    elif isinstance(raw_val, list):
        entries.extend(item for item in raw_val if isinstance(item, dict))

    for item in entries:
        name = str(item.get("name") or "").strip().lower()
        if not name or name in BUILTIN_ENGINES:
            continue
        proto = str(item.get("protocol") or "openai").strip().lower()
        if proto not in ("llamacpp", "openai"):
            proto = "openai"
        ENGINE_TABLE[name] = {
            "url": str(item.get("url") or "").strip(),
            "router_dir": str(item.get("router_dir") or f"/router-models-{name}").strip(),
            "container": str(item.get("container") or f"{name}-server").strip(),
            "container_fallback": f"{name}-server",
            "uses_gpu": bool(item.get("uses_gpu", True)),
            "protocol": proto,
            "optional": True,
            "api_key": str(item.get("api_key") or "").strip(),
        }
    VALID_ENGINES = tuple(ENGINE_TABLE.keys())
    return VALID_ENGINES


register_extra_engines()


def engine_spec(engine: str) -> dict[str, Any]:
    """Specification for an engine, falling back to main for unknown names."""
    return ENGINE_TABLE.get(engine) or ENGINE_TABLE[ENGINE_MAIN]


def _engine_global(name: str, fallback: Any) -> Any:
    return globals().get(name) or fallback


def engine_label(engine: str) -> str:
    """Human-readable name for outage messages, never tied to one engine."""
    name = str(engine or ENGINE_MAIN)
    return f"{name} llama-server" if name != ENGINE_MAIN else "llama-server"


def engine_uses_gpu(engine: str) -> bool:
    """Whether an engine holds models on the GPU.

    ``VISION_GPU_MODE`` is the only vision capability setting: ``cpu`` keeps
    vision isolated, ``gpu`` makes it a peer, and ``auto`` reports GPU only
    while a vision model is actually running from its hidden GPU preset.
    """
    if engine_spec(engine).get("optional") and not engine_is_configured(engine):
        return False
    if engine == ENGINE_VISION:
        mode = vision_gpu_mode()
        if mode == "gpu":
            return True
        if mode == "cpu":
            return False
        return bool(_vision_gpu_residents)
    return bool(engine_spec(engine)["uses_gpu"])


def gpu_engines() -> tuple[str, ...]:
    """Engines that share the GPU, and therefore one resident model."""
    return tuple(e for e in VALID_ENGINES if engine_uses_gpu(e))


# --------------------------------------------------------------------------- which card an engine uses
# With two cards, "one resident model" is a rule per card, not per machine. Each container is told
# its cards through CUDA_VISIBLE_DEVICES when it starts, so that is where the answer is read; nothing
# here names a card or a size. An unreadable answer means "shares with everyone": the old, safe rule.
SD_ENGINE = "sd"
CARDS_CACHE_TTL_S = float(os.getenv("PROXY_CARDS_CACHE_TTL_S", "60"))
_container_cards_cache: dict[str, tuple[float, frozenset[str] | None]] = {}
# Driver installs that keep nvidia-smi outside the usual path are found as well.
_NVIDIA_SMI = 'PATH="$PATH:$(echo /opt/nvidia*/bin | tr " " ":")"; exec nvidia-smi "$@"'


def nvidia_smi_command(container: str, *args: str) -> list[str]:
    """The command that runs nvidia-smi inside a container."""
    return ["docker", "exec", container, "sh", "-c", _NVIDIA_SMI, "nvidia-smi", *args]


def parse_visible_cards(environ: str) -> frozenset[str] | None:
    """Card ids from a process environment; None when they cannot be compared safely."""
    for item in environ.split("\0"):
        name, _, value = item.partition("=")
        if name == "CUDA_VISIBLE_DEVICES":
            cards = [card.strip() for card in value.split(",") if card.strip()]
            if all(card.startswith("GPU-") for card in cards):
                return frozenset(cards)
            return None
    return None


async def _read_container_environ(container: str) -> str | None:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "exec", container, "cat", "/proc/1/environ",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        return stdout.decode(errors="replace") if proc.returncode == 0 else None
    except Exception as exc:
        logger.debug(f"Cards of {container} unreadable: {exc}")
        return None


async def engine_cards(engine: str) -> frozenset[str] | None:
    """The cards an engine (or the image server) uses, or None when unknown."""
    container = _SD_CONTAINER if engine == SD_ENGINE else container_for_engine(engine)
    cached = _container_cards_cache.get(container)
    now = time.monotonic()
    if cached and now - cached[0] < CARDS_CACHE_TTL_S:
        return cached[1]
    environ = await _read_container_environ(container)
    cards = parse_visible_cards(environ) if environ is not None else None
    if cards is None:
        _container_cards_cache.pop(container, None)
        return None
    _container_cards_cache[container] = (now, cards)
    return cards


async def engines_share_a_card(first: str, second: str) -> bool:
    """Whether two engines can compete for the same graphics memory."""
    one, two = await engine_cards(first), await engine_cards(second)
    return one is None or two is None or bool(one & two)


def _sum_for_cards(output: str, cards: frozenset[str] | None) -> int | None:
    """Sum the values of ``uuid, MiB`` lines for these cards (all of them when unknown)."""
    rows = [[part.strip() for part in line.split(",")] for line in output.splitlines() if line.strip()]
    values = [int(row[1]) for row in rows if len(row) == 2 and (cards is None or row[0] in cards)]
    return sum(values) if values else None


# --------------------------------------------------------------------------- shared CPU sampling
# /admin/system and the auto-mode vision decision must see the SAME CPU reading.
# psutil.cpu_percent(interval=None) measures since its previous call, so a lone
# call from a request handler would report "since the last request". The SD/VRAM
# poller takes a light sample every 5 s; the vision decision uses a short rolling
# average of those samples. No samples (or no psutil) means "not busy".
VISION_CPU_BUSY_PERCENT = float(os.getenv("VISION_CPU_BUSY_PERCENT", "75"))
VISION_CPU_BUSY_WINDOW_S = float(os.getenv("VISION_CPU_BUSY_WINDOW_S", "10"))
_cpu_samples: deque[tuple[float, float]] = deque(maxlen=256)


def sample_cpu_usage() -> dict[str, Any]:
    """One psutil CPU/load reading. Used by /admin/system (unchanged output)."""
    import psutil

    return {
        "percent": psutil.cpu_percent(interval=None),
        "load_avg": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else [],
    }


def note_cpu_sample(now: float | None = None) -> None:
    """Record a periodic sample for the vision CPU-busy decision."""
    try:
        percent = float(sample_cpu_usage()["percent"])
    except Exception as exc:
        logger.debug(f"CPU sample unavailable: {exc}")
        return
    _cpu_samples.append(((time.time() if now is None else now), percent))


def cpu_is_busy(now: float | None = None) -> bool:
    """True when the rolling CPU average is above the configured threshold."""
    cutoff = (time.time() if now is None else now) - VISION_CPU_BUSY_WINDOW_S
    recent = [percent for at, percent in _cpu_samples if at >= cutoff]
    if not recent:
        return False
    return (sum(recent) / len(recent)) > VISION_CPU_BUSY_PERCENT


# --------------------------------------------------------------------------- vision GPU variants
def vision_variant_section(config, backend_model: str, engine: str, variant: str) -> str:
    """The ini section to use for a vision load (the hidden ``@gpu`` twin for GPU)."""
    base = _resolve_ini_section_name(config, backend_model, engine=engine)
    if variant == "gpu":
        twin = base + GPU_VARIANT_SUFFIX
        if config.has_section(twin):
            return twin
    return base


def vision_variant_suffix(backend_model: str) -> str:
    """Suffix used when writing learned settings for a GPU variant.

    Only the hidden variant gets VRAM step-downs and safe settings; the public
    CPU section (and its profile overlay) must stay untouched.
    """
    return GPU_VARIANT_SUFFIX if backend_model in _vision_gpu_sections else ""


async def _gpu_engine_residents(exclude_engine: str | None = None) -> list[dict]:
    """Loaded/loading models on GPU engines, tagged with their ``_engine``.

    Direct short-timeout probes, like ``_other_engine_loaded_models``: an
    unreadable engine is treated as idle rather than delaying a vision load.
    """
    if client_httpx is None:
        return []
    result: list[dict] = []
    for engine in gpu_engines():
        if engine == exclude_engine:
            continue
        try:
            resp = await asyncio.wait_for(
                client_httpx.get(router_models_url_for_engine(engine), timeout=httpx.Timeout(2.0)),
                timeout=5.0,
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("data") or []
            result.extend(
                dict(entry, _engine=engine)
                for entry in data
                if router_entry_status(entry) in ("loaded", "loading")
            )
        except Exception as exc:
            logger.debug(f"No resident models readable from the {engine} engine: {exc}")
    return result


def _vision_model_file_mib(backend_model: str, engine: str, entry: dict | None = None) -> float:
    """On-disk size of a vision GGUF plus its projector, in MiB."""
    total = 0.0
    seen: set[str] = set()

    def add_file(path: str) -> bool:
        nonlocal total
        if not path or path in seen:
            return False
        seen.add(path)
        try:
            if os.path.isfile(path):
                total += gguf_file_size_mib(path)
                return True
        except Exception:
            pass
        return False

    path = _read_ini_model_setting(backend_model, "model", "", engine=engine)
    if path:
        add_file(path)
    add_file(os.path.join(router_dir_for_engine(engine), f"{backend_model}.gguf"))
    if entry and entry.get("file"):
        add_file(str(entry["file"]))

    # The puller records the exact projector path in models.ini. Use it: a
    # broad companions/ scan would sum projectors belonging to other vision
    # models and push a load onto the CPU when the card really is free.
    projector = _read_ini_model_setting(backend_model, "mmproj", "", engine=engine)
    if projector:
        add_file(projector)
    else:
        candidates = []
        for companions_dir in (
            os.path.join(router_dir_for_engine(engine), "companions"),
            os.path.join(router_dir_for_engine(ENGINE_MAIN), "companions"),
        ):
            try:
                for name in os.listdir(companions_dir):
                    lower = name.lower()
                    if "mmproj" in lower or "projector" in lower:
                        candidates.append(os.path.join(companions_dir, name))
            except Exception:
                pass
        # Only a unique candidate can be attributed to this model safely.
        matches = [
            path for path in candidates if backend_model.split("--", 1)[0].lower() in os.path.basename(path).lower()
        ]
        for choice in (matches, candidates):
            if len(choice) == 1:
                add_file(choice[0])
                break
    return total


async def _choose_vision_variant(backend_model: str, engine: str, entry: dict | None = None) -> tuple[str, str]:
    """Pick the vision preset for one load: ``(variant, reason)``."""
    mode = vision_gpu_mode()
    if mode == "gpu":
        return "gpu", "GPU mode"
    if mode == "cpu":
        return "cpu", "CPU mode"

    # auto: a model already loaded on the GPU keeps its variant.
    if backend_model in _vision_gpu_residents:
        return "gpu", "already loaded on GPU"

    residents = [
        entry
        for entry in await _gpu_engine_residents()
        if await engines_share_a_card(engine, entry.get("_engine") or ENGINE_MAIN)
    ]
    if not residents:
        free_mib = await _get_available_vram_mib(engine)
        needed_mib = _vision_model_file_mib(backend_model, engine, entry)
        free_budget = int(free_mib * 0.90) if free_mib is not None else None
        if free_budget is not None and needed_mib + _VRAM_OVERHEAD_MIB <= free_budget:
            return "gpu", "GPU free"
        detail = f"need {int(needed_mib)} MiB, free {int(free_mib) if free_mib is not None else 'unknown'} MiB"
        return "cpu", f"VRAM short: {detail}"

    busy_id = str(residents[0].get("id") or residents[0].get("name") or "model")
    in_flight = any(
        active_requests.get(str(r.get("id")), 0) + queued_requests.get(str(r.get("id")), 0) > 0
        for r in residents
    )
    if cpu_is_busy() and not in_flight:
        return "gpu", f"GPU busy: {busy_id} loaded (CPU busy)"
    return "cpu", f"GPU busy: {busy_id} loaded"


def engine_protocol(engine: str) -> str:
    """Wire protocol for an engine: ``llamacpp`` or ``openai``."""
    return str(engine_spec(engine).get("protocol") or "llamacpp")


def engine_url_for_engine(engine: str) -> str:
    """Base URL of the engine. Optional unconfigured engines return ``""``."""
    spec = engine_spec(engine)
    if "url" in spec:
        return str(spec.get("url") or "").strip()
    url_global = spec.get("url_global")
    if spec.get("optional"):
        return str(globals().get(url_global) or "").strip()
    return str(_engine_global(url_global, LLAMA_SERVER_URL))


def engine_is_configured(engine: str) -> bool:
    """True when an engine has a non-empty base URL."""
    return bool(engine_url_for_engine(engine).strip())


def engine_headers(engine: str) -> dict[str, str]:
    """Optional auth headers for custom OpenAI-compatible engines."""
    api_key = str(engine_spec(engine).get("api_key") or "").strip()
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def router_dir_for_engine(engine: str) -> str:
    """Router symlink/models directory for an engine."""
    spec = engine_spec(engine)
    if "router_dir" in spec:
        return str(spec.get("router_dir") or ROUTER_MODELS_DIR)
    return str(_engine_global(spec["router_dir_global"], ROUTER_MODELS_DIR))


def router_models_url_for_engine(engine: str) -> str:
    """Models listing endpoint for an engine (``/models`` for llamacpp, ``/v1/models`` for openai)."""
    base = engine_url_for_engine(engine).rstrip("/")
    suffix = "/v1/models" if engine_protocol(engine) == "openai" else "/models"
    return f"{base}{suffix}"


def _normalize_router_models_payload(engine: str, payload: Any) -> list[dict[str, Any]]:
    """Normalize ``/models`` (llamacpp) or ``/v1/models`` (openai) into router entries."""
    entries = (payload or {}).get("data") or [] if isinstance(payload, dict) else []
    if engine_protocol(engine) != "openai":
        return entries
    normalized: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        if "status" not in entry:
            entry["status"] = {"value": "loaded"}
        normalized.append(entry)
    return normalized


def container_for_engine(engine: str) -> str:
    """Docker container running an engine."""
    spec = engine_spec(engine)
    if "container" in spec:
        return str(spec.get("container") or spec.get("container_fallback") or "")
    # Preserve `_LLAMA_CONTAINER` for main: the VRAM helpers patch it in tests.
    return str(_engine_global(spec["container_global"], spec["container_fallback"]))


def _profile_stems(*names: str | None) -> list[str]:
    """Candidate profile stems for a model id/public name.

    Full ids only: two repositories can ship the same bare filename, so a
    basename match would silently route one repo's model to the other's engine.
    """
    stems: list[str] = []
    for raw in names:
        if not raw:
            continue
        candidates = [str(raw).strip()]
        for value in list(candidates):
            if value.endswith(".gguf"):
                candidates.append(value[: -len(".gguf")])
            if "--" in value:
                candidates.append(value.replace("--", ":"))
            if ":" in value:
                candidates.append(value.replace(":", "--"))
        for value in candidates:
            if value and value not in stems:
                stems.append(value)
    return stems


# Per-request engine resolution used to stat and json-load profile files every
# time. Key on the profile path AND its mtime, so an edit is picked up without a
# reload (and a profile written elsewhere cannot poison another model's result).
_profile_engine_cache: dict[tuple[str, int], str] = {}


def _profile_engine_from_file(path: str) -> str:
    """Read a harness profile's engine, defaulting to main on any problem."""
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return ENGINE_MAIN
    key = (path, mtime)
    cached = _profile_engine_cache.get(key)
    if cached is not None:
        return cached
    try:
        with open(path) as pf:
            profile = json.load(pf)
        if not isinstance(profile, dict):
            value = ENGINE_MAIN
        else:
            requested = str(profile.get("engine") or ENGINE_MAIN).strip().lower()
            value = requested if requested in VALID_ENGINES else ENGINE_MAIN
    except Exception:
        value = ENGINE_MAIN
    if len(_profile_engine_cache) > 512:
        _profile_engine_cache.clear()
    _profile_engine_cache[key] = value
    return value


def engine_for_backend_model(backend_model: str) -> str:
    """Resolve a router backend id's engine from its profile (default main).

    Deliberately does not call ``resolve_router_model``: resolution itself needs
    the engine before it can contact the right router.
    """
    try:
        stems = _profile_stems(backend_model, public_model_name(str(backend_model)))
        for engine in VALID_ENGINES:
            router_dir = router_dir_for_engine(engine)
            for stem in stems:
                value = _profile_engine_from_file(os.path.join(router_dir, f"{stem}.profile.json"))
                if value != ENGINE_MAIN:
                    return value
    except Exception:
        pass
    return ENGINE_MAIN


def engine_for_model(model_name: str) -> str:
    """Resolve a public/router model name's engine from its profile (default main)."""
    try:
        stems = _profile_stems(model_name, public_model_name(str(model_name)), router_filename_for_model_name(model_name))
        for engine in VALID_ENGINES:
            router_dir = router_dir_for_engine(engine)
            for stem in stems:
                value = _profile_engine_from_file(os.path.join(router_dir, f"{stem}.profile.json"))
                if value != ENGINE_MAIN:
                    return value
    except Exception:
        pass
    return ENGINE_MAIN


def engine_url_for_model(model_name: str) -> str:
    return engine_url_for_engine(engine_for_model(model_name))


def engine_url_for_backend_model(backend_model: str) -> str:
    return engine_url_for_engine(engine_for_backend_model(backend_model))


# Harness-only profile values are read from the model's own engine directory and
# never sent to llama-server as a preset (its parser rejects unknown keys). Key
# the cache on path + mtime like the engine lookup, so an edit is picked up
# without a reload and one model's profile cannot poison another's result.
_profile_value_cache: dict[tuple[str, int, str], object] = {}


def _profile_value_from_file(path: str, key: str):
    """Read one harness-only key from a profile, or None when unavailable."""
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return None
    cache_key = (path, mtime, key)
    if cache_key in _profile_value_cache:
        return _profile_value_cache[cache_key]
    try:
        with open(path) as pf:
            profile = json.load(pf)
        value = profile.get(key) if isinstance(profile, dict) else None
    except Exception:
        value = None
    if len(_profile_value_cache) > 512:
        _profile_value_cache.clear()
    _profile_value_cache[cache_key] = value
    return value


def profile_value_for_model(model_name: str | None, key: str):
    """Read a harness-only profile key from the model's own engine directory.

    Engine resolution reuses ``engine_for_model``, so a model marked
    ``engine: prism`` reads its default from the Prism router and never from
    main. A profile without an explicit engine is a main-engine profile.
    """
    if not model_name:
        return None
    try:
        name = str(model_name)
        router_dir = router_dir_for_engine(engine_for_model(name))
        stems = _profile_stems(name, public_model_name(name), router_filename_for_model_name(name))
        for stem in stems:
            value = _profile_value_from_file(os.path.join(router_dir, f"{stem}.profile.json"), key)
            if value is not None:
                return value
    except Exception:
        pass
    return None


def profile_reasoning_effort(model_name: str | None):
    """A model's default reasoning effort from its profile, if it sets one."""
    return profile_value_for_model(model_name, "reasoning-effort")


def profile_reasoning_effort_levels(model_name: str | None):
    """Named efforts the model's chat template accepts, lowest to highest.

    ``reasoning-effort-levels`` is harness-only, like ``reasoning-effort``: it
    belongs in the profile overlay, never in models.ini (llama.cpp's preset
    parser rejects unknown keys and crash-loops). A model without the key keeps
    its current numeric-effort behaviour.
    """
    value = profile_value_for_model(model_name, "reasoning-effort-levels")
    if not isinstance(value, (list, tuple)):
        return None
    levels = [str(level) for level in value if isinstance(level, str) and level]
    return levels or None


def profile_reasoning_budget(model_name: str | None):
    """A model's own thinking-phase cap from its profile, if it declares one.

    ``reasoning-budget`` is a real llama-server setting that the puller mirrors
    into the profile overlay alongside the ini section. Reading it through
    ``profile_value_for_model`` keeps the lookup engine-aware: a model marked
    ``engine: prism`` reads its own engine's profile, never main's.
    """
    return profile_value_for_model(model_name, "reasoning-budget")


def profile_thinking_off_effort(model_name: str | None):
    """Effort to send when a profile opts out of disabling thinking.

    ``thinking-off-effort`` is harness-only. Some chat templates leak reasoning
    into ``content`` when thinking is disabled; a model whose profile sets this
    key keeps ``thinking`` enabled on think=False requests and uses this value
    as ``chat_template_kwargs.reasoning_effort`` instead. An explicit caller
    effort still wins, and ``reasoning-effort-levels`` mapping applies.
    """
    return profile_value_for_model(model_name, "thinking-off-effort")


_OFF_EFFORT_NAMES = frozenset({"none", "off", "disabled"})
_EFFORT_LEVEL_ORDER = {
    "none": 0,
    "off": 0,
    "disabled": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "med": 3,
    "high": 4,
    "xhigh": 5,
    "max": 6,
}
_EFFORT_MEMBERSHIP_RE = re.compile(
    r"\b\w*reasoning_effort\b\s+(?:not\s+)?in\s*[\(\[]\s*([^\)\]]+)[\)\]]"
)
_QUOTED_LITERAL_RE = re.compile(r"""['"]([^'"]+)['"]""")
_TEMPLATE_NUMERIC_EFFORT_RE = re.compile(r"\|\s*float\b|\bis\s+(?:number|float|integer)\b")
_TEMPLATE_CONFLICT_OFF_RE = re.compile(
    r"enable_thinking\s*=\s*false\b.{0,80}reasoning_effort", re.IGNORECASE | re.DOTALL
)
_TEMPLATE_STRICT_OFF_CHECK_RE = re.compile(r"reasoning_effort\s*!=\s*['\"](?:off|none)['\"]")

# Cache GGUF/override chat-template reasoning inspection by (path, mtime_ns),
# matching _profile_value_cache so edits and re-pulls take effect immediately.
_template_reasoning_cache: dict[tuple[str, int], dict | None] = {}


def _read_gguf_chat_template(path: str) -> str | None:
    """Read only ``tokenizer.chat_template`` from a GGUF header (fast)."""
    import struct

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            struct.unpack("<I", f.read(4))
            struct.unpack("<Q", f.read(8))
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def _skip_val(val_type: int) -> bool:
                if val_type == 8:
                    sl = struct.unpack("<Q", f.read(8))[0]
                    f.seek(sl, 1)
                    return True
                if val_type in sizes:
                    f.seek(sizes[val_type], 1)
                    return True
                if val_type == 9:
                    arr_type = struct.unpack("<I", f.read(4))[0]
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    if arr_type in sizes:
                        f.seek(sizes[arr_type] * arr_len, 1)
                        return True
                    return all(_skip_val(arr_type) for _ in range(arr_len))
                return False

            for _ in range(kv_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                key = f.read(key_len).decode("utf-8", errors="replace")
                val_type = struct.unpack("<I", f.read(4))[0]
                if key == "tokenizer.chat_template" and val_type == 8:
                    str_len = struct.unpack("<Q", f.read(8))[0]
                    return f.read(str_len).decode("utf-8", errors="replace")
                if not _skip_val(val_type):
                    break
    except Exception:
        return None
    return None


def _inspect_chat_template_reasoning(template: str | None) -> dict | None:
    """Infer reasoning_effort capabilities from a Jinja chat template string.

    Pure metadata inspection (no hardcoded model names): detects whether the
    template validates ``reasoning_effort`` against a fixed set of named
    levels (such as Qwen4's ``('xhigh', 'high', 'low', 'off')`` or Bonsai's
    ``('xhigh', 'medium', 'low')``), whether it declares an off-effort value
    like ``"off"``, and whether it rejects ``enable_thinking=false`` paired
    with a non-off ``reasoning_effort``.
    """
    if not template or not isinstance(template, str):
        return None
    uses_enable_thinking = "enable_thinking" in template
    uses_reasoning_effort = "reasoning_effort" in template
    accepts_numeric = bool(uses_reasoning_effort and _TEMPLATE_NUMERIC_EFFORT_RE.search(template))

    found: list[str] = []
    seen: set[str] = set()
    if uses_reasoning_effort:
        for match in _EFFORT_MEMBERSHIP_RE.finditer(template):
            for literal in _QUOTED_LITERAL_RE.findall(match.group(1)):
                cleaned = literal.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    found.append(cleaned)

    allowed_efforts: list[str] | None = None
    if found:
        allowed_efforts = [
            val
            for _, val in sorted(
                enumerate(found),
                key=lambda item: (_EFFORT_LEVEL_ORDER.get(item[1].lower(), 50), item[0]),
            )
        ]

    off_effort = (
        next((lv for lv in allowed_efforts if lv.lower() in _OFF_EFFORT_NAMES), None)
        if allowed_efforts
        else None
    )
    forbids_effort_when_thinking_off = bool(
        uses_enable_thinking
        and uses_reasoning_effort
        and (
            _TEMPLATE_CONFLICT_OFF_RE.search(template)
            or _TEMPLATE_STRICT_OFF_CHECK_RE.search(template)
        )
    )
    named_levels = allowed_efforts if (allowed_efforts and not accepts_numeric) else None
    return {
        "uses_enable_thinking": uses_enable_thinking,
        "uses_reasoning_effort": uses_reasoning_effort,
        "accepts_numeric": accepts_numeric,
        "allowed_efforts": allowed_efforts,
        "named_levels": named_levels,
        "off_effort": off_effort,
        "forbids_effort_when_thinking_off": forbids_effort_when_thinking_off,
    }


def _resolve_model_template_source(model_name: str | None) -> tuple[str, bool] | None:
    """Return ``(path, is_gguf)`` for a model's chat template, if available."""
    if not model_name:
        return None
    try:
        name = str(model_name)
        engine = engine_for_model(name)
        router_dir = router_dir_for_engine(engine)
        stems = _profile_stems(name, public_model_name(name), router_filename_for_model_name(name))

        # 1. Explicit chat-template-file override in profile or models.ini.
        tmpl_override = profile_value_for_model(name, "chat-template-file")
        if not tmpl_override:
            for stem in stems:
                val = _read_ini_section_setting(stem, "chat-template-file", engine=engine).strip()
                if val:
                    tmpl_override = val
                    break
        if isinstance(tmpl_override, str) and tmpl_override.strip():
            cand = tmpl_override.strip()
            for candidate in (cand, os.path.join(router_dir, os.path.basename(cand))):
                if os.path.isfile(candidate):
                    return candidate, False

        # 2. GGUF path from models.ini (handles split GGUFs like *-00001-of-00002.gguf).
        for stem in stems:
            ini_model = _read_ini_section_setting(stem, "model", engine=engine).strip()
            if ini_model:
                for candidate in (ini_model, os.path.join(router_dir, os.path.basename(ini_model))):
                    if os.path.isfile(candidate):
                        return candidate, True

        # 3. Direct router symlink/file fallback.
        for stem in stems:
            candidate = os.path.join(router_dir, stem if stem.endswith(".gguf") else f"{stem}.gguf")
            if os.path.isfile(candidate):
                return candidate, True
    except Exception:
        return None
    return None


def _model_template_reasoning_info(model_name: str | None) -> dict | None:
    """Read and cache chat-template reasoning capabilities for ``model_name``."""
    source = _resolve_model_template_source(model_name)
    if source is None:
        return None
    path, is_gguf = source
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return None
    cache_key = (path, mtime)
    if cache_key in _template_reasoning_cache:
        return _template_reasoning_cache[cache_key]
    try:
        if is_gguf:
            template = _read_gguf_chat_template(path)
        else:
            with open(path, encoding="utf-8", errors="replace") as tf:
                template = tf.read()
        info = _inspect_chat_template_reasoning(template)
    except Exception:
        info = None
    if len(_template_reasoning_cache) > 256:
        _template_reasoning_cache.clear()
    _template_reasoning_cache[cache_key] = info
    return info


def _split_effort_levels(
    levels: list[str] | None,
) -> tuple[list[str] | None, list[str] | None, str | None]:
    """Return ``(all_levels, active_levels, off_effort)`` for a levels list.

    Off-level names (``"off"``, ``"none"``, ``"disabled"``) stay accepted as
    explicit named levels, while numeric efforts (0..0.99) map across the
    active reasoning levels so a low numeric effort never disables thinking.
    """
    if not levels:
        return None, None, None
    off_effort = next((lv for lv in levels if lv.lower() in _OFF_EFFORT_NAMES), None)
    active = [lv for lv in levels if lv.lower() not in _OFF_EFFORT_NAMES]
    return list(levels), (active or list(levels)), off_effort


def _model_effort_policy(model_name: str | None, fallback_model: str | None = None) -> dict:
    """Resolve effective effort-level rules from profile overlay + chat template."""
    profile_levels = profile_reasoning_effort_levels(model_name)
    if profile_levels is None and fallback_model and fallback_model != model_name:
        profile_levels = profile_reasoning_effort_levels(fallback_model)

    template_info = _model_template_reasoning_info(model_name)
    if template_info is None and fallback_model and fallback_model != model_name:
        template_info = _model_template_reasoning_info(fallback_model)

    if profile_levels:
        all_levels, active_levels, off_effort = _split_effort_levels(profile_levels)
        if off_effort is None and template_info and template_info.get("off_effort"):
            off_effort = template_info["off_effort"]
            if all_levels is not None and off_effort not in all_levels:
                all_levels = [off_effort, *all_levels]
    elif template_info and template_info.get("named_levels"):
        all_levels, active_levels, off_effort = _split_effort_levels(template_info["named_levels"])
    else:
        all_levels, active_levels, off_effort = None, None, None

    forbids_effort_when_thinking_off = bool(
        template_info and template_info.get("forbids_effort_when_thinking_off")
    )
    return {
        "levels": all_levels,
        "active_levels": active_levels,
        "off_effort": off_effort,
        "forbids_effort_when_thinking_off": forbids_effort_when_thinking_off,
    }


def gguf_file_size_mib(model_path: str) -> float:
    """GGUF size on disk in MiB; 0.0 when missing or unreadable."""
    try:
        return os.path.getsize(model_path) / (1024 * 1024)
    except (OSError, TypeError, ValueError):
        return 0.0


def _engine_from_action_payload(payload) -> str:
    """Infer an engine from a router action's model without resolving it.

    A profile that says ``engine: prism`` is the only way to leave the main
    engine. Explicit callers may still pass ``engine=`` to override this.
    """
    if isinstance(payload, dict):
        model = payload.get("model") or payload.get("model_name") or payload.get("backend_model")
    else:
        model = payload
    if not model:
        return ENGINE_MAIN
    return engine_for_backend_model(str(model))


def _wait_for_engine(engine: str):
    """Call ``wait_for_llama_server`` without changing main-engine call shapes."""
    if engine == ENGINE_MAIN:
        return wait_for_llama_server()
    return wait_for_llama_server(engine=engine)


async def _is_healthy_for_engine(backend_model: str, engine: str):
    """Call ``is_child_model_healthy`` without changing main-engine call shapes."""
    if engine == ENGINE_MAIN:
        return await is_child_model_healthy(backend_model)
    return await is_child_model_healthy(backend_model, engine=engine)


# Structured model error log - JSONL file + in-memory ring buffer
MODEL_ERRORS_FILE = os.path.join(os.getenv("DATA_DIR", "data"), "model_errors.jsonl")
_model_errors_buffer: deque = deque(maxlen=500)
_model_errors_lock = threading.Lock()

# Reference counting for active requests to prevent unloading in-use models
active_requests: dict[str, int] = {}
# Counts of requests that have been admitted (wait_for_slot / ensure_model) but
# are not yet in-flight, keyed by backend model id. Lets the unload path avoid
# swapping out a model that an already-queued request depends on.
queued_requests: dict[str, int] = {}
# High-water mark and admission count per backend model id, for /admin/runtime.
# These used to be emitted as literal 0, so the dashboard showed "0 peak" and
# "0 requests" for a model no matter how much traffic it had served.
peak_active_requests: dict[str, int] = {}
total_requests_processed: dict[str, int] = {}
active_requests_lock = asyncio.Condition()

# Priority-FIFO slot admission queue & bounded backpressure.
# Canonical scale matching SharedLLM's services/gateway/messaging.py (higher = more urgent):
#   CRITICAL (200) > HIGH (100) > NORMAL (50) > LOW (0) > KEEPER (-10)
PRIORITY_KEEPER = -10     # Prompt-keeper warmups (yields immediately to all real traffic)
PRIORITY_LOW = 0          # Background Raven missions, trainer, benchmarks, coding agents
PRIORITY_NORMAL = 50      # Standard interactive chat, librarian queries
PRIORITY_HIGH = 100       # Voice commands, home automation, quick control
PRIORITY_VOICE = 110      # Somebody is talking to the house: ahead of everything but an emergency
PRIORITY_CRITICAL = 200   # Emergency (SOS, security alerts)

PRIORITY_NAMES = {
    PRIORITY_KEEPER: "KEEPER",
    PRIORITY_LOW: "LOW",
    PRIORITY_NORMAL: "NORMAL",
    PRIORITY_HIGH: "HIGH",
    PRIORITY_CRITICAL: "CRITICAL",
}

MAX_QUEUE_DEPTH = max(1, int(os.getenv("PROXY_MAX_QUEUE_DEPTH", "32")))
HIGH_PRIORITY_QUEUE_RESERVE = max(1, int(os.getenv("PROXY_HIGH_PRIORITY_QUEUE_RESERVE", "8")))

_CRITICAL_PRIORITY_SOURCES = ("emergency", "/sos", "shared-llm/critical", "security-alert")
_HIGH_PRIORITY_SOURCES = ("voice/", "shared-llm/voice", "homehub/voice", "alexa", "echo")
# Readers of the Bible, a devotional or a study: behind the voice assistant, ahead of the rest.
_BIBLE_PRIORITY_SOURCES = ("shared-llm/bible", "shared-llm/devotional", "shared-llm/beloved")
_LOW_PRIORITY_SOURCES = (
    "shared-llm/raven",
    "shared-llm/trainer",
    "benchmark",
    "trainer",
    "training",
    "batch",
    "background",
    "cron",
    "indexer",
    "opencode",
    "eval",
    "curator",
)

_slot_waiter_seq = itertools.count()
# Per-task request priority inherited by ensure_model / swap drain without changing call signatures.
_CURRENT_INFLIGHT: contextvars.ContextVar[Any] = contextvars.ContextVar("alpaca_inflight", default=None)
_CURRENT_REQUEST_PRIORITY: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_CURRENT_REQUEST_PRIORITY", default=PRIORITY_NORMAL
)
# Request source (x-request-source) and whether this task is a real inference call.
# Set in resolve_request_priority(); read by the benchmark-exclusive gate in ensure_model.
_CURRENT_REQUEST_SOURCE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_CURRENT_REQUEST_SOURCE", default=""
)
_CURRENT_REQUEST_IS_INFERENCE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_CURRENT_REQUEST_IS_INFERENCE", default=False
)
#: The container a request comes from ("alpaca-curator"), when it is one of ours.
_CURRENT_CLIENT_HOST: contextvars.ContextVar[str] = contextvars.ContextVar("_CURRENT_CLIENT_HOST", default="")
# Per-backend min-heap of [-priority, seq, cancelled_flag, is_prompt_keeper, asyncio.Event, meta].
# Negating priority matches SharedLLM's ZSET score (-priority * 1e9 + ts): higher priority first, FIFO ties.
# ``meta`` is the one place the Request Monitor learns who is waiting and for how long; the heap
# itself only orders them.
_slot_waiters: dict[str, list[list[Any]]] = {}
# Last known total llama-server slot count per backend_model (from /slots).
_slot_capacity_cache: dict[str, int] = {}
# Monotonic timestamp of most recent active slot admission per backend_model.
_last_slot_admit_ts: dict[str, float] = {}
# Count of requests blocked waiting to acquire router_model_lock, keyed by backend_model.
# Subtracted from queued_requests in _ensure_model_impl's swap drain wait so a request
# waiting for router_model_lock cannot deadlock the holder waiting for queued_requests == 0.
# A request waiting for a picture to finish is counted here too: the picture waits for the
# model's own requests first, so counting it as queued would make the two wait for each other.
_waiting_for_router_lock: dict[str, int] = {}


@asynccontextmanager
async def _not_blocking_a_swap(backend_model: str | None):
    """While inside, this queued request does not hold up a swap of ``backend_model``."""
    if not backend_model:
        yield
        return
    _waiting_for_router_lock[backend_model] = _waiting_for_router_lock.get(backend_model, 0) + 1
    try:
        await _notify_active_lock_safe()
        yield
    finally:
        _waiting_for_router_lock[backend_model] = max(0, _waiting_for_router_lock.get(backend_model, 0) - 1)

# Pre-emption: when a HIGH/CRITICAL request needs a slot, abort in-flight LOW requests on
# the same backend so voice/automation traffic is not stuck behind background work.
PROXY_PREEMPT_LOW_FOR_HIGH = os.getenv("PROXY_PREEMPT_LOW_FOR_HIGH", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
PROXY_PREEMPT_RETRY_AFTER_S = max(1, int(os.getenv("PROXY_PREEMPT_RETRY_AFTER_S", "30")))

# Benchmark-exclusive mode. A benchmark run owns the card for its duration: other
# inference is either told the proxy is busy (voice, HIGH) or made to wait for the
# run to finish (background, NORMAL/LOW) instead of contending for a slot or swapping
# the benchmark's model out mid-run. CRITICAL (emergency) always passes through.
#
# The background wait is deliberately short. A client that polls every couple of
# minutes (the Guardian does) would otherwise stack one queued request per poll for
# the whole run, and the proxy would release the whole pile at once when the run
# ended. A short grace covers requests that arrive just before the finish; the rest
# are rejected as busy and retried by the client.
PROXY_BENCHMARK_BUSY_WAIT_S = max(0, int(os.getenv("PROXY_BENCHMARK_BUSY_WAIT_S", "30")))
PROXY_BENCHMARK_BUSY_RETRY_AFTER_S = max(1, int(os.getenv("PROXY_BENCHMARK_BUSY_RETRY_AFTER_S", "120")))
PROXY_BENCHMARK_STALE_S = max(60, int(os.getenv("PROXY_BENCHMARK_STALE_S", "1800")))
PROXY_BENCHMARK_POLL_S = max(0.05, float(os.getenv("PROXY_BENCHMARK_POLL_S", "2.0")))

_benchmark_state_lock = threading.Lock()
_benchmark_state: dict[str, Any] = {
    "active": False,
    "model": None,
    "run_id": None,
    "eta_s": None,
    "last_activity": 0.0,
}


class BenchmarkBusyError(Exception):
    """A benchmark owns the card; the caller should retry later."""

    def __init__(self, reason: str = "background") -> None:
        self.reason = reason
        super().__init__(reason)


def get_benchmark_state() -> dict[str, Any]:
    """Snapshot of benchmark-exclusive state, self-clearing if the run went stale."""
    with _benchmark_state_lock:
        state = dict(_benchmark_state)
    if (
        state.get("active")
        and state.get("last_activity")
        and time.time() - state["last_activity"] > PROXY_BENCHMARK_STALE_S
    ):
        with _benchmark_state_lock:
            if (
                _benchmark_state.get("active")
                and time.time() - _benchmark_state.get("last_activity", 0.0) > PROXY_BENCHMARK_STALE_S
            ):
                _benchmark_state["active"] = False
                _benchmark_state["model"] = None
                _benchmark_state["run_id"] = None
                _benchmark_state["eta_s"] = None
                _benchmark_state["last_activity"] = 0.0
        state["active"] = False
        state["stale"] = True
    return state


def set_benchmark_state(
    active: bool,
    model: str | None = None,
    run_id: str | None = None,
    eta_s: int | None = None,
) -> dict[str, Any]:
    with _benchmark_state_lock:
        _benchmark_state["active"] = bool(active)
        if active:
            if model is not None:
                _benchmark_state["model"] = model
            if run_id is not None:
                _benchmark_state["run_id"] = run_id
            if eta_s is not None:
                _benchmark_state["eta_s"] = eta_s
            _benchmark_state["last_activity"] = time.time()
        else:
            _benchmark_state["model"] = None
            _benchmark_state["run_id"] = None
            _benchmark_state["eta_s"] = None
            _benchmark_state["last_activity"] = 0.0
        return dict(_benchmark_state)


def _benchmark_exclusive_active() -> bool:
    return bool(get_benchmark_state().get("active"))


def _is_benchmark_source(source: str | None) -> bool:
    return "benchmark" in str(source or "").lower()


def _touch_benchmark_activity() -> None:
    with _benchmark_state_lock:
        if _benchmark_state.get("active"):
            _benchmark_state["last_activity"] = time.time()


async def _wait_for_benchmark_end() -> None:
    """Wait for the current benchmark to finish (bounded by PROXY_BENCHMARK_BUSY_WAIT_S)."""
    deadline = time.monotonic() + PROXY_BENCHMARK_BUSY_WAIT_S if PROXY_BENCHMARK_BUSY_WAIT_S > 0 else None
    while _benchmark_exclusive_active():
        if deadline is not None and time.monotonic() >= deadline:
            return
        await asyncio.sleep(PROXY_BENCHMARK_POLL_S)


async def _benchmark_gate() -> None:
    """Gate a non-benchmark inference request while a benchmark owns the card."""
    if not _benchmark_exclusive_active():
        return
    if _is_benchmark_source(_CURRENT_REQUEST_SOURCE.get()):
        return
    priority = _CURRENT_REQUEST_PRIORITY.get()
    if priority < PRIORITY_LOW:
        # Prompt-keeper warmups (PRIORITY_KEEPER) yield to everything and never load a
        # model; waiting here would only hang a best-effort background warmup.
        return
    if priority >= PRIORITY_CRITICAL:
        return
    if priority >= PRIORITY_HIGH:
        raise BenchmarkBusyError("voice")
    ticket = _watch_queued_request(reason="benchmark")
    try:
        await _wait_for_benchmark_end()
        if _benchmark_exclusive_active():
            raise BenchmarkBusyError("background")
    finally:
        _unwatch_queued_request(ticket)


class _InflightRequest:
    """A slot-holding request that can be pre-empted by higher-priority traffic."""

    __slots__ = (
        "abort_event",
        "aborted_for",
        "backend_model",
        "endpoint_format",
        "is_prompt_keeper",
        "priority",
        "request_id",
        "source",
        "stream_started",
        "upstream_response",
    )

    def __init__(
        self,
        request_id: str,
        backend_model: str,
        priority: int,
        source: str,
        *,
        endpoint_format: str = "openai",
        is_prompt_keeper: bool = False,
    ) -> None:
        self.request_id = request_id
        self.backend_model = backend_model
        self.priority = priority
        self.source = source
        self.abort_event = asyncio.Event()
        self.aborted_for: dict[str, str] | None = None
        self.endpoint_format = endpoint_format  # "openai" or "ollama"
        self.stream_started = False
        self.is_prompt_keeper = is_prompt_keeper
        self.upstream_response: Any = None


# backend_model -> request_id -> _InflightRequest
_inflight_by_backend: dict[str, dict[str, _InflightRequest]] = {}
_inflight_lock = threading.Lock()


def _preempt_error_openai() -> dict[str, Any]:
    return {
        "error": {
            "type": "preempted",
            "message": "Interrupted for a voice request; retry later.",
        }
    }


def _preempt_error_ollama() -> dict[str, Any]:
    return {"error": {"type": "preempted", "message": "Interrupted for a voice request; retry later."}}


def _preempt_retry_after_headers() -> dict[str, str]:
    return {"Retry-After": str(PROXY_PREEMPT_RETRY_AFTER_S)}


def register_inflight_request(
    backend_model: str,
    request_id: str,
    priority: int,
    source: str,
    *,
    endpoint_format: str = "openai",
    is_prompt_keeper: bool = False,
) -> _InflightRequest:
    entry = _InflightRequest(
        request_id,
        backend_model,
        priority,
        source,
        endpoint_format=endpoint_format,
        is_prompt_keeper=is_prompt_keeper,
    )
    with _inflight_lock:
        _inflight_by_backend.setdefault(backend_model, {})[request_id] = entry
    _CURRENT_INFLIGHT.set(entry)
    return entry


def unregister_inflight_request(backend_model: str | None, request_id: str | None) -> None:
    if not backend_model or not request_id:
        return
    with _inflight_lock:
        bucket = _inflight_by_backend.get(backend_model)
        if not bucket:
            return
        bucket.pop(request_id, None)
        if not bucket:
            _inflight_by_backend.pop(backend_model, None)


def _high_pressure_on_backend(backend_model: str) -> bool:
    """True when a HIGH+ request is queued or in flight on the backend."""
    with _inflight_lock:
        for entry in _inflight_by_backend.get(backend_model, {}).values():
            if not entry.is_prompt_keeper and entry.priority >= PRIORITY_HIGH:
                return True
    for item in _slot_waiters.get(backend_model, []):
        # item: [-priority, seq, cancelled, is_prompt_keeper, event]
        if not item[2] and not item[3] and -item[0] >= PRIORITY_HIGH:
            return True
    return False


def preempt_low_requests(
    backend_model: str,
    *,
    for_request_id: str,
    for_source: str,
    for_priority: int,
) -> int:
    """Abort in-flight LOW requests on backend_model to make room for a HIGH+ request.

    Returns the number of requests aborted. Never aborts NORMAL/HIGH/CRITICAL or
    prompt-keeper requests. Idempotent per target (abort_event is an Event).
    """
    if not PROXY_PREEMPT_LOW_FOR_HIGH:
        return 0
    if for_priority < PRIORITY_HIGH:
        return 0
    aborted = 0
    with _inflight_lock:
        targets = list(_inflight_by_backend.get(backend_model, {}).values())
    for entry in targets:
        if entry.is_prompt_keeper:
            continue
        if _benchmark_exclusive_active() and _is_benchmark_source(entry.source):
            continue
        if entry.priority > PRIORITY_LOW:
            continue
        if entry.request_id == for_request_id:
            continue
        if entry.abort_event.is_set():
            continue
        entry.aborted_for = {"request_id": for_request_id, "source": for_source, "priority": for_priority}
        entry.abort_event.set()
        resp = entry.upstream_response
        if resp is not None:
            with suppress(Exception):
                asyncio.get_running_loop().create_task(resp.aclose())
        aborted += 1
        logger.info(
            f"[preempt] aborted {entry.request_id} ({entry.source}, LOW) for {for_request_id} ({for_source}, HIGH)"
        )
    return aborted


def keeps_last_lane_free(total: int, free: int, priority: int, is_prompt_keeper: bool = False) -> bool:
    """True when background work must wait because it would take a model's last free lane.

    A model with several lanes keeps one for people: a question to the voice assistant then
    starts at once instead of waiting for, or cancelling, a long coding task. A benchmark
    that has the model to itself may use them all.
    """
    if is_prompt_keeper or priority > PRIORITY_LOW or total < 2 or _benchmark_exclusive_active():
        return False
    return free <= 1


def _is_bible_source(source: str) -> bool:
    return any(tok in source.lower() for tok in _BIBLE_PRIORITY_SOURCES)


def lane_for_request(backend_model: str | None) -> int | None:
    """The lane this request asks for on a model with two of them; None leaves it to the engine.

    Left to itself the engine gives a new task the lane that was idle longest, which can be the one that
    remembers the voice assistant's long system prompt. Reading that again takes half a minute. So
    background work always has the last lane, and everyone else the first one while it is free.
    """
    if _slot_capacity_cache.get(backend_model or "") != 2:
        return None
    if _CURRENT_REQUEST_PRIORITY.get() == PRIORITY_LOW:
        return 1
    if _CURRENT_REQUEST_PRIORITY.get() == PRIORITY_KEEPER:
        return 0  # where the next question finds what was read for it, and where it is saved from
    own = _CURRENT_INFLIGHT.get()
    with _inflight_lock:
        others = [e for e in _inflight_by_backend.get(backend_model, {}).values() if e is not own]
    if not others and _is_bible_source(_CURRENT_REQUEST_SOURCE.get()):
        return 1  # its own long prompt, so the voice assistant's stays where it is
    return None if any(e.priority != PRIORITY_LOW for e in others) else 0


def use_own_lane(payload: dict, backend_model: str | None) -> dict:
    lane = lane_for_request(backend_model)
    if lane is not None:
        payload["id_slot"] = lane
    return payload


def _only_background_work(own_queued: int = 0) -> bool:
    """True when all that runs or waits is background work, and each busy model still has a free lane."""
    for backend, running in active_requests.items():
        if running <= 0:
            continue
        with _inflight_lock:
            background = sum(e.priority == PRIORITY_LOW for e in _inflight_by_backend.get(backend, {}).values())
        if background < running or running >= _slot_capacity_cache.get(backend, 1):
            return False
    waiting = [item for heap in _slot_waiters.values() for item in heap if not item[2] and not item[3]]
    if any(-item[0] > PRIORITY_LOW for item in waiting):
        return False
    return _total_queued_count() <= own_queued + len(waiting)


def priority_label(priority: int) -> str:
    """Human-readable tier name matching SharedLLM's PRIORITY_NAMES."""
    if priority >= PRIORITY_CRITICAL:
        return "CRITICAL"
    if priority >= PRIORITY_HIGH:
        return "HIGH"
    if priority >= PRIORITY_NORMAL:
        return "NORMAL"
    if priority >= PRIORITY_LOW:
        return "LOW"
    return "KEEPER"


def resolve_request_priority(request: Request | None, body: dict | None = None) -> int:
    """Resolve scheduling priority (higher = more urgent, matching SharedLLM's messaging.py)."""
    _CURRENT_REQUEST_IS_INFERENCE.set(True)
    _CURRENT_REQUEST_SOURCE.set(str(getattr(getattr(request, "state", None), "request_source", "") or ""))
    _CURRENT_CLIENT_HOST.set(str(getattr(getattr(request, "state", None), "client_host", "") or ""))
    resolved = PRIORITY_NORMAL
    if request is not None and is_prompt_keeper_request(request):
        resolved = PRIORITY_KEEPER
        _CURRENT_REQUEST_PRIORITY.set(resolved)
        return resolved
    raw = None
    if request is not None:
        raw = request.headers.get("x-priority") or request.headers.get("x-alpaca-priority")
    if raw is None and isinstance(body, dict):
        raw = body.get("priority")
    explicit_resolved = False
    if raw is not None:
        val = str(raw).strip().lower()
        if val in ("critical", "emergency", "sos"):
            resolved = PRIORITY_CRITICAL
            explicit_resolved = True
        elif val in ("high", "urgent", "voice", "interactive"):
            resolved = PRIORITY_HIGH
            explicit_resolved = True
        elif val in ("normal", "default", "medium"):
            resolved = PRIORITY_NORMAL
            explicit_resolved = True
        elif val in ("low", "background", "batch", "bulk", "raven", "trainer"):
            resolved = PRIORITY_LOW
            explicit_resolved = True
        elif val in ("keeper", "warmup"):
            resolved = PRIORITY_KEEPER
            explicit_resolved = True
        else:
            try:
                resolved = max(PRIORITY_KEEPER, min(PRIORITY_CRITICAL, int(val)))
                explicit_resolved = True
            except ValueError:
                pass
    source = str(getattr(getattr(request, "state", None), "request_source", "") or "").lower()
    if not explicit_resolved:
        if any(tok in source for tok in _CRITICAL_PRIORITY_SOURCES):
            resolved = PRIORITY_CRITICAL
        elif any(tok in source for tok in _HIGH_PRIORITY_SOURCES + _BIBLE_PRIORITY_SOURCES):
            resolved = PRIORITY_HIGH
        elif any(tok in source for tok in _LOW_PRIORITY_SOURCES):
            resolved = PRIORITY_LOW
    if resolved == PRIORITY_HIGH and any(tok in source for tok in _HIGH_PRIORITY_SOURCES):
        resolved = PRIORITY_VOICE
    if _is_benchmark_source(source):
        _touch_benchmark_activity()
        if _benchmark_exclusive_active():
            resolved = max(resolved, PRIORITY_HIGH)
    _CURRENT_REQUEST_PRIORITY.set(resolved)
    if request is not None:
        request.state.request_priority = resolved
    return resolved


def _prune_slot_waiters(backend_model: str) -> list[list[Any]]:
    """Pop cancelled entries from the front of the per-model priority heap."""
    heap = _slot_waiters.get(backend_model)
    if not heap:
        return []
    while heap and heap[0][2]:
        heapq.heappop(heap)
    if not heap:
        _slot_waiters.pop(backend_model, None)
        return []
    return heap


def _notify_slot_waiters(backend_model: str | None = None) -> None:
    """Synchronously wake the head waiter(s) so they re-evaluate slot availability immediately."""
    targets = [backend_model] if backend_model else list(_slot_waiters.keys())
    for bm in targets:
        heap = _prune_slot_waiters(bm)
        if heap:
            heap[0][4].set()


def _enqueue_slot_waiter(
    backend_model: str,
    priority: int,
    is_prompt_keeper: bool = False,
    meta: dict[str, Any] | None = None,
) -> list[Any]:
    """Insert a waiter into the per-model priority-FIFO min-heap and wake the head if changed."""
    entry: list[Any] = [
        -priority,
        next(_slot_waiter_seq),
        False,
        is_prompt_keeper,
        asyncio.Event(),
        meta or {},
    ]
    heap = _slot_waiters.setdefault(backend_model, [])
    prev_head = _prune_slot_waiters(backend_model)
    prev_head_entry = prev_head[0] if prev_head else None
    heapq.heappush(heap, entry)
    if heap[0] is entry:
        entry[4].set()
        if prev_head_entry is not None and prev_head_entry is not entry:
            prev_head_entry[4].set()
    return entry


def _is_head_waiter(backend_model: str, entry: list[Any]) -> bool:
    """Return True if ``entry`` is currently the highest-priority live waiter for ``backend_model``."""
    heap = _prune_slot_waiters(backend_model)
    return bool(heap and heap[0] is entry)


# Queue visibility. A request can wait in two places: for a running benchmark to end (before it
# has a model at all) or for a free slot on a model. Neither reached ``active_request_details``,
# so the Request Monitor showed an idle proxy while a queue built up behind a benchmark. Both
# kinds are recorded here with what is known at that moment.
_queue_watch: dict[int, dict[str, Any]] = {}
_queue_watch_lock = threading.Lock()
_queue_watch_seq = itertools.count(1)


def _watch_queued_request(*, reason: str, backend: str | None = None) -> int:
    """Record a request that has started waiting, and return the ticket to clear it with."""
    ticket = next(_queue_watch_seq)
    with _queue_watch_lock:
        _queue_watch[ticket] = {
            "request_id": f"queued-w-{ticket}",
            "reason": reason,
            "backend": backend,
            "model": None,
            "source": _CURRENT_REQUEST_SOURCE.get() or "unknown",
            "priority": _CURRENT_REQUEST_PRIORITY.get(),
            "queued_at": time.time(),
        }
    return ticket


def _unwatch_queued_request(ticket: int) -> None:
    with _queue_watch_lock:
        _queue_watch.pop(ticket, None)


def _queued_row(meta: dict[str, Any], now: float, position: int | None) -> dict[str, Any]:
    queued_at = float(meta.get("queued_at") or now)
    raw_prio = meta.get("priority")
    prio_val = PRIORITY_NORMAL if raw_prio is None else int(raw_prio)
    return {
        "request_id": str(meta.get("request_id") or f"queued-{int(queued_at * 1000)}"),
        "model": meta.get("model") or meta.get("backend") or "",
        "backend_model": meta.get("backend") or "",
        "request_source": meta.get("source") or "unknown",
        "priority": priority_label(prio_val),
        "reason": meta.get("reason") or "slot",
        "position": position,
        "queued_at": queued_at,
        "waiting_s": round(max(0.0, now - queued_at), 1),
    }


def queued_request_details() -> list[dict[str, Any]]:
    """Everything waiting right now, in the order it will be served.

    A benchmark waiter comes first (it is ahead of the model queue), then each backend's heap in
    its own order, numbered so a person can see they are second in line rather than merely queued.
    Prompt-keeper warmups and cancelled waiters are left out: neither is work anyone is waiting on.
    """
    now = time.time()
    rows: list[dict[str, Any]] = []
    with _queue_watch_lock:
        waiting = [dict(meta) for meta in _queue_watch.values()]
    for meta in sorted(waiting, key=lambda item: item.get("queued_at") or 0.0):
        rows.append(_queued_row(meta, now, None))
    for backend, heap in list(_slot_waiters.items()):
        position = 0
        for entry in sorted(list(heap), key=lambda item: (item[0], item[1])):
            if len(entry) < 6 or entry[2] or entry[3]:
                continue
            position += 1
            meta = dict(entry[5] or {})
            meta.setdefault("backend", backend)
            rows.append(_queued_row(meta, now, position))
    return rows


def _queued_blocking_swap(other_id: str, caller_priority: int) -> int:
    """Count queued requests on ``other_id`` that should finish before ``caller_priority`` swaps it out.

    * Normal/low callers wait for all non-router-blocked queued requests on ``other_id``
      so back-to-back requests for the loaded model do not thrash.
    * High/critical callers (voice, emergency) only wait for equal-or-higher-priority
      waiters on ``other_id`` so an urgent household request never stalls behind queued
      background/benchmark/coding work on another model.
    """
    eff_q = max(0, queued_requests.get(other_id, 0) - _waiting_for_router_lock.get(other_id, 0))
    if eff_q == 0:
        return 0
    if caller_priority < PRIORITY_HIGH:
        return eff_q
    heap = _slot_waiters.get(other_id) or []
    live_waiters = [item for item in heap if not item[2]]
    if not live_waiters:
        # Queued requests exist that haven't entered _slot_waiters yet; be conservative only if none known low
        return 0
    return sum(1 for item in live_waiters if (-item[0]) >= caller_priority)


def _has_non_keeper_work(backend_model: str | None = None, *, own_queued: int = 0) -> bool:
    """Return True when real (non-prompt-keeper) inference work is active or waiting.

    Background work with its own lane does not count: the keeper warms the other one beside it.
    """
    if _only_background_work(own_queued):
        return False
    if any(v > 0 for v in active_requests.values()):
        return True
    keeper_in_heaps = 0
    for bm, heap in list(_slot_waiters.items()):
        for item in heap:
            if item[2]:
                continue
            if item[3]:
                keeper_in_heaps += 1
            elif not backend_model or bm == backend_model:
                return True
    return _total_queued_count() > max(own_queued, keeper_in_heaps)


def _total_queued_count() -> int:
    """Total number of requests currently queued across all local models."""
    return sum(max(0, v) for v in queued_requests.values())


def _check_queue_admission(priority: int, is_prompt_keeper: bool = False) -> tuple[bool, str]:
    """Check whether a newly arriving request may enter the queue.

    Returns ``(True, "")`` if admitted, or ``(False, reason_code)`` to reject
    immediately with HTTP 503 + Retry-After before consuming memory or sockets.
    """
    if is_prompt_keeper and _has_non_keeper_work():
        return False, "prompt_keeper_deferred"
    queued = _total_queued_count()
    reserve = 0
    if priority >= PRIORITY_CRITICAL:
        reserve = HIGH_PRIORITY_QUEUE_RESERVE * 2
    elif priority >= PRIORITY_HIGH:
        reserve = HIGH_PRIORITY_QUEUE_RESERVE
    limit = MAX_QUEUE_DEPTH + reserve
    if queued >= limit:
        return False, "queue_full"
    return True, ""


def _queue_rejected_response(reason: str, *, openai_format: bool = True) -> JSONResponse:
    """Build a consistent HTTP 503 backpressure response with Retry-After."""
    if reason == "prompt_keeper_deferred":
        msg = "Prompt-keeper warmup deferred while real requests are active or queued"
        retry_after = "10"
    else:
        msg = f"Alpaca request queue is full (max {MAX_QUEUE_DEPTH}); retry shortly"
        retry_after = "5"
    if openai_format:
        content: dict[str, Any] = {
            "error": {
                "message": msg,
                "type": "rate_limit_error",
                "param": "model",
                "code": reason,
            }
        }
    else:
        content = {"error": msg, "status": reason}
    return JSONResponse(status_code=503, content=content, headers={"Retry-After": retry_after})


def _release_queued_sync(backend: str | None) -> None:
    """Synchronously decrement queued_requests and wake waiters (immune to CancelledError)."""
    if backend:
        queued_requests[backend] = max(0, queued_requests.get(backend, 0) - 1)
        _notify_slot_waiters(backend)


def _release_active_slot_sync(backend_model: str | None, request_id: str | None = None) -> None:
    """Synchronously release an in-flight slot and wake the next queued waiter (immune to CancelledError)."""
    if backend_model:
        if request_id:
            unregister_inflight_request(backend_model, request_id)
        _track_active(backend_model, -1)


async def _notify_active_lock_safe() -> None:
    """Best-effort notify_all on active_requests_lock without failing on cancellation."""
    with suppress(BaseException):
        async with active_requests_lock:
            active_requests_lock.notify_all()


class _SlotLease:
    """Idempotent queue/active slot lease for StreamingResponse handoffs.

    In Starlette, if a client disconnects before the response body iterator
    starts, an async generator's ``finally:`` block never runs. Attaching
    ``BackgroundTask(lease.release)`` to ``StreamingResponse`` AND calling
    ``await lease.release()`` inside the generator's ``finally:`` guarantees the
    slot/queued count is released exactly once on every exit path.
    """

    def __init__(
        self,
        request_id: str,
        *,
        queued_backend: str | None = None,
        active_backend: str | None = None,
    ) -> None:
        self.request_id = request_id
        self.queued_backend = queued_backend
        self.active_backend = active_backend
        self.released = False

    def mark_activated(self, backend_model: str | None) -> None:
        self.queued_backend = None
        self.active_backend = backend_model

    def release_sync(self, *, complete_request: bool = True) -> bool:
        if self.released:
            return False
        self.released = True
        released = False
        if self.queued_backend:
            _release_queued_sync(self.queued_backend)
            self.queued_backend = None
            released = True
        if self.active_backend:
            _release_active_slot_sync(self.active_backend, self.request_id)
            self.active_backend = None
            released = True
        if complete_request:
            complete_active_request(self.request_id)
        return released

    async def release(self, *, complete_request: bool = True) -> None:
        if self.release_sync(complete_request=complete_request):
            await _notify_active_lock_safe()


def _track_active(backend_model: str, delta: int) -> None:
    """Single writer for the in-flight counter, so peak/total cannot drift.

    The counter has ~15 increment/decrement sites across the completion paths;
    updating the derived figures anywhere but here is how they drift. Safe to
    call with `active_requests_lock` held: it never awaits.
    """
    current = max(0, active_requests.get(backend_model, 0) + delta)
    active_requests[backend_model] = current
    if delta > 0:
        _last_slot_admit_ts[backend_model] = time.monotonic()
        peak_active_requests[backend_model] = max(peak_active_requests.get(backend_model, 0), current)
        total_requests_processed[backend_model] = total_requests_processed.get(backend_model, 0) + 1
    elif delta < 0:
        _notify_slot_waiters(backend_model)


async def mark_request_queued(model_name: str | None) -> str | None:
    """Admit a chat request into the shared queue.

    Increments the per-backend ``queued_requests`` count for the model's backend
    so that a concurrent request for a *different* model waits (rather than
    swapping this model away) during the load/queue window. Returns the backend
    model id that was marked, or ``None`` when the model could not be resolved.

    Must be paired with :func:`release_request_queued` (typically in the same
    ``finally`` that releases ``active_requests``) when the request completes.
    """
    if not model_name or _is_online_model(model_name):
        return None
    try:
        _tgt = await resolve_router_model(model_name, reload=False)
        backend = _tgt.get("backend_model")
    except Exception:
        return None
    if backend:
        async with active_requests_lock:
            queued_requests[backend] = queued_requests.get(backend, 0) + 1
    return backend


async def release_request_queued(backend: str | None) -> None:
    """Release a request previously admitted via :func:`mark_request_queued`."""
    if backend:
        _release_queued_sync(backend)
        await _notify_active_lock_safe()


async def activate_queued_request(queued_backend: str | None, backend_model: str) -> None:
    """Atomically transfer a queued admission to the in-flight reference."""
    async with active_requests_lock:
        if queued_backend:
            queued_requests[queued_backend] = max(0, queued_requests.get(queued_backend, 0) - 1)
        _track_active(backend_model, 1)
        active_requests_lock.notify_all()


async def acquire_slot(
    model_name: str,
    body: dict,
    default_timeout: float = 120.0,
    *,
    priority: int = PRIORITY_NORMAL,
    queued_backend: str | None = None,
    is_prompt_keeper: bool = False,
) -> tuple[str | None, float | None]:
    """Resolve model, acquire a slot atomically, and release the queued count.

    Returns ``(backend_model, load_start_ns)`` on success or ``(None, None)``
    when no slot is available within the timeout window.
    """
    if not model_name:
        return None, None
    try:
        resolved = await ensure_model(model_name)
        backend_model = resolved["backend_model"]
    except HTTPException:
        raise
    timeout = body.get("queue_timeout", default_timeout)
    reservation: dict[str, Any] = {"activated": False, "backend_model": backend_model}
    slot_ok = await wait_for_slot(
        backend_model,
        timeout=timeout,
        model_name=model_name,
        priority=priority,
        queued_backend=queued_backend or backend_model,
        reservation=reservation,
        is_prompt_keeper=is_prompt_keeper,
    )
    if not slot_ok:
        return None, None
    if not reservation.get("activated"):
        await activate_queued_request(queued_backend or backend_model, backend_model)
    else:
        backend_model = reservation.get("backend_model") or backend_model
    return backend_model, None


# Thread-safe detailed request tracking (for user query/summary)

active_request_details = {}
completed_requests = []
active_request_details_lock = threading.Lock()

# Persistent request storage for resubmit (bounded, oldest evicted first)
#
# This store exists so a stuck or failed request can be replayed, and replaying
# needs exactly three things: the prompt, the model, and the endpoint type. It
# does NOT need the response, the timings, or the generated images - and an
# image request's base64 payload is around a megabyte, so keeping a full copy of
# every completed request for the life of the process is a memory leak with a
# very large constant. Measured on the live stack: two completed image requests
# had put 753 KB of base64 here. Store the replay fields and bound the store.
resubmittable_requests = {}
resubmittable_requests_lock = threading.Lock()
_RESUBMIT_FIELDS = ("request_id", "type", "model", "prompt", "started_at")
_RESUBMIT_MAX = 200

# Disk-persisted request history so completed requests survive proxy restarts.
# The in-memory buffer is the working copy; it is synced to disk on every
# completion so that a restart (OOM, docker restart, etc.) does not erase the
# audit trail the user needs to debug issues like empty responses.
_COMPLETED_REQUESTS_PATH = os.path.join(os.getenv("DATA_DIR", "data"), "completed_requests.json")
_COMPLETED_REQUESTS_MAX = 200


def _replay_record(req: dict) -> dict:
    """The part of a completed request that resubmit can actually use.

    Keeping only these fields is the point: the response body and the image
    blobs are megabytes and are never read back by the resubmit path.
    """
    out = {k: req[k] for k in _RESUBMIT_FIELDS if k in req}
    if isinstance(out.get("prompt"), str):
        out["prompt"] = sanitize_prompt(out["prompt"])
    return out


def _remember_for_resubmit(request_id: str, req: dict) -> None:
    """Record the replay fields for `request_id`, evicting the oldest when full.

    A plain dict preserves insertion order, so the first key is the oldest entry.
    """
    with resubmittable_requests_lock:
        # Re-insert so a re-sent request moves to the end rather than keeping
        # its original position and being evicted while still being relevant.
        resubmittable_requests.pop(request_id, None)
        resubmittable_requests[request_id] = _replay_record(req)
        while len(resubmittable_requests) > _RESUBMIT_MAX:
            resubmittable_requests.pop(next(iter(resubmittable_requests)))


def _for_persistence(req: dict) -> dict:
    """A completed request as it should survive a proxy restart.

    `images` holds base64 payloads at roughly a megabyte each, and this file is
    rewritten in full on every completed request, so keeping them here turns
    each completion into a multi-megabyte write and leaves a multi-megabyte
    file behind. The Request Monitor draws its previews from the in-memory
    buffer, which keeps them for the life of the process; what has to outlive a
    restart is the audit trail - what was asked, on which model, for how long,
    how many tokens, and whether it failed. The count is kept so the record
    still says an image was produced.
    """
    out = dict(req)
    if isinstance(out.get("prompt"), str):
        out["prompt"] = sanitize_prompt(out["prompt"])
    images = out.get("images")
    if not images:
        return out
    out = {k: v for k, v in out.items() if k != "images"}
    out["image_count"] = len(images)
    return out


def _save_completed_requests() -> None:
    """Persist completed_requests to disk (best-effort, never raises)."""
    try:
        with active_request_details_lock:
            snapshot = [_for_persistence(r) for r in completed_requests]
        os.makedirs(os.path.dirname(_COMPLETED_REQUESTS_PATH), exist_ok=True)
        with open(_COMPLETED_REQUESTS_PATH, "w") as f:
            json.dump(snapshot, f, indent=1, default=str)
    except Exception as e:
        logger.debug(f"Failed to persist completed requests: {e}")


def _load_completed_requests() -> None:
    """Load completed_requests from disk on startup (best-effort).

    Restored records go through `_for_persistence` for the same reason written
    ones do: a file written before that existed still holds its base64 blobs,
    and restoring those verbatim would pin megabytes of proxy RAM for the life
    of the process to serve image previews for requests that already finished.
    The only thing lost is a thumbnail on a record nobody is looking at any more,
    and `image_count` survives so the omission is visible rather than silent.
    """
    global completed_requests
    try:
        if os.path.exists(_COMPLETED_REQUESTS_PATH):
            with open(_COMPLETED_REQUESTS_PATH) as f:
                data = json.load(f)
            if isinstance(data, list):
                rows = [r for r in data if isinstance(r, dict)][-_COMPLETED_REQUESTS_MAX:]
                completed_requests = [_for_persistence(r) for r in rows]
                stripped = sum(1 for r in rows if r.get("images"))
                if stripped:
                    logger.info(
                        f"Restored {len(completed_requests)} completed requests from disk, "
                        f"dropping image data from {stripped} of them (the file predates "
                        f"that being stripped on write)."
                    )
                else:
                    logger.info(f"Restored {len(completed_requests)} completed requests from disk.")
    except Exception as e:
        logger.warning(f"Failed to load completed requests from disk: {e}")


# ---------------------------------------------------------------------------
# Structured Model Error Logger
# ---------------------------------------------------------------------------
_ERROR_TYPE_MAP = {
    "exceed_context_size_error": "context_overflow",
    "context_size": "context_overflow",
    "context size": "context_overflow",
    "out of memory": "oom",
    "cuda out of memory": "oom",
    "slot unavailable": "slot_unavailable",
    "no slot available": "slot_unavailable",
    "model not found": "model_not_found",
    "bad request": "bad_request",
    "upstream request failed": "upstream_error",
    "connection refused": "connection_error",
    "connection error": "connection_error",
}


def _classify_error(message: str, upstream_type: str | None = None) -> str:
    """Classify an error string into a canonical error type label."""
    if upstream_type and upstream_type in _ERROR_TYPE_MAP:
        return _ERROR_TYPE_MAP[upstream_type]
    lower = (message or "").lower()
    for fragment, label in _ERROR_TYPE_MAP.items():
        if fragment in lower:
            return label
    return "inference_error"


def log_model_error(
    model: str,
    message: str,
    http_status: int | None = None,
    upstream_type: str | None = None,
    extra: dict | None = None,
) -> None:
    """Write a structured error record to the model error log.

    Records are written to both an in-memory ring buffer (for fast API reads)
    and a persistent JSONL file so they survive proxy restarts.
    """
    error_type = _classify_error(message, upstream_type)
    record = {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "epoch_time": time.time(),
        "model": model or "unknown",
        "error_type": error_type,
        "http_status": http_status,
        "message": (message or "")[:500],  # cap length
        **(extra or {}),
    }
    with _model_errors_lock:
        _model_errors_buffer.append(record)
        try:
            os.makedirs(os.path.dirname(MODEL_ERRORS_FILE), exist_ok=True)
            with open(MODEL_ERRORS_FILE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception as write_err:
            logger.debug(f"Failed to write model error log: {write_err}")


async def log_request_model_error(
    request: Request,
    model: str,
    message: str,
    http_status: int | None = None,
    upstream_type: str | None = None,
    extra: dict | None = None,
) -> None:
    """Write a model error record, unless the request is a prompt-keeper request.

    Prompt-keeper replays are not real user failures; they are silently dropped
    so they never appear in the Requests page count or model_errors.jsonl.
    """
    if is_prompt_keeper_request(request):
        return
    log_model_error(
        model=model,
        message=message,
        http_status=http_status,
        upstream_type=upstream_type,
        extra=extra,
    )


def sanitize_prompt(text: str) -> str:
    if not text:
        return ""
    # Redact common patterns for passwords, tokens, API keys
    # 1. API Keys (e.g. sk-..., gpt-..., AIzaSy...)
    text = re.sub(r"(sk-[a-zA-Z0-9]{20,})", "[REDACTED_API_KEY]", text)
    text = re.sub(r"(AIzaSy[a-zA-Z0-9_-]{33})", "[REDACTED_API_KEY]", text)
    # 2. Key-value pairs for passwords/tokens/secrets in JSON or text
    text = re.sub(
        r'(?i)\b(pass|password|passwd|secret|key|token|auth|credentials)\s*[:=]\s*["\']([^"\']{4,})["\']',
        r'\1 = "[REDACTED]"',
        text,
    )
    # 3. Inline media data URLs: never keep base64 image/video payloads in history.
    text = re.sub(
        r"data:[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+",
        "[image omitted]",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _prompt_content_text(content):
    """Plain, image-free text for request history from OpenAI message content.

    Multimodal content is a list of parts (text plus image_url data URLs); the
    base64 image bytes must never reach the monitor, resubmit cache or disk.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = str(part.get("type") or "").lower()
                if ptype in ("text", "input_text") and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif ptype in ("image_url", "input_image", "image") or "image_url" in part:
                    parts.append("[image]")
                elif isinstance(part.get("text"), str):
                    parts.append(part["text"])
                else:
                    parts.append("[attachment]")
            else:
                parts.append("[attachment]")
        return " ".join(p for p in parts if p)
    if isinstance(content, dict):
        ptype = str(content.get("type") or "").lower()
        if ptype in ("image_url", "input_image", "image") or "image_url" in content:
            return "[image]"
        if isinstance(content.get("text"), str):
            return content["text"]
        return "[attachment]"
    return str(content or "")


def register_active_request(
    request_id,
    model,
    req_type,
    payload,
    request_source="unknown",
    client_ip="unknown",
    prompt_keeper=False,
):
    prompt_str = ""
    if "messages" in payload:
        msgs = payload["messages"]
        formatted_msgs = []
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content", "")
            formatted_msgs.append(f"{role.upper()}: {_prompt_content_text(content)}")
        prompt_str = "\n".join(formatted_msgs)
    elif "prompt" in payload:
        prompt_str = str(payload["prompt"])

    prompt_str = sanitize_prompt(prompt_str)

    entry = {
        "request_id": request_id,
        "model": model,
        "type": req_type,
        "started_at": time.time(),
        "prompt": prompt_str,
        "thinking": "",
        "response": "",
        "request_source": request_source,
        "client_ip": client_ip,
        "client_host": resolve_client_host(client_ip),
    }
    if prompt_keeper:
        entry["prompt_keeper"] = True

    with active_request_details_lock:
        active_request_details[request_id] = entry


def update_active_request_progress(request_id, response_chunk=None, thinking_chunk=None):
    with active_request_details_lock:
        if request_id in active_request_details:
            req = active_request_details[request_id]
            if thinking_chunk:
                req["thinking"] += thinking_chunk
            if response_chunk:
                req["response"] += response_chunk
            # Calculate TTFT (Time to First Token) on first content/thinking chunk
            if (thinking_chunk or response_chunk) and "ttft_seconds" not in req:
                req["ttft_seconds"] = round(time.time() - req["started_at"], 3)


def record_active_request_error(request_id, error):
    """Attach a failure reason to a still-active request without completing it.

    Used on paths where the request is completed later in a finally block (or
    by an early return) so the completed entry carries the reason it produced
    no output. Safe to call when the entry is already gone.
    """
    if not error or not request_id:
        return
    with active_request_details_lock:
        req = active_request_details.get(request_id)
        if req is not None:
            req["error"] = str(error)[:500]


def complete_active_request(
    request_id,
    final_response=None,
    final_thinking=None,
    prompt_tokens=0,
    completion_tokens=0,
    error=None,
):
    req = None
    with active_request_details_lock:
        if request_id in active_request_details:
            req = active_request_details.pop(request_id)
            if isinstance(req.get("prompt"), str):
                req["prompt"] = sanitize_prompt(req["prompt"])
            if final_response:
                req["response"] = final_response
            if final_thinking:
                req["thinking"] = final_thinking
            if error:
                # Persist WHY this request produced no/short output so the
                # dashboard Request Monitor can surface the reason.
                req["error"] = str(error)[:500]

            # Extract thinking block if embedded in response
            if not req.get("thinking") and req.get("response"):
                match = re.search(r"<(think|thinking)>([\s\S]*?)</\1>", req["response"], flags=re.IGNORECASE)
                if match:
                    req["thinking"] = match.group(2).strip()
                    req["response"] = re.sub(
                        r"<(think|thinking)>[\s\S]*?</\1>\s*",
                        "",
                        req["response"],
                        flags=re.IGNORECASE,
                    ).strip()

            # calculate prompt and completion tokens if not provided
            if not completion_tokens and req["response"]:
                completion_tokens = max(1, int(len(req["response"]) / 4))
                if req["thinking"]:
                    completion_tokens += max(1, int(len(req["thinking"]) / 4))
            if not prompt_tokens and req.get("prompt"):
                prompt_tokens = max(1, int(len(req["prompt"]) / 4))

            req["completed_at"] = time.time()
            req["duration_seconds"] = round(req["completed_at"] - req["started_at"], 2)

            # calculate tps
            if req["duration_seconds"] > 0:
                req["tps"] = round(completion_tokens / req["duration_seconds"], 2)
            else:
                req["tps"] = 0.0

            # set ttft for non-streaming if not set
            if "ttft_seconds" not in req:
                req["ttft_seconds"] = req["duration_seconds"]

            req["completion_tokens"] = completion_tokens
            req["prompt_tokens"] = prompt_tokens

            completed_requests.append(req)
            if len(completed_requests) > _COMPLETED_REQUESTS_MAX:
                completed_requests.pop(0)

    if req is not None:
        _remember_for_resubmit(request_id, req)
        # Persist to disk so the audit trail survives proxy restarts.
        _save_completed_requests()
    return req


# Model loading state tracking (for OOM recovery)
model_loading = {}
MODEL_LOADING_TIMEOUT = 120  # seconds

# Track crashed models to prevent deadlock during recovery
# When a model crashes, this is set so other models don't try to unload it
crashed_models = {}  # {backend_model: True}

# Model usage tracking (load/unload frequency, popularity)
model_usage_log = []
MODEL_USAGE_LOG_MAX = 1000
model_usage_lock = asyncio.Lock()

# Persisted loaded models state (for autoload on recovery)
_loaded_models_state_lock = asyncio.Lock()


def handle_background_task_result(task: asyncio.Task):
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"Background task '{task.get_name()}' failed: {e}", exc_info=True)


class RouterManagementUnsupported(RuntimeError):
    pass


def model_manifest_base():
    return os.path.join(OLLAMA_BASE, "manifests", MODEL_NAMESPACE)


def with_default_tag(model_name):
    if ":" not in model_name and not model_name.endswith("--latest"):
        return f"{model_name}:latest"
    return model_name


def public_model_name(model_name):
    resolved = with_default_tag(model_name)
    # Convert the router "--" separator to the public ":" form BEFORE stripping
    # a trailing ":latest", so a router id like "family--latest" surfaces as
    # "family" (not "family:latest"). This keeps the OpenAI /v1/models list
    # consistent with the Ollama /api/tags list, which never exposes ":latest".
    if "--" in resolved:
        family, tag = resolved.rsplit("--", 1)
        resolved = f"{family}:{tag}"
    if resolved.endswith(":latest"):
        resolved = resolved[:-7]
    return resolved


def model_manifest_paths(model_name):
    repo_tag = with_default_tag(model_name).replace(":", os.sep)
    return [
        os.path.join(model_manifest_base(), "library", repo_tag),
        os.path.join(model_manifest_base(), repo_tag),
    ]


def blob_path_for_digest(digest):
    return os.path.join(OLLAMA_BASE, "blobs", digest.replace(":", "-"))


def router_filename_for_model_name(model_name):
    public = public_model_name(model_name)
    if ":" not in public:
        public = with_default_tag(public)
    name, tag = public.rsplit(":", 1)
    flattened = f"{name}--{tag}".replace("/", "--")
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", flattened).strip("-.") or "model"
    return f"{sanitized}.gguf"


def router_model_id_for_name(model_name):
    # llama-server requires the exact filename (including .gguf) for lazy loading from --models-dir
    return router_filename_for_model_name(model_name)


def router_path_for_model_name(model_name, engine: str = ENGINE_MAIN):
    return os.path.join(router_dir_for_engine(engine), router_filename_for_model_name(model_name))


def normalize_digest(digest):
    return digest.split(":", 1)[1] if ":" in digest else digest


def modified_at_for_path(path):
    try:
        return datetime.fromtimestamp(os.path.getmtime(path)).astimezone().isoformat()
    except OSError:
        return utc_now()


def is_model_complete(manifest):
    """Verifies that all blobs in the manifest exist and are the correct size."""
    try:
        layers = manifest.get("layers", [])
        config = manifest.get("config", {})
        for layer in [*layers, config]:
            digest = layer.get("digest")
            if not digest:
                continue
            blob_path = blob_path_for_digest(digest)
            if not os.path.exists(blob_path):
                return False
            if os.path.getsize(blob_path) != layer.get("size", 0):
                return False
        return True
    except Exception:
        return False


def read_manifest(path):
    """Load a manifest file, returning None for partial or malformed files."""
    try:
        with open(path) as f:
            manifest = json.load(f)
        if isinstance(manifest, dict):
            return manifest
    except (OSError, json.JSONDecodeError):
        return None
    return None


def iter_local_manifests():
    manifest_base = model_manifest_base()
    if not os.path.exists(manifest_base):
        return
    for root, _dirs, files in os.walk(manifest_base):
        for file in files:
            if "sha256" in file:
                continue
            path = os.path.join(root, file)
            manifest = read_manifest(path)
            if manifest is None or not is_model_complete(manifest):
                continue
            yield manifest_base, path, manifest


def manifest_model_name(manifest_base, path):
    rel_path = os.path.relpath(path, manifest_base)
    parts = rel_path.split("/")
    if len(parts) < 2:
        return None
    tag = parts[-1]
    name = "/".join(parts[:-1])
    if name.startswith("library/"):
        name = name[8:]
    return public_model_name(f"{name}:{tag}")


def read_config_blob(manifest):
    config = manifest.get("config") or {}
    digest = config.get("digest")
    if not digest:
        return {}
    blob_path = blob_path_for_digest(digest)
    blob = read_manifest(blob_path)
    return blob or {}


def model_info_from_config(config_blob):
    if isinstance(config_blob.get("model_info"), dict):
        return config_blob["model_info"]

    model_info = {}
    for key, value in config_blob.items():
        if "." in key:
            model_info[key] = value
    return model_info


def context_length_from_config(config_blob):
    model_info = model_info_from_config(config_blob)
    if isinstance(model_info.get("general.context_length"), int):
        return model_info["general.context_length"]
    for key, value in model_info.items():
        if key.endswith(".context_length") and isinstance(value, int):
            return value
    if isinstance(config_blob.get("context_length"), int):
        return config_blob["context_length"]
    return None


def model_capabilities_from_manifest(manifest):
    config_blob = read_config_blob(manifest)
    capabilities = ["completion"]
    model_info = model_info_from_config(config_blob)
    if any(".vision." in key or key.endswith(".mm.tokens_per_image") for key in model_info):
        capabilities.append("vision")
    return capabilities


def model_details_from_manifest(manifest):
    config_blob = read_config_blob(manifest)
    details = {}

    for source_key, detail_key in (
        ("model_format", "format"),
        ("model_family", "family"),
        ("families", "families"),
        ("parameter_size", "parameter_size"),
        ("quantization_level", "quantization_level"),
        ("parent_model", "parent_model"),
    ):
        value = config_blob.get(source_key)
        if value not in (None, "", []):
            details[detail_key] = value

    if "format" not in details:
        media_types = [layer.get("mediaType", "") for layer in manifest.get("layers", [])]
        if any("gguf" in media_type for media_type in media_types):
            details["format"] = "gguf"

    return details


def manifest_layer(manifest, prefix):
    for layer in manifest.get("layers", []):
        if layer.get("mediaType", "").startswith(prefix):
            return layer
    return {}


def manifest_stats(manifest_path, manifest):
    model_layer = manifest_layer(manifest, "application/vnd.ollama.image.model")
    config_blob = read_config_blob(manifest)
    return {
        "size": model_layer.get("size", 0),
        "digest": normalize_digest(model_layer.get("digest", "")),
        "details": model_details_from_manifest(manifest),
        "modified_at": modified_at_for_path(manifest_path),
        "context_length": context_length_from_config(config_blob),
        "capabilities": model_capabilities_from_manifest(manifest),
        "model_info": model_info_from_config(config_blob),
        "template": config_blob.get("template", ""),
        "system": config_blob.get("system", ""),
        "license": config_blob.get("license", ""),
        "parameters": config_blob.get("parameters", ""),
    }


def manifest_path_for_model(model_name):
    for candidate in model_manifest_paths(model_name):
        if os.path.exists(candidate):
            return candidate
    return None


def load_local_manifest(model_name, require_complete=True):
    manifest_path = manifest_path_for_model(model_name)
    if not manifest_path:
        return None, None
    manifest = read_manifest(manifest_path)
    if manifest is None:
        return manifest_path, None
    if require_complete and not is_model_complete(manifest):
        return manifest_path, None
    return manifest_path, manifest


def router_model_candidates(model_name, manifest, engine: str = ENGINE_MAIN):
    candidates = []
    router_path = router_path_for_model_name(model_name, engine=engine)
    candidates.extend(
        [
            router_path,
            os.path.basename(router_path),
            os.path.splitext(os.path.basename(router_path))[0],
        ]
    )
    model_layer = manifest_layer(manifest, "application/vnd.ollama.image.model")
    digest = model_layer.get("digest", "")
    if digest:
        blob_path = blob_path_for_digest(digest)
        candidates.extend(
            [
                os.path.basename(blob_path),
                blob_path,
                digest,
                normalize_digest(digest),
            ]
        )
    candidates.extend(
        [
            public_model_name(model_name),
            with_default_tag(model_name),
        ]
    )
    return [candidate for i, candidate in enumerate(candidates) if candidate and candidate not in candidates[:i]]


def router_entry_status(entry):
    return ((entry.get("status") or {}).get("value") or "").lower()


def router_entry_values(entry):
    values = []
    model_id = entry.get("id")
    path = entry.get("path")
    if model_id:
        values.append(model_id)
        values.append(os.path.basename(model_id))
    if path:
        values.append(path)
        values.append(os.path.basename(path))
    return {value for value in values if value}


def router_entry_matches(entry, candidates):
    entry_values = router_entry_values(entry)
    return any(candidate in entry_values for candidate in candidates)


def model_name_lookup_variants(model_name):
    """All name forms used for router-entry lookups.

    Public names use ``family:tag`` while router ids use ``family--tag``
    (and may carry a ``:latest`` default). Return every plausible spelling
    so an unload/switch request matches regardless of which form the caller
    used.
    """
    variants = []

    def add(value):
        value = str(value).strip()
        if value and value not in variants:
            variants.append(value)

    add(model_name)
    add(with_default_tag(model_name))
    raw = str(model_name).strip()
    if ":" in raw:
        add(raw.replace(":", "--"))
    elif "--" in raw:
        add(raw.replace("--", ":"))
    return variants


OLLAMA_OPTION_MAP = {
    "num_predict": "n_predict",
    "stop": "stop",
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "typical_p": "typical_p",
    "repeat_last_n": "repeat_last_n",
    "repeat_penalty": "repeat_penalty",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "mirostat": "mirostat",
    "mirostat_tau": "mirostat_tau",
    "mirostat_eta": "mirostat_eta",
    "seed": "seed",
    "num_ctx": "n_ctx",
    "num_keep": "n_keep",
    "tfs_z": "tfs_z",
    "grammar": "grammar",
    "json_schema": "json_schema",
    "grammar_lazy": "grammar_lazy",
    "cache_prompt": "cache_prompt",
    "image_data": "image_data",
    "enable_thinking": "thinking",  # qwen3-style: enable_thinking=False disables reasoning phase
}

DIRECT_LLAMA_FIELDS = {
    "grammar",
    "json_schema",
    "grammar_lazy",
    "response_format",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "typical_p",
    "repeat_last_n",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "seed",
    "n_predict",
    "n_ctx",
    "n_keep",
    "tfs_z",
    "cache_prompt",
    "image_data",
    "stop",
    "logprobs",
    "top_logprobs",
    "thinking",
    "reasoning_format",
    "reasoning_budget",
    "enable_thinking",  # qwen3-style thinking control; mapped → thinking by OLLAMA_OPTION_MAP
}


def utc_now():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def now_ns():
    return time.perf_counter_ns()


def should_stream(body):
    return body.get("stream", True) is not False


def parse_keep_alive(keep_alive):
    if keep_alive in (None, ""):
        return None
    if isinstance(keep_alive, (int, float)):
        return float(keep_alive)
    text = str(keep_alive).strip().lower()
    if text == "0":
        return 0
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        return float(text)
    match = re.fullmatch(r"(-?\d+)(ms|s|m|h|d)", text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    return (
        value
        * {
            "ms": 0.001,
            "s": 1,
            "m": 60,
            "h": 3600,
            "d": 86400,
        }[unit]
    )


def expires_at_from_keep_alive(keep_alive):
    seconds = parse_keep_alive(keep_alive)
    if seconds is None:
        return "0001-01-01T00:00:00Z"
    if seconds <= 0:
        return utc_now()
    return datetime.fromtimestamp(time.time() + seconds).astimezone().isoformat()


def apply_format_parameter(payload, body):
    fmt = body.get("format")
    if fmt is None:
        return payload
    if isinstance(fmt, dict):
        payload.setdefault("json_schema", fmt)
        payload.setdefault("response_format", {"type": "json_object", "schema": fmt})
    elif fmt == "json":
        payload.setdefault("response_format", {"type": "json_object"})
    else:
        payload["format"] = fmt
    return payload


def apply_ollama_options(payload, options):
    if not isinstance(options, dict):
        return payload
    for key, value in options.items():
        mapped = OLLAMA_OPTION_MAP.get(key)
        if mapped:
            payload[mapped] = value
        else:
            payload[key] = value
    return payload


def apply_direct_llama_fields(payload, body):
    for key in DIRECT_LLAMA_FIELDS:
        if key in body:
            payload[key] = body[key]
    return payload


_IMAGE_MIME_BY_PREFIX = (("iVBOR", "image/png"), ("/9j/", "image/jpeg"), ("R0lGOD", "image/gif"), ("UklGR", "image/webp"))


def _image_data_url(image) -> str:
    """An Ollama `images` entry (bare base64, or already a data URL) as a data URL."""
    text = str(image)
    if text.startswith("data:"):
        return text
    mime = next((m for prefix, m in _IMAGE_MIME_BY_PREFIX if text.startswith(prefix)), "image/png")
    return f"data:{mime};base64,{text}"


def openai_messages(messages):
    """Ollama chat messages -> what llama-server's OpenAI chat endpoint reads.

    Ollama carries images as `message["images"]` (base64 strings); llama-server
    ignores that key and reads OpenAI content parts. Passed through as-is, a
    vision model got the text alone: Gemma 4 asked for "the image" and
    qwen2.5-vl answered every vision test by guessing. Messages without images
    are returned unchanged.
    """
    out = []
    for message in messages or []:
        images = message.get("images") if isinstance(message, dict) else None
        if not images:
            out.append(message)
            continue
        converted = {k: v for k, v in message.items() if k != "images"}
        content = message.get("content")
        parts = list(content) if isinstance(content, list) else ([{"type": "text", "text": content}] if content else [])
        parts += [{"type": "image_url", "image_url": {"url": _image_data_url(img)}} for img in images]
        converted["content"] = parts
        out.append(converted)
    return out


def build_chat_message(prompt, images=None):
    message = {"role": "user", "content": prompt}
    if images is not None:
        message["images"] = images
    return message


def should_generate_via_chat(body):
    return any(body.get(key) is not None for key in ("system", "think"))


def render_template_prompt(body):
    template = body.get("template")
    if not isinstance(template, str) or not template:
        return body.get("prompt", "")
    rendered = template
    rendered = rendered.replace("{{ .System }}", body.get("system", "") or "")
    rendered = rendered.replace("{{ .Prompt }}", body.get("prompt", "") or "")
    rendered = rendered.replace("{{ .Response }}", "")
    return rendered


def resolve_think_value(body):
    """Return the caller's explicit thinking preference, or None if unspecified.

    The OpenAI-style ``enable_thinking`` and the Ollama-style ``think`` are
    treated identically, and a value nested under ``options`` counts too.
    """
    for key in ("think", "enable_thinking"):
        if body.get(key) is not None:
            return body[key]
    options = body.get("options")
    if isinstance(options, dict):
        for key in ("think", "enable_thinking"):
            if options.get(key) is not None:
                return options[key]
    return None


def apply_voice_thinking_default(body, request_state):
    """Voice-assistant requests default to thinking OFF unless the caller asked
    otherwise.

    A reasoning model that is allowed to think spends tokens on a thinking phase
    before it produces content. Voice replies run with a small ``num_predict``
    budget (~80-120), so the whole budget can be consumed by the thinking phase
    and the answer comes back empty. The ``--direct`` benchmark in
    ``.tmp/benchmarks_assisant.md`` proved that disabling thinking at
    chat-template render time fixes this. An explicit caller value always wins.
    """
    if getattr(request_state, "request_source", None) != "voice/assistant":
        return
    if resolve_think_value(body) is None:
        body["think"] = False


def resolve_reasoning_effort(body):
    """Return the caller's explicit ``reasoning_effort``, or None if unspecified.

    Some chat templates do not read ``enable_thinking`` at all: they read
    ``chat_template_kwargs.reasoning_effort`` and default it to a high value
    when omitted, so ``enable_thinking: false`` alone leaves them reasoning.
    Models whose templates leak reasoning when thinking is disabled can set the
    harness-only ``thinking-off-effort`` profile key so think=False keeps the
    channel open at a reduced effort instead. The value is accepted top-level,
    under ``options`` (the Ollama shape) or already inside
    ``chat_template_kwargs`` (the literal llama.cpp shape). Strings
    (``"none"``/``"low"``/...) and numbers both pass through.
    """
    if body.get("reasoning_effort") is not None:
        return body["reasoning_effort"]
    if body.get("reasoning-effort") is not None:
        return body["reasoning-effort"]
    options = body.get("options")
    if isinstance(options, dict):
        for key in ("reasoning_effort", "reasoning-effort"):
            if options.get(key) is not None:
                return options[key]
    ct_kwargs = body.get("chat_template_kwargs")
    if isinstance(ct_kwargs, dict):
        for key in ("reasoning_effort", "reasoning-effort"):
            if ct_kwargs.get(key) is not None:
                return ct_kwargs[key]
    return None


_UNSUPPORTED_EFFORT_WARNED: set[tuple[str, str]] = set()


def _warn_unsupported_effort(model, effort, levels):
    """Warn once per model/effort pair, not once per request."""
    key = (str(model or ""), str(effort))
    if key in _UNSUPPORTED_EFFORT_WARNED:
        return
    _UNSUPPORTED_EFFORT_WARNED.add(key)
    logger.warning(
        "Unsupported reasoning effort %r for model %s (supported: %s); ignoring it",
        effort,
        model or "<unknown>",
        ", ".join(levels),
    )


def _effort_for_levels(effort, levels, model=None, *, active_levels=None, off_effort=None):
    """Coerce an effort to one of ``levels``, or None when unsupported.

    Numeric values (including numeric strings) choose an index across
    ``active_levels`` (or ``levels`` when omitted) by
    ``min(int(effort * len(bucket)), len(bucket) - 1)``, clamped from below.
    A named level in ``levels`` passes through unchanged; an off-effort alias
    (``"none"``, ``"off"``, ``"disabled"``) maps to ``off_effort`` when the
    model declares one. Anything else is dropped so a template that only knows
    named levels is never handed a bad value.
    """
    if isinstance(effort, str):
        if effort in levels:
            return effort
        if off_effort is not None and effort.strip().lower() in _OFF_EFFORT_NAMES:
            return off_effort
    try:
        numeric = float(effort)
    except (TypeError, ValueError, OverflowError):
        numeric = None
    if numeric is None or not math.isfinite(numeric):
        _warn_unsupported_effort(model, effort, levels)
        return None
    bucket = active_levels if active_levels else levels
    index = min(int(numeric * len(bucket)), len(bucket) - 1)
    return bucket[max(0, index)]


def _sync_top_level_reasoning_effort(target, effort, levels):
    """Keep any caller-supplied top-level ``reasoning_effort`` aligned with ``levels``."""
    if not levels:
        return
    for key in ("reasoning_effort", "reasoning-effort"):
        if key in target:
            if effort is None:
                target.pop(key, None)
            else:
                target[key] = effort


def effective_reasoning_effort(body, model=None, *, fallback_model=None):
    """Resolve the effort to send upstream: caller first, then the model profile.

    A caller-supplied effort always wins. With none supplied, a model whose
    profile sets the harness-only ``reasoning-effort`` key gets that default
    (a string like "medium" or a number). Returning None means "no default",
    which preserves every existing path, including models whose profiles use
    ``thinking-off-effort`` to keep a reasoning channel active on think=False.

    A profile declaring ``reasoning-effort-levels`` (or a GGUF chat template
    declaring named effort levels) maps numeric efforts onto those named
    levels. An unsupported string is dropped in favour of the profile default,
    if any.
    """
    explicit = resolve_reasoning_effort(body)
    model_name = model if model is not None else body.get("model")
    policy = _model_effort_policy(model_name, fallback_model=fallback_model)
    levels = policy["levels"]
    active_levels = policy["active_levels"]
    off_effort = policy["off_effort"]
    default = profile_reasoning_effort(model_name)
    if default is None and fallback_model and fallback_model != model_name:
        default = profile_reasoning_effort(fallback_model)
    if levels:
        if explicit is not None:
            mapped = _effort_for_levels(
                explicit,
                levels,
                model_name,
                active_levels=active_levels,
                off_effort=off_effort,
            )
            if mapped is not None:
                return mapped
            # Unsupported caller value: log (above) and use the profile default.
        if default is not None:
            return _effort_for_levels(
                default,
                levels,
                model_name,
                active_levels=active_levels,
                off_effort=off_effort,
            )
        return None
    return explicit if explicit is not None else default


def _merge_thinking_fields(target, think_val, reasoning_effort=None, model=None, *, fallback_model=None):
    """Merge the upstream thinking controls into ``target``.

    With thinking disabled we set the ``thinking`` field and
    ``chat_template_kwargs.enable_thinking``; models that also declare an
    explicit off-effort (such as ``"off"``) or forbid ``enable_thinking=false``
    paired with an active effort receive their off-effort (or have
    ``reasoning_effort`` omitted) so strict Jinja templates never raise a
    conflicting-settings 500. A caller-supplied ``reasoning_effort`` is
    forwarded as-is otherwise, mapped through ``reasoning-effort-levels`` (or
    named levels auto-detected from the model's GGUF chat template) when
    present.

    ``thinking-off-effort`` is the exception: a model whose chat template leaks
    reasoning into ``content`` when thinking is disabled can set that
    harness-only profile key. On think=False requests we keep thinking enabled
    and send this value as ``chat_template_kwargs.reasoning_effort`` instead.
    An explicit caller effort still wins, and ``reasoning-effort-levels``
    mapping applies.
    """
    model_name = model if model is not None else target.get("model")
    policy = _model_effort_policy(model_name, fallback_model=fallback_model)
    levels = policy["levels"]
    active_levels = policy["active_levels"]
    off_effort = policy["off_effort"]
    forbids_effort_when_thinking_off = policy["forbids_effort_when_thinking_off"]

    if levels:
        # An effort can also arrive already nested in options'
        # chat_template_kwargs: clean it too, so a value the template cannot
        # parse never reaches llama-server.
        ct_kwargs = target.get("chat_template_kwargs")
        if isinstance(ct_kwargs, dict) and "reasoning_effort" in ct_kwargs:
            mapped = _effort_for_levels(
                ct_kwargs["reasoning_effort"],
                levels,
                model_name,
                active_levels=active_levels,
                off_effort=off_effort,
            )
            if mapped is None:
                ct_kwargs.pop("reasoning_effort", None)
            else:
                ct_kwargs["reasoning_effort"] = mapped
        if reasoning_effort is not None:
            mapped = _effort_for_levels(
                reasoning_effort,
                levels,
                model_name,
                active_levels=active_levels,
                off_effort=off_effort,
            )
            reasoning_effort = mapped  # None means "omit" on every path below

    if think_val is False:
        thinking_off_effort = profile_thinking_off_effort(model_name)
        if thinking_off_effort is None and fallback_model and fallback_model != model_name:
            thinking_off_effort = profile_thinking_off_effort(fallback_model)
        if thinking_off_effort is not None:
            # Keep the reasoning channel open but trim it: the template cannot
            # have thinking disabled cleanly. An explicit caller/profile effort
            # already resolved above wins over the profile fallback.
            target["thinking"] = True
            effort = reasoning_effort if reasoning_effort is not None else thinking_off_effort
            if levels and effort is not None:
                effort = _effort_for_levels(
                    effort,
                    levels,
                    model_name,
                    active_levels=active_levels,
                    off_effort=off_effort,
                )
            if effort is not None:
                ct_kwargs = target.get("chat_template_kwargs")
                if not isinstance(ct_kwargs, dict):
                    ct_kwargs = {}
                ct_kwargs["reasoning_effort"] = effort
                target["chat_template_kwargs"] = ct_kwargs
            _sync_top_level_reasoning_effort(target, effort, levels)
            return target

        target["thinking"] = False
        ct_kwargs = target.get("chat_template_kwargs")
        if not isinstance(ct_kwargs, dict):
            ct_kwargs = {}
        ct_kwargs["enable_thinking"] = False
        if forbids_effort_when_thinking_off or off_effort is not None:
            # Templates that declare an explicit off effort (such as Qwen4's
            # "off") or forbid enable_thinking=false with an active effort must
            # receive that off effort (or omit reasoning_effort), never a
            # conflicting active level like "high" or an unsupported "none".
            if off_effort is not None:
                ct_kwargs["reasoning_effort"] = off_effort
                _sync_top_level_reasoning_effort(target, off_effort, levels)
            else:
                ct_kwargs.pop("reasoning_effort", None)
                _sync_top_level_reasoning_effort(target, None, levels)
        elif reasoning_effort is not None:
            ct_kwargs["reasoning_effort"] = reasoning_effort
            _sync_top_level_reasoning_effort(target, reasoning_effort, levels)
        target["chat_template_kwargs"] = ct_kwargs
    else:
        # Keep thinking enabled downstream so reasoning models do not crash.
        target["thinking"] = True
        ct_kwargs = target.get("chat_template_kwargs")
        if (
            think_val is True
            and isinstance(ct_kwargs, dict)
            and ct_kwargs.get("enable_thinking") is True
            and isinstance(reasoning_effort, str)
            and reasoning_effort.lower() in _OFF_EFFORT_NAMES
        ):
            ct_kwargs.pop("reasoning_effort", None)
            reasoning_effort = None
        if reasoning_effort is not None:
            if not isinstance(ct_kwargs, dict):
                ct_kwargs = {}
            ct_kwargs["reasoning_effort"] = reasoning_effort
            target["chat_template_kwargs"] = ct_kwargs
        _sync_top_level_reasoning_effort(target, reasoning_effort, levels)
    return target


def apply_thinking_to_body(body, request_source=None):
    """Normalize think/enable_thinking into the fields llama-server understands,
    in place.

    The raw-passthrough OpenAI endpoint does not go through
    apply_thinking_override, so it needs this to honour ``think=False`` upstream
    and sanitize unsupported ``reasoning_effort`` values. Returns the body
    unchanged when the caller expressed no preference and no profile default
    applies.
    """
    think_val = resolve_think_value(body)
    explicit_effort = resolve_reasoning_effort(body)
    reasoning_effort = effective_reasoning_effort(body)
    if think_val is None and request_source == "voice/assistant":
        think_val = False
    if think_val is None and reasoning_effort is None and explicit_effort is None:
        return body
    return _merge_thinking_fields(body, think_val, reasoning_effort, model=body.get("model"))


def apply_thinking_override(payload, body, request_source=None):
    # Honour the caller's explicit thinking preference instead of blindly
    # forcing thinking on (which left reasoning models burning their whole
    # budget on the thinking phase and returning empty content).
    think_val = resolve_think_value(body)
    model_name = body.get("model") or payload.get("model")
    fallback_model = (
        payload.get("model")
        if body.get("model") and payload.get("model") and payload.get("model") != body.get("model")
        else None
    )
    reasoning_effort = effective_reasoning_effort(
        body, model=model_name, fallback_model=fallback_model
    )
    if think_val is None and request_source == "voice/assistant":
        think_val = False

    _merge_thinking_fields(
        payload,
        think_val,
        reasoning_effort,
        model=model_name,
        fallback_model=fallback_model,
    )

    # Forward an explicit reasoning-budget cap when the caller supplied one.
    # llama.cpp's --reasoning-budget N (-1 unrestricted, 0 immediate end)
    # bounds the thinking phase so it cannot consume the whole generation
    # budget and leave the content empty.
    budget = body.get("reasoning_budget")
    if budget is None and isinstance(body.get("options"), dict):
        budget = body["options"].get("reasoning_budget")
    if budget is not None:
        with suppress(TypeError, ValueError):
            payload["reasoning_budget"] = int(budget)

    # With thinking genuinely disabled there is no thinking phase to reserve
    # headroom for, so leave n_predict untouched. A profile using
    # ``thinking-off-effort`` keeps thinking on at a reduced effort, so the
    # pad still applies to it.
    if payload.get("thinking") is False:
        return payload

    # Reasoning models ALWAYS consume tokens on a thinking phase before producing
    # content (thinking stays enabled upstream so the model does not crash), so
    # a bounded request needs headroom for the thinking phase, otherwise the
    # n_predict budget is consumed by thinking and the response comes back
    # empty. The pad is NOT a hardcoded number: it is the caller-supplied
    # reasoning_budget when present, else the model's own profile budget (the
    # cap its engine enforces from that model's preset section), else the
    # UI-owned server budget (LLAMA_REASONING_BUDGET, which is the [*] default
    # every generated models.ini carries). A model whose profile raises the cap
    # above the server default must not be padded with the smaller default: its
    # thinking alone can consume a request that looked safely bounded.
    #
    # Keep the existing rule shape: pad only a small, bounded request, by the
    # whole cap. ``n_predict + pad`` leaves at least the caller's original
    # n_predict for the answer even when thinking uses the entire cap, so
    # padding never shrinks the answer budget. A caller that already asked for
    # n_predict >= the cap has budgeted a full thinking phase within that
    # number and is not padded twice (pinned by test_proxy_unit.py).
    pad = None
    if budget is not None:
        with suppress(TypeError, ValueError):
            pad = int(budget)
    if pad is None:
        profile_budget = profile_reasoning_budget(model_name)
        if profile_budget is not None:
            with suppress(TypeError, ValueError):
                pad = int(profile_budget)
    if pad is None:
        with suppress(TypeError, ValueError):
            env_budget = os.getenv("LLAMA_REASONING_BUDGET", "").strip()
            pad = int(env_budget) if env_budget else None
    if pad and pad > 0:
        original_n_predict = payload.get("n_predict")
        if original_n_predict is not None and 0 < original_n_predict < pad:
            payload["n_predict"] = original_n_predict + pad


def build_generate_chat_payload(body, backend_model):
    prompt = body.get("prompt", "")
    payload = {
        "model": backend_model,
        "messages": openai_messages([build_chat_message(prompt, body.get("images"))]),
        "stream": should_stream(body),
    }
    if body.get("system"):
        payload["messages"].insert(0, {"role": "system", "content": body["system"]})
    apply_ollama_options(payload, body.get("options"))
    apply_direct_llama_fields(payload, body)
    apply_format_parameter(payload, body)
    if body.get("think") is not None:
        payload["thinking"] = body["think"]
    if body.get("enable_thinking") is not None:
        payload["thinking"] = body["enable_thinking"]
    apply_thinking_override(payload, body)
    return use_own_lane(payload, backend_model)


def build_chat_payload(body, backend_model):
    payload = {
        "model": backend_model,
        "messages": openai_messages(body.get("messages", [])),
        "stream": should_stream(body),
    }
    if body.get("tools") is not None:
        payload["tools"] = body["tools"]
    if body.get("tool_choice") is not None:
        payload["tool_choice"] = body["tool_choice"]
    apply_ollama_options(payload, body.get("options"))
    apply_direct_llama_fields(payload, body)
    apply_format_parameter(payload, body)
    if body.get("think") is not None:
        payload["thinking"] = body["think"]
    if body.get("enable_thinking") is not None:
        payload["thinking"] = body["enable_thinking"]
    apply_thinking_override(payload, body)
    return use_own_lane(payload, backend_model)


def build_generate_payload(body, backend_model):
    payload = {
        "model": backend_model,
        "prompt": render_template_prompt(body),
        "stream": should_stream(body),
    }
    if body.get("images") is not None:
        payload["image_data"] = body["images"]
    if body.get("stop") is not None:
        payload["stop"] = body["stop"]
    if body.get("raw"):
        payload["raw"] = True
    apply_ollama_options(payload, body.get("options"))
    apply_direct_llama_fields(payload, body)
    apply_format_parameter(payload, body)
    if "num_predict" in body:
        payload["n_predict"] = body["num_predict"]
    if body.get("suffix") is not None:
        payload["input_suffix"] = body["suffix"]
    if isinstance(body.get("context"), list) and body["context"]:
        payload["prompt"] = [*list(body["context"]), payload["prompt"]]
    apply_thinking_override(payload, body)
    return use_own_lane(payload, backend_model)


async def fetch_router_models(reload=False, engine: str = ENGINE_MAIN):
    # Handle case where client_httpx is not yet initialized (e.g., during tests)
    if client_httpx is None:
        logger.debug("client_httpx not yet initialized; returning empty router models list")
        return []

    if not engine_is_configured(engine):
        return []
    params = {"reload": "1"} if (reload and engine_protocol(engine) == "llamacpp") else None
    url = router_models_url_for_engine(engine)
    headers = engine_headers(engine)
    try:
        resp = await client_httpx.get(url, params=params, headers=headers or None)
        resp.raise_for_status()
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.HTTPStatusError, httpx.HTTPError) as exc:
        logger.warning(
            f"Connection/request to {engine} llama-server failed: {exc}. Waiting for server to become responsive..."
        )
        if await _wait_for_engine(engine):
            resp = await client_httpx.get(url, params=params, headers=headers or None)
            resp.raise_for_status()
        else:
            if engine != ENGINE_MAIN:
                raise HTTPException(
                    status_code=503,
                    detail=f"{engine_label(engine)} is unavailable; cannot query its router models ({exc}).",
                ) from exc
            raise
    data = resp.json()
    return _normalize_router_models_payload(engine, data)


async def _fetch_router_models_best_effort(
    engine: str = ENGINE_PRISM, reload: bool = False, timeout: float = 2.0
) -> list:
    """Listing helper: an unavailable engine contributes no entries, never a long wait.

    ``fetch_router_models`` deliberately waits for its own llama-server before it
    reports a Prism outage. That is right for a request aimed at a Prism model,
    but a general listing (``/api/ps``, ``/admin/models``, VRAM eviction) must not
    sit behind a stopped container. The main engine still calls it with its
    original two-argument shape so existing instrumentation and tests see the
    same call.
    """
    if engine == ENGINE_MAIN:
        return await fetch_router_models(reload=reload)
    if client_httpx is None or not engine_is_configured(engine):
        return []
    try:
        # ONE bounded request. Never call fetch_router_models here: it waits up
        # to 300 s for the engine, and a stopped fork must not delay listings.
        headers = engine_headers(engine)
        resp = await client_httpx.get(
            router_models_url_for_engine(engine),
            params={"reload": "1"} if (reload and engine_protocol(engine) == "llamacpp") else None,
            headers=headers or None,
            timeout=httpx.Timeout(timeout, connect=0.5),
        )
        if getattr(resp, "status_code", 200) >= 400:
            return []
        return _normalize_router_models_payload(engine, resp.json())
    except Exception as exc:
        logger.debug(f"Router listing unavailable for the {engine} engine: {exc}")
        return []


async def resolve_router_model(model_name, reload=True):
    # A profile's engine decides which router may serve the model. Prism models
    # are never resolved through (or silently routed to) the main engine.
    engine = engine_for_model(model_name)
    try:
        if engine == ENGINE_MAIN:
            router_models = await fetch_router_models(reload=reload)
        else:
            router_models = await fetch_router_models(reload=reload, engine=engine)
    except HTTPException:
        raise
    except Exception as optional_exc:
        if engine != ENGINE_MAIN:
            raise HTTPException(
                status_code=503,
                detail=f"{engine_label(engine)} is unavailable for model {model_name}: {optional_exc}",
            ) from optional_exc
        raise
    if engine != ENGINE_MAIN and not router_models:
        raise HTTPException(
            status_code=503,
            detail=f"{engine_label(engine)} has no router entries for model {model_name}; {engine} is unavailable.",
        )

    raw_name = model_name.strip()
    colon_to_dash = raw_name.replace(":", "--")
    for entry in router_models:
        eid = entry.get("id", "")
        if eid and eid in (raw_name, colon_to_dash, with_default_tag(raw_name)):
            return {
                "model_name": raw_name,
                "backend_model": eid,
                "entry": entry,
                "manifest_path": "",
                "manifest": {},
                "router_models": router_models,
                "engine": engine,
            }

    resolved_name = with_default_tag(model_name)
    manifest_path, manifest = load_local_manifest(resolved_name, require_complete=True)
    if not manifest_path:
        raise HTTPException(status_code=404, detail=f"Model {resolved_name} not found")
    if manifest is None:
        raise HTTPException(status_code=409, detail=f"Model {resolved_name} is still downloading or incomplete.")

    if is_image_model_manifest(manifest):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{resolved_name}' is an image-generation (Stable Diffusion) model and "
                f"cannot be used for chat/completion. Use POST /v1/images/generations instead."
            ),
        )

    candidates = router_model_candidates(resolved_name, manifest, engine=engine)
    if engine == ENGINE_MAIN:
        router_models = await fetch_router_models(reload=reload)
    else:
        router_models = await fetch_router_models(reload=reload, engine=engine)
    if engine != ENGINE_MAIN and not router_models:
        raise HTTPException(
            status_code=503,
            detail=f"{engine_label(engine)} has no router entries for model {model_name}; {engine} is unavailable.",
        )
    for entry in router_models:
        if router_entry_matches(entry, candidates):
            return {
                "model_name": resolved_name,
                "backend_model": entry.get("id") or candidates[0],
                "entry": entry,
                "manifest_path": manifest_path,
                "manifest": manifest,
                "router_models": router_models,
                "engine": engine,
            }

    fallback_id = router_model_id_for_name(resolved_name)
    fallback_path = router_path_for_model_name(resolved_name, engine=engine)
    # If the router service is unavailable (client_httpx not initialized or connection failed),
    # or the router returned no models, fall back to a deterministic entry.
    # This ensures resolve_router_model always returns a usable dict during tests or when the router is offline.
    if not router_models:
        return {
            "model_name": resolved_name,
            "backend_model": fallback_id,
            "entry": {"id": fallback_id, "path": fallback_path, "status": {"value": "unloaded"}},
            "manifest_path": manifest_path,
            "manifest": manifest,
            "router_models": router_models,
            "engine": engine,
        }
    # Keep original fallback for when the file actually exists on disk.
    if os.path.exists(fallback_path):
        return {
            "model_name": resolved_name,
            "backend_model": fallback_id,
            "entry": {"id": fallback_id, "path": fallback_path, "status": {"value": "unloaded"}},
            "manifest_path": manifest_path,
            "manifest": manifest,
            "router_models": router_models,
            "engine": engine,
        }

    raise HTTPException(status_code=404, detail=f"Router could not discover backend model for {resolved_name}")


def effective_keep_alive(keep_alive):
    return DEFAULT_KEEP_ALIVE if keep_alive in (None, "") else keep_alive


def is_resident_status(status):
    return status in {"loaded", "loading"}


def upstream_timeout():
    read_timeout = None
    if LLAMA_SERVER_READ_TIMEOUT_SECONDS not in ("", "none", "None", "0", "0.0"):
        read_timeout = float(LLAMA_SERVER_READ_TIMEOUT_SECONDS)
    # Increase base timeout to 600s to match Raven expectations
    return httpx.Timeout(600.0, connect=LLAMA_SERVER_CONNECT_TIMEOUT_SECONDS, read=read_timeout)


async def post_router_model_action(action, payload, engine: str | None = None):
    global router_management_supported
    # Callers that omit the engine still get payload-based inference (a Prism
    # profile routes its own actions to Prism). An explicit engine (including
    # "main") always wins, as the docstring promises.
    if engine is None:
        engine = _engine_from_action_payload(payload)
    if engine_protocol(engine) == "openai":
        # OpenAI-compatible engines (Basalt, Strata, PXA, vLLM, etc.) manage
        # residency directly and do not expose llama.cpp /models/{load,unload}.
        return {"status": "ok", "protocol": "openai", "action": action}
    url = f"{router_models_url_for_engine(engine)}/{action}"
    if action == "load":
        _beginnings_read.pop(str(payload.get("model") if isinstance(payload, dict) else payload), None)
        _leaving_the_cards.pop(str(payload.get("model") if isinstance(payload, dict) else payload), None)

    # If payload is just a string, wrap it. If it's a dict, use it as is.
    json_body = {"model": payload} if isinstance(payload, str) else payload

    try:
        resp = await client_httpx.post(url, json=json_body)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        logger.warning(f"Connection to the {engine} llama-server failed: {exc}. Waiting for it to become responsive...")
        if await _wait_for_engine(engine):
            resp = await client_httpx.post(url, json=json_body)
        else:
            if engine != ENGINE_MAIN:
                raise HTTPException(
                    status_code=503,
                    detail=f"{engine_label(engine)} is unavailable; cannot {action} the model: {exc}",
                ) from exc
            raise

    if resp.status_code == 404:
        router_management_supported_by_engine[engine] = False
        if engine == ENGINE_MAIN:
            router_management_supported = False
        if engine != ENGINE_MAIN:
            raise HTTPException(
                status_code=503,
                detail=f"{engine_label(engine)} does not support model actions; cannot {action} the model.",
            )
        raise RouterManagementUnsupported(url)
    router_management_supported_by_engine[engine] = True
    if engine == ENGINE_MAIN:
        router_management_supported = True

    if resp.status_code == 400 and action == "load":
        try:
            body = resp.json()
            msg = str(body.get("error", {}).get("message", ""))
            if "already running" in msg.lower() or "model is already running" in msg.lower():
                logger.info("Model already running on load action, treating as success.")
                return {"success": True}
        except Exception:
            pass

    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if engine != ENGINE_MAIN:
            raise HTTPException(
                status_code=503,
                detail=f"{engine_label(engine)} rejected {action} for the model: {exc}",
            ) from exc
        raise
    return resp.json()


def is_ignorable_router_unload_error(exc):
    response = exc.response
    if response is None or response.status_code != 400:
        return False
    try:
        payload = response.json()
    except ValueError:
        payload = None
    message = ""
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message", ""))
        elif error is not None:
            message = str(error)
    if not message:
        message = response.text
    message = message.lower()
    ignorable_patterns = [
        "model is not found",
        "model not found",
        "not found",
        "model is not loaded",
        "model is not resident",
        "model already unloaded",
        "model is unloaded",
        "model has been evicted",
        "model not loaded",
    ]
    return any(pattern in message for pattern in ignorable_patterns)


async def unload_model(model_name):
    try:
        resolved = await resolve_router_model(model_name, reload=False)
    except HTTPException:
        return
    backend_model = resolved["backend_model"]
    engine = resolved.get("engine", ENGINE_MAIN)
    async with active_requests_lock:
        active_cnt = active_requests.get(backend_model, 0)
        queued_cnt = queued_requests.get(backend_model, 0)
        if active_cnt > 0 or queued_cnt > 0:
            logger.warning(
                f"Aborting unload of {backend_model} because it currently has "
                f"{active_cnt} active and {queued_cnt} queued request(s)."
            )
            return
    async with router_model_lock:
        async with active_requests_lock:
            active_count = active_requests.get(backend_model, 0)
            queued_count = queued_requests.get(backend_model, 0)
            if active_count > 0 or queued_count > 0:
                logger.warning(
                    f"Aborting unload of {backend_model} after lock because it currently has "
                    f"{active_count} active and {queued_count} queued request(s)."
                )
                return
        try:
            await post_router_model_action("unload", backend_model)
        except RouterManagementUnsupported:
            logger.warning("Router model unload endpoint unavailable; skipping explicit unload.")
            return
        except httpx.HTTPStatusError as exc:
            if is_ignorable_router_unload_error(exc) or not await router_model_is_still_resident(backend_model, engine):
                logger.info(f"Router ignored unload for {backend_model}: {exc}")
            else:
                raise
    model_expires_at.pop(public_model_name(model_name), None)
    forget_vision_variant(backend_model)
    await record_model_unloaded(model_name)


def cancel_model_unload(model_name):
    task = model_unload_tasks.pop(public_model_name(model_name), None)
    if task:
        task.cancel()


def begin_model_request(model_name):
    cancel_model_unload(model_name)
    model_expires_at[public_model_name(model_name)] = "0001-01-01T00:00:00Z"


def mark_model_loading(model_name):
    public = public_model_name(model_name)
    model_loading[public] = {"start_time": time.time(), "backend_model": None}
    logger.info(f"Marked model {public} as loading.")


def mark_model_loaded(model_name):
    public = public_model_name(model_name)
    model_loading.pop(public, None)
    logger.info(f"Marked model {public} as no longer loading.")


def is_model_loading(model_name):
    public = public_model_name(model_name)
    entry = model_loading.get(public)
    if entry is None:
        return False
    if time.time() - entry["start_time"] > MODEL_LOADING_TIMEOUT:
        logger.warning(f"Model {public} loading timed out ({MODEL_LOADING_TIMEOUT}s). Clearing.")
        model_loading.pop(public, None)
        return False
    return True


async def router_model_is_still_resident(backend_model, engine: str | None = None):
    engine = engine or engine_for_backend_model(backend_model)
    try:
        if engine == ENGINE_MAIN:
            router_models = await fetch_router_models(reload=False)
        else:
            router_models = await fetch_router_models(reload=False, engine=engine)
        for entry in router_models:
            if entry.get("id") == backend_model:
                return is_resident_status(router_entry_status(entry))
    except Exception:
        return True
    return False


async def unload_model_later(model_name, delay_seconds):
    try:
        await asyncio.sleep(delay_seconds)
        await unload_model(model_name)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"Deferred unload failed for {public_model_name(model_name)}: {exc}")
    finally:
        model_unload_tasks.pop(public_model_name(model_name), None)


async def apply_keep_alive_policy(model_name, keep_alive):
    model_name = with_default_tag(model_name)
    public_name = public_model_name(model_name)
    keep_alive = effective_keep_alive(keep_alive)
    seconds = parse_keep_alive(keep_alive)

    cancel_model_unload(model_name)

    if seconds is None:
        model_expires_at[public_name] = "0001-01-01T00:00:00Z"
        return
    if seconds < 0:
        model_expires_at[public_name] = FOREVER_EXPIRES_AT
        return
    if seconds == 0:
        model_expires_at[public_name] = utc_now()
        await unload_model(model_name)
        return

    model_expires_at[public_name] = datetime.fromtimestamp(time.time() + seconds).astimezone().isoformat()
    model_unload_tasks[public_name] = asyncio.create_task(unload_model_later(model_name, seconds))


def usage_stats(data):
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    prompt_eval_count = usage.get("prompt_tokens", data.get("tokens_evaluated"))
    eval_count = usage.get("completion_tokens", data.get("tokens_predicted"))
    if prompt_eval_count is None:
        prompt_eval_count = data.get("prompt_eval_count")
    if eval_count is None:
        eval_count = data.get("eval_count")
    # llama-server streaming frames carry counts only inside timings
    # (prompt_n/predicted_n); without this fallback every proxied done frame
    # reports no token counts and clients cannot detect budget exhaustion.
    if prompt_eval_count is None:
        prompt_eval_count = timings.get("prompt_n")
    if eval_count is None:
        eval_count = timings.get("predicted_n")
    return prompt_eval_count, eval_count


def timing_stats(data, fallback_total_duration=None, fallback_load_duration=0):
    total_duration = data.get("total_duration", fallback_total_duration)
    load_duration = data.get("load_duration", fallback_load_duration)
    prompt_eval_duration = data.get("prompt_eval_duration")
    eval_duration = data.get("eval_duration")

    timings = data.get("timings") or {}
    total_duration = total_duration if total_duration is not None else fallback_total_duration
    prompt_eval_duration = prompt_eval_duration if prompt_eval_duration is not None else timings.get("prompt_ms")
    eval_duration = eval_duration if eval_duration is not None else timings.get("predicted_ms")

    if isinstance(prompt_eval_duration, (int, float)) and prompt_eval_duration < 10_000_000:
        prompt_eval_duration = int(prompt_eval_duration * 1_000_000)
    if isinstance(eval_duration, (int, float)) and eval_duration < 10_000_000:
        eval_duration = int(eval_duration * 1_000_000)

    return total_duration, load_duration, prompt_eval_duration, eval_duration


def logprobs_from_choice(choice):
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        return None

    tokens = logprobs.get("tokens") or []
    token_logprobs = logprobs.get("token_logprobs") or []
    top_logprobs = logprobs.get("top_logprobs") or []
    result = []
    for index, token in enumerate(tokens):
        entry = {
            "token": token,
            "logprob": token_logprobs[index] if index < len(token_logprobs) else None,
        }
        top_entries = []
        raw_top = top_logprobs[index] if index < len(top_logprobs) else {}
        if isinstance(raw_top, dict):
            for top_token, top_logprob in raw_top.items():
                top_entries.append({"token": top_token, "logprob": top_logprob})
        if top_entries:
            entry["top_logprobs"] = top_entries
        result.append(entry)
    return result or None


def chat_message_from_choice(choice):
    delta = choice.get("delta") or {}
    message = choice.get("message") or {}
    payload = {
        "role": message.get("role") or "assistant",
        "content": delta.get("content") or message.get("content") or "",
    }
    thinking = (
        delta.get("reasoning_content")
        or delta.get("thinking")
        or message.get("reasoning_content")
        or message.get("thinking")
    )
    if thinking:
        payload["thinking"] = thinking
    tool_calls = delta.get("tool_calls") or message.get("tool_calls")
    if tool_calls:
        payload["tool_calls"] = tool_calls
    images = message.get("images")
    if images:
        payload["images"] = images
    return payload


def apply_metrics(chunk, data, total_duration=None, load_duration=0):
    prompt_eval_count, eval_count = usage_stats(data)
    td, ld, ped, ed = timing_stats(data, total_duration, load_duration)
    if td is not None:
        chunk["total_duration"] = int(td)
    if ld is not None:
        chunk["load_duration"] = int(ld)
    if prompt_eval_count is not None:
        chunk["prompt_eval_count"] = int(prompt_eval_count)
    if ped is not None:
        chunk["prompt_eval_duration"] = int(ped)
    if eval_count is not None:
        chunk["eval_count"] = int(eval_count)
    if ed is not None:
        chunk["eval_duration"] = int(ed)
    return chunk


def ollama_chat_chunk(model_name, message=None, done=False, done_reason=None):
    chunk = {
        "model": public_model_name(model_name),
        "created_at": utc_now(),
        "message": message or {"role": "assistant", "content": ""},
        "done": done,
    }
    if done_reason is not None:
        chunk["done_reason"] = done_reason
    return chunk


def ollama_generate_chunk(model_name, content="", done=False, done_reason=None):
    chunk = {
        "model": public_model_name(model_name),
        "created_at": utc_now(),
        "response": content,
        "done": done,
    }
    if done_reason is not None:
        chunk["done_reason"] = done_reason
    return chunk


def get_model_info(model_name):
    manifest_path, manifest = load_local_manifest(model_name, require_complete=True)
    if not manifest_path or manifest is None:
        return None
    return manifest_stats(manifest_path, manifest)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client_httpx, client_sd_httpx
    client_httpx = new_router_client()
    if UPSTREAM_RESPONSE_WATCHDOG_DISABLED or LLAMA_SERVER_READ_TIMEOUT_SECONDS in ("", "none", "None", "0", "0.0"):
        logger.warning(
            "Upstream response bounding is disabled (PROXY_UPSTREAM_RESPONSE_TIMEOUT_S / "
            "LLAMA_SERVER_READ_TIMEOUT_SECONDS): a wedged llama-server response can park "
            "caller requests indefinitely."
        )
    client_sd_httpx = httpx.AsyncClient(
        timeout=httpx.Timeout(600.0, connect=10.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=5),
    )
    # Restore completed request history from disk so the UI has the audit trail
    # even after a proxy restart (OOM, docker restart, etc.).
    _load_completed_requests()
    # Checkpoints outlive the process that saved them. Sweep every engine's
    # directory once: Prism's files are in a different mount and were the ones
    # that used to grow without bound (95 files, ~58 GB in one benchmark run).
    prune_all_slot_caches()
    await restore_models_on_recovery()

    # Start SD VRAM tracking background task
    sd_poll_task = asyncio.create_task(sd_vram_poll_loop())
    home_task = asyncio.create_task(home_model_return_loop()) if HOME_MODEL else None
    if HOME_MODEL:
        logger.info(f"[home-model] {HOME_MODEL} returns after {HOME_MODEL_RETURN_S:.0f}s of quiet")
    keeper_task = asyncio.create_task(prompt_keeper_loop()) if PROMPT_KEEPER else None

    yield

    for task in (sd_poll_task, home_task, keeper_task):
        if task is None:
            continue
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    for task in list(model_unload_tasks.values()):
        task.cancel()
    await client_httpx.aclose()
    if client_sd_httpx:
        await client_sd_httpx.aclose()


app = FastAPI(lifespan=lifespan)


#: Requests that keep a model busy. When their caller hangs up, the work ends too.
_ENDS_WITH_CALLER = {
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/videos/generations",
    "/v1/audio/music",
    "/v1/audio/talk",
}
#: A page behind another server cannot hang up here itself. It names its request in this header and stops it by name.
_CALLER_NAME_HEADER = b"x-stop-name"
_named_callers: dict[str, asyncio.Event] = {}


class EndWithCaller:
    """Cancel a request when its caller closes the connection before the answer is complete.

    Without it the engine keeps a lane busy for an answer nobody reads, up to ten minutes for a long
    prompt. A plain ASGI wrapper outside every other middleware, because ``request.is_disconnected()``
    does not see the caller leave behind ``@app.middleware("http")``. The cancelled handler closes its
    engine connection and releases its lane in its own ``finally`` blocks.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST" or scope["path"] not in _ENDS_WITH_CALLER:
            await self.app(scope, receive, send)
            return
        messages: asyncio.Queue[dict] = asyncio.Queue()
        left, answered, hung_up = asyncio.Event(), False, False
        name = dict(scope.get("headers") or []).get(_CALLER_NAME_HEADER, b"").decode("latin-1")[:100]
        if name:
            _named_callers[name] = left

        async def pump() -> None:
            nonlocal hung_up
            while True:
                message = await receive()
                messages.put_nowait(message)
                if message["type"] == "http.disconnect":
                    hung_up = True
                    left.set()
                    return

        async def pass_on() -> dict:
            message = await messages.get()
            if message["type"] == "http.disconnect":
                messages.put_nowait(message)  # whoever asks again gets the same answer
            return message

        async def reply(message: dict) -> None:
            nonlocal answered
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                answered = True

        work = asyncio.create_task(self.app(scope, pass_on, reply))
        reading, gone = asyncio.create_task(pump()), asyncio.create_task(left.wait())
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done() and not answered:
                request_id = scope.get("state", {}).get("request_id", "N/A")
                logger.info(f"[caller-left] {scope['path']} ended: nobody waits for it", extra={"request_id": request_id})
                work.cancel()
                with suppress(asyncio.CancelledError):
                    await work
                if not hung_up:
                    await JSONResponse(status_code=499, content={"error": "Stopped."})(scope, receive, send)
                return
            await work
        finally:
            if _named_callers.get(name) is left:
                del _named_callers[name]
            for task in (work, reading, gone):
                task.cancel()
            await asyncio.gather(work, reading, gone, return_exceptions=True)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id

    # Extract client IP and User-Agent
    client_ip = get_client_ip(request)
    user_agent = request.headers.get("user-agent", "unknown-ua")

    # Raw inbound routing/attribution headers - used to trace where a request
    # actually originated (e.g. Caddy -> gateway -> proxy chains, browser vs
    # server-to-server calls) rather than only the inferred source category.
    xff = request.headers.get("x-forwarded-for", "")
    x_real_ip = request.headers.get("x-real-ip", "")
    origin_hdr = request.headers.get("origin", "")
    referer_hdr = request.headers.get("referer", "")
    xreqsrc = request.headers.get("x-request-source", "")

    # Extract explicit origin tracking header (case-insensitive)
    request_source = request.headers.get("x-request-source")
    if not request_source:
        ua_lower = user_agent.lower()
        referer = request.headers.get("referer", "").lower()
        origin = request.headers.get("origin", "").lower()
        sec_fetch_mode = request.headers.get("sec-fetch-mode", "").lower()

        # 1. Admin/system calls from the SharedLLM web container
        if request.url.path.startswith("/admin") or request.url.path == "/api/logs":
            request_source = "shared-llm/admin"
        # 2. Voice assistant detection
        elif any(
            kw in ua_lower
            for kw in (
                "voice",
                "assistant",
                "speech",
                "home-assistant",
                "hass",
                "alexa",
                "siri",
                "google-home",
            )
        ):
            request_source = "voice/assistant"
        # 3. Browser UI / CORS requests from web page
        elif sec_fetch_mode == "cors" or origin or referer:
            # If it's a browser request, distinguish between the dashboard/web UI and general browser calls
            if any(h in referer for h in ("localhost:5000", "127.0.0.1:5000", "jarvis.sumemail.com", "/dashboard")):
                request_source = "browser/ui"
            else:
                request_source = "browser/web-page"
        # 4. Known automated clients & CLI tools
        elif any(kw in ua_lower for kw in ("playwright", "puppeteer", "selenium")):
            request_source = "browser/automation"
        elif "ollama" in ua_lower:
            request_source = "ollama/cli"
        elif "curl" in ua_lower or ua_lower.startswith("wget") or "httpie" in ua_lower:
            request_source = "terminal/cli"
        elif "openai" in ua_lower:
            request_source = "openai/client"
        elif "python-requests" in ua_lower or "requests/" in ua_lower:
            request_source = "python/requests"
        elif "python-httpx" in ua_lower or "httpx/" in ua_lower:
            request_source = "python/httpx"
        elif any(kw in ua_lower for kw in ("node-fetch", "axios", "undici", "node/")):
            request_source = "node/script"
        elif "go-http-client" in ua_lower:
            request_source = "go/client"
        # 4. Fallback based on browser user-agent
        elif any(kw in ua_lower for kw in ("mozilla", "chrome", "safari")):
            request_source = "browser/agent"
        else:
            request_source = "unknown-origin"

    request.state.request_source = request_source

    if DEBUG_LOGGING:
        logger.info(
            f"Hit: {request.method} {request.url.path} | Origin: {request_source} | IP: {client_ip} | UA: {user_agent}",
            extra={"request_id": request_id, "request_source": request_source},
        )
    else:
        # Always log every request with a timestamp (persisted to the audit
        # log) so traffic - including /v1/images/generations - is attributable
        # by time and full source chain even when verbose DEBUG is off.
        src_detail = f"src={request_source} ip={client_ip}"
        client_host = resolve_client_host(client_ip)
        if client_host:
            request.state.client_host = client_host
            src_detail += f" client={client_host}"
        if xff:
            src_detail += f" xff={xff}"
        if x_real_ip:
            src_detail += f" x-real-ip={x_real_ip}"
        if origin_hdr:
            src_detail += f" origin={origin_hdr}"
        if referer_hdr:
            src_detail += f" referer={referer_hdr}"
        if xreqsrc:
            src_detail += f" x-request-source={xreqsrc}"
        logger.info(
            f"REQ: {request.method} {request.url.path} | {src_detail}",
            extra={"request_id": request_id, "request_source": request_source},
        )

    # Enforce API Key authentication if ALPACA_API_KEY is configured
    exempt_paths = (
        "/",
        "/health",
        "/healthz",
        "/docs",
        "/openapi.json",
        "/favicon.ico",
        "/admin/security/status",
    )
    if (
        request.url.path not in exempt_paths
        and not request.url.path.startswith(("/docs", "/openapi"))
        and not is_request_authorized(request)
    ):
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "message": "Unauthorized. Missing or invalid Alpaca API Key.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    if request.url.path in INFERENCE_PATHS:
        note_inference_activity(source=request_source)
        note_shared_lane_used(request)

    if DEBUG_LOGGING or response.status_code >= 400:
        log_func = logger.error if response.status_code >= 400 else logger.info
        log_func(
            f"Finished: {request.method} {request.url.path} in {duration:.3f}s | "
            f"Origin: {request_source} | Status: {response.status_code}",
            extra={"request_id": request_id, "request_source": request_source},
        )
    return response


# Performance Metrics Tracking
metrics = {
    "requests_total": 0,
    "requests_by_endpoint": {},
    "tokens_generated": 0,
    "tokens_prompted": 0,
    "errors_total": 0,
    "avg_latency_ms": 0.0,
    "latency_samples": [],
    "start_time": time.time(),
}
metrics_lock = asyncio.Lock()


async def record_metrics(endpoint, latency_ms, prompt_tokens=0, gen_tokens=0, error=False):
    async with metrics_lock:
        metrics["requests_total"] += 1
        metrics["requests_by_endpoint"][endpoint] = metrics["requests_by_endpoint"].get(endpoint, 0) + 1
        metrics["tokens_prompted"] += prompt_tokens
        metrics["tokens_generated"] += gen_tokens
        if error:
            metrics["errors_total"] += 1
        metrics["latency_samples"].append(latency_ms)
        if len(metrics["latency_samples"]) > 1000:
            metrics["latency_samples"] = metrics["latency_samples"][-500:]
        metrics["avg_latency_ms"] = sum(metrics["latency_samples"]) / len(metrics["latency_samples"])


# Grammar/Schema Registry
GRAMMAR_REGISTRY_DIR = os.getenv("GRAMMAR_REGISTRY_DIR", "/alpaca-data/grammars")
SCHEMA_REGISTRY_DIR = os.getenv("SCHEMA_REGISTRY_DIR", "/alpaca-data/schemas")


def _ensure_registry_dirs():
    with suppress(Exception):
        os.makedirs(GRAMMAR_REGISTRY_DIR, exist_ok=True)
    with suppress(Exception):
        os.makedirs(SCHEMA_REGISTRY_DIR, exist_ok=True)


_ensure_registry_dirs()


def _registry_path(registry_dir, name):
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return os.path.join(registry_dir, f"{sanitized}.json")


# Added last, so it is the outermost.
app.add_middleware(EndWithCaller)


@app.get("/admin/grammars")
async def list_grammars():
    _ensure_registry_dirs()
    grammars = []
    if os.path.exists(GRAMMAR_REGISTRY_DIR):
        for f in os.listdir(GRAMMAR_REGISTRY_DIR):
            if f.endswith(".json"):
                path = os.path.join(GRAMMAR_REGISTRY_DIR, f)
                try:
                    with open(path) as fh:
                        data = json.load(fh)
                    grammars.append(
                        {
                            "name": f[:-5],
                            "type": data.get("type", "grammar"),
                            "description": data.get("description", ""),
                            "created_at": data.get("created_at", ""),
                            "size": os.path.getsize(path),
                        }
                    )
                except Exception:
                    pass
    return {"grammars": grammars}


@app.post("/admin/grammars")
async def save_grammar(request: Request):
    _ensure_registry_dirs()
    body = await request.json()
    name = body.get("name")
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    path = _registry_path(GRAMMAR_REGISTRY_DIR, name)
    data = {
        "name": name,
        "type": body.get("type", "grammar"),
        "description": body.get("description", ""),
        "grammar": body.get("grammar", ""),
        "json_schema": body.get("json_schema"),
        "created_at": utc_now(),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return {"status": "saved", "name": name, "path": path}


@app.get("/admin/grammars/{name}")
async def get_grammar(name: str):
    path = _registry_path(GRAMMAR_REGISTRY_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Grammar '{name}' not found")
    with open(path) as f:
        return json.load(f)


@app.delete("/admin/grammars/{name}")
async def delete_grammar(name: str):
    path = _registry_path(GRAMMAR_REGISTRY_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Grammar '{name}' not found")
    os.remove(path)
    return {"status": "deleted", "name": name}


@app.get("/admin/schemas")
async def list_schemas():
    _ensure_registry_dirs()
    schemas = []
    if os.path.exists(SCHEMA_REGISTRY_DIR):
        for f in os.listdir(SCHEMA_REGISTRY_DIR):
            if f.endswith(".json"):
                path = os.path.join(SCHEMA_REGISTRY_DIR, f)
                try:
                    with open(path) as fh:
                        data = json.load(fh)
                    schemas.append(
                        {
                            "name": f[:-5],
                            "description": data.get("description", ""),
                            "created_at": data.get("created_at", ""),
                            "size": os.path.getsize(path),
                        }
                    )
                except Exception:
                    pass
    return {"schemas": schemas}


@app.post("/admin/schemas")
async def save_schema(request: Request):
    _ensure_registry_dirs()
    body = await request.json()
    name = body.get("name")
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    schema = body.get("schema")
    if not schema:
        raise HTTPException(status_code=400, detail="schema is required")
    path = _registry_path(SCHEMA_REGISTRY_DIR, name)
    data = {
        "name": name,
        "description": body.get("description", ""),
        "schema": schema,
        "created_at": utc_now(),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return {"status": "saved", "name": name, "path": path}


@app.get("/admin/schemas/{name}")
async def get_schema(name: str):
    path = _registry_path(SCHEMA_REGISTRY_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Schema '{name}' not found")
    with open(path) as f:
        return json.load(f)


@app.delete("/admin/schemas/{name}")
async def delete_schema(name: str):
    path = _registry_path(SCHEMA_REGISTRY_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Schema '{name}' not found")
    os.remove(path)
    return {"status": "deleted", "name": name}


# Embedding Endpoints (Ollama-compatible)
@app.post("/api/embed")
async def embed(request: Request):
    """Ollama-compatible embedding endpoint with local slot admission."""
    body = await request.json()
    model_name = body.get("model")
    input_data = body.get("input")
    online_rejection = _online_model_rejection(model_name)
    if online_rejection is not None:
        return online_rejection
    if not model_name:
        raise HTTPException(status_code=400, detail="model is required")
    if input_data is None:
        raise HTTPException(status_code=400, detail="input is required")

    started_ns = now_ns()
    priority = resolve_request_priority(request, body)
    admit_ok, reject_reason = _check_queue_admission(priority)
    if not admit_ok:
        return _queue_rejected_response(reject_reason, openai_format=False)
    queued_backend = await mark_request_queued(model_name)
    backend_model = None
    admitted = False
    try:
        resolved = await ensure_model(model_name)
        backend_model = resolved["backend_model"]
        reservation: dict[str, Any] = {"activated": False, "backend_model": backend_model}
        if not await wait_for_slot(
            backend_model,
            timeout=body.get("queue_timeout", 120.0),
            model_name=model_name,
            priority=priority,
            queued_backend=queued_backend,
            reservation=reservation,
            is_disconnected=request.is_disconnected,
        ):
            _release_queued_sync(queued_backend)
            queued_backend = None
            await _notify_active_lock_safe()
            raise HTTPException(status_code=503, detail="No llama-server slots available within timeout")
        if reservation.get("activated"):
            backend_model = reservation.get("backend_model") or backend_model
            queued_backend = None
        else:
            await activate_queued_request(queued_backend, backend_model)
            queued_backend = None
        admitted = True

        llama_payload = {
            "model": backend_model,
            "input": input_data,
        }
        normalize = body.get("normalize", True)
        if not normalize:
            llama_payload["normalize"] = False

        try:
            resp = await client_httpx.post(
                f"{engine_url_for_backend_model(backend_model)}/v1/embeddings", json=llama_payload
            )
            resp.raise_for_status()
            data = resp.json()

            ollama_embeddings = []
            for item in data.get("data", []):
                ollama_embeddings.append(item.get("embedding", []))

            load_duration = data.get("load_duration", 0)
            total_duration = now_ns() - started_ns
            result = {
                "model": public_model_name(model_name),
                "embeddings": ollama_embeddings,
                "total_duration": total_duration,
                "load_duration": load_duration,
                "prompt_eval_count": data.get("usage", {}).get("prompt_tokens", 0),
            }
            if not body.get("truncate", True):
                result["truncated"] = False

            await record_metrics("/api/embed", total_duration / 1e6, prompt_tokens=result["prompt_eval_count"])
            return JSONResponse(result)
        except httpx.HTTPStatusError as e:
            await record_metrics("/api/embed", 0, error=True)
            raise HTTPException(status_code=e.response.status_code, detail=e.response.text) from e
        except httpx.TimeoutException:
            await record_metrics("/api/embed", 0, error=True)
            raise HTTPException(status_code=504, detail="Upstream llama-server timed out") from None
        except httpx.RequestError as e:
            await record_metrics("/api/embed", 0, error=True)
            raise HTTPException(status_code=502, detail=f"Upstream request failed: {e}") from e
    finally:
        if queued_backend:
            _release_queued_sync(queued_backend)
        if backend_model and admitted:
            _release_active_slot_sync(backend_model)
        if queued_backend or (backend_model and admitted):
            await _notify_active_lock_safe()


@app.post("/api/embeddings")
async def embeddings_legacy(request: Request):
    """Legacy Ollama embedding endpoint (alias for /api/embed)."""
    return await embed(request)


# OpenAI-Compatible Endpoints
def _sd_openai_model_entry(name: str, manifest: dict) -> dict:
    """Build an OpenAI-style model entry for a Stable Diffusion model."""
    info = manifest_stats(manifest_path_for_model(name) or "", manifest)
    return {
        "id": public_model_name(name),
        "object": "model",
        "created": int(time.time()),
        "owned_by": "alpaca",
        "alpaca": {
            "name": name,
            "type": "image",
            "size": info.get("size"),
            "details": {"family": "stable-diffusion"},
            "capabilities": ["image_generation"],
            "context_length": None,
            "engine": ENGINE_MAIN,
        },
    }


@app.get("/v1/models")
async def openai_models():
    """OpenAI-compatible model listing. Proxies to llama-server /v1/models or builds from local manifests."""
    sd_entries = [_sd_openai_model_entry(name, manifest) for name, _blob, manifest in iter_local_sd_models()]

    async def _optional_engine_model_entries(engine: str) -> list:
        """An optional engine's listings; a down engine contributes nothing."""
        try:
            resp = await client_httpx.get(
                f"{engine_url_for_engine(engine)}/v1/models", timeout=httpx.Timeout(2.0)
            )
            if resp.status_code != 200:
                return []
            return [dict(obj) for obj in (resp.json().get("data") or [])]
        except Exception:
            return []

    try:
        # Optional engines (Prism, CPU-only vision) are strictly additive: probe
        # each on a short leash, then keep main's own response (and its timeout)
        # untouched. A down engine contributes no entries and must never delay
        # or replace main's listings.
        optional_entries: dict[str, list] = {}
        for engine in VALID_ENGINES:
            if engine != ENGINE_MAIN:
                optional_entries[engine] = await _optional_engine_model_entries(engine)
        data = None
        try:
            resp = await client_httpx.get(f"{LLAMA_SERVER_URL}/v1/models")
            if resp.status_code == 200:
                data = resp.json()
        except Exception:
            pass
        if data is None:
            if not any(optional_entries.values()):
                raise RuntimeError("llama-server /v1/models is unavailable")
            data = {"object": "list", "data": []}
        for obj in data.get("data", []):
            obj["_alpaca_engine"] = ENGINE_MAIN
        for engine, entries in optional_entries.items():
            for obj in entries:
                obj["_alpaca_engine"] = engine
                data.setdefault("data", []).append(obj)
        if data.get("data"):
            # Enrich with local manifest info
            local_info = {}
            for manifest_base, path, manifest in iter_local_manifests():
                if is_image_model_manifest(manifest):
                    continue
                mn = manifest_model_name(manifest_base, path)
                if mn:
                    info = manifest_stats(path, manifest)
                    local_info[mn] = info

            for obj in data["data"]:
                model_id = obj.get("id", "")
                for local_name, info in local_info.items():
                    if local_name.replace(":", "--") in model_id or model_id in local_name:
                        obj["alpaca"] = {
                            "size": info["size"],
                            "details": info["details"],
                            "capabilities": info["capabilities"],
                            "context_length": info["context_length"],
                        }
                        break
                # Storage/router ids use "--" but the public API must expose
                # the canonical "family:tag" form (e.g. qwen2.5-vl--7b ->
                # qwen2.5-vl:7b). Convert after enrichment, which matches on
                # the raw id above.
                obj["id"] = public_model_name(obj.get("id", ""))
                listed_engine = obj.pop("_alpaca_engine", ENGINE_MAIN)
                # A profile is authoritative: a model explicitly marked with an
                # optional engine is reported there even if a stale main listing
                # still contains it.
                profiled_engine = engine_for_model(obj["id"])
                obj.setdefault("alpaca", {})["engine"] = (
                    profiled_engine if profiled_engine != ENGINE_MAIN else listed_engine
                )
            data.setdefault("data", []).extend(sd_entries)
            # A model may appear under more than one id (e.g. a router
            # alias). List each model once under its canonical id so
            # clients don't see a duplicate/alias entry to request.
            seen_ids = set()
            deduped = []
            for m in data.get("data", []):
                mid = m.get("id")
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                deduped.append(m)
            data["data"] = deduped
            return data
    except Exception:
        pass

    # Fallback: build from local manifests
    models = []
    seen_ids = set()
    for manifest_base, path, manifest in iter_local_manifests():
        if is_image_model_manifest(manifest):
            continue
        mn = manifest_model_name(manifest_base, path)
        if mn:
            mid = public_model_name(mn)
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            info = manifest_stats(path, manifest)
            models.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "alpaca",
                    "alpaca": {
                        "name": mn,
                        "size": info["size"],
                        "details": info["details"],
                        "capabilities": info["capabilities"],
                        "context_length": info["context_length"],
                        "engine": engine_for_model(mid),
                    },
                }
            )
    models.extend(sd_entries)
    return {"object": "list", "data": models}


async def _first_of(tasks: set[asyncio.Task]) -> set[asyncio.Task]:
    """The tasks that are done first. When this request is cancelled, all of them end with it."""
    try:
        done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        # Not awaited: the middleware's task group cancels again, and that would reach them while they close.
        for task in tasks:
            task.cancel()
        raise
    return done


def _first_answer_budget(body: dict) -> float:
    """Seconds the engine may take for its first word: longer for a long prompt, which it has to read first.

    A full context of 262,144 tokens takes about eleven minutes to read, more than the fixed budget.
    Four characters a token and 200 tokens a second are both on the careful side.
    """
    letters = sum(len(str(m.get("content") or "")) for m in body.get("messages") or [] if isinstance(m, dict))
    return UPSTREAM_RESPONSE_TIMEOUT_S + letters / 4 / 200


async def _first_stream_line(aiter: AsyncIterator[str]) -> str | None:
    """First line of an async SSE line iterator, or None when the stream ends empty."""
    try:
        return await aiter.__anext__()
    except StopAsyncIteration:
        return None


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    """OpenAI-compatible chat completions. Proxies directly to llama-server."""
    global client_httpx
    body = await request.json()
    apply_thinking_to_body(body, getattr(request.state, "request_source", None))
    started_ns = now_ns()
    model_name = body.get("model", "")
    online_rejection = _online_model_rejection(model_name)
    if online_rejection is not None:
        return online_rejection
    backend_model = model_name
    stream = body.get("stream", False)
    request_id = getattr(request.state, "request_id", None)
    if not request_id or request_id == "N/A":
        import uuid

        request_id = str(uuid.uuid4())[:8]
    is_keeper = is_prompt_keeper_request(request)
    priority = resolve_request_priority(request, body)
    note_long_system_prompt("/v1/chat/completions", body, request)
    admit_ok, reject_reason = _check_queue_admission(priority, is_prompt_keeper=is_keeper)
    if not admit_ok:
        return _queue_rejected_response(reject_reason, openai_format=True)

    register_active_request(
        request_id,
        model_name,
        "openai_chat",
        body,
        request_source=getattr(request.state, "request_source", "unknown"),
        client_ip=get_client_ip(request),
        prompt_keeper=is_keeper,
    )
    queued_backend = None
    admitted = False
    stream_handed_off = False
    inflight_entry = None
    max_retries = 3
    try:
        queued_backend = await mark_request_queued(model_name)
        for attempt in range(max_retries):
            try:
                # Resolve model if provided (inside the retry loop!)
                if model_name:
                    try:
                        # Wake-on-LAN auto-load: if both backends are completely idle and the
                        # requested model is not currently loaded, log the intercept trigger.
                        async with vram_monitoring_lock:
                            _llm_idle = active_llama_model is None
                        _req_idle = not any(c > 0 for c in active_requests.values())
                        if _llm_idle and _req_idle and attempt == 0:
                            logger.info(
                                f"[AUTO-LOAD] Idle intercept \u2014 chat request received for '{model_name}'. "
                                f"Triggering auto-load (Wake-on-LAN)."
                            )
                        resolved = await ensure_model(model_name)
                        backend_model = resolved["backend_model"]
                        # Shared priority-FIFO queue: atomically reserve a slot on this
                        # model so concurrent arrivals never stampede llama-server.
                        reservation: dict[str, Any] = {"activated": False, "backend_model": backend_model}
                        slot_ok = await wait_for_slot(
                            backend_model,
                            timeout=body.get("queue_timeout", 120.0),
                            model_name=model_name,
                            priority=priority,
                            queued_backend=queued_backend,
                            reservation=reservation,
                            is_prompt_keeper=is_keeper,
                            is_disconnected=request.is_disconnected,
                            request_id=request_id,
                            request_source=getattr(request.state, "request_source", "unknown"),
                        )
                        if not slot_ok:
                            _release_queued_sync(queued_backend)
                            queued_backend = None
                            await _notify_active_lock_safe()
                            complete_active_request(
                                request_id, error="No llama-server slots available within timeout (queue_timeout)"
                            )
                            return JSONResponse(
                                status_code=503,
                                content={
                                    "error": {
                                        "message": "No llama-server slots available within timeout",
                                        "type": "rate_limit_error",
                                        "param": "model",
                                        "code": "queue_timeout",
                                    }
                                },
                                headers={"Retry-After": "5"},
                            )
                        if reservation.get("activated"):
                            backend_model = reservation.get("backend_model") or backend_model
                            queued_backend = None
                        else:
                            await activate_queued_request(queued_backend, backend_model)
                            queued_backend = None
                        admitted = True
                        body["model"] = backend_model
                        use_own_lane(body, backend_model)
                        inflight_entry = register_inflight_request(
                            backend_model,
                            request_id,
                            priority,
                            getattr(request.state, "request_source", "unknown"),
                            endpoint_format="openai",
                            is_prompt_keeper=is_keeper,
                        )
                        await put_beginning_back(backend_model, body, request)
                    except HTTPException as e:
                        # Client errors (like 404 Not Found) should fail immediately
                        _release_queued_sync(queued_backend)
                        queued_backend = None
                        await _notify_active_lock_safe()
                        complete_active_request(request_id, error=f"Model resolution failed: {e.detail}")
                        return JSONResponse(
                            status_code=e.status_code,
                            content={
                                "error": {
                                    "message": f"Model resolution failed: {e.detail}",
                                    "type": "invalid_request_error",
                                    "param": "model",
                                    "code": "model_not_found",
                                }
                            },
                        )
                if stream:
                    if await request.is_disconnected():
                        return Response(status_code=499)
                    if inflight_entry and inflight_entry.abort_event.is_set():
                        record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                        complete_active_request(request_id)
                        _release_active_slot_sync(backend_model, request_id)
                        admitted = False
                        await _notify_active_lock_safe()
                        return JSONResponse(
                            status_code=503,
                            content=_preempt_error_openai(),
                            headers=_preempt_retry_after_headers(),
                        )
                    _lease = _SlotLease(request_id, active_backend=backend_model if admitted else None)

                    async def stream_proxy(_bm=backend_model, _cl=client_httpx, _lease=_lease, _inflight=inflight_entry):
                        stream_started = False
                        try:
                            for s_attempt in range(max_retries):
                                try:
                                    logger.info(
                                        f"[V1-CHAT] Sending payload to llama-server (attempt {s_attempt}): model={_bm}, stream=True | "
                                        f"Origin: {getattr(request.state, 'request_source', 'unknown')}",
                                        extra={
                                            "request_id": request_id,
                                            "request_source": getattr(request.state, "request_source", "unknown"),
                                        },
                                    )
                                    async with _cl.stream(
                                        "POST",
                                        f"{engine_url_for_backend_model(_bm)}/v1/chat/completions",
                                        json=body,
                                    ) as resp:
                                        if _inflight is not None:
                                            _inflight.upstream_response = resp
                                            if _inflight.abort_event.is_set():
                                                await resp.aclose()
                                                if stream_started:
                                                    yield f"data: {json.dumps(_preempt_error_openai())}\n\n"
                                                return
                                        if resp.status_code != 200:
                                            err_body = await resp.aread()
                                            err_msg = err_body.decode(errors="ignore")
                                            if (
                                                s_attempt < max_retries - 1
                                                and resp.status_code >= 500
                                                and ("loading" in err_msg.lower() or resp.status_code in (502, 503, 504))
                                            ):
                                                logger.warning(
                                                    f"Upstream stream returned status {resp.status_code}. Retrying recovery/load..."
                                                )
                                                await ensure_model(model_name)
                                                continue
                                            record_active_request_error(
                                                request_id, f"Upstream error {resp.status_code}: {err_msg}"
                                            )
                                            yield f"data: {json.dumps({'error': {'message': err_msg, 'type': 'invalid_request_error', 'code': resp.status_code}})}\n\n"
                                            return

                                        stream_started = True
                                        if _inflight is not None:
                                            _inflight.stream_started = True
                                        aiter = resp.aiter_lines()
                                        first_line: str | None = None
                                        watchdog_stalled = False
                                        if UPSTREAM_RESPONSE_TIMEOUT_S > 0:
                                            # Time-to-first-chunk watchdog: a wedged generation that
                                            # never emits a chunk must fail here instead of parking the
                                            # SSE response (and the slot) forever. After the first chunk
                                            # the normal per-line abort checks and mid-stream crash
                                            # handling take over, unchanged.
                                            first_task = asyncio.create_task(_first_stream_line(aiter))
                                            watch_task = asyncio.create_task(asyncio.sleep(_first_answer_budget(body)))
                                            try:
                                                _done, _pending = await asyncio.wait(
                                                    {first_task, watch_task}, return_when=asyncio.FIRST_COMPLETED
                                                )
                                                if watch_task in _done and not first_task.done():
                                                    watchdog_stalled = True
                                                else:
                                                    first_line = first_task.result()
                                            finally:
                                                for _t in (first_task, watch_task):
                                                    _t.cancel()
                                                    with suppress(asyncio.CancelledError, Exception):
                                                        await _t
                                            if watchdog_stalled:
                                                if s_attempt < max_retries - 1:
                                                    logger.warning(
                                                        "Upstream stream sent no first chunk within "
                                                        f"{_first_answer_budget(body):.0f}s. Retrying recovery/load..."
                                                    )
                                                    await ensure_model(model_name)
                                                    continue
                                                stall_msg = (
                                                    "Upstream llama-server sent no first stream chunk within "
                                                    f"{_first_answer_budget(body):.0f}s (first-response watchdog); "
                                                    "the engine may be wedged"
                                                )
                                                logger.warning(f"{stall_msg}. Triggering background server recovery...")
                                                recovery_task = asyncio.create_task(_ensure_model_skip_swap(model_name))
                                                recovery_task.set_name(f"watchdog-recovery-chat-{model_name}")
                                                recovery_task.add_done_callback(handle_background_task_result)
                                                record_active_request_error(request_id, stall_msg)
                                                stall_payload = {
                                                    "error": {
                                                        "message": stall_msg,
                                                        "type": "api_error",
                                                        "code": "upstream_timeout",
                                                    }
                                                }
                                                yield f"data: {json.dumps(stall_payload)}\n\n"
                                                return
                                        else:
                                            first_line = await _first_stream_line(aiter)

                                        async def _first_then_rest(_first=first_line, _aiter=aiter):
                                            if _first is not None:
                                                yield _first
                                            async for _line in _aiter:
                                                yield _line

                                        async for line in _first_then_rest():
                                            if _inflight is not None and _inflight.abort_event.is_set():
                                                record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                                                yield f"data: {json.dumps(_preempt_error_openai())}\n\n"
                                                return
                                            if line and line.startswith("data: "):
                                                try:
                                                    payload_str = line[6:].strip()
                                                    if payload_str and payload_str != "[DONE]":
                                                        payload_json = json.loads(payload_str)
                                                        choices = payload_json.get("choices")
                                                        if choices and isinstance(choices, list) and len(choices) > 0:
                                                            delta = choices[0].get("delta")
                                                            if delta:
                                                                update_active_request_progress(
                                                                    request_id,
                                                                    response_chunk=delta.get("content"),
                                                                    thinking_chunk=delta.get("reasoning_content")
                                                                    or delta.get("thinking"),
                                                                )
                                                except Exception:
                                                    pass
                                                yield f"{line}\n\n"
                                        return
                                except httpx.RequestError as exc:
                                    if _inflight is not None and _inflight.abort_event.is_set():
                                        record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                                        yield f"data: {json.dumps(_preempt_error_openai())}\n\n"
                                        return
                                    if stream_started or s_attempt == max_retries - 1:
                                        record_active_request_error(request_id, f"Upstream connection lost: {exc}")
                                        yield f"data: {json.dumps({'error': {'message': f'Upstream connection lost: {exc}', 'type': 'api_error', 'code': None}})}\n\n"
                                        if stream_started:
                                            # Mid-stream crash: stream is lost but kick off background
                                            # recovery now so the next request doesn't pay cold-start cost
                                            logger.warning(
                                                f"Mid-stream crash detected ({exc}). Triggering background server recovery..."
                                            )
                                            task = asyncio.create_task(_ensure_model_skip_swap(model_name))
                                            task.set_name(f"midstream-recovery-chat-{model_name}")
                                            task.add_done_callback(handle_background_task_result)
                                        return
                                    logger.warning(f"Connection lost during stream init: {exc}. Retrying recovery/load...")
                                    await ensure_model(model_name)
                                    await asyncio.sleep(2.0)
                        finally:
                            req_data = complete_active_request(request_id)
                            await _lease.release(complete_request=False)
                            p_toks = req_data.get("prompt_tokens", 0) if req_data else 0
                            c_toks = req_data.get("completion_tokens", 0) if req_data else 0
                            with suppress(BaseException):
                                await record_metrics(
                                    "/v1/chat/completions",
                                    (now_ns() - started_ns) / 1e6,
                                    prompt_tokens=p_toks,
                                    gen_tokens=c_toks,
                                )

                    stream_handed_off = True
                    return StreamingResponse(
                        stream_proxy(),
                        media_type="text/event-stream",
                        background=BackgroundTask(_lease.release),
                    )
                else:
                    try:
                        if inflight_entry and inflight_entry.abort_event.is_set():
                            record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                            complete_active_request(request_id)
                            _release_active_slot_sync(backend_model, request_id)
                            admitted = False
                            await _notify_active_lock_safe()
                            return JSONResponse(
                                status_code=503,
                                content=_preempt_error_openai(),
                                headers=_preempt_retry_after_headers(),
                            )
                        logger.info(
                            f"[V1-CHAT] Sending payload to llama-server (attempt {attempt}): model={backend_model}, stream=False | "
                            f"Origin: {getattr(request.state, 'request_source', 'unknown')}",
                            extra={
                                "request_id": request_id,
                                "request_source": getattr(request.state, "request_source", "unknown"),
                            },
                        )
                        post_task = asyncio.create_task(
                            client_httpx.post(
                                f"{engine_url_for_backend_model(backend_model)}/v1/chat/completions", json=body
                            )
                        )
                        watch_task: asyncio.Task | None = None
                        abort_task: asyncio.Task | None = None
                        if UPSTREAM_RESPONSE_TIMEOUT_S > 0:
                            # First-response watchdog: the engine accepted the request but never
                            # answered. Cancel the POST and fail (or retry) within the budget
                            # instead of parking the slot and the whole queue behind it forever.
                            watch_task = asyncio.create_task(asyncio.sleep(_first_answer_budget(body)))
                        wait_set: set[asyncio.Task] = {post_task}
                        if watch_task is not None:
                            wait_set.add(watch_task)
                        if inflight_entry is not None:
                            abort_task = asyncio.create_task(inflight_entry.abort_event.wait())
                            wait_set.add(abort_task)
                        done = await _first_of(wait_set)
                        if abort_task is not None and abort_task in done and not post_task.done():
                            if watch_task is not None:
                                watch_task.cancel()
                                with suppress(asyncio.CancelledError, Exception):
                                    await watch_task
                            post_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await post_task
                            abort_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await abort_task
                            record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                            complete_active_request(request_id)
                            _release_active_slot_sync(backend_model, request_id)
                            admitted = False
                            await _notify_active_lock_safe()
                            return JSONResponse(
                                status_code=503,
                                content=_preempt_error_openai(),
                                headers=_preempt_retry_after_headers(),
                            )
                        if watch_task is not None:
                            if watch_task in done and not post_task.done():
                                post_task.cancel()
                                with suppress(asyncio.CancelledError, Exception):
                                    await post_task
                                if abort_task is not None:
                                    abort_task.cancel()
                                    with suppress(asyncio.CancelledError, Exception):
                                        await abort_task
                                with suppress(asyncio.CancelledError, Exception):
                                    await watch_task
                                stall_msg = (
                                    f"Upstream llama-server sent no response within "
                                    f"{_first_answer_budget(body):.0f}s (first-response watchdog); "
                                    "the engine may be wedged"
                                )
                                if attempt < max_retries - 1:
                                    logger.warning(f"{stall_msg}. Retrying recovery/load...")
                                    await ensure_model(model_name)
                                    continue
                                logger.error(f"{stall_msg}; failing the request after {max_retries} attempts")
                                recovery_task = asyncio.create_task(_ensure_model_skip_swap(model_name))
                                recovery_task.set_name(f"watchdog-recovery-chat-{model_name}")
                                recovery_task.add_done_callback(handle_background_task_result)
                                await record_metrics("/v1/chat/completions", 0, error=True)
                                record_active_request_error(request_id, stall_msg)
                                complete_active_request(request_id, error=stall_msg)
                                return JSONResponse(
                                    status_code=503,
                                    content={
                                        "error": {
                                            "message": stall_msg,
                                            "type": "api_error",
                                            "code": "upstream_timeout",
                                        }
                                    },
                                    headers={"Retry-After": "5"},
                                )
                            watch_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await watch_task
                        if abort_task is not None:
                            abort_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await abort_task
                        resp = post_task.result()
                        if resp.status_code != 200:
                            err_msg = resp.text
                            if attempt < max_retries - 1 and resp.status_code in (502, 503, 504):
                                logger.warning(
                                    f"Upstream returned error status {resp.status_code}. Retrying recovery/load..."
                                )
                                await ensure_model(model_name)
                                continue
                            upstream_type = None
                            extra_fields = {}
                            try:
                                upstream_err = resp.json()
                                if "error" in upstream_err:
                                    err_obj = upstream_err["error"]
                                    upstream_type = err_obj.get("type")
                                    err_msg = err_obj.get("message", err_msg)
                                    for field in ("n_prompt_tokens", "n_ctx"):
                                        if field in err_obj:
                                            extra_fields[field] = err_obj[field]
                            except Exception:
                                pass
                            await log_request_model_error(
                                request,
                                model=model_name,
                                message=err_msg,
                                http_status=resp.status_code,
                                upstream_type=upstream_type,
                                extra=extra_fields if extra_fields else None,
                            )
                            await record_metrics("/v1/chat/completions", 0, error=True)
                            record_active_request_error(request_id, f"Upstream error {resp.status_code}: {err_msg}")
                            return JSONResponse(
                                status_code=resp.status_code,
                                content={
                                    "error": {
                                        "message": err_msg,
                                        "type": "invalid_request_error",
                                        "code": resp.status_code,
                                    }
                                },
                            )
                        data = resp.json()
                        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
                        gen_tokens = data.get("usage", {}).get("completion_tokens", 0)
                        try:
                            choices = data.get("choices", [])
                            if choices and len(choices) > 0:
                                message_obj = choices[0].get("message", {})
                                content_val = message_obj.get("content")
                                thinking_val = message_obj.get("reasoning_content") or message_obj.get("thinking")
                                complete_active_request(
                                    request_id,
                                    final_response=content_val,
                                    final_thinking=thinking_val,
                                    prompt_tokens=prompt_tokens,
                                    completion_tokens=gen_tokens,
                                )
                        except Exception:
                            pass
                        latency = (now_ns() - started_ns) / 1e6
                        await record_metrics("/v1/chat/completions", latency, prompt_tokens, gen_tokens)
                        return JSONResponse(data)
                    finally:
                        if admitted and backend_model:
                            _release_active_slot_sync(backend_model, request_id)
                            admitted = False
                            await _notify_active_lock_safe()
            except httpx.RequestError as exc:
                if attempt == max_retries - 1:
                    logger.error(
                        f"Chat completions proxy failed after {max_retries} attempts due to connection error: {exc}"
                    )
                    await record_metrics("/v1/chat/completions", 0, error=True)
                    _release_queued_sync(queued_backend)
                    queued_backend = None
                    await _notify_active_lock_safe()
                    complete_active_request(request_id, error=f"Upstream request failed: {exc}")
                    return JSONResponse(
                        status_code=502,
                        content={
                            "error": {
                                "message": f"Upstream request failed: {exc}",
                                "type": "api_error",
                                "code": "bad_gateway",
                            }
                        },
                    )
                logger.warning(
                    f"Connection lost during completions request: {exc}. Waiting for llama-server recovery..."
                )
                if not any(v > 0 for v in active_requests.values()):
                    old_client = client_httpx
                    client_httpx = new_router_client()
                    task = asyncio.create_task(old_client.aclose())
                    task.set_name("close-old-client-chat")
                    task.add_done_callback(handle_background_task_result)

                # Recover the engine the request was actually using. Main keeps
                # its original one-argument call shape.
                await _wait_or_restart_engine(engine_for_backend_model(backend_model), timeout=60.0)
                if queued_backend is None and model_name:
                    queued_backend = await mark_request_queued(model_name)
                await ensure_model(model_name)
    finally:
        if not stream_handed_off:
            complete_active_request(request_id)
            released = False
            if queued_backend:
                _release_queued_sync(queued_backend)
                queued_backend = None
                released = True
            if admitted and backend_model:
                _release_active_slot_sync(backend_model, request_id)
                admitted = False
                released = True
            if released:
                await _notify_active_lock_safe()


@app.post("/v1/completions")
async def openai_completions(request: Request):
    """OpenAI-compatible text completions. Proxies directly to llama-server."""
    global client_httpx
    body = await request.json()
    started_ns = now_ns()
    model_name = body.get("model", "")
    online_rejection = _online_model_rejection(model_name)
    if online_rejection is not None:
        return online_rejection
    backend_model = model_name
    stream = body.get("stream", False)
    request_id = getattr(request.state, "request_id", None)
    if not request_id or request_id == "N/A":
        import uuid

        request_id = str(uuid.uuid4())[:8]
    priority = resolve_request_priority(request, body)
    admit_ok, reject_reason = _check_queue_admission(priority)
    if not admit_ok:
        return _queue_rejected_response(reject_reason, openai_format=True)

    register_active_request(
        request_id,
        model_name,
        "openai_generate",
        body,
        request_source=getattr(request.state, "request_source", "unknown"),
        client_ip=get_client_ip(request),
    )
    queued_backend = None
    admitted = False
    stream_handed_off = False
    inflight_entry = None
    max_retries = 3
    is_keeper = is_prompt_keeper_request(request)
    try:
        queued_backend = await mark_request_queued(model_name)
        for attempt in range(max_retries):
            try:
                # Resolve model if provided (inside the retry loop!)
                if model_name:
                    try:
                        resolved = await ensure_model(model_name)
                        backend_model = resolved["backend_model"]
                        reservation: dict[str, Any] = {"activated": False, "backend_model": backend_model}
                        slot_ok = await wait_for_slot(
                            backend_model,
                            timeout=body.get("queue_timeout", 120.0),
                            model_name=model_name,
                            priority=priority,
                            queued_backend=queued_backend,
                            reservation=reservation,
                            is_prompt_keeper=is_keeper,
                            is_disconnected=request.is_disconnected,
                            request_id=request_id,
                            request_source=getattr(request.state, "request_source", "unknown"),
                        )
                        if not slot_ok:
                            _release_queued_sync(queued_backend)
                            queued_backend = None
                            await _notify_active_lock_safe()
                            complete_active_request(
                                request_id, error="No llama-server slots available within timeout (queue_timeout)"
                            )
                            return JSONResponse(
                                status_code=503,
                                content={
                                    "error": {
                                        "message": "No llama-server slots available within timeout",
                                        "type": "rate_limit_error",
                                        "param": "model",
                                        "code": "queue_timeout",
                                    }
                                },
                                headers={"Retry-After": "5"},
                            )
                        if reservation.get("activated"):
                            backend_model = reservation.get("backend_model") or backend_model
                            queued_backend = None
                        else:
                            await activate_queued_request(queued_backend, backend_model)
                            queued_backend = None
                        admitted = True
                        body["model"] = backend_model
                        use_own_lane(body, backend_model)
                        inflight_entry = register_inflight_request(
                            backend_model,
                            request_id,
                            priority,
                            getattr(request.state, "request_source", "unknown"),
                            endpoint_format="openai",
                            is_prompt_keeper=is_keeper,
                        )
                    except HTTPException as e:
                        # Client errors (like 404 Not Found) should fail immediately
                        _release_queued_sync(queued_backend)
                        queued_backend = None
                        await _notify_active_lock_safe()
                        complete_active_request(request_id, error=f"Model resolution failed: {e.detail}")
                        return JSONResponse(
                            status_code=e.status_code,
                            content={
                                "error": {
                                    "message": f"Model resolution failed: {e.detail}",
                                    "type": "invalid_request_error",
                                    "param": "model",
                                    "code": "model_not_found",
                                }
                            },
                        )
                if stream:
                    if await request.is_disconnected():
                        return Response(status_code=499)
                    if inflight_entry and inflight_entry.abort_event.is_set():
                        record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                        complete_active_request(request_id)
                        _release_active_slot_sync(backend_model, request_id)
                        admitted = False
                        await _notify_active_lock_safe()
                        return JSONResponse(
                            status_code=503,
                            content=_preempt_error_openai(),
                            headers=_preempt_retry_after_headers(),
                        )
                    _lease = _SlotLease(request_id, active_backend=backend_model if admitted else None)

                    async def stream_proxy(_bm=backend_model, _cl=client_httpx, _lease=_lease, _inflight=inflight_entry):
                        stream_started = False
                        try:
                            for s_attempt in range(max_retries):
                                try:
                                    async with _cl.stream(
                                        "POST", f"{engine_url_for_backend_model(_bm)}/v1/completions", json=body
                                    ) as resp:
                                        if _inflight is not None:
                                            _inflight.upstream_response = resp
                                            if _inflight.abort_event.is_set():
                                                await resp.aclose()
                                                if stream_started:
                                                    yield f"data: {json.dumps(_preempt_error_openai())}\n\n"
                                                return
                                        if resp.status_code != 200:
                                            err_body = await resp.aread()
                                            err_msg = err_body.decode(errors="ignore")
                                            if (
                                                s_attempt < max_retries - 1
                                                and resp.status_code >= 500
                                                and ("loading" in err_msg.lower() or resp.status_code in (502, 503, 504))
                                            ):
                                                logger.warning(
                                                    f"Upstream stream returned status {resp.status_code}. Retrying recovery/load..."
                                                )
                                                await ensure_model(model_name)
                                                continue
                                            record_active_request_error(
                                                request_id, f"Upstream error {resp.status_code}: {err_msg}"
                                            )
                                            yield f"data: {json.dumps({'error': {'message': err_msg, 'type': 'invalid_request_error', 'code': resp.status_code}})}\n\n"
                                            return

                                        stream_started = True
                                        if _inflight is not None:
                                            _inflight.stream_started = True
                                        async for line in resp.aiter_lines():
                                            if _inflight is not None and _inflight.abort_event.is_set():
                                                record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                                                yield f"data: {json.dumps(_preempt_error_openai())}\n\n"
                                                return
                                            if line and line.startswith("data: "):
                                                try:
                                                    payload_str = line[6:].strip()
                                                    if payload_str and payload_str != "[DONE]":
                                                        payload_json = json.loads(payload_str)
                                                        choices = payload_json.get("choices")
                                                        if choices and isinstance(choices, list) and len(choices) > 0:
                                                            text_val = choices[0].get("text")
                                                            thinking_val = choices[0].get("thinking") or choices[0].get(
                                                                "reasoning_content"
                                                            )
                                                            update_active_request_progress(
                                                                request_id,
                                                                response_chunk=text_val,
                                                                thinking_chunk=thinking_val,
                                                            )
                                                except Exception:
                                                    pass
                                                yield f"{line}\n\n"
                                        return
                                except httpx.RequestError as exc:
                                    if _inflight is not None and _inflight.abort_event.is_set():
                                        record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                                        yield f"data: {json.dumps(_preempt_error_openai())}\n\n"
                                        return
                                    if stream_started or s_attempt == max_retries - 1:
                                        record_active_request_error(request_id, f"Upstream connection lost: {exc}")
                                        yield f"data: {json.dumps({'error': {'message': f'Upstream connection lost: {exc}', 'type': 'api_error', 'code': None}})}\n\n"
                                        if stream_started:
                                            logger.warning(
                                                f"Mid-stream crash detected ({exc}). Triggering background server recovery..."
                                            )
                                            task = asyncio.create_task(_ensure_model_skip_swap(model_name))
                                            task.set_name(f"midstream-recovery-completions-{model_name}")
                                            task.add_done_callback(handle_background_task_result)
                                        return
                                    logger.warning(f"Connection lost during stream init: {exc}. Retrying recovery/load...")
                                    await ensure_model(model_name)
                                    await asyncio.sleep(2.0)
                        finally:
                            req_data = complete_active_request(request_id)
                            await _lease.release(complete_request=False)
                            p_toks = req_data.get("prompt_tokens", 0) if req_data else 0
                            c_toks = req_data.get("completion_tokens", 0) if req_data else 0
                            with suppress(BaseException):
                                await record_metrics(
                                    "/v1/completions",
                                    (now_ns() - started_ns) / 1e6,
                                    prompt_tokens=p_toks,
                                    gen_tokens=c_toks,
                                )

                    stream_handed_off = True
                    return StreamingResponse(
                        stream_proxy(),
                        media_type="text/event-stream",
                        background=BackgroundTask(_lease.release),
                    )
                else:
                    try:
                        if inflight_entry and inflight_entry.abort_event.is_set():
                            record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                            complete_active_request(request_id)
                            _release_active_slot_sync(backend_model, request_id)
                            admitted = False
                            await _notify_active_lock_safe()
                            return JSONResponse(
                                status_code=503,
                                content=_preempt_error_openai(),
                                headers=_preempt_retry_after_headers(),
                            )
                        post_task = asyncio.create_task(
                            client_httpx.post(
                                f"{engine_url_for_backend_model(backend_model)}/v1/completions", json=body
                            )
                        )
                        if inflight_entry is not None:
                            abort_task = asyncio.create_task(inflight_entry.abort_event.wait())
                            done = await _first_of({post_task, abort_task})
                            if abort_task in done and not post_task.done():
                                post_task.cancel()
                                with suppress(asyncio.CancelledError, Exception):
                                    await post_task
                                abort_task.cancel()
                                with suppress(asyncio.CancelledError, Exception):
                                    await abort_task
                                record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                                complete_active_request(request_id)
                                _release_active_slot_sync(backend_model, request_id)
                                admitted = False
                                await _notify_active_lock_safe()
                                return JSONResponse(
                                    status_code=503,
                                    content=_preempt_error_openai(),
                                    headers=_preempt_retry_after_headers(),
                                )
                            abort_task.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await abort_task
                            resp = post_task.result()
                        else:
                            resp = await post_task
                        if resp.status_code != 200:
                            err_msg = resp.text
                            if attempt < max_retries - 1 and resp.status_code in (502, 503, 504):
                                logger.warning(
                                    f"Upstream returned error status {resp.status_code}. Retrying recovery/load..."
                                )
                                await ensure_model(model_name)
                                continue
                            try:
                                upstream_err = resp.json()
                                if "error" in upstream_err:
                                    err_msg = upstream_err["error"].get("message", err_msg)
                            except Exception:
                                pass
                            await record_metrics("/v1/completions", 0, error=True)
                            record_active_request_error(request_id, f"Upstream error {resp.status_code}: {err_msg}")
                            return JSONResponse(
                                status_code=resp.status_code,
                                content={
                                    "error": {
                                        "message": err_msg,
                                        "type": "invalid_request_error",
                                        "code": resp.status_code,
                                    }
                                },
                            )
                        data = resp.json()
                        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
                        gen_tokens = data.get("usage", {}).get("completion_tokens", 0)
                        try:
                            choices = data.get("choices", [])
                            if choices and len(choices) > 0:
                                content_val = choices[0].get("text")
                                thinking_val = choices[0].get("thinking") or choices[0].get("reasoning_content")
                                complete_active_request(
                                    request_id,
                                    final_response=content_val,
                                    final_thinking=thinking_val,
                                    prompt_tokens=prompt_tokens,
                                    completion_tokens=gen_tokens,
                                )
                        except Exception:
                            pass
                        latency = (now_ns() - started_ns) / 1e6
                        await record_metrics("/v1/completions", latency, prompt_tokens, gen_tokens)
                        return JSONResponse(data)
                    finally:
                        if admitted and backend_model:
                            _release_active_slot_sync(backend_model, request_id)
                            admitted = False
                            await _notify_active_lock_safe()
            except httpx.RequestError as exc:
                if attempt == max_retries - 1:
                    logger.error(f"Completions proxy failed after {max_retries} attempts due to connection error: {exc}")
                    await record_metrics("/v1/completions", 0, error=True)
                    _release_queued_sync(queued_backend)
                    queued_backend = None
                    await _notify_active_lock_safe()
                    complete_active_request(request_id, error=f"Upstream request failed: {exc}")
                    return JSONResponse(
                        status_code=502,
                        content={
                            "error": {
                                "message": f"Upstream request failed: {exc}",
                                "type": "api_error",
                                "code": "bad_gateway",
                            }
                        },
                    )
                logger.warning(
                    f"Connection lost during completions request: {exc}. Waiting for llama-server recovery..."
                )
                if not any(v > 0 for v in active_requests.values()):
                    old_client = client_httpx
                    client_httpx = new_router_client()
                    task = asyncio.create_task(old_client.aclose())
                    task.set_name("close-old-client-completions")
                    task.add_done_callback(handle_background_task_result)

                # Recover the engine the request was actually using. Main keeps
                # its original one-argument call shape.
                await _wait_or_restart_engine(engine_for_backend_model(backend_model), timeout=60.0)
                if queued_backend is None and model_name:
                    queued_backend = await mark_request_queued(model_name)
                await ensure_model(model_name)
    finally:
        if not stream_handed_off:
            complete_active_request(request_id)
            released = False
            if queued_backend:
                _release_queued_sync(queued_backend)
                queued_backend = None
                released = True
            if admitted and backend_model:
                _release_active_slot_sync(backend_model, request_id)
                admitted = False
                released = True
            if released:
                await _notify_active_lock_safe()


@app.post("/v1/embeddings")
async def openai_embeddings(request: Request):
    """OpenAI-compatible embeddings with the same local slot admission as chat."""
    body = await request.json()
    started_ns = now_ns()
    model_name = body.get("model", "")
    online_rejection = _online_model_rejection(model_name)
    if online_rejection is not None:
        return online_rejection

    priority = resolve_request_priority(request, body)
    admit_ok, reject_reason = _check_queue_admission(priority)
    if not admit_ok:
        return _queue_rejected_response(reject_reason, openai_format=True)

    queued_backend = await mark_request_queued(model_name)
    backend_model = None
    admitted = False
    try:
        if model_name:
            try:
                resolved = await ensure_model(model_name)
                backend_model = resolved["backend_model"]
                body["model"] = backend_model
            except HTTPException as e:
                return JSONResponse(
                    status_code=e.status_code,
                    content={
                        "error": {
                            "message": f"Model resolution failed: {e.detail}",
                            "type": "invalid_request_error",
                            "param": "model",
                            "code": "model_not_found",
                        }
                    },
                )
            reservation: dict[str, Any] = {"activated": False, "backend_model": backend_model}
            if not await wait_for_slot(
                backend_model,
                timeout=body.get("queue_timeout", 120.0),
                model_name=model_name,
                priority=priority,
                queued_backend=queued_backend,
                reservation=reservation,
                is_disconnected=request.is_disconnected,
            ):
                _release_queued_sync(queued_backend)
                queued_backend = None
                await _notify_active_lock_safe()
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "message": "No llama-server slots available within timeout",
                            "type": "rate_limit_error",
                            "code": "queue_timeout",
                        }
                    },
                    headers={"Retry-After": "5"},
                )
            if reservation.get("activated"):
                backend_model = reservation.get("backend_model") or backend_model
                body["model"] = backend_model
                queued_backend = None
            else:
                await activate_queued_request(queued_backend, backend_model)
                queued_backend = None
            admitted = True

        try:
            resp = await client_httpx.post(
                f"{engine_url_for_backend_model(backend_model)}/v1/embeddings", json=body
            )
            if resp.status_code != 200:
                err_msg = resp.text
                try:
                    upstream_err = resp.json()
                    if "error" in upstream_err:
                        err_msg = upstream_err["error"].get("message", err_msg)
                except Exception:
                    pass
                await record_metrics("/v1/embeddings", 0, error=True)
                return JSONResponse(
                    status_code=resp.status_code,
                    content={
                        "error": {
                            "message": err_msg,
                            "type": "invalid_request_error",
                            "code": resp.status_code,
                        }
                    },
                )
            data = resp.json()
            latency = (now_ns() - started_ns) / 1e6
            prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
            await record_metrics("/v1/embeddings", latency, prompt_tokens)
            return JSONResponse(data)
        except httpx.TimeoutException:
            await record_metrics("/v1/embeddings", 0, error=True)
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "message": "Upstream llama-server timed out",
                        "type": "api_error",
                        "code": "timeout",
                    }
                },
            )
        except httpx.RequestError as e:
            await record_metrics("/v1/embeddings", 0, error=True)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": f"Upstream request failed: {e}",
                        "type": "api_error",
                        "code": "bad_gateway",
                    }
                },
            )
    finally:
        released = False
        if queued_backend:
            _release_queued_sync(queued_backend)
            released = True
        if backend_model and admitted:
            _release_active_slot_sync(backend_model)
            released = True
        if released:
            await _notify_active_lock_safe()


# Global state for VRAM tracking
active_llama_model: str | None = None
active_sd_model: str | None = None
vram_monitoring_lock = asyncio.Lock()

active_sd_requests = 0
active_sd_requests_lock = asyncio.Condition()
client_sd_httpx: httpx.AsyncClient | None = None
backend_swap_lock = asyncio.Lock()


async def is_container_running(name: str) -> bool:
    """Checks if a Docker container is currently in the running state."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "inspect",
            "-f",
            "{{.State.Running}}",
            name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            return stdout.decode().strip().lower() == "true"
    except Exception:
        pass
    return True  # Fallback to True to avoid aborting prematurely on docker API issues


async def sd_vram_poll_loop() -> None:
    """Periodically poll both llama-server and sd-server to track loaded models in VRAM."""
    global active_llama_model, active_sd_model
    while True:
        try:
            # Piggyback the rolling CPU sample on this existing 5 s loop so
            # psutil.cpu_percent(interval=None) stays meaningful without a
            # second periodic task.
            note_cpu_sample()

            # 1. Poll llama-server
            if client_httpx:
                try:
                    resp = await client_httpx.get(ROUTER_MODELS_URL, timeout=1.0)
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        loaded = [m for m in data if router_entry_status(m) in ("loaded", "loading")]
                        async with vram_monitoring_lock:
                            active_llama_model = loaded[0].get("id") if loaded else None
                except Exception:
                    async with vram_monitoring_lock:
                        active_llama_model = None

            # 2. Poll sd-server
            sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
            try:
                if client_sd_httpx:
                    resp = await client_sd_httpx.get(f"{sd_url}/v1/models", timeout=1.0)
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        async with vram_monitoring_lock:
                            active_sd_model = data[0].get("id") if data else None
                    else:
                        async with vram_monitoring_lock:
                            active_sd_model = None
                else:
                    async with vram_monitoring_lock:
                        active_sd_model = None
            except Exception:
                async with vram_monitoring_lock:
                    active_sd_model = None

        except Exception as e:
            logger.debug(f"Error in SD VRAM poll loop: {e}")
        await asyncio.sleep(5.0)


# ---------------------------------------------------------------------------
# Native stable-diffusion.cpp parameters
#
# sd-server's OpenAI-compatible routes read only `prompt`, `n`, `size`,
# `output_format` and `output_compression` from the request. Every quality
# control - steps, CFG, seed, sampler, scheduler, negative prompt, denoise
# strength, diffusion cache, highres fix - reaches the sampler ONLY through an
# `<sd_cpp_extra_args>` JSON block embedded in the prompt, which the server
# parses and strips before generating. Sent as plain JSON fields they are
# silently dropped: the request succeeds and the settings do nothing.
#
# So we keep accepting the OpenAI-shaped fields callers already send and
# translate them into the native schema here, at the one place that talks to
# sd-server.
# ---------------------------------------------------------------------------

_SD_EXTRA_ARGS_RE = re.compile(r"<sd_cpp_extra_args>(.*?)</sd_cpp_extra_args>", re.DOTALL)

# Request field -> path in the native sdcpp schema.
_SD_NATIVE_PARAM_PATHS: dict[str, tuple[str, ...]] = {
    "negative_prompt": ("negative_prompt",),
    "seed": ("seed",),
    "clip_skip": ("clip_skip",),
    "strength": ("strength",),
    "batch_count": ("batch_count",),
    "steps": ("sample_params", "sample_steps"),
    "sample_steps": ("sample_params", "sample_steps"),
    "sampler": ("sample_params", "sample_method"),
    "sample_method": ("sample_params", "sample_method"),
    "scheduler": ("sample_params", "scheduler"),
    "eta": ("sample_params", "eta"),
    "guidance": ("sample_params", "guidance", "txt_cfg"),
    "cfg_scale": ("sample_params", "guidance", "txt_cfg"),
    "img_cfg": ("sample_params", "guidance", "img_cfg"),
    "distilled_guidance": ("sample_params", "guidance", "distilled_guidance"),
    "cache_mode": ("cache_mode",),
    "cache_option": ("cache_option",),
    "hires_enabled": ("hires", "enabled"),
    "hires_upscaler": ("hires", "upscaler"),
    "hires_scale": ("hires", "scale"),
    "hires_steps": ("hires", "steps"),
    "hires_denoising_strength": ("hires", "denoising_strength"),
}

_SD_NUMERIC_PARAMS = {
    "seed": int,
    "clip_skip": int,
    "strength": float,
    "batch_count": int,
    "steps": int,
    "sample_steps": int,
    "eta": float,
    "guidance": float,
    "cfg_scale": float,
    "img_cfg": float,
    "distilled_guidance": float,
    "hires_scale": float,
    "hires_steps": int,
    "hires_denoising_strength": float,
}

_SD_BOOL_PARAMS = {"hires_enabled"}


def _coerce_sd_param(key: str, value: Any) -> Any:
    """Coerce a request value to the type the native schema expects, or None to skip it."""
    if value is None or value == "":
        return None
    if key in _SD_BOOL_PARAMS:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    caster = _SD_NUMERIC_PARAMS.get(key)
    if caster is None:
        return value
    try:
        # Numbers arrive as strings from multipart form data.
        coerced = caster(float(value))
    except (TypeError, ValueError):
        return None
    # A negative seed means "random", which is also the server default: leaving
    # it out keeps the request minimal instead of pinning a nonsense seed.
    if key == "seed" and coerced < 0:
        return None
    return coerced


def _nest(target: dict, path: tuple[str, ...], value: Any) -> None:
    for segment in path[:-1]:
        target = target.setdefault(segment, {})
    target[path[-1]] = value


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base; override wins on conflicts."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _flatten_sd_native_params(prompt: str, native: dict) -> tuple[dict, str]:
    """Legacy path: native params as flat form fields, plus the prompt with any
    caller-supplied block removed.

    Only used against an sd-server build that predates <sd_cpp_extra_args> on the
    OpenAI-compatible routes, where the tag would otherwise reach the text encoder.
    """
    match = _SD_EXTRA_ARGS_RE.search(prompt or "")
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                native = _deep_merge(native, parsed)
        except ValueError:
            logger.warning("Ignoring malformed sd_cpp_extra_args block: %s", match.group(1)[:200])
        prompt = _SD_EXTRA_ARGS_RE.sub("", prompt).strip()
    flat: dict[str, Any] = {}
    for key, value in native.items():
        if key == "sample_params" and isinstance(value, dict):
            if "sample_steps" in value:
                flat["steps"] = value["sample_steps"]
            if "sample_method" in value:
                flat["sample_method"] = value["sample_method"]
            if "scheduler" in value:
                flat["scheduler"] = value["scheduler"]
            guidance = value.get("guidance")
            if isinstance(guidance, dict) and "txt_cfg" in guidance:
                flat["cfg_scale"] = guidance["txt_cfg"]
        elif not isinstance(value, dict):
            flat[key] = value
    return flat, prompt


def extract_sd_native_params(source: dict) -> dict:
    """Pull native sd.cpp parameters out of an OpenAI-shaped request body."""
    native: dict[str, Any] = {}
    for key, path in _SD_NATIVE_PARAM_PATHS.items():
        if key not in source:
            continue
        value = _coerce_sd_param(key, source[key])
        if value is None:
            continue
        _nest(native, path, value)
    return native


def apply_sd_native_params(prompt: str, native: dict) -> str:
    """Return the prompt carrying `native` inside its <sd_cpp_extra_args> block.

    A block the caller already embedded is preserved and wins on conflicts, so
    an explicit native request is never overwritten by a translated field.
    """
    prompt = prompt or ""
    match = _SD_EXTRA_ARGS_RE.search(prompt)
    existing: dict = {}
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                existing = parsed
        except ValueError:
            logger.warning("Ignoring malformed sd_cpp_extra_args block: %s", match.group(1)[:200])
        prompt = _SD_EXTRA_ARGS_RE.sub("", prompt).strip()
    merged = _deep_merge(native, existing)
    if not merged:
        return prompt
    return f"{prompt}<sd_cpp_extra_args>{json.dumps(merged, separators=(',', ':'))}</sd_cpp_extra_args>"


def validate_sd_parameters(payload: dict[str, Any]) -> tuple[bool, str | None]:
    """Validates the input parameters for Stable Diffusion image generation."""
    size = payload.get("size", "512x512")
    if not isinstance(size, str) or "x" not in size:
        return False, f"Malformed size parameter: {size!r}. Expected format WIDTHxHEIGHT."
    try:
        w, h = map(int, size.split("x"))
        if w > 2048 or h > 2048 or w <= 0 or h <= 0:
            return (
                False,
                f"Invalid image size {size}. Maximum supported resolution is 2048x2048.",
            )
    except ValueError:
        return False, f"Malformed size parameter: {size}."

    n = payload.get("n", 1)
    if not isinstance(n, int) or n < 1 or n > 4:
        return False, f"Invalid 'n' parameter: {n}. Must be between 1 and 4."

    steps = payload.get("steps")
    if steps is not None:
        try:
            steps_val = int(steps)
            if steps_val <= 0 or steps_val > 150:
                return False, f"Invalid 'steps' parameter: {steps}. Must be between 1 and 150."
        except ValueError:
            return False, f"Malformed steps parameter: {steps}."

    return True, None


# Models trained to finish in a few steps, without the second calculation that guidance costs.
_FEW_STEP_MODEL = re.compile(r"rapid|turbo|lightning|distill|schnell|hyper", re.IGNORECASE)
_VIDEO_MODEL_HINT = re.compile(r"ltx|wan|cogvideo|hunyuan|mochi|svd|video", re.IGNORECASE)


def default_video_model() -> str:
    """The video model for a caller that names none.

    ``DEFAULT_VIDEO_MODEL`` when it is installed; otherwise an installed video model
    (preferring distilled/few-step models like LTX-2.5 distilled), falling back to
    ``default_image_model()`` only when no video model is installed.
    """
    all_names = [name for name, _blob, _meta in iter_all_sd_models()]
    wanted = public_model_name(os.getenv("DEFAULT_VIDEO_MODEL", "").strip()).lower()
    video_names = [name for name in all_names if _VIDEO_MODEL_HINT.search(name) or (wanted and public_model_name(name).lower() == wanted)]
    if video_names:
        video_names.sort(key=lambda name: (public_model_name(name).lower() != wanted, not _FEW_STEP_MODEL.search(name)))
        return video_names[0]
    return default_image_model()


def _normalize_media_data_url(value: Any, default_mime: str = "image/png") -> str:
    """Ensure base64 media strings carry a data: URL prefix for sd-server."""
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith(("data:", "http://", "https://")):
        return text
    mime = default_mime
    if default_mime.startswith("image/"):
        if text.startswith("/9j/"):
            mime = "image/jpeg"
        elif text.startswith("iVBOR"):
            mime = "image/png"
        elif text.startswith("R0lG"):
            mime = "image/gif"
        elif text.startswith("UklGR"):
            mime = "image/webp"
    return f"data:{mime};base64,{text}"


def _parse_size_wh(size: Any, default_w: int = 512, default_h: int = 512) -> tuple[int, int]:
    """Parse 'WxH' size strings into integer (width, height)."""
    text = str(size or "").strip().lower()
    if "x" in text:
        parts = text.split("x", 1)
        try:
            w, h = int(parts[0].strip()), int(parts[1].strip())
            if w > 0 and h > 0:
                return w, h
        except ValueError:
            pass
    return default_w, default_h


def default_image_model(edit: bool = False) -> str:
    """The picture model for a caller that names none.

    ``DEFAULT_IMAGE_MODEL`` when it is installed; otherwise a few-step model, which draws
    in a fraction of the time, otherwise the first one there is. An edit needs a model that
    reads the picture it is given.
    """
    names = [name for name, _blob, _meta in iter_all_sd_models() if not edit or _is_reference_model(name)]
    wanted = public_model_name(os.getenv("DEFAULT_IMAGE_MODEL", "").strip()).lower()
    names.sort(key=lambda name: (public_model_name(name).lower() != wanted, not _FEW_STEP_MODEL.search(name)))
    if not names:
        raise HTTPException(
            status_code=404, detail=f"No {'picture editing' if edit else 'picture'} model is installed."
        )
    return names[0]


def image_model_defaults(model_name: str) -> dict[str, Any]:
    """The step count and guidance that suit this model, for whatever a caller leaves open.

    A model's own profile (``image_defaults``) comes first. Otherwise the name tells whether it
    needs a few steps or many: the engine's own answer (20 steps with strong guidance) takes a
    few-step model several times longer and spoils its picture.
    """
    defaults: dict[str, Any] = (
        {"steps": 6, "cfg_scale": 1.0} if _FEW_STEP_MODEL.search(model_name or "") else {"steps": 20, "cfg_scale": 2.5}
    )
    path = find_local_model_file(model_name)
    own = get_model_profile(path).get("image_defaults") if path else None
    if isinstance(own, dict):
        defaults.update({key: value for key, value in own.items() if key in _SD_NATIVE_PARAM_PATHS})
    return defaults


def fill_image_defaults(data: dict[str, Any], model_name: str, as_text: bool = False) -> None:
    """Fill in what the caller left open. Two names for the same setting count as one."""
    given = {_SD_NATIVE_PARAM_PATHS[k] for k, v in data.items() if k in _SD_NATIVE_PARAM_PATHS and v not in (None, "")}
    if "<sd_cpp_extra_args>" in str(data.get("prompt") or ""):
        return  # The caller speaks the engine's own language and has said it all.
    for key, value in image_model_defaults(model_name).items():
        if _SD_NATIVE_PARAM_PATHS[key] not in given:
            data[key] = str(value) if as_text else value


def image_model_loras(model_name: str) -> list[str]:
    """The names of the LoRAs a model always draws with."""
    path = find_local_model_file(model_name)
    own = get_model_profile(path).get("image_loras") if path else None
    return [str(name).partition(":")[0] for name in own or []]


def lora_folder() -> Path:
    return Path(ROUTER_MODELS_DIR) / "companions" / "lora"


def settle_loras(
    data: dict[str, Any], model_name: str, as_text: bool = False, is_video: bool = False, is_beloved: bool = False
) -> list[dict[str, Any]]:
    """Take ``lora`` out of a request and return it in the engine's words.

    The model's own ones (``image_loras`` in its profile) join in, unless the request says
    ``none``. What a LoRA needs, such as fewer steps, fills in what the caller left open, so
    call this before ``fill_image_defaults``. For video, image-only defaults are never injected
    into the request so video sampling is not corrupted, and only ``video: true`` LoRAs (and
    beloved ones when the request is marked Beloved-origin) are allowed.
    """
    asked = data.pop("lora", None)
    if isinstance(asked, str) and asked.strip().lower() == "none":
        return []
    path = find_local_model_file(model_name)
    own = get_model_profile(path).get("image_loras") if path else None
    there = {lora["name"] for lora in image_loras.installed(lora_folder())} if own else set()
    chosen = {
        lora["name"]: lora
        for wish in ([name for name in own or [] if str(name).partition(":")[0] in there], asked)
        for lora in image_loras.choose(wish, lora_folder(), model_name, is_video=is_video, is_beloved=is_beloved)
    }
    for lora in chosen.values():
        words = lora["words"].strip()
        prompt = str(data.get("prompt") or "")
        if words and not prompt.lower().startswith(words.lower()):
            data["prompt"] = f"{words} {prompt}".strip()
        given = {
            _SD_NATIVE_PARAM_PATHS[k] for k, v in data.items() if k in _SD_NATIVE_PARAM_PATHS and v not in (None, "")
        }
        # Image-only defaults (steps, cfg_scale) must never corrupt video sampling.
        if not is_video:
            for key, value in lora["image_defaults"].items():
                if key in _SD_NATIVE_PARAM_PATHS and _SD_NATIVE_PARAM_PATHS[key] not in given:
                    data[key] = str(value) if as_text else value
    return image_loras.for_the_engine([lora for lora in chosen.values() if lora["strength"]])


def start_edit_from_scratch(data: dict[str, Any], model_name: str) -> None:
    """Let an instruction model draw the edit new instead of painting over the photo.

    The engine always uses the first photo as the starting picture and leaves a
    quarter of it standing unless told otherwise. A model that reads the photo as a
    reference does not need that, and it kept the old light, faces and shapes in
    place: "make it night" stayed day. A strength the caller chose is respected.
    """
    if not _is_reference_model(model_name) or "<sd_cpp_extra_args>" in str(data.get("prompt") or ""):
        return
    if data.get("strength") in (None, ""):
        data["strength"] = "1.0"


_PICTURE_NAME_RE = re.compile(r"<image ?([1-9])>|\b(?:image|photo) ([1-9])\b", re.IGNORECASE)


def name_pictures_like_the_model(prompt: str, model_name: str, count: int) -> str:
    """Call the photos what the model was taught to call them: "Picture 1", "Picture 2"."""
    if _model_family(model_name) != "qwen-image" or not _is_reference_model(model_name):
        return prompt

    def named(match: re.Match[str]) -> str:
        number = int(match.group(1) or match.group(2))
        return f"Picture {number}" if number <= count else match.group(0)

    return _PICTURE_NAME_RE.sub(named, prompt)


def picture_dimensions(content: bytes) -> tuple[int, int] | None:
    """Width and height from the first bytes of a PNG, JPEG or WebP file."""
    if content[:8] == b"\x89PNG\r\n\x1a\n" and len(content) >= 24:
        return int.from_bytes(content[16:20], "big"), int.from_bytes(content[20:24], "big")
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP" and len(content) >= 30:
        kind = content[12:16]
        if kind == b"VP8X":
            return int.from_bytes(content[24:27], "little") + 1, int.from_bytes(content[27:30], "little") + 1
        if kind == b"VP8L":
            bits = int.from_bytes(content[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        return int.from_bytes(content[26:28], "little") & 0x3FFF, int.from_bytes(content[28:30], "little") & 0x3FFF
    if content[:2] == b"\xff\xd8":
        at = 2
        while at + 9 < len(content) and content[at] == 0xFF:
            marker = content[at + 1]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = (int.from_bytes(content[at + i : at + i + 2], "big") for i in (5, 7))
                return width, height
            at += 2 + int.from_bytes(content[at + 2 : at + 4], "big")
    return None


def size_like_the_photo(data: bytes) -> str:
    """About one megapixel in the photo's own shape; both sides multiples of 32.

    The shape has to match closely: the engine crops and enlarges the photo to the size asked for, so
    a small difference already moves everything in the picture, and the model then redraws it.
    """
    width, height = picture_dimensions(data) or (1024, 1024)
    shape = min(4.0, max(0.25, width / height))
    target = 1024 * 1024
    best = (1024, 1024)
    best_score = float("inf")
    for w in range(512, 2049, 32):
        for h in {int(w / shape // 32) * 32, int(w / shape // 32 + 1) * 32}:
            if h <= 0 or not 0.8 * target <= w * h <= 1.15 * target:
                continue
            score = abs(math.log(w / h / shape)) + 0.02 * abs(math.log(w * h / target))
            if score < best_score:
                best, best_score = (w, h), score
    return f"{best[0]}x{best[1]}"


# sd-server prefers `image[]` for multi-image edits and still accepts legacy
# `image` for a single file (examples/server/api.md).
_MAX_EDIT_IMAGES = 4
_MAX_EDIT_FILE_BYTES = 32 * 1024 * 1024
_MAX_EDIT_TOTAL_BYTES = 128 * 1024 * 1024
_IMAGE_ROLE_PREFIX = "image__"
# Canonical reference roles, and the words people actually type for them.
#
# ``base`` is the photo being edited. It is an alias of ``scene`` because that
# is what the role meant before photo edits existed, and the Qwen instruction
# models use ``scene`` to mean "the picture to work from". ``outfit`` and
# ``hair`` are here because those are the changes people ask for by name;
# sending an outfit photo as "person" and hoping the model infers the wardrobe
# is exactly the kind of guess that makes a feature feel broken.
_REFERENCE_ROLE_ALIASES = {
    "background": "scene",
    "backdrop": "scene",
    "place": "scene",
    "scene": "scene",
    "base": "scene",
    "photo": "scene",
    "source": "scene",
    "person": "person",
    "people": "person",
    "face": "face",
    "faces": "face",
    "identity": "face",
    "outfit": "outfit",
    "clothing": "outfit",
    "wardrobe": "outfit",
    "costume": "outfit",
    "hair": "hair",
    "hairstyle": "hair",
    "haircut": "hair",
    "style": "style",
    "pose": "style",
    "lighting": "style",
    "object": "object",
    "prop": "object",
}

# The roles a caller may attach as a *reference* (i.e. not the base photo).
# "scene" is the base role, so it is deliberately absent from this set.
_REFERENCE_ONLY_ROLES = frozenset({"face", "person", "outfit", "hair", "style", "object"})


def _canonical_reference_role(role: Any) -> str | None:
    if not isinstance(role, str):
        return None
    return _REFERENCE_ROLE_ALIASES.get(role.strip().lower())


def _edit_image_role(key: Any) -> str | None:
    if not isinstance(key, str):
        return None
    if key.startswith(_IMAGE_ROLE_PREFIX):
        raw_role = key[len(_IMAGE_ROLE_PREFIX) :]
        if raw_role.endswith("[]"):
            raw_role = raw_role[:-2]
        return _canonical_reference_role(raw_role) or raw_role
    base = key[:-2] if key.endswith("[]") else key
    if base in ("image", "images"):
        return ""
    return None


def normalize_edit_image_parts(files: list, reference_roles: list[str] | None = None) -> list:
    """Re-key multipart image parts for sd-server's edits API.

    Single image -> ``image``; multiple -> repeated ``image[]`` parts so
    Qwen-Image-Edit multi-image instructions (face swap, merge) reach the
    engine. Named ``image__role`` parts can be ordered by ``reference_roles``.
    Non-image parts (mask, etc.) keep their original field names.
    """
    image_parts: list = []
    others: list = []
    for key, part in files:
        if _edit_image_role(key) is not None:
            image_parts.append((key, part))
        else:
            others.append((key, part))
    if not image_parts:
        return others
    if reference_roles:
        ordered_parts: list[tuple[str, Any]] = []
        remaining = list(image_parts)
        for role in reference_roles:
            for image_key, part in list(remaining):
                if _edit_image_role(image_key) == role:
                    ordered_parts.append((image_key, part))
                    remaining.remove((image_key, part))
        image_parts = ordered_parts + remaining
    parts = [part for _key, part in image_parts]
    rebuilt = [("image", parts[0])] if len(parts) == 1 else [("image[]", part) for part in parts]
    return rebuilt + others


async def put_the_face_in_place(files: list) -> tuple[list, tuple[bytes, bytes]]:
    """The first photo with the face of the second one in it, as the only picture to edit; and both photos."""
    pictures = [part[1] for key, part in files if key in ("image", "image[]")]
    rest = [(key, part) for key, part in files if key not in ("image", "image[]")]
    try:
        # Loaded on first use: only this change needs the picture libraries.
        import face_swap
    except ImportError as exc:
        logger.error("face swap: %s", exc)
        raise HTTPException(status_code=503, detail="Swapping a face needs the picture server to be rebuilt.") from exc
    try:
        placed = await asyncio.to_thread(face_swap.place_face, pictures[0], pictures[1])
    except face_swap.NoFaceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        logger.warning("face swap: unreadable photo: %r", exc)
        raise HTTPException(status_code=400, detail="One of the two photos could not be read.") from exc
    return [("image", ("photo.png", placed, "image/png")), *rest], (pictures[1], pictures[0])


_ABOUT_THE_PHOTOS_RE = re.compile(r"\b(photo|image|picture|first|second|swap|<image)", re.IGNORECASE)


_DRAWN_FACE_ABOUT = (
    "Draws the face of the second photo into the first one, in its light and with its pose. Glasses stay on. The "
    "hair, the clothes and the background are not touched. A wish such as \"with a smile\" may be added."
)


def face_drawing_model() -> tuple[str, str] | None:
    """The model and the LoRA that draw a swapped face, when both are installed."""
    names = [name for name, _blob, _meta in iter_all_sd_models() if _is_reference_model(name)]
    for lora in image_loras.installed(lora_folder()):
        if lora["change"] == "edit.face":
            for name in names:
                if image_loras.fits(lora, name):
                    return name, lora["name"]
    return None


async def prepare_the_swap(files: list) -> Any:
    """What the engine needs to draw the face of the second photo into the first (``face_swap.FaceSwap``)."""
    pictures = [part[1] for key, part in files if key in ("image", "image[]")]
    try:
        import face_swap
    except ImportError as exc:
        logger.error("face swap: %s", exc)
        raise HTTPException(status_code=503, detail="Swapping a face needs the picture server to be rebuilt.") from exc
    try:
        return await asyncio.to_thread(face_swap.prepare_swap, pictures[0], pictures[1])
    except face_swap.NoFaceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        logger.warning("face swap: unreadable photo: %r", exc)
        raise HTTPException(status_code=400, detail="One of the two photos could not be read.") from exc


def swap_order(swap: Any, data: dict[str, Any], loras: list[dict[str, Any]]) -> dict[str, Any]:
    """The order for the engine's JSON route: the only one that takes a base picture, a mask and two photos to
    read. (Pictures inside the prompt's extra arguments crash the engine: it searches them with a regex.)"""

    def text(picture: bytes) -> str:
        return base64.b64encode(picture).decode()

    order: dict[str, Any] = {
        "prompt": str(data["prompt"]),
        "init_images": [text(swap.target)],
        "mask": text(swap.mask),
        # The order the LoRA was taught: the face, then the photo it goes into.
        "extra_images": [text(swap.face), text(swap.shown)],
        "denoising_strength": 1.0,
        "seed": _edit_seed(data.get("seed")),
        "batch_size": int(str(data.get("n") or 1)),
        # This route knows LoRAs by their name inside the folder.
        "lora": [{**lora, "path": lora["path"].rpartition("/")[2]} for lora in loras],
    }
    order["width"], order["height"] = map(int, str(data["size"]).split("x"))
    if data.get("steps"):
        order["steps"] = int(float(data["steps"]))
    if data.get("cfg_scale"):
        order["cfg_scale"] = float(data["cfg_scale"])
    return order


async def finish_the_swap(swap: Any, answer: Any, order: dict[str, Any], output_format: str) -> dict[str, Any]:
    """The engine's faces, back in the whole photo, as an answer like any other edit."""
    import face_swap

    kind = {"jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP"}.get(output_format.lower(), "PNG")
    done = [
        await asyncio.to_thread(face_swap.put_back, swap, base64.b64decode(picture), kind)
        for picture in (answer.get("images") or [])
    ]
    if not done:
        raise HTTPException(status_code=502, detail="The picture server sent no picture.")
    return {
        "created": int(time.time()),
        "data": [{"b64_json": base64.b64encode(picture).decode()} for picture in done],
        "seed": order["seed"],
    }


async def finish_the_face(result: Any, face: bytes, photo: bytes) -> None:
    """Give every finished picture the person's own face back, and the photo around it."""
    import face_swap

    for item in (result.get("data") or []) if isinstance(result, dict) else []:
        if item.get("b64_json"):
            done = await asyncio.to_thread(face_swap.finish_face, base64.b64decode(item["b64_json"]), face, photo)
            item["b64_json"] = base64.b64encode(done).decode()


def count_edit_images(files: list) -> int:
    """Number of image parts in an edits multipart file list."""
    return sum(1 for key, _part in files if _edit_image_role(key) is not None)


def _parse_reference_roles(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        raw_roles = value
    else:
        try:
            raw_roles = json.loads(str(value))
        except (TypeError, ValueError):
            raise ValueError("reference_roles must be a JSON array") from None
    if not isinstance(raw_roles, list):
        raise ValueError("reference_roles must be a JSON array")
    roles = []
    for role in raw_roles:
        canonical = _canonical_reference_role(role)
        if canonical is None:
            raise ValueError(f"Unsupported reference role: {role!r}")
        roles.append(canonical)
    return roles


def _is_qwen_image_21_model(model_name: str) -> bool:
    normalized = (model_name or "").lower().replace("_", "-")
    return "qwen" in normalized and "image-2.1" in normalized


def _model_family(model_name: str) -> str:
    """Best-effort model family for a public name or a router id."""
    normalized = (model_name or "").lower().replace("_", "-")
    if "qwen" in normalized and "image" in normalized:
        return "qwen-image"
    for family in ("stable-diffusion", "sdxl", "flux"):
        if family in normalized:
            return family
    return ""


# Families that consume several reference images in one request and let an
# instruction say "use <image3> for the face". That is a property of the engine
# the model runs on, not of the model file's name, so it is kept as data: a new
# instruct model is supported by adding its family here, not by editing a
# conditional somewhere in a request handler.
_REFERENCE_IMAGE_FAMILIES = frozenset({"qwen-image"})

# A family being reference-capable is NOT enough. Within the qwen-image family
# there are two different models with the same family string: a text-to-image
# model and an edit model, and only the latter was trained to read a second
# image. Sending a reference to the text-to-image one loads a vision-language
# encoder that then competes with the diffusion transformer for VRAM and the
# request dies in weight preparation with "generate_image returned no results" --
# an error that names neither images nor memory.
#
# So the reference capability is keyed on the edit marker in the model's own
# name, not on the family alone. Verified on 192.168.2.43 at 640x768:
#   qwen-image-edit-rapid-aio:q4_k  -> HTTP 200, 832k chars of PNG
#   qwen-image-edit-2511:q3_k_s    -> HTTP 200, 477k chars of PNG
#   Qwen-Image-2.1-GGUF/... (t2i)   -> 502, qwen2.5vl encoder vs transformer
_REFERENCE_MODEL_MARKERS = ("image-edit", "image_edit", "-edit-")


def _photos_a_model_reads(model_name: str) -> int | None:
    """How many photos the model's own profile says it reads (``reads_photos``), None when it says nothing."""
    path = find_local_model_file(model_name) if model_name else None
    said = get_model_profile(path).get("reads_photos") if path else None
    return int(said) if isinstance(said, int) else None


def _is_reference_model(model_name: str) -> bool:
    """True only for models that can actually read a reference image.

    The model's own profile decides; without a word there, its name does.
    """
    said = _photos_a_model_reads(model_name)
    if said is not None:
        return said > 0
    normalized = (model_name or "").lower()
    if _model_family(model_name) not in _REFERENCE_IMAGE_FAMILIES:
        return False
    return any(marker in normalized for marker in _REFERENCE_MODEL_MARKERS)


def model_capabilities(model_name: str) -> dict[str, Any]:
    """What this model can do, for the UI to ask before it offers an option."""
    family = _model_family(model_name)
    can_reference = _is_reference_model(model_name)
    return {
        "model": model_name,
        "family": family or "unknown",
        "reference_images": can_reference,
        "max_reference_images": (_photos_a_model_reads(model_name) or 4) if can_reference else 0,
        "negative_prompt": family != "qwen-image",
    }


def _supports_reference_images(model_name: str) -> bool:
    return bool(model_capabilities(model_name)["reference_images"])


# A photo edit is always the same shape: a photo to edit, optionally some
# reference images, and a description of the change. What varies per change is
# only the instruction scaffolding and which reference is expected -- so that is
# data, not a branch in a request handler. Adding a new kind of change is one
# entry here, not new validation code.
#
# The Qwen identity composite is NOT one of these. It needs three images in a
# fixed order and is gated to one model family, which is exactly the coupling
# this layer exists to remove. It is frozen here for compatibility with stored
# results and pinned by tests; new work uses edit.*.
_LEGACY_IDENTITY_PRESETS = frozenset({"qwen_image_21.identity"})
_EDIT_RECIPES: dict[str, dict[str, Any]] = {
    "edit.outfit": {
        "label": "Change the outfit",
        "reference_noun": "outfit",
        "change": "outfit",
        "expects": "outfit",
        "instruction": (
            "Edit <image1>. Change only the clothing to match the outfit reference: same garment type, "
            "colour, fabric and cut. Keep the person's face, hair, body shape, pose, hands, lighting and "
            "background unchanged. Match the new garment to the existing light direction and fabric "
            "response so it looks worn rather than pasted on."
        ),
        "needs_reference": False,
    },
    "edit.hair": {
        "label": "Change the hair",
        "reference_noun": "hair",
        "change": "hair",
        "expects": "hair",
        "instruction": (
            "Edit <image1>. Change only the hairstyle to match the hair reference: same length, colour "
            "and texture. Keep the face, clothing, body, pose, lighting and background unchanged. Re-draw "
            "the hairline, part and any occlusion over the forehead, ears and shoulders so it sits on the "
            "head correctly, with the same flyaway detail as the rest of the image."
        ),
        "needs_reference": False,
    },
    "edit.background": {
        "label": "Change the background / place",
        "reference_noun": "background / place",
        "change": "scene",
        "expects": "scene",
        "instruction": (
            "Edit <image1>. Replace the background with the scene shown in the reference: same place, "
            "time of day and weather. Keep every person unchanged in face, hair, clothing, pose and scale. "
            "Re-light the people, the ground and any contact shadows to match the new background's light "
            "direction and colour temperature, and re-draw their edges so they are occluded by foreground "
            "objects where the new scene has them."
        ),
        "needs_reference": False,
    },
    "edit.identity": {
        "label": "Keep the face, change everything else",
        "reference_noun": "identity",
        "change": "style",
        "expects": None,
        "instruction": (
            "Edit <image1>. Keep the person's face and identity exactly as they are. Change everything "
            "else as described below: clothing, hair, setting and lighting. Preserve facial structure, "
            "skin tone and expression, and do not alter the pose or body unless asked."
        ),
        "needs_reference": False,
    },
    "edit.face": {
        # "Swap", not "change": a swap needs two people. This is the one recipe
        # that is meaningless without a reference image -- with only <image1>
        # there is nothing to swap *to*, and the model will invent a stranger's
        # face and call it a result. Every other recipe here is a legitimate
        # single-image operation described in words (new outfit, shorter hair,
        # move them to a beach), so their references stay optional.
        # A model that reads both photos copies one of them whole or keeps the first
        # face, whatever the wording (Dec 2026). So face_swap.py puts the face in
        # place first ("place_face"), the model blends its edge, and the person's own
        # face goes back inside that edge, because the model smooths the skin.
        # Never name a beard or freckles in the instruction: the model then draws them.
        "label": "Swap the face",
        "reference_noun": "face",
        "change": "face",
        "expects": "face",
        "instruction": (
            "Retouch <image1> so that it looks like one single real photo: blend the edge of the face "
            "smoothly into the forehead, hairline, ears, jaw and neck, with even skin tone and the light of "
            "the scene. The chin, cheeks and jaw line have the same skin as the middle of the face. Keep the "
            "face, expression, hair, clothes and background exactly as they are."
        ),
        "place_face": True,
        "needs_reference": True,
    },
}

_EDIT_RECIPE_DEFAULTS = {
    # The size follows the photo, and the steps and guidance follow the model (see
    # image_model_defaults), so the same recipe is right for every model.
    "size": "auto",
    "n": "1",
    "sampler": "euler",
    "scheduler": "simple",
    "negative_prompt": "",
}

# ceil-style ladder: how many references a model of this capability can take.
_MAX_REFERENCE_IMAGES = 4


def _edit_recipe_summary() -> list[dict[str, Any]]:
    """The recipe catalogue for the UI, so it offers changes and not models."""
    drawn = {"edit.face": _DRAWN_FACE_ABOUT} if face_drawing_model() else {}
    return [
        {
            "id": key,
            "label": recipe["label"],
            "change": recipe["change"],
            "expects": recipe["expects"],
            "needs_reference": recipe["needs_reference"],
            # The instruction travels so the panel can show the user what is
            # actually going to be asked for. A feature that silently rewrites
            # your photo is worse than one that tells you what it is doing.
            "instruction": drawn.get(key, recipe["instruction"]),
            "min_images": 2 if recipe.get("needs_reference") else 1,
            "max_images": 1 + _MAX_REFERENCE_IMAGES,
        }
        for key, recipe in _EDIT_RECIPES.items()
    ]


def _compose_edit_prompt(recipe: dict[str, Any], roles: list[str], user_prompt: str) -> str:
    """Instruction plus a per-image caption built from the roles we were given.

    The engine only sees ordered images, so the roles have to reach it as words.
    Anything the caller attached beyond the base gets an explicit
    "<imageN> is the X reference" sentence -- otherwise the model has three
    images and no idea which is which, which is the actual source of most
    "it ignored my reference" complaints.
    """
    parts = [str(recipe["instruction"]).strip()]
    expected = recipe.get("expects")
    # A placed face is already in the photo: the model gets one picture.
    captioned = [] if recipe.get("place_face") else roles[1:]
    for index, role in enumerate(captioned, start=2):
        if role == expected:
            parts.append(f"<image{index}> is the {recipe['reference_noun']} reference to follow.")
        else:
            parts.append(f"<image{index}> is a {role} reference; use it only where it is relevant.")
    if user_prompt:
        parts.append(f"User instruction: {user_prompt}")
    return " ".join(parts)


def _edit_seed(value: Any) -> int:
    try:
        seed = int(value)
    except (TypeError, ValueError):
        seed = -1
    if seed < 0:
        seed = uuid.uuid4().int % 2_147_483_647
    return seed


def _apply_edit_recipe(
    data: dict[str, Any],
    image_count: int,
    requested_model: str,
    preset_name: str,
    recipe: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A photo edit: one photo to change, optionally some references, a change.

    The validation is about *the request*, never about which model is loaded.
    Every model can take a photo and a description. Only the ability to read
    extra reference images varies, and when it does we say so plainly instead of
    demanding a particular model by name.
    """
    if image_count < 1:
        raise ValueError(f"{recipe['label']} needs the photo to edit")
    # A caller may send no roles at all -- that is the common case, an edit
    # described in words against one photo. Roles are then inferred below.
    # Only validate the count when the caller actually took part in naming them.
    raw_roles = data.get("reference_roles")
    roles = _parse_reference_roles(raw_roles) if raw_roles else []
    if raw_roles and len(roles) != image_count:
        raise ValueError("reference_roles must contain one role for each image")

    if not roles:
        roles = ["scene", *([recipe["change"]] * (image_count - 1))]

    # The base photo is positional, not role-named. "place", "background" and
    # "scene" all canonicalise to scene, so a background *reference* looks
    # identical to a second photo -- and rejecting it as two photos to edit is
    # exactly the confusion that makes this feel broken. Image 1 is the photo
    # being edited; anything after it is a reference, and a scene-shaped
    # reference is only meaningful for the recipe that asks for one.
    references = roles[1:]
    # The base is the photo being edited whatever the caller called it. Anything
    # else that canonicalises to "scene" is the role the *change* wants, so
    # image 1 is always reported as the scene it is.
    roles = ["scene", *references]
    if any(role not in _REFERENCE_ONLY_ROLES and role != recipe["change"] for role in references):
        raise ValueError(f"Unsupported reference for {recipe['label']}")

    # A swap has two people in it. Checked here, before the model-support
    # check, because "you did not give me a face to copy" is the actionable
    # message -- telling someone their model cannot read references when they
    # sent no references at all sends them off to debug the wrong thing.
    if recipe.get("needs_reference") and not references:
        raise ValueError(
            "A face swap needs two people: the photo you are editing, and a photo of the face you are "
            "copying FROM. Only the first was sent -- add one more image."
        )

    if references and not _supports_reference_images(requested_model):
        if recipe.get("needs_reference"):
            # This is the case that has to be exact. A face swap cannot be done
            # in words at all, so "describe it instead" is not advice here --
            # the only thing that helps is knowing which model to load.
            raise ValueError(
                f"A face swap needs an edit model -- {requested_model} is a text-to-image model and "
                "cannot read the second photo. Load qwen-image-edit-rapid-aio or qwen-image-edit-2511 "
                "in Image Studio and pick that one."
            )
        raise ValueError(
            f"{requested_model} reads one image at a time, so it cannot use "
            f"{len(references)} reference image(s). Describe the change in words instead, or switch to a "
            "model that accepts references (qwen-image-edit-rapid-aio or qwen-image-edit-2511)."
        )

    for key, value in _EDIT_RECIPE_DEFAULTS.items():
        if key not in data or data.get(key) in (None, ""):
            data[key] = str(value)
    data["negative_prompt"] = ""
    data["seed"] = str(_edit_seed(data.get("seed")))

    user_prompt = str(data.get("prompt") or "").strip()
    prompt = _compose_edit_prompt(recipe, roles, user_prompt)
    data["prompt"] = prompt
    data["reference_roles"] = json.dumps(roles)
    return data, {
        "preset": preset_name,
        "preset_version": 2,
        "recipe": recipe["label"],
        "change": recipe["change"],
        "reference_roles": roles,
        "reference_count": len(references),
        "reference_images_supported": _supports_reference_images(requested_model),
        "effective_prompt": prompt,
        "seed": int(data["seed"]),
    }


def _apply_edit_preset(
    data: dict[str, Any], image_count: int, requested_model: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    preset_name = str(data.get("preset") or "").strip()
    if not preset_name:
        return data, {}
    recipe = _EDIT_RECIPES.get(preset_name)
    if recipe is not None:
        return _apply_edit_recipe(data, image_count, requested_model, preset_name, recipe)
    preset = SD_PRESETS.get(preset_name)
    if not isinstance(preset, dict):
        raise ValueError(f"Unknown image preset: {preset_name}")
    if preset_name == "qwen_image_21.identity":
        # Frozen legacy recipe. It predates the edit.* family and is pinned by
        # tests; it keeps its own scene/person/face ordering and its own
        # multi-image requirement. New work should use an edit.* recipe, which
        # is model-agnostic and one image minimum rather than three.
        if not _is_qwen_image_21_model(requested_model):
            raise ValueError("qwen_image_21.identity requires a Qwen Image 2.1 model")
        roles = _parse_reference_roles(data.get("reference_roles"))
        required = tuple(preset.get("required_roles", ()))
        allowed = set(preset.get("allowed_roles", required))
        if len(roles) != image_count:
            raise ValueError("reference_roles must contain one role for each image")
        if any(role not in allowed for role in roles):
            raise ValueError("reference_roles contains a role not supported by this preset")
        if any(role not in roles for role in required):
            raise ValueError(f"This preset requires reference roles: {', '.join(required)}")
        if roles.count("scene") != 1 or roles.count("person") != 1 or roles.count("face") not in (1, 2):
            raise ValueError("Qwen identity composites require one scene, one people image, and one or two face references")
        defaults = preset.get("defaults", {})
        for key, value in defaults.items():
            if key not in data or data.get(key) in (None, ""):
                data[key] = str(value)
        data.pop("negative_prompt", None)
        data["negative_prompt"] = ""
        data["seed"] = str(_edit_seed(data.get("seed")))
        user_prompt = str(data.get("prompt") or "").strip()
        prompt = str(preset.get("prompt", "")).strip()
        if user_prompt and user_prompt not in prompt:
            prompt = f"{prompt} User instruction: {user_prompt}"
        data["prompt"] = prompt
        data["reference_roles"] = json.dumps(roles)
        return data, {
            "preset": preset_name,
            "preset_version": preset.get("version", 1),
            "reference_roles": roles,
            "effective_prompt": prompt,
            "seed": int(data["seed"]),
        }
    return data, {"preset": preset_name, "preset_version": preset.get("version", 1)}


def is_image_model_manifest(manifest: dict) -> bool:
    """Returns True if a manifest describes a Stable Diffusion / image model.

    Image models are stored as regular Ollama manifests but their config blob marks
    ``model_family`` (or a member of ``families``) as ``stable-diffusion``. We must NOT
    route these to llama.cpp for chat/completion.
    """
    if not isinstance(manifest, dict):
        return False
    config = read_config_blob(manifest)
    family = config.get("model_family")
    families = config.get("families") or []
    if family == "stable-diffusion":
        return True
    if "stable-diffusion" in families:
        return True
    arch = str(config.get("model_architecture") or "").lower()
    return bool(any(k in arch for k in ("stable-diffusion", "flux", "sd1", "sd2", "sd3", "sdxl")))


def iter_local_sd_models():
    """Yields (model_name, blob_path, manifest) for local Stable Diffusion models.

    Discovery is manifest-driven (not filename heuristics) so it works regardless of
    whether the underlying file is a ``.safetensors`` or an SD ``.gguf`` blob, and
    regardless of the router symlink naming.
    """
    for manifest_base, path, manifest in iter_local_manifests():
        if not is_image_model_manifest(manifest):
            continue
        name = manifest_model_name(manifest_base, path)
        if not name:
            continue
        layer = manifest_layer(manifest, "application/vnd.ollama.image.model")
        digest = layer.get("digest") if layer else None
        blob = blob_path_for_digest(digest) if digest else None
        if blob and os.path.exists(blob):
            yield name, blob, manifest


def iter_router_sd_models():
    """Yields (model_name, blob_path, profile) for Stable Diffusion / image models
    discovered directly in the router models directory via a companion
    ``.profile.json``.

    This covers models that were added without an Ollama manifest (e.g. Qwen-Image
    / Qwen-Image-Edit GGUFs dropped into ``.alpaca-router`` as a symlink + profile).
    """
    if not os.path.isdir(ROUTER_MODELS_DIR):
        return
    sd_families = {"stable-diffusion", "qwen-image", "flux"}
    for entry in os.scandir(ROUTER_MODELS_DIR):
        if not (entry.is_file() or entry.is_symlink()):
            continue
        if not (entry.name.endswith(".gguf") or entry.name.endswith(".safetensors")):
            continue
        profile_path = entry.path + ".profile.json"
        if not os.path.exists(profile_path):
            continue
        try:
            with open(profile_path) as f:
                profile = json.load(f)
        except Exception:
            continue
        if not isinstance(profile, dict):
            continue
        family = (profile.get("model_family") or "").lower()
        if family not in sd_families:
            # Fall back to filename heuristics for models without an explicit family.
            lowered = entry.name.lower()
            if not any(h in lowered for h in ("stable-diffusion", "qwen-image", "flux", "-sd-", "_sd_", "sdxl")):
                continue
        blob = os.path.realpath(entry.path)
        if not os.path.exists(blob):
            continue
        model_name = entry.name
        if model_name.endswith(".gguf"):
            model_name = model_name[:-5]
        elif model_name.endswith(".safetensors"):
            model_name = model_name[:-12]
        yield model_name, blob, profile


def iter_all_sd_models():
    """Combines manifest-based and router-directory-based SD model discovery."""
    seen = set()
    for name, blob, meta in iter_local_sd_models():
        seen.add((public_model_name(name).lower(), blob))
        yield name, blob, meta
    for name, blob, profile in iter_router_sd_models():
        key = (public_model_name(name).lower(), blob)
        if key in seen:
            continue
        yield name, blob, profile


def find_local_model_file(model_name: str) -> str | None:
    """Finds the absolute path to a matching Stable Diffusion model.

    Resolution is done by matching the requested model name against local SD model
    manifests. The returned path is the real model blob (which the sd-server can load
    directly, following any router symlink it may point through).
    """
    if not model_name:
        return None

    target = with_default_tag(model_name)
    target_public = public_model_name(target).lower().replace("/", "--")

    try:
        for name, blob, _manifest in iter_all_sd_models():
            candidate_public = public_model_name(name).lower().replace("/", "--")
            if candidate_public == target_public:
                return blob
        # Fallback: case-insensitive substring match on the public name
        for name, blob, _manifest in iter_all_sd_models():
            candidate_public = public_model_name(name).lower().replace("/", "--")
            if candidate_public and (candidate_public in target_public or target_public in candidate_public):
                return blob
    except Exception as e:
        logger.error(f"Error searching for SD model file: {e}")

    return None


def resolve_companion_path(filename: str) -> str | None:
    """Resolves the absolute path of a companion file (VAE/CLIP) in the system."""
    if not filename:
        return None

    clean_name = os.path.basename(filename)

    search_dirs = [
        os.path.join(OLLAMA_BASE, "companions"),
        os.path.join(ROUTER_MODELS_DIR, "companions"),
        "/models/companions",
        "/router-models/companions",
    ]

    for d in search_dirs:
        candidate = os.path.join(d, clean_name)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return None


def get_model_profile(model_path: str) -> dict[str, Any]:
    """Loads a model's companion profile if it exists."""
    if not model_path:
        return {}

    # Try both with and without the GGML/Safetensors extension
    profile_paths = [model_path + ".profile.json"]
    base, ext = os.path.splitext(model_path)
    if ext:
        profile_paths.append(base + ".profile.json")

    if "/blobs/" in model_path:
        try:
            real_blob = os.path.realpath(model_path)
            blob_base = os.path.basename(model_path)
            for entry in os.scandir(ROUTER_MODELS_DIR):
                if entry.is_symlink():
                    try:
                        target = os.readlink(entry.path)
                        abs_target = os.path.abspath(os.path.join(ROUTER_MODELS_DIR, target))
                        real_target = os.path.realpath(abs_target)
                        # Match full realpath OR blob basename: container mounts
                        # blobs at /models while host symlinks may resolve to a
                        # different absolute path, but share the sha256-* name.
                        if real_target == real_blob or (
                            "/blobs/" in real_target
                            and blob_base
                            and os.path.basename(real_target) == blob_base
                        ):
                            profile_paths.append(entry.path + ".profile.json")
                            if "." in entry.name:
                                profile_paths.append(entry.path.rsplit(".", 1)[0] + ".profile.json")
                    except Exception:
                        pass
        except Exception:
            pass

    resolved_paths = []
    for p in profile_paths:
        abs_p = os.path.abspath(p)
        if abs_p not in resolved_paths and os.path.exists(abs_p):
            resolved_paths.append(abs_p)

    # Sort paths so that base files (with .gguf or .safetensors) come before overrides
    def get_sort_key(path_str):
        if path_str.endswith(".gguf.profile.json") or path_str.endswith(".safetensors.profile.json"):
            return 0
        return 1

    resolved_paths.sort(key=get_sort_key)

    merged_profile = {}
    for p in resolved_paths:
        try:
            with open(p) as f:
                data = json.load(f)
                if isinstance(data, dict):
                    merged_profile.update(data)
        except Exception as e:
            logger.error(f"Failed to read model profile {p}: {e}")
    return merged_profile


def get_active_model_config() -> dict[str, Any] | None:
    """Reads the current active model JSON config if it exists."""
    config_path = os.path.join(ROUTER_MODELS_DIR, "sd_active_model.json")
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path) as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception as e:
        logger.error(f"Failed to read active model config: {e}")
    return None


def get_last_model_config() -> dict[str, Any] | None:
    """Reads the last successfully loaded SD model config (survives unload)."""
    last_path = os.path.join(ROUTER_MODELS_DIR, "sd_last_model.json")
    if not os.path.exists(last_path):
        return None
    try:
        with open(last_path) as f:
            data = json.load(f)
            if isinstance(data, dict) and data.get("model_path"):
                return data
    except Exception as e:
        logger.debug(f"Failed to read last SD model config: {e}")
    return None


def write_active_model_config(
    model_path: str,
    vae_path: str | None = None,
    clip_l_path: str | None = None,
    t5xxl_path: str | None = None,
    llm_path: str | None = None,
    llm_vision_path: str | None = None,
    model_family: str | None = None,
    extra_args: str | None = None,
    gpu_layers: str | None = None,
    threads: str | None = None,
    cache_mode: str | None = None,
    cache_option: str | None = None,
    te_device: str | None = None,
    offload_to_cpu: str | None = None,
    cards: str | None = None,
) -> None:
    """Writes the active model and companion configuration to the router models directory."""
    config_path = os.path.join(ROUTER_MODELS_DIR, "sd_active_model.json")
    config = {
        "model_path": model_path,
        "vae_path": vae_path,
        "clip_l_path": clip_l_path,
        "t5xxl_path": t5xxl_path,
        "llm_path": llm_path,
        "llm_vision_path": llm_vision_path,
        "model_family": model_family,
        "host": "0.0.0.0",
        "port": "8081",
        "extra_args": extra_args,
        "gpu_layers": gpu_layers,
        "threads": threads,
        "cache_mode": cache_mode,
        "cache_option": cache_option,
        "te_device": te_device,
        "offload_to_cpu": offload_to_cpu,
        "cards": cards,
    }
    try:
        temp_path = config_path + ".tmp"
        with open(temp_path, "w") as f:
            json.dump(config, f, indent=2)
        os.replace(temp_path, config_path)
        with suppress(Exception):
            os.chmod(config_path, 0o666)
        logger.info(f"Wrote active model config: {config}")
        # Persist the last *good* load separately so unload (which blanks
        # sd_active_model.json for VRAM release) does not lose the recipe.
        if model_path:
            last_path = os.path.join(ROUTER_MODELS_DIR, "sd_last_model.json")
            try:
                temp_last = last_path + ".tmp"
                with open(temp_last, "w") as f:
                    json.dump(config, f, indent=2)
                os.replace(temp_last, last_path)
                with suppress(Exception):
                    os.chmod(last_path, 0o666)
            except Exception as last_err:
                logger.warning(f"Failed to write sd_last_model.json: {last_err}")
    except Exception as e:
        logger.error(f"Failed to write active model configuration: {e}")
        raise


async def check_sd_server_health() -> bool:
    """Verifies that the stable-diffusion.cpp server is online and responding."""
    sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
    try:
        if client_sd_httpx:
            resp = await client_sd_httpx.get(f"{sd_url}/v1/models", timeout=1.0)
            if resp.status_code == 200:
                return True
    except Exception:
        pass
    return False


# stable-diffusion.cpp's native capability report: which samplers, schedulers,
# upscalers and LoRAs the loaded model actually supports, plus its defaults.
# The Image Studio populates its controls from this instead of hard-coding
# names that may not exist in the running build. The endpoint also tells us the
# build is new enough to parse <sd_cpp_extra_args> on the OpenAI-compatible
# routes, which is how every quality control reaches the sampler.
_SD_CAPABILITIES_TTL_S = 60.0
_sd_capabilities_cache: dict[str, Any] = {"at": 0.0, "value": None}


async def get_sd_capabilities(force: bool = False) -> dict | None:
    """Fetch sd-server capabilities, cached briefly. None when unavailable."""
    now = time.monotonic()
    cached_is_fresh = (
        not force
        and _sd_capabilities_cache["value"] is not None
        and now - _sd_capabilities_cache["at"] < _SD_CAPABILITIES_TTL_S
    )
    if cached_is_fresh:
        return _sd_capabilities_cache["value"]
    sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
    try:
        if client_sd_httpx:
            resp = await client_sd_httpx.get(f"{sd_url}/sdcpp/v1/capabilities", timeout=3.0)
            if resp.status_code == 200:
                value = resp.json()
                _sd_capabilities_cache.update({"at": now, "value": value})
                return value
    except Exception as e:
        logger.debug(f"sd-server capabilities unavailable: {e}")
    _sd_capabilities_cache.update({"at": now, "value": None})
    return None


async def _evict_llama_vram() -> None:
    """Internal helper: unload all LLM models and restart llama-server.

    This is the lock-safe version used inside backend_swap_lock. It does NOT
    call unload_sd_model() (which would deadlock) and does NOT acquire
    backend_swap_lock (which is already held by the caller).
    Active-request guards are the caller's responsibility before invoking.
    """
    # SD shares the one GPU with the GPU llama.cpp engines. Evict resident models
    # from each GPU router; a stopped optional engine contributes no models. A
    # CPU-only engine (vision) keeps its model and is never restarted here.
    # Main's listing still raises on failure, exactly as before Prism existed.
    router_models_by_engine: dict[str, list] = {}
    for engine in gpu_engines():
        try:
            router_models_by_engine[engine] = await (
                fetch_router_models(reload=True)
                if engine == ENGINE_MAIN
                else _fetch_router_models_best_effort(engine, reload=True, timeout=5.0)
            )
        except Exception:
            if engine == ENGINE_MAIN:
                raise
            router_models_by_engine[engine] = []
    unloaded_engines: set[str] = set()
    for engine, router_models in router_models_by_engine.items():
        for entry in router_models:
            if is_resident_status(router_entry_status(entry)):
                backend_model = entry.get("id")
                try:
                    await post_router_model_action("unload", backend_model, engine=engine)
                    await record_model_unloaded_by_backend_id(backend_model)
                    unloaded_engines.add(engine)
                except Exception as unload_err:
                    logger.warning(f"Failed to unload {backend_model} during LLM eviction: {unload_err}")

    async with active_requests_lock:
        active_requests.clear()
        _slot_capacity_cache.clear()
        _notify_slot_waiters()
        active_requests_lock.notify_all()

    logger.info("Restarting llama-server to release VRAM for SD model...")
    await restart_llama_server()
    await wait_for_llama_server_or_restart(timeout=30.0)
    for engine in gpu_engines():
        if engine == ENGINE_MAIN or engine not in unloaded_engines:
            continue
        # Only restart an engine that actually held a model. A container that
        # was already down is left alone.
        try:
            await _restart_engine(engine)
            await _wait_or_restart_engine(engine, timeout=30.0)
        except Exception as exc:
            logger.warning(f"{engine_label(engine)} restart during SD eviction failed: {exc}")


async def _evict_models_sharing_sd_card() -> None:
    """Unload the models whose engine uses the image server's cards, until none is left there."""
    for _attempt in range(3):
        found = False
        for entry in await _gpu_engine_residents():
            engine, backend_model = entry.get("_engine") or ENGINE_MAIN, entry.get("id")
            if not backend_model or not await engines_share_a_card(engine, SD_ENGINE):
                continue
            found = True
            await _wait_for_requests_to_finish(backend_model, PRIORITY_NORMAL)
            before = await _get_gpu_vram_used_mib(engine=engine)
            logger.info(f"Evicting {backend_model} from the {engine} engine: it shares a card with the image server.")
            try:
                await post_router_model_action("unload", backend_model, engine=engine)
                await record_model_unloaded_by_backend_id(backend_model)
                await _wait_release_for_engine(engine, [backend_model], before)
            except Exception as exc:
                logger.warning(f"Could not unload {backend_model} before loading the image model: {exc}")
        if not found:
            return
    left = [entry.get("_engine") or ENGINE_MAIN for entry in await _gpu_engine_residents()]
    if any([await engines_share_a_card(engine, SD_ENGINE) for engine in left]):
        logger.warning("A language model does not leave the cards when told to; its engine is restarted.")
        await _evict_llama_vram()


async def _unload_sd_now() -> bool:
    """Tear down sd-server with an empty config. Caller must hold no wait on active_sd."""
    logger.info("Evicting Stable Diffusion model from VRAM to make room for LLM...")
    config_path = os.path.join(ROUTER_MODELS_DIR, "sd_active_model.json")
    try:
        config = {
            "model_path": "",
            "vae_path": "",
            "clip_l_path": "",
            "t5xxl_path": "",
            "llm_path": "",
            "llm_vision_path": "",
            "host": "0.0.0.0",
            "port": "8081",
            "extra_args": "",
            "gpu_layers": "",
            "threads": "",
            "te_device": "",
            "offload_to_cpu": "",
            "cards": "",
        }
        temp_path = config_path + ".tmp"
        with open(temp_path, "w") as f:
            json.dump(config, f, indent=2)
        os.replace(temp_path, config_path)
    except Exception as e:
        logger.error(f"Failed to write empty active model config: {e}")
        return False

    try:
        # Gracefully tear down sd-server (SIGTERM -> SIGKILL), then start fresh with
        # the empty config so the LLM backend can reclaim the VRAM.
        if not await _stop_container_gracefully(_SD_CONTAINER):
            logger.warning("sd-server did not stop cleanly; starting with empty config anyway.")
        if not await _start_container(_SD_CONTAINER):
            logger.error("Failed to (re)start sd-server container.")
            return False
        logger.info("sd-server container restarted with idle (empty) config.")
        return True
    except Exception as e:
        logger.error(f"Error restarting sd-server: {e}")
    return False


async def unload_sd_model() -> bool:
    """Evicts Stable Diffusion model from VRAM to make room for LLM usage.

    Waits for in-flight image jobs first so a generation cannot be killed mid-run.
    Must NOT be called while holding ``backend_swap_lock`` if the caller also
    needs image jobs that already claimed ``active_sd_requests`` (deadlock).
    """
    async with active_sd_requests_lock:
        while active_sd_requests > 0:
            logger.info("Active Stable Diffusion requests in progress, waiting before unload...")
            await active_sd_requests_lock.wait()

    return await _unload_sd_now()


_IMAGE_FILE_FORMATS = {
    "png": ("image/png", "png"),
    "jpg": ("image/jpeg", "jpg"),
    "jpeg": ("image/jpeg", "jpg"),
    "file": ("image/png", "png"),
}


def _maybe_return_image_file(result_data, response_format):
    """If ``response_format`` requests a raw image file, decode the first
    ``b64_json`` item and return it as a binary image response. Returns ``None``
    (caller should return JSON) otherwise."""
    rf = (response_format or "b64_json").lower()
    if rf not in _IMAGE_FILE_FORMATS:
        return None
    items = (result_data.get("data") or []) if isinstance(result_data, dict) else []
    if not items or not isinstance(items[0], dict) or not items[0].get("b64_json"):
        return None
    try:
        img_bytes = base64.b64decode(items[0]["b64_json"])
    except Exception:
        return None
    media_type, ext = _IMAGE_FILE_FORMATS[rf]
    return Response(
        content=img_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="edited_image.{ext}"'},
    )


async def _clear_the_cards_of_language_models() -> None:
    """Make room for a picture or a song. The caller holds ``backend_swap_lock``.

    There is one way only. An older one waited for every queued chat, also for those that were
    waiting for this very picture, and then nothing moved any more.
    """
    if not PROXY_CO_RESIDENT_SD:
        await _evict_models_sharing_sd_card()


async def ensure_sd_model_loaded(requested_model: str) -> str:
    """Ensures ``requested_model`` is the active model loaded into the
    stable-diffusion.cpp (``sd-server``) backend.

    Performs LLM VRAM eviction if needed, writes ``sd_active_model.json``,
    restarts the ``sd-server`` container, and waits for it to become healthy.
    Returns the resolved local model blob path.
    """
    target_path = find_local_model_file(requested_model)
    if not target_path:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{requested_model}' not found in router models repository.",
        )

    # Resolve settings from the model profile overlay (.profile.json)
    profile = get_model_profile(target_path)
    vae_path = resolve_companion_path(profile.get("vae", ""))
    clip_l_path = resolve_companion_path(profile.get("clip_l", ""))
    t5xxl_path = resolve_companion_path(profile.get("t5xxl", ""))
    llm_path = resolve_companion_path(profile.get("llm", ""))
    llm_vision_path = resolve_companion_path(
        profile.get("llm_vision") or profile.get("llm-vision") or profile.get("llm_vision_path", "")
    )
    model_family = profile.get("model_family", "")
    extra_args = profile.get("extra_args") or profile.get("extra-args") or ""
    # Companion-carrying profiles load their pieces by absolute path. Widen
    # the script-side model search root to the shared router repository so
    # generated scripts may read those same paths without a second mount.
    if (llm_path or vae_path) and "--model-dir" not in extra_args:
        extra_args = f"{extra_args} --model-dir {ROUTER_MODELS_DIR}".strip()

    # Read gpu_layers and threads config overrides
    gpu_layers = profile.get("n-gpu-layers") or profile.get("n_gpu_layers") or profile.get("gpu_layers")
    threads = profile.get("n-cpu-moe") or profile.get("n_cpu_moe") or profile.get("threads")
    te_device = (profile.get("te-device") or profile.get("te_device") or "").lower()
    offload_to_cpu = (
        "1"
        if str(profile.get("offload-to-cpu") or profile.get("offload_to_cpu") or "").strip().lower()
        in ("1", "true", "yes")
        else ""
    )
    cards = str(profile.get("cards") or "").strip().upper()

    # A language model that is loading right now is not listed as loaded yet, so nobody would ask it to
    # leave. Let it finish; the next one sees this picture's claim and steps aside.
    if not PROXY_CO_RESIDENT_SD:
        async with router_model_lock:
            pass

    # Use backend_swap_lock to atomicize model swaps and prevent concurrent swaps/evictions
    async with backend_swap_lock:
        await _clear_the_cards_of_language_models()

        # Check SD health dynamically after potential LLM eviction delay
        sd_healthy = await check_sd_server_health()

        # Swap model config, restart, and forward request
        is_sd_loaded = False
        active_config = get_active_model_config()
        if active_config and target_path:
            active_path = active_config.get("model_path", "")
            active_gpu = str(active_config.get("gpu_layers") or "")
            active_threads = str(active_config.get("threads") or "")
            active_extra = str(active_config.get("extra_args") or "")
            active_vae = str(active_config.get("vae_path") or "")
            active_llm = str(active_config.get("llm_path") or "")
            active_llm_vision = str(active_config.get("llm_vision_path") or "")
            active_te = str(active_config.get("te_device") or "")
            active_offload = str(active_config.get("offload_to_cpu") or "")
            active_cards = str(active_config.get("cards") or "").upper()

            profile_gpu = str(gpu_layers or "")
            profile_threads = str(threads or "")
            profile_extra = str(extra_args or "")
            profile_vae = str(vae_path or "")
            profile_llm = str(llm_path or "")
            profile_llm_vision = str(llm_vision_path or "")
            profile_te = str(te_device or "")

            if (
                os.path.abspath(target_path) == os.path.abspath(active_path)
                and sd_healthy
                and active_gpu == profile_gpu
                and active_threads == profile_threads
                and active_extra == profile_extra
                and active_vae == profile_vae
                and active_llm == profile_llm
                and active_llm_vision == profile_llm_vision
                and active_te == profile_te
                and active_offload == str(offload_to_cpu or "")
                and active_cards == str(cards or "")
            ):
                is_sd_loaded = True

        if not is_sd_loaded:
            logger.info(
                f"Loading SD model: {target_path} (GPU layers: {gpu_layers or 'auto'}, Threads: {threads or 'auto'})"
            )

            write_active_model_config(
                model_path=target_path,
                vae_path=vae_path,
                clip_l_path=clip_l_path,
                t5xxl_path=t5xxl_path,
                llm_path=llm_path,
                llm_vision_path=llm_vision_path,
                model_family=model_family,
                extra_args=extra_args,
                gpu_layers=gpu_layers,
                threads=threads,
                cache_mode=profile.get("cache-mode") or profile.get("cache_mode"),
                cache_option=profile.get("cache-option") or profile.get("cache_option"),
                te_device=te_device,
                offload_to_cpu=offload_to_cpu,
                cards=cards,
            )

            try:
                # Gracefully stop any prior SD model (freeing VRAM) before starting
                # fresh with the new config, then verify the container is up.
                if not await _stop_container_gracefully(_SD_CONTAINER):
                    logger.warning("sd-server did not stop cleanly; attempting start with new config.")
                if not await _start_container(_SD_CONTAINER):
                    raise HTTPException(status_code=503, detail="Failed to restart sd-server container.")
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Failed to restart sd-server: {e}")
                raise HTTPException(status_code=503, detail="Failed to restart sd-server container.") from e

            # Wait for sd-server to become responsive
            healthy = False
            sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
            sd_container = os.getenv("SD_CONTAINER_NAME", "sd-server")
            for _ in range(60):
                if not await is_container_running(sd_container):
                    logger.error("sd-server container has stopped or crashed. Aborting swap wait.")
                    break
                try:
                    if client_sd_httpx:
                        resp = await client_sd_httpx.get(f"{sd_url}/v1/models", timeout=1.0)
                        if resp.status_code == 200:
                            healthy = True
                            break
                except Exception:
                    pass
                await asyncio.sleep(1.5)

            if not healthy:
                raise HTTPException(
                    status_code=503,
                    detail="stable-diffusion.cpp server failed to become responsive after model swap.",
                )

    return target_path


@app.get("/v1/images/models")
async def list_sd_models() -> JSONResponse:
    """Returns the list of locally available Stable Diffusion / image models."""
    models = []
    try:
        for name, _blob, meta in iter_all_sd_models():
            family = "stable-diffusion"
            if isinstance(meta, dict):
                family = meta.get("model_family") or meta.get("config", {}).get("model_family") or "stable-diffusion"
            models.append(
                {
                    "id": name,
                    "name": name,
                    "family": family,
                    "object": "model",
                    "defaults": image_model_defaults(name),
                }
            )
    except Exception as e:
        logger.error(f"Failed to list SD models: {e}")
    return JSONResponse(content={"object": "list", "data": models})


@app.post("/v1/images/models/load")
async def load_sd_model_endpoint(request: Request) -> JSONResponse:
    """Loads a Stable Diffusion model into the sd-server backend (no generation)."""
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from None
    requested_model = payload.get("model", "")
    if not requested_model:
        raise HTTPException(status_code=400, detail="`model` is required.")

    # Architecture guardrail: reject LLM / chat models before we touch VRAM or
    # restart any container.  This prevents Qwen/Llama GGUF models from being
    # accidentally routed to the Stable Diffusion backend (causes OOM / thermal trips).
    _manifest_path, _manifest = load_local_manifest(requested_model, require_complete=False)
    if _manifest is not None and not is_image_model_manifest(_manifest):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Model '{requested_model}' does not appear to be an image-generation model "
                f"(Stable Diffusion / Flux / SDXL). Loading a language model into the "
                f"stable-diffusion.cpp backend is not supported and can crash the system. "
                f"Use POST /api/chat or /v1/chat/completions for language models."
            ),
        )

    try:
        async with sd_execution_lock:
            target_path = await ensure_sd_model_loaded(requested_model)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to load SD model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load SD model: {e!s}") from e
    return JSONResponse(content={"status": "loaded", "model": requested_model, "path": target_path})


SD_PRESETS = {
    "photo_realism": {
        "portrait": {
            "name": "Photorealistic Portrait",
            "prompt_suffix": ", 8k RAW photo, portrait photograph of subject, detailed skin texture, natural soft studio lighting, sharp focus, 85mm lens f/1.8",
            "negative_prompt": "cgi, 3d render, illustration, smooth plastic skin, oversaturated, distorted features, overprocessed, low quality, noise",
            "denoising_strength": 0.45,
        },
        "studio_product": {
            "name": "Studio Product Photography",
            "prompt_suffix": ", commercial studio product photo, clean directional studio lighting, sharp details, professional color grade, 4k",
            "negative_prompt": "blurry, dark, noisy, amateur photo, harsh reflections, low quality, distorted",
            "denoising_strength": 0.35,
        },
        "outdoor_retouch": {
            "name": "Outdoor & Landscape Retouch",
            "prompt_suffix": ", vibrant natural outdoor photo, golden hour sunlight, sharp detail, high dynamic range, photorealistic",
            "negative_prompt": "overexposed, muddy, low contrast, heavy grain, cgi, unnatural colors",
            "denoising_strength": 0.40,
        },
        "tone_color_grade": {
            "name": "Cinematic Tone & Color Grade",
            "prompt_suffix": ", cinematic photo color grading, balanced lighting, deep contrast, natural skin tones, professional photography",
            "negative_prompt": "flat color, oversaturated, washed out, noisy, artifact",
            "denoising_strength": 0.30,
        },
        "restore_polish": {
            "name": "Photo Restoration & Polish",
            "prompt_suffix": ", clean sharp photograph, noise reduction, crisp focus, enhanced clarity, realistic texture",
            "negative_prompt": "blurry, pixelated, artifact, low resolution, noise, distortion",
            "denoising_strength": 0.25,
        },
    },
    "flyer_design": {
        "music_event": {
            "name": "Music & Party Event",
            "preset_prompt": "vibrant music event poster, energetic neon lighting, dynamic background graphic, high contrast layout, professional promo poster",
            "negative_prompt": "garbled text, distorted letters, bad typography, misspelled text, blurry letters, low contrast, messy design",
            "size": "832x1216",
            "recommended_font": "neon",
        },
        "corporate_business": {
            "name": "Corporate & Business Flyer",
            "preset_prompt": "professional corporate business flyer, clean modern typography layout, sleek geometry, dark navy and white theme, corporate promo graphic",
            "negative_prompt": "garbled text, distorted letters, childish font, cluttered layout, low quality, unprofessional",
            "size": "832x1216",
            "recommended_font": "sans-serif",
        },
        "product_sale": {
            "name": "Product Sale & Promo Poster",
            "preset_prompt": "retail promotional flyer, bold sale badge accents, sleek product display pedestal, crisp studio background, high contrast promotional design",
            "negative_prompt": "garbled text, distorted typography, blurry image, low contrast, messy composition",
            "size": "1024x1024",
            "recommended_font": "display",
        },
        "restaurant_menu": {
            "name": "Restaurant & Food Poster",
            "preset_prompt": "gourmet restaurant food poster, delicious culinary styling, elegant menu border, rustic slate background, appetizing food photography layout",
            "negative_prompt": "unappetizing, garbled text, blurry food, distorted typography, low contrast",
            "size": "832x1216",
            "recommended_font": "serif",
        },
        "minimalist_modern": {
            "name": "Minimalist Modern Graphic",
            "preset_prompt": "minimalist graphic design flyer, high contrast typography space, geometric aesthetic, subtle gradient background, sleek contemporary design",
            "negative_prompt": "cluttered, busy background, garbled text, illegible letters, low quality, distorted",
            "size": "768x1344",
            "recommended_font": "sans-serif",
        },
    },
    "qwen_image_21.identity": {
        "version": 1,
        "name": "Qwen Image 2.1 Identity Composite",
        "model_family": "qwen-image",
        "required_roles": ["scene", "person", "face"],
        "allowed_roles": ["scene", "person", "face"],
        "min_images": 3,
        "max_images": 4,
        "defaults": {
            "size": "640x768",
            "n": "1",
            "strength": "0.95",
            "steps": "32",
            "sampler": "euler",
            "scheduler": "simple",
            "cfg_scale": "1",
            "negative_prompt": "",
        },
        "prompt": (
            "Use <image1> as the target scene and preserve its composition, perspective, lighting, and background. "
            "Place the person or people from <image2> naturally into the scene as foreground subjects, matching scale, "
            "camera angle, contact shadows, and lighting. Use <image3> only as a close identity reference for the people "
            "in <image2>. Preserve facial identity, facial proportions, skin tone, hair, clothing, and pose as faithfully "
            "as possible. Do not copy any rectangular source background or create a collage. Photorealistic result, "
            "natural edges, consistent perspective, sharp details."
        ),
    },
}


@app.get("/v1/images/capabilities")
async def get_image_capabilities() -> JSONResponse:
    """Samplers, schedulers, upscalers, LoRAs and defaults reported by sd-server.

    The Image Studio builds its advanced controls from this, so the options it
    offers are the ones the running build supports rather than a hard-coded list.
    """
    caps = await get_sd_capabilities()
    if caps is None:
        return JSONResponse(status_code=503, content={"error": "sd-server capabilities unavailable", "native": False})
    return JSONResponse(content={**caps, "native": True})


_WANGP_LORA_NOTES_FILE = "wangp_loras.json"


def _wangp_lora_notes() -> list[dict[str, Any]]:
    """Curated public names for WanGP add-ons, from DATA_DIR/wangp_loras.json.

    Only add-ons listed here with a discreet public name are offered to
    clients; the render host's own file names never reach the app. The file is
    an optional list (or ``{"loras": [...]}``) of objects with ``file`` (a
    render host identifier) or ``files`` (a matched set, such as the high and
    low noise halves of one Wan 2.2 add-on) and ``name`` (the public name),
    plus optional ``label``, ``about``, ``strength`` and ``words``.
    """
    path = Path(os.getenv("DATA_DIR", "data")) / _WANGP_LORA_NOTES_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = raw.get("loras") if isinstance(raw, dict) else raw
    notes: list[dict[str, Any]] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        single = str(row.get("file") or "").strip()
        grouped = row.get("files")
        if isinstance(grouped, list):
            files = [str(item or "").strip() for item in grouped if str(item or "").strip()]
        else:
            files = [single] if single else []
        name = str(row.get("name") or "").strip()
        if not files or not name:
            continue
        try:
            strength = float(row.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = 1.0
        notes.append(
            {
                "file": files[0],
                "files": files,
                "name": name,
                "label": str(row.get("label") or name.replace("_", " ")).strip(),
                "about": str(row.get("about") or "").strip(),
                "strength": strength,
                "words": str(row.get("words") or "").strip(),
            }
        )
    return notes


def _wangp_lora_for(name: str) -> dict[str, Any] | None:
    """The curated WanGP add-on matching a requested name (public or host id)."""
    wanted = str(name or "").strip().casefold()
    if not wanted:
        return None
    stem = wanted.removesuffix(".safetensors")
    for note in _wangp_lora_notes():
        if stem == note["name"].casefold() or any(wanted == item.casefold() for item in note["files"]):
            return note
    return None


@app.get("/v1/images/loras")
async def list_image_loras(model: str = "") -> JSONResponse:
    """The installed LoRAs and what each is for; with ``model``, whether it works with that one."""
    if wangp_backend.match_video_model(model) is not None:
        # WanGP keeps its own add-on library: sd-server LoRAs never apply to
        # its models, and only curated entries with a discreet public name are
        # offered (never the host's raw file names).
        entries = [
            {
                "name": note["name"],
                "label": note["label"],
                "about": note["about"],
                "models": [],
                "strength": note["strength"],
                "words": note["words"],
                "with": [],
                "change": "",
                "video": True,
                "beloved_only": False,
                "fits": True,
                "always_on": False,
            }
            for note in _wangp_lora_notes()
        ]
        return JSONResponse(content={"loras": entries, "most_at_once": image_loras.MOST_AT_ONCE})
    found = await asyncio.to_thread(image_loras.installed, lora_folder())
    own = image_model_loras(model) if model else []
    return JSONResponse(
        content={
            "loras": [
                {**lora, "fits": image_loras.fits(lora, model) if model else None, "always_on": lora["name"] in own}
                for lora in found
            ],
            "most_at_once": image_loras.MOST_AT_ONCE,
        }
    )


@app.post("/v1/images/loras")
async def add_image_lora(request: Request) -> JSONResponse:
    """Download a LoRA from Hugging Face: ``link`` to its file, and what is known about it."""
    try:
        body = await request.json()
        link, name = image_loras.from_link(str(body.get("link") or ""), str(body.get("name") or ""))
        notes = image_loras.notes_from(body)
    except (AttributeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    folder = lora_folder()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"{name}.safetensors").exists():
        raise HTTPException(status_code=409, detail=f"There already is a LoRA named {name}.")
    part = folder / f".{name}.{uuid.uuid4().hex[:8]}.part"
    try:
        async with (
            httpx.AsyncClient(transport=router_transport(), follow_redirects=True, timeout=60.0) as client,
            client.stream("GET", link) as answer,
        ):
            if answer.status_code != 200:
                raise HTTPException(
                    status_code=502, detail=f"Hugging Face answered {answer.status_code} for this file."
                )
            size = 0
            with open(part, "wb") as out:
                async for piece in answer.aiter_bytes(1 << 20):
                    size += len(piece)
                    if size > image_loras.LARGEST or shutil.disk_usage(folder).free < image_loras.KEEP_FREE:
                        raise HTTPException(status_code=413, detail="The file is too large for the space there is.")
                    await asyncio.to_thread(out.write, piece)
        with open(part, "rb") as file:
            start = file.read(16 << 20)
        if not image_loras.looks_like_a_lora(start, size):
            raise HTTPException(status_code=400, detail="This file is not a LoRA.")
        image_loras.write_notes(folder / f"{name}.json", notes)
        os.replace(part, folder / f"{name}.safetensors")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="The download from Hugging Face broke off.") from exc
    finally:
        part.unlink(missing_ok=True)
    return JSONResponse(content={"name": name, "bytes": size}, status_code=201)


@app.get("/v1/images/presets")
async def get_image_presets() -> JSONResponse:
    """Returns curated presets for realistic photo editing and flyer text generation."""
    return JSONResponse(content=SD_PRESETS)


@app.get("/v1/images/edit-recipes")
async def get_image_edit_recipes(model: str = "") -> JSONResponse:
    """What you can change in a photo, and what the chosen model is able to do.

    The panel asks this instead of hardcoding a model name. It is deliberately
    shaped around *changes* ("change the outfit") rather than around models,
    because the old identity-composite feature asked for "scene first, people
    second, face identity third" and was wired to one model -- which is what made
    it both unintuitive and unusable with anything else.

    `model` is optional: with no model the catalogue still comes back, so the UI
    can render the controls before anything is loaded, and simply reports that
    references are unavailable rather than refusing to draw.
    """
    model_name = (model or "").strip()
    return JSONResponse(
        content={
            "recipes": _edit_recipe_summary(),
            "model": model_name,
            "capabilities": model_capabilities(model_name) if model_name else None,
            "reference_families": sorted(_REFERENCE_IMAGE_FAMILIES),
            # Frozen, kept for the legacy preset, not offered as a recipe.
            "legacy_presets": sorted(_LEGACY_IDENTITY_PRESETS),
            "max_reference_images": _MAX_REFERENCE_IMAGES,
        }
    )


@app.post("/v1/images/edits")
async def edit_images(request: Request) -> Response:
    """OpenAI-compatible image edits endpoint. Auto-loads the requested SD model,
    then forwards the multipart request to the stable-diffusion.cpp server."""
    global active_sd_requests, _last_picture_at
    try:
        form = await request.form()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid multipart form data.") from None

    requested_model = str(form.get("model") or "") or default_image_model(edit=True)

    data: dict[str, Any] = {}
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    total_bytes = 0
    for key in form:
        for item in form.getlist(key):
            if isinstance(item, str):
                data.setdefault(key, item)
                continue
            content = await item.read()
            if len(content) > _MAX_EDIT_FILE_BYTES:
                raise HTTPException(status_code=413, detail=f"Image part '{key}' exceeds the 32 MiB limit.")
            total_bytes += len(content)
            files.append(
                (
                    key,
                    (
                        getattr(item, "filename", key),
                        content,
                        getattr(item, "content_type", "application/octet-stream"),
                    ),
                )
            )

    data["model"] = requested_model

    if total_bytes > _MAX_EDIT_TOTAL_BYTES:
        raise HTTPException(status_code=413, detail="Image edit uploads exceed the 128 MiB limit.")
    image_count = count_edit_images(files)
    if image_count == 0:
        raise HTTPException(status_code=400, detail="At least one source image is required.")
    if image_count > _MAX_EDIT_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"At most {_MAX_EDIT_IMAGES} source images are supported (got {image_count}).",
        )

    said = str(data.get("prompt") or "").strip()
    # A model that was taught to swap faces does it, whichever one is chosen on the page.
    drawing = face_drawing_model() if data.get("preset") == "edit.face" else None
    if drawing and drawing[0] != requested_model:
        logger.info("face swap: drawn by %s, which was taught it, instead of %s", drawing[0], requested_model)
        requested_model = data["model"] = drawing[0]
    try:
        data, preset_metadata = _apply_edit_preset(data, image_count, requested_model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    reference_roles = preset_metadata.get("reference_roles")
    if reference_roles is None and data.get("reference_roles"):
        try:
            reference_roles = _parse_reference_roles(data["reference_roles"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    files = normalize_edit_image_parts(files, reference_roles)
    both_photos: tuple[bytes, ...] = ()
    swap = None
    if (_EDIT_RECIPES.get(str(preset_metadata.get("preset"))) or {}).get("place_face"):
        if drawing:
            swap = await prepare_the_swap(files)
            # The LoRA brings its own words, steps and guidance. A wish ("smiling") is added to them;
            # words about which photo is which would contradict them.
            wish = "" if _ABOUT_THE_PHOTOS_RE.search(said) else said
            data.update(prompt=wish, lora=drawing[1], size=f"{swap.side}x{swap.side}", steps="", cfg_scale="")
        else:
            files, both_photos = await put_the_face_in_place(files)
            image_count = 1
    if str(data.get("size") or "auto").strip().lower() == "auto":
        photo = next((part[1] for key, part in files if key in ("image", "image[]")), b"")
        data["size"] = size_like_the_photo(photo)
    is_beloved = str(request.headers.get("X-Beloved-Request", "") or "").strip().lower() in ("1", "true")
    try:
        loras = settle_loras(data, requested_model, as_text=True, is_beloved=is_beloved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    fill_image_defaults(data, requested_model, as_text=True)
    start_edit_from_scratch(data, requested_model)
    order = swap_order(swap, data, loras) if swap else None
    data["prompt"] = name_pictures_like_the_model(str(data.get("prompt") or ""), requested_model, image_count)

    try:
        n_val = int(str(data.get("n", "1")))
    except (TypeError, ValueError):
        n_val = 1
    ok, err = validate_sd_parameters({"size": data.get("size", "512x512"), "n": n_val, "steps": data.get("steps")})
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    if data.get("preset") == "qwen_image_21.identity":
        try:
            width, height = map(int, str(data["size"]).split("x"))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Qwen Image 2.1 requires a WIDTHxHEIGHT size.") from None
        if width % 32 or height % 32:
            raise HTTPException(status_code=400, detail="Qwen Image 2.1 dimensions must be divisible by 32.")

    response_format = str(data.get("response_format", "b64_json")).lower()
    data.pop("preset", None)
    data.pop("reference_roles", None)

    async with active_sd_requests_lock:
        active_sd_requests += 1

    result_data = None
    request_id = ""
    my_turn = False
    try:
        # The turn starts before the model is checked: a request for another model restarts
        # the picture server, which killed the picture somebody else was waiting for.
        my_turn = await sd_execution_lock.acquire()
        await let_people_go_first()
        await _to_the_end(ensure_sd_model_loaded(requested_model))
        request_id = str(uuid.uuid4())[:8]
        register_active_request(
            request_id,
            requested_model or "stable-diffusion",
            "image_edit",
            {"prompt": data.get("prompt", ""), "preset": preset_metadata.get("preset")},
            request_source=getattr(request.state, "request_source", "unknown"),
            client_ip=get_client_ip(request),
        )

        sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
        headers = {"Accept": "application/json", "User-Agent": "alpaca-proxy/1.0"}
        if response_format in _IMAGE_FILE_FORMATS:
            data["response_format"] = "b64_json"

        native_params = extract_sd_native_params(data)
        if loras:
            native_params["lora"] = loras
        if await get_sd_capabilities() is not None:
            data["prompt"] = apply_sd_native_params(str(data.get("prompt", "")), native_params)
        else:
            flat, clean_prompt = _flatten_sd_native_params(str(data.get("prompt", "")), native_params)
            data["prompt"] = clean_prompt
            for key, value in flat.items():
                data.setdefault(key, str(value))
        logger.info(
            "sd edit native params - strength=%s steps=%s negative=%s",
            native_params.get("strength"),
            (native_params.get("sample_params") or {}).get("sample_steps"),
            bool(native_params.get("negative_prompt")),
        )

        if client_sd_httpx:
            try:
                resp = await make_on_the_cards(
                    lambda: ensure_sd_model_loaded(requested_model),
                    lambda: client_sd_httpx.post(
                        f"{sd_url}/sdapi/v1/img2img", json=order, headers=headers, timeout=httpx.Timeout(1800.0, connect=30.0)
                    )
                    if order
                    else client_sd_httpx.post(
                        f"{sd_url}/v1/images/edits",
                        data=data,
                        files=files,
                        headers=headers,
                        timeout=httpx.Timeout(1800.0, connect=30.0),
                    ),
                    _leave_picture_server,
                )
                if resp.status_code >= 400:
                    logger.error(f"sd-server edit error {resp.status_code}: {resp.text}")
                    raise HTTPException(status_code=502, detail=f"sd-server error: {resp.text}")
                result_data = resp.json()
                if swap:
                    result_data = await finish_the_swap(swap, result_data, order, str(data.get("output_format") or "png"))
                if both_photos:
                    await finish_the_face(result_data, *both_photos)
                if isinstance(result_data, dict):
                    result_data.setdefault("model", requested_model)
                    result_data.setdefault("output_format", str(data.get("output_format", "png")))
                    if preset_metadata:
                        result_data.update(preset_metadata)
                    if data.get("seed") not in (None, ""):
                        with suppress(TypeError, ValueError):
                            result_data.setdefault("seed", int(data["seed"]))
                file_resp = _maybe_return_image_file(result_data, response_format)
                if file_resp is not None:
                    return file_resp
                return JSONResponse(content=result_data)
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Failed to forward edit request to sd-server: {e!r}")
                raise HTTPException(
                    status_code=503,
                    detail=f"sd-server edit failed: {e.__class__.__name__}: {e}",
                ) from e
        else:
            raise HTTPException(status_code=503, detail="SD HTTP client is not initialized.")
    finally:
        if my_turn:
            sd_execution_lock.release()
        _last_picture_at = time.monotonic()
        async with active_sd_requests_lock:
            active_sd_requests = max(0, active_sd_requests - 1)
            active_sd_requests_lock.notify_all()

        images = []
        if result_data:
            for item in result_data.get("data", []) or []:
                b64 = item.get("b64_json")
                url = item.get("url")
                if b64:
                    images.append({"type": "b64_json", "data": b64})
                elif url:
                    images.append({"type": "url", "data": url})
        if request_id:
            with active_request_details_lock:
                detail = active_request_details.get(request_id)
                if detail is not None:
                    detail["images"] = images
            if result_data is not None:
                complete_active_request(
                    request_id,
                    final_response=f"Edited {len(images)} image(s).",
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            else:
                complete_active_request(
                    request_id,
                    final_response="Image edit failed.",
                    prompt_tokens=0,
                    completion_tokens=0,
                )


@app.post("/v1/audio/talk")
@app.post("/v1/audio/music")
async def make_music(request: Request) -> Response:
    """A song from the music server, or a conversation from the audio server. It gets both cards for
    that time, in the same turn order as pictures.

    Language model requests wait for it as they wait for a picture, instead of running out of memory.
    """
    global active_sd_requests
    music_url = os.getenv("MUSIC_SERVER_URL", "")
    if not music_url:
        raise HTTPException(status_code=503, detail="No music server is set up (MUSIC_SERVER_URL).")
    body = await request.body()
    order = "talk" if request.url.path.endswith("/talk") else "song"
    if order == "talk":
        music_url = os.getenv("AUDIO_SERVER_URL", "")
        if not music_url:
            raise HTTPException(status_code=503, detail="No audio server is set up (AUDIO_SERVER_URL).")
    with suppress(ValueError, AttributeError):
        if order == "song" and json.loads(body).get("task_type") == "separate":
            # Taking a song apart is not the song model's work, but needs the cards and its turn as much.
            music_url = os.getenv("AUDIO_SERVER_URL") or music_url
    async with active_sd_requests_lock:
        active_sd_requests += 1
    my_turn = False
    try:
        my_turn = await sd_execution_lock.acquire()
        await let_people_go_first()
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(1800.0, connect=5.0), transport=router_transport()
        ) as client:
            # Asked first: nobody's model is put aside for a server that is not there.
            (await client.get(f"{music_url}/health")).raise_for_status()

            async def clear() -> None:
                async with vram_monitoring_lock:
                    picture_model = active_sd_model
                if not PROXY_CO_RESIDENT_SD:
                    async with router_model_lock:
                        pass  # A model that is loading right now finishes first, see ensure_sd_model_loaded.
                async with backend_swap_lock:
                    await _clear_the_cards_of_language_models()
                    if picture_model is not None:
                        await _unload_sd_now()

            await clear()
            answer = await make_on_the_cards(
                clear,
                lambda: client.post(f"{music_url}/{order}", content=body, headers={"Content-Type": "application/json"}),
                lambda: client.delete(f"{music_url}/{order}"),
                "conversation" if order == "talk" else order,
            )
    except httpx.HTTPError as exc:
        logger.error(f"music server: {exc!r}")
        raise HTTPException(status_code=503, detail="The music server does not answer.") from exc
    finally:
        if my_turn:
            sd_execution_lock.release()
        async with active_sd_requests_lock:
            active_sd_requests = max(0, active_sd_requests - 1)
            active_sd_requests_lock.notify_all()
    if answer.status_code >= 400:
        logger.error(f"music server error {answer.status_code}: {answer.text[:300]}")
    kept = {name: answer.headers[name] for name in ("X-Song",) if name in answer.headers}
    return Response(answer.content, answer.status_code, kept, answer.headers.get("Content-Type"))


@app.post("/v1/images/generations")
async def generate_images(request: Request) -> JSONResponse:
    """OpenAI-compatible image generations endpoint. Fully protected by O.O.D.A loop and queue."""
    global active_sd_requests, _last_picture_at
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from None

    # 1. Validate parameters first
    is_valid, err_msg = validate_sd_parameters(payload)
    if not is_valid:
        raise HTTPException(status_code=400, detail=err_msg)

    # Left out or null, as every tool of a workspace sends it: the household's own.
    requested_model = payload["model"] = payload.get("model") or default_image_model()
    is_beloved = str(request.headers.get("X-Beloved-Request", "") or "").strip().lower() in ("1", "true")
    try:
        loras = settle_loras(payload, requested_model, is_beloved=is_beloved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    fill_image_defaults(payload, requested_model)

    # Claim the SD slot BEFORE ensure/load so unload_sd_model() cannot restart
    # sd-server under us while shared-llm auto-load races the same VRAM.
    async with active_sd_requests_lock:
        active_sd_requests += 1

    result_data = None
    request_id = ""
    my_turn = False
    try:
        # The turn starts before the model is checked: a request for another model restarts
        # the picture server, which killed the picture somebody else was waiting for.
        my_turn = await sd_execution_lock.acquire()
        await let_people_go_first()
        await _to_the_end(ensure_sd_model_loaded(requested_model))

        # Translate the OpenAI-shaped quality fields into the native block sd-server
        # actually reads (see extract_sd_native_params). Without this, steps, CFG,
        # seed, sampler and the negative prompt are accepted and then ignored.
        native_params = extract_sd_native_params(payload)
        if loras:
            native_params["lora"] = loras
        if native_params and await get_sd_capabilities() is not None:
            payload = {k: v for k, v in payload.items() if k not in _SD_NATIVE_PARAM_PATHS}
            payload["prompt"] = apply_sd_native_params(str(payload.get("prompt", "")), native_params)

        # Track this request in the Active Requests UI (so SD generations are visible
        # alongside LLM chat/completion requests).
        request_id = str(uuid.uuid4())[:8]
        register_active_request(
            request_id,
            requested_model or "stable-diffusion",
            "image_generation",
            payload,
            request_source=getattr(request.state, "request_source", "unknown"),
            client_ip=get_client_ip(request),
        )

        logger.info(f"Forwarding image generation request: {payload}")
        sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "alpaca-proxy/1.0",
        }

        if client_sd_httpx:
            try:
                resp = await make_on_the_cards(
                    lambda: ensure_sd_model_loaded(requested_model),
                    lambda: client_sd_httpx.post(
                        f"{sd_url}/v1/images/generations",
                        json=payload,
                        headers=headers,
                        # Qwen on the 4060 can take 10+ min under VRAM pressure.
                        timeout=httpx.Timeout(1800.0, connect=30.0),
                    ),
                    _leave_picture_server,
                )
                if resp.status_code >= 400:
                    logger.error(f"sd-server error {resp.status_code}: {resp.text}")
                    raise HTTPException(status_code=502, detail=f"sd-server error: {resp.text}")
                result_data = resp.json()
                return JSONResponse(content=result_data)
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Failed to forward request to sd-server: {e!r}")
                raise HTTPException(
                    status_code=503,
                    detail=f"sd-server generation failed: {e.__class__.__name__}: {e}",
                ) from e
        else:
            raise HTTPException(status_code=503, detail="SD HTTP client is not initialized.")
    finally:
        if my_turn:
            sd_execution_lock.release()
        _last_picture_at = time.monotonic()
        async with active_sd_requests_lock:
            active_sd_requests = max(0, active_sd_requests - 1)
            active_sd_requests_lock.notify_all()

        # Record the generated image(s) into the request history for the UI.
        images = []
        if result_data:
            for item in result_data.get("data", []) or []:
                b64 = item.get("b64_json")
                url = item.get("url")
                if b64:
                    images.append({"type": "b64_json", "data": b64})
                elif url:
                    images.append({"type": "url", "data": url})
        if request_id:
            with active_request_details_lock:
                detail = active_request_details.get(request_id)
                if detail is not None:
                    detail["images"] = images
            if result_data is not None:
                complete_active_request(
                    request_id,
                    final_response=f"Generated {len(images)} image(s).",
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            else:
                complete_active_request(
                    request_id,
                    final_response="Image generation failed.",
                    prompt_tokens=0,
                    completion_tokens=0,
                )


# --------------------------------------------------------------------------- video generations
# OpenAI-compatible video generations endpoint. Supports text-to-video,
# prompt-driven subject-motion video/GIF from reference images, and AI motion
# stitching across ordered keyframes with optional reference audio and
# output_format (video/gif).
#
# Request body (OpenAI-shaped):
#   model                  - picture model name
#   prompt                 - text prompt describing motion/subject
#   ref_images             - array of reference image base64 data URLs or file paths
#   init_image             - optional first frame / base frame for motion stitching
#   end_image              - optional last frame / end frame for motion stitching
#   keyframes              - ordered list of keyframe image references (for AI motion stitch)
#   ref_audios             - optional array of reference audio base64 data
#   output_format          - "video" or "gif" (default: "video")
#   frames                 - number of frames
#   fps                    - frames per second
#   size                   - "WIDTHxHEIGHT"
#   seed                   - random seed
#   temporal_tiling        - temporal tiling factor
#
# Motion stitching flow (keyframes provided):
#   1. For each adjacent pair (keyframes[i], keyframes[i+1]), generate a motion clip
#      using init_image->end_image (or the keyframe pair themselves), with optional
#      ref_images for identity consistency.
#   2. Concatenate all clips into one continuous video, dropping duplicate boundary
#      frames so there are no slideshow cuts or camera fades.
#   3. If output_format is "gif", encode the concatenated frames as an animated GIF.
#
# Text-to-video flow (no keyframes, may have ref_images):
#   1. Generate motion from the prompt with optional ref_images.
#   2. If init_image/end_image are provided, use them as start/end frames.
#   3. Optionally combine with ref_audios for synchronized audio.
#   4. Encode per output_format.

_SD_VIDEO_NATIVE_PARAM_PATHS: dict[str, tuple[str, ...]] = {
    "negative_prompt": ("negative_prompt",),
    "seed": ("seed",),
    "clip_skip": ("clip_skip",),
    "strength": ("strength",),
    "batch_count": ("batch_count",),
    "steps": ("sample_params", "sample_steps"),
    "sample_steps": ("sample_params", "sample_steps"),
    "sampler": ("sample_params", "sample_method"),
    "sample_method": ("sample_params", "sample_method"),
    "scheduler": ("sample_params", "scheduler"),
    "eta": ("sample_params", "eta"),
    "guidance": ("sample_params", "guidance", "txt_cfg"),
    "cfg_scale": ("sample_params", "guidance", "txt_cfg"),
    "img_cfg": ("sample_params", "guidance", "img_cfg"),
    "distilled_guidance": ("sample_params", "guidance", "distilled_guidance"),
    "cache_mode": ("cache_mode",),
    "cache_option": ("cache_option",),
    "hires_enabled": ("hires", "enabled"),
    "hires_upscaler": ("hires", "upscaler"),
    "hires_scale": ("hires", "scale"),
    "hires_steps": ("hires", "steps"),
    "hires_denoising_strength": ("hires", "denoising_strength"),
    "output_format": ("output_format",),
    "output_compression": ("output_compression",),
    "frames": ("frames",),
    "fps": ("fps",),
    "temporal_tiling": ("temporal_tiling",),
}

_SD_VIDEO_NUMERIC_PARAMS = {
    "seed": int,
    "clip_skip": int,
    "strength": float,
    "batch_count": int,
    "steps": int,
    "sample_steps": int,
    "eta": float,
    "guidance": float,
    "cfg_scale": float,
    "img_cfg": float,
    "distilled_guidance": float,
    "hires_scale": float,
    "hires_steps": int,
    "hires_denoising_strength": float,
    "frames": int,
    "fps": int,
    "temporal_tiling": int,
}

_SD_VIDEO_BOOL_PARAMS = {"hires_enabled"}


def _coerce_sd_video_param(key: str, value: Any) -> Any:
    """Coerce a request value to the type the native schema expects, or None to skip it."""
    if value is None or value == "":
        return None
    if key in _SD_VIDEO_BOOL_PARAMS:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    caster = _SD_VIDEO_NUMERIC_PARAMS.get(key)
    if caster is None:
        return value
    try:
        coerced = caster(float(value))
    except (TypeError, ValueError):
        return None
    if key == "seed" and coerced < 0:
        return None
    return coerced


def _nest(target: dict, path: tuple[str, ...], value: Any) -> None:
    for segment in path[:-1]:
        target = target.setdefault(segment, {})
    target[path[-1]] = value


def extract_sd_video_native_params(source: dict) -> dict:
    """Pull native sd.cpp video parameters out of an OpenAI-shaped request body."""
    native: dict[str, Any] = {}
    for key, path in _SD_VIDEO_NATIVE_PARAM_PATHS.items():
        if key not in source:
            continue
        value = _coerce_sd_video_param(key, source[key])
        if value is None:
            continue
        _nest(native, path, value)
    return native


def apply_sd_video_native_params(prompt: str, native: dict) -> str:
    """Return the prompt carrying `native` inside its <sd_cpp_extra_args> block.

    A block the caller already embedded is preserved and wins on conflicts, so
    an explicit native request is never overwritten by a translated field.
    """
    prompt = prompt or ""
    match = _SD_EXTRA_ARGS_RE.search(prompt)
    existing: dict = {}
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                existing = parsed
        except ValueError:
            logger.warning("Ignoring malformed sd_cpp_extra_args block: %s", match.group(1)[:200])
        prompt = _SD_EXTRA_ARGS_RE.sub("", prompt).strip()
    merged = _deep_merge(native, existing)
    if not merged:
        return prompt
    return f"{prompt}<sd_cpp_extra_args>{json.dumps(merged, separators=(',', ':'))}</sd_cpp_extra_args>"


async def get_sd_video_capabilities() -> dict | None:
    """Query sd-server for video generation capabilities."""
    sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
    if not client_sd_httpx:
        return None
    try:
        resp = await client_sd_httpx.get(f"{sd_url}/sdcpp/v1/capabilities", timeout=3.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        logger.debug(f"Failed to fetch sd-server video capabilities: {e!r}")
    return None


# ---------------------------------------------------------------------------
# Video Studio: native sd.cpp job handling, AI motion stitching, GIF output
# ---------------------------------------------------------------------------

_SD_VIDEO_POLL_MAX_S = float(os.getenv("SD_VIDEO_POLL_MAX_S", "3600"))
_SD_VIDEO_POLL_STEP_S = 0.5
_SD_VIDEO_TERMINAL_STATES = ("completed", "failed", "cancelled")


def video_clips_dir() -> Path:
    """Where finished clips are kept.

    Under DATA_DIR so the dashboard (``./data:/app/data``) and the proxy share
    one directory; the proxy container has no other writable bind mount.
    """
    base = Path(os.getenv("DATA_DIR", "data")) / "video_clips"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _decode_image_data(value: Any) -> bytes | None:
    """Bytes of a ``data:`` URL, a bare base64 blob or a filesystem path."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    candidate = Path(text)
    if len(text) < 4096 and candidate.is_file():
        try:
            return candidate.read_bytes()
        except OSError:
            return None
    try:
        return base64.b64decode(text, validate=False)
    except (ValueError, TypeError):
        return None


def _as_data_url(value: Any, mime: str = "image/png") -> str | None:
    """Normalise an image reference to a ``data:`` URL the native server accepts."""
    raw = _decode_image_data(value)
    if not raw:
        return None
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def plan_motion_stitch(keyframes: list[Any]) -> list[dict[str, Any]]:
    """One FLF2V segment per adjacent keyframe pair: start frame -> end frame.

    Two keyframes give one clip; N keyframes give N-1 clips joined end to end,
    which is the motion stitch. Fewer than two keyframes means there is nothing
    to stitch, so the caller falls back to the single init/end pair.
    """
    starts = [_as_data_url(frame) for frame in keyframes]
    starts = [frame for frame in starts if frame]
    return [
        {"init_image": starts[i], "end_image": starts[i + 1]}
        for i in range(max(0, len(starts) - 1))
    ]


def stitch_frame_lists(clips: list[list[Any]]) -> list[Any]:
    """Concatenate clip frame lists, dropping the duplicate at each boundary.

    Each generated clip starts on the keyframe the previous clip ended on, so
    the shared frame is emitted once. Without this the joined video stutters for
    one frame at every seam.
    """
    stitched: list[Any] = []
    for clip in clips:
        frames = [frame for frame in (clip or []) if frame is not None]
        if not frames:
            continue
        if stitched and stitched[-1] == frames[0]:
            frames = frames[1:]
        stitched.extend(frames)
    return stitched


def stitch_video_files(paths: list[Path], out_path: Path) -> Path | None:
    """Join mp4/webm clips into one file with ffmpeg, dropping boundary duplicates.

    The clips come from FLF2V pairs, so each one repeats the last frame of the
    one before it. The ``trim=start_frame=1`` filter drops the first frame of
    every clip after the first, which is the duplicate the stitch would
    otherwise show twice.
    """
    paths = [p for p in paths if p and p.is_file() and p.stat().st_size]
    if not paths:
        return None
    if len(paths) == 1:
        try:
            shutil.copyfile(paths[0], out_path)
            return out_path
        except OSError as e:
            logger.warning("Could not copy single clip: %r", e)
            return paths[0]
    inputs: list[str] = []
    filter_parts: list[str] = []
    for index, path in enumerate(paths):
        inputs.extend(["-i", str(path)])
        # trim=start_frame=1 on every clip after the first drops the boundary frame.
        keep = "trim=start_frame=1," if index else ""
        filter_parts.append(f"[{index}:v]{keep}setpts=N/FRAME_RATE/TB[v{index}]")
    joined = "".join(f"[v{i}]" for i in range(len(paths)))
    filter_parts.append(f"{joined}concat=n={len(paths)}:v=1:a=0[out]")
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[out]", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("ffmpeg stitch failed: %r", e)
        return None
    if done.returncode != 0 or not out_path.is_file():
        logger.warning("ffmpeg stitch returned %s: %s", done.returncode, (done.stderr or "")[:400])
        return None
    return out_path


def encode_gif(frame_paths: list[Path], out_path: Path, fps: int = 8) -> Path | None:
    """Encode PNG frames into one animated GIF with Pillow.

    Image Studio already ships Pillow in this image, and a GIF needs no ffmpeg.
    """
    try:
        from PIL import Image
    except ImportError:
        logger.warning("Pillow is not available: cannot encode a GIF")
        return None
    frames = []
    try:
        for path in frame_paths:
            if path and path.is_file():
                frames.append(Image.open(path).convert("RGB"))
    except OSError as e:
        logger.warning("Could not read GIF frame: %r", e)
        return None
    if not frames:
        return None
    delay = max(1, round(1000 / max(1, fps)))
    try:
        first, rest = frames[0], frames[1:]
        first.save(out_path, save_all=True, append_images=rest, duration=delay, loop=0)
    except (OSError, ValueError) as e:
        logger.warning("GIF encode failed: %r", e)
        return None
    finally:
        for frame in frames:
            with suppress(Exception):
                frame.close()
    return out_path


def _frames_from_blob(raw: bytes, out_dir: Path, index: int, fps: int | None = None) -> list[Path]:
    """PNG/GIF frames, or decoded video frames, as PNG files on disk."""
    suffix, _mime = _guess_container(raw)
    if suffix in (".webm", ".avi", ".mp4"):
        if not shutil.which("ffmpeg"):
            return []
        try:
            src = out_dir / f"source-{index:04d}{suffix}"
            src.write_bytes(raw)
            target_fps = max(1, min(int(fps or 8), 15))
            pattern = out_dir / f"frame-{index:04d}-%04d.png"
            done = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-i", str(src),
                    "-vf", f"fps={target_fps}",
                    "-an", str(pattern),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if done.returncode != 0:
                logger.debug("ffmpeg frame extraction failed for %s: %s", suffix, (done.stderr or "")[:200])
                return []
            return sorted(out_dir.glob(f"frame-{index:04d}-*.png"))
        except Exception as e:
            logger.debug("Could not decode video frames from %s: %r", suffix, e)
            return []
    if suffix not in (".png", ".gif"):
        return []
    try:
        from PIL import Image
    except ImportError:
        return []
    written: list[Path] = []
    try:
        with Image.open(io.BytesIO(raw)) as image:
            for number in range(getattr(image, "n_frames", 1)):
                try:
                    image.seek(number)
                except EOFError:
                    break
                path = out_dir / f"frame-{index:04d}-{number:04d}.png"
                image.convert("RGB").save(path)
                written.append(path)
    except (OSError, ValueError) as e:
        logger.debug("Not a frame sequence: %r", e)
    return written


def _stitch_takes(
    takes: list,
    model: str,
    output_format: str,
    fps: int,
    *,
    ephemeral: bool = False,
    keep_audio: bool = True,
    restore_profiles: list[list[bytes]] | None = None,
    start_image_bytes: bytes | None = None,
    cast: str | None = None,
) -> dict[str, Any]:
    """Join several FLF2V takes into one clip, dropping duplicate boundary frames.

    Frames stitch with Pillow (always present here); whole container clips need
    ffmpeg, which the proxy image does not ship, so a build without it falls back
    to the frame path instead of returning a broken join. When ``ephemeral`` is
    True, nothing is persisted into ``video_clips_dir()`` and all temporary work
    files live in a short-lived TemporaryDirectory removed on exit. When
    ``restore_profiles`` is given and ffmpeg is present, every video take blob is
    post-processed for portrait restoration before it is joined.
    """
    with tempfile.TemporaryDirectory(prefix="alpaca-stitch-") as tmp_dir:
        workdir = Path(tmp_dir)
        clip_blobs: list[bytes] = []
        frame_lists: list[list[Path]] = []
        for index, (items, _answer) in enumerate(takes):
            blob = None
            for item in items:
                blob = _b64_to_bytes(item.get("b64_json") or "")
                if blob:
                    break
            if not blob:
                continue
            if restore_profiles and output_format == "video":
                restored = _restore_take_blob(
                    blob, restore_profiles, keep_audio=keep_audio,
                    start_image_bytes=start_image_bytes, cast=cast,
                )
                if restored:
                    blob = restored
            clip_blobs.append(blob)
            if output_format == "gif":
                frames = _frames_from_blob(blob, workdir, index, fps=fps)
                if frames:
                    frame_lists.append(frames)

        stitched_frames = stitch_frame_lists(frame_lists) if frame_lists else []
        out_bytes: bytes | None = None
        out_format = output_format
        if output_format == "video" and len(clip_blobs) == len(takes):
            if not shutil.which("ffmpeg"):
                raise HTTPException(
                    status_code=503,
                    detail="Video stitching requires ffmpeg, but ffmpeg is not installed in the proxy container.",
                )
            clip_paths = []
            for index, blob in enumerate(clip_blobs):
                suffix, _mime = _guess_container(blob)
                path = workdir / f"clip-{index:04d}{suffix}"
                path.write_bytes(blob)
                clip_paths.append(path)
            joined = stitch_video_files(clip_paths, workdir / "stitched.mp4")
            if joined is not None:
                out_bytes = joined.read_bytes()
                out_format = "video"
            if out_bytes is None:
                raise HTTPException(
                    status_code=502,
                    detail="Video stitching failed: ffmpeg could not join the generated clips.",
                )

        if out_bytes is None and stitched_frames:
            encoded = encode_gif(stitched_frames, workdir / "stitched.gif", fps)
            if encoded is not None:
                out_bytes = encoded.read_bytes()
                out_format = "gif"

        if out_bytes is None:
            # Nothing could be joined: hand back the first take rather than an error.
            items, answer = takes[0]
            items = _persist_take_items(
                items, model, output_format, keep_audio=keep_audio, ephemeral=ephemeral, fps=fps
            )
            return {**answer, "data": items, "stitched": False}

        if ephemeral:
            _suffix, mime = _guess_container(out_bytes)
            if out_format == "gif":
                mime = "image/gif"
            elif out_format == "video" and mime == "application/octet-stream":
                mime = "video/mp4"
            return {
                "id": f"stitch-{uuid.uuid4().hex[:8]}",
                "object": "video",
                "model": model,
                "stitched": True,
                "segments": len(takes),
                "data": [
                    {
                        "mime": mime,
                        "b64_json": base64.b64encode(out_bytes).decode("ascii"),
                    }
                ],
            }

        saved = _save_clip_bytes(out_bytes, model, out_format, fps=fps)
        if saved is None:
            raise HTTPException(status_code=502, detail="Could not save stitched video clip.")

        return {
            "id": f"stitch-{uuid.uuid4().hex[:8]}",
            "object": "video",
            "model": model,
            "stitched": True,
            "segments": len(takes),
            "data": [
                {
                    "url": saved["url"],
                    "filename": saved["filename"],
                    "mime": saved["mime"],
                    "b64_json": base64.b64encode(out_bytes).decode("ascii"),
                }
            ],
        }


class _TransientSdTake(HTTPException):
    """A video take lost to an sd-server restart or eviction (for example a voice or a song
    took the cards mid-render). The take is worth another try; the finished ones are kept."""


#: How many times one lost take is tried again, and the pause that lets sd-server come back.
_TAKE_MAX_RETRIES = 2
_TAKE_RETRY_PAUSE_S = 5.0


async def _poll_sd_video_job(sd_url: str, job_id: str, headers: dict) -> dict:
    """Follow one native video job until it finishes, fails or is cancelled."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _SD_VIDEO_POLL_MAX_S
    last: dict = {"id": job_id, "status": "queued"}
    while loop.time() < deadline:
        try:
            resp = await client_sd_httpx.get(f"{sd_url}/sdcpp/v1/jobs/{job_id}", headers=headers, timeout=30.0)
        except httpx.TransportError as exc:
            # sd-server went away mid-render (restarted or evicted for another model).
            raise _TransientSdTake(status_code=502, detail=f"sd-server went away during the render: {exc.__class__.__name__}") from exc
        if resp.status_code == 404:
            # A restarted sd-server no longer knows the job.
            raise _TransientSdTake(status_code=502, detail="sd-server lost the video job (restarted)")
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"sd-server job lookup failed: {resp.text}")
        data = resp.json()
        if isinstance(data, dict):
            last = data
        status = str((data or {}).get("status", "")).lower()
        if status in ("completed", "succeeded", "done"):
            return data
        if status in ("failed", "cancelled", "canceled"):
            reason = data.get("error") or data.get("message") or status
            raise _TransientSdTake(status_code=502, detail=f"sd-server video job {status}: {reason}")
        await asyncio.sleep(_SD_VIDEO_POLL_STEP_S)
    raise HTTPException(status_code=504, detail=f"sd-server video job {job_id} did not finish in time ({last.get('status')})")


def _job_media(data: dict) -> list[dict[str, Any]]:
    """Normalise a finished job into the OpenAI-shaped ``data`` list."""
    if not isinstance(data, dict):
        return []
    items = data.get("data")
    if isinstance(items, list) and items:
        return [item for item in items if isinstance(item, dict)]
    result = data.get("result")
    if isinstance(result, dict):
        if result.get("b64_json"):
            item: dict[str, Any] = {"b64_json": result["b64_json"], "output_format": result.get("output_format", "video")}
            if result.get("mime_type"):
                item["mime"] = result["mime_type"]
            return [item]
        if result.get("url"):
            return [{"url": result["url"], "output_format": result.get("output_format", "video")}]
        media = result.get("media")
        if isinstance(media, list) and media:
            extracted = []
            for entry in media:
                if isinstance(entry, dict) and (entry.get("b64_json") or entry.get("url")):
                    item = dict(entry)
                    if item.get("mime_type") and not item.get("mime"):
                        item["mime"] = item["mime_type"]
                    extracted.append(item)
            if extracted:
                return extracted
    return []


def _b64_to_bytes(value: str) -> bytes | None:
    """Decode a base64 blob with or without a ``data:`` prefix."""
    if not isinstance(value, str) or not value:
        return None
    text = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    try:
        return base64.b64decode(text)
    except (ValueError, TypeError):
        return None


def _guess_container(raw: bytes) -> tuple[str, str]:
    """(suffix, mime) of a generated blob, from its magic bytes."""
    if raw.startswith(b"\x89PNG"):
        return ".png", "image/png"
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg", "image/jpeg"
    if raw.startswith(b"GIF8"):
        return ".gif", "image/gif"
    if raw[4:8] == b"ftyp":
        return ".mp4", "video/mp4"
    if raw.startswith(b"\x1aE\xdf\xa3"):
        return ".webm", "video/webm"
    if raw[:4] == b"RIFF" and raw[8:12] == b"AVI ":
        return ".avi", "video/x-msvideo"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp", "image/webp"
    return ".bin", "application/octet-stream"


def _transcode_video_to_mp4(raw: bytes, src_suffix: str, keep_audio: bool = True) -> bytes | None:
    """Convert non-universal containers (sd-server AVI or VP8 WebM) into H.264 MP4."""
    if not raw or not shutil.which("ffmpeg"):
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="alpaca-transcode-") as tmp_dir:
            workdir = Path(tmp_dir)
            src = workdir / f"in{src_suffix}"
            dst = workdir / "out.mp4"
            src.write_bytes(raw)
            audio_flags = ["-c:a", "aac", "-b:a", "128k"] if keep_audio else ["-an"]
            done = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-i", str(src),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-pix_fmt", "yuv420p",
                    *audio_flags,
                    "-movflags", "+faststart",
                    str(dst),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if done.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
                return dst.read_bytes()
            logger.warning("ffmpeg %s->MP4 transcode returned %s: %s", src_suffix, done.returncode, (done.stderr or "")[:400])
            return None
    except Exception as e:
        logger.warning("ffmpeg %s->MP4 transcode failed: %r", src_suffix, e)
        return None


def _transcode_video_to_gif(raw: bytes, src_suffix: str, fps: int = 8) -> bytes | None:
    """Convert a video container into a real animated GIF with ffmpeg."""
    if not raw or not shutil.which("ffmpeg"):
        return None
    target_fps = max(1, min(int(fps or 8), 15))
    try:
        with tempfile.TemporaryDirectory(prefix="alpaca-gif-") as tmp_dir:
            workdir = Path(tmp_dir)
            src = workdir / f"in{src_suffix}"
            dst = workdir / "out.gif"
            src.write_bytes(raw)
            done = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-i", str(src),
                    "-filter_complex",
                    f"[0:v]fps={target_fps},split[s0][s1];"
                    "[s0]palettegen=max_colors=256:stats_mode=diff[p];"
                    "[s1][p]paletteuse=dither=bayer:bayer_scale=5[out]",
                    "-map", "[out]", "-loop", "0", "-an", str(dst),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if done.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
                data = dst.read_bytes()
                if data.startswith(b"GIF8"):
                    return data
                logger.warning("ffmpeg %s->GIF produced unexpected bytes", src_suffix)
                return None
            logger.warning("ffmpeg %s->GIF transcode returned %s: %s", src_suffix, done.returncode, (done.stderr or "")[:400])
            return None
    except Exception as e:
        logger.warning("ffmpeg %s->GIF transcode failed: %r", src_suffix, e)
        return None


def _video_profile_info(requested_model: str) -> tuple[dict[str, Any], bool]:
    """Return ``(video_defaults, is_ltx)`` from the model's .profile.json if available."""
    wanted = public_model_name(requested_model).lower()
    profile: dict[str, Any] = {}
    for name, blob, _meta in iter_all_sd_models():
        if name == requested_model or public_model_name(name).lower() == wanted:
            profile = get_model_profile(blob) or {}
            break
    defaults = profile.get("video_defaults") if isinstance(profile.get("video_defaults"), dict) else {}
    video_family = str(profile.get("video_family") or "").lower()
    is_ltx = "ltx" in requested_model.lower() or video_family.startswith("ltx")
    return dict(defaults), is_ltx


def _aspect_matched_video_size(image_value: Any, default_w: int, default_h: int) -> tuple[int, int]:
    """Choose (width, height) matching an input photo's aspect ratio at the default pixel budget."""
    raw = _decode_image_data(image_value)
    if not raw:
        return default_w, default_h
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            iw, ih = img.size
        if iw <= 0 or ih <= 0:
            return default_w, default_h
        aspect = max(0.55, min(1.82, iw / ih))
        area = float(default_w * default_h)
        w = max(256, min(1024, round((area * aspect) ** 0.5 / 32.0) * 32))
        h = max(256, min(1024, round((area / aspect) ** 0.5 / 32.0) * 32))
        return w, h
    except Exception:
        return default_w, default_h


def _snap_video_frames(count: int, is_ltx: bool, *, cap_derived: bool = False) -> int:
    """Snap frame counts to LTX-2's 8*k+1 temporal requirement."""
    if not is_ltx:
        return max(1, int(count))
    snapped = max(17, round((max(1, int(count)) - 1) / 8.0) * 8 + 1)
    if cap_derived:
        snapped = min(121, snapped)
    return snapped


# ---------------------------------------------------------------------------
# High-quality two-stage LTX pipeline via sd-server DGL
# ---------------------------------------------------------------------------

#: DGL script template origin: stable-diffusion.cpp commit
#: 400a53052b71177602590abfb33f8a39829d7d0a,
#: dgl-templates/ltx2/ltx-2-5-distilled-2-stage.dgl
_LTX_LATENT_UPSCALER_NAME = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
_DGL_MAX_FRAMES = 121
_DGL_MAX_SIDE = 1280
_DGL_TARGET_MEGAPIXEL = 921600.0  # ~0.9 MP
_DGL_DRAFT_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
_DGL_DRAFT_STEPS = len(_DGL_DRAFT_SIGMAS) - 1
_DGL_ENDPOINT = "/sdcpp/v1/dgl/jobs"
_DGL_JOB_ENDPOINT = "/sdcpp/v1/jobs/{}"


def _dgl_output_size(width: int, height: int, image_value: Any = None) -> tuple[int, int]:
    """High-quality DGL output size: multiples of 64, max side 1280, ~0.9 MP, aspect preserved.

    Never blindly upscales to a large fixed size; the target stays near 0.9 MP at the
    input's aspect ratio (clamped to a sane range), with the longest side capped at 1280.
    """
    raw = _decode_image_data(image_value) if image_value else None
    if raw:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as img:
                iw, ih = img.size
            if iw > 0 and ih > 0:
                width, height = iw, ih
        except Exception:
            pass
    aspect = max(0.55, min(1.82, width / max(1, height)))
    w = max(64, round((_DGL_TARGET_MEGAPIXEL * aspect) ** 0.5 / 64.0) * 64)
    h = max(64, round((_DGL_TARGET_MEGAPIXEL / aspect) ** 0.5 / 64.0) * 64)
    if max(w, h) > _DGL_MAX_SIDE:
        k = _DGL_MAX_SIDE / max(w, h)
        w = max(64, round(w * k / 64.0) * 64)
        h = max(64, round(h * k / 64.0) * 64)
    return int(w), int(h)


def _dgl_required_components(requested_model: str, with_audio: bool) -> dict[str, str | None]:
    """Resolve the DGL pipeline's model/VAE/upscaler/text-encoder/audio-VAE paths.

    Paths come from the installed model's profile and the router companions folder
    (``resolve_companion_path``), never hardcoded household names or external URLs.
    Raises ``HTTPException(502)`` with actionable detail when a required component
    is missing on this deployment.
    """
    model_path = find_local_model_file(requested_model)
    if not model_path:
        raise HTTPException(
            status_code=502,
            detail=(
                f"quality=high needs the LTX-2.5 distilled model '{requested_model}' installed locally; "
                "install it and run reindex, or use quality=draft."
            ),
        )
    profile = get_model_profile(model_path) or {}
    vae_path = resolve_companion_path(profile.get("vae") or profile.get("vae_path") or "")
    text_encoder_path = resolve_companion_path(
        profile.get("t5xxl") or profile.get("clip_l") or profile.get("text_encoder") or ""
    )
    if not text_encoder_path:
        # LTX-2.5 keeps no separate T5/CLIP-L companion: its text encoder is
        # the LLM companion itself (sd.cpp loads it as --llm single-stage and
        # as the DGL text encoder), so accept the profile's llm entry.
        text_encoder_path = resolve_companion_path(profile.get("llm") or "")
    upscaler_path = resolve_companion_path(_LTX_LATENT_UPSCALER_NAME)
    if not upscaler_path:
        # The shipped layout keeps latent upscalers in the upscalers folder.
        upscaler_dir = resolve_companion_path(
            os.path.basename(str(profile.get("hires_upscalers_dir") or "upscalers").replace("\\", "/"))
        )
        if upscaler_dir and os.path.isdir(upscaler_dir):
            candidate = os.path.join(upscaler_dir, _LTX_LATENT_UPSCALER_NAME)
            if os.path.exists(candidate):
                upscaler_path = candidate
    audio_vae_path = (
        resolve_companion_path(profile.get("audio_vae_path") or profile.get("audio_vae") or "")
        if with_audio
        else None
    )

    missing: list[str] = []
    if not vae_path:
        missing.append("VAE companion")
    if not text_encoder_path:
        missing.append("text encoder (T5/CLIP-L companion)")
    if not upscaler_path:
        missing.append(f"latent upscaler {_LTX_LATENT_UPSCALER_NAME}")
    if with_audio and not audio_vae_path:
        missing.append("audio VAE companion")
    if missing:
        raise HTTPException(
            status_code=502,
            detail=(
                "quality=high DGL pipeline is missing installed component(s): "
                + ", ".join(missing)
                + ". Install them under the router models companions folder and reindex, "
                "or use quality=draft for the single-stage vid_gen path."
            ),
        )
    return {
        "model_path": model_path,
        "vae_path": vae_path,
        "text_encoder_path": text_encoder_path,
        "upscaler_path": upscaler_path,
        "audio_vae_path": audio_vae_path,
    }


def _dgl_lora_paths(loras: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """The absolute LoRA safetensors paths and strengths for the selected video LoRAs."""
    pairs: list[tuple[str, float]] = []
    for lora in loras or []:
        path = str(lora.get("path") or "")
        if path:
            try:
                strength = float(lora.get("strength") or 1.0)
            except (TypeError, ValueError):
                strength = 1.0
            pairs.append((path, strength))
    return pairs


# The official sd.cpp DGL template for the LTX-2.5 distilled two-stage
# pipeline (dgl-templates/ltx2/ltx-2-5-distilled-2-stage.dgl), kept verbatim.
# One low-resolution draft pass at the fixed distilled sigmas, a 2x latent
# spatial upscale, then a refinement pass at the last four sigmas; the clip
# is muxed with synchronized audio and saved by the server.
_DGL_LTX_DISTILLED_2_STAGE_TEMPLATE = """\
# version: 0.0.0
# docs/models/ltx2.md — LTX-2.5 distilled two-stage video with optional first and last frames

var {
    # @input {"type":"model","label":"Distilled diffusion model","category":"diffusion_models"}
    model_path = "models/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
    # @input {"type":"model","label":"Text encoder","category":"text_encoders"}
    text_path = "models/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
    # @input {"type":"model","label":"VAE","category":"vae"}
    vae_path = "models/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    # @input {"type":"model","label":"Audio VAE","category":"vae"}
    audio_vae_path = "models/vae/ltx-2.5-audio-vae-bf16.safetensors"
    # @input {"type":"text","label":"2x spatial latent upscaler"}
    hires_model_path = "models/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    # @input {"type":"model","label":"LoRAs","category":"loras","list":true,"pair":"lora_strengths"}
    lora_paths = []
    # @input {"type":"number","label":"LoRA strength","list":true,"default":1}
    lora_strengths = []

    # @input {"type":"image","label":"First frame (optional)","list":true,"max":1}
    first_frame_paths = []
    # @input {"type":"integer","label":"First frame mode (0 Auto, 1 Replace, 2 Guide)","min":0,"max":2}
    first_frame_mode = 0
    # @input {"type":"number","label":"First frame strength","min":0,"max":1}
    first_frame_strength = 1.0
    # @input {"type":"image","label":"Last frame (optional)","list":true,"max":1}
    last_frame_paths = []
    # @input {"type":"number","label":"Last frame strength","min":0,"max":1}
    last_frame_strength = 1.0

    # @output {"label":"Output video"}
    output_path = "output/ltx-2-5-distilled-2-stage_%05d.avi"
    # @input {"type":"textarea","label":"Prompt"}
    prompt = "A wide aerial shot of a red vintage convertible driving along a coastal cliff road at sunset. Waves crash against the rocks below as the engine hums."

    # @input {"type":"integer","label":"Seed","min":0}
    seed = 42
    # @input {"type":"select","label":"RNG","options":["cuda","cpu"]}
    rng_type = "cuda"
    # @input {"type":"integer","label":"Output width","min":64,"step":64}
    width = 1280
    # @input {"type":"integer","label":"Output height","min":64,"step":64}
    height = 704
    # @input {"type":"integer","label":"Frames","min":1,"step":8}
    frames = 121
    # @input {"type":"integer","label":"FPS","min":1}
    fps = 24
}

fn frame_spec(path, strength, index) {
    return {path = path, strength = strength, index = index}
}

fn load_frame(spec) {
    return {image = image::load(spec.path), strength = spec.strength, index = spec.index}
}

fn optional_frame(paths, strength, index) {
    specs = map(paths, process = frame_spec, strength = strength, index = index)
    return map(specs[:math::ceil(strength)], process = load_frame)
}

fn has_frame(previous, frame) {
    return 1
}

fn encode_frame(input, video, vae, rng) {
    size = tensor::shape(video)
    width = size[0] * 32
    height = size[1] * 32
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    cropped = tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
    min_growth = math::min(width - crop_width, height - crop_height)
    downscale = math::min(1, -math::min(0, min_growth))
    filters = [{mode = "nearest", antialias = false}, {mode = "lanczos", antialias = true}]
    filter = filters[downscale]
    fitted = tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = filter.mode, antialias = filter.antialias)
    pixels = tensor::unsqueeze(image::to_f32(fitted, channels = 3), axis = 2)
    return vae_to_dit_latents(vae, vae_encode(vae, pixels, rng = rng))
}

fn replace_first(state, frame, vae, rng) {
    key = encode_frame(frame.image, state.video, vae, rng)
    video = tensor::replace_slice(state.video, key, axis = 2, start = 0)
    mask = tensor::index_fill(state.mask, axis = 2, indices = [0], value = 1 - frame.strength)
    return {video = video, mask = mask, predict = state.predict, has_frame = 1}
}

fn append_guide(state, frame, vae, rng) {
    key = encode_frame(frame.image, state.video, vae, rng)
    video = tensor::concat([state.video, key], axis = 2)
    mask = tensor::pad(state.mask, [0, 0, 0, 0, 0, 1], value = 1 - frame.strength)
    return {video = video, mask = mask}
}

fn guide_positions(video, frame, fps) {
    return ltx::video_positions(video, keyframe_latent_frames = 1, keyframe_frame_index = frame.index, keyframe_pixel_frames = 1, fps = fps)
}

fn append_positions(positions, frame, video, fps) {
    # Each call includes the clip positions. Keep that prefix only once.
    extra = guide_positions(video, frame, fps)
    shape = tensor::shape(video)
    clip_tokens = shape[0] * shape[1] * shape[2]
    return tensor::concat([positions, extra[:, :, clip_tokens:]], axis = 2)
}

fn condition_guides(state, first_guide, inputs, rng, audio_length) {
    initial = guide_positions(state.video, first_guide, inputs.fps)
    positions = fold(inputs.guides[1:], initial, process = append_positions, video = state.video, fps = inputs.fps)
    predict = predictor(inputs.model, inputs.positive, audio_length = audio_length, fps = inputs.fps, video_positions = positions)
    guided = fold(inputs.guides, {video = state.video, mask = state.mask}, process = append_guide, vae = inputs.vae, rng = rng)
    return {video = guided.video, mask = guided.mask, predict = predict, has_frame = 1}
}

fn pack_av(video, audio) {
    shape = tensor::shape(video)
    count = tensor::numel(audio)
    tail_channels = math::ceil_div(count, shape[0] * shape[1] * shape[2])
    tail_shape = [shape[0], shape[1], shape[2], tail_channels, 1]
    flat = tensor::reshape(audio, [count])
    padded = tensor::pad(flat, [0, math::product(tail_shape) - count])
    return tensor::concat([video, tensor::reshape(padded, tail_shape)], axis = 3)
}

fn unpack_audio(packed, channels, audio_shape) {
    tail = packed[:, :, :, channels:]
    flat = tensor::reshape(tail, [tensor::numel(tail)])
    return tensor::reshape(flat[:math::product(audio_shape)], audio_shape)
}

fn sample_text(job) {
    return sample(job.start, job.sigmas, predict = job.predict, method = "euler_a", rng = job.rng)
}

fn sample_frames(job, video, mask) {
    video_mask = tensor::broadcast_to(mask, tensor::shape(video))
    audio_channels = tensor::shape(job.base)[3] - tensor::shape(video)[3]
    packed_mask = tensor::pad(video_mask, [0, 0, 0, 0, 0, 0, 0, audio_channels], value = 1)
    return sample(job.start, job.sigmas, predict = job.predict, method = "euler_a", rng = job.rng,
                  base = job.base, denoise_mask = packed_mask, mask_input = true)
}

fn sample_stage(video, audio, sigmas, rng, sampler_rng, inputs) {
    shape = tensor::shape(video)
    audio_shape = tensor::shape(audio)
    predict = predictor(inputs.model, inputs.positive, audio_length = audio_shape[1], fps = inputs.fps)
    mask = tensor::full([1, 1, shape[2], 1, 1], 1)
    initial = {video = video, mask = mask, predict = predict, has_frame = 0}
    first = fold(inputs.replace, initial, process = replace_first, vae = inputs.vae, rng = rng)
    conditioned = fold(inputs.guides[:1], first, process = condition_guides, inputs = inputs, rng = rng, audio_length = audio_shape[1])
    base = pack_av(conditioned.video, audio)
    start = add_noise(conditioned.predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    # DGL cannot branch on a fold result. Split one job so T2V skips per-token masked sampling.
    jobs = [{start = start, sigmas = sigmas, predict = conditioned.predict, rng = sampler_rng, base = base}]
    plain = map(jobs[conditioned.has_frame:], process = sample_text)
    guided = map(jobs[:conditioned.has_frame], process = sample_frames, video = conditioned.video, mask = conditioned.mask)
    latent = list::concat(plain, guided)[0]
    # Appended guides are outside the generated clip.
    return {video = latent[:, :, :shape[2], :shape[3]], audio = unpack_audio(latent, shape[3], audio_shape)}
}

fn main() {
    loras = load_loras(lora_paths)
    base_model = load_dit(model_path, family = "ltxav", params_backend = "cpu")
    model = apply_loras(base_model, loras, weights = lora_strengths)
    text = load_text_encoder(text_path, family = "ltxav", params_backend = "cpu", projection_path = model_path)
    vae = load_vae(vae_path, family = "ltxav", params_backend = "cpu")
    audio_vae = load_audio_vae(audio_vae_path, family = "ltxav", params_backend = "cpu")

    draft_width = math::floor(width / 2)
    draft_height = math::floor(height / 2)
    video_shape = latent_shape(vae, width = draft_width, height = draft_height, frames = frames)
    aligned_frames = (video_shape[2] - 1) * 8 + 1
    first = optional_frame(first_frame_paths, first_frame_strength, 0)
    last = optional_frame(last_frame_paths, last_frame_strength, aligned_frames - 1)
    has_last = fold(last, 0, process = has_frame)
    guide_first = [has_last, 0, 1][first_frame_mode]
    guides = list::concat(first[:guide_first], last)
    audio_shape = audio_latent_shape(audio_vae, frames = aligned_frames, fps = fps)
    positive = encode_prompt(text, prompt, width = draft_width, height = draft_height)
    inputs = {model = model, positive = positive, vae = vae, fps = fps, replace = first[guide_first:], guides = guides}

    # Lightricks DistilledPipeline uses fixed sigmas and separate ancestral noise seeds for each pass.
    sigmas = tensor::vector([1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0])
    rng = make_rng(rng_type, seed = seed)
    draft = sample_stage(tensor::zeros(video_shape), tensor::zeros(audio_shape), sigmas, rng,
                         sampler_rng = make_rng(rng_type, seed = seed + 10000), inputs = inputs)
    upscaler = load_latent_upscaler(hires_model_path, family = "ltxav", params_backend = "cpu")
    upscaled = upscale_latent(upscaler, dit_to_vae_latents(vae, draft.video))
    refined = sample_stage(vae_to_dit_latents(vae, upscaled), draft.audio, sigmas[-4:], rng,
                           sampler_rng = make_rng(rng_type, seed = seed + 20000), inputs = inputs)

    output_frames = vae_decode(vae, dit_to_vae_latents(vae, refined.video))
    output_audio = audio_vae_decode(audio_vae, refined.audio)
    saved_path = video::save(output_path, {frames = output_frames, fps_num = fps, fps_den = 1}, audio = output_audio)
    return {output_path = saved_path}
}
"""

_DGL_MEDIA_UPLOAD_ENDPOINT = "/sdcpp/v1/media/upload"
_DGL_VIEW_ENDPOINT = "/sdcpp/v1/view"


def _dgl_set_var(template: str, name: str, value: str) -> str:
    """Replace one assignment inside the template var block, keeping the indent."""
    start = template.index("var {")
    end = template.index("\n}", start)
    head, block, tail = template[:start], template[start:end], template[end:]
    pattern = re.compile(r"^([ \t]+)" + re.escape(name) + r" = .*$", re.MULTILINE)
    if not pattern.search(block):
        raise KeyError(f"DGL template var '{name}' not found")
    return head + pattern.sub(lambda match: f"{match.group(1)}{name} = {value}", block, count=1) + tail


def _dgl_render_script(
    components: dict[str, str | None],
    lora_paths: list[tuple[str, float]],
    width: int,
    height: int,
    frames: int,
    fps: int,
    seed: int,
    prompt: str,
    first_frame_path: str | None,
    last_frame_path: str | None,
    output_path: str,
) -> str:
    """Fill the official LTX-2.5 distilled two-stage template for one request.

    DGL strings are JSON-style double quoted, so every string value is
    json.dumps-ed and the prompt survives newlines and quotes. The start
    frame replaces the clip first latent frame; when an end frame is also
    given, the template auto mode (0) conditions both ends. The distilled
    pipeline fixes CFG at 1, so the negative prompt is never sent.
    """
    script = _DGL_LTX_DISTILLED_2_STAGE_TEMPLATE
    values: list[tuple[str, str]] = [
        ("model_path", json.dumps(components["model_path"])),
        ("text_path", json.dumps(components["text_encoder_path"])),
        ("vae_path", json.dumps(components["vae_path"])),
        ("audio_vae_path", json.dumps(components["audio_vae_path"])),
        ("hires_model_path", json.dumps(components["upscaler_path"])),
        ("lora_paths", json.dumps([path for path, _ in lora_paths])),
        ("lora_strengths", json.dumps([strength for _, strength in lora_paths])),
        ("first_frame_paths", json.dumps([first_frame_path] if first_frame_path else [])),
        ("first_frame_mode", "0" if (first_frame_path and last_frame_path) else "1"),
        ("last_frame_paths", json.dumps([last_frame_path] if last_frame_path else [])),
        ("output_path", json.dumps(output_path)),
        ("prompt", json.dumps(prompt)),
        ("seed", str(int(seed))),
        ("width", str(int(width))),
        ("height", str(int(height))),
        ("frames", str(int(frames))),
        ("fps", str(int(fps))),
    ]
    for name, value in values:
        script = _dgl_set_var(script, name, value)
    return script


async def _dgl_submit_job(sd_url: str, headers: dict[str, str], script: str) -> str:
    """Submit one DGL job and return its job id."""
    if not client_sd_httpx:
        raise HTTPException(status_code=503, detail="SD HTTP client is not initialized.")
    try:
        resp = await client_sd_httpx.post(
            f"{sd_url}{_DGL_ENDPOINT}",
            # The DGL API takes the script text under "source"; inputs bind
            # fn main() parameters only, and this template declares none.
            json={"source": script},
            headers=headers,
            timeout=httpx.Timeout(30.0, connect=10.0),
        )
    except httpx.TransportError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"quality=high: the sd-server DGL endpoint ({_DGL_ENDPOINT}) could not be reached ({exc.__class__.__name__}). Is this deployment running stable-diffusion.cpp with DGL support?",
        ) from exc
    if resp.status_code == 404 or resp.status_code == 405:
        raise HTTPException(
            status_code=502,
            detail=(
                f"quality=high: sd-server does not expose the DGL endpoint ({_DGL_ENDPOINT}). "
                "This deployment needs a stable-diffusion.cpp build with DGL support "
                "(commit 400a53052b) to use quality=high; otherwise use quality=draft."
            ),
        )
    if resp.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"quality=high: sd-server rejected the DGL job (HTTP {resp.status_code}): {resp.text[:300]}",
        )
    answer = resp.json() or {}
    job_id = answer.get("id") or answer.get("job_id") or answer.get("task_id")
    if not job_id:
        raise HTTPException(
            status_code=502,
            detail="quality=high: sd-server DGL job submission returned no job id.",
        )
    return str(job_id)


async def _dgl_upload_media(sd_url: str, headers: dict[str, str], name: str, blob: bytes) -> str | None:
    """Upload one image as server-side media; return its DGL media path.

    The server stores the bytes under input/web-uploads/ and answers with the
    root/path pair that scripts may reference directly.
    """
    if not blob or not client_sd_httpx:
        return None
    try:
        resp = await client_sd_httpx.post(
            f"{sd_url}{_DGL_MEDIA_UPLOAD_ENDPOINT}",
            params={"name": name},
            content=blob,
            headers={**headers, "Content-Type": "application/octet-stream"},
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
    except httpx.TransportError as exc:
        logger.warning("DGL media upload transport error: %r", exc)
        return None
    if resp.status_code // 100 != 2:
        logger.warning("DGL media upload rejected (HTTP %s): %s", resp.status_code, resp.text[:200])
        return None
    try:
        answer = resp.json() or {}
    except ValueError:
        return None
    root = str(answer.get("root") or "input").strip("/")
    path = str(answer.get("path") or "").strip("/")
    if not path:
        return None
    return f"{root}/{path}"


async def _dgl_fetch_output(sd_url: str, headers: dict[str, str], output_path: str) -> bytes | None:
    """Fetch one rendered file from the server's output directory."""
    rel = output_path.strip("/")
    candidates = [rel[len("output/"):] if rel.startswith("output/") else rel, rel]
    for path in candidates:
        try:
            resp = await client_sd_httpx.get(
                f"{sd_url}{_DGL_VIEW_ENDPOINT}",
                params={"root": "output", "path": path},
                headers=headers,
                timeout=httpx.Timeout(60.0, connect=10.0),
            )
        except httpx.TransportError:
            return None
        if resp.status_code == 200 and resp.content:
            return resp.content
    return None


async def _dgl_poll_job(sd_url: str, headers: dict[str, str], job_id: str) -> dict[str, Any]:
    """Poll one DGL job until it finishes; return the final status payload."""
    deadline = time.monotonic() + _SD_VIDEO_POLL_MAX_S
    last_status = ""
    while time.monotonic() < deadline:
        try:
            resp = await client_sd_httpx.get(
                f"{sd_url}{_DGL_JOB_ENDPOINT.format(job_id)}", headers=headers, timeout=30.0
            )
        except httpx.TransportError as exc:
            raise _TransientSdTake(
                status_code=502, detail=f"quality=high: sd-server went away during the DGL render ({exc.__class__.__name__})"
            ) from exc
        if resp.status_code == 404:
            raise _TransientSdTake(status_code=502, detail="quality=high: sd-server lost the DGL job (restarted)")
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"quality=high: sd-server DGL job lookup failed: {resp.text}")
        data = resp.json() or {}
        if isinstance(data, dict):
            last_status = str(data.get("status", "")).lower()
        if last_status in ("completed", "succeeded", "done"):
            return data
        if last_status in ("failed", "cancelled", "canceled"):
            reason = data.get("error") or data.get("message") or last_status
            raise HTTPException(status_code=502, detail=f"quality=high: sd-server DGL job {last_status}: {reason}")
        await asyncio.sleep(_SD_VIDEO_POLL_STEP_S)
    raise HTTPException(
        status_code=504,
        detail=f"quality=high: sd-server DGL job {job_id} did not finish in time (last status: {last_status})",
    )


async def _generate_video_dgl_high(
    sd_url: str,
    headers: dict[str, str],
    requested_model: str,
    prompt_text: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    seed: int | None,
    negative_prompt: str,
    init_image: str | None,
    end_image: str | None,
    with_audio: bool,
    loras: list[dict[str, Any]],
    ephemeral: bool,
    output_format: str,
) -> list[dict[str, Any]]:
    """Run the quality=high two-stage DGL pipeline and return media items in the result shape."""
    # The official template always muxes synchronized audio, so the audio VAE
    # is required even for silent requests; downstream persistence strips the
    # track again when the caller asked for none.
    components = _dgl_required_components(requested_model, True)
    lora_paths = _dgl_lora_paths(loras)

    dgl_width, dgl_height = _dgl_output_size(width, height, init_image or end_image)
    dgl_frames = _snap_video_frames(frames, True, cap_derived=True)

    seed_value = seed if isinstance(seed, int) and seed >= 0 else -1
    if seed_value < 0:
        seed_value = int(uuid.uuid4().int & 0x7FFFFFFF)

    # sd.cpp writes containers itself (no FFmpeg in the build), so the clip
    # lands as AVI and persistence transcodes it to MP4 when needed.
    output_path = f"output/beloved-{uuid.uuid4().hex}.avi"
    first_frame_path = last_frame_path = None
    for role, data_url in (("first", init_image), ("last", end_image)):
        blob = _b64_to_bytes(data_url) if data_url else None
        if not blob:
            continue
        suffix, _ = _guess_container(blob)
        # The media store checks the name's extension against the decoded
        # header; its JPEG list entry spells jpeg, not jpg.
        name_ext = ".jpeg" if suffix == ".jpg" else suffix
        uploaded = await _dgl_upload_media(sd_url, headers, f"beloved-{role}{name_ext}", blob)
        if not uploaded:
            raise HTTPException(
                status_code=502,
                detail=f"quality=high: sd-server refused the {role}-frame upload.",
            )
        if role == "first":
            first_frame_path = uploaded
        else:
            last_frame_path = uploaded

    script = _dgl_render_script(
        components,
        lora_paths,
        dgl_width,
        dgl_height,
        dgl_frames,
        fps,
        seed_value,
        prompt_text,
        first_frame_path,
        last_frame_path,
        output_path,
    )

    job_id = await _dgl_submit_job(sd_url, headers, script)
    data = await _dgl_poll_job(sd_url, headers, job_id)
    items = _job_media(data)
    if not items:
        # The script writes the clip into the server's output directory; the
        # job result may carry it inline, otherwise fetch it back by path.
        raw = await _dgl_fetch_output(sd_url, headers, output_path)
        if raw:
            _, mime = _guess_container(raw)
            items = [
                {
                    "b64_json": base64.b64encode(raw).decode("ascii"),
                    "mime": mime,
                    "output_format": output_format,
                }
            ]
    if not items:
        raise HTTPException(status_code=502, detail="quality=high: the DGL job returned no media.")
    return items


def _save_clip_bytes(raw: bytes, model: str, output_format: str, fps: int = 8) -> dict[str, Any] | None:
    """Write one finished clip into the clips directory and describe it for the UI."""
    if not raw:
        return None
    suffix, mime = _guess_container(raw)
    if output_format == "gif" and suffix != ".gif":
        if suffix in (".webm", ".avi", ".mp4"):
            gif_bytes = _transcode_video_to_gif(raw, suffix, fps=fps)
            if gif_bytes is None:
                return None
            raw = gif_bytes
            suffix, mime = ".gif", "image/gif"
        elif suffix == ".bin":
            # Preserve legacy opaque test/placeholder blobs without mislabeling real media.
            suffix, mime = ".gif", "image/gif"
        else:
            return None
    stem = re.sub(r"[^A-Za-z0-9]+", "-", model or "video").strip("-").lower() or "video"
    name = f"{stem}-{uuid.uuid4().hex[:10]}{suffix}"
    try:
        target = video_clips_dir() / name
        target.write_bytes(raw)
    except OSError as e:
        logger.warning("Could not save video clip: %r", e)
        return None
    return {"filename": name, "url": f"/api/video/clips/{name}", "mime": mime, "bytes": len(raw)}


def _restore_take_blob(
    blob: bytes,
    restore_profiles: list[list[bytes]],
    keep_audio: bool = True,
    start_image_bytes: bytes | None = None,
    cast: str | None = None,
) -> bytes | None:
    """Best-effort post-render portrait restoration for one generated clip.

    Runs on the proxy host when its optional models are present; returns the
    original bytes untouched (and never raises) when the models are missing,
    the clip cannot be decoded, or anything goes wrong mid-run. ``cast``
    selects the assignment floor: solo scenes admit one invented companion
    wearing the opposite spouse's likeness, couple scenes never do.
    """
    if identity_restore is None or not restore_profiles:
        return None
    try:
        refs = identity_restore.build_reference_embeddings(restore_profiles, start_image_bytes)
        if not refs:
            return None
        restored = identity_restore.restore_video_bytes(
            blob, refs, keep_audio=keep_audio, cast=cast
        )
        if restored:
            return restored
    except Exception as exc:
        logger.warning("Portrait restoration skipped: %s", exc)
    return None


def _persist_take_items(
    items: list[dict],
    model: str,
    output_format: str,
    *,
    keep_audio: bool = True,
    ephemeral: bool = False,
    fps: int = 8,
    restore_profiles: list[list[bytes]] | None = None,
    start_image_bytes: bytes | None = None,
    cast: str | None = None,
) -> list[dict]:
    """Prepare a finished take's first decodable media blob and optionally save it.

    Non-universal video containers (sd-server AVI or VP8 WebM) are transcoded
    to H.264 MP4 for video output, or to a real animated GIF when GIF output is
    requested, when ffmpeg is available. When ``ephemeral`` is True (for example,
    Private Gallery clips that are encrypted client-side before storage),
    nothing is written to ``video_clips_dir()``. When ``restore_profiles`` is
    given, decodable video blobs first pass through post-render portrait
    restoration (gated callers only).
    """
    enriched: list[dict] = []
    processed = False
    saved = None
    for item in items:
        if not isinstance(item, dict):
            continue
        current = dict(item)
        blob = _b64_to_bytes(current.get("b64_json") or "")
        if blob and not processed:
            processed = True
            suffix, mime = _guess_container(blob)
            if (
                restore_profiles
                and output_format == "video"
                and suffix in (".mp4", ".avi", ".webm")
            ):
                restored = _restore_take_blob(
                    blob, restore_profiles, keep_audio=keep_audio,
                    start_image_bytes=start_image_bytes, cast=cast,
                )
                if restored:
                    blob = restored
                    current["b64_json"] = base64.b64encode(restored).decode("ascii")
                    suffix, mime = _guess_container(restored)
            if output_format == "video" and (
                suffix in (".avi", ".webm") or (suffix == ".mp4" and not keep_audio)
            ):
                mp4_bytes = _transcode_video_to_mp4(blob, suffix, keep_audio=keep_audio)
                if mp4_bytes:
                    blob = mp4_bytes
                    current["b64_json"] = base64.b64encode(mp4_bytes).decode("ascii")
                    mime = "video/mp4"
            elif output_format == "gif" and suffix in (".webm", ".avi", ".mp4"):
                gif_bytes = _transcode_video_to_gif(blob, suffix, fps=fps)
                if gif_bytes is None:
                    raise HTTPException(
                        status_code=502,
                        detail="GIF conversion failed: ffmpeg could not convert the generated clip.",
                    )
                blob = gif_bytes
                current["b64_json"] = base64.b64encode(gif_bytes).decode("ascii")
                suffix, mime = ".gif", "image/gif"
            if ephemeral:
                current["mime"] = "image/gif" if output_format == "gif" else (mime if mime != "application/octet-stream" else "video/mp4")
                current.pop("url", None)
                current.pop("filename", None)
            else:
                saved = _save_clip_bytes(blob, model, output_format, fps=fps)
        if saved and not ephemeral:
            current.setdefault("url", saved["url"])
            current.setdefault("filename", saved["filename"])
            current.setdefault("mime", saved["mime"])
        enriched.append(current)
    return enriched or list(items)


def _default_scene_composite_model() -> str:
    """Return the best installed Qwen image-edit model for multi-reference scene composition.

    The 20-step edit model holds likeness, wardrobe and photorealism better than
    the rapid 6-step model, which drifts toward a stylized cutout look and
    hallucinated figures on multi-reference composites. Rapid stays as the
    fallback when only it is installed.
    """
    fallback = ""
    rapid = ""
    for name, _blob, _meta in iter_all_sd_models():
        low = name.lower()
        if "qwen-image-edit" in low:
            if "rapid" in low:
                rapid = rapid or name
            else:
                fallback = fallback or name
    return fallback or rapid


#: A Qwen image-edit call reads at most this many reference images at once.
_MAX_COMPOSITE_IMAGES = 4


def _best_face_reference(group: list[Any]) -> str | None:
    """Pick a spouse's clearest face and return a tight face-only crop.

    Face profiles can mix tight face crops with full portraits that include
    clothing and backgrounds. Sending the whole portrait as a face reference
    makes the edit model treat that person as a second scene photo (for example
    placing the wife's portrait next to the bride), so pick the photo where the
    detected face fills the most of the frame and crop tightly around that face.
    Fall back to the first readable photo only when no face can be detected.
    """
    import base64
    from io import BytesIO

    candidates: list[tuple[Any, str]] = []
    for item in group:
        normalized = _normalize_media_data_url(item)
        if normalized:
            candidates.append((item, normalized))
    if not candidates:
        return None
    try:
        from PIL import Image, ImageOps

        import face_swap

        best: tuple[Image.Image, Any, str] | None = None
        best_score = -1.0
        for original, normalized in candidates:
            data = _decode_image_data(original)
            if not data:
                continue
            try:
                image = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
                marks = face_swap.find_face(image)
            except Exception:
                continue
            if marks is None:
                continue
            across = abs(marks[1] - marks[0])
            crop_score = across / max(1, max(image.width, image.height))
            score = crop_score + min(across, 1200.0) / 12000.0
            if score > best_score:
                best_score = score
                best = (image, marks, normalized)
        if best is None:
            return candidates[0][1]
        image, marks, normalized = best
        across = abs(marks[1] - marks[0])
        if across < 8:
            return normalized
        eyes_x = (marks[0].real + marks[1].real) / 2.0
        eyes_y = (marks[0].imag + marks[1].imag) / 2.0
        side = across * 2.3
        left = eyes_x - side / 2.0
        top = eyes_y - across * 0.75
        # Keep a square crop inside the image, shrinking it when the face is near an edge.
        left = max(0.0, min(left, image.width - side))
        top = max(0.0, min(top, image.height - side))
        side = min(side, image.width, image.height)
        if side < 8:
            return normalized
        box = (round(left), round(top), round(left + side), round(top + side))
        face_crop = image.crop(box).resize((512, 512), Image.Resampling.LANCZOS)
        buf = BytesIO()
        face_crop.save(buf, format="JPEG", quality=92, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return candidates[0][1]


def _composite_image_entries(
    ref_images: list[str],
    face_profiles: list[list[str]] | None,
) -> list[tuple[str, str]]:
    """Order the reference inputs for one composition pass.

    Returns ``[(role, data_url), ...]`` with the main couple/people photo first
    (caller order is preserved), then place/setting/outfit/detail photos, then one
    face photo from each spouse group (wife group first, husband group second). A
    spouse group is never dropped: both groups are always included when supplied.
    """
    entries: list[tuple[str, str]] = []
    for item in ref_images:
        if _normalize_media_data_url(item):
            entries.append(("scene", item))
    if face_profiles:
        for group in face_profiles:
            if isinstance(group, list) and group:
                face = _best_face_reference(group)
                if face:
                    entries.append(("face", face))
    return entries


def _composite_prompt_for_model(comp_prompt: str, edit_model: str, count: int) -> str:
    """Name the reference inputs the way the edit model was taught to read them.

    The edit model was trained on "Picture 1", "Picture 2" and so on. Raw
    <imageN> tags do not bind to the face references, so the model renders them
    as extra characters instead of applying the likeness.
    """
    return name_pictures_like_the_model(comp_prompt, edit_model, count)


async def _composite_edit_call(
    sd_url: str,
    edit_model: str,
    entries: list[tuple[str, str]],
    prompt_text: str,
    width: int,
    height: int,
    composition_prompt: str | None = None,
) -> str:
    """One Qwen image-edit call composing ``entries`` (max 4 images) into a still frame.

    Returns a ``data:image/png;base64,...`` URL. Raises ``HTTPException(502)`` when the
    edit model is unavailable or composition fails; callers must never turn this into
    keyframes or morphing.
    """
    if len(entries) > _MAX_COMPOSITE_IMAGES:
        raise ValueError(f"composite edit call exceeds {_MAX_COMPOSITE_IMAGES} images")
    if not client_sd_httpx:
        raise HTTPException(
            status_code=502,
            detail="Could not combine the selected photos into one starting scene: the picture server is not available.",
        )
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    roles: list[str] = []
    for index, (role, item) in enumerate(entries, start=1):
        raw = _decode_image_data(item)
        if not raw:
            continue
        suffix, mime = _guess_container(raw)
        if mime == "application/octet-stream":
            suffix, mime = ".png", "image/png"
        files.append((f"image__{role}", (f"ref-{index}{suffix}", raw, mime)))
        roles.append(role)
    if len(files) < 1:
        raise HTTPException(
            status_code=502,
            detail="Could not combine the selected photos into one starting scene: no readable reference photos.",
        )

    files = normalize_edit_image_parts(files, roles)
    comp_prompt = _composite_prompt_for_model(
        (composition_prompt or "").strip() or prompt_text, edit_model, len(entries)
    )
    data: dict[str, Any] = {
        "model": edit_model,
        "prompt": comp_prompt,
        "size": f"{width}x{height}",
        "response_format": "b64_json",
    }
    fill_image_defaults(data, edit_model, as_text=True)
    if "rapid" in str(edit_model).lower():
        # The rapid model profile is six steps; some name spellings miss the
        # profile lookup and fall back to 20 steps, which outlives the request.
        data["steps"] = "6"
        data["cfg_scale"] = "1"
    native_params = extract_sd_native_params(data)
    if await get_sd_capabilities() is not None:
        data["prompt"] = apply_sd_native_params(str(data.get("prompt", "")), native_params)
    else:
        flat, clean_prompt = _flatten_sd_native_params(str(data.get("prompt", "")), native_params)
        data["prompt"] = clean_prompt
        for key, value in flat.items():
            data.setdefault(key, str(value))

    headers = {"Accept": "application/json", "User-Agent": "alpaca-proxy/1.0"}
    try:
        await _to_the_end(ensure_sd_model_loaded(edit_model))
        resp = await make_on_the_cards(
            lambda: ensure_sd_model_loaded(edit_model),
            lambda: client_sd_httpx.post(
                f"{sd_url}/v1/images/edits",
                data=data,
                files=files,
                headers=headers,
                timeout=httpx.Timeout(2400.0, connect=30.0),
            ),
            _leave_picture_server,
        )
        if resp.status_code >= 400:
            raise HTTPException(
                status_code=502,
                detail=f"Could not combine the selected photos into one starting scene: the picture server returned HTTP {resp.status_code}.",
            )
        body = resp.json() or {}
        b64_img = ((body.get("data") or [{}])[0] or {}).get("b64_json") if isinstance(body, dict) else None
        if not (isinstance(b64_img, str) and b64_img.strip()):
            raise HTTPException(
                status_code=502,
                detail="Could not combine the selected photos into one starting scene: the picture server returned no image.",
            )
        return _normalize_media_data_url(b64_img)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not combine the selected photos into one starting scene: composition failed ({exc.__class__.__name__}).",
        ) from exc


async def _compose_reference_start_frame(
    sd_url: str,
    ref_images: list[str],
    prompt_text: str,
    width: int,
    height: int,
    face_profiles: list[list[str]] | None = None,
    composition_prompt: str | None = None,
) -> str:
    """Combine reference photos (and spouse face profiles) into one coherent starting still.

    Uses the installed Qwen image-edit model via sd-server's ``/v1/images/edits``
    endpoint entirely in memory so Private Gallery couples can combine separate
    photos of themselves and a place/setting into one living video instead of
    morphing one photo into another.

    When more than ``_MAX_COMPOSITE_IMAGES`` references exist in total, composition
    runs in passes: pass 1 combines the reference photos into one cohesive base
    scene (chained in 4-image chunks), and pass 2 edits that base scene with one
    face photo from each spouse group (wife group first, husband group second) to
    lock both likenesses. When the total fits in one call, both spouse face
    references are still included with explicit roles.

    Always returns a ``data:image/png;base64,...`` URL. Raises ``HTTPException(502)``
    when no edit model is available or composition fails -- never converts the
    request into keyframes and never falls back to morphing/slideshow.
    """
    edit_model = _default_scene_composite_model()
    if not edit_model:
        raise HTTPException(
            status_code=502,
            detail="Could not combine the selected photos into one starting scene: no Qwen image-edit model is installed.",
        )

    entries = _composite_image_entries(ref_images, face_profiles)
    if not entries:
        raise HTTPException(
            status_code=502,
            detail="Could not combine the selected photos into one starting scene: no readable reference photos.",
        )

    total = len(entries)

    # Total fits in a single Qwen edit call: compose everything together with
    # explicit numbered image roles, both spouse faces included.
    if total <= _MAX_COMPOSITE_IMAGES:
        return await _composite_edit_call(
            sd_url, edit_model, entries, prompt_text, width, height,
            composition_prompt=composition_prompt,
        )

    # Too many for one call: pass 1 combines the reference photos into a base
    # scene (chained in 4-image chunks), pass 2 locks both spouse faces onto it.
    ref_entries = [e for e in entries if e[0] != "face"]
    face_entries = [e for e in entries if e[0] == "face"]

    base: str | None = None
    if ref_entries:
        # First call reads up to four reference photos directly.
        base = await _composite_edit_call(
            sd_url, edit_model, ref_entries[:_MAX_COMPOSITE_IMAGES], prompt_text, width, height,
            composition_prompt=composition_prompt,
        )
        remaining = ref_entries[_MAX_COMPOSITE_IMAGES:]
        while remaining:
            # Each later call gets the composed base plus up to three more
            # reference photos, with no duplicate base input.
            next_entries = [("scene", base), *remaining[: _MAX_COMPOSITE_IMAGES - 1]]
            base = await _composite_edit_call(
                sd_url, edit_model, next_entries, prompt_text, width, height,
                composition_prompt=composition_prompt,
            )
            remaining = remaining[_MAX_COMPOSITE_IMAGES - 1 :]
    if not base:
        raise HTTPException(
            status_code=502,
            detail="Could not combine the selected photos into one starting scene: pass 1 produced no base scene.",
        )

    # Pass 2: edit the composed base scene with one face photo from each spouse
    # group to lock both likenesses while preserving pose, wardrobe, lighting, background.
    final_entries = [("scene", base), *face_entries]
    if len(final_entries) > _MAX_COMPOSITE_IMAGES:
        # Never drop a spouse group: if faces still exceed the cap, compose them
        # one at a time onto the base, wife first then husband.
        current = base
        for role, face in face_entries:
            current = await _composite_edit_call(
                sd_url, edit_model, [("scene", current), (role, face)], prompt_text, width, height,
                composition_prompt=composition_prompt,
            )
        return current
    return await _composite_edit_call(
        sd_url, edit_model, final_entries, prompt_text, width, height,
        composition_prompt=composition_prompt,
    )


def _vision_reference_payload(payload: dict) -> dict[str, list[bytes]]:
    """Named reference photo groups (data URLs or base64) from a vision request."""
    references: dict[str, list[bytes]] = {}
    for entry in payload.get("references") or []:
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        photos = []
        for image in entry.get("images") or []:
            data = _decode_image_data(_normalize_media_data_url(image))
            if data:
                photos.append(data)
        if photos:
            references[name] = photos
    return references


@app.post("/vision/faces")
async def vision_faces(request: Request) -> JSONResponse:
    """Detect and name the faces of one still photo.

    Body: ``{"image": <data url or base64>, "references": [{"name", "images":
    [data url, ...]}, ...], "max_faces": int}``.  Returns ``{"faces":
    [{"box", "score", "name", "match"}]}`` largest first; ``name`` is null
    when no reference reaches the match threshold.  Runs entirely on the
    local portrait stack.
    """
    if identity_restore is None or not identity_restore.restore_enabled():
        return JSONResponse(status_code=503, content={"error": {"message": "Portrait stack unavailable."}})
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": {"message": "Invalid JSON body."}})
    image_data = _decode_image_data(_normalize_media_data_url(payload.get("image") or ""))
    if not image_data:
        return JSONResponse(status_code=400, content={"error": {"message": "Missing image."}})
    try:
        max_faces = int(payload.get("max_faces") or 8)
    except (TypeError, ValueError):
        max_faces = 8
    faces = identity_restore.identify_faces(
        image_data,
        _vision_reference_payload(payload),
        max_faces=max(1, min(max_faces, 32)),
    )
    return JSONResponse({"faces": faces})


@app.post("/video/restore")
async def video_restore(request: Request) -> Response:
    """Re-render the paired portrait regions of a finished clip.

    A standalone callable module endpoint over the same restoration stack the
    video pipeline uses inline.  Body: ``{"video": <data url or base64>,
    "face_profiles": [[data url, ...], [data url, ...]], "start_image":
    <data url, optional>, "keep_audio": bool}``.  Returns the restored MP4 as
    ``video/mp4`` bytes, or JSON errors: 503 stack unavailable, 400 bad body,
    422 restoration did not apply.  Runs on CPU only; minutes per clip.
    """
    if identity_restore is None or not identity_restore.restore_enabled():
        return JSONResponse(status_code=503, content={"error": {"message": "Portrait stack unavailable."}})
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": {"message": "Invalid JSON body."}})
    video_bytes = _decode_image_data(_normalize_media_data_url(payload.get("video") or ""))
    if not video_bytes:
        return JSONResponse(status_code=400, content={"error": {"message": "Missing video."}})
    if len(video_bytes) > 512 * 1024 * 1024:
        return JSONResponse(status_code=400, content={"error": {"message": "Video too large."}})
    groups = payload.get("face_profiles")
    if not isinstance(groups, list) or not (1 <= len(groups) <= 2):
        return JSONResponse(status_code=400, content={"error": {"message": "Face profiles required."}})
    decoded_groups: list[list[bytes]] = []
    for group in groups:
        if not isinstance(group, list) or not group:
            return JSONResponse(status_code=400, content={"error": {"message": "Face profiles required."}})
        images = [_decode_image_data(_normalize_media_data_url(img)) for img in group[:16]]
        images = [img for img in images if img]
        if not images:
            return JSONResponse(status_code=400, content={"error": {"message": "Face profiles required."}})
        decoded_groups.append(images)
    start_bytes = None
    if payload.get("start_image"):
        start_bytes = _decode_image_data(_normalize_media_data_url(payload.get("start_image")))
    refs = identity_restore.build_reference_embeddings(decoded_groups, start_image_bytes=start_bytes)
    if not refs:
        return JSONResponse(status_code=422, content={"error": {"message": "No usable portrait reference."}})
    keep_audio = payload.get("keep_audio")
    keep_audio = True if keep_audio is None else bool(keep_audio)
    cast = str(payload.get("cast") or "").strip().lower()
    if cast not in ("auto", "solo1", "solo2", "couple"):
        cast = None
    restored = await asyncio.to_thread(
        identity_restore.restore_video_bytes, video_bytes, refs, keep_audio, cast
    )
    if not restored:
        return JSONResponse(status_code=422, content={"error": {"message": "Restoration did not apply."}})
    return Response(content=restored, media_type="video/mp4")


#: One WanGP generation may take a while on a small card; this is a ceiling.
_WANGP_JOB_TIMEOUT_S = float(os.getenv("WAN_GP_JOB_TIMEOUT_S", "5400"))

_KEYFRAME_BRIDGE_CUE = (
    "Smooth, realistic continuous motion bridging naturally from the opening frame "
    "to the closing frame, preserving subject identity, anatomy, lighting, and "
    "background without warping or sudden jumps."
)


class _WangpJobFailed(RuntimeError):
    """The job itself failed (model error, timeout, no media); not worth a retry."""


#: Which WanGP model holds the card right now, and the last one that did. The
#: monitor shows the active render as the loaded model while WanGP is running.
active_wangp_model: str | None = None
active_wangp_started_at: float | None = None
last_wangp_model: str | None = None
wangp_total_renders: int = 0


def _mark_wangp_render_started(model_name: str) -> None:
    global active_wangp_model, active_wangp_started_at, last_wangp_model, wangp_total_renders
    active_wangp_model = model_name
    active_wangp_started_at = time.time()
    last_wangp_model = model_name
    wangp_total_renders += 1


def _mark_wangp_render_ended(model_name: str) -> None:
    global active_wangp_model, active_wangp_started_at
    if active_wangp_model == model_name:
        active_wangp_model = None
        active_wangp_started_at = None


def wangp_runtime_state() -> dict[str, Any]:
    """WanGP's reachability and the render currently holding the card, for /admin/runtime."""
    return {
        "enabled": wangp_backend.is_enabled(),
        "online": wangp_backend.cached_available(),
        "active_model": active_wangp_model,
        "last_model": last_wangp_model,
        "active_requests": 1 if active_wangp_model else 0,
        "total_requests": wangp_total_renders,
    }


async def _all_engine_residents() -> list[dict]:
    """Loaded/loading models on every configured engine, tagged with their ``_engine``.

    Unlike ``_gpu_engine_residents`` this includes engines that hold their model
    on the CPU (the vision engine when it runs there): a WanGP render takes the
    machine to itself, so every language model is asked to leave first. Probes
    are short and best-effort, like the GPU-only listing.
    """
    if client_httpx is None:
        return []
    result: list[dict] = []
    for engine in VALID_ENGINES:
        if not engine_is_configured(engine):
            continue
        try:
            resp = await asyncio.wait_for(
                client_httpx.get(
                    router_models_url_for_engine(engine),
                    headers=engine_headers(engine) or None,
                    timeout=httpx.Timeout(2.0),
                ),
                timeout=5.0,
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("data") or []
            result.extend(
                dict(entry, _engine=engine)
                for entry in data
                if router_entry_status(entry) in ("loaded", "loading")
            )
        except Exception as exc:
            logger.debug(f"No resident models readable from the {engine} engine: {exc}")
    return result


async def _evict_models_for_wangp() -> None:
    """Unload every language model from its engine before a WanGP render.

    Waits for each model's in-flight requests to finish first so a running chat
    is never interrupted. A GPU model that refuses to leave the card gets its
    engine restarted as a fallback; a CPU-only model (vision) is unloaded
    directly, with no restart needed.
    """
    for _attempt in range(3):
        residents = await _all_engine_residents()
        if not residents:
            return
        for entry in residents:
            engine, backend_model = entry.get("_engine") or ENGINE_MAIN, entry.get("id")
            if not backend_model:
                continue
            await _wait_for_requests_to_finish(backend_model, PRIORITY_NORMAL)
            before = await _get_gpu_vram_used_mib(engine=engine) if engine_uses_gpu(engine) else None
            logger.info(f"Evicting {backend_model} from the {engine} engine before the WanGP render.")
            try:
                await post_router_model_action("unload", backend_model, engine=engine)
                await record_model_unloaded_by_backend_id(backend_model)
                if engine_uses_gpu(engine):
                    await _wait_release_for_engine(engine, [backend_model], before)
            except Exception as exc:
                logger.warning(f"Could not unload {backend_model} before the WanGP render: {exc}")
    left = await _all_engine_residents()
    if any(engine_uses_gpu(entry.get("_engine") or ENGINE_MAIN) for entry in left):
        logger.warning("A language model does not leave the cards before WanGP; its engine is restarted.")
        await _evict_llama_vram()
    else:
        for entry in left:
            logger.warning(
                f"Language model {entry.get('id')} is still loaded on the {entry.get('_engine')} engine "
                "before the WanGP render."
            )


async def _prepare_wangp_cards() -> None:
    """Clear the render cards for WanGP: drain every language model and any loaded picture model.

    The caller holds ``sd_execution_lock`` (so no picture render runs beside this);
    ``make_on_the_cards`` runs this again after a voice interruption gave the cards
    away. ``_leave_picture_server`` frees VRAM if an image/video model is still
    resident from an earlier render.
    """
    if PROXY_CO_RESIDENT_SD:
        return
    async with router_model_lock:
        pass
    async with backend_swap_lock:
        await _evict_models_for_wangp()
        await _leave_picture_server()


async def _generate_video_wangp(
    request_id: str,
    model_type: str,
    payload: dict[str, Any],
    prompt_text: str,
    segments: list[dict[str, Any]],
    width: int,
    height: int,
    video_frames: int,
    fps: int,
    *,
    loras: list[dict[str, Any]] | None,
    with_audio: bool,
    ephemeral: bool,
    output_format: str,
    restore_profiles: list[list[bytes]] | None,
    start_image_bytes: bytes | None,
    cast: str | None,
) -> dict[str, Any]:
    """Render the video through the WanGP service and return the standard result.

    Every adjacent keyframe pair is one start-to-end-frame segment, exactly like
    the sd-server high path: a coherent seed spans the segments, each segment is
    one WanGP job, and progress flows into the request registry so the monitor
    shows the render the same way it shows any other.
    """
    # A render can be started again after a voice interruption or another
    # card hand-back with the same request id. Give every invocation its own
    # token so a fresh WanGP submission never collides with an earlier
    # receipt that had different uploaded frames or a different seed.
    run_token = uuid.uuid4().hex[:8]
    seed = payload.get("seed")
    if len(segments) > 1 and seed in (None, ""):
        seed = int(uuid.uuid4().int & 0x7FFFFFFF)

    async def _upload_frame(role: str, data_url: str | None) -> str | None:
        if not data_url:
            return None
        raw = _decode_image_data(_normalize_media_data_url(data_url))
        if not raw:
            raise HTTPException(status_code=400, detail=f"Could not read the {role} frame.")
        suffix, _mime = _guess_container(raw)
        name = f"{role}-{uuid.uuid4().hex[:8]}{suffix}"
        return await wangp_backend.upload_media(name, raw)

    async def _cancel_quietly(job_id: str) -> None:
        if not job_id:
            return
        with suppress(Exception):
            await asyncio.wait_for(wangp_backend.cancel_job(job_id), timeout=5.0)

    async def _one_take(segment: dict[str, Any], seg_index: int) -> list[dict[str, Any]]:
        seg_prompt = prompt_text
        if segment.get("init_image") and segment.get("end_image"):
            seg_prompt = f"{seg_prompt}. {_KEYFRAME_BRIDGE_CUE}" if seg_prompt else _KEYFRAME_BRIDGE_CUE
        last_line = ""
        for attempt in range(_TAKE_MAX_RETRIES + 1):
            job_id = ""
            try:
                start_path = await _upload_frame("start", segment.get("init_image"))
                end_path = await _upload_frame("end", segment.get("end_image"))
                settings = wangp_backend.build_video_settings(
                    model_type, seg_prompt, start_path, end_path,
                    width, height, video_frames, seed, loras,
                )
                # The retry key is unique per attempt: a lost take is really
                # submitted again, while a retried request on the same attempt
                # still finds the job it already queued.
                attempt_key = f"{request_id}-{run_token}-{seg_index}" + (f"-r{attempt}" if attempt else "")
                job_id = await wangp_backend.submit_video_job(settings, attempt_key)
                deadline = time.monotonic() + _WANGP_JOB_TIMEOUT_S
                while True:
                    if time.monotonic() >= deadline:
                        raise _WangpJobFailed("WanGP render timed out.")
                    state = await wangp_backend.job_state(job_id)
                    line = wangp_backend.progress_line(state)
                    if line and line != last_line:
                        last_line = line
                        update_active_request_progress(request_id, response_chunk=f"[WanGP] {line}\n")
                    if state.get("done"):
                        message = wangp_backend.job_error(state)
                        if message:
                            raise _WangpJobFailed(message)
                        items = await wangp_backend.fetch_result_media(state)
                        if not items:
                            raise _WangpJobFailed("WanGP finished without media.")
                        return items
            except (wangp_backend.WangpUnavailable, httpx.TransportError) as exc:
                await _cancel_quietly(job_id)
                if attempt >= _TAKE_MAX_RETRIES:
                    raise HTTPException(
                        status_code=503, detail=f"WanGP render could not be run: {exc}"
                    ) from exc
                logger.warning(
                    "WanGP take lost (%s); trying it again (%d of %d).",
                    exc.__class__.__name__, attempt + 1, _TAKE_MAX_RETRIES,
                )
                await asyncio.sleep(_TAKE_RETRY_PAUSE_S)
            except asyncio.CancelledError:
                # The client went away or a voice needs the cards: stop the render on WanGP
                # too so it does not draw on for nobody.
                await _cancel_quietly(job_id)
                raise
            except (_WangpJobFailed, wangp_backend.WangpError) as exc:
                await _cancel_quietly(job_id)
                raise HTTPException(status_code=502, detail=f"WanGP render failed: {exc}") from exc
        raise HTTPException(status_code=502, detail="WanGP render failed")

    takes = [await _one_take(segment, seg_index) for seg_index, segment in enumerate(segments)]
    wangp_model_name = f"{wangp_backend.model_prefix()}{model_type}"
    if len(takes) == 1:
        items = await asyncio.to_thread(
            _persist_take_items,
            takes[0],
            wangp_model_name,
            output_format,
            keep_audio=with_audio,
            ephemeral=ephemeral,
            fps=fps,
            restore_profiles=restore_profiles,
            start_image_bytes=start_image_bytes,
            cast=cast,
        )
        result_data = {
            "id": f"wangp-{uuid.uuid4().hex[:8]}",
            "object": "video",
            "model": wangp_model_name,
            "data": items,
        }
    else:
        result_data = await asyncio.to_thread(
            _stitch_takes,
            [(items, {}) for items in takes],
            wangp_model_name,
            output_format,
            fps,
            ephemeral=ephemeral,
            keep_audio=with_audio,
            restore_profiles=restore_profiles,
            start_image_bytes=start_image_bytes,
            cast=cast,
        )
    return result_data


@app.post("/v1/videos/generations")
async def generate_videos(request: Request) -> JSONResponse:
    """OpenAI-compatible video generations endpoint.

    Supports:
    - Text-to-video: generate motion from a text prompt
    - Reference-image motion video/GIF: animate a subject's body, pose, and facial
      expression per the prompt using 1+ reference images
    - AI motion stitching: generate consecutive motion clips from ordered keyframes
      and concatenate them into one continuous video or animated GIF
    - Optional reference audio (ref_audios) or audio prompt for synchronized audio
    - output_format: "video" or "gif"
    """
    global active_sd_requests, _last_picture_at
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from None

    # Decode and validate optional face_profiles up front, before any model or
    # slot work, so malformed input fails fast (400) without touching the GPU.
    face_profiles = payload.get("face_profiles")
    if face_profiles is not None:
        if not isinstance(face_profiles, list) or len(face_profiles) > 2:
            raise HTTPException(status_code=400, detail="face_profiles must be a list of up to 2 spouse groups")
        for group in face_profiles:
            if not isinstance(group, list) or len(group) == 0 or len(group) > 16:
                raise HTTPException(status_code=400, detail="each face_profile group must contain 1-16 images")
            for img in group:
                if not _normalize_media_data_url(img):
                    raise HTTPException(status_code=400, detail="invalid image data in face_profiles")

    # 1. Resolve model and LoRAs (never run fill_image_defaults on video models,
    #    which would inject image-model step counts into the video prompt).
    raw_model = payload.get("model")
    model_config = raw_model if isinstance(raw_model, dict) else None
    requested_model = (str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else "") or default_video_model()
    # Trusted header only: a JSON-payload boolean is never enough for the privacy gate.
    # Only the sanctioned true/1 values are trusted, case-insensitively; a privacy gate
    # must not widen to other truthy words a client might happen to send.
    is_beloved = str(request.headers.get("X-Beloved-Request", "") or "").strip().lower() in ("1", "true")

    # WanGP is a generic Alpaca video offering: its models answer any video
    # request by name (including ones the Beloved app makes), show up in the
    # catalog and the Request Monitor like every other backend. No default
    # changes: whichever model the caller names is the one that renders.
    wangp_model_type = wangp_backend.match_video_model(requested_model)

    # Optional post-render portrait restoration: only for gated requests that
    # supplied both saved portrait groups, and only when the proxy host has
    # the optional models. Image bytes are decoded once, up front.
    restore_profiles: list[list[bytes]] | None = None
    if is_beloved and face_profiles and identity_restore is not None:
        decoded_groups: list[list[bytes]] = []
        for group in face_profiles:
            blobs: list[bytes] = []
            for img in group:
                raw = _decode_image_data(_normalize_media_data_url(img))
                if raw:
                    blobs.append(raw)
            if blobs:
                decoded_groups.append(blobs)
        if len(decoded_groups) == 2:
            restore_profiles = decoded_groups

    wangp_loras: list[dict[str, Any]] | None = None
    if wangp_model_type is not None:
        # WanGP keeps its own LoRA library, so the request's names and
        # strengths pass through instead of being settled against the
        # sd-server catalog; the service validates the names it does not have.
        asked = payload.pop("lora", None)
        pairs: list[tuple[str, Any]] = []
        if not (isinstance(asked, str) and asked.strip().lower() == "none"):
            try:
                pairs = image_loras.requested(asked)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        parsed: list[dict[str, Any]] = []
        for name, strength in pairs:
            requested_lora = str(name or "").strip()
            if not requested_lora:
                continue
            curated = _wangp_lora_for(requested_lora)
            if curated is not None:
                cleaned_files = list(curated.get("files") or [curated["file"]])
                public = curated["name"]
                if strength in (None, ""):
                    strength = curated.get("strength")
            else:
                cleaned = requested_lora
                # WanGP resolves add-ons from its own folder, so a bare identifier is
                # completed with the file extension it expects and paths are refused.
                if "\\" in cleaned or "/" in cleaned or ".." in cleaned or cleaned.lower().startswith("file:"):
                    raise HTTPException(status_code=400, detail=f"LoRA name is not valid: {name}")
                if not cleaned.lower().endswith(".safetensors"):
                    cleaned = f"{cleaned}.safetensors"
                cleaned_files = [cleaned]
                public = cleaned
            weight: float | None = None
            if strength not in (None, ""):
                try:
                    weight = float(strength)
                except (TypeError, ValueError):
                    raise HTTPException(
                        status_code=400, detail=f"The strength of {public} must be a number."
                    ) from None
            for cleaned in cleaned_files:
                if weight is None:
                    parsed.append({"name": cleaned})
                else:
                    parsed.append({"name": cleaned, "weight": weight})
        wangp_loras = parsed or None
    else:
        try:
            # Capture LoRA list for video generation
            loras = settle_loras(payload, requested_model, is_video=True, is_beloved=is_beloved)
        except ValueError as exc:
            detail = str(exc)
            if "beloved" in detail.lower():
                raise HTTPException(status_code=403, detail=detail) from exc
            raise HTTPException(status_code=400, detail=detail) from exc

    video_defaults, is_ltx = _video_profile_info(requested_model)

    # 2. Extract any explicit video-native quality overrides (converted to structured
    #    sample_params JSON instead of <sd_cpp_extra_args>, which vid_gen does not strip).
    native = extract_sd_video_native_params(payload)

    # 3. Claim the SD slot BEFORE ensure/load so unload_sd_model() cannot restart
    #    sd-server under us while shared-llm auto-load races the same VRAM.
    async with active_sd_requests_lock:
        active_sd_requests += 1

    result_data = None
    request_id = ""
    my_turn = False
    try:
        my_turn = await sd_execution_lock.acquire()
        await let_people_go_first()

        # Keep prompt clean natural language: strip any stray <sd_cpp_extra_args> block
        # because /sdcpp/v1/vid_gen passes prompt directly to Gemma-4 and would otherwise
        # render literal parameter JSON text across the generated video.
        prompt_text = _SD_EXTRA_ARGS_RE.sub("", str(payload.get("prompt", "") or "")).strip()
        with_audio = bool(payload.get("with_audio", False))
        ephemeral = bool(payload.get("ephemeral", False))
        audio_prompt = str(payload.get("audio_prompt") or "").strip()
        if with_audio and audio_prompt:
            prompt_text = f"{prompt_text}. Audio: {audio_prompt}" if prompt_text else audio_prompt

        request_id = str(uuid.uuid4())[:8]
        recorded_payload = (
            {"ephemeral": True, "mode": payload.get("mode"), "output_format": payload.get("output_format", "video")}
            if ephemeral
            else payload
        )
        register_active_request(
            request_id,
            requested_model or "stable-diffusion",
            "video_generation",
            recorded_payload,
            request_source=getattr(request.state, "request_source", "unknown"),
            client_ip=get_client_ip(request),
        )

        logger.info(
            "Forwarding video generation request: model=%s mode=%s output_format=%s keyframes=%d ref_images=%d with_audio=%s ephemeral=%s",
            requested_model,
            payload.get("mode"),
            payload.get("output_format", "video"),
            len(payload.get("keyframes") or []),
            len(payload.get("ref_images") or []),
            with_audio,
            ephemeral,
        )
        sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "alpaca-proxy/1.0",
        }

        # Extract and normalize media parameters for sd-server's native /sdcpp/v1/vid_gen API
        keyframes = [_normalize_media_data_url(item) for item in (payload.get("keyframes") or []) if item]
        ref_images = [_normalize_media_data_url(item) for item in (payload.get("ref_images") or []) if item]
        init_image = _normalize_media_data_url(payload.get("init_image")) if payload.get("init_image") else None
        end_image = _normalize_media_data_url(payload.get("end_image")) if payload.get("end_image") else None
        ref_audios = [_normalize_media_data_url(item, default_mime="audio/wav") for item in (payload.get("ref_audios") or []) if item]
        output_format = str(payload.get("output_format") or "video")

        if len(keyframes) == 1 and not init_image:
            init_image = keyframes[0]

        default_w = int(video_defaults.get("width") or (768 if is_ltx else 512))
        default_h = int(video_defaults.get("height") or 512)
        explicit_size = payload.get("size") or payload.get("resolution")
        if payload.get("width") and payload.get("height"):
            width, height = int(payload["width"]), int(payload["height"])
        elif explicit_size:
            size_w, size_h = _parse_size_wh(explicit_size, default_w, default_h)
            width = int(payload.get("width") or size_w)
            height = int(payload.get("height") or size_h)
        else:
            first_photo = init_image or (keyframes[0] if keyframes else (ref_images[0] if ref_images else None))
            width, height = _aspect_matched_video_size(first_photo, default_w, default_h)

        # LTX-2.5 image-to-video uses init_image (and optional end_image), not ref_images.
        # For 1 ref photo -> direct init_image animation.
        # For any other reference set (scene photos, saved face profiles, or both)
        # in reference mode -> composite them into one cohesive starting scene
        # via Qwen image-edit first so subjects appear together instead of the
        # model inventing people that were never in any photo.
        caller_mode = str(payload.get("mode") or "reference").strip().lower()
        composition_prompt = str(payload.get("composition_prompt") or "").strip() or None
        if (is_ltx or wangp_model_type is not None) and (ref_images or face_profiles) and not init_image and not keyframes:
            if caller_mode == "reference":
                # Reference mode: build one coherent starting still from the
                # reference photos (plus both spouse face profiles). A single
                # photo with no face profiles is animated directly; otherwise
                # composition runs through Qwen image-edit. Composition failure
                # raises HTTP 502 -- never fall back to keyframes/morphing.
                if len(ref_images) == 1 and not face_profiles:
                    init_image = ref_images[0]
                else:
                    init_image = await _compose_reference_start_frame(
                        sd_url, ref_images, prompt_text, width, height,
                        face_profiles=face_profiles,
                        composition_prompt=composition_prompt,
                    )
            else:
                # keyframes mode: references become ordered FLF2V keyframes only.
                # Reference mode never produces keyframes, and only keyframes mode
                # may use keyframes.
                keyframes = list(ref_images)
            ref_images = []

        # Plan stitch segments before deriving per-segment frames so total
        # duration_seconds is divided across segments instead of multiplying it.
        segments = plan_motion_stitch(keyframes) if len(keyframes) >= 2 else []
        if not segments:
            segments = [dict(init_image=init_image, end_image=end_image)]

        default_fps = int(video_defaults.get("fps") or (24 if is_ltx else 8))
        fps = int(payload.get("fps") or default_fps)

        raw_frames = payload.get("video_frames") if payload.get("video_frames") is not None else payload.get("frames")
        if raw_frames is not None:
            video_frames = _snap_video_frames(int(raw_frames), is_ltx)
            # The app derives raw_frames from the WHOLE clip's duration, so with
            # several segments that frame total must be divided across them,
            # not repeated per segment (which doubles or triples the length).
            if payload.get("duration_seconds") is not None and len(segments) > 1:
                per_segment = round((int(raw_frames) - 1) / len(segments)) + 1
                video_frames = _snap_video_frames(per_segment, is_ltx)
        elif payload.get("duration_seconds") is not None:
            per_segment_s = max(1.0, float(payload["duration_seconds"]) / max(1, len(segments)))
            derived = round(per_segment_s * fps) + 1
            video_frames = _snap_video_frames(derived, is_ltx, cap_derived=True)
        else:
            default_frames = int(video_defaults.get("video_frames") or (49 if is_ltx else 33))
            video_frames = _snap_video_frames(default_frames, is_ltx)

        # quality="high": the two-stage LTX DGL pipeline. It bypasses the single-stage
        # /sdcpp/v1/vid_gen path and renders through sd-server's DGL API instead,
        # returning MP4 media extracted into the existing result shape.
        quality = str(payload.get("quality") or "draft").strip().lower()
        # The composed/selected start portrait is the strongest identity anchor
        # for post-render restoration, so decode it once, after init_image is final.
        restore_start_bytes = (
            _decode_image_data(_normalize_media_data_url(init_image))
            if restore_profiles and init_image
            else None
        )
        restore_cast = str(payload.get("scene_cast") or "").strip().lower()
        if restore_cast not in ("auto", "solo1", "solo2", "couple"):
            restore_cast = None
        if wangp_model_type is not None:
            # WanGP is a render backend beside sd-server and follows the same card
            # rules: the cards are drained first (language models evicted, any
            # loaded picture model unloaded) and lent back for a voice until the
            # render can run. A voice interruption cancels the WanGP job inside
            # the render helper before the request is attempted again.
            wangp_model_name = f"{wangp_backend.model_prefix()}{wangp_model_type}"
            _mark_wangp_render_started(wangp_model_name)
            try:
                await _to_the_end(_prepare_wangp_cards())
                result_data = await make_on_the_cards(
                    _prepare_wangp_cards,
                    lambda: _generate_video_wangp(
                        request_id,
                        wangp_model_type,
                        payload,
                        prompt_text,
                        segments,
                        width,
                        height,
                        video_frames,
                        fps,
                        loras=wangp_loras,
                        with_audio=with_audio,
                        ephemeral=ephemeral,
                        output_format=output_format,
                        restore_profiles=restore_profiles,
                        start_image_bytes=restore_start_bytes,
                        cast=restore_cast,
                    ),
                    _leave_picture_server,
                )
            finally:
                _mark_wangp_render_ended(wangp_model_name)
            if result_data.get("data") and result_data["data"][0].get("mime"):
                result_data["mime"] = result_data["data"][0]["mime"]
            return JSONResponse(content=result_data)

        await _to_the_end(ensure_sd_model_loaded(requested_model))

        if quality == "high":
            # Every adjacent keyframe pair is one first-to-last-frame segment;
            # a single init/end pair is the same loop with one iteration. One
            # coherent seed across segments keeps style and lighting consistent
            # when bridging gaps between photos.
            dgl_seed = payload.get("seed")
            if len(segments) > 1 and dgl_seed in (None, ""):
                dgl_seed = int(uuid.uuid4().int & 0x7FFFFFFF)

            async def _one_dgl_take(segment: dict) -> list[dict[str, Any]]:
                """One DGL take, tried again when sd-server was restarted underneath it."""
                seg_prompt = prompt_text
                if segment.get("init_image") and segment.get("end_image"):
                    seg_prompt = f"{seg_prompt}. {_KEYFRAME_BRIDGE_CUE}" if seg_prompt else _KEYFRAME_BRIDGE_CUE
                for attempt in range(_TAKE_MAX_RETRIES + 1):
                    try:
                        return await _generate_video_dgl_high(
                            sd_url,
                            headers,
                            requested_model,
                            seg_prompt,
                            width,
                            height,
                            video_frames,
                            fps,
                            dgl_seed,
                            str(payload.get("negative_prompt") or ""),
                            segment.get("init_image"),
                            segment.get("end_image"),
                            with_audio,
                            loras,
                            ephemeral,
                            output_format,
                        )
                    except (_TransientSdTake, httpx.TransportError) as exc:
                        if attempt >= _TAKE_MAX_RETRIES:
                            raise
                        logger.warning(
                            "Video take lost (%s); trying it again (%d of %d) once sd-server is back.",
                            exc.__class__.__name__,
                            attempt + 1,
                            _TAKE_MAX_RETRIES,
                        )
                        await asyncio.sleep(_TAKE_RETRY_PAUSE_S)
                raise HTTPException(status_code=502, detail="sd-server video take failed")

            dgl_takes = [await _one_dgl_take(segment) for segment in segments]

            if len(dgl_takes) == 1:
                dgl_items = await asyncio.to_thread(
                    _persist_take_items,
                    dgl_takes[0],
                    requested_model,
                    output_format,
                    keep_audio=with_audio,
                    ephemeral=ephemeral,
                    fps=fps,
                    restore_profiles=restore_profiles,
                    start_image_bytes=restore_start_bytes,
                    cast=restore_cast,
                )
                result_data = {
                    "id": f"dgl-{uuid.uuid4().hex[:8]}",
                    "object": "video",
                    "model": requested_model,
                    "data": dgl_items,
                }
            else:
                # Several segments are the stitched motion video: restore every
                # take, then join the clips (boundary duplicate dropped) or, for
                # a GIF, join the frame lists and encode once.
                result_data = await asyncio.to_thread(
                    _stitch_takes,
                    [(items, {}) for items in dgl_takes],
                    requested_model,
                    output_format,
                    fps,
                    ephemeral=ephemeral,
                    keep_audio=with_audio,
                    restore_profiles=restore_profiles,
                    start_image_bytes=restore_start_bytes,
                    cast=restore_cast,
                )
            if result_data.get("data") and result_data["data"][0].get("mime"):
                result_data["mime"] = result_data["data"][0]["mime"]
            return JSONResponse(content=result_data)

        # quality missing or "draft": single-stage /sdcpp/v1/vid_gen (backward
        # compatibility with existing clients and tests).
        # Build native sd-server /sdcpp/v1/vid_gen payload.
        # Do NOT send "model" as a string: sd-server validates "model" as a model_config object
        # and returns 400 {"code":"invalid_model_config","error":"expected an object"} for strings.
        native_payload: dict[str, Any] = {
            "prompt": prompt_text,
            "width": width,
            "height": height,
            "video_frames": video_frames,
            "fps": fps,
        }
        if model_config is not None:
            native_payload["model"] = model_config
        if payload.get("seed") not in (None, ""):
            native_payload["seed"] = int(payload["seed"])
        if payload.get("negative_prompt"):
            native_payload["negative_prompt"] = str(payload["negative_prompt"])

        # Structured sample_params from profile video_defaults + caller overrides
        sample_params: dict[str, Any] = {}
        explicit_steps = native.get("sample_steps")
        custom_sigmas = video_defaults.get("custom_sigmas") if isinstance(video_defaults.get("custom_sigmas"), list) else None
        if explicit_steps is not None:
            sample_params["sample_steps"] = int(explicit_steps)
        elif custom_sigmas:
            sample_params["custom_sigmas"] = list(custom_sigmas)
        elif video_defaults.get("steps") is not None:
            sample_params["sample_steps"] = int(video_defaults["steps"])
        method = native.get("sample_method") or video_defaults.get("sampling_method")
        if method:
            sample_params["sample_method"] = str(method)
        cfg = (native.get("guidance") or {}).get("txt_cfg") if isinstance(native.get("guidance"), dict) else None
        if cfg is None and video_defaults.get("cfg_scale") is not None:
            cfg = float(video_defaults["cfg_scale"])
        if cfg is not None:
            sample_params["guidance"] = {"txt_cfg": float(cfg)}
        if sample_params:
            native_payload["sample_params"] = sample_params

        # Add reference images and init/end frame for motion control
        if ref_images:
            native_payload["ref_images"] = ref_images
        if init_image:
            native_payload["init_image"] = init_image
        if end_image:
            native_payload["end_image"] = end_image
        if ref_audios:
            native_payload["ref_audios"] = ref_audios
        # Attach LoRAs (engine path/multiplier form) so every per-segment take,
        # including multi-keyframe stitch segments and take retries, receives them.
        if loras:
            native_payload["lora"] = image_loras.for_the_native_engine(loras)

        if not client_sd_httpx:
            raise HTTPException(status_code=503, detail="SD HTTP client is not initialized.")

        # Use one coherent seed across multi-keyframe segments so style and
        # lighting stay consistent when bridging gaps between photos.
        if len(segments) > 1 and "seed" not in native_payload:
            native_payload["seed"] = int(uuid.uuid4().int & 0x7FFFFFFF)

        async def _attempt_take(segment: dict) -> tuple[list[dict], dict]:
            """Submit one vid_gen job and follow it to a finished result."""
            take = dict(native_payload)
            seg_prompt = prompt_text
            if is_ltx and segment.get("init_image") and segment.get("end_image"):
                seg_prompt = f"{seg_prompt}. {_KEYFRAME_BRIDGE_CUE}" if seg_prompt else _KEYFRAME_BRIDGE_CUE
            take["prompt"] = seg_prompt
            for field in ("init_image", "end_image"):
                value = segment.get(field)
                if value:
                    take[field] = value
                else:
                    take.pop(field, None)
            # sd-server enforces mutual exclusion between init_image/end_image and ref_images
            if is_ltx and (take.get("init_image") or take.get("end_image")):
                take.pop("ref_images", None)
            resp = await make_on_the_cards(
                lambda: ensure_sd_model_loaded(requested_model),
                lambda: client_sd_httpx.post(
                    f"{sd_url}/sdcpp/v1/vid_gen",
                    json={k: v for k, v in take.items() if v not in (None, "")},
                    headers=headers,
                    timeout=httpx.Timeout(1800.0, connect=30.0),
                ),
                _leave_picture_server,
            )
            if resp.status_code >= 400:
                logger.error(f"sd-server error {resp.status_code}: {resp.text}")
                error_cls = _TransientSdTake if resp.status_code >= 500 else HTTPException
                raise error_cls(status_code=502, detail=f"sd-server error: {resp.text}")
            answer = resp.json() or {}
            job_id = answer.get("id") or answer.get("job_id") or answer.get("task_id")
            status = str(answer.get("status", "")).lower()
            if job_id and status not in ("completed", "succeeded", "done", "failed", "cancelled", "canceled"):
                answer = await _poll_sd_video_job(sd_url, str(job_id), headers)
            items = _job_media(answer)
            if not items:
                raise HTTPException(status_code=502, detail="sd-server returned no video or frames")
            return items, answer

        async def _one_take(segment: dict) -> tuple[list[dict], dict]:
            """One take, tried again when sd-server was restarted or evicted underneath it.

            Only the lost take is redone: takes that already finished stay finished, so a
            long multi-photo render survives a voice or a song borrowing the cards.
            """
            for attempt in range(_TAKE_MAX_RETRIES + 1):
                try:
                    return await _attempt_take(segment)
                except (_TransientSdTake, httpx.TransportError) as exc:
                    if attempt >= _TAKE_MAX_RETRIES:
                        raise
                    logger.warning(
                        "Video take lost (%s); trying it again (%d of %d) once sd-server is back.",
                        exc.__class__.__name__,
                        attempt + 1,
                        _TAKE_MAX_RETRIES,
                    )
                    await asyncio.sleep(_TAKE_RETRY_PAUSE_S)
            raise HTTPException(status_code=502, detail="sd-server video take failed")

        try:
            takes = [await _one_take(segment) for segment in segments]
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to forward request to sd-server: {e!r}")
            raise HTTPException(
                status_code=503,
                detail=f"sd-server video generation failed: {e.__class__.__name__}: {e}",
            ) from e

        # A single take is returned as-is. Several takes are the stitched
        # motion video: join the clips (boundary duplicate dropped) or, for a
        # GIF, join the frame lists and encode once.
        if len(takes) == 1:
            items, answer = takes[0]
            items = await asyncio.to_thread(
                _persist_take_items,
                items,
                requested_model,
                output_format,
                keep_audio=with_audio,
                ephemeral=ephemeral,
                fps=int(native_payload.get("fps") or default_fps),
                restore_profiles=restore_profiles,
                start_image_bytes=restore_start_bytes,
                cast=restore_cast,
            )
            result_data = {**answer, "data": items}
            if items and items[0].get("mime"):
                result_data["mime"] = items[0]["mime"]
        else:
            result_data = await asyncio.to_thread(
                _stitch_takes,
                takes,
                requested_model,
                output_format,
                int(native_payload.get("fps") or default_fps),
                ephemeral=ephemeral,
                keep_audio=with_audio,
                restore_profiles=restore_profiles,
                start_image_bytes=restore_start_bytes,
                cast=restore_cast,
            )
            if result_data.get("data") and result_data["data"][0].get("mime"):
                result_data["mime"] = result_data["data"][0]["mime"]
        return JSONResponse(content=result_data)
    finally:
        if my_turn:
            sd_execution_lock.release()
        _last_picture_at = time.monotonic()
        async with active_sd_requests_lock:
            active_sd_requests = max(0, active_sd_requests - 1)
            active_sd_requests_lock.notify_all()

        # Record the generated video/GIF into the request history for the UI
        # (never retain private ephemeral media in memory or history).
        media_items = []
        if result_data and not ephemeral:
            for item in result_data.get("data", []) or []:
                b64 = item.get("b64_json")
                url = item.get("url")
                if b64:
                    media_items.append({"type": "b64_json", "data": b64})
                elif url:
                    media_items.append({"type": "url", "data": url})
        if request_id:
            with active_request_details_lock:
                detail = active_request_details.get(request_id)
                if detail is not None:
                    detail["media"] = media_items
            if result_data is not None:
                complete_active_request(
                    request_id,
                    final_response="Generated ephemeral media." if ephemeral else f"Generated {len(media_items)} media item(s).",
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            else:
                complete_active_request(
                    request_id,
                    final_response="Video generation failed.",
                    prompt_tokens=0,
                    completion_tokens=0,
                )

# --------------------------------------------------------------------------- video models listing
@app.get("/v1/videos/models")
async def list_video_models() -> JSONResponse:
    """List available video generation models.

    Uses sd-server's model list when it provides one; otherwise builds a local
    list from installed models that support video generation.
    """
    def _video_entries() -> list[dict[str, Any]]:
        names: list[str] = []
        for name, blob, meta in iter_all_sd_models():
            if _VIDEO_MODEL_HINT.search(name):
                names.append(name)
                continue
            info = meta if isinstance(meta, dict) else {}
            profile = get_model_profile(blob) or {}
            family = str(profile.get("video_family") or info.get("video_family") or "").lower()
            media_type = str(profile.get("media_type") or info.get("media_type") or "").lower()
            if family or media_type == "video":
                names.append(name)
        return [{"id": name, "object": "model", "owned_by": "alpaca"} for name in names]

    sd_url = os.getenv("SD_SERVER_URL", "http://localhost:8081")
    # WanGP models ride the same catalog under their backend prefix; the
    # service is optional, so a dead or disabled WanGP just leaves them out.
    wangp_entries: list[dict[str, Any]] = []
    if await wangp_backend.available():
        try:
            wangp_entries = await wangp_backend.video_catalog()
        except wangp_backend.WangpError as exc:
            logger.debug("WanGP catalog unavailable: %s", exc.__class__.__name__)
    if client_sd_httpx:
        try:
            resp = await client_sd_httpx.get(f"{sd_url}/sdcpp/v1/capabilities", timeout=3.0)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, dict) and isinstance(body.get("data"), list) and body["data"]:
                    if wangp_entries:
                        return JSONResponse(content={**body, "data": body["data"] + wangp_entries})
                    return JSONResponse(content=body)
                entries = _video_entries() + wangp_entries
                if isinstance(body, dict):
                    return JSONResponse(content={**body, "data": entries})
                return JSONResponse(content={"data": entries})
        except Exception as e:
            logger.debug(f"Failed to fetch video models from sd-server: {e!r}")
    return JSONResponse(content={"data": _video_entries() + wangp_entries})


# --------------------------------------------------------------------------- video capabilities
@app.get("/v1/videos/capabilities")
async def get_video_capabilities() -> JSONResponse:
    """Report video generation capabilities supported by the running sd-server build.

    Samplers, schedulers, output formats, and native parameter support reported
    by the server, so the UI offers only the controls the build actually provides.
    """
    caps = await get_sd_video_capabilities()
    if caps is None:
        return JSONResponse(status_code=503, content={"error": "sd-server video capabilities unavailable", "native": False})
    return JSONResponse(content={**caps, "native": True})


async def _get_host_cpu_tctl_c() -> float | None:
    """Host CPU package temp (AMD Tctl) from sysfs hwmon.

    hwmon is not namespaced, so the host's k10temp/zenpower sensors are visible
    from inside the (host-network) proxy container at /sys/class/hwmon.
    """
    import glob

    try:
        for name_path in glob.glob("/sys/class/hwmon/hwmon*/name"):
            try:
                with open(name_path) as f:
                    name = (f.read() or "").strip().lower()
            except OSError:
                continue
            if name not in ("k10temp", "zenpower"):
                continue
            hwmon_dir = name_path.rsplit("/", 1)[0]
            for temp_file in sorted(glob.glob(f"{hwmon_dir}/temp*_input")):
                try:
                    with open(temp_file) as f:
                        milli = int((f.read() or "0").strip())
                except (OSError, ValueError):
                    continue
                if milli > 0:
                    return milli / 1000.0
    except Exception as e:
        logger.debug(f"hwmon Tctl read failed: {e}")
    return None


async def _get_gpu_temp_c() -> int | None:
    """GPU temperature via nvidia-smi inside the llama-server container."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *nvidia_smi_command(
                "llama-server",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            temps = [int(line.strip()) for line in stdout.decode().splitlines() if line.strip()]
            if temps:
                return max(temps)
    except Exception as e:
        logger.debug(f"GPU temp query failed: {e}")
    return None


@app.get("/admin/temps")
async def admin_temps():
    """Live hardware temperatures (CPU Tctl + GPU) for the web thermal watchdog."""
    cpu, gpu = await asyncio.gather(_get_host_cpu_tctl_c(), _get_gpu_temp_c())
    return {"cpu": cpu, "gpu": gpu}


async def _get_gpu_vram_telemetry() -> tuple[int, int, int]:
    """Queries aggregated GPU VRAM metrics across visible GPUs from llama-server."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *nvidia_smi_command(
                "llama-server",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            lines = [line.strip() for line in stdout.decode().splitlines() if line.strip()]
            totals = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    totals.append((int(parts[0]), int(parts[1]), int(parts[2])))
            if totals:
                return (
                    sum(t[0] for t in totals),
                    sum(t[1] for t in totals),
                    sum(t[2] for t in totals),
                )
    except Exception as e:
        logger.debug(f"Failed to query VRAM metrics: {e}")
    return 8192, 0, 8192  # Default fallback if query fails


@app.get("/admin/sd/health")
async def admin_sd_health():
    """Retrieve Stable Diffusion health, active model, and memory telemetry."""
    async with vram_monitoring_lock:
        active_model = active_sd_model

    sd_healthy = await check_sd_server_health()
    total_vram, used_vram, free_vram = await _get_gpu_vram_telemetry()

    last_model = None
    if not active_model:
        last_cfg = get_last_model_config()
        if last_cfg:
            last_model = {
                "model_path": last_cfg.get("model_path") or "",
                "model_family": last_cfg.get("model_family") or "",
            }

    return {
        "online": True,
        "active_model": active_model,
        "last_model": last_model,
        "wangp_active_model": active_wangp_model,
        "sd_server_healthy": sd_healthy,
        "queue_depth": 0,
        "vram_total_mb": total_vram,
        "vram_used_mb": used_vram,
        "vram_free_mb": free_vram,
    }


@app.post("/admin/stop/{name}")
async def admin_stop(name: str):
    """End the request that was sent with this name in ``X-Stop-Name``, as if its caller had hung up."""
    left = _named_callers.get(name)
    if left is not None:
        left.set()
    return {"stopped": left is not None}


@app.post("/admin/sd/unload")
async def admin_sd_unload():
    """Manually request to unload the Stable Diffusion model."""
    while True:
        # Wait before taking the lock: a picture whose turn comes needs that lock to load its
        # model, and with both waiting for each other nothing worked any more (Dec 2026).
        async with active_sd_requests_lock:
            while active_sd_requests > 0:
                await active_sd_requests_lock.wait()
        async with backend_swap_lock:
            async with active_sd_requests_lock:
                if active_sd_requests > 0:
                    continue
            success = await _unload_sd_now()
        break
    if success:
        return {"status": "success", "message": "Stable Diffusion model evicted."}
    else:
        return JSONResponse(status_code=500, content={"error": "Failed to unload SD model."})


# Management API
@app.get("/")
async def root_status():
    """Ollama-compatible root probe (clients such as SharedLLM poll GET /)."""
    return PlainTextResponse("Ollama is running")


@app.get("/health")
@app.get("/healthz")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "version": API_VERSION}


@app.get("/admin/health")
async def admin_health():
    """Comprehensive health check for Alpaca proxy, llama-server, and model inventory."""
    health = {
        "proxy": {"status": "ok", "uptime_seconds": round(time.time() - metrics["start_time"], 1)},
        "llama_server": {"status": "unknown", "url": LLAMA_SERVER_URL},
        "engines": {},
        "models": {"total_local": 0, "loaded": 0, "available": []},
    }

    # Check each engine independently. An optional engine being down must never
    # rewrite the main engine's health, so each check is isolated and the overall
    # status stays keyed to the main engine (the household's default).
    for engine in VALID_ENGINES:
        if not engine_is_configured(engine):
            health["engines"][engine] = {"status": "unconfigured", "configured": False, "url": ""}
            continue
        url = engine_url_for_engine(engine)
        status: dict[str, Any] = {"status": "unknown", "configured": True, "url": url}
        try:
            health_path = "/v1/models" if engine_protocol(engine) == "openai" else "/health"
            resp = await client_httpx.get(f"{url}{health_path}", headers=engine_headers(engine) or None, timeout=httpx.Timeout(5.0))
            status["status"] = "ok" if resp.status_code == 200 else "error"
            status["http_status"] = resp.status_code
        except Exception as e:
            status["status"] = "error"
            status["error"] = str(e)
        health["engines"][engine] = status
        if engine == ENGINE_MAIN:
            health["llama_server"] = status
    health["prism_server"] = health["engines"][ENGINE_PRISM]
    health["vision_server"] = health["engines"][ENGINE_VISION]

    # Count local models
    local_models = []
    for manifest_base, path, manifest in iter_local_manifests():
        mn = manifest_model_name(manifest_base, path)
        if mn:
            info = manifest_stats(path, manifest)
            local_models.append(
                {
                    "name": mn,
                    "size": info["size"],
                    "details": info["details"],
                    "capabilities": info["capabilities"],
                }
            )
    health["models"]["total_local"] = len(local_models)
    health["models"]["available"] = [m["name"] for m in local_models]

    # Count loaded models
    try:
        loaded = await loaded_models_from_router()
        health["models"]["loaded"] = len(loaded)
        health["models"]["loaded_names"] = [public_model_name(r["name"]) for r in loaded]
    except Exception:
        health["models"]["loaded"] = -1

    # Overall status
    health["overall"] = "ok" if health["llama_server"]["status"] == "ok" else "degraded"
    return JSONResponse(health)


@app.get("/admin/vram-recommendations")
async def admin_vram_recommendations():
    """VRAM step-down records for the recommendations UI.

    Lists every non-bench-verified model the budgeter had to step down at load
    time, with repeat offenders flagged recommend=True so the dashboard can
    suggest permanent profile changes.
    """
    return JSONResponse({"recommendations": _vram_downgrade_recommendations()})


# What a model's crash history has taught the proxy, and the reset for it. The learned state is
# only ever written by load failures, so a run of false crashes (2026-11-22: swaps that loaded
# the next model before the old one had released its VRAM) leaves it polluted for good. It is
# never cleared automatically: startup must not forget a genuine lesson.
LEARNED_STATE_KINDS = ("vram_downgrades", "safe_settings", "mtp_incompatible", "crashed")


def reset_learned_model_state(backend_model: str, kinds: list[str] | tuple[str, ...] | None = None) -> dict:
    """Forget what load failures taught the proxy about one model. Returns what was cleared.

    ``kinds`` picks from ``LEARNED_STATE_KINDS`` (default: all): the VRAM step-down record in
    ``.vram-downgrades.json``, the safe-settings mark, the MTP-incompatible mark, and the
    in-memory crashed flag. The next load uses the model's own models.ini settings again.
    """
    chosen = list(LEARNED_STATE_KINDS if kinds is None else kinds)
    unknown = [k for k in chosen if k not in LEARNED_STATE_KINDS]
    if unknown:
        raise ValueError(f"unknown state kind(s) {unknown}; choose from {list(LEARNED_STATE_KINDS)}")
    cleared: dict[str, object] = {}
    if "vram_downgrades" in chosen:
        path = os.path.join(ROUTER_MODELS_DIR, _VRAM_DOWNGRADES_FILE)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            prev = data.pop(backend_model, None)
            if prev is not None:
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, path)
                cleared["vram_downgrades"] = int(prev.get("count", 0)) if isinstance(prev, dict) else True
    if "crashed" in chosen and crashed_models.pop(backend_model, None) is not None:
        cleared["crashed"] = True
    if "mtp_incompatible" in chosen and backend_model in MTP_INCOMPATIBLE_MODELS:
        MTP_INCOMPATIBLE_MODELS.discard(backend_model)
        save_mtp_incompatible_models()
        cleared["mtp_incompatible"] = True
    if "safe_settings" in chosen and backend_model in SAFE_SETTINGS_MODELS:
        SAFE_SETTINGS_MODELS.discard(backend_model)
        save_safe_settings_models()
        cleared["safe_settings"] = True
    logger.info(f"Reset learned load state for {backend_model}: {cleared or 'nothing was recorded'}")
    return cleared


@app.post("/admin/models/reset-learned-state")
async def admin_reset_learned_state(request: Request):
    """Clear a model's learned VRAM step-downs, safe settings, MTP mark and crashed flag.

    Body: ``{"model": "<router id or name:tag>", "kinds": [...]}`` (``kinds`` optional, default
    every kind in ``LEARNED_STATE_KINDS``). Never run automatically.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    model = (body or {}).get("model")
    if not model or not isinstance(model, str):
        raise HTTPException(status_code=400, detail="model is required")
    kinds = body.get("kinds")
    if kinds is not None and not (isinstance(kinds, list) and all(isinstance(k, str) for k in kinds)):
        raise HTTPException(status_code=400, detail=f"kinds must be a list drawn from {list(LEARNED_STATE_KINDS)}")
    backend_model = model
    # A model that no longer resolves can still have stale records under the id given.
    with suppress(Exception):
        backend_model = (await resolve_router_model(model, reload=False))["backend_model"]
    try:
        cleared = reset_learned_model_state(backend_model, kinds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"model": backend_model, "cleared": cleared})


@app.get("/admin/system")
async def admin_system():
    """System information: GPU memory, RAM, CPU, disk usage."""
    import platform
    import shutil

    try:
        import psutil
    except ImportError:
        psutil = None

    info = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }

    # RAM and CPU usage via psutil
    if psutil:
        try:
            vm = psutil.virtual_memory()
            info["ram_usage"] = {
                "total_gb": round(vm.total / 1e9, 2),
                "available_gb": round(vm.available / 1e9, 2),
                "used_gb": round(vm.used / 1e9, 2),
                "used_pct": vm.percent,
            }
            info["cpu_usage"] = sample_cpu_usage()
        except Exception as e:
            logger.warning(f"Failed to fetch psutil system metrics: {e}")

    # GPU information via docker exec into llama-server (which holds the GPU reservation).
    # The proxy has no GPU device access itself - it uses the Docker socket it already mounts.
    try:
        proc = await asyncio.create_subprocess_exec(
            *nvidia_smi_command(
                "llama-server",
                "--query-gpu=gpu_name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        gpus = []
        if proc.returncode == 0:
            for line in stdout.decode().strip().split("\n"):
                if line:
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 4:
                        name, total, used, free = parts
                        total_i, used_i, free_i = int(total), int(used), int(free)
                        gpus.append(
                            {
                                "name": name,
                                "total_mb": total_i,
                                "used_mb": used_i,
                                "free_mb": free_i,
                                "used_pct": round(used_i / total_i * 100, 1) if total_i > 0 else 0,
                            }
                        )
        info["gpu_info"] = gpus if gpus else {"error": "no GPU data from llama-server"}
    except Exception as e:
        logger.debug(f"GPU query via docker exec failed: {e}")
        info["gpu_info"] = {"error": "unavailable"}

    # Disk usage
    for path_name, path in [
        ("models_dir", OLLAMA_BASE),
        ("router_models_dir", ROUTER_MODELS_DIR),
    ]:
        try:
            total, used, free = shutil.disk_usage(path)
            info[f"{path_name}_disk"] = {
                "total_gb": round(total / 1e9, 2),
                "used_gb": round(used / 1e9, 2),
                "free_gb": round(free / 1e9, 2),
                "used_pct": round(used / total * 100, 1) if total > 0 else 0,
            }
        except Exception:
            info[f"{path_name}_disk"] = {"error": "unavailable"}

    # llama-server props (includes GPU info)
    try:
        resp = await client_httpx.get(f"{LLAMA_SERVER_URL}/props", timeout=httpx.Timeout(5.0))
        if resp.status_code == 200:
            props = resp.json()
            info["llama_server_props"] = {
                "model_path": props.get("model_path"),
                "chat_template": props.get("chat_template", "")[:100] + "..." if props.get("chat_template") else None,
                "n_ctx": props.get("n_ctx"),
                "n_gpu_layers": props.get("n_gpu_layers"),
                "flash_attn": props.get("flash_attn"),
                "build_info": props.get("build_info"),
                "slots": props.get("slots"),
            }
    except Exception:
        info["llama_server_props"] = {"error": "unavailable"}

    # GPU memory from llama-server metrics (if available)
    try:
        resp = await client_httpx.get(f"{LLAMA_SERVER_URL}/metrics", timeout=httpx.Timeout(5.0))
        if resp.status_code == 200:
            # Parse Prometheus metrics for GPU info
            text = resp.text
            gpu_info = {}
            for line in text.split("\n"):
                if "gpu" in line.lower() and not line.startswith("#"):
                    parts = line.split()
                    if len(parts) >= 2:
                        gpu_info[parts[0]] = parts[1]
            if gpu_info:
                info["gpu_metrics"] = gpu_info
    except Exception:
        pass

    return JSONResponse(info)


@app.get("/admin/logs/llama-server")
async def get_llama_server_logs(limit: int = 150):
    """Fetches the last N lines from the llama-server container logs using docker logs."""
    import subprocess

    try:
        res = subprocess.check_output(
            ["docker", "logs", "--tail", str(limit), "llama-server"],
            stderr=subprocess.STDOUT,
            text=True,
        )
        return {"logs": res.split("\n")}
    except Exception as e:
        logger.warning(f"Failed to fetch llama-server container logs: {e}")
        return {
            "error": "Failed to fetch llama-server container logs.",
            "detail": str(e),
            "logs": [
                "Container logs unavailable. Verify that the docker socket/daemon is accessible or permission is granted."
            ],
        }


@app.get("/admin/metrics")
async def admin_metrics():
    """Performance metrics: request counts, token throughput, latency stats."""
    async with metrics_lock:
        uptime = time.time() - metrics["start_time"]
        result = {
            "uptime_seconds": round(uptime, 1),
            "requests_total": metrics["requests_total"],
            "requests_by_endpoint": dict(metrics["requests_by_endpoint"]),
            "tokens_generated": metrics["tokens_generated"],
            "tokens_prompted": metrics["tokens_prompted"],
            "errors_total": metrics["errors_total"],
            "avg_latency_ms": round(metrics["avg_latency_ms"], 2),
            "latency_samples": len(metrics["latency_samples"]),
        }
        # Calculate throughput
        if uptime > 0:
            result["requests_per_second"] = round(metrics["requests_total"] / uptime, 3)
            result["tokens_generated_per_second"] = round(metrics["tokens_generated"] / uptime, 3)
        return JSONResponse(result)


@app.get("/admin/models")
async def admin_models():
    """Extended model inventory with sizes, quantization, manifests, download status."""
    models = []
    # Read each router once. An optional engine outage contributes no entries;
    # main keeps its original call and error handling (unknown status for every
    # model).
    router_listings: dict[str, list] = {}
    for engine in VALID_ENGINES:
        try:
            router_listings[engine] = await (
                fetch_router_models(reload=False)
                if engine == ENGINE_MAIN
                else _fetch_router_models_best_effort(engine)
            )
        except Exception:
            router_listings[engine] = []
    for manifest_base, path, manifest in iter_local_manifests():
        mn = manifest_model_name(manifest_base, path)
        if not mn:
            continue
        info = manifest_stats(path, manifest)

        # A profile's engine decides which router owns the status.
        model_engine = engine_for_model(mn)
        router_status = "unknown"
        try:
            candidates = router_model_candidates(mn, manifest, engine=model_engine)
            for entry in router_listings[model_engine]:
                if router_entry_matches(entry, candidates):
                    router_status = router_entry_status(entry)
                    break
        except Exception:
            pass

        # Calculate blob info
        blobs = []
        total_blob_size = 0
        for layer in manifest.get("layers", []):
            digest = layer.get("digest", "")
            size = layer.get("size", 0)
            blob_path = blob_path_for_digest(digest)
            exists = os.path.exists(blob_path)
            blobs.append(
                {
                    "digest": normalize_digest(digest),
                    "size": size,
                    "exists": exists,
                    "media_type": layer.get("mediaType", ""),
                }
            )
            if exists:
                total_blob_size += size

        models.append(
            {
                "name": mn,
                "size": info["size"],
                "total_blob_size": total_blob_size,
                "digest": info["digest"],
                "details": info["details"],
                "capabilities": info["capabilities"],
                "context_length": info["context_length"],
                "modified_at": info["modified_at"],
                "engine": model_engine,
                "router_status": router_status,
                "blobs": blobs,
                "blob_count": len(blobs),
                "complete": is_model_complete(manifest),
            }
        )

    return {"models": models, "total": len(models)}


@app.get("/admin/usage")
async def admin_usage():
    """Model usage statistics: load/unload frequency, popularity, recent events."""
    async with model_usage_lock:
        recent_events = list(model_usage_log[-50:])

    # Calculate per-model statistics
    model_stats = {}
    for event in model_usage_log:
        model = event["model"]
        if model not in model_stats:
            model_stats[model] = {
                "loads": 0,
                "unloads": 0,
                "last_loaded": None,
                "last_unloaded": None,
            }
        if event["event"] == "loaded":
            model_stats[model]["loads"] += 1
            model_stats[model]["last_loaded"] = event["timestamp"]
        elif event["event"] == "unloaded":
            model_stats[model]["unloads"] += 1
            model_stats[model]["last_unloaded"] = event["timestamp"]

    # Calculate popularity (total loads per model)
    popular_models = sorted(model_stats.items(), key=lambda x: x[1]["loads"], reverse=True)

    return {
        "recent_events": recent_events,
        "model_stats": model_stats,
        "popular_models": [{"model": m, "stats": s} for m, s in popular_models],
        "total_events": len(model_usage_log),
    }


@app.get("/admin/requests")
async def admin_requests():
    """Retrieve detailed state of currently active and recently completed requests."""
    with active_request_details_lock:
        active = list(active_request_details.values())
        completed = list(completed_requests)
    return {
        "active_requests": active,
        "completed_requests": completed,
        "queued_requests": queued_request_details(),
        "server_context": {"host_ips": host_lan_ips(), "external_ip": host_external_ip()},
    }


@app.post("/admin/requests/clear")
async def admin_requests_clear():
    """Clear recently completed requests buffer (memory + disk)."""
    with active_request_details_lock:
        completed_requests.clear()
    with resubmittable_requests_lock:
        resubmittable_requests.clear()
    # Also remove the persisted file so a future restart doesn't reload stale data.
    try:
        if os.path.exists(_COMPLETED_REQUESTS_PATH):
            os.remove(_COMPLETED_REQUESTS_PATH)
    except Exception:
        pass
    return {"status": "success", "message": "Completed requests history and resubmit cache cleared."}


@app.delete("/admin/requests/{request_id}")
async def cancel_request(request_id: str):
    """Cancel a stuck/active request by ID."""
    with active_request_details_lock:
        if request_id in active_request_details:
            req = active_request_details.pop(request_id)
            return {
                "status": "cancelled",
                "request_id": request_id,
                "model": req.get("model", "unknown"),
            }
        else:
            return {"status": "not_found", "message": f"Request {request_id} not found"}


@app.get("/admin/resubmit/all")
async def get_all_resubmit_data():
    """Get all stored requests for resubmission (keyed by request_id)."""
    with resubmittable_requests_lock:
        return resubmittable_requests


@app.get("/admin/resubmit/{request_id}")
async def get_resubmit_data(request_id: str):
    """Get stored request data for resubmission (persists indefinitely)."""
    with resubmittable_requests_lock:
        if request_id in resubmittable_requests:
            return resubmittable_requests[request_id]
        else:
            return JSONResponse(
                status_code=404,
                content={"error": f"Request {request_id} not found in persistent storage"},
            )


_admin_context_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_ADMIN_CONTEXT_CACHE_TTL_S = 30.0


@app.get("/admin/context")
async def admin_context(request: Request):
    """Read-only context view for a model. Never autoloads the model."""
    model = (request.query_params.get("model") or "").strip()
    if not model:
        return JSONResponse(status_code=400, content={"error": "model is required"})

    backend_model = model
    public_name = model
    engine = engine_for_backend_model(model)
    try:
        resolved = await resolve_router_model(model, reload=False)
        backend_model = resolved.get("backend_model") or model
        public_name = resolved.get("model_name") or model
        engine = resolved.get("engine") or engine_for_backend_model(backend_model)
    except Exception:
        # Best-effort resolution; fall back to the provided id. A profile still
        # identifies a Prism model when resolution failed because Prism is down.
        public_name = public_model_name(model)
        engine = engine_for_backend_model(backend_model)

    cache_key = (engine, backend_model)
    now = time.monotonic()
    cached = _admin_context_cache.get(cache_key)
    if cached and (now - cached[0]) < _ADMIN_CONTEXT_CACHE_TTL_S:
        return JSONResponse(cached[1])

    state = await router_model_state(backend_model)
    loaded = state == "loaded"
    payload: dict[str, Any] = {
        "model": public_name,
        "backend_model": backend_model,
        "engine": engine,
        "loaded": loaded,
        "n_ctx": None,
        "n_ctx_per_slot": None,
        "slots": None,
    }
    if not loaded:
        _admin_context_cache[cache_key] = (now, payload)
        return JSONResponse(payload)

    props: dict[str, Any] = {}
    try:
        if client_httpx is not None:
            resp = await client_httpx.get(
                f"{engine_url_for_engine(engine)}/props",
                params=ask_without_loading(backend_model),
                timeout=httpx.Timeout(3.0),
            )
            if resp.status_code == 200:
                props = resp.json() or {}
    except Exception as exc:
        logger.debug(f"/admin/context props fetch failed for {backend_model}: {exc}")

    n_ctx = props.get("n_ctx")
    if n_ctx is None:
        dgs = props.get("default_generation_settings") or {}
        n_ctx = dgs.get("n_ctx")
    slots = props.get("total_slots")
    if slots is None:
        slots = props.get("n_slots")
    if slots is None:
        slots = props.get("slots")
    try:
        n_ctx_val = int(n_ctx) if n_ctx is not None else None
    except Exception:
        n_ctx_val = None
    try:
        slots_val = int(slots) if slots is not None else None
    except Exception:
        slots_val = None

    payload["n_ctx"] = n_ctx_val
    payload["slots"] = slots_val

    kv_unified = props.get("kv_unified")
    if kv_unified is None:
        kv_unified = props.get("cache_unified")
    if kv_unified is None:
        kv_unified = props.get("unified_kv")
    if kv_unified is None:
        # Some llama-server builds expose it under default_generation_settings or as a flag string.
        dgs = props.get("default_generation_settings") or {}
        kv_unified = dgs.get("kv_unified")

    if n_ctx_val is not None and slots_val and slots_val > 0:
        if kv_unified is True or str(kv_unified).lower() in ("1", "true", "yes", "on"):
            payload["n_ctx_per_slot"] = n_ctx_val
        elif kv_unified is False or str(kv_unified).lower() in ("0", "false", "no", "off"):
            payload["n_ctx_per_slot"] = max(1, n_ctx_val // slots_val)
        else:
            payload["n_ctx_per_slot"] = n_ctx_val
            payload["note"] = "kv_unified unknown; n_ctx_per_slot reported as n_ctx (no guess)"
    elif n_ctx_val is not None:
        payload["n_ctx_per_slot"] = n_ctx_val
        payload["note"] = "slot count unknown; n_ctx_per_slot reported as n_ctx (no guess)"

    _admin_context_cache[cache_key] = (time.monotonic(), payload)
    return JSONResponse(payload)


@app.get("/admin/runtime")
async def admin_runtime():
    """Runtime state: loaded models, active requests, keep-alive timers, queue depth."""
    # Keep backend-keyed snapshots for internal lookups and public-keyed views for the UI.
    async with active_requests_lock:
        active_by_backend = dict(active_requests)
        queued_by_backend = dict(queued_requests)
        active = {public_model_name(k): v for k, v in active_by_backend.items()}
        queued = {public_model_name(k): v for k, v in queued_by_backend.items()}

    # Model expiry timers
    expiry_info = {}
    for name, expires in model_expires_at.items():
        expiry_info[name] = {
            "expires_at": expires,
            "has_unload_task": name in model_unload_tasks,
        }

    # Fetch live props per engine (n_ctx, n_gpu_layers, flash_attn etc.).
    # Optional engines are best-effort: a down Prism or vision server never
    # hides main-engine models.
    live_props_by_engine: dict[str, dict] = {}

    async def _admin_props_for_engine(engine: str) -> dict:
        if engine in live_props_by_engine:
            return live_props_by_engine[engine]
        props: dict = {}
        try:
            resp = await client_httpx.get(
                f"{engine_url_for_engine(engine)}/props", timeout=httpx.Timeout(3.0)
            )
            if resp.status_code == 200:
                props = resp.json() or {}
        except Exception:
            pass
        live_props_by_engine[engine] = props
        return props

    for engine in VALID_ENGINES:
        await _admin_props_for_engine(engine)

    router_entries: list[tuple[str, dict]] = []
    for engine in VALID_ENGINES:
        try:
            # Telemetry polls this route every 5 s: a stopped optional engine
            # must not make it wait. Main keeps its original call.
            entries = await (
                fetch_router_models(reload=False)
                if engine == ENGINE_MAIN
                else _fetch_router_models_best_effort(engine)
            )
            router_entries.extend((engine, entry) for entry in entries)
        except Exception:
            pass

    # Loaded models - enriched with running_settings from .profile.json + live props
    loaded = []
    try:
        for manifest_base, path, manifest in iter_local_manifests():
            model_name = manifest_model_name(manifest_base, path)
            if not model_name:
                continue
            candidates = router_model_candidates(model_name, manifest)
            matched_entry = None
            matched_engine = ENGINE_MAIN
            for engine, entry in router_entries:
                if router_entry_status(entry) == "loaded" and router_entry_matches(entry, candidates):
                    matched_entry = entry
                    matched_engine = engine
                    break
            if not matched_entry:
                continue

            info = manifest_stats(path, manifest)
            public_name = public_model_name(model_name)
            backend_model = matched_entry.get("id", "")
            live_props = live_props_by_engine.get(matched_engine, {})

            # Load running settings: models.ini is canonical, .profile.json fills gaps
            running_settings = {}
            try:
                import configparser

                ini_path = os.path.join(router_dir_for_engine(matched_engine), "models.ini")
                if os.path.exists(ini_path):
                    cfg = configparser.ConfigParser(delimiters=("=",))
                    cfg.read(ini_path)
                    resolved_section = _resolve_ini_section_name(cfg, backend_model, engine=matched_engine)
                    if cfg.has_section(resolved_section):
                        running_settings = dict(cfg[resolved_section])
                    else:
                        for section_key in [backend_model, public_name]:
                            if cfg.has_section(section_key):
                                running_settings = dict(cfg[section_key])
                                resolved_section = section_key
                                break

                # .profile.json only supplies fields not already set by models.ini
                profile_path = os.path.join(
                    router_dir_for_engine(matched_engine), f"{resolved_section}.profile.json"
                )
                if os.path.exists(profile_path):
                    with open(profile_path) as f:
                        profile_settings = json.load(f)
                        for k, v in profile_settings.items():
                            running_settings.setdefault(k, v)
            except Exception:
                pass

            # Overlay live engine values (authoritative for current run)
            if live_props.get("n_ctx"):
                running_settings["ctx-size"] = str(live_props["n_ctx"])
            if live_props.get("n_gpu_layers") is not None:
                running_settings["n-gpu-layers"] = str(live_props["n_gpu_layers"])
            if live_props.get("flash_attn") is not None:
                running_settings["flash-attn"] = "on" if live_props["flash_attn"] else "off"

            loaded.append(
                {
                    "name": public_name,
                    "backend_model": backend_model,
                    "engine": matched_engine,
                    "size": info["size"],
                    "digest": info["digest"],
                    "details": info["details"],
                    "context_length": info["context_length"],
                    "expires_at": model_expires_at.get(public_name, "0001-01-01T00:00:00Z"),
                    "active_requests": active_by_backend.get(backend_model, 0),
                    "queued_requests": queued_by_backend.get(backend_model, 0),
                    "running_settings": running_settings,
                    "peak_active_requests": peak_active_requests.get(backend_model, 0),
                    "total_requests_processed": total_requests_processed.get(backend_model, 0),
                }
            )

        # Fallback: include any loaded router models that do not have an Ollama manifest
        seen_backends = {m["backend_model"] for m in loaded}
        for engine, entry in router_entries:
            if router_entry_status(entry) == "loaded":
                eid = entry.get("id", "")
                if eid and eid not in seen_backends:
                    pub_name = public_model_name(eid).replace("--", ":")
                    live_props = live_props_by_engine.get(engine, {})
                    running_settings = {}
                    try:
                        import configparser

                        ini_path = os.path.join(router_dir_for_engine(engine), "models.ini")
                        if os.path.exists(ini_path):
                            cfg = configparser.ConfigParser(delimiters=("=",))
                            cfg.read(ini_path)
                            res_sec = _resolve_ini_section_name(cfg, eid, engine=engine)
                            if cfg.has_section(res_sec):
                                running_settings = dict(cfg[res_sec])
                    except Exception:
                        pass

                    if live_props.get("n_ctx"):
                        running_settings["ctx-size"] = str(live_props["n_ctx"])
                    if live_props.get("n_gpu_layers") is not None:
                        running_settings["n-gpu-layers"] = str(live_props["n_gpu_layers"])
                    if live_props.get("flash_attn") is not None:
                        running_settings["flash-attn"] = "on" if live_props["flash_attn"] else "off"

                    loaded.append(
                        {
                            "name": pub_name,
                            "backend_model": eid,
                            "engine": engine,
                            "size": entry.get("meta", {}).get("size", 0),
                            "digest": "",
                            "details": {"format": "gguf", "family": pub_name.split(":")[0]},
                            "context_length": live_props.get("n_ctx", 8192),
                            "expires_at": model_expires_at.get(pub_name, "0001-01-01T00:00:00Z"),
                            "active_requests": active_by_backend.get(eid, 0),
                            "queued_requests": queued_by_backend.get(eid, 0),
                            "running_settings": running_settings,
                            "peak_active_requests": peak_active_requests.get(eid, 0),
                            "total_requests_processed": total_requests_processed.get(eid, 0),
                        }
                    )
    except Exception:
        pass

    # Loading models
    loading = []
    current_time = time.time()
    for name, entry in list(model_loading.items()):
        if current_time - entry["start_time"] <= MODEL_LOADING_TIMEOUT:
            loading.append({"name": name, "elapsed_seconds": int(current_time - entry["start_time"])})

    waiters_summary = {}
    for bm, heap in list(_slot_waiters.items()):
        live = [item for item in heap if not item[2]]
        if live:
            waiters_summary[public_model_name(bm)] = {
                "total": len(live),
                "critical": sum(1 for item in live if (-item[0]) >= PRIORITY_CRITICAL),
                "high": sum(1 for item in live if PRIORITY_HIGH <= (-item[0]) < PRIORITY_CRITICAL),
                "normal": sum(1 for item in live if PRIORITY_NORMAL <= (-item[0]) < PRIORITY_HIGH),
                "low": sum(1 for item in live if PRIORITY_LOW <= (-item[0]) < PRIORITY_NORMAL),
                "keeper": sum(1 for item in live if (-item[0]) < PRIORITY_LOW),
            }

    return {
        "home_model": HOME_MODEL,
        "cards_busy_with": cards_busy_with(),
        "wangp": wangp_runtime_state(),
        "loaded_models": loaded,
        "loading_models": loading,
        "active_requests": active,
        "queued_requests": queued,
        "queue_depth": _total_queued_count(),
        "max_queue_depth": MAX_QUEUE_DEPTH,
        "slot_capacity": {public_model_name(k): v for k, v in _slot_capacity_cache.items()},
        "slot_waiters": waiters_summary,
        "model_expiry_timers": expiry_info,
        "max_loaded_models": MAX_LOADED_MODELS,
        "default_keep_alive": DEFAULT_KEEP_ALIVE,
        "router_management_supported": router_management_supported,
        "benchmark": get_benchmark_state(),
    }


@app.post("/admin/benchmark/active")
async def admin_set_benchmark_active(request: Request):
    """Mark whether a benchmark run owns the card (protects it from slot contention)."""
    try:
        data = await request.json()
    except Exception:
        data = {}
    active = bool(data.get("active"))
    model = str(data.get("model") or "")
    if active and model and not _is_online_model(model):
        # Exclusive mode turns everybody else away. A name that no engine knows cannot be measured.
        try:
            await resolve_router_model(model, reload=False)
        except HTTPException as exc:
            if exc.status_code == 404:
                logger.warning(f"[benchmark] exclusive mode refused: no model {model!r}")
                raise
    state = set_benchmark_state(
        active,
        model=data.get("model"),
        run_id=data.get("run_id"),
        eta_s=data.get("eta_s"),
    )
    logger.info(
        f"[benchmark] exclusive mode active={active} model={state.get('model')} run_id={state.get('run_id')}"
    )
    return {"status": "ok", "benchmark": state}


@app.get("/admin/benchmark/active")
async def admin_get_benchmark_active():
    return {"benchmark": get_benchmark_state()}


@app.exception_handler(BenchmarkBusyError)
async def _handle_benchmark_busy(request: Request, exc: BenchmarkBusyError) -> JSONResponse:
    state = get_benchmark_state()
    msg = "My brain is busy running a benchmark right now. Please try again in a moment."
    benchmark = {"model": state.get("model"), "eta_s": state.get("eta_s")}
    if request.url.path.startswith("/v1"):
        content: dict[str, Any] = {
            "error": {
                "message": msg,
                "type": "benchmark_busy",
                "param": "model",
                "code": "benchmark_busy",
                "benchmark": benchmark,
            }
        }
    else:
        content = {"error": msg, "status": "benchmark_busy", "benchmark": benchmark}
    return JSONResponse(
        status_code=503,
        content=content,
        headers={"Retry-After": str(PROXY_BENCHMARK_BUSY_RETRY_AFTER_S)},
    )


async def get_active_child_port() -> int | None:
    try:
        resp = await client_httpx.get(f"{LLAMA_SERVER_URL}/models")
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            for model in data:
                args = model.get("status", {}).get("args", [])
                if args:
                    try:
                        port_idx = args.index("--port")
                        return int(args[port_idx + 1])
                    except (ValueError, IndexError):
                        continue
    except Exception as e:
        logger.warning(f"Failed to find active child port: {e}")
    return None


@app.get("/admin/slots")
async def admin_slots(fail_on_no_slot: int = 0):
    """Slot status from every engine, with enhanced Alpaca metadata."""

    def _normalize(raw, engine: str) -> list:
        # llama-server /slots may return a dict (e.g. {"error": {...}}), a list
        # of slot objects, or bare slot-id strings. Normalize all three.
        if isinstance(raw, dict):
            if "error" in raw:
                raise ValueError(f"llama-server slot query failed: {raw['error']}")
            raw = raw.get("data") or raw.get("slots") or []
        if not isinstance(raw, list):
            return []
        normalized = []
        for s in raw:
            if isinstance(s, dict):
                n_past = s.get("n_past", 0) or 0
                n_ctx = s.get("n_ctx", 0) or 1
                s["alpaca"] = {
                    "engine": engine,
                    "is_busy": s.get("is_processing", False),
                    "has_prompt_cache": bool(s.get("prompt", [])),
                    # n_past / n_ctx gives the true context fill percentage
                    "context_used_pct": round((n_past / n_ctx) * 100, 1),
                }
                normalized.append(s)
            elif isinstance(s, str):
                # Bare slot-id string: wrap minimally and treat as unavailable.
                normalized.append({"id": s, "alpaca": {"engine": engine, "is_busy": True, "has_prompt_cache": False}})
        return normalized

    # Determine which backend model is loaded so we can pass the required
    # ?model= query param to /slots (omitting it returns 400). Main is queried
    # first with its original call shape; optional engines are best-effort and
    # bounded so a stopped engine cannot hold up the main dashboard.
    loaded_by_engine: dict[str, list[str]] = {engine: [] for engine in VALID_ENGINES}
    first_error: str | None = None
    main_offline: str | None = None
    try:
        models_resp = await client_httpx.get(f"{LLAMA_SERVER_URL}/models", timeout=httpx.Timeout(3.0))
        if models_resp.status_code == 200:
            loaded_by_engine[ENGINE_MAIN] = [
                m.get("id")
                for m in models_resp.json().get("data", [])
                if m.get("status", {}).get("value") == "loaded" and m.get("id")
            ]
    except (httpx.ConnectError, httpx.TimeoutException, httpx.RequestError) as e:
        # Preserve the pre-Prism contract: a main outage is "offline", not "error".
        main_offline = f"llama-server is offline: {e}"
        logger.warning(f"admin_slots: could not determine loaded main model: {e}")
    except Exception as e:
        logger.warning(f"admin_slots: could not determine loaded main model: {e}")

    for engine in VALID_ENGINES:
        if engine == ENGINE_MAIN:
            continue
        try:
            url = engine_url_for_engine(engine)
            resp = await asyncio.wait_for(
                client_httpx.get(f"{url}/models", timeout=httpx.Timeout(2.0)), timeout=3.0
            )
            if resp.status_code == 200:
                loaded_by_engine[engine] = [
                    m.get("id")
                    for m in resp.json().get("data", [])
                    if m.get("status", {}).get("value") == "loaded" and m.get("id")
                ]
        except Exception:
            pass

    # An offline main server is reported as offline even when no model list was
    # obtainable (the pre-Prism contract); do not let "no models seen" mask it.
    if main_offline:
        return {"slots": [], "total": 0, "status": "offline", "message": main_offline}
    if not any(loaded_by_engine.values()):
        return {
            "slots": [],
            "total": 0,
            "status": "no_model_loaded",
            "message": "No model loaded in llama-server",
        }

    slots: list[dict] = []
    for engine in VALID_ENGINES:
        if engine_protocol(engine) != "llamacpp" or not engine_is_configured(engine):
            continue
        for backend_model in loaded_by_engine[engine]:
            url = engine_url_for_engine(engine)
            try:
                # Query /slots directly via httpx - never docker exec curl here.
                # docker exec curl is slow, omits ?model=, and blocked inference.
                if engine == ENGINE_MAIN:
                    resp = await client_httpx.get(
                        f"{url}/slots",
                        params=ask_without_loading(backend_model),
                        timeout=httpx.Timeout(5.0),
                    )
                else:
                    resp = await asyncio.wait_for(
                        client_httpx.get(
                            f"{url}/slots",
                            params=ask_without_loading(backend_model),
                            timeout=httpx.Timeout(3.0),
                        ),
                        timeout=4.0,
                    )
                if resp.status_code != 200:
                    first_error = first_error or f"llama-server /slots returned HTTP {resp.status_code}"
                    continue
                slots.extend(_normalize(resp.json(), engine))
            except (httpx.ConnectError, httpx.TimeoutException, httpx.RequestError) as e:
                if engine == ENGINE_MAIN:
                    main_offline = main_offline or f"llama-server is offline: {e}"
                first_error = first_error or f"{engine} llama-server is offline: {e}"
            except Exception as e:
                first_error = first_error or str(e)

    if main_offline:
        return {"slots": [], "total": 0, "status": "offline", "message": main_offline}
    if not slots and first_error:
        return {"slots": [], "total": 0, "status": "error", "message": first_error}
    return {"slots": slots, "total": len(slots)}


@app.get("/admin/lora")
async def admin_lora():
    """LoRA adapter status and scale control."""
    try:
        resp = await client_httpx.get(f"{LLAMA_SERVER_URL}/lora-adapters", timeout=httpx.Timeout(5.0))
        resp.raise_for_status()
        adapters = resp.json()
        return {"adapters": adapters, "total": len(adapters)}
    except Exception as e:
        return {
            "adapters": [],
            "error": str(e),
            "note": "LoRA adapters not configured or endpoint unavailable",
        }


@app.post("/admin/lora")
async def admin_lora_update(request: Request):
    """Update LoRA adapter scales. Body: [{\"id\": 0, \"scale\": 0.5}, ...]"""
    body = await request.json()
    if not isinstance(body, list):
        raise HTTPException(status_code=400, detail="Body must be a list of {id, scale} objects")
    try:
        resp = await client_httpx.post(f"{LLAMA_SERVER_URL}/lora-adapters", json=body, timeout=httpx.Timeout(5.0))
        resp.raise_for_status()
        return {"status": "updated", "adapters": body}
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to update LoRA adapters: {e}") from e


@app.get("/admin/config")
async def admin_config():
    """Current runtime configuration."""
    return {
        "llama_server_url": LLAMA_SERVER_URL,
        "ollama_base": OLLAMA_BASE,
        "model_namespace": MODEL_NAMESPACE,
        "api_version": API_VERSION,
        "default_keep_alive": DEFAULT_KEEP_ALIVE,
        "max_loaded_models": MAX_LOADED_MODELS,
        "router_models_dir": ROUTER_MODELS_DIR,
        "engine_startup_timeout": ENGINE_STARTUP_TIMEOUT_SECONDS,
        "llama_server_connect_timeout": LLAMA_SERVER_CONNECT_TIMEOUT_SECONDS,
        "llama_server_read_timeout": LLAMA_SERVER_READ_TIMEOUT_SECONDS,
        "router_management_supported": router_management_supported,
        "grammar_registry_dir": GRAMMAR_REGISTRY_DIR,
        "schema_registry_dir": SCHEMA_REGISTRY_DIR,
    }


@app.get("/admin/security/status")
async def get_security_status():
    """Returns whether proxy token authentication is enabled and the masked key."""
    key = get_alpaca_api_key()
    return {
        "auth_required": bool(key),
        "masked_key": f"{key[:6]}••••{key[-4:]}" if len(key) > 10 else ("••••••••" if key else ""),
    }


@app.post("/admin/security/key")
async def set_security_key(request: Request):
    """Dynamically set or clear the Alpaca proxy API key."""
    data = await request.json()
    new_key = data.get("api_key", "").strip()
    os.environ["ALPACA_API_KEY"] = new_key

    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path("/app/.env"),
    ]
    for p in candidates:
        if p.exists():
            try:
                lines = []
                found = False
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        if line.strip().startswith("ALPACA_API_KEY="):
                            lines.append(f"ALPACA_API_KEY={new_key}\n")
                            found = True
                        else:
                            lines.append(line)
                if not found:
                    lines.append(f"ALPACA_API_KEY={new_key}\n")
                with open(p, "w", encoding="utf-8") as f:
                    f.writelines(lines)
            except Exception:
                pass

    return {"success": True, "auth_required": bool(new_key)}


@app.post("/admin/models/pull")
async def admin_model_pull(request: Request):
    """Trigger model pull via alpaca-puller. Body: {\"model\": \"name:tag\", \"source\": \"ollama|huggingface\"}"""
    body = await request.json()
    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="model is required")

    # Check if model already exists locally
    if manifest_path_for_model(model):
        return {"status": "already_exists", "model": model}

    # For now, return instructions. In production, this would trigger the puller
    return {
        "status": "pull_requested",
        "model": model,
        "note": "Run alpaca-puller.py to download: python alpaca-puller.py pull {model}",
        "source": body.get("source", "ollama"),
    }


SETTINGS_SCAN_LOCK_STALE_S = 3600


def settings_scan_active() -> bool:
    """True while settings_scan.py holds .settings-scan.lock in the router dir
    (it refreshes the lock on every models.ini write; older = a crashed scan)."""
    try:
        age = time.time() - os.path.getmtime(os.path.join(ROUTER_MODELS_DIR, ".settings-scan.lock"))
    except OSError:
        return False
    return age < SETTINGS_SCAN_LOCK_STALE_S


@app.post("/admin/models/delete")
async def admin_model_delete(request: Request):
    """Delete a model and clean up blobs. Body: {\"model\": \"name:tag\"}"""
    try:
        body = await request.json()
        model = body.get("model")
        if not model:
            raise HTTPException(status_code=400, detail="model is required")
        if settings_scan_active():
            # The scan rewrites models.ini from memory: a section removed now
            # would be written back by its next probe.
            raise HTTPException(
                status_code=409,
                detail="a settings scan is running and owns models.ini; delete the model when it finishes",
            )

        manifest_path = manifest_path_for_model(model)

        # Try to resolve alias using configparser models.ini section helper
        alias = None
        try:
            ini_path = os.path.join(ROUTER_MODELS_DIR, "models.ini")
            if os.path.exists(ini_path):
                import configparser

                config = configparser.ConfigParser()
                config.read(ini_path)
                if config.has_section(model):
                    alias = model
                else:
                    normalized = with_default_tag(model)
                    alias = _resolve_ini_section_name(config, normalized)
        except Exception:
            pass

        model = with_default_tag(model)
        if not alias:
            router_path = router_path_for_model_name(model)
            alias = os.path.splitext(os.path.basename(router_path))[0]
        else:
            router_path = os.path.join(ROUTER_MODELS_DIR, f"{alias}.gguf")

        # If neither manifest nor router GGUF file/symlink exists, then 404
        if not manifest_path and not os.path.exists(router_path) and not os.path.islink(router_path):
            raise HTTPException(status_code=404, detail=f"Model {model} not found")

        # Unload from router if loaded
        try:
            resolved = await resolve_router_model(model, reload=False)
            entry = resolved.get("entry", {})
            status = entry.get("status", {}).get("value", "")
            if status == "loaded":
                backend_model = resolved["backend_model"]
                try:
                    await post_router_model_action("unload", backend_model)
                except Exception as exc:
                    logger.info(f"Model unload failed during deletion (ignoring): {exc}")
        except Exception:
            pass
        await record_model_unloaded(model)

        deleted_blobs = []

        # Clean up manifest and blobs if manifest exists
        if manifest_path and os.path.exists(manifest_path):
            manifest = read_manifest(manifest_path)
            if manifest:
                try:
                    os.remove(manifest_path)
                except Exception as me:
                    logger.error(f"Failed to remove manifest file {manifest_path}: {me}")
                    raise HTTPException(status_code=500, detail=f"Failed to remove manifest file: {me}") from me

                # Clean up orphaned blobs
                for layer in [*manifest.get("layers", []), manifest.get("config", {})]:
                    digest = layer.get("digest")
                    if digest:
                        blob_path = blob_path_for_digest(digest)
                        if os.path.exists(blob_path):
                            # Check if any other manifest references this blob
                            referenced = False
                            for _mb, mp, m in iter_local_manifests():
                                if mp == manifest_path:
                                    continue
                                for layer in [*m.get("layers", []), m.get("config", {})]:
                                    if layer.get("digest") == digest:
                                        referenced = True
                                        break
                                if referenced:
                                    break
                            if not referenced:
                                try:
                                    os.remove(blob_path)
                                    deleted_blobs.append(normalize_digest(digest))
                                except Exception as be:
                                    logger.warning(f"Failed to remove orphaned blob {blob_path}: {be}")

        # Resolve the weights blob target BEFORE removing the symlink so we can
        # still reclaim disk space for models that have no Ollama manifest
        # (e.g. Hugging Face GGUF imports), whose blob is only reachable via
        # the router symlink.
        blob_target = None
        try:
            if os.path.islink(router_path) or os.path.exists(router_path):
                blob_target = os.path.realpath(router_path)
        except Exception:
            blob_target = None

        # Clean up router symlink or GGUF file
        try:
            if os.path.islink(router_path) or os.path.exists(router_path):
                os.remove(router_path)
        except Exception as re:
            logger.warning(f"Failed to remove router path {router_path}: {re}")

        # Delete the weights blob if nothing else references it. For manifest
        # models this is handled by the block above; here we cover manifest-less
        # (Hugging Face) imports whose blob is not tracked by any manifest.
        if (
            not (manifest_path and os.path.exists(manifest_path))
            and blob_target
            and os.path.exists(blob_target)
            and "blobs" in blob_target.replace("\\", "/")
        ):
            referenced = False
            try:
                for entry in os.scandir(ROUTER_MODELS_DIR):
                    if entry.is_symlink():
                        try:
                            if os.path.realpath(entry.path) == blob_target:
                                referenced = True
                                break
                        except Exception:
                            pass
            except Exception:
                pass
            if not referenced:
                try:
                    os.remove(blob_target)
                    deleted_blobs.append(os.path.basename(blob_target))
                except Exception as be:
                    logger.warning(f"Failed to remove blob {blob_target}: {be}")

        # Clean up EVERY profile.json variant for the deleted model so no
        # orphaned per-model overlay files remain after deletion.
        for profile_candidate in (f"{alias}.profile.json", f"{alias}.gguf.profile.json"):
            profile_path = os.path.join(ROUTER_MODELS_DIR, profile_candidate)
            if os.path.exists(profile_path):
                try:
                    os.remove(profile_path)
                except Exception as pe:
                    logger.warning(f"Failed to clean up profile json {profile_path}: {pe}")

        try:
            ini_path = os.path.join(ROUTER_MODELS_DIR, "models.ini")
            if os.path.exists(ini_path):
                import configparser

                config = configparser.ConfigParser()
                config.read(ini_path)
                if config.has_section(alias):
                    config.remove_section(alias)
                    with open(ini_path, "w") as f:
                        config.write(f)
                    with suppress(Exception):
                        os.chmod(ini_path, 0o666)
                    logger.info(f"Removed section [{alias}] from models.ini for deleted model")
        except Exception as ie:
            logger.warning(f"Failed to clean up models.ini section for deleted model {alias}: {ie}")

        # Reload the llama-server router model registry so the deleted model's
        # stale preset disappears from the Select Model List immediately instead
        # of lingering until the next container restart. llama-server rescans
        # models.ini on /models?reload=1 (which now no longer contains the
        # deleted model), so its in-memory registry drops the entry.
        try:
            await fetch_router_models(reload=True)
            logger.info(f"Reloaded router model registry after deleting {model}")
        except Exception as re:
            logger.warning(f"Router model registry reload after delete failed: {re}")

        return {
            "status": "deleted",
            "model": model,
            "manifest": manifest_path,
            "deleted_blobs": deleted_blobs,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unhandled error during model delete: {e}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error during deletion: {e}") from e


@app.post("/admin/models/switch")
async def admin_model_switch(request: Request):
    """Switch to a different model. Body: {\"model\": \"name:tag\"}. Loads the model (unloads current if needed)."""
    body = await request.json()
    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="model is required")

    # Online provider models (openrouter:*, huggingface:*, etc.) cannot be loaded
    # into the local GPU backend.  Return a clear 400 so the UI can surface a
    # helpful message rather than spinning indefinitely.
    if _is_online_model(model):
        raise HTTPException(
            status_code=400,
            detail=(f"'{model}' is an online provider model and cannot be loaded by the local inference server."),
        )

    model = with_default_tag(model)

    # Image / Stable Diffusion models are loaded into the sd-server backend, not
    # llama.cpp. Route them through the SD load path so the Model Switcher can load
    # them directly (they have no Ollama manifest to satisfy the LLM checks below).
    if find_local_model_file(model):
        try:
            async with sd_execution_lock:
                await ensure_sd_model_loaded(model)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to load SD model {model}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to load SD model: {e!s}") from e
        return {"status": "loaded", "model": public_model_name(model), "backend": "sd-server"}

    # Check if model exists
    manifest_path = manifest_path_for_model(model)
    if not manifest_path or not os.path.exists(manifest_path):
        raise HTTPException(status_code=404, detail=f"Model {model} not found on disk")

    # Check if already loading
    public = public_model_name(model)
    if is_model_loading(model):
        return {"status": "already_loading", "model": public}

    # Check if already loaded
    try:
        router_models = await fetch_router_models(reload=False)
        candidates = [model, with_default_tag(model)]
        for entry in router_models:
            if router_entry_matches(entry, candidates):
                current_status = router_entry_status(entry)
                if is_resident_status(current_status):
                    return {
                        "status": "already_loaded",
                        "model": public,
                        "backend_model": entry.get("id"),
                    }
    except Exception:
        pass

    # Mark as loading
    mark_model_loading(model)

    try:
        # Load the model using the full ensure_model flow (resolve + load)
        resolved = await ensure_model(model)

        return {"status": "loaded", "model": public, "backend_model": resolved.get("backend_model")}
    except Exception as e:
        mark_model_loaded(model)  # Clear loading state even on failure
        logger.error(f"Failed to switch to model {model}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e!s}") from e


@app.post("/admin/models/unload")
async def admin_model_unload(request: Request):
    """Unload a model. Body: {\"model\": \"name:tag\"}."""
    body = await request.json()
    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="model is required")

    requested_model = model
    model = with_default_tag(model)

    # Find the backend_model for this model. Search every engine so models
    # owned by the vision (or Prism) engine are found too.
    try:
        router_models: list = []
        for eng in VALID_ENGINES:
            try:
                if eng == ENGINE_MAIN:
                    router_models.extend(await fetch_router_models(reload=False))
                else:
                    router_models.extend(await _fetch_router_models_best_effort(eng))
            except Exception:
                pass
        candidates = model_name_lookup_variants(requested_model)
        for entry in router_models:
            if router_entry_matches(entry, candidates):
                current_status = router_entry_status(entry)
                if is_resident_status(current_status):
                    backend_model = entry.get("id")

                    # Check active and queued requests before unloading
                    async with active_requests_lock:
                        active_count = active_requests.get(backend_model, 0)
                        queued_count = queued_requests.get(backend_model, 0)
                        if active_count > 0 or queued_count > 0:
                            raise HTTPException(
                                status_code=409,
                                detail=(
                                    f"Cannot unload model {model} because it currently has "
                                    f"{active_count} active and {queued_count} queued request(s)."
                                ),
                            )

                    await post_router_model_action("unload", backend_model)
                    public = public_model_name(model)
                    model_expires_at.pop(public_model_name(model), None)
                    forget_vision_variant(backend_model)
                    await record_model_unloaded(model)
                    # Counters describe one loaded lifetime; a reload starts clean.
                    peak_active_requests.pop(backend_model, None)
                    total_requests_processed.pop(backend_model, None)
                    return {"status": "unloaded", "model": public, "backend_model": backend_model}

        # Model not found or not loaded
        return {"status": "not_loaded", "model": model}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to unload model {model}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to unload model: {e!s}") from e


@app.get("/admin/errors")
async def get_model_errors(
    model: str | None = None,
    error_type: str | None = None,
    limit: int = 100,
):
    """Return recent model errors from the in-memory buffer.

    Query params:
      model      - filter to a specific model alias (substring match)
      error_type - filter by canonical error type (e.g. context_overflow, oom)
      limit      - max records to return (default 100, max 500)
    """
    with _model_errors_lock:
        records = list(_model_errors_buffer)

    # Apply filters
    if model:
        records = [r for r in records if model.lower() in (r.get("model") or "").lower()]
    if error_type:
        records = [r for r in records if r.get("error_type") == error_type]

    # Most recent first, capped
    records = records[-min(limit, 500) :][::-1]

    # Build per-type summary counts
    counts: dict = {}
    for r in records:
        t = r.get("error_type", "unknown")
        counts[t] = counts.get(t, 0) + 1

    return JSONResponse(
        {
            "total": len(records),
            "error_type_counts": counts,
            "errors": records,
        }
    )


@app.post("/admin/errors/clear")
async def clear_model_errors():
    """Clear the in-memory error buffer (does not truncate the JSONL file)."""
    with _model_errors_lock:
        _model_errors_buffer.clear()
    return JSONResponse({"status": "cleared"})


@app.post("/admin/vram/clear")
async def admin_vram_clear():
    """Force clear all VRAM by unloading all active models and restarting llama-server."""
    # Wait until there are no active or queued LLM requests
    async with active_requests_lock:
        while any(count > 0 for count in active_requests.values()) or any(
            count > 0 for count in queued_requests.values()
        ):
            logger.info("Active or queued LLM requests in progress, waiting before VRAM clear...")
            await active_requests_lock.wait()

    # Wait until there are no active Stable Diffusion requests
    async with active_sd_requests_lock:
        while active_sd_requests > 0:
            logger.info("Active Stable Diffusion requests in progress, waiting before VRAM clear...")
            await active_sd_requests_lock.wait()

    # Also unload SD model if active
    await unload_sd_model()

    unloaded_count = 0
    gpu_engines_with_models: set[str] = set()
    try:
        # 1. Unload resident models from GPU engines. Main keeps its original
        #    call shape/errors; a stopped optional engine contributes no models
        #    and never blocks clearing VRAM for main. CPU-only engines (vision)
        #    hold no VRAM and are deliberately left alone.
        for engine in gpu_engines():
            if engine == ENGINE_MAIN:
                router_models = await fetch_router_models(reload=True)
            else:
                router_models = await _fetch_router_models_best_effort(engine, reload=True, timeout=5.0)
            for entry in router_models:
                current_status = router_entry_status(entry)
                if not is_resident_status(current_status):
                    continue
                backend_model = entry.get("id")
                gpu_engines_with_models.add(engine)
                try:
                    if engine == ENGINE_MAIN:
                        await post_router_model_action("unload", backend_model)
                    else:
                        await post_router_model_action("unload", backend_model, engine=engine)
                    await record_model_unloaded_by_backend_id(backend_model)
                    unloaded_count += 1
                except Exception as unload_err:
                    logger.warning(f"Failed to unload {backend_model} during VRAM clear: {unload_err}")

        # 2. Force reset active requests counter to prevent stuck locks
        async with active_requests_lock:
            active_requests.clear()
            _slot_capacity_cache.clear()
            _notify_slot_waiters()
            active_requests_lock.notify_all()

        # 3. Always trigger a docker restart on llama-server to guarantee 100% VRAM release
        logger.info("Restarting llama-server container to guarantee 100% VRAM cleanup...")
        await restart_llama_server()

        # 4. Wait for it to come back online
        if not await wait_for_llama_server_or_restart(timeout=30.0):
            raise HTTPException(status_code=502, detail="llama-server failed to recover after VRAM clear restart")

        # 5. Restart optional GPU engines only when they actually held a model.
        #    A container that was already down is left alone.
        restarted_engines: list[str] = []
        for engine in gpu_engines():
            if engine == ENGINE_MAIN or engine not in gpu_engines_with_models:
                continue
            try:
                await _restart_engine(engine)
                if not await _wait_or_restart_engine(engine, timeout=30.0):
                    logger.warning(f"{engine_label(engine)} did not become healthy after VRAM clear restart")
                restarted_engines.append(engine)
            except Exception as restart_err:
                logger.warning(f"{engine_label(engine)} restart during VRAM clear failed: {restart_err}")

        message = f"Successfully cleared VRAM. Unloaded {unloaded_count} model(s) and restarted llama-server."
        if restarted_engines:
            message += " Also restarted: " + ", ".join(engine_label(e) for e in restarted_engines) + "."
        return {
            "status": "success",
            "message": message,
            "unloaded_models_count": unloaded_count,
            # Legacy key kept for existing dashboard/telemetry consumers.
            "prism_restarted": ENGINE_PRISM in restarted_engines,
            "restarted_engines": restarted_engines,
        }
    except Exception as e:
        logger.error(f"Failed to clear VRAM: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to clear VRAM: {e!s}") from e


@app.post("/admin/restart")
async def admin_restart(restart_proxy: bool = False):
    """Restart the llama-server container so it picks up new models.ini / preset settings.

    This exists because the Model Profiles editor saves straight into
    ``models.ini``, and llama-server reads that file only at process start - so
    "Save & Restart Backend" had nothing to call. Previously the dashboard
    POSTed to this path and got a 404, then fell back to a local
    ``docker restart`` subprocess, which the web image does not even have
    (Dockerfile.web installs curl only). The whole button was therefore a no-op
    that reported success and then timed out in the browser.

    The restart goes through ``restart_llama_server()`` rather than a raw
    ``docker restart`` so it inherits the shared lock, the 15s cooldown that
    stops a burst of requests from thrashing the container, and the
    stop-then-verify-then-start sequence that makes sure the old process has
    really released the GPU before a new one claims it.

    ``restart_proxy=true`` is accepted for compatibility with the dashboard's
    original request, but a process cannot restart its own container: the
    response is the docker restart id for the caller to act on, not a
    confirmation. Restarting alpaca-proxy is a container-level operation and
    belongs to whoever owns the compose project.
    """
    if restart_proxy:
        return {
            "status": "unsupported",
            "message": (
                "alpaca-proxy cannot restart its own container. Restart it from whoever owns the "
                "compose project (`docker compose restart alpaca-proxy`); this endpoint only "
                "restarts llama-server."
            ),
            "llama_server": "skipped",
        }

    try:
        restarted = await restart_llama_server()
    except Exception as e:
        logger.error(f"llama-server restart failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"llama-server restart failed: {e!s}") from e

    if not restarted:
        raise HTTPException(status_code=502, detail="llama-server container did not come back up")

    healthy = await wait_for_llama_server_or_restart(timeout=60.0)
    if not healthy:
        raise HTTPException(status_code=502, detail="llama-server did not become healthy after restart")

    return {
        "status": "success",
        "message": "llama-server restarted and healthy.",
        "llama_server": "restarted",
    }


@app.post("/admin/models/copy")
async def admin_model_copy(request: Request):
    """Copy a model to a new name/tag. Body: {\"source\": \"name:tag\", \"target\": \"newname:newtag\"}"""
    body = await request.json()
    source = body.get("source")
    target = body.get("target")
    if not source or not target:
        raise HTTPException(status_code=400, detail="source and target are required")

    source = with_default_tag(source)
    target = with_default_tag(target)

    source_manifest_path = manifest_path_for_model(source)
    if not source_manifest_path:
        raise HTTPException(status_code=404, detail=f"Source model {source} not found")

    target_manifest_path = manifest_path_for_model(target)
    if target_manifest_path:
        raise HTTPException(status_code=409, detail=f"Target model {target} already exists")

    # Create target directory and copy manifest
    target_dir = os.path.dirname(target_manifest_path)
    os.makedirs(target_dir, exist_ok=True)

    # Read source manifest and update model name references
    with open(source_manifest_path) as f:
        manifest = json.load(f)

    with open(target_manifest_path, "w") as f:
        json.dump(manifest, f)

    return {
        "status": "copied",
        "source": source,
        "target": target,
        "target_manifest": target_manifest_path,
    }


@app.get("/admin/tokenize")
async def admin_tokenize(text: str, add_special: bool = True, parse_special: bool = False):
    """Tokenize text using llama-server. Returns token IDs."""
    try:
        resp = await client_httpx.post(
            f"{LLAMA_SERVER_URL}/tokenize",
            json={"content": text, "add_special": add_special, "parse_special": parse_special},
            timeout=httpx.Timeout(5.0),
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Tokenization failed: {e}") from e


@app.get("/admin/props")
async def admin_props(model: str | None = None):
    """Get engine properties; ``model`` selects an engine via its profile."""
    engine = engine_for_model(model) if model else ENGINE_MAIN
    url = engine_url_for_engine(engine)
    try:
        resp = await client_httpx.get(f"{url}/props", timeout=httpx.Timeout(5.0))
        resp.raise_for_status()
        body = resp.json()
        if isinstance(body, dict):
            body.setdefault("alpaca", {})["engine"] = engine
        return body
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch props: {e}") from e


@app.get("/api/logs")
async def get_logs(limit: int = 100):
    """Returns the last N lines from the in-memory log buffer."""
    logs = list(LOG_BUFFER)
    return {"logs": logs[-limit:]}


MTP_INCOMPATIBLE_FILE = os.path.join(ROUTER_MODELS_DIR, ".mtp_incompatible_models.json")
MTP_INCOMPATIBLE_MODELS = set()

SAFE_SETTINGS_FILE = os.path.join(ROUTER_MODELS_DIR, ".safe_settings_models.json")
SAFE_SETTINGS_MODELS = set()
# Marked models that were loaded with safe settings since the start: their next load is a normal one.
SAFE_SETTINGS_CAP_APPLIED: set[str] = set()


def load_mtp_incompatible_models():
    global MTP_INCOMPATIBLE_MODELS
    try:
        if os.path.exists(MTP_INCOMPATIBLE_FILE):
            with open(MTP_INCOMPATIBLE_FILE) as f:
                data = json.load(f)
                if isinstance(data, list):
                    MTP_INCOMPATIBLE_MODELS = set(data)
                    logger.info(f"Loaded MTP incompatible models: {MTP_INCOMPATIBLE_MODELS}")
    except Exception as e:
        logger.warning(f"Failed to load MTP incompatible models file: {e}")


def save_mtp_incompatible_models():
    try:
        with open(MTP_INCOMPATIBLE_FILE, "w") as f:
            json.dump(list(MTP_INCOMPATIBLE_MODELS), f, indent=2)
            logger.info("Saved MTP incompatible models list.")
        try:
            from alpaca_puller import update_models_ini

            update_models_ini()
        except Exception as e:
            logger.warning(f"Failed to regenerate models.ini: {e}")
    except Exception as e:
        logger.warning(f"Failed to save MTP incompatible models file: {e}")


def load_safe_settings_models():
    global SAFE_SETTINGS_MODELS
    try:
        if os.path.exists(SAFE_SETTINGS_FILE):
            with open(SAFE_SETTINGS_FILE) as f:
                data = json.load(f)
                if isinstance(data, list):
                    SAFE_SETTINGS_MODELS = set(data)
                    logger.info(f"Loaded safe settings models: {SAFE_SETTINGS_MODELS}")
    except Exception as e:
        logger.warning(f"Failed to load safe settings models file: {e}")


def save_safe_settings_models():
    try:
        with open(SAFE_SETTINGS_FILE, "w") as f:
            json.dump(list(SAFE_SETTINGS_MODELS), f, indent=2)
            logger.info("Saved safe settings models list.")
        try:
            from alpaca_puller import update_models_ini

            update_models_ini()
        except Exception as e:
            logger.warning(f"Failed to regenerate models.ini: {e}")
    except Exception as e:
        logger.warning(f"Failed to save safe settings models file: {e}")


# Load initially on import
load_mtp_incompatible_models()
load_safe_settings_models()


async def save_loaded_models_state(loaded_models):
    try:
        os.makedirs(os.path.dirname(LOADED_MODELS_STATE_FILE), exist_ok=True)
        with open(LOADED_MODELS_STATE_FILE, "w") as f:
            json.dump(loaded_models, f)
        logger.info(f"Saved loaded models state: {loaded_models}")
    except Exception as e:
        logger.warning(f"Failed to save loaded models state: {e}")


async def load_loaded_models_state():
    try:
        if os.path.exists(LOADED_MODELS_STATE_FILE):
            with open(LOADED_MODELS_STATE_FILE) as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load loaded models state: {e}")
    return []


async def record_model_loaded(model_name):
    async with _loaded_models_state_lock:
        current_loaded = await load_loaded_models_state()
        public = public_model_name(model_name)
        if public in current_loaded:
            current_loaded.remove(public)
        current_loaded.append(public)
        await save_loaded_models_state(current_loaded)

    async with model_usage_lock:
        model_usage_log.append({"event": "loaded", "model": public, "timestamp": time.time()})
        while len(model_usage_log) > MODEL_USAGE_LOG_MAX:
            model_usage_log.pop(0)


async def record_model_unloaded(model_name):
    # Model deletion and the admin unload route record by public name rather
    # than backend id; both must forget an auto-mode GPU variant too.
    forget_vision_variant(model_name)
    async with _loaded_models_state_lock:
        current_loaded = await load_loaded_models_state()
        public = public_model_name(model_name)
        if public in current_loaded:
            current_loaded.remove(public)
            await save_loaded_models_state(current_loaded)

    async with model_usage_lock:
        model_usage_log.append({"event": "unloaded", "model": public, "timestamp": time.time()})
        while len(model_usage_log) > MODEL_USAGE_LOG_MAX:
            model_usage_log.pop(0)


async def record_model_unloaded_by_backend_id(backend_id):
    # Any recorded unload clears the dynamic auto-mode variant, including peer
    # eviction and expiry paths that do not go through unload_model(). A stale
    # "already loaded on GPU" flag could otherwise displace live GPU work.
    forget_vision_variant(backend_id)
    async with _loaded_models_state_lock:
        current_loaded = await load_loaded_models_state()
        modified = False
        for name in list(current_loaded):
            if router_model_id_for_name(name) == backend_id:
                current_loaded.remove(name)
                modified = True
        if modified:
            await save_loaded_models_state(current_loaded)


async def restore_models_on_recovery():
    # An idle-unload policy and a boot-time reload cancel each other out: the
    # auto-loaded model would sit pinned on the cards with nobody using it,
    # then unload again after its idle window. With that policy active the
    # cards stay free after startup and the first request loads on demand.
    seconds = parse_keep_alive(effective_keep_alive(None))
    if seconds is not None and seconds >= 0:
        logger.info(
            "Skipping boot reload: the idle-unload policy (%s) keeps the cards free until the first request.",
            effective_keep_alive(None),
        )
        return
    loaded_models = await load_loaded_models_state()
    if not loaded_models:
        logger.info("No persisted loaded models to restore.")
        return
    # One model only: they share the cards. The household's own comes before whichever was used last, or the
    # voice assistants wait while somebody else's model is loaded and unloaded again.
    last_model = HOME_MODEL or loaded_models[-1]
    logger.info(f"Restoring one model after recovery: {last_model} (out of {loaded_models})")
    try:
        # Never auto-load an image-generation (Stable Diffusion) model into
        # llama.cpp on startup. Those are handled exclusively by the sd-server.
        _, last_manifest = load_local_manifest(last_model, require_complete=False)
        if last_manifest and is_image_model_manifest(last_manifest):
            logger.info(
                f"Skipping auto-restore of image-generation model {last_model} (handled by sd-server, not llama.cpp)."
            )
            return
        logger.info(f"Auto-loading model on recovery: {last_model}")
        task = asyncio.create_task(ensure_model(last_model))
        task.set_name(f"restore-model-{last_model}")
        task.add_done_callback(handle_background_task_result)
    except Exception as e:
        logger.error(f"Failed to auto-load {last_model} on recovery: {e}")


# --------------------------------------------------------------------------- home model
#
# The card holds one model at a time (max_loaded_models = 1), so a vision job (Guardian's
# image check, OCR) or a benchmark swaps the household's chat model out, and the next
# question then waits out a full reload: on 2026-11-15 a spoken question waited 24 s for it.
# With PROXY_HOME_MODEL set, once the server has been quiet for PROXY_HOME_MODEL_RETURN_S
# and some OTHER model holds the card, the home model is loaded back. It never loads into an
# empty card (keep-alive expiry unloaded it on purpose) unless a picture or song emptied it,
# never while anything is in flight,
# while an image is being generated, or while settings_scan.py owns models.ini.

#: The household's chat model (a router id or public name). Read once, at start; unset = off.
HOME_MODEL = os.getenv("PROXY_HOME_MODEL", "").strip()
HOME_MODEL_RETURN_S = float(os.getenv("PROXY_HOME_MODEL_RETURN_S", "60"))
HOME_MODEL_POLL_S = 15.0
#: Containers whose requests may not load another language model in its place.
HOME_MODEL_ONLY_CLIENTS = frozenset(
    name.strip() for name in os.getenv("PROXY_HOME_MODEL_ONLY_CLIENTS", "alpaca-curator").split(",") if name.strip()
)
#: A benchmark pauses for minutes between calls (grading, sandbox runs); the home model waits
#: this long after benchmark traffic, so a run is not made to swap models back and forth.
HOME_MODEL_AFTER_BENCHMARK_S = float(os.getenv("PROXY_HOME_MODEL_AFTER_BENCHMARK_S", "1800"))
#: Requests that run a model; their end is the last time the server was busy.
INFERENCE_PATHS = frozenset({
    "/api/chat", "/api/generate", "/api/embed", "/api/embeddings",
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
})
_last_inference_at = time.time()
_last_inference_was_benchmark = False
#: A picture or song took the cards since the home model was last there.
_home_model_gave_way = False


def note_inference_activity(now: float | None = None, source: str | None = None) -> None:
    global _last_inference_at, _last_inference_was_benchmark
    _last_inference_at = time.time() if now is None else now
    if source is not None:
        _last_inference_was_benchmark = "benchmark" in source


async def _router_resident_ids(engine: str = ENGINE_MAIN) -> list[str]:
    """Ids the router has loaded or is loading (reads /models, which loads nothing).

    Callers deciding whether the GPU home model was displaced must pass a GPU
    engine: a CPU-only engine (vision) can load beside the home model and must
    never look like an eviction.
    """
    if client_httpx is None:
        return []
    resp = await client_httpx.get(router_models_url_for_engine(engine), timeout=httpx.Timeout(3.0))
    if resp.status_code != 200:
        return []
    ids = [m.get("id", "") for m in resp.json().get("data", [])
           if router_entry_status(m) in ("loaded", "loading")]
    if engine_uses_gpu(engine):
        return ids
    return [mid for mid in ids if engine_uses_gpu(engine_for_backend_model(mid))]


async def home_model_return_once(now: float | None = None) -> str:
    """One check; returns what it decided (for the log and the tests)."""
    global _home_model_gave_way
    if not HOME_MODEL:
        return "off"
    now = time.time() if now is None else now
    if any(v > 0 for v in active_requests.values()) or _total_queued_count() > 0 or any(
        any(not item[2] for item in heap) for heap in _slot_waiters.values()
    ):
        return "busy"
    quiet = HOME_MODEL_AFTER_BENCHMARK_S if _last_inference_was_benchmark else HOME_MODEL_RETURN_S
    if now - _last_inference_at < quiet:
        return "recent"
    if sd_execution_lock.locked():
        return "image"
    if settings_scan_active():
        return "scan"
    home = (await resolve_router_model(HOME_MODEL, reload=False))["backend_model"]
    # Only the main (GPU) router can displace the household's GPU model. A
    # vision request on the CPU-only engine coexists and is not an eviction.
    resident = await _router_resident_ids()
    if home in resident:
        _home_model_gave_way = False
        return "home"
    if not resident and not _home_model_gave_way:
        return "empty"
    taken_by = ", ".join(resident) or "a picture or song"
    logger.info(f"[home-model] {taken_by} displaced {home}; the server is quiet, loading it back")
    loaded = await ensure_model(HOME_MODEL)
    _home_model_gave_way = False
    # The home model may have evicted an auto-mode vision GPU variant. Its
    # own unload path clears the marker; do this after the load so a variant
    # still resident here is not mistaken for a live GPU peer during it.
    loaded_backend = loaded.get("backend_model") if isinstance(loaded, dict) else None
    for backend_id in list(_vision_gpu_residents):
        if backend_id != loaded_backend:
            forget_vision_variant(backend_id)
    note_inference_activity()
    return "returned"


async def home_model_return_loop() -> None:
    while True:
        await asyncio.sleep(HOME_MODEL_POLL_S)
        try:
            await home_model_return_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a failed check must not end the loop
            logger.warning(f"[home-model] check failed: {exc}")


# ---------------------------------------------------------------- prompt keeper
# Hybrid models (kat-coder, qwen3.5/3.6: recurrent layers with full attention every
# few layers) cannot reuse an arbitrary cached prefix: llama-server can only roll a
# slot back to a saved context checkpoint at or before the point where the new prompt
# differs, and it leaves one checkpoint near the end of each prompt. A new voice
# question shares its long fixed system prompt (persona + tool guide, ~3,800 tokens)
# with the last one but not the time, the retrieved context or the question, so that
# checkpoint lies past the shared part and the whole prompt was read again: 27 s per
# spoken question on 2026-11-17 (4,700 tokens at 180 tok/s).
#
# The keeper replays a recently seen long system prompt with a one-character
# question once the server is quiet. Its checkpoint lands just before the end of the
# system prompt, so the next question rolls back to it and reads only its own part
# (measured: 27 s -> about 7 s). The replay is the caller's own request (same path,
# model, options, thinking and request source), so it renders the same tokens. It is
# skipped while anything runs, never loads a model, and saves no conversation file.
# llama-server needs ``checkpoint-min-step`` well under the prompt's length (512 in
# models.ini) or the replay's checkpoint is not created next to an older one.

#: Off with PROXY_PROMPT_KEEPER=0. Read once, at start.
PROMPT_KEEPER = os.getenv("PROXY_PROMPT_KEEPER", "1").strip() != "0"
#: Only system prompts this long are worth a slot checkpoint. One is kept per model.
PROMPT_KEEPER_MIN_CHARS = int(os.getenv("PROXY_PROMPT_KEEPER_MIN_CHARS", "6000"))
#: Quiet needed before a replay, so it never delays a question in a conversation.
PROMPT_KEEPER_IDLE_S = float(os.getenv("PROXY_PROMPT_KEEPER_IDLE_S", "8"))
PROMPT_KEEPER_POLL_S = 5.0
#: Models whose latest long system prompt is kept.
PROMPT_KEEPER_MAX = 3
#: Marks the keeper's own replays (not counted as work that needs a re-warm).
PROMPT_KEEPER_HEADER = "x-alpaca-prompt-keeper"
#: HTTP status codes that mean the prompt can never succeed - forget immediately.
PROMPT_KEEPER_UNRECOVERABLE_CODES = {400, 404, 413, 422}
#: Retry backoff: start at 1 min, double each time, max 30 min.
PROMPT_KEEPER_RETRY_BASE_S = 60.0
PROMPT_KEEPER_RETRY_MAX_S = 1800.0
#: Max consecutive failures before forgetting.
PROMPT_KEEPER_MAX_FAILURES = 5
_kept_prompts: "OrderedDict[str, dict]" = OrderedDict()
#: When a request last used a lane that a kept prompt may be in (background work has its own).
_last_shared_lane_at = 0.0


async def _get_loaded_model_ctx(engine: str = ENGINE_MAIN, backend_model: str | None = None) -> int | None:
    """The context size the engine reports for the model it has loaded right now.

    Same read as /admin/context: top-level n_ctx, else default_generation_settings.
    The keeper only asks this for a model the router reports resident, and one GPU
    holds one model, so the props describe that model. None when unreadable. An engine that
    manages several models answers 0 for itself, which is "unknown" and not a size, so the
    model is named in the question.
    """
    if client_httpx is None:
        return None
    try:
        url = f"{engine_url_for_engine(engine)}/props"
        if backend_model:
            url += f"?model={quote(backend_model, safe='')}&autoload=false"
        resp = await client_httpx.get(url, timeout=httpx.Timeout(3.0))
        if resp.status_code != 200:
            return None
        props = resp.json() or {}
    except Exception:
        return None
    n_ctx = props.get("n_ctx")
    if n_ctx is None:
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    try:
        return int(n_ctx) or None if n_ctx is not None else None
    except (TypeError, ValueError):
        return None


async def _prompt_fits_in_context(entry: dict, engine: str, backend_model: str | None = None) -> bool:
    """Whether the entry's prompt could fit the context the model is loaded with now.

    A rough token estimate (chars over 4 plus template overhead per message): when it
    is too generous the replay is simply refused and the 400 forgets the entry, so the
    estimate leans to "fits" rather than silently dropping a prompt that would work.
    Unreadable context means "fits": the replay itself is the check.
    """
    current_ctx = await _get_loaded_model_ctx(engine, backend_model)
    if current_ctx is None:
        return True
    messages = entry["body"].get("messages") or []
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages if isinstance(m, dict))
    estimated_tokens = prompt_chars // 4 + 16 * len(messages)
    return estimated_tokens < current_ctx


def is_prompt_keeper_request(request) -> bool:
    return bool(request.headers.get(PROMPT_KEEPER_HEADER))


def mark_kept_prompts_stale() -> None:
    """Other model work may have replaced the slot's checkpoints: re-warm once quiet."""
    for entry in _kept_prompts.values():
        entry["stale"] = True


def _ran_in_background_lane(request: Request) -> bool:
    low = getattr(request.state, "request_priority", PRIORITY_NORMAL) == PRIORITY_LOW
    return low and 2 in _slot_capacity_cache.values()


def note_shared_lane_used(request: Request) -> None:
    """After a request: the kept prompts need a new look, unless it ran in the background lane."""
    global _last_shared_lane_at
    if is_prompt_keeper_request(request):
        return
    if _ran_in_background_lane(request):
        return
    _last_shared_lane_at = time.time()
    mark_kept_prompts_stale()


def note_long_system_prompt(path: str, body: dict, request) -> None:
    """Remember a chat request's long system prompt (as sent, after the proxy's own changes)."""
    if not PROMPT_KEEPER or is_prompt_keeper_request(request) or _ran_in_background_lane(request):
        return
    if _is_bible_source(str(getattr(request.state, "request_source", "") or "")):
        return  # one prompt is kept per model, and that is the voice assistant's
    messages = body.get("messages") or []
    first = messages[0] if messages and isinstance(messages[0], dict) else {}
    text = first.get("content") if first.get("role") == "system" else None
    if not isinstance(text, str) or len(text) < PROMPT_KEEPER_MIN_CHARS:
        return
    import hashlib

    model = str(body.get("model") or "")
    # One prompt per model: the most recent. Two prompts take turns in the same slot,
    # and warming one throws away the other's checkpoint (measured: a replay of an
    # older prompt undid the voice prompt's warm-up seconds after it was made).
    key = hashlib.sha256(model.encode()).hexdigest()[:16]
    if key in _kept_prompts and _kept_prompts[key]["text_hash"] == hashlib.sha256(text.encode()).hexdigest():
        # A new real request with this prompt starts fresh: clear any failure backoff
        # so the keeper tries again on its next quiet pass instead of waiting it out.
        _kept_prompts[key]["failures"] = 0
        _kept_prompts[key]["next_retry"] = 0.0
        _kept_prompts.move_to_end(key)
        return
    replay = {k: v for k, v in body.items() if k not in ("messages", "stream")}
    replay["messages"] = [first, {"role": "user", "content": "."}]
    replay["stream"] = False
    if path == "/api/chat":
        replay["options"] = {**(body.get("options") or {}), "num_predict": 1}
    else:
        replay.pop("max_completion_tokens", None)
        replay["max_tokens"] = 1
    _kept_prompts[key] = {
        "path": path,
        "model": model,
        "chars": len(text),
        "text_hash": hashlib.sha256(text.encode()).hexdigest(),
        "source": str(getattr(request.state, "request_source", "") or ""),
        "body": replay,
        "stale": True,
        "failures": 0,
        "next_retry": 0.0,
    }
    _kept_prompts.move_to_end(key)
    while len(_kept_prompts) > PROMPT_KEEPER_MAX:
        _kept_prompts.popitem(last=False)


async def prompt_keeper_once(now: float | None = None) -> str:
    """One check; returns what it decided (for the log and the tests)."""
    if not PROMPT_KEEPER or not _kept_prompts:
        return "nothing"
    now = time.time() if now is None else now
    if not _only_background_work():
        return "busy"
    if now - _last_shared_lane_at < PROMPT_KEEPER_IDLE_S:
        return "recent"
    if sd_execution_lock.locked():
        return "image"
    if settings_scan_active():
        return "scan"
    stale = [key for key in reversed(_kept_prompts) if _kept_prompts[key]["stale"]]
    if not stale:
        return "warm"
    resident = await _router_resident_ids()
    attempted = False
    resident_seen = False
    waiting = False
    for key in stale:
        entry = _kept_prompts[key]
        # In a backoff window: not this pass, and silent (one log line per change, not per try).
        if entry.get("next_retry", 0.0) > now:
            waiting = True
            continue
        backend = (await resolve_router_model(entry["model"], reload=False))["backend_model"]
        if backend not in resident:
            continue  # never load a model just to warm it; the next request marks it again
        resident_seen = True
        engine = engine_for_backend_model(backend)
        # A prompt that cannot fit the context loaded right now would only be refused again, so
        # it is not replayed. The entry is kept: if a clean load widens the context (see safe
        # settings) a later pass warms it. Silent, because skipping is not a change to the entry.
        if not await _prompt_fits_in_context(entry, engine, backend):
            if not entry.get("too_long"):
                entry["too_long"] = True
                logger.warning(f"[prompt-keeper] the {entry['chars']}-character prompt does not fit {entry['model']}")
            continue
        entry["too_long"] = False
        headers = {PROMPT_KEEPER_HEADER: "1"}
        if entry["source"]:
            headers["x-request-source"] = entry["source"]
        started = time.time()
        attempted = True
        resp = await client_httpx.post(
            f"http://127.0.0.1:11434{entry['path']}", json=entry["body"], headers=headers,
            timeout=httpx.Timeout(180.0),
        )
        if resp.status_code == 200:
            entry["stale"] = False
            entry["failures"] = 0
            entry["next_retry"] = 0.0
            await save_beginning(backend)
            logger.info(
                f"[prompt-keeper] kept a {entry['chars']}-character system prompt warm for {entry['model']} "
                f"({time.time() - started:.1f}s)"
            )
            return "warmed"
        status = resp.status_code
        if status in PROMPT_KEEPER_UNRECOVERABLE_CODES:
            # The replay can never succeed for this prompt (for example it does not fit): forget it.
            logger.warning(
                f"[prompt-keeper] replay for {entry['model']} answered HTTP {status}; the prompt can never "
                f"succeed, forgetting entry"
            )
            _kept_prompts.pop(key, None)
            continue
        # Recoverable failure (503 and friends): back off before the next try, one log line per failure.
        failures = entry.get("failures", 0) + 1
        entry["failures"] = failures
        if failures >= PROMPT_KEEPER_MAX_FAILURES:
            logger.warning(
                f"[prompt-keeper] replay for {entry['model']} failed {failures} times in a row "
                f"(last HTTP {status}); forgetting entry"
            )
            _kept_prompts.pop(key, None)
            continue
        delay = min(PROMPT_KEEPER_RETRY_BASE_S * (2 ** (failures - 1)), PROMPT_KEEPER_RETRY_MAX_S)
        entry["next_retry"] = now + delay
        logger.warning(
            f"[prompt-keeper] replay for {entry['model']} answered HTTP {status} "
            f"(failure {failures} of {PROMPT_KEEPER_MAX_FAILURES}); next try in {delay:.0f}s"
        )
    if attempted:
        return "failed"
    return "waiting" if (waiting or resident_seen) else "not-loaded"


async def prompt_keeper_loop() -> None:
    while True:
        await asyncio.sleep(PROMPT_KEEPER_POLL_S)
        try:
            await prompt_keeper_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a failed replay must not end the loop
            logger.warning(f"[prompt-keeper] check failed: {exc}")


async def wait_for_llama_server(timeout=300.0, engine: str = ENGINE_MAIN):
    start_time = time.time()
    base_url = engine_url_for_engine(engine)
    logger.info(f"Waiting for the {engine} llama-server to become responsive...")
    while time.time() - start_time < timeout:
        try:
            resp = await client_httpx.get(f"{base_url}/health", timeout=httpx.Timeout(2.0))
            if resp.status_code == 200:
                logger.info(f"The {engine} llama-server is responsive and healthy.")
                return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    logger.error(f"The {engine} llama-server failed to become responsive within {timeout} seconds.")
    return False


llama_server_restart_lock = asyncio.Lock()
prism_llama_server_restart_lock = asyncio.Lock()
last_llama_server_restart_time = 0.0
last_llama_server_restart_times: dict[str, float] = {engine: 0.0 for engine in VALID_ENGINES}
_engine_restart_locks: dict[str, asyncio.Lock] = {
    ENGINE_MAIN: llama_server_restart_lock,
    ENGINE_PRISM: prism_llama_server_restart_lock,
}


def _restart_lock_for_engine(engine: str) -> asyncio.Lock:
    # Each engine restarts on its own lock; a busy GPU restart can never delay
    # a CPU-only vision restart (or vice versa).
    return _engine_restart_locks.setdefault(engine, asyncio.Lock())


def _last_restart_time_for_engine(engine: str) -> float:
    if engine == ENGINE_MAIN:
        return last_llama_server_restart_time
    return last_llama_server_restart_times.get(engine, 0.0)


def _record_restart_time_for_engine(engine: str, when: float) -> None:
    global last_llama_server_restart_time
    last_llama_server_restart_times[engine] = when
    if engine == ENGINE_MAIN:
        last_llama_server_restart_time = when


async def _is_non_retryable_upstream_error(exc: BaseException) -> bool:
    """Return True for upstream HTTP errors that restarting llama-server cannot fix.

    4xx responses (prompt > n_ctx, malformed request) and 500 responses caused
    by a deterministic Jinja chat-template exception fail identically on retry,
    so restarting the engine only causes an unnecessary reload outage.
    """
    if not isinstance(exc, httpx.HTTPStatusError):
        return False
    status = exc.response.status_code
    if 400 <= status < 500:
        return True
    if status == 500:
        try:
            await exc.response.aread()
            text = exc.response.text.lower()
            if "jinja exception" in text or ("chat template" in text and "exception" in text):
                return True
        except Exception:
            pass
    return False


async def _restart_engine(engine: str):
    if engine == ENGINE_MAIN:
        return await restart_llama_server()
    return await restart_llama_server(engine=engine)


async def _wait_or_restart_engine(engine: str, timeout: float = 300.0):
    if engine == ENGINE_MAIN:
        return await wait_for_llama_server_or_restart(timeout=timeout)
    return await wait_for_llama_server_or_restart(timeout=timeout, engine=engine)


async def _raise_load_failure_for_engine(engine: str, model_name: str, backend_model: str, original_error: str):
    if engine == ENGINE_MAIN:
        return await raise_model_load_failure_exception(model_name, backend_model, original_error)
    return await raise_model_load_failure_exception(model_name, backend_model, original_error, engine=engine)


# Container names and graceful-stop timeout (seconds) used for VRAM eviction.
_LLAMA_CONTAINER = os.getenv("LLAMA_DOCKER_CONTAINER", "llama-server")
_SD_CONTAINER = os.getenv("SD_CONTAINER_NAME", "sd-server")
_CONTAINER_STOP_TIMEOUT = float(os.getenv("CONTAINER_STOP_TIMEOUT", "30"))


async def _run_docker(args, timeout=60.0):
    """Run a docker CLI command, returning (returncode, stdout, stderr)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        logger.error("docker command not found - cannot manage containers.")
        return (-1, b"", b"docker not found")
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.communicate()
        return (-1, b"", b"docker command timed out")
    return (proc.returncode or 0, stdout or b"", stderr or b"")


async def _container_running(name: str) -> bool:
    """Return True if the container exists and is currently running."""
    rc, stdout, _ = await _run_docker(["inspect", "-f", "{{.State.Running}}", name], timeout=10.0)
    if rc != 0:
        # Container missing or inspect failed - treat as not running.
        return False
    return stdout.decode().strip().lower() == "true"


async def _wait_container_exited(name: str, timeout: float = 30.0) -> bool:
    """Poll until the container is fully stopped.

    When the container (and its cgroup) is gone, the NVIDIA container runtime has
    released the GPU device, so VRAM is actually reclaimed by the driver.
    """
    start = time.time()
    while time.time() - start < timeout:
        if not await _container_running(name):
            logger.info(f"Container '{name}' is fully stopped; GPU resources reclaimed.")
            return True
        await asyncio.sleep(0.5)
    logger.warning(f"Container '{name}' did not exit within {timeout}s.")
    return False


async def _stop_container_gracefully(name: str, timeout: float | None = None) -> bool:
    """Stop a container with graceful SIGTERM, then SIGKILL fallback, reaping zombies.

    Returns True only once the container is confirmed fully exited (so the OS/GPU
    driver has reclaimed its memory). This guarantees no lingering child/slot
    processes hold VRAM before the peer backend is started.
    """
    if timeout is None:
        timeout = _CONTAINER_STOP_TIMEOUT
    logger.info(f"Gracefully stopping container '{name}' (SIGTERM, {timeout}s timeout)...")
    rc, _, _stderr = await _run_docker(["stop", f"--time={int(timeout)}", name], timeout=timeout + 15.0)
    if rc == 0 and await _wait_container_exited(name, timeout=10.0):
        return True
    # Fallback: force kill (SIGKILL) any lingering process / zombie children.
    logger.warning(f"Graceful stop of '{name}' failed; issuing docker kill (SIGKILL)...")
    await _run_docker(["kill", name], timeout=15.0)
    # Reap: confirm the container is fully gone before the caller proceeds.
    return await _wait_container_exited(name, timeout=15.0)


async def _start_container(name: str) -> bool:
    rc, _, stderr = await _run_docker(["start", name], timeout=60.0)
    if rc == 0:
        logger.info(f"Container '{name}' started.")
        return True
    logger.error(f"Failed to start container '{name}': {stderr.decode().strip()}")
    return False


async def restart_llama_server(engine: str = ENGINE_MAIN):
    lock = _restart_lock_for_engine(engine)
    container = container_for_engine(engine)
    async with lock:
        now = time.time()
        # 15 seconds cooldown to prevent rapid consecutive restarts under concurrent loads
        if now - _last_restart_time_for_engine(engine) < 15.0:
            logger.info(f"The {engine} llama-server was restarted very recently. Skipping redundant restart.")
            return True

        logger.info(f"Initiating robust restart of the {engine} llama-server (stop -> verify -> start)...")
        # 1. Stop gracefully and VERIFY the process + GPU state are fully gone
        #    before anything else tries to claim the VRAM.
        stopped = await _stop_container_gracefully(container)
        if not stopped:
            logger.error(
                f"The {engine} llama-server did not stop cleanly; GPU memory may still be held. "
                "Proceeding with start to avoid leaving the service dead."
            )
        # 2. Start the container fresh (model reload happens lazily on next request).
        if await _start_container(container):
            _record_restart_time_for_engine(engine, time.time())
            return True
        return False


async def _fetch_llama_server_logs(tail=30, engine: str = ENGINE_MAIN) -> str:
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "logs",
            f"--tail={tail}",
            container_for_engine(engine),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        return stdout.decode("utf-8", errors="replace") + "\n" + stderr.decode("utf-8", errors="replace")
    except Exception as e:
        return f"Failed to get container logs: {e}"


async def raise_model_load_failure_exception(
    model_name: str, backend_model: str, original_error: str, engine: str = ENGINE_MAIN
):
    logs = await _fetch_llama_server_logs(tail=30, engine=engine)
    logs_lower = logs.lower()

    suggested_fix = ""
    if "out of memory" in logs_lower or "cudamalloc failed" in logs_lower or "unable to allocate" in logs_lower:
        suggested_fix = (
            "Suggested Fixes:\n"
            "1. Decrease the KV cache quantization level (e.g. from q8_0 to q4_0) in Model Profiles.\n"
            "2. Reduce n-gpu-layers to offload fewer layers to GPU (freeing up VRAM).\n"
            "3. Reduce ctx-size in the Model Profiles tab."
        )
    elif "no such file" in logs_lower or "failed to load model" in logs_lower:
        suggested_fix = (
            "Suggested Fixes:\n"
            "1. Make sure the model files exist in the router models directory (/router-models).\n"
            "2. Verify the model file format is a valid and uncorrupted GGUF file."
        )

    detailed_msg = f"Failed to load model {model_name} ({backend_model}): {original_error}"
    if suggested_fix:
        detailed_msg += f"\n\n[Diagnosis] VRAM/resource limitation detected.\n{suggested_fix}"

    logger.error(f"Model load failure exception raised: {detailed_msg}\nLast logs:\n{logs}")
    raise HTTPException(status_code=500, detail=detailed_msg)


async def wait_for_llama_server_or_restart(timeout=300.0, engine: str = ENGINE_MAIN):
    start_time = time.time()
    restart_triggered = False
    base_url = engine_url_for_engine(engine)
    while time.time() - start_time < timeout:
        try:
            resp = await client_httpx.get(f"{base_url}/health", timeout=httpx.Timeout(2.0))
            if resp.status_code == 200:
                # Active verification: Check if any loaded models are actually healthy/responsive
                try:
                    models_resp = await client_httpx.get(f"{base_url}/models", timeout=httpx.Timeout(2.0))
                    if models_resp.status_code == 200:
                        loaded_models = []
                        data = models_resp.json().get("data", [])
                        for model in data:
                            if model.get("status", {}).get("value") == "loaded":
                                loaded_models.append(model.get("id"))

                        all_healthy = True
                        for m_id in loaded_models:
                            if not await _is_healthy_for_engine(m_id, engine):
                                logger.warning(f"Active health check failed: loaded model {m_id} is unresponsive.")
                                all_healthy = False
                                break

                        if all_healthy:
                            logger.info("llama-server and all loaded models are responsive and healthy.")
                            return True
                    else:
                        logger.warning(f"Failed to fetch models list during health check: {models_resp.status_code}")
                except Exception as check_exc:
                    logger.warning(f"Error checking child model health during recovery: {check_exc}")
        except Exception:
            pass

        if not restart_triggered and time.time() - start_time > 15.0:
            logger.info("llama-server or child model not responding after 15s - attempting docker restart...")
            restart_triggered = True
            if await _restart_engine(engine):
                logger.info(f"The {engine} llama-server restart command succeeded, waiting 5s for GPU memory release...")
                await asyncio.sleep(5.0)
                # Reset start_time to give it a full timeout window to boot up
                start_time = time.time()
                continue
            else:
                logger.error("llama-server restart failed.")
                return False
        await asyncio.sleep(1.0)
    logger.error(f"llama-server failed to become responsive within {timeout} seconds.")
    return False


async def router_model_state(backend_model: str) -> str:
    """The router's view of one model: "loaded", "loading", "unloaded", "failed" or "unknown".

    Reads ``/models``, which never loads anything. Model-scoped endpoints (``/slots?model=``,
    ``/health?model=``, ``/props?model=``) make the router *autoload* the model they name, so
    nothing that merely watches a model may call them unless this says "loaded": on 2026-11-11 a
    telemetry poll for the model being swapped out reloaded it beside the new one, and the new
    one died of a CUDA OOM. "failed" is the router's ``failed: true`` (the instance exited).
    """
    if client_httpx is None:
        return "unknown"
    engine = engine_for_backend_model(backend_model)
    try:
        resp = await client_httpx.get(f"{router_models_url_for_engine(engine)}", timeout=httpx.Timeout(3.0))
        if resp.status_code != 200:
            return "unknown"
        for model in resp.json().get("data", []):
            if model.get("id") == backend_model:
                status = model.get("status") or {}
                value = str(status.get("value") or "").lower()
                if value not in ("loaded", "loading") and status.get("failed"):
                    return "failed"
                return value or "unknown"
        return "unloaded"
    except Exception as exc:
        logger.debug(f"router_model_state({backend_model}) failed: {exc}")
        return "unknown"


async def await_load_settled(backend_model: str, grace: float) -> str:
    """Wait until a just-requested load has finished one way or the other.

    The router's ``load`` action returns as soon as the instance is *spawned*, so a 35B model
    "loads successfully" in 0.2 s and can still die of an OOM 15 s later. Returns the settled
    state ("loaded", "failed", "unloaded"), "loading" if ``grace`` ran out, or "unknown".
    """
    deadline = asyncio.get_event_loop().time() + grace
    state = "unknown"
    while True:
        state = await router_model_state(backend_model)
        if state != "loading":
            return state
        if asyncio.get_event_loop().time() >= deadline:
            return state
        await asyncio.sleep(1.0)


# --------------------------------------------------------------------------- swap release wait
# The router's ``unload`` action returns before the outgoing instance has exited and CUDA has
# given its memory back. Loading the next model at once on an 8 GB card OOMs it, which used to
# be recorded as a crash of the *new* model (restart, step-down, safe settings): by 2026-11-22
# qwen2.5-vl--7b had 73 step-downs, most from swaps. So a swap waits until the old model is
# really gone: the router no longer has it resident AND GPU memory used is back near the idle
# baseline (or, before a baseline is known, has fallen and stopped falling).
SWAP_RELEASE_TIMEOUT_S = float(os.getenv("PROXY_SWAP_RELEASE_TIMEOUT_S", "30"))
SWAP_RELEASE_POLL_S = float(os.getenv("PROXY_SWAP_RELEASE_POLL_S", "0.5"))
# Used VRAM within this much of the idle baseline counts as released.
SWAP_IDLE_VRAM_SLACK_MIB = int(os.getenv("PROXY_SWAP_IDLE_VRAM_SLACK_MIB", "512"))
# Without a baseline: used VRAM must have fallen at least this far below the pre-unload
# reading and held still (two readings within SWAP_VRAM_STABLE_MIB) to count as released.
SWAP_MIN_RELEASE_DROP_MIB = int(os.getenv("PROXY_SWAP_MIN_RELEASE_DROP_MIB", "512"))
SWAP_VRAM_STABLE_MIB = 64
# Lowest GPU memory used seen after a release (sd-server or the display may hold some).
_idle_vram_used_mib: int | None = None


async def _get_gpu_vram_used_mib(engine: str = ENGINE_MAIN) -> int | None:
    """GPU memory used (MiB, summed over the engine's own cards) from nvidia-smi, or None.

    Unlike ``_get_gpu_vram_telemetry`` this never invents a fallback: a swap must not take a
    made-up 0 MiB as proof that the card is free.
    """
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            *nvidia_smi_command(
                container_for_engine(engine), "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            return _sum_for_cards(stdout.decode(), await engine_cards(engine))
    except Exception as e:
        logger.debug(f"nvidia-smi memory.used failed: {e}")
    return None


async def wait_for_models_released(
    backend_models: list[str],
    before_used_mib: int | None,
    timeout: float | None = None,
    engine: str = ENGINE_MAIN,
) -> bool:
    """Wait until every model in ``backend_models`` has left the router and the GPU.

    Released means ``router_model_state`` is neither "loaded" nor "loading" for any of them, and
    GPU memory used is within ``SWAP_IDLE_VRAM_SLACK_MIB`` of the idle baseline, or (no baseline
    yet) has fallen ``SWAP_MIN_RELEASE_DROP_MIB`` below ``before_used_mib`` and held still for
    two readings. When GPU memory cannot be read, the router's word is all there is. Returns
    False when ``timeout`` (default ``PROXY_SWAP_RELEASE_TIMEOUT_S``) runs out first.
    """
    global _idle_vram_used_mib
    if not backend_models:
        return True
    # A CPU-only engine has no VRAM to wait for. Router state alone decides;
    # nvidia-smi (which does not exist in the vision container) is never called.
    gpu_engine = engine_uses_gpu(engine)
    limit = SWAP_RELEASE_TIMEOUT_S if timeout is None else timeout
    loop = asyncio.get_event_loop()
    started = loop.time()
    deadline = started + limit
    previous_used: int | None = None
    states: dict[str, str] = {}
    used: int | None = None
    names = ", ".join(backend_models)
    while True:
        states = {m: await router_model_state(m) for m in backend_models}
        resident = any(s in ("loaded", "loading") for s in states.values())
        if gpu_engine:
            # Preserve the zero-argument main call shape for scripted tests.
            used = await _get_gpu_vram_used_mib() if engine == ENGINE_MAIN else await _get_gpu_vram_used_mib(engine=engine)
        else:
            used = None
        if not resident:
            if not gpu_engine:
                logger.info(f"Previous model(s) {names} released from the CPU-only {engine} engine.")
                return True
            if used is None:
                if any(s == "unknown" for s in states.values()):
                    logger.warning(f"Cannot confirm that {names} released its memory (router and nvidia-smi unreadable).")
                return True
            baseline = _idle_vram_used_mib
            near_idle = baseline is not None and used <= baseline + SWAP_IDLE_VRAM_SLACK_MIB
            dropped_and_still = (
                before_used_mib is not None
                and used <= before_used_mib - SWAP_MIN_RELEASE_DROP_MIB
                and previous_used is not None
                and abs(used - previous_used) <= SWAP_VRAM_STABLE_MIB
            )
            if near_idle or dropped_and_still:
                if baseline is None or used < baseline:
                    _idle_vram_used_mib = used
                logger.info(
                    f"Previous model(s) {names} released ({used} MiB used, idle baseline "
                    f"{_idle_vram_used_mib} MiB) after {loop.time() - started:.1f}s."
                )
                return True
        previous_used = used
        if loop.time() >= deadline:
            logger.warning(
                f"Timed out after {limit:.0f}s waiting for {names} to release GPU memory "
                f"(router: {states}, used {used} MiB, idle baseline {_idle_vram_used_mib} MiB, "
                f"before unload {before_used_mib} MiB). Loading anyway; an OOM in this load will not "
                "be counted against the new model."
            )
            return False
        await asyncio.sleep(SWAP_RELEASE_POLL_S)


async def is_child_model_healthy(backend_model: str, engine: str | None = None) -> bool:
    """Check if the child model status on the router is 'loaded' or 'loading' and verified functional."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return True
    engine = engine or engine_for_backend_model(backend_model)
    base_url = engine_url_for_engine(engine)
    try:
        resp = await client_httpx.get(f"{base_url}/models")
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            for model in data:
                if model.get("id") == backend_model:
                    status = model.get("status", {}).get("value")
                    if status == "loading":
                        return True
                    if status == "loaded":
                        # When the proxy already has in-flight inference on this loaded backend,
                        # trust the router's 'loaded' status instead of probing /health (which
                        # returns HTTP 503 'no slot available' or stalls during CPU-offloaded MoE
                        # prefill, previously causing false restarts and router_model_lock pileups).
                        if active_requests.get(backend_model, 0) > 0:
                            return True
                        # Probe the child's /health endpoint directly via HTTP.
                        args = model.get("status", {}).get("args", [])
                        try:
                            port_idx = args.index("--port")
                            port = args[port_idx + 1]
                        except (ValueError, IndexError):
                            logger.warning(f"Could not find port in status args for model {backend_model}")
                            return False

                        try:
                            async with httpx.AsyncClient(timeout=5.0, transport=router_transport()) as probe:
                                health_resp = await probe.get(
                                    f"{base_url.rstrip('/')}/health",
                                    params=ask_without_loading(backend_model),
                                )
                            if health_resp.status_code in (200, 503):
                                try:
                                    res = health_resp.json()
                                except Exception:
                                    res = {}
                                status_str = str(res.get("status") or "").lower()
                                err_obj = res.get("error") if isinstance(res.get("error"), dict) else {}
                                err_msg = str(err_obj.get("message") or res.get("error") or "").lower()
                                if status_str in ("ok", "no slot available", "loading"):
                                    return True
                                if "no slot" in err_msg or "loading" in err_msg:
                                    return True
                            logger.warning(f"Health probe to child port {port} returned HTTP {health_resp.status_code}")
                        except Exception as e:
                            logger.warning(f"Health probe to child port {port} raised exception: {e}")
                        return False
    except Exception as e:
        logger.warning(f"Failed to check child model health for {backend_model}: {e}")
    return False


def is_model_over_9b(model_name: str, manifest: dict | None = None) -> bool:
    """Check if a model's size/parameter count is higher than 9B."""
    import re

    # 1. Parse name for size indicators like "35b", "14b", "32b", "70b"
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", model_name)
    if m:
        try:
            val = float(m.group(1))
            if val > 9.0:
                return True
        except ValueError:
            pass

    # 2. Check manifest parameter count metadata if available
    if manifest:
        layers = manifest.get("layers", [])
        for layer in layers:
            if layer.get("mediaType", "").startswith("application/vnd.ollama.image.model"):
                size_bytes = layer.get("size", 0)
                # If the GGUF blob is > 8.5 GB, it is definitely > 9B parameters
                if size_bytes > 8.5 * 1024 * 1024 * 1024:
                    return True
    return False


def is_model_moe(model_name: str, meta: dict | None = None) -> bool:
    """Check if the model is a Mixture of Experts (MoE) model."""
    if meta:
        return _is_moe(meta)
    return "moe" in model_name.lower() or "mixtral" in model_name.lower()


_FA_UNSUPPORTED_ARCHS = {
    "mamba",
    "rwkv",
    "rwkv6",
    "wavtokenizer",
}


def _read_gguf_metadata(path: str) -> dict:
    """Parse only the metadata header from a GGUF file (fast, no full load)."""
    import struct

    meta: dict = {}
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return meta
            struct.unpack("<I", f.read(4))
            struct.unpack("<Q", f.read(8))
            kv_count = struct.unpack("<Q", f.read(8))[0]

            for _ in range(kv_count):
                key_len = struct.unpack("<Q", f.read(8))[0]  # uint64, not uint32
                key = f.read(key_len).decode("utf-8", errors="replace")
                val_type = struct.unpack("<I", f.read(4))[0]

                # GGUF value types: 0=uint8,1=int8,2=uint16,3=int16,4=uint32,
                # 5=int32,6=float32,7=bool,8=str,9=array,10=uint64,11=int64,12=float64
                if val_type == 8:  # string
                    str_len = struct.unpack("<Q", f.read(8))[0]
                    val = f.read(str_len).decode("utf-8", errors="replace")
                    meta[key] = val
                elif val_type in (0, 1, 4, 5, 10, 11):  # integer types
                    fmt = {0: "<B", 1: "<b", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
                    val = struct.unpack(fmt[val_type], f.read(struct.calcsize(fmt[val_type])))[0]
                    meta[key] = val
                elif val_type == 7:  # bool
                    meta[key] = struct.unpack("<?", f.read(1))[0]
                elif val_type == 6:  # float32
                    meta[key] = struct.unpack("<f", f.read(4))[0]
                elif val_type == 12:  # float64
                    meta[key] = struct.unpack("<d", f.read(8))[0]
                elif val_type == 9:  # array
                    arr_type = struct.unpack("<I", f.read(4))[0]
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    # Skip array contents - we only care about scalar metadata
                    if arr_type == 8:  # array of strings
                        for _ in range(arr_len):
                            sl = struct.unpack("<Q", f.read(8))[0]
                            f.read(sl)
                    else:
                        sizes = {
                            0: 1,
                            1: 1,
                            2: 2,
                            3: 2,
                            4: 4,
                            5: 4,
                            6: 4,
                            7: 1,
                            10: 8,
                            11: 8,
                            12: 8,
                        }
                        skip = arr_len * sizes.get(arr_type, 0)
                        f.read(skip)
                else:
                    # Unknown type - skip conservatively
                    break
    except Exception:
        pass
    return meta


def _is_moe(meta: dict) -> bool:
    # Check all keys for expert_count/expert_used_count (architecture-prefixed)
    for key, val in meta.items():
        if key.endswith(".expert_count") and isinstance(val, int) and val > 0:
            return True
        if key.endswith(".expert_used_count") and isinstance(val, int) and val > 0:
            return True
    arch = meta.get("general.architecture", "")
    return bool(isinstance(arch, str) and "moe" in arch.lower())


def _supports_flash_attn(meta: dict) -> bool:
    arch = meta.get("general.architecture", "").lower()
    if not arch:
        return False  # unknown arch - don't risk it
    return arch not in _FA_UNSUPPORTED_ARCHS


def runtime_gpu_override_allowed(engine: str) -> bool:
    """Whether a load on ``engine`` may be given a RUNTIME GPU-placement override.

    Only vision-language (VL) models may be switched between CPU and GPU at
    runtime; that is the vision engine's hidden-GPU-twin vs public-CPU-variant
    choice. For every other model the persisted ``n-gpu-layers`` preset /
    profile is the only authority, so a runtime step-down override (the VRAM
    budget rewriting ``n-gpu_layers`` at load time) is not an option there - it
    is a bug for the proxy to silently rewrite GPU placement of a model that is
    not VL-capable.
    """
    return engine == ENGINE_VISION


# ---------------------------------------------------------------------------
# VRAM-aware n_gpu_layers computation (metadata-driven, no hardcoded model names)
#
# The llama.cpp router reads n_gpu_layers ONLY from models.ini at startup,
# ignoring the /models/load payload. So to override a bad preset we write the
# corrected value to the INI, then restart llama-server (which the recovery
# path already does). After restart the router picks up the new value.
# ---------------------------------------------------------------------------

_KV_CACHE_BYTES = {"f16": 2, "q8_0": 1, "q4_0": 0.5, "bf16": 2}
_VRAM_OVERHEAD_MIB = 256


def _get_model_arch_meta(meta: dict) -> tuple:
    """Extract (arch, n_layers, n_embd) from GGUF metadata."""
    arch = meta.get("general.architecture", "")
    n_layers = meta.get(f"{arch}.block_count", 0) or 0
    n_embd = meta.get(f"{arch}.embedding_length", 0) or 0
    return arch, n_layers, n_embd


async def _get_available_vram_mib(engine: str = ENGINE_MAIN) -> int | None:
    """Free memory (MiB) on the cards this engine uses, or None when it cannot be read."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            *nvidia_smi_command(
                container_for_engine(ENGINE_MAIN), "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            lines = stdout.decode().strip().splitlines()
            cards = await engine_cards(engine)
            # Unknown cards: count only the first one, never memory the engine may not reach.
            return _sum_for_cards("\n".join(lines if cards is not None else lines[:1]), cards)
    except Exception as e:
        logger.debug(f"nvidia-smi failed: {e}")
    return None


def _kv_cache_mib(meta, n_ctx, cache_type, n_parallel, n_gpu_layers):
    """KV-cache VRAM for `n_gpu_layers` layers of this model at `n_ctx` tokens.

    KV is charged per attention head, not per hidden dimension: a GQA model with
    four times fewer KV heads than query heads keeps a quarter of the cache, and
    hybrid models (``full_attention_interval``) or sliding-window models keep only
    a fraction of their layers at full context. Charging hidden_dim x layers
    over-estimated ternary-bonsai-2.5-27b by ~8x (~47.6 GB for a 6 GB file).
    """
    arch, n_layers, n_embd = _get_model_arch_meta(meta)
    if n_layers <= 0 or n_gpu_layers <= 0:
        return 0.0
    kv_bytes = _KV_CACHE_BYTES.get(cache_type, 2)
    n_head = int(meta.get(f"{arch}.attention.head_count", 0) or 0)
    n_head_kv = int(meta.get(f"{arch}.attention.head_count_kv", 0) or 0) or n_head
    head_dim = int(meta.get(f"{arch}.attention.key_length", 0) or 0)
    if head_dim <= 0 and n_head > 0 and n_embd:
        head_dim = n_embd // n_head
    value_dim = int(meta.get(f"{arch}.attention.value_length", 0) or 0) or head_dim
    if n_head_kv <= 0 or head_dim <= 0:
        # No attention geometry in the metadata: bound it with the old
        # hidden-dimension formula (over-estimates GQA, never under).
        return (2 * n_gpu_layers * n_ctx * n_embd * kv_bytes * n_parallel) / (1024 * 1024)
    per_layer_token = 2 * n_head_kv * (head_dim + value_dim) * kv_bytes * n_parallel
    window = int(meta.get(f"{arch}.attention.sliding_window", 0) or 0)
    interval = int(meta.get(f"{arch}.full_attention_interval", 0) or 0)
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern", 0)
    pattern = pattern if isinstance(pattern, int) else 0
    if interval > 1:
        full_layers = -(-n_layers // interval)
        layer_tokens = full_layers * n_ctx
    elif window and pattern > 1:
        full_layers = -(-n_layers // pattern)
        sliding_layers = n_layers - full_layers
        layer_tokens = full_layers * n_ctx + sliding_layers * min(n_ctx, window)
    else:
        layer_tokens = n_layers * n_ctx
    gpu_fraction = min(n_gpu_layers, n_layers) / n_layers
    return per_layer_token * layer_tokens * gpu_fraction / (1024 * 1024)


def _estimate_vram_mib(model_path, meta, n_ctx, cache_type, n_parallel, n_gpu_layers):
    """Estimate GPU VRAM usage in MiB for the given parameters.

    Only layers on GPU (n_gpu_layers) consume VRAM for weights, KV cache,
    and compute buffers. Layers on CPU don't contribute to VRAM usage.
    Weights use the real GGUF file size (so low-bit/ternary quantizations are
    sized correctly); KV uses the model's attention geometry (see
    ``_kv_cache_mib``) rather than the hidden dimension.
    """
    _, n_layers, _ = _get_model_arch_meta(meta)
    file_size_mib = gguf_file_size_mib(model_path)
    if n_gpu_layers <= 0:
        return _VRAM_OVERHEAD_MIB
    # Weights: proportional to n_gpu_layers / n_layers
    weights_mib = (
        file_size_mib * (n_gpu_layers / n_layers) if n_layers > 0 and n_gpu_layers < n_layers else file_size_mib
    )
    # KV cache: only for layers on GPU (proportional to n_gpu_layers / n_layers)
    kv_cache_mib = _kv_cache_mib(meta, n_ctx, cache_type, n_parallel, n_gpu_layers)
    # Compute buffers: proportional to weights on GPU
    compute_mib = max(weights_mib * 0.12, 128)
    return int(weights_mib + kv_cache_mib + compute_mib + _VRAM_OVERHEAD_MIB)


def _compute_safe_n_gpu_layers(
    model_path, meta, n_ctx, cache_type, n_parallel, available_vram_mib, requested_n_gpu_layers
):
    """Binary-search for the max n_gpu_layers that fits in available VRAM (90% margin)."""
    _, n_layers, _ = _get_model_arch_meta(meta)
    if n_layers == 0:
        return requested_n_gpu_layers
    if requested_n_gpu_layers == 0:
        # n-gpu-layers 0 is a deliberate CPU configuration, not an artifact of a
        # previous OOM recovery: never raise it to GPU layers at runtime.
        return 0
    target_vram = int(available_vram_mib * 0.90)
    candidate = n_layers if requested_n_gpu_layers < 0 else min(requested_n_gpu_layers, n_layers)
    estimated = _estimate_vram_mib(model_path, meta, n_ctx, cache_type, n_parallel, candidate)
    if estimated <= target_vram:
        logger.info(
            f"VRAM check passed: ~{estimated}MiB needed, ~{available_vram_mib}MiB available (n_gpu_layers={candidate})"
        )
        return requested_n_gpu_layers
    lo, hi, best = 0, candidate, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if _estimate_vram_mib(model_path, meta, n_ctx, cache_type, n_parallel, mid) <= target_vram:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    logger.warning(
        f"VRAM budgeting: n_gpu_layers={requested_n_gpu_layers}→{best} (~{estimated}MiB needed, ~{available_vram_mib}MiB available)"
    )
    return best


# Dense-model VRAM ladder: for dense models the levers to fit the GPU are, in
# order of least-to-most destructive: quantize the KV cache (halves VRAM per
# step) then halve the context window. We try to keep the model fully on GPU
# (n_gpu_layers == n_layers); only when that is impossible even at the smallest
# ctx do we accept a partial offload that maximizes n_gpu_layers.
_DENSE_CACHE_LADDER = ["f16", "q8_0", "q4_0"]
_DENSE_CTX_LADDER = [32768, 16384, 8192]


def _budget_dense_model_vram(
    model_path, meta, n_ctx, cache_type, n_parallel, available_vram_mib, requested_n_gpu_layers
) -> dict:
    """Compute RUNTIME-ONLY VRAM overrides for a dense model that will not fit.

    The context window is user/benchmark territory and is NEVER modified here
    (stepping down from 64K must never go to 8K). The levers are, in order of
    least destruction: KV cache quantization (requested -> q8_0 -> q4_0), then
    reducing n_gpu_layers (partial CPU offload). Full GPU offload is preferred
    when achievable; otherwise the config maximizing n_gpu_layers wins.

    Returns runtime overrides {"cache-type-k", "cache-type-v", "n-gpu-layers"}.
    NEVER contains "ctx-size" and is NEVER persisted to models.ini - callers
    apply it to the load payload only. Returns {} when metadata/VRAM is
    unavailable (callers skip budgeting).
    """
    _, n_layers, _ = _get_model_arch_meta(meta)
    if not n_layers or available_vram_mib is None:
        return {}
    # Always budget from the full n_layers so the returned ngl is a concrete
    # layer count (never the -1 "auto" sentinel).
    requested_cache = (cache_type or "f16").lower()
    caches = [requested_cache] + [c for c in _DENSE_CACHE_LADDER if c != requested_cache]
    best = None
    for cache in caches:
        ngl = _compute_safe_n_gpu_layers(model_path, meta, n_ctx, cache, n_parallel, available_vram_mib, n_layers)
        candidate = {"cache-type-k": cache, "cache-type-v": cache, "n-gpu-layers": ngl}
        if best is None or ngl > best["n-gpu-layers"]:
            best = candidate
        # Full GPU offload achieved at the least-destructive cache level.
        if ngl >= n_layers:
            return candidate
    return best or {}


# After this many runtime VRAM step-downs for the same model, surface a
# recommendation telling the user to adjust the model's settings themselves.
VRAM_DOWNGRADE_RECOMMEND_AFTER = 3
_VRAM_DOWNGRADES_FILE = ".vram-downgrades.json"


def _is_bench_verified(backend_model: str) -> bool:
    """True when the model's settings were explicitly set and validated by the
    benchmark scanner. Such settings must never be overwritten by automatic
    VRAM budgeting. The marker lives in .alpaca-router/bench-verified.json
    (a models.ini key is NOT used: llama-server's --models-preset parser
    rejects unknown preset keys and crash-loops); the ini key is still
    honored as a legacy fallback."""
    try:
        sidecar = os.path.join(ROUTER_MODELS_DIR, "bench-verified.json")
        if os.path.exists(sidecar):
            with open(sidecar) as f:
                data = json.load(f)
            if backend_model in data:
                return True
        val = _read_ini_model_setting(backend_model, "bench-verified", "")
        return str(val).strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        return False


def _record_vram_downgrade(backend_model: str, budget: dict, requested_ngl) -> dict:
    """Track runtime VRAM step-downs per model. Repeated downgrades mean the
    persisted settings do not fit this hardware - surface a recommendation
    instead of silently degrading the model forever."""
    entry = {"count": 1, "last": datetime.now().isoformat(timespec="seconds"), "last_budget": budget}
    path = os.path.join(ROUTER_MODELS_DIR, _VRAM_DOWNGRADES_FILE)
    data = {}
    try:
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
        prev = data.get(backend_model) or {}
        entry["count"] = int(prev.get("count", 0)) + 1
        if entry["count"] >= VRAM_DOWNGRADE_RECOMMEND_AFTER:
            # Flag BEFORE persisting so the recommendations reader sees it.
            entry["recommend"] = True
        data[backend_model] = entry
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to record VRAM downgrade for {backend_model}: {e}")
        return entry
    if entry["count"] >= VRAM_DOWNGRADE_RECOMMEND_AFTER:
        logger.warning(
            f"VRAM step-down #{entry['count']} for {backend_model} (requested ngl={requested_ngl}, "
            f"runtime override {budget.get('n-gpu-layers')}). Settings keep failing to fit - "
            f"recommend the user lower ctx-size or use a smaller quant in Settings/Recommendations."
        )
    return entry


def _vram_downgrade_recommendations() -> dict:
    """Read the recorded VRAM step-downs for the recommendations UI.

    Advisory only: these records are never read at load time. A load uses the
    model's persisted preset (and only the vision engine may be overridden at
    runtime), so a stale counter cannot resurrect an old override.
    """
    path = os.path.join(ROUTER_MODELS_DIR, _VRAM_DOWNGRADES_FILE)
    try:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to read VRAM downgrade records: {e}")
    return {}


def _gguf_has_mtp_heads(path: str) -> bool:
    """Detect MTP (multi-token-prediction) head tensors in a GGUF file.

    MTP heads are stored as tensors named blk.NN.nextn.* (e.g.
    blk.40.nextn.eh_proj.weight). Presence means the model can run speculative
    decoding via --spec-type draft-mtp. Only tensor *names* are scanned (the
    tensor data block follows after all infos), so this is cheap.
    """
    import struct

    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return False
            f.read(4)  # version
            n_tensors = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]
            # Skip KV metadata (same type layout as _read_gguf_metadata).
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            for _ in range(kv_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                f.read(key_len)
                val_type = struct.unpack("<I", f.read(4))[0]
                if val_type == 8:  # string
                    sl = struct.unpack("<Q", f.read(8))[0]
                    f.read(sl)
                elif val_type == 9:  # array
                    arr_type = struct.unpack("<I", f.read(4))[0]
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    if arr_type == 8:
                        for _ in range(arr_len):
                            sl = struct.unpack("<Q", f.read(8))[0]
                            f.read(sl)
                    else:
                        f.read(arr_len * sizes.get(arr_type, 0))
                else:
                    f.read(sizes.get(val_type, 4))
            # Scan tensor-info names for MTP heads.
            for _ in range(n_tensors):
                name_len = struct.unpack("<Q", f.read(8))[0]
                name = f.read(name_len).decode("utf-8", errors="replace").lower()
                if "nextn" in name or "mtp" in name:
                    return True
                n_dims = struct.unpack("<I", f.read(4))[0]
                f.read(n_dims * 8)  # dims
                f.read(4)  # type
                f.read(8)  # offset
    except Exception:
        return False
    return False


def _resolve_ini_section_name(config, backend_model: str, engine: str | None = None) -> str:
    # ``engine`` is accepted for symmetry with the file helpers; section naming
    # itself is identical in the main and Prism ini files.
    # 1. Direct match
    if config.has_section(backend_model):
        return backend_model

    # 2. Try sanitizing (slashes and colons to '--', etc.)
    sanitized = backend_model.replace("/", "--").replace(":", "--")
    for suffix in ["", "--latest"]:
        candidate = sanitized + suffix
        if config.has_section(candidate):
            return candidate

    # 3. Check model file path match
    for section in config.sections():
        if section == "*":
            continue
        model_path = config[section].get("model", "")
        if model_path:
            model_file = os.path.basename(model_path)
            if model_file.endswith(".gguf"):
                model_file = model_file[:-5]
            if model_file.lower() == backend_model.lower().replace("/", "--"):
                return section
            if model_file.lower() == sanitized.lower():
                return section

    return sanitized


def _write_ini_model_setting(backend_model, key, value, engine: str | None = None, section_suffix: str = ""):
    """Write a setting to a model section in the model's engine models.ini. No-op if already correct."""
    engine = engine or engine_for_backend_model(backend_model)
    router_dir = router_dir_for_engine(engine)
    ini_path = os.path.join(router_dir, "models.ini")
    if not os.path.exists(ini_path):
        return
    try:
        import configparser

        config = configparser.ConfigParser()
        config.read(ini_path)

        section = _resolve_ini_section_name(config, backend_model, engine=engine)
        if section_suffix:
            section = section + section_suffix

        if config.has_section(section) and config[section].get(key) == str(value):
            return
        if not config.has_section(section):
            config.add_section(section)
        config[section][key] = str(value)
        with open(ini_path, "w") as f:
            config.write(f)
        logger.info(f"Updated models.ini: [{section}] {key} = {value}")

        # Also update profile.json to prevent reversion on reindexing. A hidden
        # GPU variant has no public profile: learned settings stay in its own
        # ini section only.
        if section != "*" and not section_suffix:
            try:
                profile_path = os.path.join(router_dir, f"{section}.profile.json")
                profile = {}
                if os.path.exists(profile_path):
                    try:
                        with open(profile_path) as pf:
                            profile = json.load(pf)
                    except Exception:
                        pass
                if engine != ENGINE_MAIN:
                    profile.setdefault("engine", engine)
                profile[key] = value
                with open(profile_path, "w") as pf:
                    json.dump(profile, pf, indent=4)
            except Exception as pe:
                logger.warning(f"Failed to write {key}={value} to profile json overlay: {pe}")
    except Exception as e:
        logger.warning(f"Failed to write {key}={value} to models.ini: {e}")


def _read_ini_section_setting(backend_model, key, default="", engine: str | None = None):
    """A setting from the model's own models.ini section only (no ``[*]`` fallback)."""
    engine = engine or engine_for_backend_model(backend_model)
    ini_path = os.path.join(router_dir_for_engine(engine), "models.ini")
    if not os.path.exists(ini_path):
        return default
    try:
        import configparser

        config = configparser.ConfigParser(interpolation=None)
        config.read(ini_path)
        section = _resolve_ini_section_name(config, backend_model, engine=engine)
        if config.has_section(section) and key in config[section]:
            return config[section][key]
    except Exception as e:
        logger.warning(f"Failed to read {key} from models.ini: {e}")
    return default


def _read_ini_model_setting(backend_model, key, default="", engine: str | None = None):
    """Read a setting for a model from its engine's models.ini, then [*] defaults."""
    engine = engine or engine_for_backend_model(backend_model)
    ini_path = os.path.join(router_dir_for_engine(engine), "models.ini")
    if not os.path.exists(ini_path):
        return default
    try:
        import configparser

        config = configparser.ConfigParser()
        config.read(ini_path)

        section = _resolve_ini_section_name(config, backend_model, engine=engine)

        if config.has_section(section) and key in config[section]:
            return config[section][key]
        if config.has_section("*") and key in config["*"]:
            return config["*"][key]
    except Exception as e:
        logger.warning(f"Failed to read {key} from models.ini: {e}")
    return default


async def get_child_model_props(backend_model: str, engine: str | None = None) -> dict:
    """Retrieve /props directly from the spawned llama-server child process container."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return {}
    engine = engine or engine_for_backend_model(backend_model)
    base_url = engine_url_for_engine(engine)
    try:
        resp = await client_httpx.get(f"{base_url}/models")
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            for model in data:
                if model.get("id") == backend_model:
                    args = model.get("status", {}).get("args", [])
                    try:
                        port_idx = args.index("--port")
                        port = args[port_idx + 1]
                    except (ValueError, IndexError):
                        continue

                    # Run docker exec to query the child's /props directly inside the container
                    proc = await asyncio.create_subprocess_exec(
                        "docker",
                        "exec",
                        container_for_engine(engine),
                        "curl",
                        "-s",
                        f"http://127.0.0.1:{port}/props",
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    stdout, _stderr = await proc.communicate()
                    if proc.returncode == 0:
                        return json.loads(stdout.decode().strip())
    except Exception as e:
        logger.warning(f"Failed to get child model props: {e}")
    return {}


def get_model_preset_info(backend_model: str, engine: str | None = None) -> str:
    engine = engine or engine_for_backend_model(backend_model)
    ini_path = os.path.join(router_dir_for_engine(engine), "models.ini")
    if not os.path.exists(ini_path):
        return ""
    import configparser

    try:
        config = configparser.ConfigParser()
        config.read(ini_path)
        section = _resolve_ini_section_name(config, backend_model, engine=engine)
        if config.has_section(section):
            sec = config[section]
            ctx = sec.get("ctx-size", "unknown")
            cache_k = sec.get("cache-type-k", "unknown")
            cache_v = sec.get("cache-type-v", "unknown")
            fa = sec.get("flash-attn", "unknown")
            return f" (n_ctx={ctx}, cache={cache_k}/{cache_v}, flash_attn={fa})"
    except Exception as e:
        logger.warning(f"Failed to read preset info for {backend_model}: {e}")
    return ""


async def _ensure_model_skip_swap(model_name: str):
    """Ensure model during mid-stream crash recovery without swapping models.

    Used when a model crashes mid-stream and we need to fix the server without
    unloading the user's currently-loaded model. The crashed model will autoload
    naturally when its keep_alive triggers or when a new request comes in.
    """
    await ensure_model(model_name, skip_swap=True)


# People make pictures in a row: look, change a word, try again. Background work leaves the picture
# model in place this long after the last one, because loading it again costs half a minute each time.
PICTURE_KEEP_S = float(os.getenv("PROXY_PICTURE_KEEP_S", "60") or 0)
_last_picture_at = 0.0


#: Somebody who talks to the house does not wait minutes for a picture or a song. It stops, the cards go to
#: the voice, and it is made again afterwards. After this many interruptions it is finished all the same.
VOICE_BREAKS = 3
#: How long after the last thing somebody said the picture starts again: time for the answer and the next question.
VOICE_QUIET_S = float(os.getenv("VOICE_QUIET_S", "25"))
_voices_waiting = 0
_voice_heard = asyncio.Event()
_last_voice_at = float("-inf")
#: Somebody who writes does not stop a picture, but goes before the next one: without this a chat waited
#: until every picture in line was finished (Dec 2026: the workspace gave up). Pictures wait at most this long.
PEOPLE_TURN_S = float(os.getenv("PEOPLE_TURN_S", "600"))
_people_waiting = 0
_last_person_at = float("-inf")
#: While a picture or song steps aside: the lowest priority that may use the cards.
_cards_lent_from: int | None = None
#: "picture" or "song" while one is being made.
_cards_make: str | None = None


class _SomebodySpeaks(Exception):
    """A picture or song has to give the cards back for a moment."""


def _is_voice(priority: int | None = None) -> bool:
    return (_CURRENT_REQUEST_PRIORITY.get() if priority is None else priority) >= PRIORITY_HIGH


def _is_person(priority: int | None = None) -> bool:
    """Somebody waits for the answer: a voice or a chat, not background work."""
    return (_CURRENT_REQUEST_PRIORITY.get() if priority is None else priority) > PRIORITY_LOW


def _pictures_hold_the_cards(priority: int | None = None) -> bool:
    """Whether a request has to wait for a picture or song. While one steps aside, those it steps aside for do not."""
    if priority is None:
        priority = _CURRENT_REQUEST_PRIORITY.get()
    return active_sd_requests > 0 and not (_cards_lent_from is not None and priority >= _cards_lent_from)


def cards_busy_with() -> str | None:
    """What language models wait for right now: "picture", "song" or nothing."""
    return (_cards_make or "picture") if active_sd_requests > 0 and _cards_lent_from is None else None


async def _unless_somebody_speaks(making):
    """The result of ``making``, or _SomebodySpeaks as soon as a voice needs the cards."""
    work, ear = asyncio.ensure_future(making), asyncio.ensure_future(_voice_heard.wait())
    try:
        await asyncio.wait({work, ear}, return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            return work.result()
    finally:
        ear.cancel()
        if not work.done():
            work.cancel()
            await asyncio.wait({work})
    raise _SomebodySpeaks


async def _to_the_end(doing):
    """Loading or leaving a model is never broken off halfway: a cancelled request waits for it, then ends."""
    work = asyncio.ensure_future(doing)
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            with suppress(asyncio.CancelledError):
                await asyncio.wait({work})
        if not work.cancelled() and work.exception():
            logger.warning("While a request ended: %r", work.exception())
        raise


async def _give_the_cards_back(leave) -> None:
    async with backend_swap_lock:
        await leave()


async def _lend_the_cards(leave, lowest: int, needed) -> None:
    """Give the cards to requests from this priority on for as long as ``needed()`` says.

    The caller keeps its turn among the pictures.
    """
    global _cards_lent_from
    await _to_the_end(_give_the_cards_back(leave))
    try:
        async with active_sd_requests_lock:
            _cards_lent_from = lowest
            active_sd_requests_lock.notify_all()
        while needed():
            await asyncio.sleep(min(0.5, VOICE_QUIET_S))
    finally:
        _cards_lent_from = None


async def _let_them_speak(leave) -> None:
    """Give the cards to the voices until the house is quiet."""
    global _last_voice_at
    _last_voice_at = time.monotonic()
    await _lend_the_cards(
        leave,
        PRIORITY_HIGH,
        lambda: _voices_waiting > 0 or time.monotonic() - _last_voice_at < VOICE_QUIET_S,
    )


async def let_people_go_first() -> None:
    """Before a picture or song starts: whoever waited for the one before it gets an answer now.

    An answer often needs several steps with short breaks between them, so the cards stay lent until
    nobody was heard for a moment. After ``PEOPLE_TURN_S`` the picture has its turn all the same.
    """
    global _last_person_at
    if not _people_waiting:
        return
    logger.info("Somebody waits for an answer: they go before the next picture or song.")
    begun = _last_person_at = time.monotonic()

    def needed() -> bool:
        global _last_person_at
        now = time.monotonic()
        if _people_waiting > 0 or sum(active_requests.values()) > 0:
            _last_person_at = now
        return now - _last_person_at < VOICE_QUIET_S and now - begun < PEOPLE_TURN_S

    await _lend_the_cards(_leave_picture_server, PRIORITY_LOW + 1, needed)


async def make_on_the_cards(prepare, make, leave, what="picture"):
    """See ``_make_on_the_cards``; meanwhile ``cards_busy_with()`` says ``what`` is made."""
    global _cards_make
    _cards_make = what
    try:
        return await _make_on_the_cards(prepare, make, leave)
    finally:
        _cards_make = None


async def _make_on_the_cards(prepare, make, leave):
    """``make()`` with the cards to itself. A voice may interrupt it: ``leave()``, listen, ``prepare()``, again.

    The caller has put its model on the cards for the first try.
    """
    global _home_model_gave_way
    _home_model_gave_way = True
    for _break in range(VOICE_BREAKS):
        try:
            made = await _unless_somebody_speaks(make())
            note_inference_activity()  # the quiet before the home model comes back starts now
            return made
        except _SomebodySpeaks:
            logger.info("Somebody speaks: the picture or song steps aside and is made again afterwards.")
            await _let_them_speak(leave)
            await _to_the_end(prepare())
        except asyncio.CancelledError:
            break
    else:
        with suppress(asyncio.CancelledError):
            return await make()
    # Closing the connection does not stop the engine: it would draw on, minutes long, for nobody.
    logger.info("Nobody waits for the picture or song any more: it is stopped.")
    await _to_the_end(_give_the_cards_back(leave))
    raise asyncio.CancelledError


async def _leave_picture_server() -> None:
    global active_sd_model
    async with vram_monitoring_lock:
        if active_sd_model is None:
            return
    await _unload_sd_now()
    async with vram_monitoring_lock:
        active_sd_model = None


def _picture_break_left() -> float:
    """Seconds this request should still leave the picture model alone; 0 for anyone a person waits for."""
    if active_sd_model is None or _CURRENT_REQUEST_PRIORITY.get() > PRIORITY_LOW:
        return 0.0
    return max(0.0, _last_picture_at + PICTURE_KEEP_S - time.monotonic())


async def ensure_sd_unloaded(engine: str | None = None, waiting_for: str | None = None):
    """Unloads the Stable Diffusion model to free up VRAM for LLM usage.

    ``waiting_for`` is the model the caller is queued for. A picture about to unload
    that model must not wait for this caller, which is itself waiting for the picture.

    Waits for in-flight image jobs *before* taking ``backend_swap_lock`` so an
    active generation (which claimed ``active_sd_requests`` then awaits that
    lock inside ``ensure_sd_model_loaded``) cannot deadlock against this path.
    Also runs on the ensure_model early-return so LLM and SD never co-resident
    on the 8 GB card (shared VRAM starves the Qwen VAE decode).
    """
    if PROXY_CO_RESIDENT_SD:
        return
    if engine is not None and not await engines_share_a_card(engine, SD_ENGINE):
        return  # The picture model lives on another card and takes nothing from this one.
    global _voices_waiting, _last_voice_at, _people_waiting, _last_person_at
    if _is_voice():
        _last_voice_at = time.monotonic()
    if _is_person():
        _last_person_at = time.monotonic()
    while True:
        while active_sd_requests == 0 and _picture_break_left() > 0:
            async with _not_blocking_a_swap(waiting_for):
                await asyncio.sleep(min(1.0, _picture_break_left()))
        if _pictures_hold_the_cards():
            if _is_voice():
                _voices_waiting += 1
                _voice_heard.set()
            if _is_person():
                _people_waiting += 1
            try:
                async with _not_blocking_a_swap(waiting_for), active_sd_requests_lock:
                    while _pictures_hold_the_cards():
                        logger.info("Active Stable Diffusion requests in progress, waiting before LLM load...")
                        await active_sd_requests_lock.wait()
            finally:
                if _is_person():
                    _last_person_at = time.monotonic()
                    _people_waiting -= 1
                if _is_voice():
                    _last_voice_at = time.monotonic()
                    _voices_waiting -= 1
                    if not _voices_waiting:
                        _voice_heard.clear()
            continue  # The picture that just ended may have another one coming; look at the break again.

        async with backend_swap_lock:
            async with active_sd_requests_lock:
                if _pictures_hold_the_cards():
                    continue  # New image job slipped in; drop the lock and retry.
            async with vram_monitoring_lock:
                sd_active = active_sd_model is not None
            if sd_active:
                try:
                    await _unload_sd_now()
                except Exception as e:
                    logger.error(f"Failed to unload Stable Diffusion model: {e}")
            return


# Recognised online model provider prefixes - never route these to llama.cpp.
_ONLINE_MODEL_PREFIXES = (
    "openrouter:",
    "huggingface:",
    "hf:",
    "cloudflare:",
    "opencode_zen:",
    "opencode:",
    "groq:",
    "orcarouter:",
    "gemini:",
    "claude:",
    "codex:",
    "deepseek:",
    "pi:",
    "openai:",
    "custom:",
)


def _is_online_model(model_name: str) -> bool:
    if not model_name:
        return False
    clean = model_name.strip().lower()
    return any(clean.startswith(p) for p in _ONLINE_MODEL_PREFIXES)


def _online_model_rejection(model_name: str) -> JSONResponse | None:
    if not _is_online_model(model_name):
        return None
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": f"'{model_name}' is an online provider model and must bypass local slots.",
                "type": "invalid_request_error",
                "code": "online_model",
            }
        },
    )


class HomeModelOnly(HTTPException):
    """This client may not load another language model than the household's."""


def _refuse_to_displace_the_home_model(model_name: str, engine: str) -> None:
    """Background clients may use the household's model, never push it off the cards.

    Curator's own rules said so six times over, and each time something it had left behind (a session its
    agent service resumed after a restart) still asked for another model. While that one was loaded, every
    voice assistant waited. The rule holds here whoever asks and why. Vision has an engine of its own.
    """
    if not HOME_MODEL or engine == ENGINE_VISION or _CURRENT_CLIENT_HOST.get() not in HOME_MODEL_ONLY_CLIENTS:
        return
    if with_default_tag(model_name) != with_default_tag(HOME_MODEL):
        raise HomeModelOnly(
            status_code=403,
            detail=(
                f"'{model_name}' would push the household's model off the graphics cards. Background work may use "
                f"'{HOME_MODEL}' (PROXY_HOME_MODEL_ONLY_CLIENTS)."
            ),
        )


async def ensure_model(
    model_name: str,
    options: dict | None = None,
    skip_swap: bool = False,
    *,
    priority: int | None = None,
):
    effective_priority = _CURRENT_REQUEST_PRIORITY.get() if priority is None else priority
    # Online models are handled by the benchmark/web layer directly via the
    # online_providers module.  If one of their identifiers somehow reaches the
    # proxy (e.g. a misconfigured client) we reject it immediately instead of
    # trying to resolve/load it as a local GPU model.
    if _is_online_model(model_name):
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{model_name}' is an online provider model and cannot be loaded "
                "by the local inference server. Use the Alpaca web dashboard or the "
                "online_providers module to query it directly."
            ),
        )

    model_name = with_default_tag(model_name)
    begin_model_request(model_name)

    if _CURRENT_REQUEST_IS_INFERENCE.get():
        await _benchmark_gate()

    # Lock-free check for loaded/healthy or loading models to prevent lock starvation
    engine: str | None = None
    backend_model: str | None = None
    try:
        resolved = await resolve_router_model(model_name, reload=True)
        backend_model = resolved["backend_model"]
        engine = resolved.get("engine", ENGINE_MAIN)
        entry = resolved["entry"]
        status = router_entry_status(entry)
        _refuse_to_displace_the_home_model(model_name, engine)

        if status == "loaded" and await _is_healthy_for_engine(backend_model, engine):
            # A picture model on the same card must go first: the two do not fit
            # together (its decode step runs out of memory beside a loaded LLM).
            # A model that runs on the processor takes no card: a camera check ended a picture that way.
            if engine_uses_gpu(engine):
                await ensure_sd_unloaded(engine, waiting_for=backend_model)
            mark_model_loaded(model_name)
            await record_model_loaded(model_name)
            return {
                "model_name": model_name,
                "backend_model": backend_model,
                "manifest_path": resolved["manifest_path"],
                "manifest": resolved["manifest"],
            }

        if status == "loading":
            logger.info(f"Model {backend_model} is currently loading. Waiting for load to finish...")
            for _ in range(120):
                await asyncio.sleep(1.0)
                try:
                    resolved = await resolve_router_model(model_name, reload=True)
                    backend_model = resolved["backend_model"]
                    entry = resolved["entry"]
                    if router_entry_status(entry) == "loaded" and await _is_healthy_for_engine(backend_model, engine):
                        logger.info(f"Model {backend_model} finished loading successfully.")
                        mark_model_loaded(model_name)
                        await record_model_loaded(model_name)
                        return {
                            "model_name": model_name,
                            "backend_model": backend_model,
                            "manifest_path": resolved["manifest_path"],
                            "manifest": resolved["manifest"],
                        }
                except Exception as poll_exc:
                    logger.warning(f"Error polling model loading status: {poll_exc}")
    except HomeModelOnly:
        raise
    except Exception as e:
        logger.warning(f"Lock-free status check failed: {e}")

    while True:
        await ensure_sd_unloaded(engine, waiting_for=backend_model)
        try:
            return await _load_in_turn(model_name, options, skip_swap, effective_priority, engine)
        except _PictureCameFirst:
            logger.info(f"A picture was asked for just before {model_name} could load; the picture goes first.")


class _PictureCameFirst(Exception):
    """A picture claimed the cards between the check and the load."""


async def _load_in_turn(model_name, options, skip_swap, effective_priority, engine):
    """Load a model, one at a time, unless a picture claimed the cards in the meantime."""
    # Track that this request is waiting to acquire router_model_lock so a peer
    # currently holding router_model_lock for a model swap does not deadlock
    # waiting for our own queued_requests count to drop to zero.
    _wait_backend: str | None = None
    try:
        _pre = await resolve_router_model(model_name, reload=False)
        _wait_backend = _pre.get("backend_model")
    except Exception:
        _wait_backend = None
    if _wait_backend:
        _waiting_for_router_lock[_wait_backend] = _waiting_for_router_lock.get(_wait_backend, 0) + 1
    try:
        # Inside the try: a caller that hangs up right here must not leave the count one too high.
        if _wait_backend:
            await _notify_active_lock_safe()
        async with router_model_lock:
            if _wait_backend:
                _waiting_for_router_lock[_wait_backend] = max(0, _waiting_for_router_lock.get(_wait_backend, 0) - 1)
                _wait_backend = None
            in_the_way = _pictures_hold_the_cards(effective_priority) and not PROXY_CO_RESIDENT_SD
            if in_the_way and (engine is None or await engines_share_a_card(engine, SD_ENGINE)):
                raise _PictureCameFirst
            mark_model_loading(model_name)
            resolved = await resolve_router_model(model_name, reload=True)
            backend_model = resolved["backend_model"]

            async with active_requests_lock:
                _track_active(backend_model, 1)
            try:
                return await _ensure_model_impl(model_name, options, resolved, skip_swap, priority=effective_priority)
            finally:
                _release_active_slot_sync(backend_model)
                await _notify_active_lock_safe()
    finally:
        if _wait_backend:
            _waiting_for_router_lock[_wait_backend] = max(0, _waiting_for_router_lock.get(_wait_backend, 0) - 1)
            await _notify_active_lock_safe()


async def _verify_started_load(backend_model: str, resolved: dict | None, meta) -> tuple[bool, bool]:
    """After a router ``load``: wait for it to settle, then return ``(crash_detected, oom_detected)``.

    A crash is the instance exiting while loading or failing its health check; an OOM is a dense
    model that came up with ``n_gpu_layers=0``.
    """
    oom_detected = False
    crash_detected = False
    engine = (resolved or {}).get("engine") or engine_for_backend_model(backend_model)
    if os.getenv("PYTEST_CURRENT_TEST"):
        settled = "unknown"
    else:
        _large_load = is_model_over_9b(backend_model, resolved.get("manifest") if resolved else None)
        settled = await await_load_settled(backend_model, grace=360.0 if _large_load else 120.0)
    if settled in ("failed", "unloaded"):
        crash_detected = True
        logger.warning(f"Crash detected: model {backend_model} exited while loading ({settled}). Triggering recovery.")
    elif settled == "loaded":
        logger.info(f"Model {backend_model} finished loading.")
    elif settled == "loading":
        logger.warning(f"Model {backend_model} is still loading after the grace period; continuing.")

    # Check health for all models to detect startup crashes
    if crash_detected:
        pass
    elif not await _is_healthy_for_engine(backend_model, engine):
        crash_detected = True
        logger.warning(
            f"Crash detected: model {backend_model} is not running or failed after load. Triggering recovery."
        )
    elif not is_model_moe(backend_model, meta) and engine_uses_gpu(engine):
        # For <= 9B models on a GPU engine, if it's running, we also check if it OOM'ed to CPU (n_gpu_layers=0).
        # CPU-only engines intentionally load at n_gpu_layers=0, so that check would report a false OOM.
        try:
            if client_httpx is None:
                logger.debug("client_httpx not initialized; skipping OOM check")
                oom_detected = False
            else:
                # Query the child process's props directly inside the llama-server container
                props = await get_child_model_props(backend_model, engine=engine)
                actual_gpu_layers = props.get("n_gpu_layers", -1)
                if actual_gpu_layers == 0:
                    oom_detected = True
                    logger.warning(
                        f"OOM detected: model {backend_model} loaded with n_gpu_layers=0 "
                        f"(expected -1). Triggering OOM recovery."
                    )
        except Exception:
            logger.exception("OOM detection failed")
            oom_detected = False

    return crash_detected, oom_detected


async def _wait_release_for_engine(
    engine: str,
    backend_models: list[str],
    before_used_mib: int | None,
    timeout: float | None = None,
) -> bool:
    """Wait for a swap's memory without changing main-engine call shapes."""
    if engine == ENGINE_MAIN:
        if timeout is None:
            return await wait_for_models_released(backend_models, before_used_mib)
        return await wait_for_models_released(backend_models, before_used_mib, timeout=timeout)
    if timeout is None:
        return await wait_for_models_released(backend_models, before_used_mib, engine=engine)
    return await wait_for_models_released(backend_models, before_used_mib, timeout=timeout, engine=engine)


#: Models about to leave the cards, and until when that is believed. From the moment their last
#: request is done nobody else is let in: a queued request that slipped through made the engine
#: load the model again, on top of the picture the cards were cleared for (2026-12-24).
_leaving_the_cards: dict[str, float] = {}
LEAVING_BELIEVED_S = 60.0


def _is_leaving_the_cards(backend_model: str) -> bool:
    return _leaving_the_cards.get(backend_model, 0.0) > time.monotonic()


async def _wait_for_requests_to_finish(other_id: str, priority: int) -> bool:
    """Wait for active and blocking queued requests on a model about to be unloaded, then close its door.

    Returns False when the wait timed out; the caller still forces the unload,
    matching the original swap behaviour.
    """
    try:
        return await _requests_finished(other_id, priority)
    finally:
        # No await between the last request's end and this line.
        _leaving_the_cards[other_id] = time.monotonic() + LEAVING_BELIEVED_S


async def _requests_finished(other_id: str, priority: int) -> bool:
    if crashed_models.get(other_id, False):
        # A crashed model is dead; waiting on its requests would block forever.
        return True
    async with active_requests_lock:
        deadline = asyncio.get_event_loop().time() + 180.0  # 180s max wait
        while active_requests.get(other_id, 0) > 0 or _queued_blocking_swap(other_id, priority) > 0:
            remaining = deadline - asyncio.get_event_loop().time()
            eff_q = _queued_blocking_swap(other_id, priority)
            if remaining <= 0:
                logger.warning(
                    f"Timeout waiting for {active_requests.get(other_id, 0)} active / {eff_q} queued requests "
                    f"on {other_id} to finish. Forcing unload."
                )
                return False
            logger.info(
                f"Waiting for {active_requests.get(other_id, 0)} active / {eff_q} queued requests on {other_id} "
                f"to finish before unloading ({remaining:.0f}s remaining)."
            )
            try:
                await asyncio.wait_for(active_requests_lock.wait(), timeout=remaining)
            except TimeoutError:
                eff_q = _queued_blocking_swap(other_id, priority)
                if active_requests.get(other_id, 0) > 0 or eff_q > 0:
                    logger.warning(
                        f"Timeout waiting for {active_requests.get(other_id, 0)} active / {eff_q} queued "
                        f"requests on {other_id} to finish. Forcing unload."
                    )
                    return False
    return True


async def _other_engine_loaded_models(engine: str) -> list:
    """Loaded models on the *other GPU engines*, without gating this engine.

    A direct short-timeout probe is used instead of ``fetch_router_models``: that
    helper waits for a missing server, which would make a main request sit behind
    an unavailable Prism container. An unreadable engine simply has no models to
    evict from this caller's point of view. CPU-only engines never probe a GPU
    engine and are never probed by one: the vision model coexists with the one
    GPU resident model instead of swapping it out.

    Each returned entry carries a private ``_engine`` key naming the engine it
    came from; callers that supply their own entries without that key keep the
    historical single-peer behaviour.
    """
    if not engine_uses_gpu(engine) or client_httpx is None:
        return []
    peers = [e for e in gpu_engines() if e != engine and await engines_share_a_card(engine, e)]
    if not peers:
        return []
    result: list = []
    for other_engine in peers:
        try:
            resp = await asyncio.wait_for(
                client_httpx.get(router_models_url_for_engine(other_engine), timeout=httpx.Timeout(2.0)),
                timeout=5.0,
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("data") or []
            result.extend(
                dict(entry, _engine=other_engine)
                for entry in data
                if router_entry_status(entry) in ("loaded", "loading")
            )
        except Exception as exc:
            logger.debug(f"No loaded models readable from the {other_engine} engine: {exc}")
    return result


async def _ensure_model_impl(
    model_name: str,
    options: dict | None = None,
    resolved: dict | None = None,
    skip_swap: bool = False,
    *,
    priority: int = PRIORITY_NORMAL,
):
    global _vision_choice_made
    engine = (resolved or {}).get("engine") or engine_for_backend_model(
        str((resolved or {}).get("backend_model") or model_name)
    )
    # Only vision-language models may have their GPU placement/quality settings
    # rewritten at runtime (VISION_GPU_MODE). For every other model the persisted
    # profile is the only authority; a runtime override silently misloads it.
    may_use_safe_settings = runtime_gpu_override_allowed(engine)
    if skip_swap:
        # During mid-stream crash recovery, don't try to load the crashed model.
        # Another model may be loaded (user's current session) and MAX_LOADED_MODELS
        # may prevent loading the crashed model anyway. Just ensure the server is
        # running - the crashed model will autoload naturally when needed.
        logger.info(
            f"Mid-stream crash recovery: ensuring llama-server is running "
            f"(model {public_model_name(model_name)} will autoload naturally)."
        )
        await _wait_or_restart_engine(engine, timeout=60.0)
        backend = resolved["backend_model"] if resolved else model_name
        return {
            "model_name": model_name,
            "backend_model": backend,
            "manifest_path": None,
            "manifest": None,
        }
    if resolved is None:
        resolved = await resolve_router_model(model_name, reload=True)
    backend_model = resolved["backend_model"]
    router_models = resolved["router_models"]
    entry = resolved["entry"]

    # auto mode decides which preset to load THIS time. A model already on the
    # GPU keeps its variant; GPU engines always take priority for the card.
    if engine == ENGINE_VISION:
        _vision_choice_made = True
    if engine == ENGINE_VISION and vision_gpu_mode() == "auto":
        variant, reason = await _choose_vision_variant(backend_model, engine, entry)
        if variant == "gpu":
            _vision_gpu_residents.add(backend_model)
            _vision_gpu_sections[backend_model] = GPU_VARIANT_SUFFIX
        else:
            forget_vision_variant(backend_model)
        logger.info(f"Vision load {backend_model}: {variant} ({reason})")
    elif engine == ENGINE_VISION:
        variant = "gpu" if vision_gpu_mode() == "gpu" else "cpu"
        if variant == "gpu":
            _vision_gpu_residents.add(backend_model)
            _vision_gpu_sections[backend_model] = GPU_VARIANT_SUFFIX
        else:
            forget_vision_variant(backend_model)
    else:
        variant = "cpu"

    # Read n-gpu-layers preset from this engine's models.ini if available,
    # otherwise default to -1. An auto-mode GPU vision load uses the hidden
    # ``@gpu`` twin section but keeps the public model id.
    n_gpu_layers_preset = -1
    ini_path = os.path.join(router_dir_for_engine(engine), "models.ini")
    if os.path.exists(ini_path):
        try:
            import configparser

            config = configparser.ConfigParser()
            config.read(ini_path)
            section = vision_variant_section(config, backend_model, engine, variant)
            if config.has_section(section):
                sec = config[section]
                if "n-gpu-layers" in sec:
                    n_gpu_layers_preset = int(sec["n-gpu-layers"])
        except Exception as e:
            logger.warning(f"Failed to read n-gpu-layers preset from models.ini: {e}")

    # Models this call asked the router to unload, and whether their memory came back before
    # the load below started. An OOM in a load that overlapped a release is the swap's fault,
    # not the new model's, and must not feed its crash/step-down/safe-settings state.
    swapped_out: list[str] = []
    release_incomplete = False
    vram_before_swap: int | None = None
    if MAX_LOADED_MODELS == 1 and not skip_swap:
        # One GPU holds one model, so a load on a GPU engine must first evict a
        # resident model from a *different GPU engine*. A vision model loaded on
        # the GPU is a normal peer in both directions; a vision model on the CPU
        # section stays outside the rule and never swaps with a GPU resident.
        # The probe is deliberately short: an unavailable peer has nothing
        # loaded and must not gate this engine's requests.
        peer_models = await _other_engine_loaded_models(engine)
        same_engine_resident = any(
            o.get("id") != backend_model and router_entry_status(o) in ("loaded", "loading") for o in router_models
        )
        if engine_uses_gpu(engine) and (peer_models or same_engine_resident):
            # Preserve the historical call shape for main (tests patch this
            # helper with a zero-argument scripted fake).
            vram_before_swap = (
                await _get_gpu_vram_used_mib()
                if engine == ENGINE_MAIN
                else await _get_gpu_vram_used_mib(engine=engine)
            )
        for other in (peer_models if engine_uses_gpu(engine) else []):
            other_id = other.get("id")
            if not other_id or other_id == backend_model:
                continue
            # An injected peer entry (tests) may predate the per-engine marker.
            other_engine = other.get("_engine") or next(
                (e for e in gpu_engines() if e != engine), ENGINE_MAIN
            )
            # An engine kept on the CPU never holds GPU memory: even a stale
            # or hand-injected peer entry must never make a GPU load evict it.
            if not engine_uses_gpu(other_engine):
                continue
            # A peer that is still loading holds its engine's VRAM; wait for
            # that load to settle before evicting it.
            peer_status = router_entry_status(other)
            if peer_status == "loading":
                peer_status = await await_load_settled(
                    other_id, 360.0 if is_model_over_9b(other_id) else 120.0
                )
            if peer_status not in ("loaded", "loading"):
                continue
            await _wait_for_requests_to_finish(other_id, priority)
            logger.info(
                f"Unloading backend model {other_id} from the {other_engine} engine before loading {backend_model}"
            )
            _slot_capacity_cache.pop(other_id, None)
            try:
                await post_router_model_action("unload", other_id, engine=other_engine)
                await record_model_unloaded_by_backend_id(other_id)
                swapped_out.append(other_id)
            except RouterManagementUnsupported:
                logger.warning("Router unload endpoint unavailable; relying on router autoload behavior.")
                break
            except HTTPException as exc:
                # A peer that just went away cannot hold this engine's VRAM.
                logger.warning(f"Could not unload {other_id} from the {other_engine} engine: {exc.detail}")
            except httpx.HTTPStatusError as exc:
                if is_ignorable_router_unload_error(exc) or not await router_model_is_still_resident(
                    other_id, other_engine
                ):
                    logger.info(f"Router ignored unload for {other_id}: {exc}")
                    await record_model_unloaded_by_backend_id(other_id)
                    swapped_out.append(other_id)
                    continue
                raise
        for other in router_models:
            other_id = other.get("id")
            other_status = router_entry_status(other)
            if other_id != backend_model and other_status in ("loaded", "loading"):
                # A peer that is still loading holds the slot and its VRAM;
                # wait for that load to settle before evicting it, otherwise
                # the new load starts while the old one still holds VRAM.
                if other_status == "loading":
                    other_status = await await_load_settled(
                        other_id, 360.0 if is_model_over_9b(other_id) else 120.0
                    )
                if other_status in ("loaded", "loading"):
                    # Skip active request wait for crashed models - they're dead and
                    # need to be force-unloaded immediately (not wait forever)
                    await _wait_for_requests_to_finish(other_id, priority)

                    logger.info(f"Unloading backend model {other_id} before loading {backend_model}")
                    _slot_capacity_cache.pop(other_id, None)
                    try:
                        await post_router_model_action("unload", other_id)
                        await record_model_unloaded_by_backend_id(other_id)
                        swapped_out.append(other_id)
                    except RouterManagementUnsupported:
                        logger.warning("Router unload endpoint unavailable; relying on router autoload behavior.")
                        break
                    except httpx.HTTPStatusError as exc:
                        if is_ignorable_router_unload_error(exc) or not await router_model_is_still_resident(other_id, engine):
                            logger.info(f"Router ignored unload for {other_id}: {exc}")
                            await record_model_unloaded_by_backend_id(other_id)
                            swapped_out.append(other_id)
                            continue
                        raise
        if swapped_out:
            logger.info(f"Waiting for {', '.join(swapped_out)} to release GPU memory before loading {backend_model}")
            release_incomplete = not await _wait_release_for_engine(engine, swapped_out, vram_before_swap)

    # If already loading, wait transparently for it to finish loading
    status = router_entry_status(entry)
    if status == "loading":
        # Scale the load grace by model size: large (>=9b) models take much
        # longer to map weights into VRAM. The old flat 120s cap force-unloaded
        # 35b models mid-load, producing a reload/thrash loop.
        _large = is_model_over_9b(backend_model, resolved.get("manifest") if resolved else None)
        _load_grace = 360 if _large else 120
        logger.info(
            f"Model {backend_model} is currently loading "
            f"(large={_large}, grace={_load_grace}s). Waiting for load to finish..."
        )
        for _ in range(_load_grace):
            await asyncio.sleep(1.0)
            try:
                resolved = await resolve_router_model(model_name, reload=True)
                entry = resolved["entry"]
                st_now = router_entry_status(entry)
                if st_now == "loaded":
                    logger.info(f"Model {backend_model} finished loading successfully.")
                    status = "loaded"
                    break
                if st_now != "loading":
                    status = st_now
                    break
            except Exception as poll_exc:
                logger.warning(f"Error polling model loading status: {poll_exc}")
        if status == "loading":
            # Only skip force-unload if OTHER requests (beyond ensure_model's own
            # temporary active count of 1) are actively using this backend.
            other_active = max(0, active_requests.get(backend_model, 0) - 1)
            if other_active > 0:
                logger.info(
                    f"Model {backend_model} still loading after {_load_grace}s with {other_active} other active request(s); skipping force-unload."
                )
                return {
                    "model_name": model_name,
                    "backend_model": backend_model,
                    "manifest_path": resolved.get("manifest_path"),
                    "manifest": resolved.get("manifest"),
                }
            # Grace period elapsed with no other active request and still not
            # loaded. Treat as a stuck load and force a reload.
            logger.warning(
                f"Model {backend_model} did not finish loading after {_load_grace}s. Force-unloading and retrying..."
            )
            _slot_capacity_cache.pop(backend_model, None)
            forget_vision_variant(backend_model)
            with suppress(Exception):
                await post_router_model_action("unload", backend_model)
            await asyncio.sleep(2.0)
            resolved = await resolve_router_model(model_name, reload=True)
            entry = resolved["entry"]
            backend_model = resolved["backend_model"]
            status = router_entry_status(entry)

    # If already loaded, verify health and skip load entirely if healthy
    if status == "loaded":
        if await _is_healthy_for_engine(backend_model, engine):
            logger.info(
                f"Model {backend_model} already loaded (status=loaded) and active health check passed, proceeding."
            )
            mark_model_loaded(model_name)
            await record_model_loaded(model_name)
            return {
                "model_name": model_name,
                "backend_model": backend_model,
                "manifest_path": resolved["manifest_path"],
                "manifest": resolved["manifest"],
            }
        else:
            other_active = max(0, active_requests.get(backend_model, 0) - 1)
            if other_active > 0:
                logger.warning(
                    f"Model {backend_model} health probe failed while {other_active} other active request(s) are "
                    f"in flight; skipping llama-server restart so active jobs are not killed."
                )
                mark_model_loaded(model_name)
                await record_model_loaded(model_name)
                return {
                    "model_name": model_name,
                    "backend_model": backend_model,
                    "manifest_path": resolved["manifest_path"],
                    "manifest": resolved["manifest"],
                }
            logger.warning(
                f"Model {backend_model} is marked as loaded, but active health check failed! Triggering restart and reload recovery..."
            )
            await _restart_engine(engine)
            if not await _wait_or_restart_engine(engine, timeout=60.0):
                raise HTTPException(status_code=502, detail="Failed to restore llama-server after child crash")
            status = "unloaded"

    # Need to load - attempt load with optimized parameters
    logger.info(f"Loading backend model {backend_model} for {public_model_name(model_name)}")

    # Optimization: Pass n_ctx and other flags to the load call if provided in options
    load_payload = {"model": backend_model}
    if options:
        n_ctx = options.get("num_ctx") or options.get("n_ctx")
        if n_ctx:
            load_payload["n_ctx"] = int(n_ctx)
            logger.info(f"Setting n_ctx={n_ctx} for model load.")

    # Use configured n-gpu-layers preset
    load_payload["n_gpu_layers"] = n_gpu_layers_preset
    load_payload["use_mmap"] = True

    # Resolve GGUF path and read metadata to dynamically determine capabilities without hardcoding
    model_path = None
    if entry and entry.get("path"):
        model_path = entry.get("path")
    elif backend_model:
        bm_filename = backend_model if backend_model.endswith(".gguf") else (backend_model + ".gguf")
        model_path = os.path.join(router_dir_for_engine(engine), bm_filename)

    meta = None
    if model_path and os.path.exists(model_path):
        try:
            meta = _read_gguf_metadata(model_path)
        except Exception as e:
            logger.warning(f"Failed to read GGUF metadata at {model_path}: {e}")

    if meta:
        is_moe = _is_moe(meta)
        flash_attn_supported = _supports_flash_attn(meta)
        load_payload["flash_attn"] = flash_attn_supported

        # MTP (multi-token prediction) heads live INSIDE the GGUF as tensors
        # named blk.NN.nextn.*. Detect them directly so DENSE models with MTP
        # heads (not just MoE) also get speculative decoding. MTP requires a
        # single pipeline, so force n_parallel=1 when enabled.
        mtp_supported = (
            backend_model not in MTP_INCOMPATIBLE_MODELS
            and bool(model_path)
            and os.path.exists(model_path)
            and _gguf_has_mtp_heads(model_path)
        )
        if mtp_supported:
            load_payload["spec_type"] = "draft-mtp"
            load_payload["spec_draft_n_max"] = 3
            load_payload["n_parallel"] = 1
            _write_ini_model_setting(backend_model, "spec-type", "draft-mtp", engine=engine, section_suffix=vision_variant_suffix(backend_model))
            _write_ini_model_setting(backend_model, "spec-draft-n-max", "3", engine=engine, section_suffix=vision_variant_suffix(backend_model))
            _write_ini_model_setting(backend_model, "parallel", "1", engine=engine, section_suffix=vision_variant_suffix(backend_model))
            logger.info(
                f"Detected MTP heads in {backend_model} GGUF. Enabling speculative decoding (n_parallel forced to 1)."
            )
        else:
            load_payload["spec_type"] = "none"
            load_payload["spec_draft_n_max"] = 0
            if is_moe:
                logger.info(f"Model {backend_model} is marked as MTP incompatible. Disabling speculative decoding.")
            else:
                logger.info(f"No MTP heads detected in {backend_model}. Disabling speculative decoding.")
    else:
        # Fallback when GGUF file is not found (e.g. in unit tests)
        load_payload["flash_attn"] = True
        if backend_model in MTP_INCOMPATIBLE_MODELS:
            load_payload["spec_type"] = "none"
            load_payload["spec_draft_n_max"] = 0
            logger.info(f"Model {backend_model} is marked as MTP incompatible. Disabling speculative decoding.")

    if may_use_safe_settings and backend_model in SAFE_SETTINGS_MODELS:
        if backend_model in SAFE_SETTINGS_CAP_APPLIED:
            # It ran with the small settings once: give it its own again. When it runs out of
            # memory after all it is marked anew, and starts small anew.
            SAFE_SETTINGS_CAP_APPLIED.discard(backend_model)
            SAFE_SETTINGS_MODELS.discard(backend_model)
            save_safe_settings_models()
            logger.info(f"Model {backend_model} gets its normal settings back after one load with safe settings.")
        else:
            SAFE_SETTINGS_CAP_APPLIED.add(backend_model)
            load_payload["flash_attn"] = False
            load_payload["n_ctx"] = 8192
            # One slot: every extra slot is more compute and KV memory, so "safe" means one.
            load_payload["n_parallel"] = 1
            logger.info(
                f"Model {backend_model} is marked for safe settings. Disabling flash attention, capping n_ctx to 8192, "
                "one slot; the next load tries its normal settings."
            )

    # Cap concurrent inference slots to 2 for large models to prevent multiple
    # simultaneous full-context prefills from exhausting host DRAM. Small models
    # can use auto (typically 4) since their KV cache footprint is minimal.
    # MTP speculative decoding requires a single pipeline (n_parallel=1), so
    # never override that.
    # A cap only ever lowers the slot count: a model's own `parallel` (e.g. a
    # profile sets 1) and safe settings' one slot win over it. It used to set 2
    # outright and so raised them.
    if load_payload.get("spec_type") != "draft-mtp" and is_model_over_9b(model_name, resolved.get("manifest")):
        wanted = [2]
        own = _read_ini_section_setting(backend_model, "parallel", engine=engine).strip()
        if own.isdigit() and int(own) > 0:
            wanted.append(int(own))
        if isinstance(load_payload.get("n_parallel"), int) and load_payload["n_parallel"] > 0:
            wanted.append(load_payload["n_parallel"])
        load_payload["n_parallel"] = min(wanted)
        logger.info(
            f"Model {backend_model} is >9B - n_parallel={load_payload['n_parallel']} (at most 2, to prevent "
            "concurrent prefill OOM while --kv-unified handles unified dynamic context)."
        )

    # Fold in prompt-cache reuse: --cache-reuse N makes llama-server reuse
    # cached KV prefixes via KV shifting when a request re-uses an earlier
    # prompt (big win for benchmark suites that re-run similar prompts).
    # Persist to models.ini so the router passes it at startup. No-op if set.
    # Gated on a real GGUF file so unit tests without a model path don't
    # create phantom sections in the live models.ini.
    if model_path and os.path.exists(model_path):
        _write_ini_model_setting(backend_model, "cache-reuse", "256", engine=engine, section_suffix=vision_variant_suffix(backend_model))

    # Proactive VRAM budgeting for dense models: if the model won't fit in GPU
    # VRAM with the current preset, compute RUNTIME-ONLY overrides (KV cache
    # quantization, then fewer GPU layers). Never touches ctx-size and never
    # persists to models.ini - settings are the user's/benchmark scanner's.
    # Benchmark-verified settings are never budgeted at all.
    # Metadata-driven (no hardcoded model names).
    is_dense = meta is not None and not _is_moe(meta)
    # A CPU-only engine has no GPU VRAM to budget against; runtime KV/layer
    # step-downs would silently misconfigure it. For non-vision models, runtime
    # GPU-placement overrides are a bug: the persisted n-gpu-layers preset is
    # the only authority. Only VL models (engine=vision) may switch between
    # CPU and GPU at runtime.
    if (
        engine_uses_gpu(engine)
        and is_dense
        and model_path
        and os.path.exists(model_path)
        and runtime_gpu_override_allowed(engine)
    ):
        if _is_bench_verified(backend_model):
            logger.info(
                f"Skipping VRAM budgeting for {backend_model}: benchmark-verified settings present in models.ini."
            )
        else:
            available_vram = await _get_available_vram_mib(engine)
            if available_vram is not None:
                eff_ctx = int(
                    load_payload.get("n_ctx")
                    or _read_ini_model_setting(backend_model, "ctx-size", "32768", engine=engine)
                )
                eff_cache = _read_ini_model_setting(backend_model, "cache-type-k", "f16", engine=engine)
                budget = _budget_dense_model_vram(
                    model_path, meta, eff_ctx, eff_cache, 2, available_vram, n_gpu_layers_preset
                )
                if budget:
                    ngl_override = int(budget.get("n-gpu-layers", 0))
                    cache_k = budget.get("cache-type-k", eff_cache)
                    if ngl_override != n_gpu_layers_preset or (cache_k or "f16") != (eff_cache or "f16"):
                        load_payload["n_gpu_layers"] = ngl_override
                        load_payload["cache_type_k"] = cache_k
                        load_payload["cache_type_v"] = budget.get("cache-type-v", cache_k)
                        # ctx-size intentionally untouched (never 64K -> 8K).
                        logger.info(
                            f"VRAM budget (runtime-only, not persisted): n_gpu_layers={n_gpu_layers_preset}→{ngl_override}, "
                            f"cache={cache_k}, ctx stays {eff_ctx}"
                        )
                        _record_vram_downgrade(backend_model, budget, n_gpu_layers_preset)

    try:
        try:
            await post_router_model_action("load", load_payload)
        except (httpx.RequestError, httpx.HTTPStatusError) as overlap_exc:
            if not release_incomplete:
                raise
            # Refused while the swapped-out model still held its memory: not this model's
            # fault, so no MTP/safe-settings escalation. Wait for the release, retry once; a
            # second failure (card now free) goes through the normal handling below.
            release_incomplete = False
            logger.warning(
                f"Load of {backend_model} failed while {', '.join(swapped_out)} was still releasing GPU "
                f"memory ({overlap_exc}); not counted against this model. Waiting for the release and retrying once."
            )
            await _wait_release_for_engine(engine, [*swapped_out, backend_model], vram_before_swap)
            await post_router_model_action("load", load_payload)
    except RouterManagementUnsupported:
        logger.warning("Router load endpoint unavailable; relying on request-time model autoload.")
        await record_model_loaded(model_name)
        return {
            "model_name": model_name,
            "backend_model": backend_model,
            "manifest_path": resolved["manifest_path"],
            "manifest": resolved["manifest"],
        }
    except (httpx.RequestError, httpx.HTTPStatusError) as exc:
        if not engine_uses_gpu(engine):
            # CPU-only engines have no GPU crash ladder: no VRAM step-downs, no
            # MTP/safe-settings escalation and no engine restart. A 400 "already
            # running" is still success; any other failure is surfaced unchanged.
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 400:
                try:
                    payload = exc.response.json()
                    msg = str(payload.get("error", {}).get("message", "")) if isinstance(payload, dict) else ""
                except Exception:
                    msg = exc.response.text
                if "already running" in msg.lower() or "model is already running" in msg.lower():
                    logger.info(f"Model {backend_model} already loaded (detected via 400), proceeding.")
                    mark_model_loaded(model_name)
                    await record_model_loaded(model_name)
                    return {
                        "model_name": model_name,
                        "backend_model": backend_model,
                        "manifest_path": resolved["manifest_path"],
                        "manifest": resolved["manifest"],
                    }
            raise
        # Skip changing settings for MoE models, but allow for dense models
        is_moe = is_model_moe(backend_model, meta) or is_model_over_9b(
            model_name, resolved.get("manifest") if resolved else None
        )
        if is_moe:
            logger.warning(
                f"Failed to load MoE model {backend_model} "
                f"with original settings: {exc}. Performing clean "
                "restart of llama-server and retrying..."
            )
            await _restart_engine(engine)
            if await _wait_or_restart_engine(engine, timeout=60.0):
                # Re-resolve and retry load once with original settings
                resolved = await resolve_router_model(model_name, reload=True)
                backend_model = resolved["backend_model"]
                entry = resolved["entry"]

                status = router_entry_status(entry)
                if status == "loading":
                    logger.info(f"Model {backend_model} is loading after restart. Waiting for load to finish...")
                    for _ in range(120):
                        await asyncio.sleep(1.0)
                        try:
                            resolved = await resolve_router_model(model_name, reload=True)
                            entry = resolved["entry"]
                            if router_entry_status(entry) == "loaded":
                                logger.info(f"Model {backend_model} finished loading successfully.")
                                status = "loaded"
                                break
                        except Exception as poll_exc:
                            logger.warning(f"Error polling model loading status: {poll_exc}")
                    else:
                        logger.warning(f"Model {backend_model} did not finish loading after 120s.")

                if status == "loaded":
                    logger.info(f"Model {backend_model} successfully loaded on recovery restart.")
                    mark_model_loaded(model_name)
                    await record_model_loaded(model_name)
                    return {
                        "model_name": model_name,
                        "backend_model": backend_model,
                        "manifest_path": resolved["manifest_path"],
                        "manifest": resolved["manifest"],
                    }

                try:
                    await post_router_model_action("load", load_payload)
                    logger.info(f"Model {backend_model} successfully loaded after clean restart.")
                    mark_model_loaded(model_name)
                    await record_model_loaded(model_name)
                    return {
                        "model_name": model_name,
                        "backend_model": backend_model,
                        "manifest_path": resolved["manifest_path"],
                        "manifest": resolved["manifest"],
                    }
                except Exception as retry_exc:
                    logger.error(f"Failed to load MoE model even after clean restart: {retry_exc}")
                    raise
            raise

        # Tier 1: Check if speculative decoding (MTP) was enabled and caused the crash
        if load_payload.get("spec_type") != "none":
            logger.warning(
                f"Failed to load model {backend_model} with default options: {exc}. "
                "Retrying without speculative decoding (MTP)..."
            )
            MTP_INCOMPATIBLE_MODELS.add(backend_model)
            save_mtp_incompatible_models()

            # Wait for llama-server to recover/restart
            logger.info("Waiting for llama-server to restart...")
            await asyncio.sleep(2.0)
            if await _wait_or_restart_engine(engine, timeout=60.0):
                # Re-resolve router model to get updated status and entry
                resolved = await resolve_router_model(model_name, reload=True)
                backend_model = resolved["backend_model"]

                # Re-construct payload with MTP disabled (applying safe settings if registered)
                load_payload = {"model": backend_model}
                if options:
                    n_ctx = options.get("num_ctx") or options.get("n_ctx")
                    if n_ctx:
                        load_payload["n_ctx"] = int(n_ctx)
                load_payload["n_gpu_layers"] = n_gpu_layers_preset
                load_payload["use_mmap"] = True
                load_payload["flash_attn"] = True
                load_payload["spec_type"] = "none"
                load_payload["spec_draft_n_max"] = 0

                if may_use_safe_settings and backend_model in SAFE_SETTINGS_MODELS:
                    load_payload["flash_attn"] = False
                    if "n_ctx" not in load_payload:
                        load_payload["n_ctx"] = 8192

                logger.info(f"Retrying load of {backend_model} with spec_type='none'...")
                try:
                    await post_router_model_action("load", load_payload)
                    logger.info(f"Model {backend_model} loaded successfully after disabling speculative decoding.")
                    mark_model_loaded(model_name)
                    await record_model_loaded(model_name)
                    return {
                        "model_name": model_name,
                        "backend_model": backend_model,
                        "manifest_path": resolved["manifest_path"],
                        "manifest": resolved["manifest"],
                    }
                except (httpx.RequestError, httpx.HTTPStatusError) as retry_exc:
                    # Escalation Tier 2: Failed even without MTP -> Apply Safe Settings!
                    is_moe = is_model_moe(backend_model, meta) or is_model_over_9b(
                        model_name, resolved.get("manifest") if resolved else None
                    )
                    if is_moe:
                        logger.info(f"Model {model_name} is an MoE model. Skipping Safe Settings escalation.")
                        raise
                    if not may_use_safe_settings:
                        # Safe Settings rewrite the model's quality settings (flash attention
                        # off, n_ctx capped to 8192) at runtime. That is only allowed for VL
                        # models; for every other model the persisted profile is the only
                        # authority, so surface the failure instead of degrading it.
                        logger.critical(
                            f"Model {backend_model} failed to load with its persisted settings "
                            f"(n-gpu-layers={n_gpu_layers_preset}) and runtime safe-settings overrides "
                            f"are disabled for non-VL models. Reduce the model's n-gpu-layers/ctx-size "
                            f"or free VRAM, then retry."
                        )
                        await _raise_load_failure_for_engine(engine, model_name, backend_model, str(retry_exc))
                    if backend_model not in SAFE_SETTINGS_MODELS:
                        logger.warning(
                            f"Failed to load model {backend_model} even without speculative decoding: {retry_exc}. "
                            "Escalating to Safe Settings (disabling flash attention, capping n_ctx to 8192)..."
                        )
                        SAFE_SETTINGS_MODELS.add(backend_model)
                        save_safe_settings_models()

                        # Wait for llama-server to recover/restart
                        logger.info("Waiting for llama-server to restart...")
                        await asyncio.sleep(2.0)
                        if await _wait_or_restart_engine(engine, timeout=60.0):
                            resolved = await resolve_router_model(model_name, reload=True)
                            backend_model = resolved["backend_model"]

                            load_payload = {"model": backend_model}

                            if options:
                                n_ctx = options.get("num_ctx") or options.get("n_ctx")
                                if n_ctx:
                                    load_payload["n_ctx"] = int(n_ctx)
                            load_payload["n_gpu_layers"] = n_gpu_layers_preset
                            load_payload["use_mmap"] = True
                            load_payload["flash_attn"] = False
                            if "n_ctx" not in load_payload:
                                load_payload["n_ctx"] = 8192
                            load_payload["spec_type"] = "none"
                            load_payload["spec_draft_n_max"] = 0

                            logger.info(f"Retrying load of {backend_model} with Safe Settings...")
                            try:
                                await post_router_model_action("load", load_payload)
                                logger.info(f"Model {backend_model} loaded successfully with Safe Settings.")
                                mark_model_loaded(model_name)
                                await record_model_loaded(model_name)
                                return {
                                    "model_name": model_name,
                                    "backend_model": backend_model,
                                    "manifest_path": resolved["manifest_path"],
                                    "manifest": resolved["manifest"],
                                }
                            except Exception as safe_exc:
                                logger.error(f"Failed to load model even with Safe Settings: {safe_exc}")
                                raise
                    raise
            else:
                logger.error("llama-server did not recover/restart in time.")
                raise

        # Tier 2: If we already disabled MTP but load failed, escalate directly to Safe Settings
        elif backend_model not in SAFE_SETTINGS_MODELS:
            is_moe = is_model_moe(backend_model, meta) or is_model_over_9b(
                model_name, resolved.get("manifest") if resolved else None
            )
            if is_moe:
                logger.info(f"Model {model_name} is an MoE model. Skipping Safe Settings escalation.")
                raise
            if not may_use_safe_settings:
                logger.critical(
                    f"Model {backend_model} failed to load under spec_type='none' with its persisted "
                    f"settings (n-gpu-layers={n_gpu_layers_preset}); runtime safe-settings overrides are "
                    f"disabled for non-VL models. Reduce the model's n-gpu-layers/ctx-size or free VRAM, "
                    f"then retry."
                )
                await _raise_load_failure_for_engine(engine, model_name, backend_model, str(exc))
            logger.warning(
                f"Failed to load model {backend_model} under spec_type='none': {exc}. "
                "Escalating to Safe Settings (disabling flash attention, capping n_ctx to 8192)..."
            )
            SAFE_SETTINGS_MODELS.add(backend_model)
            save_safe_settings_models()

            # Wait for llama-server to recover/restart
            logger.info("Waiting for llama-server to restart...")
            await asyncio.sleep(2.0)
            if await _wait_or_restart_engine(engine, timeout=60.0):
                resolved = await resolve_router_model(model_name, reload=True)
                backend_model = resolved["backend_model"]

                load_payload = {"model": backend_model}

                if options:
                    n_ctx = options.get("num_ctx") or options.get("n_ctx")
                    if n_ctx:
                        load_payload["n_ctx"] = int(n_ctx)
                load_payload["n_gpu_layers"] = n_gpu_layers_preset
                load_payload["use_mmap"] = True
                load_payload["flash_attn"] = False
                if "n_ctx" not in load_payload:
                    load_payload["n_ctx"] = 8192
                load_payload["spec_type"] = "none"
                load_payload["spec_draft_n_max"] = 0

                logger.info(f"Retrying load of {backend_model} with Safe Settings...")
                try:
                    await post_router_model_action("load", load_payload)
                    logger.info(f"Model {backend_model} loaded successfully with Safe Settings.")
                    mark_model_loaded(model_name)
                    await record_model_loaded(model_name)
                    return {
                        "model_name": model_name,
                        "backend_model": backend_model,
                        "manifest_path": resolved["manifest_path"],
                        "manifest": resolved["manifest"],
                    }
                except Exception as safe_exc:
                    logger.error(f"Failed to load model even with Safe Settings: {safe_exc}")
                    raise

        # Harmful errors: if it's HTTPStatusError 400 "already running", ignore it
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 400:
            try:
                payload = exc.response.json()
                msg = str(payload.get("error", {}).get("message", "")) if isinstance(payload, dict) else ""
            except Exception:
                msg = exc.response.text
            if "already running" in msg.lower() or "model is already running" in msg.lower():
                logger.info(f"Model {backend_model} already loaded (detected via 400), proceeding.")
                mark_model_loaded(model_name)
                await record_model_loaded(model_name)
                return {
                    "model_name": model_name,
                    "backend_model": backend_model,
                    "manifest_path": resolved["manifest_path"],
                    "manifest": resolved["manifest"],
                }
        raise

    # Load succeeded - check for OOM or startup crash (post-load verification)
    preset_info = get_model_preset_info(backend_model, engine=engine)
    logger.info(f"Model {backend_model} load started{preset_info}. Waiting for it to finish (OOM/crash check)...")
    crash_detected, oom_detected = await _verify_started_load(backend_model, resolved, meta)

    if (oom_detected or crash_detected) and release_incomplete:
        # This load started while the model swapped out above was still giving its memory back
        # (the release wait timed out), so the OOM says nothing about this model's settings.
        # Do not mark it crashed, step its VRAM down or put it on safe settings: wait for the
        # release to finish and try the same load once more. Only a failure with the card
        # otherwise free goes on to the crash recovery below.
        release_incomplete = False
        logger.warning(
            f"Load of {backend_model} failed while {', '.join(swapped_out)} was still releasing GPU memory; "
            "not counted as a crash of this model. Waiting for the release and retrying once."
        )
        forget_vision_variant(backend_model)
        with suppress(Exception):
            await post_router_model_action("unload", backend_model)
        await _wait_release_for_engine(engine, [*swapped_out, backend_model], vram_before_swap)
        try:
            await post_router_model_action("load", load_payload)
            crash_detected, oom_detected = await _verify_started_load(backend_model, resolved, meta)
        except (httpx.RequestError, httpx.HTTPStatusError) as overlap_retry_exc:
            logger.warning(f"Retried load of {backend_model} after the release failed: {overlap_retry_exc}")
            crash_detected = True
        if not (crash_detected or oom_detected):
            logger.info(f"Model {backend_model} loaded on the retry once the previous model had released.")

    if oom_detected or crash_detected:
        if not engine_uses_gpu(engine):
            # CPU-only engine: no VRAM budget, step-downs, safe-settings or
            # MTP marks. A clean engine restart and one retry with the original
            # settings is the whole recovery ladder here.
            logger.warning(
                f"Model {backend_model} failed to settle on the CPU-only {engine_label(engine)}; "
                "retrying once after an engine restart without changing settings."
            )
            forget_vision_variant(backend_model)
            with suppress(Exception):
                await post_router_model_action("unload", backend_model)
            await _restart_engine(engine)
            if not await _wait_or_restart_engine(engine, timeout=60.0):
                raise RuntimeError(f"{engine_label(engine)} did not recover after a load failure.")
            resolved = await resolve_router_model(model_name, reload=True)
            backend_model = resolved["backend_model"]
            await post_router_model_action("load", {"model": backend_model})
            mark_model_loaded(model_name)
            await record_model_loaded(model_name)
            return {
                "model_name": model_name,
                "backend_model": backend_model,
                "manifest_path": resolved["manifest_path"],
                "manifest": resolved["manifest"],
            }
        try:
            # Mark model as crashed so other models don't try to unload it (prevents deadlock)
            crashed_models[backend_model] = True
            logger.info(f"Model {backend_model} marked as crashed. Other models will skip unload wait.")
            # Clear active requests for this model - the requests are dead (server crashed)
            # and need to be retried, not waited on forever
            async with active_requests_lock:
                active_requests[backend_model] = 0
                _slot_capacity_cache.pop(backend_model, None)
                _notify_slot_waiters(backend_model)
                active_requests_lock.notify_all()
                logger.info(f"Cleared active_requests for crashed model {backend_model}")

            logger.info(f"Recovery: unloading {backend_model} and restarting llama-server to release GPU memory...")
            forget_vision_variant(backend_model)
            with suppress(Exception):
                await post_router_model_action("unload", backend_model)

            # Before restarting, compute RUNTIME-ONLY VRAM-safe overrides.
            # The router only reads n_gpu_layers from the INI at startup, but we
            # deliberately do NOT persist: the retried load goes through
            # ensure_model, which applies the budget to the load payload.
            # Benchmark-verified settings are never budgeted.
            is_moe = is_model_moe(backend_model, meta) or is_model_over_9b(
                model_name, resolved.get("manifest") if resolved else None
            )
            # Only vision models may have their GPU placement overridden at
            # runtime; for all others the persisted preset is the only authority.
            can_override = runtime_gpu_override_allowed(engine)
            if not is_moe and can_override and model_path and os.path.exists(model_path) and meta:
                if _is_bench_verified(backend_model):
                    logger.info(
                        f"Skipping VRAM budgeting for {backend_model}: benchmark-verified settings present in models.ini."
                    )
                else:
                    available_vram = await _get_available_vram_mib(engine)
                    if available_vram is not None:
                        eff_ctx = int(_read_ini_model_setting(backend_model, "ctx-size", "32768", engine=engine))
                        eff_cache = _read_ini_model_setting(backend_model, "cache-type-k", "f16", engine=engine)
                        budget = _budget_dense_model_vram(
                            model_path, meta, eff_ctx, eff_cache, 2, available_vram, n_gpu_layers_preset
                        )
                        if budget:
                            _record_vram_downgrade(backend_model, budget, n_gpu_layers_preset)
                            n_gpu_layers_preset = int(budget.get("n-gpu-layers", n_gpu_layers_preset))

            # Incorporate Telemetry & Auto-Tuning suggestions to prevent recurring memory exhaustion.
            # NOTE: n-gpu-layers is intentionally excluded here - it is already computed above
            # using live VRAM state and GGUF metadata, which is more accurate than heuristics.
            _ANALYZER_SKIP_KEYS = {"n-gpu-layers"}
            try:
                from analyzer import analyze_telemetry

                analysis = analyze_telemetry(backend_model, performance_first=True)
                if analysis.get("recommendations"):
                    applied = {}
                    for key, val in analysis["recommendations"].items():
                        if key in _ANALYZER_SKIP_KEYS:
                            logger.debug(f"Auto-tuning: skipping '{key}' (managed by VRAM budget logic)")
                            continue
                        _write_ini_model_setting(backend_model, key, val, engine=engine, section_suffix=vision_variant_suffix(backend_model))
                        applied[key] = val
                    if applied:
                        logger.info(f"Auto-tuning recovery applied configurations: {applied}")
            except Exception as auto_err:
                logger.warning(f"Auto-tuning engine failed during recovery: {auto_err}")

            # Force restart of llama-server to guarantee GPU memory release
            # and pick up any INI overrides written above
            await _restart_engine(engine)

            logger.info("Waiting for llama-server to become responsive after restart...")
            if not await _wait_or_restart_engine(engine, timeout=60.0):
                raise RuntimeError("llama-server did not recover after OOM/crash unload.")

            # Re-resolve and retry loading
            resolved = await resolve_router_model(model_name, reload=True)
            backend_model = resolved["backend_model"]

            # Skip changing settings for MoE models, but allow for dense models
            is_moe = is_model_moe(backend_model, meta) or is_model_over_9b(
                model_name, resolved.get("manifest") if resolved else None
            )
            if is_moe:
                logger.info(f"Retrying load of MoE model {backend_model} with original settings...")
                load_payload = {"model": backend_model}
                if options:
                    n_ctx = options.get("num_ctx") or options.get("n_ctx")
                    if n_ctx:
                        load_payload["n_ctx"] = int(n_ctx)
                await post_router_model_action("load", load_payload)
                logger.info(f"Model {backend_model} successfully loaded with original settings after clean restart.")
            else:
                # Tiered recovery/escalation for <= 9B models
                if oom_detected:
                    if runtime_gpu_override_allowed(engine):
                        # OOM recovery for VL models: the VRAM budget above
                        # already wrote the best-fitting ngl/ctx/cache ladder
                        # to models.ini and updated n_gpu_layers_preset. Fall
                        # back to that budgeted value (never 0 unless the
                        # ladder genuinely had nowhere to go), with CPU safety
                        # settings as a last resort.
                        safe_ngl = n_gpu_layers_preset if n_gpu_layers_preset >= 0 else 0
                        logger.warning(
                            f"Model {backend_model} OOM'ed. Falling back to budgeted "
                            f"CPU settings (n_gpu_layers={safe_ngl})..."
                        )
                        load_payload = {"model": backend_model}
                        load_payload["n_parallel"] = 1  # a safe or OOM-safe load uses one slot
                        if options:
                            n_ctx = options.get("num_ctx") or options.get("n_ctx")
                            if n_ctx:
                                load_payload["n_ctx"] = int(n_ctx)
                        load_payload["n_gpu_layers"] = safe_ngl
                        load_payload["n_thread"] = 8
                        load_payload["n_batch"] = 256
                        load_payload["n_ubatch"] = 512
                        load_payload["use_mmap"] = True
                        load_payload["flash_attn"] = False
                        load_payload["spec_type"] = "none"
                        load_payload["spec_draft_n_max"] = 0

                        logger.info(f"Retrying load of {backend_model} with OOM-safe settings...")
                        await post_router_model_action("load", load_payload)
                        logger.info(f"Model {backend_model} loaded successfully with OOM-safe settings.")
                    else:
                        # Non-VL models: runtime GPU placement overrides are a
                        # bug. The card has already been freed by the restart
                        # above, so retry ONCE with the model's own persisted
                        # settings. If it still OOMs, fail loudly: silently
                        # loading it on the CPU (or with fewer layers) would
                        # misconfigure a model the user tuned deliberately.
                        logger.critical(
                            f"Model {backend_model} OOM'ed on GPU engine {engine}. "
                            f"Runtime n_gpu_layers overrides are disabled for non-VL models "
                            f"(persisted n-gpu-layers={n_gpu_layers_preset}). Retrying once with the "
                            f"model's own settings; if it fails again, reduce the model's n-gpu-layers "
                            f"or free VRAM."
                        )
                        retry_payload = {"model": backend_model}
                        if options:
                            n_ctx = options.get("num_ctx") or options.get("n_ctx")
                            if n_ctx:
                                retry_payload["n_ctx"] = int(n_ctx)
                        retry_payload["n_gpu_layers"] = n_gpu_layers_preset
                        retry_payload["use_mmap"] = True
                        retry_payload["spec_type"] = "none"
                        retry_payload["spec_draft_n_max"] = 0
                        logger.info(f"Retrying load of {backend_model} with its own settings...")
                        await post_router_model_action("load", retry_payload)
                        retry_crash, retry_oom = await _verify_started_load(backend_model, resolved, meta)
                        if retry_crash or retry_oom:
                            await _raise_load_failure_for_engine(
                                engine,
                                model_name,
                                backend_model,
                                f"Out of memory with the model's own settings "
                                f"(n-gpu-layers={n_gpu_layers_preset}). Runtime GPU-placement "
                                f"overrides are disabled for non-VL models: lower the model's "
                                f"n-gpu-layers or free VRAM.",
                            )
                        logger.info(f"Model {backend_model} loaded with its own settings after the card was freed.")
                else:
                    # crash_detected: Check if speculative decoding (MTP) was active and caused the crash
                    if load_payload.get("spec_type") != "none":
                        logger.warning(
                            f"Model {backend_model} failed load with MTP enabled. "
                            "Retrying without speculative decoding (MTP)..."
                        )
                        MTP_INCOMPATIBLE_MODELS.add(backend_model)
                        save_mtp_incompatible_models()

                        load_payload = {"model": backend_model}

                        if options:
                            n_ctx = options.get("num_ctx") or options.get("n_ctx")
                            if n_ctx:
                                load_payload["n_ctx"] = int(n_ctx)
                        load_payload["n_gpu_layers"] = n_gpu_layers_preset
                        load_payload["use_mmap"] = True
                        load_payload["flash_attn"] = True
                        load_payload["spec_type"] = "none"
                        load_payload["spec_draft_n_max"] = 0

                        if may_use_safe_settings and backend_model in SAFE_SETTINGS_MODELS:
                            load_payload["flash_attn"] = False
                            if "n_ctx" not in load_payload:
                                load_payload["n_ctx"] = 8192

                        logger.info(f"Retrying load of {backend_model} with spec_type='none'...")
                        await post_router_model_action("load", load_payload)
                        logger.info(f"Model {backend_model} loaded successfully after disabling speculative decoding.")
                    # If MTP is already disabled, check if we can escalate to Safe Settings
                    elif not may_use_safe_settings:
                        # Non-VL: no runtime quality/ctx rewrite and no silent CPU
                        # fallback. Fail loudly instead of misconfiguring a model
                        # the user tuned deliberately.
                        await _raise_load_failure_for_engine(
                            engine,
                            model_name,
                            backend_model,
                            f"Model crashed with its own settings (n-gpu-layers={n_gpu_layers_preset}). "
                            f"Runtime quality/placement overrides are disabled for non-VL models: "
                            f"reduce the model's n-gpu-layers/ctx-size or free VRAM.",
                        )
                    elif backend_model not in SAFE_SETTINGS_MODELS:
                        logger.warning(
                            f"Failed to load model {backend_model} even without speculative decoding. "
                            "Escalating to Safe Settings (disabling flash attention, capping n_ctx to 8192)..."
                        )
                        SAFE_SETTINGS_MODELS.add(backend_model)
                        save_safe_settings_models()

                        load_payload = {"model": backend_model}

                        load_payload["n_parallel"] = 1  # a safe or OOM-safe load uses one slot
                        if options:
                            n_ctx = options.get("num_ctx") or options.get("n_ctx")
                            if n_ctx:
                                load_payload["n_ctx"] = int(n_ctx)
                        load_payload["n_gpu_layers"] = n_gpu_layers_preset
                        load_payload["use_mmap"] = True
                        load_payload["flash_attn"] = False
                        if "n_ctx" not in load_payload:
                            load_payload["n_ctx"] = 8192
                        load_payload["spec_type"] = "none"
                        load_payload["spec_draft_n_max"] = 0

                        logger.info(f"Retrying load of {backend_model} with Safe Settings...")
                        await post_router_model_action("load", load_payload)
                        logger.info(f"Model {backend_model} loaded successfully with Safe Settings.")
                    # If already using Safe Settings, fall back to OOM-safe settings (n_gpu_layers=0).
                    # Vision-only: a non-VL model reaching this point failed loudly above.
                    else:
                        logger.warning(
                            f"Model {backend_model} failed even with Safe Settings. "
                            "Falling back to OOM-safe CPU settings (n_gpu_layers=0)..."
                        )
                        load_payload = {"model": backend_model}
                        load_payload["n_parallel"] = 1  # a safe or OOM-safe load uses one slot
                        if options:
                            n_ctx = options.get("num_ctx") or options.get("n_ctx")
                            if n_ctx:
                                load_payload["n_ctx"] = int(n_ctx)
                        load_payload["n_gpu_layers"] = 0
                        load_payload["n_thread"] = 8
                        load_payload["n_batch"] = 256
                        load_payload["n_ubatch"] = 512
                        load_payload["use_mmap"] = True
                        load_payload["flash_attn"] = False
                        load_payload["spec_type"] = "none"
                        load_payload["spec_draft_n_max"] = 0

                        logger.info(f"Retrying load of {backend_model} with OOM-safe settings...")
                        await post_router_model_action("load", load_payload)
                        logger.info(f"Model {backend_model} loaded successfully with OOM-safe settings.")
        except Exception as recovery_err:
            logger.error(f"Recovery failed for {model_name}: {recovery_err}. Raising.")
            try:
                failed_config = {
                    "model": backend_model,
                    "cache-type-k": _read_ini_model_setting(backend_model, "cache-type-k", "f16", engine=engine),
                    "cache-type-v": _read_ini_model_setting(backend_model, "cache-type-v", "f16", engine=engine),
                    "n-gpu-layers": str(
                        _read_ini_model_setting(backend_model, "n-gpu-layers", "-1", engine=engine)
                    ),
                    "ctx-size": str(_read_ini_model_setting(backend_model, "ctx-size", "4096", engine=engine)),
                    "timestamp": time.time(),
                }
                failed_configs_file = os.path.join("data", "failed_configs.json")
                failed_list = []
                if os.path.exists(failed_configs_file):
                    try:
                        with open(failed_configs_file) as f:
                            failed_list = json.load(f)
                            if not isinstance(failed_list, list):
                                failed_list = []
                    except Exception:
                        pass
                if not any(
                    f.get("model") == failed_config["model"]
                    and f.get("cache-type-k") == failed_config["cache-type-k"]
                    and f.get("cache-type-v") == failed_config["cache-type-v"]
                    and f.get("n-gpu-layers") == failed_config["n-gpu-layers"]
                    and f.get("ctx-size") == failed_config["ctx-size"]
                    for f in failed_list
                ):
                    failed_list.append(failed_config)
                    failed_list = failed_list[-50:]
                    os.makedirs("data", exist_ok=True)
                    with open(failed_configs_file, "w") as f:
                        json.dump(failed_list, f, indent=2)
                    logger.info(f"Recorded failed model configuration in failed_configs.json: {failed_config}")
            except Exception as rec_err:
                logger.warning(f"Failed to record failed configuration: {rec_err}")
            await _raise_load_failure_for_engine(engine, model_name, backend_model, str(recovery_err))
        await record_model_loaded(model_name)
        return {
            "model_name": model_name,
            "backend_model": backend_model,
            "manifest_path": resolved["manifest_path"],
            "manifest": resolved["manifest"],
        }

    # Mark as loaded on successful load
    mark_model_loaded(model_name)
    await record_model_loaded(model_name)
    return {
        "model_name": model_name,
        "backend_model": backend_model,
        "manifest_path": resolved["manifest_path"],
        "manifest": resolved["manifest"],
    }


def _other_model_work(backend_model: str, model_name: str | None) -> str | None:
    """Name another model that is loading, running or has requests waiting, else None.

    The card holds one model. A request queued for a model that was swapped out
    must not swap it straight back while the model that replaced it still has
    work: on 2026-11-23 a coding agent's waiter reloaded kat-coder five seconds
    after Guardian's vision model loaded, before Guardian's queued request ran,
    and the household's request waited behind the agent.
    """
    own_public = public_model_name(model_name) if model_name else None
    for public in list(model_loading):
        if public != own_public:
            return public
    for bm, n in list(active_requests.items()):
        if bm != backend_model and n > 0:
            return bm
    for bm, n in list(queued_requests.items()):
        if bm != backend_model and n > 0:
            return bm
    for bm, heap in list(_slot_waiters.items()):
        if bm != backend_model and any(not item[2] for item in heap):
            return bm
    return None


def _other_work_priority(other: str) -> int:
    """The highest priority of the work ``_other_model_work`` found on another model.

    A model that is only loading (named by its public name) has no request here to
    read a priority from, so it counts as normal.
    """
    top = None
    with _inflight_lock:
        for entry in _inflight_by_backend.get(other, {}).values():
            if not entry.is_prompt_keeper:
                top = entry.priority if top is None else max(top, entry.priority)
    for item in _slot_waiters.get(other, []):
        # item: [-priority, seq, cancelled, is_prompt_keeper, event]
        if not item[2] and not item[3]:
            top = -item[0] if top is None else max(top, -item[0])
    return PRIORITY_NORMAL if top is None else top


def _other_model_running(other: str) -> bool:
    """Whether another model is loading or has a request running right now (not just queued)."""
    for public, info in list(model_loading.items()):
        if other in (public, (info or {}).get("backend_model")):
            return True
    return active_requests.get(other, 0) > 0


#: How long a request that outranks another model's work waits for that model's running
#: request before swapping back anyway (its queued requests are not waited for).
SWAP_BACK_HIGH_DEFER_S = float(os.getenv("PROXY_SWAP_BACK_HIGH_DEFER_S", "20"))

#: How long a waiter defers reloading its swapped-out model to another model's work
#: before reloading anyway (so two models can never wait on each other forever).
SWAP_BACK_DEFER_S = float(os.getenv("PROXY_SWAP_BACK_DEFER_S", "300"))


async def wait_for_slot(
    backend_model: str,
    timeout: float = 120.0,
    *,
    model_name: str | None = None,
    options: dict | None = None,
    reloads: int = 3,
    priority: int = PRIORITY_NORMAL,
    queued_backend: str | None = None,
    reservation: dict[str, Any] | None = None,
    is_prompt_keeper: bool = False,
    is_disconnected: Any = None,
    reconcile_interval: float = 3.0,
    reconcile_grace: float = 5.0,
    request_id: str | None = None,
    request_source: str = "unknown",
) -> bool:
    """Queue a request in priority-FIFO order until a slot on ``backend_model`` is free.

    Model-aware, stampede-proof admission:
    * Waiters for ``backend_model`` form a per-model priority-FIFO min-heap
      (``(priority, arrival_seq)``). Higher-priority traffic (voice/interactive)
      jumps ahead of normal and low-priority (coding/trainer/benchmark/keeper)
      requests; ties break strictly FIFO.
    * **Only the head waiter** polls ``llama-server``'s ``/slots?model=`` endpoint,
      eliminating polling storms under bursts.
    * Slot availability combines ``llama-server``'s reported free slots with the
      proxy's own local ``active_requests[backend_model]`` count:
      ``effective_free = min(server_free, max(0, server_total - in_flight))``.
    * When ``reservation`` is supplied, the head waiter atomically decrements
      ``queued_requests`` and increments ``active_requests`` **without yielding**
      before returning ``True``, closing the TOCTOU window where N concurrent
      waiters could all observe 1 free slot and stampede ``llama-server``.
    * Prompt-keeper warmups yield immediately if any real request is active or
      waiting.

    ``/slots?model=`` is only polled while the router reports the model loaded: that endpoint
    autoloads the model it names, outside the swap logic, beside whatever else is resident.

    **A dead model does not fail the request; the request stays queued.** If the model's
    instance exits while we wait (the router reports it failed or unloaded) and ``model_name``
    is given, it is reloaded through ``ensure_model`` and the request keeps waiting. Time spent
    reloading does not count against ``timeout`` (that is the queue budget, and a 35B load can
    take most of it); a reload that raises is retried after a back-off. ``reloads`` caps the
    attempts so a model that dies on every load ends in a 503 instead of a crash loop. Without
    ``model_name`` a failed model returns False at once instead of sitting out the timeout.

    Returns True if a slot for ``backend_model`` opened, False on timeout, yield, or dead model.
    """
    if not backend_model:
        # No specific model to scope to; nothing to wait on.
        return True
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    delay = 0.05
    max_delay = 0.5
    attempt = 0
    deferred_s = 0.0
    defer_logged = False
    current_backend = backend_model
    own_queued = 1 if queued_backend else 0
    last_reconcile = loop.time()
    drift_strikes = 0
    queue_meta = {
        "request_id": request_id or "",
        "source": request_source,
        "model": model_name or backend_model,
        "backend": current_backend,
        "priority": priority,
        "queued_at": time.time(),
        "reason": "slot",
    }
    entry = _enqueue_slot_waiter(current_backend, priority, is_prompt_keeper, meta=queue_meta)
    if not is_prompt_keeper:
        # One INFO line per queued request: without it a request that later stalls
        # (or a queue budget that never seems to expire) is invisible in the logs.
        logger.info(
            f"[QUEUE] Waiting for slot on {current_backend} (model={model_name or current_backend}, "
            f"priority={priority_label(priority)}, budget={timeout:.0f}s) | Origin: {request_source}",
            extra={"request_id": request_id or "N/A", "request_source": request_source},
        )

    async def _client_gone() -> bool:
        if is_disconnected is None:
            return False
        try:
            return bool(await is_disconnected())
        except Exception:
            return False

    try:
        while True:
            if await _client_gone():
                logger.info(f"Client disconnected while waiting in queue for {current_backend}; evicting waiter.")
                return False
            if is_prompt_keeper and _has_non_keeper_work(current_backend, own_queued=own_queued):
                logger.info(f"[prompt-keeper] Yielding queued slot wait on {current_backend} to real traffic.")
                return False

            # Wait until this entry is the highest-priority live waiter at the head of the queue.
            while not _is_head_waiter(current_backend, entry):
                if await _client_gone():
                    logger.info(f"Client disconnected while waiting in queue for {current_backend}; evicting waiter.")
                    return False
                if is_prompt_keeper and _has_non_keeper_work(current_backend, own_queued=own_queued):
                    logger.info(f"[prompt-keeper] Yielding queued slot wait on {current_backend} to real traffic.")
                    return False
                remaining = deadline - loop.time()
                if remaining <= 0:
                    logger.warning(
                        f"Timeout waiting in priority queue for {current_backend} after the {timeout:.0f}s queue budget"
                    )
                    return False
                entry[4].clear()
                if _is_head_waiter(current_backend, entry):
                    break
                with suppress(TimeoutError):
                    await asyncio.wait_for(entry[4].wait(), timeout=min(remaining, max_delay))

            # Head waiter fast-path: if we already know this model's slot capacity and
            # local in-flight requests already fill every slot, wait on our wakeup event
            # instead of hammering /slots, but periodically reconcile against real
            # llama-server /slots so a drifted counter can NEVER permanently deadlock
            # the queue.
            cached_cap = _slot_capacity_cache.get(current_backend)
            in_flight = active_requests.get(current_backend, 0)
            if cached_cap is not None and in_flight >= cached_cap:
                # Only a full model costs somebody their work: with a free lane both run side by side.
                if priority >= PRIORITY_HIGH and not is_prompt_keeper:
                    preempt_low_requests(
                        current_backend,
                        for_request_id=request_id or "unknown",
                        for_source=request_source,
                        for_priority=priority,
                    )
                now_loop = loop.time()
                since_admit = time.monotonic() - _last_slot_admit_ts.get(current_backend, 0.0)
                if (now_loop - last_reconcile) >= reconcile_interval and since_admit >= reconcile_grace:
                    last_reconcile = now_loop
                    reconcile_state = await router_model_state(current_backend)
                    if reconcile_state in ("loaded", "unknown"):
                        r_slots = await _fetch_model_slots(current_backend)
                        if r_slots:
                            r_total = len(r_slots)
                            _slot_capacity_cache[current_backend] = r_total
                            r_free = sum(1 for s in r_slots if not s.get("is_processing", False))
                            r_busy = max(0, r_total - r_free)
                            cur_in_flight = active_requests.get(current_backend, 0)
                            cur_since_admit = time.monotonic() - _last_slot_admit_ts.get(current_backend, 0.0)
                            if cur_in_flight > r_busy and cur_since_admit >= reconcile_grace:
                                drift_strikes += 1
                                if drift_strikes >= 2:
                                    logger.warning(
                                        f"[slot-reconcile] Clamped drifted active_requests for {current_backend} "
                                        f"from {cur_in_flight} to server_busy={r_busy} (total={r_total}, free={r_free})"
                                    )
                                    active_requests[current_backend] = r_busy
                                    drift_strikes = 0
                                    _notify_slot_waiters(current_backend)
                                    continue
                            else:
                                drift_strikes = 0
                remaining = deadline - loop.time()
                if remaining <= 0:
                    logger.warning(
                        f"Timeout waiting for slot on {current_backend} after the {timeout:.0f}s queue budget "
                        f"(in_flight={in_flight}/{cached_cap})"
                    )
                    return False
                entry[4].clear()
                if active_requests.get(current_backend, 0) < _slot_capacity_cache.get(current_backend, 0):
                    continue
                with suppress(TimeoutError):
                    await asyncio.wait_for(entry[4].wait(), timeout=min(remaining, max_delay))
                continue
            drift_strikes = 0

            state = await router_model_state(current_backend)
            if _is_leaving_the_cards(current_backend):
                if state in ("loaded", "unknown"):
                    # It still looks loaded, but its place is promised to other work.
                    await asyncio.sleep(0.25)
                    deadline += 0.25
                    continue
                _leaving_the_cards.pop(current_backend, None)
            if state in ("loaded", "unknown"):
                if state == "loaded" and cached_cap is not None and cached_cap > 1 and not is_prompt_keeper:
                    # The proxy admitted fewer requests than there are lanes. The engine answers /slots only
                    # between two steps, so asking would cost up to 2.5 seconds while it reads a long prompt.
                    slots = [{"is_processing": i < in_flight} for i in range(cached_cap)]
                else:
                    slots = await _fetch_model_slots(current_backend)
                if slots:
                    server_total = len(slots)
                    _slot_capacity_cache[current_backend] = server_total
                    server_free = sum(1 for s in slots if not s.get("is_processing", False))
                    if is_prompt_keeper and _has_non_keeper_work(current_backend, own_queued=own_queued):
                        logger.info(f"[prompt-keeper] Yielding slot admission on {current_backend} to real traffic.")
                        return False
                    # If a higher-priority request arrived while we were querying /slots, let it go first!
                    # And if the model was told to leave meanwhile, nobody enters any more.
                    if not _is_head_waiter(current_backend, entry) or _is_leaving_the_cards(current_backend):
                        continue
                    in_flight = active_requests.get(current_backend, 0)
                    effective_free = min(server_free, max(0, server_total - in_flight))
                    if effective_free <= 0 and priority >= PRIORITY_HIGH and not is_prompt_keeper:
                        preempt_low_requests(
                            current_backend,
                            for_request_id=request_id or "unknown",
                            for_source=request_source,
                            for_priority=priority,
                        )
                    if keeps_last_lane_free(server_total, effective_free, priority, is_prompt_keeper):
                        effective_free = 0
                    if effective_free > 0:
                        if (
                            not is_prompt_keeper
                            and priority <= PRIORITY_LOW
                            and _high_pressure_on_backend(current_backend)
                        ):
                            effective_free = 0
                        else:
                            # ATOMIC reservation: no `await` between checking effective_free
                            # and claiming active_requests, eliminating the TOCTOU stampede.
                            if reservation is not None:
                                if queued_backend:
                                    queued_requests[queued_backend] = max(0, queued_requests.get(queued_backend, 0) - 1)
                                _track_active(current_backend, 1)
                                reservation["activated"] = True
                                reservation["backend_model"] = current_backend
                            return True
            elif state == "failed" or (state == "unloaded" and model_name):
                # The router says this backend is gone. Auto mode must stop
                # treating a vision GPU variant as the card's occupant even
                # if the unload happened outside the proxy's own paths.
                forget_vision_variant(current_backend)
                if not model_name:
                    logger.warning(f"Model {current_backend} failed to load; not waiting out the slot timeout.")
                    return False
                busy = _other_model_work(current_backend, model_name)
                # Defer only to work at least as important as this request: a voice question
                # (HIGH) waited behind a phone's photo-scan backlog on the vision model until
                # the household's 180 s voice limit ran out (2026-11-23).
                if busy and priority > _other_work_priority(busy):
                    # Queue politely: let the other model finish the request it is running
                    # (bounded), then swap back without also waiting out its whole queue.
                    if _other_model_running(busy) and deferred_s < SWAP_BACK_HIGH_DEFER_S:
                        if not defer_logged:
                            logger.info(
                                f"Model {current_backend} is {state}; this {priority_label(priority)} request "
                                f"waits for {busy}'s running request (up to {SWAP_BACK_HIGH_DEFER_S:.0f}s), "
                                "then swaps back ahead of its queue."
                            )
                            defer_logged = True
                        pause = min(1.0, max_delay)
                        await asyncio.sleep(pause)
                        deferred_s += pause
                        deadline += pause
                        continue
                    logger.info(
                        f"Model {current_backend} is {state} while {busy} has lower-priority work; "
                        f"this {priority_label(priority)} request swaps back now."
                    )
                    busy = None
                if busy and deferred_s < SWAP_BACK_DEFER_S:
                    if not defer_logged:
                        logger.info(
                            f"Model {current_backend} is {state} while {busy} has work; this request waits "
                            f"for it instead of swapping back (up to {SWAP_BACK_DEFER_S:.0f}s)."
                        )
                        defer_logged = True
                    pause = min(1.0, max_delay)
                    await asyncio.sleep(pause)
                    deferred_s += pause
                    deadline += pause  # waiting for another model's turn is not this request's queue time
                    continue
                defer_logged = False
                if attempt >= reloads:
                    logger.error(f"Model {current_backend} is still {state} after {attempt} reload(s); giving up.")
                    return False
                attempt += 1
                logger.warning(
                    f"Model {current_backend} is {state} while a request waits for a slot; "
                    f"reloading it (attempt {attempt}/{reloads}). The request stays queued."
                )
                _slot_capacity_cache.pop(current_backend, None)
                reload_started = loop.time()
                try:
                    new_backend = (await ensure_model(model_name, options=options))["backend_model"]
                    if new_backend and new_backend != current_backend:
                        entry[2] = True
                        _notify_slot_waiters(current_backend)
                        current_backend = new_backend
                        entry = _enqueue_slot_waiter(
                            current_backend,
                            priority,
                            is_prompt_keeper,
                            meta={**queue_meta, "backend": current_backend},
                        )
                except Exception as exc:
                    logger.error(f"Reload {attempt}/{reloads} of {model_name} failed: {exc}")
                    await asyncio.sleep(min(5.0 * attempt, 15.0))
                deadline += loop.time() - reload_started
                delay = 0.05
                continue

            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning(f"Timeout waiting for slot on {current_backend} after the {timeout:.0f}s queue budget")
                return False
            entry[4].clear()
            sleep_for = min(delay, remaining)
            try:
                await asyncio.wait_for(entry[4].wait(), timeout=sleep_for)
                delay = 0.05
            except TimeoutError:
                delay = min(delay * 1.5, max_delay)
    finally:
        # Purely synchronous cleanup: immune to asyncio.CancelledError on client disconnect.
        entry[2] = True
        _notify_slot_waiters(current_backend)


SLOTS_CACHE_DIR = os.getenv("SLOTS_CACHE_DIR", "/slots-cache")
# Each engine writes checkpoints into its OWN /slots-cache mount: the Prism
# container has ./.slots-cache-prism mounted there, and the CPU-only vision
# server ./.slots-cache-vision, never the main server's dir. The proxy must
# read and prune the same directory the engine wrote to, or a checkpoint is
# never restored and never deleted. The proxy sees them under distinct paths.
PRISM_SLOTS_CACHE_DIR = os.getenv("PRISM_SLOTS_CACHE_DIR", "/slots-cache-prism")
VISION_SLOTS_CACHE_DIR = os.getenv("VISION_SLOTS_CACHE_DIR", "/slots-cache-vision")
SLOTS_CACHE_DIRS = {
    ENGINE_MAIN: "SLOTS_CACHE_DIR",
    ENGINE_PRISM: "PRISM_SLOTS_CACHE_DIR",
    ENGINE_VISION: "VISION_SLOTS_CACHE_DIR",
}
SLOTS_CACHE_MAX_FILES = 15
SLOTS_CACHE_MAX_BYTES = max(0, int(float(os.getenv("PROXY_SLOTS_CACHE_MAX_GB", "6")) * 1024**3))
SLOTS_CACHE_MIN_FREE_BYTES = max(0, int(float(os.getenv("PROXY_SLOTS_CACHE_MIN_FREE_GB", "10")) * 1024**3))


def slots_cache_dir_for_engine(engine: str) -> str:
    """Directory the engine itself writes its slot checkpoints into."""
    return _engine_global(SLOTS_CACHE_DIRS.get(engine, "SLOTS_CACHE_DIR"), SLOTS_CACHE_DIR)


def get_prefix_hash(model_name: str, messages: list, options: dict | None = None) -> str:
    import hashlib

    if not messages:
        return ""
    payload: dict = {
        "model": model_name,
        "messages": messages,
    }
    if options:
        payload["options"] = options
    serialized = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


async def find_idle_slot(backend_model: str) -> int:
    try:
        async with httpx.AsyncClient(timeout=3.0, transport=router_transport()) as client:
            resp = await client.get(
                f"{engine_url_for_backend_model(backend_model)}/slots",
                params=ask_without_loading(backend_model),
                timeout=3.0,
            )
            if resp.status_code == 200:
                slots = resp.json()
                for slot in slots:
                    if not slot.get("is_processing", False):
                        return slot.get("id") or slot.get("id_slot", 0)
    except Exception as e:
        logger.warning(f"Failed to find idle slot: {e}")
    return 0


async def restore_slot_cache(backend_model: str, prefix_hash: str) -> bool:
    if not prefix_hash:
        return False
    filename = f"conv_{prefix_hash}.bin"
    engine = engine_for_backend_model(backend_model)
    filepath = os.path.join(slots_cache_dir_for_engine(engine), filename)
    if not os.path.exists(filepath):
        return False

    try:
        target_slot_id = await find_idle_slot(backend_model)
        logger.info(f"Restoring KV Cache checkpoint {filename} into slot {target_slot_id}...")
        async with httpx.AsyncClient(timeout=10.0, transport=router_transport()) as client:
            resp = await client.post(
                f"{engine_url_for_engine(engine)}/slots/{target_slot_id}",
                params={"action": "restore"},
                json={"filename": filename, "model": backend_model},
                timeout=10.0,
            )
            if resp.status_code == 200:
                logger.info(f"Successfully restored KV Cache {filename} into slot {target_slot_id}")
                return True
            else:
                logger.warning(f"Failed to restore slot {target_slot_id}: status {resp.status_code} {resp.text}")
    except Exception as e:
        logger.warning(f"Error during slot restore: {e}")
    return False


# The long fixed beginning of a request (system prompt and tools) takes half a minute to read. The
# prompt keeper reads it while the server is quiet and it is saved here, so after a picture, a song
# or another model the first question goes on from the file: 0.6 s instead of 28 s (Dec 2026).

#: Which beginning the shared lane of a model holds. Empty text: some other conversation.
_beginnings_read: dict[str, str] = {}
BEGINNINGS_KEPT = 3
BEGINNINGS_MIN_FREE_BYTES = 1024**3


def beginning_name(backend_model: str, body: dict) -> str:
    """The name of a request's long beginning; empty when it has none worth keeping."""
    messages = body.get("messages") or []
    first = messages[0] if messages and isinstance(messages[0], dict) else {}
    text = first.get("content") if first.get("role") == "system" else None
    if not isinstance(text, str) or len(text) < PROMPT_KEEPER_MIN_CHARS:
        return ""
    import hashlib

    parts = [backend_model, text, *(body.get(key) for key in ("tools", "think", "chat_template_kwargs"))]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


async def _beginning_action(action: str, backend_model: str, name: str) -> bool:
    engine = engine_for_backend_model(backend_model)
    try:
        async with httpx.AsyncClient(timeout=10.0, transport=router_transport()) as client:
            resp = await client.post(
                f"{engine_url_for_engine(engine)}/slots/0",
                params={"action": action},
                json={"filename": f"kept_{name}.bin", "model": backend_model},
            )
        if resp.status_code == 200:
            return True
        logger.warning(f"[beginning] {action} failed: HTTP {resp.status_code} {resp.text[:200]}")
    except Exception as exc:
        logger.warning(f"[beginning] {action} failed: {exc}")
    return False


async def put_beginning_back(backend_model: str, body: dict, request) -> bool:
    """Before a request runs: load its long beginning when the lane holds something else."""
    if not PROMPT_KEEPER or _ran_in_background_lane(request):
        return False
    if _is_bible_source(str(getattr(request.state, "request_source", "") or "")):
        return False  # reads in the other lane
    own = _CURRENT_INFLIGHT.get()
    with _inflight_lock:
        others = [e for e in _inflight_by_backend.get(backend_model, {}).values() if e is not own]
    if any(e.priority != PRIORITY_LOW for e in others):
        return False  # somebody is being answered in that lane
    name = beginning_name(backend_model, body)
    held = _beginnings_read.get(backend_model)
    _beginnings_read[backend_model] = name
    path = os.path.join(slots_cache_dir_for_engine(engine_for_backend_model(backend_model)), f"kept_{name}.bin")
    if not name or held == name or not os.path.exists(path):
        return False
    if not await _beginning_action("restore", backend_model, name):
        return False
    with suppress(OSError):
        os.utime(path)
    logger.info(f"[beginning] {backend_model} goes on from {name}, read earlier")
    return True


async def save_beginning(backend_model: str) -> bool:
    """After the prompt keeper has read one: keep it for when the model comes back to the cards."""
    name = _beginnings_read.get(backend_model)
    folder = slots_cache_dir_for_engine(engine_for_backend_model(backend_model))
    if not name or _slot_capacity_cache.get(backend_model, 1) > 2 or os.path.exists(f"{folder}/kept_{name}.bin"):
        return False
    try:
        if shutil.disk_usage(folder).free < BEGINNINGS_MIN_FREE_BYTES:
            return False
    except OSError:
        return False
    if not await _beginning_action("save", backend_model, name):
        return False
    files = sorted(Path(folder).glob("kept_*.bin"), key=lambda file: file.stat().st_mtime, reverse=True)
    for old in files[BEGINNINGS_KEPT:]:
        with suppress(OSError):
            old.unlink()
    logger.info(f"[beginning] kept {name} of {backend_model}")
    return True


async def find_slot_for_request(backend_model: str, messages: list) -> int:
    try:
        async with httpx.AsyncClient(timeout=3.0, transport=router_transport()) as client:
            resp = await client.get(
                f"{engine_url_for_backend_model(backend_model)}/slots",
                params=ask_without_loading(backend_model),
                timeout=3.0,
            )
            if resp.status_code == 200:
                slots = resp.json()
                best_slot_id = None
                max_matches = -1

                check_texts = [m.get("content", "") for m in messages if m.get("content")]
                check_texts = check_texts[-3:]

                for slot in slots:
                    slot_id = slot.get("id") or slot.get("id_slot", 0)
                    slot_prompt = slot.get("prompt", "")
                    if not slot_prompt:
                        continue

                    matches = 0
                    for text in check_texts:
                        if text in slot_prompt:
                            matches += 1

                    if matches > max_matches and matches > 0:
                        max_matches = matches
                        best_slot_id = slot_id

                if best_slot_id is not None:
                    return best_slot_id
    except Exception as e:
        logger.warning(f"Error finding slot for request: {e}")
    return 0


async def save_slot_cache(backend_model: str, new_prefix_hash: str, slot_id: int) -> bool:
    if not new_prefix_hash:
        return False
    filename = f"conv_{new_prefix_hash}.bin"
    engine = engine_for_backend_model(backend_model)
    cache_dir = slots_cache_dir_for_engine(engine)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        try:
            free_bytes = shutil.disk_usage(cache_dir).free
        except Exception as e:
            logger.warning(f"Skipping KV Cache save {filename}: cannot check free space on {cache_dir}: {e}")
            return False
        if free_bytes < SLOTS_CACHE_MIN_FREE_BYTES:
            logger.warning(
                f"Skipping KV Cache save {filename}: only {free_bytes / 1024**3:.1f} GB free on {cache_dir} "
                f"(need {SLOTS_CACHE_MIN_FREE_BYTES / 1024**3:.0f} GB)"
            )
            return False
        logger.info(f"Saving KV Cache checkpoint {filename} from slot {slot_id}...")
        async with httpx.AsyncClient(timeout=10.0, transport=router_transport()) as client:
            resp = await client.post(
                f"{engine_url_for_engine(engine)}/slots/{slot_id}",
                params={"action": "save"},
                json={"filename": filename, "model": backend_model},
                timeout=10.0,
            )
            if resp.status_code == 200:
                logger.info(f"Successfully saved KV Cache {filename} from slot {slot_id}")
                prune_slots_cache(engine=engine)
                return True
            else:
                logger.warning(f"Failed to save slot {slot_id}: status {resp.status_code} {resp.text}")
    except Exception as e:
        logger.warning(f"Error during slot save: {e}")
    return False


def prune_slots_cache(max_files: int = SLOTS_CACHE_MAX_FILES, engine: str = ENGINE_MAIN):
    """Cap one engine's checkpoint dir by count AND total bytes, oldest first."""
    cache_dir = slots_cache_dir_for_engine(engine)
    try:
        if not os.path.isdir(cache_dir):
            return
        files = [
            os.path.join(cache_dir, f)
            for f in os.listdir(cache_dir)
            if f.startswith("conv_") and f.endswith(".bin")
        ]

        def _mtime(path: str) -> float:
            try:
                return os.path.getmtime(path)
            except OSError:
                return 0.0

        def _delete(path: str) -> bool:
            try:
                os.remove(path)
                logger.info(f"Deleted old slot cache file: {path}")
                return True
            except Exception as e:
                logger.warning(f"Failed to delete {path}: {e}")
                return False

        files.sort(key=_mtime)
        excess = max(0, len(files) - max_files)
        for path in files[:excess]:
            _delete(path)

        remaining = [p for p in files[excess:] if os.path.exists(p)]
        total_bytes = 0
        for path in remaining:
            with suppress(OSError):
                total_bytes += os.path.getsize(path)
        for path in remaining:
            if total_bytes <= SLOTS_CACHE_MAX_BYTES:
                break
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if _delete(path):
                total_bytes -= size
    except Exception as e:
        logger.warning(f"Error pruning slots cache: {e}")


def prune_all_slot_caches() -> None:
    """Startup sweep: each engine has its own directory and its own caps."""
    for engine in VALID_ENGINES:
        prune_slots_cache(engine=engine)


def _parse_sse_json_line(raw_line: str) -> dict | None:
    """Parse one SSE/NDJSON line from llama-server, ignoring keepalives and [DONE]."""
    line = raw_line.strip()
    if not line or line.startswith(":") or "[DONE]" in line:
        return None
    if line.startswith("data:"):
        line = line[5:].strip()
        if not line or "[DONE]" in line:
            return None
    elif line.startswith(("event:", "id:", "retry:")):
        return None
    return json.loads(line)


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    apply_voice_thinking_default(body, request.state)
    is_keeper = is_prompt_keeper_request(request)
    keep_conversation = not is_keeper
    model_name = body.get("model")
    online_rejection = _online_model_rejection(model_name)
    if online_rejection is not None:
        return online_rejection
    priority = resolve_request_priority(request, body)
    note_long_system_prompt("/api/chat", body, request)
    admit_ok, reject_reason = _check_queue_admission(priority, is_prompt_keeper=is_keeper)
    if not admit_ok:
        return _queue_rejected_response(reject_reason, openai_format=False)
    keep_alive = effective_keep_alive(body.get("keep_alive"))

    request_id = getattr(request.state, "request_id", None)
    if not request_id or request_id == "N/A":
        import uuid

        request_id = str(uuid.uuid4())[:8]
    register_active_request(
        request_id,
        model_name,
        "ollama_chat",
        body,
        request_source=getattr(request.state, "request_source", "unknown"),
        client_ip=get_client_ip(request),
        prompt_keeper=is_keeper,
    )

    # Ensure model is loaded and healthy (triggers recovery if crashed/dead).
    # Wake-on-LAN: if both LLM and SD backends are idle and this is the first
    # incoming request, log the intercept trigger so it's visible in proxy logs.
    async with vram_monitoring_lock:
        _llm_idle = active_llama_model is None
    _req_idle = not any(c > 0 for c in active_requests.values())
    if model_name and _llm_idle and _req_idle:
        logger.info(
            f"[AUTO-LOAD] Idle intercept - /api/chat received for '{model_name}'. Triggering auto-load (Wake-on-LAN)."
        )

    # Admit this request into the shared queue: mark it "queued" for its target
    # backend model so a concurrent request for a *different* model waits
    # (rather than swapping this model away) during the load/queue window.
    _queued_backend = await mark_request_queued(model_name)
    resolved = None
    resolved_backend = None
    admitted = False
    inflight_entry = None
    prefix_hash = None
    messages = body.get("messages", [])

    try:
        resolved = await ensure_model(model_name, options=body.get("options"))
        resolved_backend = resolved["backend_model"]

        # Queue-and-wait in priority-FIFO order and atomically claim an active slot
        # BEFORE touching slot KV cache or dispatching to llama-server.
        wait_timeout = body.get("queue_timeout", 120.0)
        reservation: dict[str, Any] = {"activated": False, "backend_model": resolved_backend}
        slot_available = await wait_for_slot(
            resolved_backend,
            timeout=wait_timeout,
            model_name=model_name,
            options=body.get("options"),
            priority=priority,
            queued_backend=_queued_backend,
            reservation=reservation,
            is_prompt_keeper=is_keeper,
            is_disconnected=request.is_disconnected,
            request_id=request_id,
            request_source=getattr(request.state, "request_source", "unknown"),
        )
        if not slot_available:
            _release_queued_sync(_queued_backend)
            _queued_backend = None
            await _notify_active_lock_safe()
            complete_active_request(request_id, error="No llama-server slots available within timeout (queue_timeout)")
            return JSONResponse(
                {"error": "No llama-server slots available within timeout", "status": "queue_timeout"},
                status_code=503,
                headers={"Retry-After": "5"},
            )

        if reservation.get("activated"):
            resolved_backend = reservation.get("backend_model") or resolved_backend
            _queued_backend = None
        else:
            await activate_queued_request(_queued_backend, resolved_backend)
            _queued_backend = None
        admitted = True
        inflight_entry = register_inflight_request(
            resolved_backend,
            request_id,
            priority,
            getattr(request.state, "request_source", "unknown"),
            endpoint_format="ollama",
            is_prompt_keeper=is_keeper,
        )

        await put_beginning_back(resolved_backend, body, request)
        # Restore slot cache AFTER acquiring an idle slot so we never clobber
        # another in-flight request's slot.
        if len(messages) > 1:
            prefix_hash = get_prefix_hash(model_name, messages[:-1], options=body.get("options"))
            await restore_slot_cache(resolved_backend, prefix_hash)
    except BaseException as e:
        # Never leak queued/active slot counts or Active Requests entries on ANY
        # failure or client disconnect (including asyncio.CancelledError).
        released = False
        if _queued_backend:
            _release_queued_sync(_queued_backend)
            _queued_backend = None
            released = True
        if admitted and resolved_backend:
            _release_active_slot_sync(resolved_backend, request_id)
            admitted = False
            released = True
        complete_active_request(request_id, error=f"Model load/dispatch failed: {e}")
        if released:
            await _notify_active_lock_safe()
        raise

    # Capture the already-resolved backend for use inside stream_proxy via closure.
    _resolved_for_stream = resolved
    _resolved_backend_for_stream = resolved_backend
    _chat_lease = _SlotLease(request_id, active_backend=resolved_backend if admitted else None)

    async def stream_proxy():
        resolved_backend = _resolved_backend_for_stream
        try:
            started_ns = now_ns()
            load_started_ns = now_ns()

            load_duration = now_ns() - load_started_ns

            think_val = body.get("think")
            if think_val is None:
                think_val = body.get("enable_thinking")
            if think_val is None and isinstance(body.get("options"), dict):
                opts = body["options"]
                think_val = opts.get("think") if opts.get("think") is not None else opts.get("enable_thinking")

            # Better Origin override: if request origin is voice assistant, default think_val to False
            request_source = getattr(request.state, "request_source", "unknown")
            if think_val is None and request_source == "voice/assistant":
                think_val = False

            full_response_content = ""
            current_payload = build_chat_payload(body, resolved_backend)
            attempt = 0
            max_attempts = 4

            while attempt < max_attempts:
                try:
                    request_source = getattr(request.state, "request_source", "unknown")
                    logger.info(
                        f"[CHAT] Sending payload to llama-server (attempt {attempt}): model={current_payload.get('model')}, stream=True | "
                        f"Origin: {request_source}",
                        extra={"request_id": request_id, "request_source": request_source},
                    )

                    async with client_httpx.stream(
                        "POST",
                        f"{engine_url_for_backend_model(resolved_backend)}/v1/chat/completions",
                        json=current_payload,
                    ) as resp:
                        if inflight_entry is not None:
                            inflight_entry.upstream_response = resp
                            if inflight_entry.abort_event.is_set():
                                await resp.aclose()
                                yield json.dumps(_preempt_error_ollama()) + "\n"
                                return
                        resp.raise_for_status()
                        in_thinking = False
                        async for line in resp.aiter_lines():
                            if inflight_entry is not None and inflight_entry.abort_event.is_set():
                                record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                                yield json.dumps(_preempt_error_ollama()) + "\n"
                                return
                            try:
                                data = _parse_sse_json_line(line)
                                if data is None:
                                    continue
                                choice = (data.get("choices") or [{}])[0]
                                message = chat_message_from_choice(choice)
                                if message:
                                    content_chunk = message.get("content") or ""
                                    thinking_chunk = message.get("thinking") or ""

                                    # Never integrate thinking chunks directly into the content stream
                                    if in_thinking:
                                        in_thinking = False
                                    out_content = content_chunk

                                    if out_content:
                                        full_response_content += out_content

                                    update_active_request_progress(
                                        request_id,
                                        response_chunk=content_chunk,
                                        thinking_chunk=thinking_chunk,
                                    )

                                    client_message = {
                                        "role": message.get("role", "assistant"),
                                        "content": out_content,
                                    }
                                    if thinking_chunk and think_val is not False:
                                        client_message["thinking"] = thinking_chunk
                                else:
                                    client_message = {"role": "assistant", "content": ""}

                                done = choice.get("finish_reason") is not None

                                chunk = ollama_chat_chunk(model_name, client_message, done, choice.get("finish_reason"))
                                if done:
                                    apply_metrics(chunk, data, now_ns() - started_ns, load_duration)
                                if inflight_entry is not None:
                                    inflight_entry.stream_started = True
                                yield json.dumps(chunk) + "\n"
                            except Exception as e:
                                logger.exception(f"Error processing chat stream line: {e}")
                                continue
                    break
                except (
                    httpx.RemoteProtocolError,
                    httpx.ReadError,
                    httpx.HTTPStatusError,
                    httpx.RequestError,
                ) as e:
                    if inflight_entry is not None and inflight_entry.abort_event.is_set():
                        record_active_request_error(request_id, "Interrupted for a voice request; retry later.")
                        yield json.dumps(_preempt_error_ollama()) + "\n"
                        return
                    # Never restart llama-server on HTTP 4xx client errors or deterministic Jinja 500s.
                    if await _is_non_retryable_upstream_error(e):
                        raise
                    attempt += 1
                    if attempt >= max_attempts:
                        logger.error(f"Stream failed after {attempt} attempts: {e}")
                        raise

                    # Classify the error: a 500 "model loading" error means the
                    # child process received the request before the model weights
                    # were fully loaded.  In that case, wait for the model to
                    # finish loading instead of aggressively restarting the server.
                    is_model_loading_error = False
                    if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 500:
                        try:
                            await e.response.aread()
                            err_text = e.response.text.lower()
                            if "waiting for model" in err_text or "loading" in err_text:
                                is_model_loading_error = True
                        except Exception:
                            pass

                    if is_model_loading_error:
                        # Model is still loading in the child - wait for it to
                        # finish rather than killing the server.
                        wait_seconds = 5 * attempt  # 5s, 10s, 15s
                        logger.warning(
                            f"llama-server returned 500 (model still loading) on attempt {attempt}. "
                            f"Waiting {wait_seconds}s for model to finish loading..."
                        )
                        await asyncio.sleep(wait_seconds)
                        # Re-probe the child health to confirm the model is ready
                        try:
                            async with httpx.AsyncClient(timeout=5.0, transport=router_transport()) as probe:
                                health = await probe.get(
                                    f"{engine_url_for_backend_model(resolved_backend)}/health",
                                    params=ask_without_loading(resolved_backend),
                                )
                                if health.status_code == 200:
                                    h = health.json()
                                    if h.get("status") not in ("ok", "no slot available"):
                                        logger.warning(f"Child health not ready after wait: {h}")
                        except Exception as probe_exc:
                            logger.warning(f"Health probe failed: {probe_exc}")
                    else:
                        logger.warning(
                            f"Upstream stream error (attempt {attempt}): {e}. Attempting seamless recovery..."
                        )
                        _engine = engine_for_backend_model(resolved_backend) if resolved_backend else ENGINE_MAIN
                        await _restart_engine(_engine)
                        if not await _wait_or_restart_engine(_engine, timeout=60.0):
                            raise HTTPException(
                                status_code=502,
                                detail="Failed to restore llama-server after mid-stream crash",
                            ) from e

                    resolved = await ensure_model(model_name, options=body.get("options"))
                    resolved_backend = resolved["backend_model"]
                    if prefix_hash:
                        await restore_slot_cache(resolved_backend, prefix_hash)

                    if full_response_content:
                        current_payload["messages"] = [
                            *openai_messages(body.get("messages", [])),
                            {"role": "assistant", "content": full_response_content},
                        ]
                    else:
                        current_payload["messages"] = openai_messages(body.get("messages", []))

            # Save the new slot cache checkpoint
            if full_response_content and keep_conversation:
                new_messages = [*list(messages), {"role": "assistant", "content": full_response_content}]
                new_prefix_hash = get_prefix_hash(model_name, new_messages, options=body.get("options"))
                slot_id = await find_slot_for_request(resolved_backend, new_messages)
                await save_slot_cache(resolved_backend, new_prefix_hash, slot_id)

            await apply_keep_alive_policy(model_name, keep_alive)
        except httpx.HTTPStatusError as e:
            try:
                await e.response.aread()
                body_text = e.response.text
            except Exception:
                body_text = "<unreadable>"
            error_msg = f"Upstream error {e.response.status_code}: {body_text}"
            logger.error(error_msg)
            # Parse structured upstream error for classification
            upstream_type = None
            extra_fields = {}
            try:
                err_json = json.loads(body_text)
                err_obj = err_json.get("error", err_json)
                if isinstance(err_obj, dict):
                    upstream_type = err_obj.get("type")
                    raw_msg = err_obj.get("message", body_text)
                    for field in ("n_prompt_tokens", "n_ctx"):
                        if field in err_obj:
                            extra_fields[field] = err_obj[field]
                    error_msg = f"Upstream error {e.response.status_code}: {raw_msg}"
            except Exception:
                pass
            await log_request_model_error(
                request,
                model=model_name,
                message=error_msg,
                http_status=e.response.status_code,
                upstream_type=upstream_type,
                extra=extra_fields if extra_fields else None,
            )
            record_active_request_error(request_id, error_msg)
            yield json.dumps({"error": error_msg}) + "\n"
        except Exception as e:
            logger.error(f"Stream error: {e}")
            await log_request_model_error(
                request,
                model=model_name,
                message=str(e),
            )
            record_active_request_error(request_id, f"Stream failed: {e}")
            yield json.dumps({"error": str(e)}) + "\n"
        finally:
            complete_active_request(request_id, final_response=full_response_content or None)
            if await _chat_lease.release(complete_request=False) or resolved_backend:
                logger.info(
                    f"In-flight request finished for {resolved_backend}. Active: {active_requests.get(resolved_backend, 0)}"
                )

    if should_stream(body):
        if await request.is_disconnected():
            await _chat_lease.release()
            return Response(status_code=499)
        return StreamingResponse(
            stream_proxy(),
            media_type="application/x-ndjson",
            background=BackgroundTask(_chat_lease.release),
        )

    # Keep the already-admitted resolved_backend so the finally block ALWAYS
    # releases our active slot (resetting it to None previously leaked active_requests
    # if anything failed before assignment).
    try:
        started_ns = now_ns()
        load_duration = 0
        payload = build_chat_payload(body, resolved_backend)

        attempt = 0
        max_attempts = 2
        resp = None
        while attempt < max_attempts:
            try:
                request_source = getattr(request.state, "request_source", "unknown")
                logger.info(
                    f"[CHAT] Sending payload to llama-server (attempt {attempt}): model={payload.get('model')}, stream=False | "
                    f"Origin: {request_source}",
                    extra={"request_id": request_id, "request_source": request_source},
                )
                resp = await client_httpx.post(
                    f"{engine_url_for_backend_model(resolved_backend)}/v1/chat/completions", json=payload
                )
                resp.raise_for_status()
                break
            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                if await _is_non_retryable_upstream_error(e):
                    raise
                attempt += 1
                if attempt >= max_attempts:
                    raise
                logger.warning(f"Upstream request failed (attempt {attempt}): {e}. Retrying recovery...")
                _engine = resolved.get("engine", ENGINE_MAIN) if resolved else ENGINE_MAIN
                await _restart_engine(_engine)
                await _wait_or_restart_engine(_engine)
                resolved = await ensure_model(model_name, options=body.get("options"))
                resolved_backend = resolved["backend_model"]
                payload["model"] = resolved_backend
                if prefix_hash:
                    await restore_slot_cache(resolved_backend, prefix_hash)

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = chat_message_from_choice(choice)

        final_content = message.get("content") if message else ""
        final_thinking = message.get("thinking") if message else None

        # Determine think_val
        think_val = body.get("think")
        if think_val is None:
            think_val = body.get("enable_thinking")
        if think_val is None and isinstance(body.get("options"), dict):
            opts = body["options"]
            think_val = opts.get("think") if opts.get("think") is not None else opts.get("enable_thinking")

        # Better Origin override: if request origin is voice assistant, default think_val to False
        request_source = getattr(request.state, "request_source", "unknown")
        if think_val is None and request_source == "voice/assistant":
            think_val = False

        client_message = {
            "role": message.get("role", "assistant") if message else "assistant",
            "content": final_content,
        }

        if think_val is False:
            if client_message.get("content"):
                client_message["content"] = re.sub(
                    r"<(think|thinking)>[\s\S]*?</\1>\s*",
                    "",
                    client_message["content"],
                    flags=re.IGNORECASE,
                ).strip()
            # A reasoning model can spend its whole budget thinking (or emit only
            # a thinking block and no content). Never return an empty response:
            # fall back to the thinking text so the caller still gets something.
            if not client_message.get("content") and final_thinking and final_thinking.strip():
                client_message["content"] = final_thinking.strip()
            final_thinking = None
        else:
            if final_thinking and think_val is not False:
                client_message["thinking"] = final_thinking

        chunk = ollama_chat_chunk(model_name, client_message, True, choice.get("finish_reason"))
        apply_metrics(chunk, data, now_ns() - started_ns, load_duration)
        logprobs = logprobs_from_choice(choice)
        if logprobs is not None:
            chunk["logprobs"] = logprobs

        # Complete request with final content and thinking
        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
        gen_tokens = data.get("usage", {}).get("completion_tokens", 0)
        complete_active_request(
            request_id,
            final_response=final_content,
            final_thinking=final_thinking,
            prompt_tokens=prompt_tokens,
            completion_tokens=gen_tokens,
        )

        # Save the new slot cache checkpoint
        if client_message and client_message.get("content") and keep_conversation:
            new_messages = [*list(messages), client_message]
            new_prefix_hash = get_prefix_hash(model_name, new_messages, options=body.get("options"))
            slot_id = await find_slot_for_request(resolved_backend, new_messages)
            await save_slot_cache(resolved_backend, new_prefix_hash, slot_id)

        await apply_keep_alive_policy(model_name, keep_alive)
        return JSONResponse(chunk)
    except httpx.HTTPStatusError as e:
        logger.error(f"Chat error: {e}")
        record_active_request_error(request_id, f"Upstream error {e.response.status_code}: {e.response.text}")
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text) from e
    except httpx.TimeoutException as e:
        logger.error(f"Chat upstream timeout: {e}")
        record_active_request_error(request_id, f"Upstream llama-server timed out: {e}")
        raise HTTPException(status_code=504, detail="Upstream llama-server timed out") from e
    except httpx.RequestError as e:
        logger.error(f"Chat upstream request error: {e}")
        record_active_request_error(request_id, f"Upstream llama-server request failed: {e}")
        raise HTTPException(status_code=502, detail=f"Upstream llama-server request failed: {e}") from e
    finally:
        complete_active_request(request_id)
        if resolved_backend:
            _release_active_slot_sync(resolved_backend, request_id)
            logger.info(
                f"In-flight request finished for {resolved_backend}. Active: {active_requests.get(resolved_backend, 0)}"
            )
            await _notify_active_lock_safe()


@app.post("/api/generate")
async def generate(request: Request):
    body = await request.json()
    model_name = body.get("model")
    online_rejection = _online_model_rejection(model_name)
    if online_rejection is not None:
        return online_rejection
    priority = resolve_request_priority(request, body)
    admit_ok, reject_reason = _check_queue_admission(priority)
    if not admit_ok:
        return _queue_rejected_response(reject_reason, openai_format=False)
    use_chat_backend = should_generate_via_chat(body)
    apply_voice_thinking_default(body, request.state)
    endpoint = "/v1/chat/completions" if use_chat_backend else "/completion"
    keep_alive = effective_keep_alive(body.get("keep_alive"))

    request_id = getattr(request.state, "request_id", None)
    if not request_id or request_id == "N/A":
        import uuid

        request_id = str(uuid.uuid4())[:8]
    register_active_request(
        request_id,
        model_name,
        "ollama_generate",
        body,
        request_source=getattr(request.state, "request_source", "unknown"),
        client_ip=get_client_ip(request),
    )
    # Admit into the shared request queue (paired with idempotent _SlotLease
    # cleanup in both stream_proxy finally AND StreamingResponse BackgroundTask).
    queued_backend = await mark_request_queued(model_name)
    _gen_lease = _SlotLease(request_id, queued_backend=queued_backend)

    async def stream_proxy():
        nonlocal queued_backend
        resolved_backend = None
        admitted = False
        try:
            started_ns = now_ns()
            load_started_ns = now_ns()
            resolved = await ensure_model(model_name, options=body.get("options"))
            resolved_backend = resolved["backend_model"]

            reservation: dict[str, Any] = {"activated": False, "backend_model": resolved_backend}
            if not await wait_for_slot(
                resolved_backend,
                timeout=body.get("queue_timeout", 120.0),
                model_name=model_name,
                options=body.get("options"),
                priority=priority,
                queued_backend=queued_backend,
                reservation=reservation,
                is_disconnected=request.is_disconnected,
            ):
                await _gen_lease.release()
                queued_backend = None
                yield (
                    f"data: {json.dumps({'error': {'message': 'No llama-server slots available within timeout', 'type': 'rate_limit_error', 'code': 'queue_timeout'}})}\n\n"
                )
                return

            if reservation.get("activated"):
                resolved_backend = reservation.get("backend_model") or resolved_backend
                queued_backend = None
            else:
                await activate_queued_request(queued_backend, resolved_backend)
                queued_backend = None
            admitted = True
            _gen_lease.mark_activated(resolved_backend)

            load_duration = now_ns() - load_started_ns

            think_val = body.get("think")
            if think_val is None:
                think_val = body.get("enable_thinking")
            if think_val is None and isinstance(body.get("options"), dict):
                opts = body["options"]
                think_val = opts.get("think") if opts.get("think") is not None else opts.get("enable_thinking")

            # Better Origin override: if request origin is voice assistant, default think_val to False
            request_source = getattr(request.state, "request_source", "unknown")
            if think_val is None and request_source == "voice/assistant":
                think_val = False

            full_response_content = ""
            current_payload = (
                build_generate_chat_payload(body, resolved_backend)
                if use_chat_backend
                else build_generate_payload(body, resolved_backend)
            )

            attempt = 0
            max_attempts = 2

            while attempt < max_attempts:
                try:
                    request_source = getattr(request.state, "request_source", "unknown")
                    logger.info(
                        f"[GENERATE] Sending payload to llama-server (attempt {attempt}): model={current_payload.get('model')} | "
                        f"Origin: {request_source}",
                        extra={"request_id": request_id, "request_source": request_source},
                    )

                    async with client_httpx.stream(
                        "POST",
                        f"{engine_url_for_backend_model(resolved_backend)}{endpoint}",
                        json=current_payload,
                    ) as resp:
                        resp.raise_for_status()
                        in_thinking = False
                        async for line in resp.aiter_lines():
                            try:
                                data = _parse_sse_json_line(line)
                                if data is None:
                                    continue
                                response_chunk = ""
                                thinking_chunk = None
                                if use_chat_backend:
                                    choice = (data.get("choices") or [{}])[0]
                                    message = chat_message_from_choice(choice)
                                    response_chunk = message.get("content", "") if message else ""
                                    thinking_chunk = message.get("thinking") if message else None
                                    done = choice.get("finish_reason") is not None

                                    if in_thinking:
                                        in_thinking = False
                                    out_content = response_chunk

                                    chunk = ollama_generate_chunk(
                                        model_name,
                                        out_content,
                                        done,
                                        choice.get("finish_reason"),
                                    )
                                    if thinking_chunk is not None and think_val is not False:
                                        chunk["thinking"] = thinking_chunk
                                    if done:
                                        apply_metrics(chunk, data, now_ns() - started_ns, load_duration)
                                else:
                                    done = data.get("stop", False)
                                    done_reason = data.get("finish_reason") or ("stop" if done else None)
                                    response_chunk = data.get("content") or ""
                                    thinking_chunk = data.get("thinking")

                                    if in_thinking:
                                        in_thinking = False
                                    out_content = response_chunk

                                    chunk = ollama_generate_chunk(model_name, out_content, done, done_reason)
                                    if thinking_chunk is not None and think_val is not False:
                                        chunk["thinking"] = thinking_chunk
                                    if done:
                                        apply_metrics(chunk, data, now_ns() - started_ns, load_duration)
                                if out_content:
                                    full_response_content += out_content
                                update_active_request_progress(
                                    request_id,
                                    response_chunk=response_chunk,
                                    thinking_chunk=thinking_chunk,
                                )
                                yield json.dumps(chunk) + "\n"
                            except Exception as e:
                                logger.exception(f"Error processing generate stream line: {e}")
                                continue
                    break
                except (
                    httpx.RemoteProtocolError,
                    httpx.ReadError,
                    httpx.HTTPStatusError,
                    httpx.RequestError,
                ) as e:
                    # Never restart llama-server on HTTP 4xx client errors or deterministic Jinja 500s.
                    if await _is_non_retryable_upstream_error(e):
                        raise
                    attempt += 1
                    if attempt >= max_attempts:
                        logger.error(f"Stream failed after {attempt} attempts: {e}")
                        raise

                    logger.warning(f"Upstream stream error (attempt {attempt}): {e}. Attempting seamless recovery...")
                    _engine = resolved.get("engine", ENGINE_MAIN) if resolved else ENGINE_MAIN
                    await _restart_engine(_engine)
                    if not await _wait_or_restart_engine(_engine, timeout=60.0):
                        raise HTTPException(
                            status_code=502,
                            detail="Failed to restore llama-server after mid-stream crash",
                        ) from e

                    resolved = await ensure_model(model_name, options=body.get("options"))
                    resolved_backend = resolved["backend_model"]

                    if use_chat_backend:
                        if full_response_content:
                            current_payload["messages"] = build_generate_chat_payload(body, resolved_backend)[
                                "messages"
                            ] + [{"role": "assistant", "content": full_response_content}]
                        else:
                            current_payload["messages"] = build_generate_chat_payload(body, resolved_backend)[
                                "messages"
                            ]
                    else:
                        if full_response_content:
                            current_payload["prompt"] = (
                                build_generate_payload(body, resolved_backend)["prompt"] + full_response_content
                            )
                        else:
                            current_payload["prompt"] = build_generate_payload(body, resolved_backend)["prompt"]

            await apply_keep_alive_policy(model_name, keep_alive)
        except httpx.HTTPStatusError as e:
            try:
                await e.response.aread()
                body_text = e.response.text
            except Exception:
                body_text = "<unreadable>"
            error_msg = f"Upstream error {e.response.status_code}: {body_text}"
            logger.error(error_msg)
            record_active_request_error(request_id, error_msg)
            yield json.dumps({"error": error_msg}) + "\n"
        except Exception as e:
            logger.error(f"Generate stream error: {e}")
            record_active_request_error(request_id, f"Stream failed: {e}")
            yield json.dumps({"error": str(e)}) + "\n"
        finally:
            complete_active_request(request_id)
            await _gen_lease.release(complete_request=False)
            queued_backend = None
            if resolved_backend and admitted:
                logger.info(
                    f"In-flight request finished for {resolved_backend}. Active: {active_requests.get(resolved_backend, 0)}"
                )

    if should_stream(body):
        if await request.is_disconnected():
            await _gen_lease.release()
            return Response(status_code=499)
        return StreamingResponse(
            stream_proxy(),
            media_type="application/x-ndjson",
            background=BackgroundTask(_gen_lease.release),
        )

    resolved_backend = None
    admitted = False
    try:
        started_ns = now_ns()
        load_started_ns = now_ns()
        resolved = await ensure_model(model_name, options=body.get("options"))
        resolved_backend = resolved["backend_model"]

        reservation: dict[str, Any] = {"activated": False, "backend_model": resolved_backend}
        if not await wait_for_slot(
            resolved_backend,
            timeout=body.get("queue_timeout", 120.0),
            model_name=model_name,
            options=body.get("options"),
            priority=priority,
            queued_backend=queued_backend,
            reservation=reservation,
            is_disconnected=request.is_disconnected,
        ):
            if queued_backend:
                _release_queued_sync(queued_backend)
                queued_backend = None
                await _notify_active_lock_safe()
            return JSONResponse(
                status_code=503,
                content={
                    "error": "No llama-server slots available within timeout",
                    "status": "queue_timeout",
                },
                headers={"Retry-After": "5"},
            )

        if reservation.get("activated"):
            resolved_backend = reservation.get("backend_model") or resolved_backend
            queued_backend = None
        else:
            await activate_queued_request(queued_backend, resolved_backend)
            queued_backend = None
        admitted = True

        load_duration = now_ns() - load_started_ns

        think_val = body.get("think")
        if think_val is None:
            think_val = body.get("enable_thinking")
        if think_val is None and isinstance(body.get("options"), dict):
            opts = body["options"]
            think_val = opts.get("think") if opts.get("think") is not None else opts.get("enable_thinking")

        # Better Origin override: if request origin is voice assistant, default think_val to False
        request_source = getattr(request.state, "request_source", "unknown")
        if think_val is None and request_source == "voice/assistant":
            think_val = False

        payload = (
            build_generate_chat_payload(body, resolved_backend)
            if use_chat_backend
            else build_generate_payload(body, resolved_backend)
        )

        attempt = 0
        max_attempts = 2
        resp = None
        while attempt < max_attempts:
            try:
                request_source = getattr(request.state, "request_source", "unknown")
                logger.info(
                    f"[GENERATE] Sending payload to llama-server (attempt {attempt}): model={payload.get('model')} | "
                    f"Origin: {request_source}",
                    extra={"request_id": request_id, "request_source": request_source},
                )
                resp = await client_httpx.post(
                    f"{engine_url_for_backend_model(resolved_backend)}{endpoint}", json=payload
                )
                resp.raise_for_status()
                break
            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                if await _is_non_retryable_upstream_error(e):
                    raise
                attempt += 1
                if attempt >= max_attempts:
                    raise
                logger.warning(f"Upstream request failed (attempt {attempt}): {e}. Retrying recovery...")
                _engine = resolved.get("engine", ENGINE_MAIN) if resolved else ENGINE_MAIN
                await _restart_engine(_engine)
                await _wait_or_restart_engine(_engine)
                resolved = await ensure_model(model_name, options=body.get("options"))
                resolved_backend = resolved["backend_model"]
                payload["model"] = resolved_backend

        data = resp.json()
        final_response = ""
        final_thinking = None
        if use_chat_backend:
            choice = (data.get("choices") or [{}])[0]
            message = chat_message_from_choice(choice)
            final_response = message.get("content", "") if message else ""
            final_thinking = message.get("thinking") if message else None

            client_content = final_response
            if think_val is False:
                client_content = re.sub(
                    r"<(think|thinking)>[\s\S]*?</\1>\s*", "", client_content, flags=re.IGNORECASE
                ).strip()
                final_thinking = None
            else:
                if final_thinking and think_val is not False:
                    pass

            chunk = ollama_generate_chunk(model_name, client_content, True, choice.get("finish_reason"))
            if final_thinking is not None and think_val is not False:
                chunk["thinking"] = final_thinking
        else:
            done = data.get("stop", True)
            done_reason = data.get("finish_reason") or ("stop" if done else None)
            final_response = data.get("content") or ""
            final_thinking = data.get("thinking")

            client_content = final_response
            if think_val is False:
                client_content = re.sub(
                    r"<(think|thinking)>[\s\S]*?</\1>\s*", "", client_content, flags=re.IGNORECASE
                ).strip()
                final_thinking = None
            else:
                if final_thinking and think_val is not False:
                    pass

            chunk = ollama_generate_chunk(model_name, client_content, done, done_reason)
            if final_thinking is not None and think_val is not False:
                chunk["thinking"] = final_thinking
        apply_metrics(chunk, data, now_ns() - started_ns, load_duration)

        # Complete active request details
        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
        gen_tokens = data.get("usage", {}).get("completion_tokens", 0)
        complete_active_request(
            request_id,
            final_response=final_response,
            final_thinking=final_thinking,
            prompt_tokens=prompt_tokens,
            completion_tokens=gen_tokens,
        )

        await apply_keep_alive_policy(model_name, keep_alive)
        return JSONResponse(chunk)
    except httpx.HTTPStatusError as e:
        logger.error(f"Generate error: {e}")
        record_active_request_error(request_id, f"Upstream error {e.response.status_code}: {e.response.text}")
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text) from e
    except httpx.TimeoutException as e:
        logger.error(f"Generate upstream timeout: {e}")
        record_active_request_error(request_id, f"Upstream llama-server timed out: {e}")
        raise HTTPException(status_code=504, detail="Upstream llama-server timed out") from e
    except httpx.RequestError as e:
        logger.error(f"Generate upstream request error: {e}")
        record_active_request_error(request_id, f"Upstream llama-server request failed: {e}")
        raise HTTPException(status_code=502, detail=f"Upstream llama-server request failed: {e}") from e
    finally:
        complete_active_request(request_id)
        released = False
        if queued_backend:
            _release_queued_sync(queued_backend)
            queued_backend = None
            released = True
        if resolved_backend and admitted:
            _release_active_slot_sync(resolved_backend, request_id)
            logger.info(
                f"In-flight request finished for {resolved_backend}. Active: {active_requests.get(resolved_backend, 0)}"
            )
            released = True
        if released:
            await _notify_active_lock_safe()


@app.get("/api/tags")
async def tags():
    models = []
    # A model can be discoverable via more than one manifest path (e.g. a
    # router symlink alias). List each model once under its correct
    # public name so clients never see a duplicate/alias entry.
    seen = set()
    for manifest_base, path, manifest in iter_local_manifests():
        model_name = manifest_model_name(manifest_base, path)
        if not model_name:
            continue
        if model_name in seen:
            continue
        seen.add(model_name)
        info = manifest_stats(path, manifest)
        model_engine = engine_for_model(model_name)
        entry = {
            "name": model_name,
            "model": model_name,
            "modified_at": info["modified_at"],
            "size": info["size"],
            "digest": info["digest"],
            "details": info["details"],
            "engine": model_engine,
            "alpaca": {"engine": model_engine},
        }
        if is_image_model_manifest(manifest):
            entry["type"] = "image"
            entry["details"] = {**(entry.get("details") or {}), "family": "stable-diffusion"}
            entry["capabilities"] = ["image_generation"]
        models.append(entry)
    return {"models": models}


@app.get("/v1/vision/models")
async def list_vision_models() -> JSONResponse:
    """Models that can look at a picture, those already in memory first.

    Two kinds: the models of the vision engine, and chat models that were given their picture encoder
    (``mmproj``). While a chat model holds the cards the vision engine works on the processor and needs
    minutes for a page, so a loaded chat model that can see is by far the quicker one to ask.
    """
    loaded: dict[str, bool] = {}
    for engine in (ENGINE_MAIN, ENGINE_VISION):
        try:
            entries = await _fetch_router_models_best_effort(engine)
        except Exception as exc:
            logger.debug(f"No picture-reading models known from {engine}: {exc}")
            continue
        for entry in entries:
            backend = str(entry.get("id") or "").partition("@")[0]
            if engine == ENGINE_MAIN and not _read_ini_model_setting(backend, "mmproj", "", engine=engine):
                continue
            name = public_model_name(backend)
            if name:
                loaded[name] = loaded.get(name, False) or router_entry_status(entry) == "loaded"
    names = sorted(loaded, key=lambda name: not loaded[name])
    home = public_model_name((await resolve_router_model(HOME_MODEL, reload=False))["backend_model"]) if HOME_MODEL else ""
    return JSONResponse(content={"object": "list", "data": [
        {"id": name, "object": "model", "loaded": loaded[name], "home": name == home} for name in names]})


async def loaded_models_from_router():
    """Loaded models from every engine, deduped by backend id."""
    # Main keeps its original call shape; optional engines are bounded so a
    # stopped engine cannot hold up /api/ps or /admin/health.
    listings = []
    for engine in VALID_ENGINES:
        try:
            router_models = (
                await fetch_router_models(reload=False)
                if engine == ENGINE_MAIN
                else await _fetch_router_models_best_effort(engine)
            )
        except Exception:
            router_models = []
        listings.append((engine, router_models))
    loaded = []
    local_records = []
    for manifest_base, path, manifest in iter_local_manifests():
        model_name = manifest_model_name(manifest_base, path)
        if model_name:
            model_engine = engine_for_model(model_name)
            local_records.append(
                {
                    "name": model_name,
                    "info": manifest_stats(path, manifest),
                    "candidates": router_model_candidates(model_name, manifest, engine=model_engine),
                    "engine": model_engine,
                }
            )

    seen_ids = set()
    for _engine, router_models in listings:
        for entry in router_models:
            if router_entry_status(entry) != "loaded":
                continue
            eid = entry.get("id")
            if eid and eid in seen_ids:
                continue
            for record in local_records:
                if router_entry_matches(entry, record["candidates"]):
                    if eid:
                        seen_ids.add(eid)
                    loaded.append(record)
                    break
    return loaded


def ask_without_loading(backend_model: str) -> dict[str, str]:
    """Query for a question about a model that must never start it.

    The engine loads whichever model a question names unless told not to, even one that
    is just being unloaded to make room (it is still listed as loaded for a moment).
    """
    return {"model": backend_model, "autoload": "false"}


async def _fetch_model_slots(model_id: str, engine: str | None = None) -> list:
    """Return a normalized list of slot dicts for a single loaded model id.

    The model's profile selects the engine; callers need not know it. Robust
    against the llama-server ``/slots`` response shape (a list of slot objects,
    a list of slot-id strings, or an error dict). Returns ``[]`` when the model
    is not loaded or the query fails, so callers treat it as "no usable slot
    information" rather than assuming an idle slot.
    """
    if not model_id:
        return []
    if engine is None:
        engine = engine_for_backend_model(model_id)
    url = engine_url_for_engine(engine)
    try:
        async with httpx.AsyncClient(timeout=3.0, transport=router_transport()) as client:
            resp = await client.get(f"{url}/slots", params=ask_without_loading(model_id), timeout=3.0)
        if resp.status_code != 200:
            return []
        slots_data = resp.json()
    except Exception:
        return []
    if isinstance(slots_data, dict):
        if "error" in slots_data:
            # Missing/unknown model param -> error dict, not slot data.
            return []
        slots_data = slots_data.get("data") or slots_data.get("slots") or []
    if not isinstance(slots_data, list):
        return []
    normalized = []
    for s in slots_data:
        if isinstance(s, dict):
            normalized.append(s)
        elif isinstance(s, str):
            # Bare slot-id string: unknown processing state -> treat as busy.
            normalized.append({"id": s, "is_processing": True})
    return normalized


async def get_llama_server_slots():
    """Fetch aggregate slot status across all currently-loaded models.

    Returns a dict ``{"total", "busy", "available"}`` or ``None`` when slot state
    genuinely cannot be determined (no model loaded, or every ``/slots`` query
    failed). A bare id / unparseable slot is treated conservatively as busy so
    we never assume an idle slot we cannot introspect.
    """
    total = 0
    busy = 0
    saw_any_loaded = False
    seen_ids = set()
    try:
        # Get router model IDs for loaded models - /slots requires the router
        # model ID (with -- separators). Every engine is merged; a down optional
        # engine contributes nothing and never blocks main slot accounting.
        for engine in VALID_ENGINES:
            for entry in await _fetch_router_models_best_effort(engine):
                if router_entry_status(entry) != "loaded":
                    continue
                saw_any_loaded = True
                model_id = entry.get("id")
                if not model_id or model_id in seen_ids:
                    continue
                seen_ids.add(model_id)
                # _fetch_model_slots derives the engine from the model's own
                # profile, so existing one-argument callers keep working.
                for s in await _fetch_model_slots(model_id):
                    total += 1
                    if s.get("is_processing", False):
                        busy += 1
    except Exception:
        pass
    if not saw_any_loaded:
        return None
    if total == 0:
        # Loaded models exist but no slot info could be retrieved. Report
        # unknown (None) rather than a misleading "0 available", which would
        # make wait_for_slot block every request.
        return None
    return {"total": total, "busy": busy, "available": total - busy}


@app.get("/api/ps")
async def ps():
    models = []
    # loaded_models_from_router() can return both a model and an alias that
    # resolves to the same public name. List each model once, under its
    # single correct public name, so we don't emit a duplicate alias.
    seen = set()
    for record in await loaded_models_from_router():
        info = record["info"]
        public_name = public_model_name(record["name"])
        if public_name in seen:
            continue
        seen.add(public_name)
        models.append(
            {
                "name": public_name,
                "model": public_name,
                "size": info["size"],
                "digest": info["digest"],
                "details": info["details"],
                "expires_at": model_expires_at.get(public_name, "0001-01-01T00:00:00Z"),
                "size_vram": info["size"],
                "context_length": info["context_length"],
            }
        )

    # Add slot/busy info from llama-server, adjusted for proxy-local active & queued
    # work so external clients polling /api/ps never stampede during the TOCTOU window.
    slot_info = await get_llama_server_slots()

    # Add active request counts per model (convert backend -- IDs to public : names)
    async with active_requests_lock:
        current_active = {public_model_name(k): v for k, v in active_requests.items()}
        total_active = sum(max(0, v) for v in active_requests.values())
        total_queued = _total_queued_count()
        has_waiters = any(any(not item[2] for item in heap) for heap in _slot_waiters.values())

    if slot_info:
        eff_avail = max(0, min(slot_info["available"], slot_info["total"] - total_active))
        if total_queued > 0 or has_waiters:
            eff_avail = 0
        slot_info = {
            "total": slot_info["total"],
            "busy": max(slot_info["busy"], slot_info["total"] - eff_avail),
            "available": eff_avail,
        }

    result = {"models": models}
    if slot_info:
        result["slots"] = slot_info
    if current_active:
        result["active_requests"] = current_active
    return result


@app.post("/api/queue/wait")
async def queue_wait(request: Request):
    """Wait for a llama-server slot to become available.

    Body: {"timeout": 300.0} - max seconds to wait (default 300)
    Returns: {"status": "ready", "slots": {...}} when a slot opens
    Or: {"status": "timeout"} if no slot available within timeout
    """
    body = await request.json()
    timeout = body.get("timeout", 300.0)

    start = asyncio.get_event_loop().time()
    poll_interval = 0.5

    while True:
        slot_info = await get_llama_server_slots()
        total_active = sum(max(0, v) for v in active_requests.values())
        total_queued = _total_queued_count()
        has_waiters = any(any(not item[2] for item in heap) for heap in _slot_waiters.values())
        if (
            slot_info
            and slot_info["available"] > 0
            and total_active < slot_info["total"]
            and total_queued == 0
            and not has_waiters
        ):
            return {
                "status": "ready",
                "slots": slot_info,
                "wait_time": round(asyncio.get_event_loop().time() - start, 2),
            }

        elapsed = asyncio.get_event_loop().time() - start
        if elapsed >= timeout:
            return {"status": "timeout", "slots": slot_info, "waited": round(elapsed, 2)}

        await asyncio.sleep(poll_interval)


@app.post("/api/show")
async def show(request: Request):
    body = await request.json()
    model_name = body.get("model")
    if not model_name:
        raise HTTPException(status_code=400, detail="model is required")

    manifest_path = None
    for candidate in model_manifest_paths(model_name):
        if os.path.exists(candidate):
            manifest_path = candidate
            break
    if not manifest_path:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")

    manifest = read_manifest(manifest_path)
    if manifest is None or not is_model_complete(manifest):
        raise HTTPException(status_code=409, detail=f"Model {model_name} is still downloading or incomplete.")

    info = manifest_stats(manifest_path, manifest)
    response = {
        "parameters": info["parameters"],
        "license": info["license"],
        "template": info["template"],
        "system": info["system"],
        "capabilities": info["capabilities"],
        "modified_at": info["modified_at"],
        "details": info["details"],
        "model_info": info["model_info"],
    }
    return JSONResponse(response)


@app.get("/api/version")
async def version():
    return {"version": API_VERSION}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=11434, access_log=DEBUG_LOGGING)
